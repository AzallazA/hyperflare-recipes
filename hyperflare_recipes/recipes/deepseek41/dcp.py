# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Architecture B Decode Context Parallelism (DCP=3) for DeepSeek-V4.1 Flash.

DeepSeek-V4.1 has 4 KV-source layers (L2, L8, L14 at ratio=2; L20 at ratio=1)
and 8 Index-source layers (L2, L8, L14, L20, L24, L28, L32, L36) feeding 38
MLA consumer layers (L2..L39). Under DCP=3 (``world_size == 3``):

- Each logical superpage spans ``PAGE_TOKENS = 384`` global tokens
  (``LOCAL_PAGE_TOKENS = 128`` local tokens per rank).
- Intra-superpage interleaving uses ``GROUP_TOKENS = 16`` tokens per chunk
  (cycle = ``48`` tokens), assigning global token ``t`` to rank
  ``(t // 16) % 3``. This keeps both ``ratio=2`` token pairs ``(2k, 2k+1)``
  (``8`` records/chunk) and ``L20``'s 8-record hierarchical candidate blocks
  (``2`` aligned blocks/chunk) 100% within one rank.
- ``KV_PAGES`` remain strictly rank-local ``Memory::Device`` (never peer-mapped).
- On the 8 index-source layers, local MXFP4 indexing runs on each rank's local
  ``index_page``, followed on the **main stream** by exact top-k merge
  (``K=512``, plus ``K=2048`` block merge on ``L20``) and Sender-Push selected
  NVFP4 KV gather into a shared ``27 MiB`` ping-pong ``Memory::Peer`` scratch
  buffer (``PCIeDCPKVGather``).
- All 38 consumer MLA layers read the flat gathered NVFP4 view via
  ``PreparedCompressedMLA(indexed_page_size=64, page_table=None)`` with zero
  inner MLA kernel changes and full compatibility with Wave 46.1 rotated
  ``(3, 3, 2)`` attention and ``DS41FullLayerMegakernel``.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
import itertools
import weakref

import torch

from b12x.attention.dsa_indexer import (
    filter_expand_dcp_blocks,
    global_to_local_dcp_index,
    local_to_global_dcp_index,
)
from b12x.comm.pcie.pcie_dcp_kv_gather import (
    DEFAULT_MAX_ROWS,
    DEFAULT_TOPK,
    NVFP4_LATENT_RECORD_BYTES,
    PCIeDCPKVGather,
    as_compressed_mla_kv_view,
    kv_gather_reference,
)
from ignition.preparation.tuning import register_finalizer

LOCAL_PAGE_TOKENS = 128
GROUP_TOKENS = 16
DCP_TOPK = DEFAULT_TOPK  # 512
DCP_BLOCK_TOPK = 2048
DCP_BLOCK_SIZE = 8
DCP_GROUP_BLOCKS = GROUP_TOKENS // DCP_BLOCK_SIZE  # 2 aligned 8-record blocks per chunk
DCP_GATHER_INDEXED_PAGE_SIZE = 64
DCP_PREFILL_TILE_ROWS = 64
DCP_RSA_TILE_ROWS = 16  # 16 * 3 = 48 <= 64 rows (fallback only when dcp_prefill_recon is unavailable)
DCP_GATHER_MAX_ROWS = 64  # 64 * 512 * 288 * 2 = 18 MiB ping-pong Memory::Peer (+90 MiB reclaimed vs 384)
DCP_IQ_GATHER_MAX_SHARD_ROWS = 1024  # 1024 * 1152 * 2 B = 2.25 MiB/shard (~4.5 MiB AG-only DMA slab)
INDEX_RECORD_BYTES = 68
DCP_RECON_MIN_TOKENS = 512
DCP_RECON_R1_MAX_SUPERPAGES = 683  # <= 262K ctx (72 MiB latent at r=1); r=2 covers full 1M ctx (144 MiB)
DCP_RECON_MAX_CHUNK_BYTES = 8 << 20  # <= 8 MiB/rank staging per zero-SM all_gather_to_dst chunk


def dcp_tile_rows(total_rows: int, max_tile: int) -> int:
    """Return the largest positive divisor of ``total_rows`` not exceeding ``max_tile``."""
    n = int(total_rows)
    cap = min(n, int(max_tile))
    if n <= 0 or cap <= 0:
        raise ValueError(f"total_rows ({total_rows}) and max_tile ({max_tile}) must be positive")
    for cand in range(cap, 0, -1):
        if n % cand == 0:
            return cand
    return 1

_KV_GATHER_OWNERS: weakref.WeakValueDictionary = weakref.WeakValueDictionary()
_KV_GATHER_HANDLES = itertools.count()
_RECON_AG_OWNERS: weakref.WeakValueDictionary = weakref.WeakValueDictionary()
_RECON_AG_HANDLES = itertools.count()
_DYNAMIC_RECON_OWNERS: weakref.WeakValueDictionary = weakref.WeakValueDictionary()
_DYNAMIC_RECON_HANDLES = itertools.count()


def dcp_global_record_counts(positions: torch.Tensor, ratio: int) -> torch.Tensor:
    """Return int32 global compressed record counts ``(pos + 1) // ratio`` (0 for inactive rows)."""
    r = int(ratio)
    if r not in (1, 2):
        raise ValueError(f"DeepSeek V4.1 compression ratio must be 1 or 2, got {ratio!r}")
    live = positions >= 0
    safe = positions.clamp_min(0).to(torch.int64)
    return torch.where(live, torch.div(safe + 1, r, rounding_mode="trunc"), 0).to(torch.int32)


def dcp_recon_latent_pages(max_superpages: int, ratio: int, world_size: int = 3) -> int:
    """Return number of 64-record linear NVFP4 pages needed to reconstruct ``max_superpages``."""
    total_recs = int(max_superpages) * int(world_size) * local_page_records_for_ratio(ratio)
    if total_recs % DCP_GATHER_INDEXED_PAGE_SIZE != 0:
        raise ValueError(f"total reconstructed records ({total_recs}) must be a multiple of {DCP_GATHER_INDEXED_PAGE_SIZE}")
    return total_recs // DCP_GATHER_INDEXED_PAGE_SIZE


def dcp_recon_index_pages(max_superpages: int, world_size: int = 3) -> int:
    """Return number of ``(128 // ratio)``-record linear MXFP4 index pages for ``max_superpages``."""
    return int(max_superpages) * int(world_size)


SUPPORTED_DCP_DEGREES = (2, 3, 4)


def dcp_recon_r1_max_superpages(dcp_degree: int) -> int:
    """Return max superpages for r=1 Active-KV prefill recon (~72 MiB latent <= 262K ctx)."""
    degree = int(dcp_degree)
    if degree == 2:
        return 1024  # 1024 * 256 = 262,144 tokens (72 MiB latent)
    if degree == 3:
        return DCP_RECON_R1_MAX_SUPERPAGES  # 683 * 384 = 262,272 tokens (72 MiB latent)
    if degree == 4:
        return 512  # 512 * 512 = 262,144 tokens (72 MiB latent)
    return DCP_RECON_R1_MAX_SUPERPAGES


def page_tokens_for_dcp(dcp_degree: int) -> int:
    """Return logical superpage token span: 128 when DCP=1, or 128 * dcp_degree for DCP in (2, 3, 4)."""
    degree = int(dcp_degree)
    if degree != 1 and degree not in SUPPORTED_DCP_DEGREES:
        raise ValueError(f"DeepSeek V4.1 DCP degree must be 1, 2, 3, or 4, got {dcp_degree!r}")
    return LOCAL_PAGE_TOKENS * degree


def align_dcp_context(context: int, page_tokens: int) -> int:
    """Floor ``context`` down to the largest multiple of ``page_tokens``."""
    ctx = int(context)
    pt = int(page_tokens)
    if pt <= 0:
        raise ValueError(f"page_tokens must be positive, got {page_tokens!r}")
    if ctx < pt:
        raise ValueError(f"context ({ctx}) must be at least page_tokens ({pt})")
    return (ctx // pt) * pt


def group_records_for_ratio(ratio: int) -> int:
    """Return records per rank-interleaving chunk (16 for ratio=1, 8 for ratio=2)."""
    r = int(ratio)
    if r not in (1, 2):
        raise ValueError(f"DeepSeek V4.1 compression ratio must be 1 or 2, got {ratio!r}")
    return GROUP_TOKENS // r


def local_page_records_for_ratio(ratio: int) -> int:
    """Return rank-local records per physical page (128 for ratio=1, 64 for ratio=2)."""
    r = int(ratio)
    if r not in (1, 2):
        raise ValueError(f"DeepSeek V4.1 compression ratio must be 1 or 2, got {ratio!r}")
    return LOCAL_PAGE_TOKENS // r


def tokens_per_record_for_dcp(ratio: int, dcp_degree: int) -> int:
    """Return logical global tokens per stored record for Helios history_region sizing."""
    r = int(ratio)
    d = int(dcp_degree)
    if r not in (1, 2):
        raise ValueError(f"DeepSeek V4.1 compression ratio must be 1 or 2, got {ratio!r}")
    if d != 1 and d not in SUPPORTED_DCP_DEGREES:
        raise ValueError(f"DeepSeek V4.1 DCP degree must be 1, 2, 3, or 4, got {dcp_degree!r}")
    return r * d


@dataclass(frozen=True)
class DCPShards:
    """Rank-local DCP shard descriptor with device rank tensor for rank-agnostic AOT compilation.

    When ``world < tp_world`` (e.g. sub-group ``DCP=2`` on ``TP=4`` with mirrored pairs
    ``{0, 1}`` and ``{2, 3}``), ``rank`` is the subgroup-local rank (``global_rank % world``)
    and ``group_ranks`` is a 1D ``int64`` device tensor of global TP ranks in this subgroup so
    rank-agnostic AOT graphs can slice RSA tensors identically across all TP ranks.
    """

    rank: int = 0
    world: int = 1
    index: torch.Tensor | None = None
    group_ranks: torch.Tensor | None = None

    def __post_init__(self) -> None:
        if (self.world != 1 and self.world not in SUPPORTED_DCP_DEGREES) or not 0 <= self.rank < self.world:
            raise ValueError(
                f"DeepSeek V4.1 DCP requires world in (1, 2, 3, 4) and 0 <= rank < world, "
                f"got rank={self.rank}, world={self.world}"
            )
        if self.world > 1 and (
            self.index is None
            or self.index.shape != (1,)
            or self.index.dtype != torch.int64
        ):
            raise ValueError(
                "DeepSeek V4.1 DCP shards require rank as a 1-element int64 device tensor"
            )
        if self.group_ranks is not None and (
            self.group_ranks.shape != (self.world,)
            or self.group_ranks.dtype != torch.int64
        ):
            raise ValueError(
                f"DeepSeek V4.1 DCP group_ranks must be int64 ({self.world},), "
                f"got shape={tuple(self.group_ranks.shape)} dtype={self.group_ranks.dtype}"
            )

    @classmethod
    def on(
        cls,
        rank: int,
        world: int,
        device,
        *,
        global_rank: int | None = None,
        tp_world: int | None = None,
    ) -> "DCPShards":
        w = int(world)
        r = int(rank)
        dev = torch.device(device)
        idx = torch.tensor([r], dtype=torch.int64, device=dev) if w > 1 else None
        grp_ranks = None
        if w > 1 and tp_world is not None and int(tp_world) > w:
            gr = r if global_rank is None else int(global_rank)
            base = (gr // w) * w
            grp_ranks = torch.tensor(list(range(base, base + w)), dtype=torch.int64, device=dev)
        if dev.type == "cuda":
            from ignition.preparation.persistent import persistent_copy
            from ignition.preparation.tensor_metadata import record_numeric_tensor

            if idx is not None:
                idx = persistent_copy(idx)
                record_numeric_tensor(idx)
            if grp_ranks is not None:
                grp_ranks = persistent_copy(grp_ranks)
                record_numeric_tensor(grp_ranks)
        return cls(rank=r, world=w, index=idx, group_ranks=grp_ranks)

    @property
    def enabled(self) -> bool:
        return self.world > 1

    @property
    def owner(self):
        return 0 if self.index is None else self.index

    @property
    def page_tokens(self) -> int:
        return LOCAL_PAGE_TOKENS * self.world


def dcp_local_record_counts(
    global_lengths: torch.Tensor,
    rank: int | torch.Tensor,
    world_size: int,
    group_records: int,
) -> torch.Tensor:
    """Count locally-owned records among global records ``[0, global_lengths)``."""
    w = int(world_size)
    g = int(group_records)
    if w == 1:
        return global_lengths.to(torch.int32)
    span = g * w
    gl = global_lengths.to(torch.int64)
    r = rank.to(dtype=torch.int64, device=gl.device) if isinstance(rank, torch.Tensor) else int(rank)
    full_cycles = torch.div(gl, span, rounding_mode="trunc")
    rem = gl - full_cycles * span
    local = full_cycles * g + (rem - r * g).clamp(0, g)
    return local.to(torch.int32)


def dcp_force_newest_rows(
    positions: torch.Tensor,
    rank: int | torch.Tensor,
    world_size: int,
    *,
    group_tokens: int = GROUP_TOKENS,
) -> torch.Tensor:
    """Return int32 [rows] mask: 1 iff row is live and ``rank`` owns global newest position."""
    w = int(world_size)
    g = int(group_tokens)
    live = positions >= 0
    if w == 1:
        return live.to(torch.int32)
    safe_pos = positions.clamp_min(0).to(torch.int64)
    r = rank.to(dtype=torch.int64, device=positions.device) if isinstance(rank, torch.Tensor) else int(rank)
    owner = torch.div(safe_pos, g, rounding_mode="trunc") % w
    return (live & (owner == r)).to(torch.int32)


def dcp_local_slots(
    positions: torch.Tensor,
    pages: torch.Tensor,
    rank: int | torch.Tensor,
    world_size: int,
    ratio: int,
) -> torch.Tensor:
    """Map global positions to local physical cache slots, or -1 if inactive/unowned."""
    w = int(world_size)
    r_comp = int(ratio)
    live = (positions >= 0) & (pages >= 0)
    safe_pos = positions.clamp_min(0).to(torch.int64)
    page_l = pages.to(torch.int64)
    local_page_recs = LOCAL_PAGE_TOKENS // r_comp
    if w == 1:
        return torch.where(
            live,
            page_l * local_page_recs + torch.div(safe_pos % LOCAL_PAGE_TOKENS, r_comp, rounding_mode="trunc"),
            -1,
        )
    page_toks = LOCAL_PAGE_TOKENS * w
    within = safe_pos % page_toks
    group_in_super = torch.div(within, GROUP_TOKENS, rounding_mode="trunc")
    owner = group_in_super % w
    local_group = torch.div(group_in_super, w, rounding_mode="trunc")
    offset_in_group = within - group_in_super * GROUP_TOKENS
    local_tok = local_group * GROUP_TOKENS + offset_in_group
    local_rec = torch.div(local_tok, r_comp, rounding_mode="trunc")
    r_val = rank.to(dtype=torch.int64, device=positions.device) if isinstance(rank, torch.Tensor) else int(rank)
    owned = live & (owner == r_val)
    return torch.where(owned, page_l * local_page_recs + local_rec, -1)


def local_to_global_dcp_index_tensor(
    local_indices: torch.Tensor,
    rank: int | torch.Tensor,
    world_size: int,
    group_records: int,
) -> torch.Tensor:
    """Rank-tensor-compatible version of ``b12x.attention.dsa_indexer.local_to_global_dcp_index``."""
    if not isinstance(rank, torch.Tensor):
        return local_to_global_dcp_index(local_indices, int(rank), int(world_size), int(group_records))
    w = int(world_size)
    g = int(group_records)
    valid = local_indices >= 0
    safe = torch.where(valid, local_indices.to(torch.int64), torch.zeros_like(local_indices, dtype=torch.int64))
    group = torch.div(safe, g, rounding_mode="trunc")
    rem = safe - group * g
    r = rank.to(dtype=torch.int64, device=local_indices.device)
    global_idx = (group * w + r) * g + rem
    return torch.where(valid, global_idx.to(local_indices.dtype), torch.full_like(local_indices, -1))


def _filter_expand_dcp_blocks_prefix_sum_ref(
    global_block_indices: torch.Tensor,
    rank: int | torch.Tensor,
    world_size: int,
    group_blocks: int = DCP_GROUP_BLOCKS,
    *,
    block_size: int = DCP_BLOCK_SIZE,
    local_lengths: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact prefix-sum compact reference mirroring ``_dcp_filter_expand_compact_kernel``."""
    w = int(world_size)
    gb = int(group_blocks)
    bs = int(block_size)
    rows, num_blocks = int(global_block_indices.shape[0]), int(global_block_indices.shape[1])
    width = num_blocks * bs
    device = global_block_indices.device
    out = torch.full((rows, width), -1, dtype=torch.int32, device=device)
    counts = torch.zeros((rows,), dtype=torch.int32, device=device)
    if rows == 0 or num_blocks == 0:
        return out, counts
    r_val = int(rank.item()) if isinstance(rank, torch.Tensor) else int(rank)
    gbi = global_block_indices.to(torch.int64)
    for row in range(rows):
        local_len = int(local_lengths[row].item()) if local_lengths is not None else None
        row_count = 0
        for b_idx in range(num_blocks):
            b_val = int(gbi[row, b_idx].item())
            if b_val < 0:
                continue
            global_group = b_val // gb
            if (global_group % w) != r_val:
                continue
            local_block = (global_group // w) * gb + (b_val - global_group * gb)
            base_rec = local_block * bs
            if local_len is not None:
                n_valid = max(0, min(bs, local_len - base_rec))
            else:
                n_valid = bs
            for j in range(n_valid):
                out[row, row_count + j] = base_rec + j
            row_count += n_valid
        counts[row] = row_count
    return out, counts


def filter_expand_dcp_blocks_tensor(
    global_block_indices: torch.Tensor,
    rank: int | torch.Tensor,
    world_size: int,
    group_blocks: int = DCP_GROUP_BLOCKS,
    *,
    block_size: int = DCP_BLOCK_SIZE,
    local_lengths: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    counts_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rank-tensor-compatible version of ``b12x.attention.dsa_indexer.filter_expand_dcp_blocks``.

    On CUDA with power-of-2 ``block_size <= 32`` (e.g. L20 ``block_size=8``), runs a single
    fused Triton prefix-sum compact kernel (1 CTA/row, zero CUB argsort / 11-kernel overhead)
    with 100% bit-exact ordering parity against ``torch.argsort(..., stable=True)``.
    When ``out`` and ``counts_out`` are supplied, writes directly in-place with zero transient
    allocations (safe inside side-stream tasks and staged ``pool0`` handoffs).
    """
    w = int(world_size)
    gb = int(group_blocks)
    bs = int(block_size)
    rows, num_blocks = int(global_block_indices.shape[0]), int(global_block_indices.shape[1])
    width = num_blocks * bs
    device = global_block_indices.device
    if rows == 0 or num_blocks == 0:
        res_out = (
            out.fill_(-1)
            if out is not None
            else torch.full((rows, width), -1, dtype=torch.int32, device=device)
        )
        res_cnt = (
            counts_out.zero_()
            if counts_out is not None
            else torch.zeros((rows,), dtype=torch.int32, device=device)
        )
        return res_out, res_cnt
    if (
        device.type == "cuda"
        and _dcp_filter_expand_compact_kernel is not None
        and bs > 0
        and (bs & (bs - 1)) == 0
        and bs <= 32
    ):
        gbi_c = global_block_indices.contiguous()
        rank_t = (
            rank
            if isinstance(rank, torch.Tensor) and rank.dtype == torch.int64 and rank.device == device
            else (
                rank.to(dtype=torch.int64, device=device)
                if isinstance(rank, torch.Tensor)
                else torch.tensor([int(rank)], dtype=torch.int64, device=device)
            )
        )
        res_out = out if out is not None else torch.empty((rows, width), dtype=torch.int32, device=device)
        res_cnt = counts_out if counts_out is not None else torch.empty((rows,), dtype=torch.int32, device=device)
        has_len = local_lengths is not None
        len_t = local_lengths.contiguous() if has_len else res_cnt
        torch.library.wrap_triton(_dcp_filter_expand_compact_kernel)[(rows,)](
            gbi_c,
            rank_t,
            len_t,
            res_out,
            res_cnt,
            num_blocks,
            gbi_c.stride(0),
            res_out.stride(0),
            WORLD=w,
            GB=gb,
            BS=bs,
            HAS_LOCAL_LEN=has_len,
            BLOCK_B=256,
            FILL_BLK=1024,
            num_warps=8,
        )
        return res_out, res_cnt
    if not isinstance(rank, torch.Tensor):
        res_out, res_cnt = filter_expand_dcp_blocks(
            global_block_indices,
            int(rank),
            w,
            gb,
            block_size=bs,
            local_lengths=local_lengths,
            compact=True,
        )
        if out is not None:
            out.copy_(res_out)
            res_out = out
        if counts_out is not None:
            counts_out.copy_(res_cnt)
            res_cnt = counts_out
        return res_out, res_cnt
    valid = global_block_indices >= 0
    safe_b = torch.where(valid, global_block_indices.to(torch.int64), torch.zeros_like(global_block_indices, dtype=torch.int64))
    global_group = torch.div(safe_b, gb, rounding_mode="trunc")
    r = rank.to(dtype=torch.int64, device=device)
    owned_block = valid & ((global_group % w) == r)
    cycle = torch.div(global_group, w, rounding_mode="trunc")
    rem = safe_b - global_group * gb
    local_block = cycle * gb + rem
    offs = torch.arange(bs, dtype=torch.int64, device=device).view(1, 1, bs)
    expanded = local_block.unsqueeze(-1) * bs + offs
    exp_valid = owned_block.unsqueeze(-1).expand(rows, num_blocks, bs)
    if local_lengths is not None:
        exp_valid = exp_valid & (expanded < local_lengths.to(torch.int64).view(rows, 1, 1))
    flat_vals = torch.where(exp_valid, expanded.to(torch.int32), -1).reshape(rows, width)
    flat_mask = exp_valid.reshape(rows, width)
    # Compact valid entries densely to the front with -1 trailing padding (static-shape, graph-safe).
    counts = flat_mask.sum(dim=1, dtype=torch.int32)
    # Sort descending by validity using stable argsort on int8 mask (1 before 0).
    order = torch.argsort(flat_mask.to(torch.int8), dim=1, descending=True, stable=True)
    compacted = torch.gather(flat_vals, 1, order)
    col = torch.arange(width, dtype=torch.int32, device=device).view(1, width)
    compacted = torch.where(col < counts.unsqueeze(1), compacted, -1)
    if out is not None:
        out.copy_(compacted)
        compacted = out
    else:
        compacted = compacted.contiguous()
    if counts_out is not None:
        counts_out.copy_(counts)
        counts = counts_out
    else:
        counts = counts.contiguous()
    return compacted, counts


class _KVGatherCaptureAdapter:
    """Expose ``capture(stream=...)`` for ``ignition.preparation.capture`` with deterministic slot-0 start."""

    def __init__(self, runtime: PCIeDCPKVGather):
        self.runtime = runtime

    @contextmanager
    def capture(self, *, stream=None):
        del stream
        with self.runtime.capture():
            # Call 0 inside capture() always issues an entry block_pair_barrier,
            # so slot 0 is guaranteed idle and deterministic across all captured graphs.
            self.runtime._next_slot = 0
            self.runtime._last_slot = None
            yield self.runtime


@torch.library.custom_op("flare::dcp_kv_gather", mutates_args=("gathered_kv", "scratch_indices"))
def _dcp_kv_gather_op(
    global_indices: torch.Tensor,
    latent_cache: torch.Tensor,
    page_table: torch.Tensor,
    request_ids: torch.Tensor | None,
    gathered_kv: torch.Tensor,
    scratch_indices: torch.Tensor,
    dependencies: list[torch.Tensor],
    handle: int,
) -> None:
    del dependencies
    op = _KV_GATHER_OWNERS[handle]
    actual_kv, _ = op.runtime.gather(
        global_indices,
        latent_cache,
        page_table,
        group_records=op.group_records,
        local_page_records=op.local_page_records,
        scratch_indices=scratch_indices,
        request_ids=request_ids,
        slot=op.slot,
    )
    if actual_kv.data_ptr() != gathered_kv.data_ptr():
        raise RuntimeError(
            "flare::dcp_kv_gather output view does not alias active PCIeDCPKVGather ping-pong slot; "
            f"expected slot {op.slot}, got mismatched pointer"
        )


@_dcp_kv_gather_op.register_fake
def _dcp_kv_gather_fake(
    global_indices,
    latent_cache,
    page_table,
    request_ids,
    gathered_kv,
    scratch_indices,
    dependencies,
    handle,
):
    pass


class PreparedDCPKVGather:
    """Graph-capture-safe Sender-Push selected-KV NVFP4 gather into ping-pong ``Memory::Peer`` scratch."""

    def __init__(
        self,
        *,
        runtime: PCIeDCPKVGather,
        rows: int,
        ratio: int,
        slot: int,
        session=None,
    ) -> None:
        if slot not in (0, 1):
            raise ValueError(f"ping-pong slot must be 0 or 1, got {slot!r}")
        if not 0 < int(rows) <= int(runtime.max_rows):
            raise ValueError(f"rows ({rows}) must be in (0, {runtime.max_rows}]")
        self.runtime = runtime
        self.rows = int(rows)
        self.topk = int(runtime.topk)
        self.ratio = int(ratio)
        self.group_records = group_records_for_ratio(self.ratio)
        self.local_page_records = local_page_records_for_ratio(self.ratio)
        self.slot = int(slot)
        self.scratch_view = (
            runtime.scratch_view(self.rows, slot=self.slot)
            if runtime.device.type == "cuda"
            else torch.empty(
                (self.rows, runtime.topk, runtime.record_bytes),
                dtype=torch.uint8,
                device=runtime.device,
            )
        )
        self.mla_kv_view = as_compressed_mla_kv_view(
            self.scratch_view, indexed_page_size=DCP_GATHER_INDEXED_PAGE_SIZE
        )
        self.handle = next(_KV_GATHER_HANDLES)
        _KV_GATHER_OWNERS[self.handle] = self
        if session is not None:
            register_finalizer(session, self._noop_finalize)

    def _noop_finalize(self) -> None:
        pass

    def __call__(
        self,
        global_indices: torch.Tensor,
        latent_cache: torch.Tensor,
        page_table: torch.Tensor,
        *,
        request_ids: torch.Tensor | None = None,
        dependencies: tuple[torch.Tensor, ...] = (),
    ) -> tuple[torch.Tensor, torch.Tensor]:
        scratch_indices = torch.empty(
            (self.rows, self.topk),
            dtype=torch.int32,
            device=global_indices.device,
        )
        _dcp_kv_gather_op(
            global_indices.contiguous(),
            latent_cache,
            page_table,
            None if request_ids is None else request_ids.contiguous(),
            self.scratch_view,
            scratch_indices,
            list(dependencies),
            self.handle,
        )
        return self.mla_kv_view, scratch_indices


class _DeclarationBuffers:
    """Minimal buffer adapter matching ``PreparedOwnerTopK`` / ``PreparedCandidateSelection``."""

    def __init__(self, device, examples=None, prefix: str = "dcp."):
        self.device = device
        self.examples = examples
        self.prefix = prefix
        self._counter = 0

    def zeros(self, shape, dtype):
        self._counter += 1
        if self.examples is not None:
            from ignition.preparation.examples import declaration_tensor

            return declaration_tensor(
                self.examples, f"{self.prefix}{self._counter}", tuple(shape), dtype, self.device
            )
        return torch.zeros(tuple(shape), dtype=dtype, device=self.device)


class PreparedDCPTopK:
    """Exact rank-local -> global top-k merge (``K=512`` or ``K=2048``) over ``PCIeDCPTopKOwnerExchange``.

    Converts rank-local record/block indices to global IDs using ``GROUP_TOKENS=16``
    interleaving, then runs ``PreparedOwnerTopK`` on the **main stream** so every rank
    receives identical global top-k IDs.
    """

    def __init__(
        self,
        rows: int,
        topk: int,
        *,
        group_records: int,
        shards: DCPShards,
        owner_runtime,
        reduction_runtime,
        session,
        coordinator,
        name: str,
        device,
        examples=None,
    ) -> None:
        from hyperflare_recipes.components.owner_topk import PreparedOwnerTopK

        self.rows = int(rows)
        self.topk = int(topk)
        self.group_records = int(group_records)
        self.shards = shards
        self.tile_rows = min(self.rows, int(owner_runtime.max_rows))
        # Share declaration storage across layers/graphs (only used for tuning/shape setup).
        buffers = _DeclarationBuffers(device, examples=examples, prefix="dcp_topk.")
        local_ids = buffers.zeros((self.tile_rows, self.topk), torch.int32)
        local_scores = buffers.zeros((self.tile_rows, self.topk), torch.float32)
        active = buffers.zeros((self.tile_rows,), torch.bool)
        output = buffers.zeros((self.tile_rows, self.topk), torch.int32)
        self.owner = PreparedOwnerTopK(
            local_ids,
            local_scores,
            active,
            shards.index,
            output,
            owner_runtime=owner_runtime,
            reduction_runtime=reduction_runtime,
            session=session,
            coordinator=coordinator,
            name=name,
            buffers=buffers,
        ).functional(session=session)

    def __call__(
        self,
        local_indices: torch.Tensor,
        local_scores: torch.Tensor,
        active: torch.Tensor,
        *,
        dependencies: tuple[torch.Tensor, ...] = (),
    ) -> torch.Tensor:
        global_ids = local_to_global_dcp_index_tensor(
            local_indices,
            self.shards.index,
            self.shards.world,
            self.group_records,
        ).contiguous()
        scores = torch.where(global_ids >= 0, local_scores, -float("inf")).contiguous()
        rows = int(global_ids.shape[0])
        if rows == self.tile_rows:
            return self.owner(global_ids, scores, active.contiguous(), dependencies=dependencies)
        parts = []
        prev_dep: torch.Tensor | None = None
        for start in range(0, rows, self.tile_rows):
            end = min(rows, start + self.tile_rows)
            chunk_n = end - start
            tile_deps = dependencies if prev_dep is None else (prev_dep,)
            if chunk_n == self.tile_rows:
                part = self.owner(
                    global_ids[start:end].contiguous(),
                    scores[start:end].contiguous(),
                    active[start:end].contiguous(),
                    dependencies=tile_deps,
                )
            else:
                pad = self.tile_rows - chunk_n
                pad_ids = torch.full((pad, self.topk), -1, dtype=torch.int32, device=global_ids.device)
                pad_sc = torch.full((pad, self.topk), -float("inf"), dtype=torch.float32, device=scores.device)
                pad_act = torch.zeros((pad,), dtype=torch.bool, device=active.device)
                part = self.owner(
                    torch.cat((global_ids[start:end], pad_ids), dim=0).contiguous(),
                    torch.cat((scores[start:end], pad_sc), dim=0).contiguous(),
                    torch.cat((active[start:end], pad_act), dim=0).contiguous(),
                    dependencies=tile_deps,
                )[:chunk_n]
            prev_dep = part
            parts.append(part)
        return parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)

    def run_into(
        self,
        local_indices: torch.Tensor,
        local_scores: torch.Tensor,
        active: torch.Tensor,
        out_blocks: torch.Tensor,
        *,
        ws: dict[str, torch.Tensor],
        dependencies: tuple[torch.Tensor, ...] = (),
    ) -> torch.Tensor:
        """Zero-allocation execution into caller-owned persistent workspace (safe on ``ds41-dcp-blk``)."""
        rows = int(local_indices.shape[0])
        tile = self.tile_rows
        ws_gids = ws["tile_global_ids"]
        ws_sc = ws["tile_scores"]
        ws_send = ws["tile_send"]
        ws_recv = ws["tile_received"]
        ws_act = ws["tile_active"]
        ws_tile_out = ws["tile_out"]
        rank_t = self.shards.index
        w = self.shards.world
        g = self.group_records
        prev_dep: torch.Tensor | None = None

        for start in range(0, rows, tile):
            end = min(rows, start + tile)
            chunk_n = end - start
            tile_deps = dependencies if prev_dep is None else (prev_dep,)
            li_chunk = local_indices[start:end].contiguous()
            ls_chunk = local_scores[start:end].contiguous()
            n_elems = chunk_n * self.topk
            if li_chunk.is_cuda and _dcp_local_to_global_mask_kernel is not None:
                grid = ((n_elems + 1023) // 1024,)
                _dcp_local_to_global_mask_kernel[grid](
                    li_chunk,
                    ls_chunk,
                    rank_t,
                    ws_gids[:chunk_n],
                    ws_sc[:chunk_n],
                    n_elems,
                    WORLD=w,
                    GROUP_RECS=g,
                    BLOCK=1024,
                    num_warps=4,
                )
            else:
                gids = local_to_global_dcp_index_tensor(li_chunk, rank_t, w, g)
                ws_gids[:chunk_n].copy_(gids)
                ws_sc[:chunk_n].copy_(torch.where(gids >= 0, ls_chunk, -float("inf")))

            if chunk_n == tile:
                self.owner.run_into(
                    ws_gids,
                    ws_sc,
                    active[start:end].contiguous(),
                    out_blocks[start:end],
                    send_buf=ws_send,
                    recv_buf=ws_recv,
                    dependencies=tile_deps,
                )
                prev_dep = out_blocks[start:end]
            else:
                ws_gids[chunk_n:].fill_(-1)
                ws_sc[chunk_n:].fill_(-float("inf"))
                ws_act[:chunk_n].copy_(active[start:end])
                ws_act[chunk_n:].zero_()
                self.owner.run_into(
                    ws_gids,
                    ws_sc,
                    ws_act,
                    ws_tile_out,
                    send_buf=ws_send,
                    recv_buf=ws_recv,
                    dependencies=tile_deps,
                )
                out_blocks[start:end].copy_(ws_tile_out[:chunk_n])
                prev_dep = out_blocks[start:end]
        return out_blocks


@torch.library.custom_op("flare::dcp_recon_all_gather", mutates_args=("out",))
def _dcp_recon_all_gather_op(
    inp: torch.Tensor,
    out: torch.Tensor,
    dependencies: list[torch.Tensor],
    handle: int,
) -> None:
    del dependencies
    op = _RECON_AG_OWNERS[handle]
    if op.plan is not None:
        op.runtime.all_gather_to_dst(inp, plan=op.plan, out=out)
    else:
        op.runtime.all_gather_to_dst(inp, out=out)


@_dcp_recon_all_gather_op.register_fake
def _dcp_recon_all_gather_fake(inp, out, dependencies, handle):
    pass


@torch.library.custom_op("flare::dcp_kv_reconstruct_dynamic", mutates_args=("dst",))
def _dcp_kv_reconstruct_dynamic_op(
    cache: torch.Tensor,
    page_table: torch.Tensor,
    dst: torch.Tensor,
    start_sp: torch.Tensor,
    end_sp: torch.Tensor,
    dependencies: list[torch.Tensor],
    handle: int,
) -> None:
    del dependencies
    op = _DYNAMIC_RECON_OWNERS[handle]
    op.runtime.reconstruct(
        cache,
        page_table,
        dst,
        start_sp,
        end_sp,
        max_superpages=op.max_superpages,
        local_page_bytes=op.local_page_bytes,
        group_bytes=op.group_bytes,
    )


@_dcp_kv_reconstruct_dynamic_op.register_fake
def _dcp_kv_reconstruct_dynamic_fake(
    cache, page_table, dst, start_sp, end_sp, dependencies, handle
):
    pass


try:
    import triton
    import triton.language as tl

    @triton.jit
    def _dcp_pack_pages_kernel(
        cache_ptr,
        page_table_ptr,
        send_ptr,
        start_sp_ptr,
        end_sp_ptr,
        BASE_OFFSET: tl.constexpr,
        PAGE_I32: tl.constexpr,
        MAX_SUPERPAGES: tl.constexpr,
        BLOCK_I32: tl.constexpr,
    ):
        pid = tl.program_id(0)
        start_sp = tl.load(start_sp_ptr).to(tl.int64) + BASE_OFFSET
        end_sp = tl.load(end_sp_ptr).to(tl.int64)
        sp = start_sp + pid
        if sp >= end_sp or sp >= MAX_SUPERPAGES:
            return
        phys = tl.load(page_table_ptr + sp).to(tl.int64)
        if phys < 0:
            return
        src_base = phys * PAGE_I32
        dst_base = pid.to(tl.int64) * PAGE_I32
        offs = tl.arange(0, BLOCK_I32)
        for base in tl.static_range(0, PAGE_I32, BLOCK_I32):
            o = base + offs
            mask = o < PAGE_I32
            vals = tl.load(cache_ptr + src_base + o, mask=mask)
            tl.store(send_ptr + dst_base + o, vals, mask=mask)

    @triton.jit
    def _dcp_uninterleave_pages_kernel(
        recv_ptr,
        dst_ptr,
        start_sp_ptr,
        end_sp_ptr,
        BASE_OFFSET: tl.constexpr,
        CHUNK_SP: tl.constexpr,
        WORLD_SIZE: tl.constexpr,
        GROUP_I32: tl.constexpr,
        MAX_SUPERPAGES: tl.constexpr,
        BLOCK_I32: tl.constexpr,
    ):
        idx = tl.program_id(0)
        r = idx % WORLD_SIZE
        tmp = idx // WORLD_SIZE
        cycle = tmp % 8
        pid = tmp // 8
        start_sp = tl.load(start_sp_ptr).to(tl.int64) + BASE_OFFSET
        end_sp = tl.load(end_sp_ptr).to(tl.int64)
        sp = start_sp + pid
        if sp >= end_sp or sp >= MAX_SUPERPAGES:
            return
        src_base = (((r.to(tl.int64) * CHUNK_SP + pid.to(tl.int64)) * 8) + cycle.to(tl.int64)) * GROUP_I32
        dst_base = (((sp * 8 + cycle.to(tl.int64)) * WORLD_SIZE) + r.to(tl.int64)) * GROUP_I32
        offs = tl.arange(0, BLOCK_I32)
        for base in tl.static_range(0, GROUP_I32, BLOCK_I32):
            o = base + offs
            mask = o < GROUP_I32
            vals = tl.load(recv_ptr + src_base + o, mask=mask)
            tl.store(dst_ptr + dst_base + o, vals, mask=mask)

    @triton.jit
    def _dcp_filter_expand_compact_kernel(
        gbi_ptr,
        rank_ptr,
        local_lengths_ptr,
        out_ptr,
        counts_ptr,
        num_blocks,
        gbi_stride,
        out_stride,
        WORLD: tl.constexpr,
        GB: tl.constexpr,
        BS: tl.constexpr,
        HAS_LOCAL_LEN: tl.constexpr,
        BLOCK_B: tl.constexpr,
        FILL_BLK: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        my_rank = tl.load(rank_ptr).to(tl.int64)
        local_len = tl.load(local_lengths_ptr + row).to(tl.int64) if HAS_LOCAL_LEN else 0
        row_count = tl.zeros((), dtype=tl.int32)
        b_offs = tl.arange(0, BLOCK_B)
        j_offs = tl.arange(0, BS)
        gbi_row = row * gbi_stride
        out_row = row * out_stride
        for b_base in range(0, num_blocks, BLOCK_B):
            col_b = b_base + b_offs
            in_bounds = col_b < num_blocks
            b_val = tl.load(gbi_ptr + gbi_row + col_b, mask=in_bounds, other=-1).to(tl.int64)
            valid_b = in_bounds & (b_val >= 0)
            safe_b = tl.where(valid_b, b_val, 0)
            global_group = safe_b // GB
            owned = valid_b & ((global_group % WORLD) == my_rank)
            local_block = (global_group // WORLD) * GB + (safe_b - global_group * GB)
            base_rec = local_block * BS
            if HAS_LOCAL_LEN:
                rem = tl.minimum(tl.maximum(local_len - base_rec, 0), BS).to(tl.int32)
                n_valid = tl.where(owned, rem, 0)
            else:
                n_valid = tl.where(owned, BS, 0).to(tl.int32)
            incl = tl.cumsum(n_valid, axis=0)
            excl = incl - n_valid
            chunk_total = tl.sum(n_valid, axis=0)
            dst_col = (row_count + excl[:, None] + j_offs[None, :]).to(tl.int64)
            emit_mask = j_offs[None, :] < n_valid[:, None]
            emit_val = (base_rec[:, None] + j_offs[None, :]).to(tl.int32)
            tl.store(out_ptr + out_row + dst_col, emit_val, mask=emit_mask)
            row_count = row_count + chunk_total
        tl.store(counts_ptr + row, row_count)
        width = num_blocks * BS
        f_offs = tl.arange(0, FILL_BLK)
        neg_ones = tl.full((FILL_BLK,), -1, dtype=tl.int32)
        f_base = row_count
        while f_base < width:
            c = f_base + f_offs
            tl.store(out_ptr + out_row + c.to(tl.int64), neg_ones, mask=c < width)
            f_base = f_base + FILL_BLK

    @triton.jit
    def _dcp_local_to_global_mask_kernel(
        local_idx_ptr,
        local_sc_ptr,
        rank_ptr,
        out_idx_ptr,
        out_sc_ptr,
        n_elems,
        WORLD: tl.constexpr,
        GROUP_RECS: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        mask = offs < n_elems
        r = tl.load(rank_ptr).to(tl.int64)
        idx = tl.load(local_idx_ptr + offs, mask=mask, other=-1)
        sc = tl.load(local_sc_ptr + offs, mask=mask, other=-float("inf"))
        valid = idx >= 0
        safe = tl.where(valid, idx.to(tl.int64), 0)
        group = safe // GROUP_RECS
        rem = safe - group * GROUP_RECS
        gidx = ((group * WORLD + r) * GROUP_RECS + rem).to(tl.int32)
        out_idx = tl.where(valid, gidx, -1)
        out_sc = tl.where(valid, sc, -float("inf"))
        tl.store(out_idx_ptr + offs, out_idx, mask=mask)
        tl.store(out_sc_ptr + offs, out_sc, mask=mask)

except ImportError:
    _dcp_pack_pages_kernel = None
    _dcp_uninterleave_pages_kernel = None
    _dcp_filter_expand_compact_kernel = None
    _dcp_local_to_global_mask_kernel = None


class _DynamicReconOp:
    """Single dynamic-``(start_sp, end_sp)`` SM-P2P DCP reconstruct op (``PCIeDCPKVReconstruct``)."""

    def __init__(
        self,
        *,
        max_superpages: int,
        local_page_bytes: int,
        group_bytes: int,
        runtime,
        session,
        device,
    ) -> None:
        self.max_superpages = int(max_superpages)
        self.local_page_bytes = int(local_page_bytes)
        self.group_bytes = int(group_bytes)
        self.runtime = runtime
        if session is not None and torch.device(device).type == "cuda":
            prepare_kernel = getattr(runtime, "prepare_kernel", None)
            if callable(prepare_kernel):
                register_finalizer(session, prepare_kernel)
        self.handle = next(_DYNAMIC_RECON_HANDLES)
        _DYNAMIC_RECON_OWNERS[self.handle] = self


class _ReconAllGatherOp:
    """Single fixed-shape ``all_gather_to_dst`` op (DMA or SM-P2P) for DCP KV reconstruct."""

    def __init__(
        self,
        *,
        chunk_sp: int,
        local_page_bytes: int,
        world_size: int,
        runtime,
        session,
        coordinator,
        name: str,
        device,
        examples=None,
    ) -> None:
        self.chunk_sp = int(chunk_sp)
        self.local_page_bytes = int(local_page_bytes)
        self.world_size = int(world_size)
        self.runtime = runtime
        self.plan = None
        bf16_cols = self.local_page_bytes // 2
        is_sm_p2p = bool(getattr(runtime, "SM_P2P_ALL_GATHER", False))
        if is_sm_p2p:
            if session is not None and torch.device(device).type == "cuda":
                prepare_kernel = getattr(runtime, "prepare_kernel", None)
                if callable(prepare_kernel):
                    register_finalizer(session, prepare_kernel)
        elif session is not None and getattr(runtime, "group", None) is not None and torch.device(device).type == "cuda":
            import torch.distributed as dist
            from b12x.comm import pcie
            from b12x.preparation import CollectiveRequirement, PreparedCall
            from ignition.preparation.examples import declaration_tensor
            from ignition.preparation.tuning import declare

            src_ex = declaration_tensor(
                examples, "dcp_recon.src", (self.chunk_sp, bf16_cols), torch.bfloat16, device,
            )
            dst_ex = declaration_tensor(
                examples, "dcp_recon.dst", (self.world_size, self.chunk_sp, bf16_cols), torch.bfloat16, device,
            )
            self.plan = pcie.plan(
                pcie.dma_query_from_metadata(runtime, shape=tuple(dst_ex.shape), dtype=torch.bfloat16),
                runtime=runtime,
            )
            ranks = tuple(dist.get_process_group_ranks(runtime.group))

            def prepare(state):
                return PreparedCall(
                    run=lambda: state.run_all_gather(src_ex, out=dst_ex),
                    output=dst_ex,
                    owners=(runtime,),
                )

            declare(
                session,
                (
                    self.plan.request(
                        name=name,
                        prepare_call=prepare,
                        collective=CollectiveRequirement(key=name, ranks=ranks),
                    ),
                ),
                coordinator=coordinator,
            )
        self.handle = next(_RECON_AG_HANDLES)
        _RECON_AG_OWNERS[self.handle] = self


def _dcp_pack_pages_cpu(
    cache: torch.Tensor,
    page_table: torch.Tensor,
    send_u8: torch.Tensor,
    start_sp: torch.Tensor,
    end_sp: torch.Tensor,
    *,
    base_offset: int,
    max_superpages: int,
) -> None:
    s0 = int(start_sp.item()) + int(base_offset)
    e0 = min(int(end_sp.item()), int(max_superpages))
    n_sp = int(send_u8.shape[0])
    pt = page_table[0]
    for pid in range(n_sp):
        sp = s0 + pid
        if sp >= e0:
            break
        phys = int(pt[sp].item())
        if phys >= 0:
            send_u8[pid].copy_(cache[phys])


def _dcp_uninterleave_pages_cpu(
    recv_u8: torch.Tensor,
    dst_u8: torch.Tensor,
    start_sp: torch.Tensor,
    end_sp: torch.Tensor,
    *,
    base_offset: int,
    world_size: int,
    group_bytes: int,
    max_superpages: int,
) -> None:
    s0 = int(start_sp.item()) + int(base_offset)
    e0 = min(int(end_sp.item()), int(max_superpages))
    n_sp = int(recv_u8.shape[1])
    active_n = max(0, min(n_sp, e0 - s0))
    if active_n == 0:
        return
    # recv_u8: [world, n_sp, 8, group_bytes] -> [active_n, 8, world, group_bytes]
    src_view = recv_u8[:, :active_n].view(world_size, active_n, 8, group_bytes).permute(1, 2, 0, 3).contiguous()
    dst_view = dst_u8.view(max_superpages, 8, world_size, group_bytes)
    dst_view[s0 : s0 + active_n].copy_(src_view)


class PreparedDCPKVReconstruct:
    """Zero-SM Active-KV / index-page reconstructor for ``C=1`` DCP=3 prefill.

    Packs rank-local physical pages for active superpages into a small contiguous staging
    buffer, exchanges across ranks via ``DmaAllReduce.all_gather_to_dst`` (0 SMs, reuses
    existing ``prefill_collective`` with 0 MiB new PeerStorage), and un-interleaves
    ``GROUP_TOKENS=16`` chunks into a flat linear ``pool0`` buffer for untiled
    ``PreparedCompressedMLA`` / local ``PreparedMXFP4Indexer``.
    """

    def __init__(
        self,
        *,
        max_superpages: int,
        ratio: int,
        record_bytes: int,
        world_size: int,
        runtime,
        session,
        coordinator,
        name: str,
        device,
        half_tokens: int = 0,
        examples=None,
    ) -> None:
        self.max_superpages = int(max_superpages)
        self.ratio = int(ratio)
        self.record_bytes = int(record_bytes)
        self.world_size = int(world_size)
        self.page_tokens = LOCAL_PAGE_TOKENS * self.world_size
        self.local_page_records = local_page_records_for_ratio(self.ratio)
        self.group_records = group_records_for_ratio(self.ratio)
        self.local_page_bytes = self.local_page_records * self.record_bytes
        self.group_bytes = self.group_records * self.record_bytes
        if self.local_page_bytes % 16 != 0 or self.group_bytes % 4 != 0:
            raise ValueError(
                f"DCP reconstruct requires 16B-aligned local_page_bytes ({self.local_page_bytes}) "
                f"and 4B-aligned group_bytes ({self.group_bytes})"
            )
        if self.record_bytes == NVFP4_LATENT_RECORD_BYTES:
            self.dst_shape = (
                dcp_recon_latent_pages(self.max_superpages, self.ratio, self.world_size),
                DCP_GATHER_INDEXED_PAGE_SIZE * self.record_bytes,
            )
        else:
            self.dst_shape = (
                dcp_recon_index_pages(self.max_superpages, self.world_size),
                self.local_page_records * self.record_bytes,
            )
        shard_cap = int(getattr(runtime, "shard_capacity", DCP_RECON_MAX_CHUNK_BYTES))
        max_chunk_bytes = min(shard_cap, DCP_RECON_MAX_CHUNK_BYTES)
        chunk_sp = min(self.max_superpages, max(1, max_chunk_bytes // self.local_page_bytes))
        chunks: list[tuple[int, int]] = []
        base = 0
        while base < self.max_superpages:
            n_sp = min(chunk_sp, self.max_superpages - base)
            chunks.append((base, n_sp))
            base += n_sp
        self.full_chunks = tuple(chunks)
        ht = int(half_tokens)
        self.half_b_sp = (
            min(self.max_superpages, (ht + self.page_tokens - 1) // self.page_tokens + 2)
            if ht > 0
            else 0
        )
        hb_chunks: list[tuple[int, int]] = []
        hb_base = 0
        while hb_base < self.half_b_sp:
            n_sp = min(chunk_sp, self.half_b_sp - hb_base)
            hb_chunks.append((hb_base, n_sp))
            hb_base += n_sp
        self.half_b_chunks = tuple(hb_chunks)
        self.is_dynamic_p2p = bool(getattr(runtime, "DYNAMIC_DCP_KV_RECONSTRUCT", False))
        self._dynamic_op: _DynamicReconOp | None = None
        self._ag_ops: dict[int, _ReconAllGatherOp] = {}
        if self.is_dynamic_p2p:
            self._dynamic_op = _DynamicReconOp(
                max_superpages=self.max_superpages,
                local_page_bytes=self.local_page_bytes,
                group_bytes=self.group_bytes,
                runtime=runtime,
                session=session,
                device=device,
            )
        else:
            unique_sizes = sorted({n for _, n in self.full_chunks} | {n for _, n in self.half_b_chunks})
            for sz in unique_sizes:
                self._ag_ops[sz] = _ReconAllGatherOp(
                    chunk_sp=sz,
                    local_page_bytes=self.local_page_bytes,
                    world_size=self.world_size,
                    runtime=runtime,
                    session=session,
                    coordinator=coordinator,
                    name=f"{name}.ag_{sz}",
                    device=device,
                    examples=examples,
                )

    def _run_window(
        self,
        cache: torch.Tensor,
        page_table: torch.Tensor,
        dst: torch.Tensor,
        *,
        start_sp: torch.Tensor,
        end_sp: torch.Tensor,
        base_offset: int,
        n_sp: int,
        dependencies: tuple[torch.Tensor, ...] = (),
    ) -> torch.Tensor:
        dev = cache.device
        send_u8 = torch.empty((n_sp, self.local_page_bytes), dtype=torch.uint8, device=dev)
        recv_u8 = torch.empty((self.world_size, n_sp, self.local_page_bytes), dtype=torch.uint8, device=dev)
        if dev.type == "cuda" and _dcp_pack_pages_kernel is not None:
            torch.library.wrap_triton(_dcp_pack_pages_kernel)[(n_sp,)](
                cache.view(torch.int32),
                page_table[0],
                send_u8.view(torch.int32),
                start_sp,
                end_sp,
                BASE_OFFSET=int(base_offset),
                PAGE_I32=self.local_page_bytes // 4,
                MAX_SUPERPAGES=self.max_superpages,
                BLOCK_I32=1024,
                num_warps=8,
            )
        else:
            _dcp_pack_pages_cpu(
                cache,
                page_table,
                send_u8,
                start_sp,
                end_sp,
                base_offset=base_offset,
                max_superpages=self.max_superpages,
            )
        ag_op = self._ag_ops[n_sp]
        send_bf16 = send_u8.view(torch.bfloat16)
        recv_bf16 = recv_u8.view(torch.bfloat16)
        _dcp_recon_all_gather_op(send_bf16, recv_bf16, [*dependencies, send_bf16], ag_op.handle)
        if dev.type == "cuda" and _dcp_uninterleave_pages_kernel is not None:
            group_i32 = self.group_bytes // 4
            block_i32 = 256 if group_i32 <= 256 else 512
            torch.library.wrap_triton(_dcp_uninterleave_pages_kernel)[(n_sp * 8 * self.world_size,)](
                recv_u8.view(torch.int32),
                dst.view(torch.int32),
                start_sp,
                end_sp,
                BASE_OFFSET=int(base_offset),
                CHUNK_SP=n_sp,
                WORLD_SIZE=self.world_size,
                GROUP_I32=group_i32,
                MAX_SUPERPAGES=self.max_superpages,
                BLOCK_I32=block_i32,
                num_warps=4,
            )
        else:
            _dcp_uninterleave_pages_cpu(
                recv_u8,
                dst,
                start_sp,
                end_sp,
                base_offset=base_offset,
                world_size=self.world_size,
                group_bytes=self.group_bytes,
                max_superpages=self.max_superpages,
            )
        return recv_bf16

    def reconstruct_full(
        self,
        cache: torch.Tensor,
        page_table: torch.Tensor,
        positions: torch.Tensor,
        dst: torch.Tensor,
        *,
        dependencies: tuple[torch.Tensor, ...] = (),
    ) -> torch.Tensor:
        """Reconstruct all active superpages ``[0, end_sp)`` into linear ``dst``."""
        dev = cache.device
        has_live = (positions >= 0).any()
        max_pos = positions.clamp_min(0).to(torch.int64).amax()
        end_sp = torch.where(
            has_live,
            (torch.div(max_pos, self.page_tokens, rounding_mode="trunc") + 1).clamp(0, self.max_superpages),
            torch.zeros((), dtype=torch.int64, device=dev),
        ).to(torch.int32).view(1)
        start_sp = torch.zeros((1,), dtype=torch.int32, device=dev)
        if self.is_dynamic_p2p and self._dynamic_op is not None:
            _dcp_kv_reconstruct_dynamic_op(
                cache,
                page_table,
                dst,
                start_sp,
                end_sp,
                [*dependencies, cache, page_table, start_sp, end_sp],
                self._dynamic_op.handle,
            )
            return dst
        prev_deps = tuple(dependencies)
        for base_sp, n_sp in self.full_chunks:
            recv_dep = self._run_window(
                cache,
                page_table,
                dst,
                start_sp=start_sp,
                end_sp=end_sp,
                base_offset=base_sp,
                n_sp=n_sp,
                dependencies=prev_deps,
            )
            prev_deps = (dst, recv_dep)
        return dst

    def reconstruct_half_b(
        self,
        cache: torch.Tensor,
        page_table: torch.Tensor,
        positions_b: torch.Tensor,
        dst: torch.Tensor,
        *,
        dependencies: tuple[torch.Tensor, ...] = (),
    ) -> torch.Tensor:
        """Incrementally reconstruct only Half B's superpage window into linear ``dst``."""
        if self.half_b_sp <= 0:
            return self.reconstruct_full(cache, page_table, positions_b, dst, dependencies=dependencies)
        dev = cache.device
        live_b = positions_b >= 0
        has_live = live_b.any()
        big_pos = torch.full_like(positions_b, 1 << 30, dtype=torch.int64)
        min_pos_b = torch.where(live_b, positions_b.to(torch.int64), big_pos).amin()
        max_pos_b = positions_b.clamp_min(0).to(torch.int64).amax()
        raw_start = torch.div((min_pos_b - 1).clamp_min(0), self.page_tokens, rounding_mode="trunc")
        zero64 = torch.zeros((), dtype=torch.int64, device=dev)
        end_sp = torch.where(
            has_live,
            (torch.div(max_pos_b, self.page_tokens, rounding_mode="trunc") + 1).clamp(0, self.max_superpages),
            zero64,
        ).to(torch.int32).view(1)
        if self.is_dynamic_p2p and self._dynamic_op is not None:
            start_sp = torch.where(
                has_live, raw_start.clamp(0, self.max_superpages), zero64
            ).to(torch.int32).view(1)
            _dcp_kv_reconstruct_dynamic_op(
                cache,
                page_table,
                dst,
                start_sp,
                end_sp,
                [*dependencies, cache, page_table, start_sp, end_sp],
                self._dynamic_op.handle,
            )
            return dst
        max_start = self.max_superpages - self.half_b_sp
        start_sp = torch.where(has_live, raw_start.clamp(0, max_start), zero64).to(torch.int32).view(1)
        prev_deps = tuple(dependencies)
        for base_off, n_sp in self.half_b_chunks:
            recv_dep = self._run_window(
                cache,
                page_table,
                dst,
                start_sp=start_sp,
                end_sp=end_sp,
                base_offset=base_off,
                n_sp=n_sp,
                dependencies=prev_deps,
            )
            prev_deps = (dst, recv_dep)
        return dst


def dcp_reconstruct_reference(
    rank_caches: list[torch.Tensor],
    page_table: torch.Tensor,
    *,
    ratio: int,
    record_bytes: int,
    max_superpages: int,
    active_superpages: int | None = None,
) -> torch.Tensor:
    """Pure-CPU reference active-KV / index-page reconstruction matching ``dcp_local_slots``."""
    world_size = len(rank_caches)
    local_recs = local_page_records_for_ratio(ratio)
    group_recs = group_records_for_ratio(ratio)
    total_recs = max_superpages * world_size * local_recs
    out = torch.zeros((total_recs, record_bytes), dtype=torch.uint8)
    limit = max_superpages if active_superpages is None else min(max_superpages, int(active_superpages))
    pt = page_table[0]
    for sp in range(limit):
        phys = int(pt[sp].item())
        if phys < 0:
            continue
        for r in range(world_size):
            page_recs = rank_caches[r][phys].view(local_recs, record_bytes)
            for cycle in range(8):
                src_slice = page_recs[cycle * group_recs : (cycle + 1) * group_recs]
                dst_rec = sp * (world_size * local_recs) + (cycle * world_size + r) * group_recs
                out[dst_rec : dst_rec + group_recs].copy_(src_slice)
    if record_bytes == NVFP4_LATENT_RECORD_BYTES:
        return out.view(dcp_recon_latent_pages(max_superpages, ratio, world_size), DCP_GATHER_INDEXED_PAGE_SIZE * record_bytes)
    return out.view(dcp_recon_index_pages(max_superpages, world_size), local_recs * record_bytes)


@dataclass(frozen=True)
class DCPContext:
    """Shared Architecture B DCP=3 resources owned by bootstrap and passed into PreparedDecoder."""

    shards: DCPShards
    kv_gather: PCIeDCPKVGather
    topk_512: object  # PCIeDCPTopKOwnerExchange(topk=512)
    topk_2048: object  # PCIeDCPTopKOwnerExchange(topk=2048)
    reduction_runtime: object  # Dedicated PCIe AllReduce for PreparedOwnedRowBroadcast
    coordinator: object
    local_flat_slots: torch.Tensor | None = None
    iq_gather_runtime: object = None  # Dedicated AG-only PCIe DMA runtime for RSA dcp_iq_gather
    owned_extra_runtimes: tuple[object, ...] = ()
    recon_runtime: object = None  # Shared prefill_collective (DmaAllReduce) for zero-SM Active-KV reconstruct
    identity_page_table: torch.Tensor | None = None  # [1, max_superpages * world] int32 for linear MXFP4 indexer
    _blk_hoist_cache: dict = field(default_factory=dict, repr=False, compare=False, hash=False)

    def get_or_alloc_blk_ws(self, rows: int, tile_rows: int, device) -> dict[str, torch.Tensor]:
        """Return shared persistent workspace slices for hoisted ``L20 dcp_topk_2048`` on ``ds41-dcp-blk``.

        All serving graphs execute serially, so one shared persistent buffer pool (~5.5 MiB for
        cap_rows=128) covers decode, verify, and suffix128 with zero per-graph overhead and zero
        transient allocations inside the side-stream task.
        """
        from ignition.preparation.persistent import persistent_empty
        from ignition.preparation.tensor_metadata import record_numeric_tensor

        rows_i = int(rows)
        tile_i = int(tile_rows)
        ws = self._blk_hoist_cache.get("ws")
        if (
            ws is None
            or int(ws["in_idx"].shape[0]) < rows_i
            or int(ws["tile_global_ids"].shape[0]) < tile_i
        ):
            cap_rows = max(rows_i, 128)
            cap_tile = max(tile_i, int(self.topk_2048.max_rows) if self.topk_2048 is not None else tile_i)
            ws = {
                "in_idx": persistent_empty((cap_rows, DCP_BLOCK_TOPK), torch.int32, device),
                "in_sc": persistent_empty((cap_rows, DCP_BLOCK_TOPK), torch.float32, device),
                "in_active": persistent_empty((cap_rows,), torch.bool, device),
                "in_lengths": persistent_empty((cap_rows,), torch.int32, device),
                "global_blocks": persistent_empty((cap_rows, DCP_BLOCK_TOPK), torch.int32, device),
                "tile_global_ids": persistent_empty((cap_tile, DCP_BLOCK_TOPK), torch.int32, device),
                "tile_scores": persistent_empty((cap_tile, DCP_BLOCK_TOPK), torch.float32, device),
                "tile_send": persistent_empty((cap_tile, DCP_BLOCK_TOPK * 4), torch.bfloat16, device),
                "tile_received": persistent_empty((cap_tile, DCP_BLOCK_TOPK * 4), torch.bfloat16, device),
                "tile_active": persistent_empty((cap_tile,), torch.bool, device),
                "tile_out": persistent_empty((cap_tile, DCP_BLOCK_TOPK), torch.int32, device),
            }
            for t in ws.values():
                record_numeric_tensor(t)
            self._blk_hoist_cache["ws"] = ws
        return {
            "in_idx": ws["in_idx"][:rows_i],
            "in_sc": ws["in_sc"][:rows_i],
            "in_active": ws["in_active"][:rows_i],
            "in_lengths": ws["in_lengths"][:rows_i],
            "global_blocks": ws["global_blocks"][:rows_i],
            "tile_global_ids": ws["tile_global_ids"][:tile_i],
            "tile_scores": ws["tile_scores"][:tile_i],
            "tile_send": ws["tile_send"][:tile_i],
            "tile_received": ws["tile_received"][:tile_i],
            "tile_active": ws["tile_active"][:tile_i],
            "tile_out": ws["tile_out"][:tile_i],
        }

    @property
    def degree(self) -> int:
        return self.shards.world

    @property
    def page_tokens(self) -> int:
        return self.shards.page_tokens

    @property
    def max_gather_rows(self) -> int:
        return int(self.kv_gather.max_rows)

    def capture_adapter(self) -> _KVGatherCaptureAdapter:
        return _KVGatherCaptureAdapter(self.kv_gather)

    def capture_collectives(self) -> tuple[object, ...]:
        return (self.capture_adapter(), *self.owned_extra_runtimes)

    def close_resources(self) -> tuple[object, ...]:
        return (self.kv_gather, self.topk_512, self.topk_2048, *self.owned_extra_runtimes)


def dcp_topk_merge_reference(
    rank_local_indices: list[torch.Tensor],
    rank_local_scores: list[torch.Tensor],
    *,
    world_size: int,
    group_records: int,
    topk: int,
) -> torch.Tensor:
    """Pure-CPU exact multi-rank top-k merge matching ``PreparedDCPTopK`` semantics."""
    if len(rank_local_indices) != world_size or len(rank_local_scores) != world_size:
        raise ValueError("rank inputs must match world_size")
    global_ids_list = [
        local_to_global_dcp_index(idx, r, world_size, group_records)
        for r, idx in enumerate(rank_local_indices)
    ]
    all_ids = torch.cat(global_ids_list, dim=1)  # [rows, world * topk]
    all_scores = torch.cat(
        [
            torch.where(gid >= 0, sc.to(torch.float32), -float("inf"))
            for gid, sc in zip(global_ids_list, rank_local_scores, strict=True)
        ],
        dim=1,
    )
    rows = int(all_ids.shape[0])
    out = torch.full((rows, topk), -1, dtype=torch.int32, device=all_ids.device)
    for row in range(rows):
        valid = all_ids[row] >= 0
        v_ids = all_ids[row][valid]
        v_sc = all_scores[row][valid]
        n_valid = int(v_ids.numel())
        if n_valid == 0:
            continue
        k_take = min(topk, n_valid)
        # Break ties deterministically by lower global index after descending score.
        order = sorted(
            range(n_valid),
            key=lambda i: (-float(v_sc[i].item()), int(v_ids[i].item())),
        )[:k_take]
        out[row, :k_take] = torch.tensor(
            [int(v_ids[i].item()) for i in order], dtype=torch.int32, device=all_ids.device
        )
    return out


__all__ = [
    "DCPContext",
    "DCPShards",
    "DCP_BLOCK_SIZE",
    "DCP_BLOCK_TOPK",
    "DCP_GATHER_INDEXED_PAGE_SIZE",
    "DCP_GATHER_MAX_ROWS",
    "DCP_GROUP_BLOCKS",
    "DCP_IQ_GATHER_MAX_SHARD_ROWS",
    "DCP_PREFILL_TILE_ROWS",
    "DCP_RECON_MAX_CHUNK_BYTES",
    "DCP_RECON_MIN_TOKENS",
    "DCP_RECON_R1_MAX_SUPERPAGES",
    "dcp_recon_r1_max_superpages",
    "DCP_RSA_TILE_ROWS",
    "DCP_TOPK",
    "GROUP_TOKENS",
    "INDEX_RECORD_BYTES",
    "LOCAL_PAGE_TOKENS",
    "NVFP4_LATENT_RECORD_BYTES",
    "PreparedDCPKVGather",
    "PreparedDCPKVReconstruct",
    "PreparedDCPTopK",
    "align_dcp_context",
    "as_compressed_mla_kv_view",
    "dcp_force_newest_rows",
    "dcp_global_record_counts",
    "dcp_local_record_counts",
    "dcp_local_slots",
    "dcp_recon_index_pages",
    "dcp_recon_latent_pages",
    "dcp_reconstruct_reference",
    "dcp_tile_rows",
    "dcp_topk_merge_reference",
    "filter_expand_dcp_blocks",
    "filter_expand_dcp_blocks_tensor",
    "global_to_local_dcp_index",
    "group_records_for_ratio",
    "kv_gather_reference",
    "local_page_records_for_ratio",
    "local_to_global_dcp_index",
    "local_to_global_dcp_index_tensor",
    "page_tokens_for_dcp",
    "tokens_per_record_for_dcp",
]
