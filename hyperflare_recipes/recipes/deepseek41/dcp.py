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
from dataclasses import dataclass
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
DCP_PREFILL_TILE_ROWS = 256
DCP_RSA_TILE_ROWS = 128  # 128 * 3 = 384 rows => 108 MiB ping-pong Memory::Peer scratch
DCP_GATHER_MAX_ROWS = DCP_RSA_TILE_ROWS * 3
DCP_IQ_GATHER_MAX_SHARD_ROWS = 1024  # 1024 * 1152 * 2 B = 2.25 MiB/shard (~4.5 MiB AG-only DMA slab)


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


def page_tokens_for_dcp(dcp_degree: int) -> int:
    """Return logical superpage token span: 128 when DCP=1, 384 when DCP=3."""
    degree = int(dcp_degree)
    if degree not in (1, 3):
        raise ValueError(f"DeepSeek V4.1 DCP degree must be 1 or 3, got {dcp_degree!r}")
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
    if d not in (1, 3):
        raise ValueError(f"DeepSeek V4.1 DCP degree must be 1 or 3, got {dcp_degree!r}")
    return r * d


@dataclass(frozen=True)
class DCPShards:
    """Rank-local DCP shard descriptor with device rank tensor for rank-agnostic AOT compilation."""

    rank: int = 0
    world: int = 1
    index: torch.Tensor | None = None

    def __post_init__(self) -> None:
        if self.world not in (1, 3) or not 0 <= self.rank < self.world:
            raise ValueError(
                f"DeepSeek V4.1 DCP requires world in (1, 3) and 0 <= rank < world, "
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

    @classmethod
    def on(cls, rank: int, world: int, device) -> "DCPShards":
        idx = (
            torch.tensor([int(rank)], dtype=torch.int64, device=device)
            if int(world) > 1
            else None
        )
        return cls(rank=int(rank), world=int(world), index=idx)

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


def filter_expand_dcp_blocks_tensor(
    global_block_indices: torch.Tensor,
    rank: int | torch.Tensor,
    world_size: int,
    group_blocks: int = DCP_GROUP_BLOCKS,
    *,
    block_size: int = DCP_BLOCK_SIZE,
    local_lengths: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rank-tensor-compatible version of ``b12x.attention.dsa_indexer.filter_expand_dcp_blocks``."""
    if not isinstance(rank, torch.Tensor):
        return filter_expand_dcp_blocks(
            global_block_indices,
            int(rank),
            int(world_size),
            int(group_blocks),
            block_size=int(block_size),
            local_lengths=local_lengths,
            compact=True,
        )
    w = int(world_size)
    gb = int(group_blocks)
    bs = int(block_size)
    rows, num_blocks = global_block_indices.shape
    device = global_block_indices.device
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
    flat_vals = torch.where(exp_valid, expanded.to(torch.int32), -1).reshape(rows, num_blocks * bs)
    flat_mask = exp_valid.reshape(rows, num_blocks * bs)
    # Compact valid entries densely to the front with -1 trailing padding (static-shape, graph-safe).
    width = num_blocks * bs
    counts = flat_mask.sum(dim=1, dtype=torch.int32)
    # Sort descending by validity using stable argsort on int8 mask (1 before 0).
    order = torch.argsort(flat_mask.to(torch.int8), dim=1, descending=True, stable=True)
    compacted = torch.gather(flat_vals, 1, order)
    col = torch.arange(width, dtype=torch.int32, device=device).view(1, width)
    compacted = torch.where(col < counts.unsqueeze(1), compacted, -1)
    return compacted.contiguous(), counts.contiguous()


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
    "DCP_RSA_TILE_ROWS",
    "DCP_TOPK",
    "GROUP_TOKENS",
    "LOCAL_PAGE_TOKENS",
    "NVFP4_LATENT_RECORD_BYTES",
    "PreparedDCPKVGather",
    "PreparedDCPTopK",
    "align_dcp_context",
    "as_compressed_mla_kv_view",
    "dcp_force_newest_rows",
    "dcp_local_record_counts",
    "dcp_local_slots",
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
