# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Grouped-superpage Decode Context Parallelism (DCP in {2, 3, 4}) geometry for DeepSeek-V4.1 Flash.

This module implements the pure geometry, sharding descriptors, and block-expansion
helpers for grouped-superpage DCP across ``D`` in ``{2, 3, 4}`` ranks:

- Each logical superpage spans ``PAGE_TOKENS = 128 * D`` global tokens
  (``LOCAL_PAGE_TOKENS = 128`` local tokens per rank).
- Intra-superpage interleaving uses ``GROUP_TOKENS = 16`` tokens per chunk
  (cycle = ``16 * D`` tokens), assigning global token ``t`` to rank
  ``(t // 16) % D``. This keeps both ``ratio=2`` token pairs ``(2k, 2k+1)``
  (``8`` records/chunk) and ``L20``'s 8-record hierarchical candidate blocks
  (``2`` aligned blocks/chunk) within one rank.
- ``DCPShards`` holds rank-local and subgroup rank tensors for rank-agnostic AOT
  compilation, and ``filter_expand_dcp_blocks_tensor`` filters and compacts global
  block indices into rank-local candidate records (backed on CUDA by a Triton
  prefix-sum compaction kernel).
- Pure-PyTorch reference helpers ``local_to_global_dcp_index``,
  ``global_to_local_dcp_index``, and ``filter_expand_dcp_blocks`` are defined
  directly in this module without importing external ``b12x`` DCP helpers.

Planned runtime integration (designed, not implemented): rank-local ``KV_PAGES``
with cross-rank top-k merge, selected NVFP4 KV gather into peer scratch, and
active-KV prefill reconstruction feeding the 38 MLA consumer layers across the
4 KV-source layers (L2, L8, L14 at ``ratio=2``; L20 at ``ratio=1``) and 8
index-source layers (L2, L8, L14, L20, L24, L28, L32, L36).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.fx.experimental.proxy_tensor import get_proxy_mode


def local_to_global_dcp_index(
    local_indices: torch.Tensor,
    rank: int,
    world_size: int,
    group_records: int,
) -> torch.Tensor:
    """Map rank-local record/block indices to global DCP indices (preserving < 0 as -1)."""
    rank = int(rank)
    world_size = int(world_size)
    group_records = int(group_records)
    if world_size < 1:
        raise ValueError(f"world_size must be positive, got {world_size}")
    if not 0 <= rank < world_size:
        raise ValueError(f"rank {rank} out of range for world_size={world_size}")
    if group_records < 1:
        raise ValueError(f"group_records must be positive, got {group_records}")
    if local_indices.dtype not in (torch.int32, torch.int64):
        raise TypeError(f"local_indices must be int32 or int64, got {local_indices.dtype}")
    valid = local_indices >= 0
    safe = torch.where(valid, local_indices.to(torch.int64), torch.zeros_like(local_indices, dtype=torch.int64))
    group = torch.div(safe, group_records, rounding_mode="trunc")
    rem = safe - group * group_records
    global_idx = (group * world_size + rank) * group_records + rem
    return torch.where(
        valid,
        global_idx.to(local_indices.dtype),
        torch.full_like(local_indices, -1),
    )


def global_to_local_dcp_index(
    global_indices: torch.Tensor,
    rank: int,
    world_size: int,
    group_records: int,
) -> torch.Tensor:
    """Filter global DCP indices to ``rank`` and map to rank-local indices (-1 if unowned/invalid)."""
    rank = int(rank)
    world_size = int(world_size)
    group_records = int(group_records)
    if world_size < 1:
        raise ValueError(f"world_size must be positive, got {world_size}")
    if not 0 <= rank < world_size:
        raise ValueError(f"rank {rank} out of range for world_size={world_size}")
    if group_records < 1:
        raise ValueError(f"group_records must be positive, got {group_records}")
    if global_indices.dtype not in (torch.int32, torch.int64):
        raise TypeError(f"global_indices must be int32 or int64, got {global_indices.dtype}")
    valid = global_indices >= 0
    safe = torch.where(valid, global_indices.to(torch.int64), torch.zeros_like(global_indices, dtype=torch.int64))
    global_group = torch.div(safe, group_records, rounding_mode="trunc")
    owned = valid & ((global_group % world_size) == rank)
    cycle = torch.div(global_group, world_size, rounding_mode="trunc")
    rem = safe - global_group * group_records
    local_idx = cycle * group_records + rem
    return torch.where(
        owned,
        local_idx.to(global_indices.dtype),
        torch.full_like(global_indices, -1),
    )


def filter_expand_dcp_blocks(
    global_block_indices: torch.Tensor,
    rank: int,
    world_size: int,
    group_blocks: int = 2,
    *,
    block_size: int = 8,
    local_lengths: torch.Tensor | None = None,
    compact: bool = True,
    out_indices: torch.Tensor | None = None,
    out_lengths: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Filter global block IDs owned by ``rank`` and expand ``block_size``x."""
    rank = int(rank)
    world_size = int(world_size)
    gb = int(group_blocks)
    bs = int(block_size)
    if global_block_indices.ndim != 2:
        raise ValueError(
            f"global_block_indices must be 2D [rows, num_blocks], got shape {tuple(global_block_indices.shape)}"
        )
    if gb < 1 or bs < 1:
        raise ValueError(
            f"group_blocks ({group_blocks}) and block_size ({block_size}) must be positive"
        )
    if gb * bs != GROUP_TOKENS:
        raise ValueError(f"group_blocks * block_size ({gb * bs}) must equal GROUP_TOKENS ({GROUP_TOKENS})")
    group_blocks = gb
    block_size = bs
    rows, num_blocks = (int(v) for v in global_block_indices.shape)
    out_width = num_blocks * block_size
    device = global_block_indices.device
    local_blocks = global_to_local_dcp_index(
        global_block_indices.to(torch.int64),
        rank=rank,
        world_size=world_size,
        group_records=group_blocks,
    )
    valid_block = local_blocks >= 0
    offsets = torch.arange(block_size, device=device, dtype=torch.int64).view(1, 1, block_size)
    expanded = (local_blocks.unsqueeze(-1) * block_size + offsets).reshape(rows, out_width)
    valid_rec = valid_block.unsqueeze(-1).expand(rows, num_blocks, block_size).reshape(rows, out_width)
    if local_lengths is not None:
        valid_rec = valid_rec & (expanded < local_lengths.to(torch.int64).unsqueeze(1))
    neg_one = torch.full((1, 1), -1, dtype=torch.int32, device=device)
    expanded_i32 = torch.where(valid_rec, expanded.to(torch.int32), neg_one)
    counts = valid_rec.sum(dim=1, dtype=torch.int32)
    result_indices = (
        torch.full((rows, out_width), -1, dtype=torch.int32, device=device)
        if out_indices is None
        else out_indices
    )
    if out_lengths is None:
        result_lengths = counts
    else:
        out_lengths.copy_(counts)
        result_lengths = out_lengths
    if not compact:
        result_indices.copy_(expanded_i32)
        return result_indices, result_lengths
    if out_width > 0 and rows > 0:
        valid_pos = torch.cumsum(valid_rec.to(torch.int64), dim=1) - 1
        invalid_pos = (
            counts.to(torch.int64).unsqueeze(1)
            + torch.cumsum((~valid_rec).to(torch.int64), dim=1)
            - 1
        )
        dst_pos = torch.where(valid_rec, valid_pos, invalid_pos)
        result_indices.scatter_(1, dst_pos, expanded_i32)
    else:
        result_indices.fill_(-1)
    return result_indices, result_lengths


LOCAL_PAGE_TOKENS = 128
GROUP_TOKENS = 16
DCP_TOPK = 512
DCP_BLOCK_TOPK = 2048
DCP_BLOCK_SIZE = 8
DCP_GROUP_BLOCKS = GROUP_TOKENS // DCP_BLOCK_SIZE  # 2 aligned 8-record blocks per chunk
DCP_GATHER_INDEXED_PAGE_SIZE = 64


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



def dcp_global_record_counts(positions: torch.Tensor, ratio: int) -> torch.Tensor:
    """Return int32 global compressed record counts ``(pos + 1) // ratio`` (0 for inactive rows)."""
    r = int(ratio)
    if r not in (1, 2):
        raise ValueError(f"DeepSeek V4.1 compression ratio must be 1 or 2, got {ratio!r}")
    live = positions >= 0
    safe = positions.clamp_min(0).to(torch.int64)
    return torch.where(live, torch.div(safe + 1, r, rounding_mode="trunc"), 0).to(torch.int32)


def dcp_recon_latent_pages(max_superpages: int, ratio: int, world_size: int) -> int:
    """Return number of 64-record linear NVFP4 pages needed to reconstruct ``max_superpages``."""
    mp = int(max_superpages)
    w = int(world_size)
    if mp < 0:
        raise ValueError(f"max_superpages must be non-negative, got {max_superpages!r}")
    if w != 1 and w not in SUPPORTED_DCP_DEGREES:
        raise ValueError(f"DeepSeek V4.1 DCP degree must be 1, 2, 3, or 4, got {world_size!r}")
    total_recs = mp * w * local_page_records_for_ratio(ratio)
    return total_recs // DCP_GATHER_INDEXED_PAGE_SIZE


def dcp_recon_index_pages(max_superpages: int, world_size: int) -> int:
    """Return number of ``(128 // ratio)``-record linear MXFP4 index pages for ``max_superpages``."""
    mp = int(max_superpages)
    w = int(world_size)
    if mp < 0:
        raise ValueError(f"max_superpages must be non-negative, got {max_superpages!r}")
    if w != 1 and w not in SUPPORTED_DCP_DEGREES:
        raise ValueError(f"DeepSeek V4.1 DCP degree must be 1, 2, 3, or 4, got {world_size!r}")
    return mp * w


SUPPORTED_DCP_DEGREES = (2, 3, 4)


def dcp_recon_r1_max_superpages(dcp_degree: int) -> int:
    """Return max superpages for ratio=1 active-KV reconstruction (~72 MiB latent <= 262K ctx)."""
    degree = int(dcp_degree)
    if degree == 2:
        return 1024  # 1024 * 256 = 262,144 tokens (72 MiB latent)
    if degree == 3:
        return 683  # 683 * 384 = 262,272 tokens (72 MiB latent)
    if degree == 4:
        return 512  # 512 * 512 = 262,144 tokens (72 MiB latent)
    raise ValueError(f"unsupported DCP degree for r=1 prefill reconstruction: {dcp_degree!r} (expected 2, 3, or 4)")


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
        if (w != 1 and w not in SUPPORTED_DCP_DEGREES) or not 0 <= r < w:
            raise ValueError(
                f"DeepSeek V4.1 DCP requires world in (1, 2, 3, 4) and 0 <= rank < world, "
                f"got rank={r}, world={w}"
            )
        if tp_world is not None:
            tp_w = int(tp_world)
            if tp_w < w or tp_w % w != 0:
                raise ValueError(
                    f"DeepSeek V4.1 DCP requires tp_world >= world and tp_world % world == 0, "
                    f"got tp_world={tp_w}, world={w}"
                )
        else:
            tp_w = None
        if global_rank is not None:
            gr = int(global_rank)
            upper = w if tp_w is None else tp_w
            if not 0 <= gr < upper:
                raise ValueError(
                    f"DeepSeek V4.1 DCP requires 0 <= global_rank < {upper}, got global_rank={gr}"
                )
            if gr % w != r:
                raise ValueError(
                    f"DeepSeek V4.1 DCP requires rank == global_rank % world, "
                    f"got rank={r}, global_rank={gr}, world={w}"
                )
        elif w > 1 and tp_w is not None and tp_w > w:
            raise ValueError(
                "DeepSeek V4.1 sub-group DCP (1 < world < tp_world) requires explicit global_rank"
            )
        else:
            gr = r
        dev = torch.device(device)
        idx = torch.tensor([r], dtype=torch.int64, device=dev) if w > 1 else None
        grp_ranks = None
        if w > 1 and tp_w is not None and tp_w > w:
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


def _validate_dcp_rank(rank: int | torch.Tensor, world_size: int) -> int | torch.Tensor:
    """Validate scalar int or 1-element int32/int64 rank tensor without device sync."""
    if isinstance(rank, torch.Tensor):
        if rank.numel() != 1 or rank.dtype not in (torch.int32, torch.int64):
            raise ValueError(
                f"rank tensor must be 1-element int32/int64, got {rank.dtype} {tuple(rank.shape)}"
            )
        return rank
    r = int(rank)
    if not 0 <= r < world_size:
        raise ValueError(f"rank {r} out of range for world_size={world_size}")
    return r


def dcp_local_record_counts(
    global_lengths: torch.Tensor,
    rank: int | torch.Tensor,
    world_size: int,
    group_records: int,
) -> torch.Tensor:
    """Count locally-owned records among global records ``[0, max(global_lengths, 0))``."""
    w = int(world_size)
    g = int(group_records)
    if w < 1 or g < 1:
        raise ValueError(f"world_size ({world_size}) and group_records ({group_records}) must be positive")
    validated_rank = _validate_dcp_rank(rank, w)
    gl = global_lengths.clamp_min(0).to(torch.int64)
    if w == 1:
        return gl.to(torch.int32)
    span = g * w
    r = (
        validated_rank.reshape(()).to(dtype=torch.int64, device=gl.device)
        if isinstance(validated_rank, torch.Tensor)
        else validated_rank
    )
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
    if w < 1 or g < 1:
        raise ValueError(f"world_size ({world_size}) and group_tokens ({group_tokens}) must be positive")
    validated_rank = _validate_dcp_rank(rank, w)
    live = positions >= 0
    if w == 1:
        return live.to(torch.int32)
    safe_pos = positions.clamp_min(0).to(torch.int64)
    r = (
        validated_rank.reshape(()).to(dtype=torch.int64, device=positions.device)
        if isinstance(validated_rank, torch.Tensor)
        else validated_rank
    )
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
    if w != 1 and w not in SUPPORTED_DCP_DEGREES:
        raise ValueError(f"DeepSeek V4.1 DCP degree must be 1, 2, 3, or 4, got {world_size!r}")
    if r_comp not in (1, 2):
        raise ValueError(f"DeepSeek V4.1 compression ratio must be 1 or 2, got {ratio!r}")
    validated_rank = _validate_dcp_rank(rank, w)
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
    r_val = (
        validated_rank.reshape(()).to(dtype=torch.int64, device=positions.device)
        if isinstance(validated_rank, torch.Tensor)
        else validated_rank
    )
    owned = live & (owner == r_val)
    return torch.where(owned, page_l * local_page_recs + local_rec, -1)


def local_to_global_dcp_index_tensor(
    local_indices: torch.Tensor,
    rank: int | torch.Tensor,
    world_size: int,
    group_records: int,
) -> torch.Tensor:
    """Rank-tensor-compatible version of ``local_to_global_dcp_index``."""
    if not isinstance(rank, torch.Tensor):
        return local_to_global_dcp_index(local_indices, int(rank), int(world_size), int(group_records))
    w = int(world_size)
    g = int(group_records)
    if w < 1:
        raise ValueError(f"world_size must be positive, got {w}")
    validated_rank = _validate_dcp_rank(rank, w)
    if g < 1:
        raise ValueError(f"group_records must be positive, got {g}")
    if local_indices.dtype not in (torch.int32, torch.int64):
        raise TypeError(f"local_indices must be int32 or int64, got {local_indices.dtype}")
    valid = local_indices >= 0
    safe = torch.where(valid, local_indices.to(torch.int64), torch.zeros_like(local_indices, dtype=torch.int64))
    group = torch.div(safe, g, rounding_mode="trunc")
    rem = safe - group * g
    r = validated_rank.reshape(()).to(dtype=torch.int64, device=local_indices.device)
    global_idx = (group * w + r) * g + rem
    return torch.where(valid, global_idx.to(local_indices.dtype), torch.full_like(local_indices, -1))


def warmup_filter_expand_dcp_blocks_triton(
    device: torch.device | str,
    world_size: int,
    group_blocks: int = DCP_GROUP_BLOCKS,
    *,
    block_size: int = DCP_BLOCK_SIZE,
    has_local_len: bool = True,
    rows: int = 1,
    num_blocks: int = DCP_BLOCK_TOPK,
    gbi_dtype: torch.dtype = torch.int32,
    local_lengths_dtype: torch.dtype = torch.int32,
):
    """Pre-compile and initialize ``_dcp_filter_expand_compact_kernel`` before CUDA graph capture."""
    w = int(world_size)
    gb = int(group_blocks)
    bs = int(block_size)
    rows_i = int(rows)
    num_blocks_i = int(num_blocks)
    if w < 1 or gb < 1 or bs < 1 or (bs & (bs - 1)) != 0 or bs > 32:
        raise ValueError(
            f"world_size ({world_size}) and group_blocks ({group_blocks}) must be positive, "
            f"and block_size ({block_size}) must be a power of two <= 32"
        )
    if gb * bs != GROUP_TOKENS:
        raise ValueError(f"group_blocks * block_size ({gb * bs}) must equal GROUP_TOKENS ({GROUP_TOKENS})")
    if rows_i < 1 or num_blocks_i < 1:
        raise ValueError(f"rows ({rows}) and num_blocks ({num_blocks}) must be positive")
    width = num_blocks_i * bs
    if width > (1 << 31) - 1:
        raise ValueError(f"expanded candidate width ({width}) exceeds int32 range")
    if gbi_dtype not in (torch.int32, torch.int64):
        raise ValueError(f"gbi_dtype must be torch.int32 or torch.int64, got {gbi_dtype}")
    if local_lengths_dtype not in (torch.int32, torch.int64):
        raise ValueError(
            f"local_lengths_dtype must be torch.int32 or torch.int64, got {local_lengths_dtype}"
        )
    dev = torch.device(device)
    if dev.type != "cuda" or _dcp_filter_expand_compact_kernel is None:
        return None
    from ignition.preparation.triton import warmup_triton

    gbi = torch.empty((rows_i, num_blocks_i), dtype=gbi_dtype, device=dev)
    rank_t = torch.zeros((1,), dtype=torch.int64, device=dev)
    len_t = torch.empty((rows_i,), dtype=local_lengths_dtype, device=dev) if has_local_len else gbi
    out = torch.empty((rows_i, width), dtype=torch.int32, device=dev)
    counts = torch.empty((rows_i,), dtype=torch.int32, device=dev)
    compiled = warmup_triton(
        _dcp_filter_expand_compact_kernel,
        (gbi, rank_t, len_t, out, counts, num_blocks_i, gbi.stride(0), out.stride(0)),
        (rows_i,),
        WORLD=w,
        GB=gb,
        BS=bs,
        HAS_LOCAL_LEN=bool(has_local_len),
        BLOCK_B=256,
        FILL_BLK=1024,
        num_warps=8,
    )
    init_handles = getattr(compiled, "_init_handles", None)
    if callable(init_handles):
        init_handles()
    return compiled


def filter_expand_dcp_blocks_tensor(
    global_block_indices: torch.Tensor,
    rank: int | torch.Tensor,
    world_size: int,
    group_blocks: int = DCP_GROUP_BLOCKS,
    *,
    block_size: int = DCP_BLOCK_SIZE,
    local_lengths: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rank-tensor-compatible version of ``filter_expand_dcp_blocks``.

    On CUDA with power-of-2 ``block_size <= 32`` (e.g. L20 ``block_size=8``), runs a single
    fused Triton prefix-sum compact kernel (1 CTA/row, zero CUB argsort / 11-kernel overhead)
    with bit-exact ordering parity against ``torch.argsort(..., stable=True)``.
    """
    if global_block_indices.ndim != 2 or global_block_indices.dtype not in (torch.int32, torch.int64):
        raise ValueError(
            "global_block_indices must be a 2D int32/int64 tensor, "
            f"got ndim={global_block_indices.ndim} dtype={global_block_indices.dtype}"
        )
    w = int(world_size)
    gb = int(group_blocks)
    bs = int(block_size)
    if w < 1 or gb < 1 or bs < 1:
        raise ValueError(
            f"world_size ({world_size}), group_blocks ({group_blocks}), and block_size ({block_size}) must be positive"
        )
    if gb * bs != GROUP_TOKENS:
        raise ValueError(f"group_blocks * block_size ({gb * bs}) must equal GROUP_TOKENS ({GROUP_TOKENS})")
    rows, num_blocks = int(global_block_indices.shape[0]), int(global_block_indices.shape[1])
    width = num_blocks * bs
    if width > (1 << 31) - 1:
        raise ValueError(f"expanded candidate width ({width}) exceeds int32 range")
    device = global_block_indices.device
    if local_lengths is not None and (
        local_lengths.ndim != 1
        or int(local_lengths.shape[0]) != rows
        or local_lengths.dtype not in (torch.int32, torch.int64)
        or local_lengths.device != device
    ):
        raise ValueError(
            f"local_lengths must be 1D int32/int64 ({rows},) on {device}, "
            f"got {tuple(local_lengths.shape)} {local_lengths.dtype} on {local_lengths.device}"
        )
    validated_rank = _validate_dcp_rank(rank, w)
    if device.type == "cuda" and (
        torch.compiler.is_compiling()
        or get_proxy_mode() is not None
        or torch.cuda.is_current_stream_capturing()
    ):
        if isinstance(validated_rank, torch.Tensor):
            if validated_rank.device != device:
                raise RuntimeError(
                    "filter_expand_dcp_blocks_tensor requires a device rank tensor during CUDA graph capture or AOT compilation"
                )
        elif w > 1:
            raise RuntimeError(
                "filter_expand_dcp_blocks_tensor requires a device rank tensor during CUDA graph capture or AOT compilation"
            )
    if rows == 0 or num_blocks == 0:
        return (
            torch.full((rows, width), -1, dtype=torch.int32, device=device),
            torch.zeros((rows,), dtype=torch.int32, device=device),
        )
    if (
        device.type == "cuda"
        and _dcp_filter_expand_compact_kernel is not None
        and bs > 0
        and (bs & (bs - 1)) == 0
        and bs <= 32
    ):
        gbi_c = global_block_indices.contiguous()
        if isinstance(validated_rank, torch.Tensor):
            rank_1d = validated_rank.reshape(1)
            rank_t = (
                rank_1d
                if rank_1d.dtype == torch.int64 and rank_1d.device == device
                else rank_1d.to(dtype=torch.int64, device=device)
            )
        elif w == 1:
            rank_t = torch.zeros((1,), dtype=torch.int64, device=device)
        else:
            rank_t = torch.tensor([validated_rank], dtype=torch.int64, device=device)
        out = torch.empty((rows, width), dtype=torch.int32, device=device)
        counts = torch.empty((rows,), dtype=torch.int32, device=device)
        has_len = local_lengths is not None
        # When HAS_LOCAL_LEN=False the kernel never dereferences local_lengths_ptr;
        # pass read-only gbi_c as a non-aliasing placeholder instead of mutable counts.
        len_t = local_lengths.contiguous() if has_len else gbi_c
        torch.library.wrap_triton(_dcp_filter_expand_compact_kernel)[(rows,)](
            gbi_c,
            rank_t,
            len_t,
            out,
            counts,
            num_blocks,
            gbi_c.stride(0),
            out.stride(0),
            WORLD=w,
            GB=gb,
            BS=bs,
            HAS_LOCAL_LEN=has_len,
            BLOCK_B=256,
            FILL_BLK=1024,
            num_warps=8,
        )
        return out, counts
    if not isinstance(validated_rank, torch.Tensor):
        return filter_expand_dcp_blocks(
            global_block_indices,
            validated_rank,
            w,
            gb,
            block_size=bs,
            local_lengths=local_lengths,
            compact=True,
        )
    valid = global_block_indices >= 0
    safe_b = torch.where(valid, global_block_indices.to(torch.int64), torch.zeros_like(global_block_indices, dtype=torch.int64))
    global_group = torch.div(safe_b, gb, rounding_mode="trunc")
    r = validated_rank.reshape(()).to(dtype=torch.int64, device=device)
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
    return compacted.contiguous(), counts.contiguous()


try:
    import triton
    import triton.language as tl

    @triton.jit(
        do_not_specialize=["num_blocks", "gbi_stride", "out_stride"],
        do_not_specialize_on_alignment=[
            "gbi_ptr",
            "rank_ptr",
            "local_lengths_ptr",
            "out_ptr",
            "counts_ptr",
        ],
    )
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
        width = (tl.zeros((), dtype=tl.int64) + num_blocks) * BS
        f_offs = tl.arange(0, FILL_BLK).to(tl.int64)
        neg_ones = tl.full((FILL_BLK,), -1, dtype=tl.int32)
        f_base = row_count.to(tl.int64)
        while f_base < width:
            c = f_base + f_offs
            tl.store(out_ptr + out_row + c, neg_ones, mask=c < width)
            f_base = f_base + FILL_BLK

except ImportError:
    _dcp_filter_expand_compact_kernel = None
