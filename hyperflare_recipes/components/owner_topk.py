# SPDX-License-Identifier: Apache-2.0
"""Distribute exact candidate selection by query row and replicate final IDs."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from hyperflare_recipes.components.candidate_rows import PreparedCandidateRows
from hyperflare_recipes.components.ordered_row_topk import PreparedOrderedRowTopK, _ordered_key
from hyperflare_recipes.components.row_ownership import (
    PreparedCandidateOwnerStage,
    PreparedOwnedRowAllGather,
    PreparedOwnedRowBroadcast,
)
from ignition.preparation.tuning import register_finalizer


_FUSED_BLOCK_SIZE = 512
_FUSED_SUPPORTED_TOPK = (512, 1024, 2048)
# Explicit launch config shared by warmup_triton and custom_op direct launch so cache keys match identically.
_FUSED_LAUNCH_OPTIONS = {"num_warps": 4, "num_ctas": 1, "num_stages": 3}


@triton.jit
def _owner_candidates(Indices, ScoreBits, Active, Rank, Packed, OwnerActive,
                      ROWS: tl.constexpr, OWNER_ROWS: tl.constexpr,
                      WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    column = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    global_row = tl.load(Rank) * OWNER_ROWS + row
    live = tl.load(Active + global_row, global_row < ROWS, other=0) != 0
    ids = tl.load(Indices + row * WIDTH + column, live & (column < WIDTH), other=-1)
    bits = tl.load(ScoreBits + row * WIDTH + column, live & (column < WIDTH), other=-8388608)
    tl.store(Packed + (row * WIDTH + column) * 2, bits, column < WIDTH)
    tl.store(Packed + (row * WIDTH + column) * 2 + 1, ids, column < WIDTH)
    if tl.program_id(1) == 0:
        tl.store(OwnerActive + row, live)


@triton.jit
def _owner_candidates_counted(Indices, ScoreBits, Counts, Active, Rank, Packed, OwnerActive,
                              ROWS: tl.constexpr, OWNER_ROWS: tl.constexpr, WORLD: tl.constexpr,
                              TOPK: tl.constexpr, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    column = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    global_row = tl.load(Rank) * OWNER_ROWS + row
    active = tl.load(Active + global_row, global_row < ROWS, other=0) != 0
    peer = column // TOPK
    offset = column % TOPK
    count = tl.load(Counts + row * WORLD + peer, mask=column < WIDTH, other=0)
    count = tl.maximum(0, tl.minimum(count, TOPK))
    live = active & (offset < count)
    ids = tl.load(Indices + row * WIDTH + column, live, other=-1)
    bits = tl.load(ScoreBits + row * WIDTH + column, live, other=-8388608)
    tl.store(Packed + (row * WIDTH + column) * 2, bits, column < WIDTH)
    tl.store(Packed + (row * WIDTH + column) * 2 + 1, ids, column < WIDTH)
    if tl.program_id(1) == 0:
        tl.store(OwnerActive + row, active)


@triton.jit
def _emit_ids(Out, out_row_base, dst_slot, out_id, mask, ENCODE_BF16: tl.constexpr):
    """Store selected int32 IDs either raw or byte-encoded as BF16 in [0, 255]."""
    if ENCODE_BF16:
        u = out_id.to(tl.uint32, bitcast=True)
        base = out_row_base + dst_slot.to(tl.int64) * 4
        tl.store(Out + base + 0, (u & 0xFF).to(tl.float32).to(tl.bfloat16), mask=mask)
        tl.store(Out + base + 1, ((u >> 8) & 0xFF).to(tl.float32).to(tl.bfloat16), mask=mask)
        tl.store(Out + base + 2, ((u >> 16) & 0xFF).to(tl.float32).to(tl.bfloat16), mask=mask)
        tl.store(Out + base + 3, ((u >> 24) & 0xFF).to(tl.float32).to(tl.bfloat16), mask=mask)
    else:
        tl.store(Out + out_row_base + dst_slot.to(tl.int64), out_id, mask=mask)


@triton.jit
def _maybe_l2g(
    id_c,
    col,
    WORLD: tl.constexpr,
    LOCAL_TOPK: tl.constexpr,
    CONVERT_L2G: tl.constexpr,
    GROUP_RECS: tl.constexpr,
):
    """Optionally map rank-local DCP index to global ID using source rank ``col // LOCAL_TOPK``."""
    if CONVERT_L2G:
        valid = id_c >= 0
        safe = tl.where(valid, id_c.to(tl.int64), 0)
        peer = (col // LOCAL_TOPK).to(tl.int64)
        group = safe // GROUP_RECS
        rem = safe - group * GROUP_RECS
        gidx = ((group * WORLD + peer) * GROUP_RECS + rem).to(tl.int32)
        return tl.where(valid, gidx, -1)
    return tl.where(id_c >= 0, id_c, -1)


@triton.jit
def _fill_pad_neg1(Out, out_row_base, start_slot, K: tl.constexpr,
                   ENCODE_BF16: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    """Fill trailing slots ``[start_slot, K)`` with ``-1`` (or 4 x 255.0 BF16 bytes)."""
    offs = tl.arange(0, BLOCK_SIZE)
    if ENCODE_BF16:
        total_bytes = K * 4
        b_start = start_slot.to(tl.int64) * 4
        fill_val = tl.full((BLOCK_SIZE,), 255.0, dtype=tl.bfloat16)
        pos = b_start
        while pos < total_bytes:
            c = pos + offs.to(tl.int64)
            tl.store(Out + out_row_base + c, fill_val, mask=c < total_bytes)
            pos = pos + BLOCK_SIZE
    else:
        fill_val = tl.full((BLOCK_SIZE,), -1, dtype=tl.int32)
        pos = start_slot
        while pos < K:
            c = pos + offs
            tl.store(Out + out_row_base + c.to(tl.int64), fill_val, mask=c < K)
            pos = pos + BLOCK_SIZE


@triton.jit
def _fused_owner_topk_kernel(
    Indices,
    ScoreBits,
    Counts,
    Active,
    Rank,
    Out,
    ROWS: tl.constexpr,
    OWNER_ROWS: tl.constexpr,
    WORLD: tl.constexpr,
    LOCAL_TOPK: tl.constexpr,
    WIDTH: tl.constexpr,
    K: tl.constexpr,
    HAS_COUNTS: tl.constexpr,
    ENCODE_BF16: tl.constexpr,
    CONVERT_L2G: tl.constexpr,
    GROUP_RECS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Single-launch bit-exact owner candidate prep + 4-pass 8-bit MSB radix top-K + optional L2G & BF16 encode.

    Preserves 100% bit-exact semantics of ``[local_to_global + score mask ->] _owner_candidates(_counted) ->
    PreparedCandidateRows -> PreparedOrderedRowTopK [-> _encode_owned_rows]``:
    - Inactive rows emit ``-1`` across all ``K`` slots.
    - When ``CONVERT_L2G=True``, negative local IDs are canonicalized to ``(-1, -inf)`` and valid
      local IDs are mapped via ``((id // GROUP_RECS) * WORLD + (col // LOCAL_TOPK)) * GROUP_RECS + (id % GROUP_RECS)``.
    - Ordinary underfull rows (``total_valid <= K`` and zero nonfinite valid scores
      and zero malformed negative-ID padding) compact valid entries in input order
      and pad with ``-1``.
    - Overfull or exceptional rows select the exact ``K`` largest IEEE-754 bit-order
      keys via a 4-pass 8-bit MSB radix histogram in ``<= 1 KiB`` SMEM, resolving
      cutoff ties by ascending input column and emitting all accepted entries in
      strict ascending input-column order (mapping any selected negative ID to ``-1``).
    - When ``ENCODE_BF16=True``, grid is ``(ROWS,)``: non-owner rows zero ``Out``
      and owner rows directly encode little-endian uint8 bytes as BF16 integers
      in ``[0, 255]`` into ``Out[global_row, 0:K*4]``.
    - When ``ENCODE_BF16=False``, grid is ``(OWNER_ROWS,)``: writes raw ``int32`` IDs
      directly into ``Out[local_row, 0:K]`` for ``PCIeSmP2PAllGather``.
    """
    pid = tl.program_id(0).to(tl.int64)
    my_rank = tl.load(Rank).to(tl.int64)
    offs = tl.arange(0, BLOCK_SIZE)

    if ENCODE_BF16:
        g_row = pid
        local_row = g_row - my_rank * OWNER_ROWS
        out_row_base = g_row * (K * 4)
        if (local_row < 0) | (local_row >= OWNER_ROWS):
            zeros = tl.zeros((BLOCK_SIZE,), dtype=tl.bfloat16)
            total_bytes = K * 4
            for base in range(0, total_bytes, BLOCK_SIZE):
                c = base + offs
                tl.store(Out + out_row_base + c.to(tl.int64), zeros, mask=c < total_bytes)
            return
    else:
        local_row = pid
        g_row = my_rank * OWNER_ROWS + local_row
        out_row_base = local_row * K

    active_row = tl.load(Active + g_row, mask=g_row < ROWS, other=0) != 0
    if not active_row:
        _fill_pad_neg1(Out, out_row_base, tl.zeros((), dtype=tl.int32), K, ENCODE_BF16, BLOCK_SIZE)
        return

    row_in_base = local_row * WIDTH
    cnt_row_base = local_row * WORLD

    # Pass 0: count valid/exceptional entries AND accumulate the MSB (bits 31..24) histogram.
    total_valid = tl.zeros((), dtype=tl.int32)
    total_exc = tl.zeros((), dtype=tl.int32)
    hist0 = tl.zeros((256,), dtype=tl.int32)
    for base in range(0, WIDTH, BLOCK_SIZE):
        col = base + offs
        in_bounds = col < WIDTH
        if HAS_COUNTS:
            peer = col // LOCAL_TOPK
            offset = col % LOCAL_TOPK
            cnt = tl.load(Counts + cnt_row_base + peer.to(tl.int64), mask=in_bounds, other=0)
            cnt = tl.maximum(0, tl.minimum(cnt, LOCAL_TOPK))
            entry_live = in_bounds & (offset < cnt)
        else:
            entry_live = in_bounds
        id_c = tl.load(Indices + row_in_base + col.to(tl.int64), mask=entry_live, other=-1)
        valid_c = in_bounds & (id_c >= 0)
        if CONVERT_L2G:
            score_live = entry_live & (id_c >= 0)
        else:
            score_live = entry_live
        bits_i32 = tl.load(ScoreBits + row_in_base + col.to(tl.int64), mask=score_live, other=-8388608)
        bits_u32 = bits_i32.to(tl.uint32, bitcast=True)

        nonfinite_c = (bits_u32 & 0x7FFFFFFF) >= 0x7F800000
        if CONVERT_L2G:
            exc_c = valid_c & nonfinite_c
        else:
            malformed_c = in_bounds & (id_c < 0) & ((id_c != -1) | (bits_u32 != 0xFF800000))
            exc_c = (valid_c & nonfinite_c) | malformed_c
        total_valid = total_valid + tl.sum(valid_c.to(tl.int32), 0)
        total_exc = total_exc + tl.sum(exc_c.to(tl.int32), 0)

        key = _ordered_key(bits_u32)
        digit0 = ((key >> 24) & 0xFF).to(tl.int32)
        hist0 = hist0 + tl.histogram(digit0, 256, mask=in_bounds)

    # Case 1: ordinary underfull row -> compact valid entries in input order and pad with -1.
    if (total_valid <= K) & (total_exc == 0):
        emitted = tl.zeros((), dtype=tl.int32)
        for base in range(0, WIDTH, BLOCK_SIZE):
            col = base + offs
            in_bounds = col < WIDTH
            if HAS_COUNTS:
                peer = col // LOCAL_TOPK
                offset = col % LOCAL_TOPK
                cnt = tl.load(Counts + cnt_row_base + peer.to(tl.int64), mask=in_bounds, other=0)
                cnt = tl.maximum(0, tl.minimum(cnt, LOCAL_TOPK))
                entry_live = in_bounds & (offset < cnt)
            else:
                entry_live = in_bounds
            id_c = tl.load(Indices + row_in_base + col.to(tl.int64), mask=entry_live, other=-1)
            valid_c = in_bounds & (id_c >= 0)
            dst_slot = emitted + tl.cumsum(valid_c.to(tl.int32), 0) - 1
            out_id = _maybe_l2g(id_c, col, WORLD, LOCAL_TOPK, CONVERT_L2G, GROUP_RECS)
            _emit_ids(Out, out_row_base, dst_slot, out_id, valid_c & (dst_slot < K), ENCODE_BF16)
            emitted = emitted + tl.sum(valid_c.to(tl.int32), 0)
        _fill_pad_neg1(Out, out_row_base, emitted, K, ENCODE_BF16, BLOCK_SIZE)
        return

    # Case 2a: width <= K (non-compact) -> copy input order with negative IDs mapped to -1.
    if WIDTH <= K:
        for base in range(0, WIDTH, BLOCK_SIZE):
            col = base + offs
            in_bounds = col < WIDTH
            if HAS_COUNTS:
                peer = col // LOCAL_TOPK
                offset = col % LOCAL_TOPK
                cnt = tl.load(Counts + cnt_row_base + peer.to(tl.int64), mask=in_bounds, other=0)
                cnt = tl.maximum(0, tl.minimum(cnt, LOCAL_TOPK))
                entry_live = in_bounds & (offset < cnt)
            else:
                entry_live = in_bounds
            id_c = tl.load(Indices + row_in_base + col.to(tl.int64), mask=entry_live, other=-1)
            out_id = _maybe_l2g(id_c, col, WORLD, LOCAL_TOPK, CONVERT_L2G, GROUP_RECS)
            _emit_ids(Out, out_row_base, col, out_id, in_bounds, ENCODE_BF16)
        _fill_pad_neg1(Out, out_row_base, tl.full((), WIDTH, dtype=tl.int32), K, ENCODE_BF16, BLOCK_SIZE)
        return

    # Case 2b: width > K -> 4-pass 8-bit MSB radix cutoff search (exact 32-bit key + exact needed_ties).
    bins = tl.arange(0, 256).to(tl.int64)
    remaining = tl.full((), K, dtype=tl.int32)
    prefix = tl.zeros((), dtype=tl.uint32)

    # Resolve Pass 0 from hist0.
    at_least0 = tl.cumsum(hist0, 0, reverse=True)
    packed0 = tl.max(
        tl.where(
            at_least0 >= remaining,
            (bins << 40) | ((at_least0 - hist0).to(tl.int64) << 20) | hist0.to(tl.int64),
            -1,
        ),
        0,
    )
    above0 = ((packed0 >> 20) & 0xFFFFF).to(tl.int32)
    remaining = remaining - above0
    prefix = (packed0 >> 40).to(tl.uint32)

    # Passes 1, 2, 3 narrow prefix through all 32 bits; final prefix == cutoff and final remaining == needed_ties.
    for p in tl.static_range(1, 4):
        shift_prefix = 32 - p * 8
        shift_digit = 32 - (p + 1) * 8
        hist = tl.zeros((256,), dtype=tl.int32)
        for base in range(0, WIDTH, BLOCK_SIZE):
            col = base + offs
            in_bounds = col < WIDTH
            if HAS_COUNTS:
                peer = col // LOCAL_TOPK
                offset = col % LOCAL_TOPK
                cnt = tl.load(Counts + cnt_row_base + peer.to(tl.int64), mask=in_bounds, other=0)
                cnt = tl.maximum(0, tl.minimum(cnt, LOCAL_TOPK))
                entry_live = in_bounds & (offset < cnt)
            else:
                entry_live = in_bounds
            if CONVERT_L2G:
                id_c = tl.load(Indices + row_in_base + col.to(tl.int64), mask=entry_live, other=-1)
                score_live = entry_live & (id_c >= 0)
            else:
                score_live = entry_live
            bits_i32 = tl.load(ScoreBits + row_in_base + col.to(tl.int64), mask=score_live, other=-8388608)
            bits_u32 = bits_i32.to(tl.uint32, bitcast=True)
            key = _ordered_key(bits_u32)
            match = in_bounds & ((key >> shift_prefix) == prefix)
            digit = ((key >> shift_digit) & 0xFF).to(tl.int32)
            hist = hist + tl.histogram(digit, 256, mask=match)
        at_least = tl.cumsum(hist, 0, reverse=True)
        packed = tl.max(
            tl.where(
                at_least >= remaining,
                (bins << 40) | ((at_least - hist).to(tl.int64) << 20) | hist.to(tl.int64),
                -1,
            ),
            0,
        )
        above = ((packed >> 20) & 0xFFFFF).to(tl.int32)
        remaining = remaining - above
        prefix = (prefix << 8) | (packed >> 40).to(tl.uint32)

    cutoff = prefix
    needed_ties = remaining

    # Final pass: emit all accepted entries (> cutoff OR == cutoff within needed_ties) in ascending input order.
    emitted = tl.zeros((), dtype=tl.int32)
    ties_seen = tl.zeros((), dtype=tl.int32)
    for base in range(0, WIDTH, BLOCK_SIZE):
        col = base + offs
        in_bounds = col < WIDTH
        if HAS_COUNTS:
            peer = col // LOCAL_TOPK
            offset = col % LOCAL_TOPK
            cnt = tl.load(Counts + cnt_row_base + peer.to(tl.int64), mask=in_bounds, other=0)
            cnt = tl.maximum(0, tl.minimum(cnt, LOCAL_TOPK))
            entry_live = in_bounds & (offset < cnt)
        else:
            entry_live = in_bounds
        id_c = tl.load(Indices + row_in_base + col.to(tl.int64), mask=entry_live, other=-1)
        if CONVERT_L2G:
            score_live = entry_live & (id_c >= 0)
        else:
            score_live = entry_live
        bits_i32 = tl.load(ScoreBits + row_in_base + col.to(tl.int64), mask=score_live, other=-8388608)
        bits_u32 = bits_i32.to(tl.uint32, bitcast=True)
        key = _ordered_key(bits_u32)
        gt = in_bounds & (key > cutoff)
        eq = in_bounds & (key == cutoff)
        tie_rank = ties_seen + tl.cumsum(eq.to(tl.int32), 0)
        accepted = gt | (eq & (tie_rank <= needed_ties))
        dst_slot = emitted + tl.cumsum(accepted.to(tl.int32), 0) - 1
        out_id = _maybe_l2g(id_c, col, WORLD, LOCAL_TOPK, CONVERT_L2G, GROUP_RECS)
        _emit_ids(Out, out_row_base, dst_slot, out_id, accepted & (dst_slot >= 0) & (dst_slot < K), ENCODE_BF16)
        emitted = emitted + tl.sum(accepted.to(tl.int32), 0)
        ties_seen = ties_seen + tl.sum(eq.to(tl.int32), 0)


def _ordered_key_cpu(bits_u64: torch.Tensor) -> torch.Tensor:
    """Order-preserving 32-bit IEEE-754 float bit key in int64 (matches ``_ordered_key``)."""
    neg = (bits_u64 & 0x80000000) != 0
    return torch.where(neg, (~bits_u64) & 0xFFFFFFFF, bits_u64 | 0x80000000)


def _owner_topk_fused_cpu(
    indices: torch.Tensor,
    scores: torch.Tensor,
    counts: torch.Tensor | None,
    active: torch.Tensor,
    rank: torch.Tensor,
    out: torch.Tensor,
    *,
    rows: int,
    owner_rows: int,
    world: int,
    local_topk: int,
    topk: int,
    encode_bf16: bool,
    group_records: int = 0,
) -> None:
    """Pure-PyTorch CPU implementation mirroring ``_fused_owner_topk_kernel`` bit-for-bit."""
    width = world * local_topk
    my_rank = int(rank.item())
    score_bits_all = scores.contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    indices_c = indices.contiguous()
    active_c = active.contiguous()
    counts_c = None if counts is None else counts.contiguous()
    convert_l2g = int(group_records) > 0
    g_recs = int(group_records)

    if encode_bf16:
        out.zero_()

    selected_owner = torch.full((owner_rows, topk), -1, dtype=torch.int32, device=indices.device)
    cols = torch.arange(width, dtype=torch.int64, device=indices.device)
    peers = cols // local_topk
    offsets = cols % local_topk

    for local_row in range(owner_rows):
        g_row = my_rank * owner_rows + local_row
        if g_row >= rows or not bool(active_c[g_row].item()):
            continue
        if counts_c is not None:
            peer_cnt = counts_c[local_row][peers].clamp(0, local_topk)
            entry_live = offsets < peer_cnt
        else:
            entry_live = torch.ones((width,), dtype=torch.bool, device=indices.device)

        row_ids = torch.where(entry_live, indices_c[local_row], torch.tensor(-1, dtype=torch.int32))
        row_bits = torch.where(entry_live, score_bits_all[local_row], torch.tensor(0xFF800000, dtype=torch.int64))
        if convert_l2g:
            raw_valid = row_ids >= 0
            safe = torch.where(raw_valid, row_ids.to(torch.int64), torch.zeros_like(row_ids, dtype=torch.int64))
            grp = torch.div(safe, g_recs, rounding_mode="trunc")
            rem = safe - grp * g_recs
            gidx = ((grp * world + peers) * g_recs + rem).to(torch.int32)
            row_ids = torch.where(raw_valid, gidx, torch.tensor(-1, dtype=torch.int32))
            row_bits = torch.where(raw_valid, row_bits, torch.tensor(0xFF800000, dtype=torch.int64))

        valid = row_ids >= 0
        nonfinite = (row_bits & 0x7FFFFFFF) >= 0x7F800000
        malformed = (row_ids < 0) & ((row_ids != -1) | (row_bits != 0xFF800000))
        total_valid = int(valid.sum().item())
        total_exc = int(((valid & nonfinite) | malformed).sum().item())

        if total_valid <= topk and total_exc == 0:
            compacted = row_ids[valid]
            if total_valid > 0:
                selected_owner[local_row, :total_valid] = compacted
            continue

        if width <= topk:
            selected_owner[local_row, :width] = torch.where(row_ids >= 0, row_ids, -1)
            continue

        # 4-pass 8-bit MSB radix cutoff search (mirrors Triton kernel exactly).
        keys = _ordered_key_cpu(row_bits)
        remaining = int(topk)
        prefix = 0
        for p in range(4):
            shift_prefix = 32 - p * 8
            shift_digit = 32 - (p + 1) * 8
            if p == 0:
                match = torch.ones((width,), dtype=torch.bool, device=indices.device)
            else:
                match = (keys >> shift_prefix) == prefix
            digits = ((keys >> shift_digit) & 0xFF).to(torch.int64)
            hist = torch.bincount(digits[match], minlength=256)
            at_least = torch.flip(torch.cumsum(torch.flip(hist, dims=(0,)), dim=0), dims=(0,))
            best_bin = int(torch.nonzero(at_least >= remaining, as_tuple=False)[-1].item())
            above = int((at_least[best_bin] - hist[best_bin]).item())
            remaining -= above
            prefix = (prefix << 8) | best_bin

        cutoff = prefix
        needed_ties = remaining
        gt = keys > cutoff
        eq = keys == cutoff
        tie_rank = torch.cumsum(eq.to(torch.int32), dim=0)
        accepted = gt | (eq & (tie_rank <= needed_ties))
        chosen = row_ids[accepted]
        chosen = torch.where(chosen >= 0, chosen, -1)
        selected_owner[local_row, : int(chosen.numel())] = chosen[:topk]

    if encode_bf16:
        row_bytes = topk * 4
        start = my_rank * owner_rows
        end = min(rows, start + owner_rows)
        if end > start:
            src_u8 = selected_owner[: end - start].view(torch.uint8).reshape(end - start, row_bytes)
            out[start:end].copy_(src_u8.to(torch.float32).to(torch.bfloat16))
    else:
        out.copy_(selected_owner)


@torch.library.custom_op("flare::owner_topk_fused", mutates_args=("out",))
def owner_topk_fused(
    indices: torch.Tensor,
    scores: torch.Tensor,
    counts: torch.Tensor | None,
    active: torch.Tensor,
    rank: torch.Tensor,
    out: torch.Tensor,
    rows: int,
    owner_rows: int,
    world: int,
    local_topk: int,
    topk: int,
    encode_bf16: bool = True,
    group_records: int = 0,
) -> None:
    """Single opaque op fusing owner candidate prep, optional L2G, 4-pass MSB radix top-K, and optional BF16 encode."""
    width = int(world) * int(local_topk)
    convert_l2g = int(group_records) > 0
    group_recs_const = int(group_records) if convert_l2g else 1
    if indices.is_cuda:
        has_counts = counts is not None
        counts_arg = counts if has_counts else indices
        grid = (int(rows),) if encode_bf16 else (int(owner_rows),)
        _fused_owner_topk_kernel[grid](
            indices,
            scores.view(torch.int32),
            counts_arg,
            active,
            rank,
            out,
            ROWS=int(rows),
            OWNER_ROWS=int(owner_rows),
            WORLD=int(world),
            LOCAL_TOPK=int(local_topk),
            WIDTH=width,
            K=int(topk),
            HAS_COUNTS=has_counts,
            ENCODE_BF16=bool(encode_bf16),
            CONVERT_L2G=convert_l2g,
            GROUP_RECS=group_recs_const,
            BLOCK_SIZE=_FUSED_BLOCK_SIZE,
            **_FUSED_LAUNCH_OPTIONS,
        )
    else:
        _owner_topk_fused_cpu(
            indices,
            scores,
            counts,
            active,
            rank,
            out,
            rows=int(rows),
            owner_rows=int(owner_rows),
            world=int(world),
            local_topk=int(local_topk),
            topk=int(topk),
            encode_bf16=bool(encode_bf16),
            group_records=int(group_records),
        )


@owner_topk_fused.register_fake
def _owner_topk_fused_fake(
    indices,
    scores,
    counts,
    active,
    rank,
    out,
    rows,
    owner_rows,
    world,
    local_topk,
    topk,
    encode_bf16=True,
    group_records=0,
):
    pass


def _candidate_transport_counts(indices, scores, output):
    """Find the last position that is not canonical padding on every row.

    A nonprefix valid ID, malformed entry or nonfinite score extends the
    transported prefix. Only a canonical (-1, -inf) suffix is elided.
    """
    columns = torch.arange(1, indices.shape[1] + 1, dtype=torch.int32, device=indices.device)
    noncanonical = (indices != -1) | (scores != -torch.inf)
    output.copy_(torch.where(noncanonical, columns, 0).amax(dim=1))


class PreparedOwnerTopK:
    """Select the same rank-major candidates on one owner per query.

    Input labels are already global int32 IDs, and score words are FP32.
    Candidate preprocessing and ordered cutoff selection match the replicated
    composition, including underfull rows, exceptional values and cutoff ties.
    Only selected IDs are broadcast; no scores are reduced or requantized.
    """

    def __init__(self, local_indices, local_scores, active, rank, output, *,
                 owner_runtime, reduction_runtime=None, session, coordinator, name, buffers,
                 dependencies=(), local_counts=None, fused: bool | None = None,
                 allgather_runtime=None, group_records: int = 0):
        rows, local_topk = local_indices.shape
        world = owner_runtime.world_size
        if (output.ndim != 2 or output.shape[0] != rows or output.dtype != torch.int32
                or active.shape != (rows,) or active.dtype != torch.bool
                or rank.shape != (1,) or rank.dtype != torch.int64
                or local_scores.shape != local_indices.shape
                or local_indices.dtype != torch.int32 or local_scores.dtype != torch.float32
                or any(t.device != local_indices.device or not t.is_contiguous()
                       for t in (local_indices, local_scores, active, rank, output))):
            raise ValueError("owner selection requires matching candidate rows and communication ranks")
        if (local_counts is not None and (local_counts.shape != (rows,) or local_counts.dtype != torch.int32
                or local_counts.device != local_indices.device or not local_counts.is_contiguous())):
            raise ValueError("owner selection requires contiguous int32 candidate counts per row")
        if local_counts is not None:
            start, end = local_counts.data_ptr(), local_counts.data_ptr() + local_counts.nbytes
            if any(start < tensor.data_ptr() + tensor.nbytes and tensor.data_ptr() < end
                   for tensor in (local_indices, local_scores, active, rank, output)):
                raise ValueError("candidate count scratch must not overlap inputs or output")
        owner_rows, width, topk = -(-rows // world), local_topk * world, output.shape[1]
        use_allgather = False
        if allgather_runtime is not None:
            if (
                allgather_runtime.world_size != world
                or allgather_runtime.rank != owner_runtime.rank
                or not callable(getattr(allgather_runtime, "all_gather_to_dst", None))
            ):
                raise ValueError(
                    "owner allgather runtime requires matching communication ranks and all_gather_to_dst"
                )
            shard_bytes = owner_rows * topk * output.element_size()
            shard_cap = getattr(allgather_runtime, "shard_capacity", shard_bytes)
            if shard_bytes > 0 and shard_bytes % 16 == 0 and shard_bytes <= shard_cap:
                use_allgather = True
        if not use_allgather:
            if (
                reduction_runtime is None
                or reduction_runtime.world_size != world
                or reduction_runtime.rank != owner_runtime.rank
            ):
                raise ValueError("owner selection requires matching candidate rows and communication ranks")
        self.rows, self.owner_rows, self.width = rows, owner_rows, width
        self.world, self.local_topk, self.topk = world, local_topk, topk
        self.rank, self.active, self.output = rank, active, output
        self.group_records = int(group_records)
        if self.group_records < 0:
            raise ValueError(f"group_records must be non-negative, got {group_records!r}")
        self.use_fused = (
            bool(width <= 32768 and topk in _FUSED_SUPPORTED_TOPK and topk <= width)
            if fused is None
            else bool(fused)
        )
        self._device = local_indices.device
        self._has_counts = local_counts is not None
        self._encode_bf16 = not use_allgather
        self._compiled_fused = None
        self.transport = PreparedCandidateOwnerStage(local_indices, local_scores,
            runtime=owner_runtime, session=session, coordinator=coordinator, name=name + ".stage",
            dependencies=dependencies, local_counts=local_counts)
        self.selected_ids = buffers.zeros((owner_rows, topk), torch.int32)
        if self.use_fused:
            self.packed = self.owner_active = self.global_scores = self.global_ids = None
            self.lengths = self.selected_scores = self.candidates = self.fold = None
        else:
            self.packed = buffers.zeros((owner_rows, width, 2), torch.float32)
            self.owner_active = buffers.zeros((owner_rows,), torch.bool)
            self.global_scores = buffers.zeros((owner_rows, width), torch.float32)
            self.global_ids = buffers.zeros((owner_rows, width), torch.int32)
            self.lengths = buffers.zeros((owner_rows,), torch.int32)
            self.selected_scores = buffers.zeros((owner_rows, topk), torch.float32)
            self.candidates = PreparedCandidateRows(self.packed, self.owner_active,
                self.global_scores, self.global_ids, self.lengths, topk=topk, buffers=buffers)
            self.fold = PreparedOrderedRowTopK(self.global_scores, self.lengths, self.global_ids,
                self.selected_scores, self.selected_ids, session=session, name=name + ".fold", buffers=buffers)
        if use_allgather:
            self.allgather = PreparedOwnedRowAllGather(
                self.selected_ids,
                output,
                runtime=allgather_runtime,
                session=session,
            )
            self.broadcast = None
        else:
            self.allgather = None
            self.broadcast = PreparedOwnedRowBroadcast(self.selected_ids, output, rank,
                runtime=reduction_runtime, session=session, coordinator=coordinator,
                name=name + ".selected", buffers=buffers)
        if self.use_fused and torch.device(self._device).type == "cuda":
            register_finalizer(session, self._warmup_fused_triton)

    @property
    def converts_l2g(self) -> bool:
        """Whether ``flare::owner_topk_fused`` performs rank-local -> global DCP conversion internally."""
        return bool(self.use_fused and self.group_records > 0)

    def _warmup_fused_triton(self) -> None:
        """Pre-compile and load ``_fused_owner_topk_kernel`` before CUDA graph capture."""
        from ignition.preparation.triton import warmup_triton

        dev = torch.device(self._device)
        if dev.type != "cuda":
            return
        indices = torch.empty((self.owner_rows, self.width), dtype=torch.int32, device=dev)
        score_bits = torch.empty((self.owner_rows, self.width), dtype=torch.int32, device=dev)
        counts = (
            torch.empty((self.owner_rows, self.world), dtype=torch.int32, device=dev)
            if self._has_counts
            else indices
        )
        active = torch.empty((self.rows,), dtype=torch.bool, device=dev)
        rank = torch.empty((1,), dtype=torch.int64, device=dev)
        if self._encode_bf16:
            out = torch.empty((self.rows, self.topk * 4), dtype=torch.bfloat16, device=dev)
            grid = (self.rows,)
        else:
            out = torch.empty((self.owner_rows, self.topk), dtype=torch.int32, device=dev)
            grid = (self.owner_rows,)
        compiled = warmup_triton(
            _fused_owner_topk_kernel,
            (indices, score_bits, counts, active, rank, out),
            grid,
            ROWS=self.rows,
            OWNER_ROWS=self.owner_rows,
            WORLD=self.world,
            LOCAL_TOPK=self.local_topk,
            WIDTH=self.width,
            K=self.topk,
            HAS_COUNTS=self._has_counts,
            ENCODE_BF16=self._encode_bf16,
            CONVERT_L2G=self.converts_l2g,
            GROUP_RECS=self.group_records if self.converts_l2g else 1,
            BLOCK_SIZE=_FUSED_BLOCK_SIZE,
            **_FUSED_LAUNCH_OPTIONS,
        )
        init_handles = getattr(compiled, "_init_handles", None)
        if callable(init_handles):
            init_handles()
        self._compiled_fused = compiled

    def functional(self, *, session):
        self.transport.functional(session=session)
        if self.candidates is not None:
            self.candidates.functional()
        if self.fold is not None:
            self.fold.functional(session=session)
        if self.allgather is not None:
            self.allgather.functional(session=session)
        if self.broadcast is not None:
            self.broadcast.functional(session=session)
        for name in ("active", "output", "packed", "owner_active", "global_scores", "global_ids",
                     "lengths", "selected_scores", "selected_ids"):
            setattr(self, name, None)
        return self

    def __call__(self, local_indices=None, local_scores=None, active=None, *, out=None, dependencies=()):
        local_indices = self.transport.local_indices if local_indices is None else local_indices
        local_scores = self.transport.local_scores if local_scores is None else local_scores
        if self.transport.counts is None:
            indices, scores = self.transport(local_indices, local_scores, dependencies=dependencies)
            counts = None
        else:
            local_counts = (self.transport.local_counts if active is None else
                            torch.empty((self.rows,), dtype=torch.int32, device=local_indices.device))
            _candidate_transport_counts(local_indices, local_scores, local_counts)
            indices, scores, counts = self.transport(local_indices, local_scores, local_counts,
                                                     dependencies=dependencies)
        if self.use_fused:
            active_t = self.active if active is None else active
            out_dst = self.output if (out is None and self.output is not None) else out
            l2g_recs = self.group_records if self.converts_l2g else 0
            if self.allgather is not None:
                owner_out = (
                    self.selected_ids
                    if self.selected_ids is not None
                    else torch.empty((self.owner_rows, self.topk), dtype=torch.int32, device=indices.device)
                )
                owner_topk_fused(
                    indices,
                    scores,
                    counts,
                    active_t,
                    self.rank,
                    owner_out,
                    rows=self.rows,
                    owner_rows=self.owner_rows,
                    world=self.world,
                    local_topk=self.local_topk,
                    topk=self.topk,
                    encode_bf16=False,
                    group_records=l2g_recs,
                )
                return self.allgather(owner_out, output=out_dst, dependencies=(owner_out,))
            if self.broadcast.send is not None:
                send = self.broadcast.send
            else:
                send = torch.empty(
                    (self.rows, self.topk * 4), dtype=torch.bfloat16, device=indices.device
                )
            owner_topk_fused(
                indices,
                scores,
                counts,
                active_t,
                self.rank,
                send,
                rows=self.rows,
                owner_rows=self.owner_rows,
                world=self.world,
                local_topk=self.local_topk,
                topk=self.topk,
                encode_bf16=True,
                group_records=l2g_recs,
            )
            return self.broadcast.reduce_and_decode(send, output=out_dst)
        if active is None:
            active, packed, owner_active = self.active, self.packed, self.owner_active
        else:
            packed = torch.empty((self.owner_rows, self.width, 2), dtype=torch.float32, device=indices.device)
            owner_active = torch.empty((self.owner_rows,), dtype=torch.bool, device=indices.device)
        if counts is None:
            torch.library.wrap_triton(_owner_candidates)[(self.owner_rows, triton.cdiv(self.width, 1024))](
                indices, scores.view(torch.int32), active, self.rank, packed.view(torch.int32), owner_active,
                ROWS=self.rows, OWNER_ROWS=self.owner_rows, WIDTH=self.width, BLOCK=1024, num_warps=4)
        else:
            torch.library.wrap_triton(_owner_candidates_counted)[(self.owner_rows, triton.cdiv(self.width, 1024))](
                indices, scores.view(torch.int32), counts, active, self.rank, packed.view(torch.int32), owner_active,
                ROWS=self.rows, OWNER_ROWS=self.owner_rows, WORLD=self.world,
                TOPK=self.local_topk, WIDTH=self.width, BLOCK=1024, num_warps=4)
        if self.packed is not None:
            self.candidates()
            self.fold()
            if self.allgather is not None:
                return self.allgather(self.selected_ids, output=out)
            return self.broadcast()
        values, ids, lengths = self.candidates(packed, owner_active)
        selected = self.fold(values, lengths, ids)
        if self.allgather is not None:
            return self.allgather(selected, output=out)
        return self.broadcast(selected)
