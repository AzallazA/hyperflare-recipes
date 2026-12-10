# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP32 distributions and speculative block correction on vocabulary shards.

Each rank retains its probabilities and exchanges compact reduction records.
Proposal scores occupy their probability destination until normalization; only
reduction records need separate scratch. Correction tiles evaluate all prepared
positions together, sharing the selected-token prefix calculation.
"""

import itertools
import os
import weakref

import torch
import triton
import triton.language as tl

from ignition.preparation.scratch import bind_scratch
from ignition.preparation.triton import launch_triton, prepare_triton
from ignition.preparation.persistent import persistent_copy, persistent_zeros
from ignition.preparation.tensor_metadata import record_numeric_tensor
from hyperflare_recipes.components.collectives import PreparedAllGather
from .markov_sampling import _row_live, _token_noise, _transition_bias, RowScaledFP8MarkovWeight
from .speculation import SpeculativeAcceptance, TARGET_RNG_DOMAIN, _geometry, _metadata, _tensor
from .vocabulary_logprobs import _raw_global_lse, _raw_local_statistics, _raw_tile_statistics

SUMMARY_WORDS = 32
NORM_STATS_WORDS = 4
_WORDS = tl.constexpr(SUMMARY_WORDS)
_RAW_STAT_WORD = tl.constexpr(SUMMARY_WORDS - 2)
_TARGET_DOMAIN = tl.constexpr(TARGET_RNG_DOMAIN)
_TRITON_INTERPRET = tl.constexpr(os.environ.get("TRITON_INTERPRET", "0").strip() == "1")

DEFAULT_VERIFY_SCORE_BLOCK = 2048
ALLOWED_VERIFY_SCORE_BLOCKS = (256, 512, 1024, 2048)
DEFAULT_VERIFY_CORRECTION_BLOCK = 256
ALLOWED_VERIFY_CORRECTION_BLOCKS = (256, 512, 1024)
DEFAULT_MARKOV_BATCHED_OPT = 3
ALLOWED_MARKOV_BATCHED_OPTS = (0, 1, 2, 3, 4)


@triton.jit
def _gpu_release_fence():
    """All-lane GPU-scope release fence before a Thread-0 atomic arrival increment.

    Triton lowers scalar ``tl.atomic_add(..., sem="acq_rel", scope="gpu")`` onto Thread 0
    only; under SM120 PTX memory-ordering rules, a preceding ``bar.sync`` orders CTA threads
    locally but does not release Threads 1..N-1's ``Partials``/``RawStats`` stores to GPU
    scope unless every writing thread executes ``fence.release.gpu`` prior to the barrier.
    """
    if not _TRITON_INTERPRET:
        _ = tl.inline_asm_elementwise(
            "fence.release.gpu; mov.u32 $0, 0;",
            "=r",
            args=[],
            dtype=tl.int32,
            is_pure=False,
            pack=1,
        )


@triton.jit
def _gpu_acquire_fence():
    """All-lane GPU-scope acquire fence after broadcasting a Thread-0 atomic arrival count.

    Triton executes scalar ``tl.atomic_add(..., sem="acq_rel", scope="gpu")`` on Thread 0 only
    and broadcasts the return value via ``bar.sync``. On SM120, Threads 1..N-1 have not acquired
    at GPU scope, so weak ``ld.global.cg`` loads in ``_reduce_row_summary_cg`` can observe stale
    ``Partials``/``RawStats`` without an all-lane ``fence.acquire.gpu;`` + CTA barrier.
    """
    if not _TRITON_INTERPRET:
        _ = tl.inline_asm_elementwise(
            "fence.acquire.gpu; mov.u32 $0, 0;",
            "=r",
            args=[],
            dtype=tl.int32,
            is_pure=False,
            pack=1,
        )
    tl.debug_barrier()


@triton.jit
def _store_neutral_summary(Summary, row, BLOCKS: tl.constexpr, RAW_TILES: tl.constexpr):
    word = tl.arange(0, _WORDS)
    record = tl.where(
        word == 0,
        -float("inf"),
        tl.where(
            word == 1,
            0.0,
            tl.where(
                word == 2,
                -float("inf"),
                tl.where(word == 3, 0.0, tl.where(word == 4, float(BLOCKS), 0.0)),
            ),
        ),
    )
    if RAW_TILES:
        record = tl.where(
            word == _RAW_STAT_WORD,
            -float("inf"),
            tl.where(word == _RAW_STAT_WORD + 1, 0.0, record),
        )
    tl.store(Summary + row * _WORDS + word, record)


@triton.jit
def _reduce_row_summary_cg(
    Partials,
    Summary,
    RawStats,
    Requested,
    Slots,
    LiveRows,
    row,
    BLOCKS: tl.constexpr,
    PAD: tl.constexpr,
    WIDTH: tl.constexpr,
    CAPACITY: tl.constexpr,
    BATCH: tl.constexpr,
    RAW_TILES: tl.constexpr,
    RAW_PAD: tl.constexpr,
    HAS_CONFIDENCE: tl.constexpr = False,
):
    PARTIAL_WORDS: tl.constexpr = 6 if HAS_CONFIDENCE else 5
    tile = tl.arange(0, PAD)
    base = Partials + row * PARTIAL_WORDS * BLOCKS + tile
    maxima = tl.load(base, tile < BLOCKS, other=-float("inf"), cache_modifier=".cg")
    weights = tl.load(base + BLOCKS, tile < BLOCKS, other=0.0, cache_modifier=".cg")
    maximum = tl.max(maxima, 0)
    origin = tl.where(tl.abs(maximum) < float("inf"), maximum, 0.0)
    scale = tl.exp(maxima - origin)
    mass = tl.sum(weights * scale, 0)
    candidates = tl.load(base + 2 * BLOCKS, tile < BLOCKS, other=-float("inf"), cache_modifier=".cg")
    selected = tl.argmax(candidates, 0, tie_break_left=True)
    ids = tl.load(base + 3 * BLOCKS, tile < BLOCKS, other=0.0, cache_modifier=".cg")
    identifier = tl.sum(tl.where(tile == selected, ids, 0.0), 0)
    bad = tl.sum(tl.load(base + 4 * BLOCKS, tile < BLOCKS, other=0.0, cache_modifier=".cg"), 0)
    word = tl.arange(0, _WORDS)
    record = tl.where(
        word == 0,
        maximum,
        tl.where(
            word == 1,
            mass,
            tl.where(word == 2, tl.max(candidates, 0), tl.where(word == 3, identifier, tl.where(word == 4, bad, 0.0))),
        ),
    )
    if HAS_CONFIDENCE:
        weights2 = tl.load(base + 5 * BLOCKS, tile < BLOCKS, other=0.0, cache_modifier=".cg")
        mass2 = tl.sum(weights2 * scale * scale, 0)
        record = tl.where(word == 5, mass2, record)
    if RAW_TILES:
        raw_maximum, raw_mass = -float("inf"), 0.0
        if _raw_logprob_requested(Requested, Slots, LiveRows, row // WIDTH, CAPACITY, BATCH):
            rtiles = tl.arange(0, RAW_PAD)
            rbase = (row * RAW_TILES + rtiles) * 2
            rmaxima = tl.load(RawStats + rbase, rtiles < RAW_TILES, other=-float("inf"), cache_modifier=".cg")
            rmasses = tl.load(RawStats + rbase + 1, rtiles < RAW_TILES, other=0.0, cache_modifier=".cg")
            raw_maximum = tl.max(rmaxima, 0)
            raw_mass = tl.sum(rmasses * tl.exp(rmaxima - tl.where(raw_maximum == -float("inf"), 0.0, raw_maximum)), 0)
        record = tl.where(
            word == _RAW_STAT_WORD,
            raw_maximum,
            tl.where(word == _RAW_STAT_WORD + 1, raw_mass, record),
        )
    tl.store(Summary + row * _WORDS + word, record)


@triton.jit
def _reduce_rows_summary_cg_2d(
    Partials,
    Summary,
    Limits,
    r_base,
    BLOCKS: tl.constexpr,
    PAD: tl.constexpr,
    ROWS_PER_CTA: tl.constexpr,
    BATCH: tl.constexpr,
    STEP: tl.constexpr,
    HAS_LIMITS: tl.constexpr,
    HAS_CONFIDENCE: tl.constexpr = False,
):
    """2D vectorized multi-row summary reduction in chunks of 2 rows (0 B stack on SM120)."""
    PARTIAL_WORDS: tl.constexpr = 6 if HAS_CONFIDENCE else 5
    tile = tl.arange(0, PAD)
    word = tl.arange(0, _WORDS)
    t_ok = tile[None, :] < BLOCKS
    for c0 in tl.static_range(0, ROWS_PER_CTA, 2):
        c_idx = c0 + tl.arange(0, 2)
        row_id = tl.minimum(r_base + c_idx, BATCH - 1)
        sub_valid = (c_idx < ROWS_PER_CTA) & (r_base + c_idx < BATCH)
        if HAS_LIMITS:
            sub_limits = tl.load(Limits + row_id, sub_valid, other=0)
            sub_active = sub_valid & (STEP < sub_limits - 1)
        else:
            sub_active = sub_valid
        if tl.sum(sub_active.to(tl.int32), 0) != 0:
            m_2d = sub_active[:, None] & t_ok
            row_off = row_id * (PARTIAL_WORDS * BLOCKS)
            base_off = row_off[:, None] + tile[None, :]
            maxima = tl.load(Partials + base_off, m_2d, other=-float("inf"), cache_modifier=".cg")
            maximum = tl.max(maxima, axis=1)
            origin = tl.where(tl.abs(maximum) < float("inf"), maximum, 0.0)
            scale = tl.exp(maxima - origin[:, None])
            weights = tl.load(Partials + base_off + BLOCKS, m_2d, other=0.0, cache_modifier=".cg")
            mass = tl.sum(weights * scale, axis=1)
            candidates = tl.load(Partials + base_off + 2 * BLOCKS, m_2d, other=-float("inf"), cache_modifier=".cg")
            cand_max, selected = tl.max(
                candidates, axis=1, return_indices=True, return_indices_tie_break_left=True,
            )
            identifier = tl.load(
                Partials + row_off + 3 * BLOCKS + selected,
                sub_active & (selected < BLOCKS),
                other=0.0,
                cache_modifier=".cg",
            )
            bad = tl.sum(tl.load(Partials + base_off + 4 * BLOCKS, m_2d, other=0.0, cache_modifier=".cg"), axis=1)
            record = tl.where(
                word[None, :] == 0,
                maximum[:, None],
                tl.where(
                    word[None, :] == 1,
                    mass[:, None],
                    tl.where(
                        word[None, :] == 2,
                        cand_max[:, None],
                        tl.where(
                            word[None, :] == 3,
                            identifier[:, None],
                            tl.where(word[None, :] == 4, bad[:, None], 0.0),
                        ),
                    ),
                ),
            )
            if HAS_CONFIDENCE:
                weights2 = tl.load(Partials + base_off + 5 * BLOCKS, m_2d, other=0.0, cache_modifier=".cg")
                mass2 = tl.sum(weights2 * scale * scale, axis=1)
                record = tl.where(word[None, :] == 5, mass2[:, None], record)
            tl.store(
                Summary + row_id[:, None] * _WORDS + word[None, :],
                record,
                tl.broadcast_to(sub_active[:, None], (2, _WORDS)),
            )


def verification_summary_words(width: int) -> int:
    """Return FP32 summary words per rank required for block verification of ``width`` columns."""
    return max(SUMMARY_WORDS, 4 * triton.next_power_of_2(int(width)))


@triton.jit
def _prepare_proposal_step_gates(
    Limits,
    Valid,
    Tokens,
    Confidence,
    StepGates,
    Slots,
    Generations,
    LiveRows,
    Generation,
    Status,
    BATCH: tl.constexpr,
    WIDTH: tl.constexpr,
    ACTIVE_STEPS: tl.constexpr,
    BATCH_PAD: tl.constexpr,
    STEP_PAD: tl.constexpr,
    CAPACITY: tl.constexpr = 1,
    RUNNING: tl.constexpr = 1,
    HAS_CONFIDENCE: tl.constexpr = False,
    HAS_LIVENESS: tl.constexpr = False,
):
    """Compute per-step proposal execution gates and clear inactive slots.

    When ``HAS_LIVENESS`` is set, non-live rows (``row >= LiveRows``, invalid
    or duplicate slots, generation mismatch, or ``Status != RUNNING``) are
    masked to zero limits (zero drafts) even if stale nonzero values remain in
    ``Limits``. Callers must still zero inactive ``token_limits`` passed to
    downstream verification so skipped proposal buffers are never read.
    """
    row = tl.arange(0, BATCH_PAD)
    step = tl.arange(0, STEP_PAD)
    row_ok = row < BATCH
    if HAS_LIVENESS:
        live_rows = tl.load(LiveRows)
        slot = tl.load(Slots + row, row_ok, other=-1).to(tl.int64)
        safe = tl.minimum(tl.maximum(slot, 0), CAPACITY - 1)
        selected = (
            row_ok
            & (row < live_rows)
            & (live_rows >= 0)
            & (live_rows <= BATCH)
            & (slot >= 0)
            & (slot < CAPACITY)
        )
        selected = selected & (
            tl.load(Generation + safe, row_ok, other=-1) == tl.load(Generations + row, row_ok, other=-2)
        )
        sharing = tl.sum((selected[None, :] & (slot[:, None] == slot[None, :])).to(tl.int32), 1)
        row_live = selected & (sharing <= 1) & (tl.load(Status + safe, row_ok, other=-1) == RUNNING)
    else:
        row_live = row_ok
    limits = tl.where(row_live, tl.load(Limits + row, row_ok, other=0), 0)
    drafts = tl.minimum(tl.maximum(limits - 1, 0), ACTIVE_STEPS)
    max_drafts = tl.max(tl.where(row_ok, drafts, 0), 0)
    gate_val = tl.where(step < max_drafts, 1, 0).to(tl.int32)
    # 4-int32 (16-byte) stride keeps every per-step gate view 16-byte aligned.
    tl.store(StepGates + step * 4, gate_val, step < ACTIVE_STEPS)
    inactive = row_ok[:, None] & (step[None, :] < WIDTH) & (step[None, :] >= drafts[:, None])
    idx = row[:, None] * WIDTH + step[None, :]
    tl.store(Valid + idx, False, mask=inactive)
    tl.store(Tokens + idx, 0, mask=inactive)
    if HAS_CONFIDENCE:
        tl.store(Confidence + idx, 0.0, mask=inactive)


@triton.jit
def _score_tiles(
    VocabularyOffset,
    Logits,
    Probabilities,
    Partials,
    Embedding,
    Head,
    HeadScale,
    Pending,
    Drafts,
    Histogram,
    Slots,
    Generations,
    LiveRows,
    Generation,
    Status,
    Params,
    TopK,
    Grammar,
    GrammarEnabled,
    Seeds,
    Offsets,
    Limits,
    SampleIndices,
    SampleLimits,
    Gate,
    logit_row_stride,
    logit_step_stride,
    hist_stride,
    mask_stride,
    Requested=None,
    RawStats=None,
    Summary=None,
    ArrivalCounts=None,
    LOCAL: tl.constexpr = 1,
    VOCAB: tl.constexpr = 1,
    WIDTH: tl.constexpr = 1,
    DRAFTS: tl.constexpr = 1,
    PREFIX: tl.constexpr = 0,
    BLOCKS: tl.constexpr = 1,
    CAPACITY: tl.constexpr = 1,
    BATCH: tl.constexpr = 1,
    RUNNING: tl.constexpr = 1,
    MARKOV: tl.constexpr = False,
    RANK: tl.constexpr = 64,
    FP8: tl.constexpr = False,
    SAMPLE: tl.constexpr = False,
    STEP: tl.constexpr = 0,
    BLOCK: tl.constexpr = 256,
    HAS_LIMITS: tl.constexpr = False,
    STAGED: tl.constexpr = False,
    PARAMETERS: tl.constexpr = 6,
    PRECOMPUTED_BIAS: tl.constexpr = False,
    HAS_INDICES: tl.constexpr = False,
    MARKOV_CHUNK: tl.constexpr = 64,
    HAS_GATE: tl.constexpr = False,
    HAS_RAW_LSE: tl.constexpr = False,
    FUSE_SUMMARY: tl.constexpr = False,
    SUMMARY_PAD: tl.constexpr = 1,
    RAW_TILES: tl.constexpr = 0,
    RAW_PAD: tl.constexpr = 0,
    HAS_CONFIDENCE: tl.constexpr = False,
):
    if HAS_GATE:
        if tl.load(Gate) == 0:
            return
    PARTIAL_WORDS: tl.constexpr = 6 if HAS_CONFIDENCE else 5
    tile, lane_row = tl.program_id(0), tl.program_id(1)
    position = STEP if SAMPLE else lane_row % WIDTH
    request_row = lane_row if SAMPLE else lane_row // WIDTH
    partial = Partials + lane_row * PARTIAL_WORDS * BLOCKS + tile
    if not SAMPLE:
        # Early exit on inactive padded request rows (request_row >= LiveRows)
        # before loading logits/histogram/penalties or writing Probabilities.
        live_rows = tl.load(LiveRows)
        if (request_row >= live_rows) | (live_rows <= 0) | (live_rows > BATCH):
            if FUSE_SUMMARY:
                if tile == 0:
                    _store_neutral_summary(Summary, lane_row, BLOCKS, RAW_TILES)
                return
            tl.store(partial, -float("inf"))
            tl.store(partial + BLOCKS, 0.0)
            tl.store(partial + 2 * BLOCKS, -float("inf"))
            tl.store(partial + 3 * BLOCKS, 0.0)
            tl.store(partial + 4 * BLOCKS, 1.0)
            if HAS_CONFIDENCE:
                tl.store(partial + 5 * BLOCKS, 0.0)
            return
    if HAS_INDICES:
        sample_limit = tl.load(SampleLimits + request_row)
        if position >= sample_limit:
            if FUSE_SUMMARY:
                if tile == 0:
                    _store_neutral_summary(Summary, lane_row, BLOCKS, RAW_TILES)
                return
            tl.store(partial, -float("inf"))
            tl.store(partial + BLOCKS, 0.0)
            tl.store(partial + 2 * BLOCKS, -float("inf"))
            tl.store(partial + 3 * BLOCKS, 0.0)
            tl.store(partial + 4 * BLOCKS, 1.0)
            if HAS_CONFIDENCE:
                tl.store(partial + 5 * BLOCKS, 0.0)
            if HAS_RAW_LSE:
                if _raw_logprob_requested(Requested, Slots, LiveRows, request_row, CAPACITY, BATCH):
                    raw_index = (lane_row * BLOCKS + tile) * 2
                    tl.store(RawStats + raw_index, -float("inf"))
                    tl.store(RawStats + raw_index + 1, 0.0)
            return
    if HAS_LIMITS:
        limit = tl.load(Limits + request_row)
        active = (position < limit - 1) if SAMPLE else (position < limit)
        if not active:
            if FUSE_SUMMARY:
                if tile == 0:
                    _store_neutral_summary(Summary, lane_row, BLOCKS, RAW_TILES)
                return
            tl.store(partial, -float("inf"))
            tl.store(partial + BLOCKS, 0.0)
            tl.store(partial + 2 * BLOCKS, -float("inf"))
            tl.store(partial + 3 * BLOCKS, 0.0)
            tl.store(partial + 4 * BLOCKS, 1.0)
            if HAS_CONFIDENCE:
                tl.store(partial + 5 * BLOCKS, 0.0)
            if HAS_RAW_LSE:
                if _raw_logprob_requested(Requested, Slots, LiveRows, request_row, CAPACITY, BATCH):
                    raw_index = (lane_row * BLOCKS + tile) * 2
                    tl.store(RawStats + raw_index, -float("inf"))
                    tl.store(RawStats + raw_index + 1, 0.0)
            return
    local_id = tile * BLOCK + tl.arange(0, BLOCK)
    global_id = tl.load(VocabularyOffset) + local_id
    present = (local_id < LOCAL) & (global_id < VOCAB)
    phys = tl.load(SampleIndices + lane_row) if HAS_INDICES else (request_row * WIDTH + position)
    if HAS_INDICES:
        value = tl.load(Logits + phys * logit_row_stride + local_id, present, other=0).to(tl.float32)
    else:
        value = tl.load(
            Logits + request_row * logit_row_stride + position * logit_step_stride + local_id, present, other=0
        ).to(tl.float32)
    if HAS_RAW_LSE:
        if _raw_logprob_requested(Requested, Slots, LiveRows, request_row, CAPACITY, BATCH):
            raw_max, raw_mass = _raw_tile_statistics(tl.where(present, value, -float("inf")))
            raw_index = (lane_row * BLOCKS + tile) * 2
            tl.store(RawStats + raw_index, raw_max)
            tl.store(RawStats + raw_index + 1, raw_mass)
    if MARKOV:
        if PRECOMPUTED_BIAS:
            # Tensor-core tiled bias [BATCH, LOCAL] computed once per step over the FP8 Markov head.
            value += tl.load(Embedding + request_row * LOCAL + local_id, present, other=0.0)
        elif STAGED:
            # ``Embedding`` is the [rows, RANK] copy _stage_markov_rows made of each request's
            # predecessor row for this step; same BF16 values, read from VRAM instead of once per tile from the table.
            value += _transition_bias(
                Embedding, Head, HeadScale, request_row, local_id, present, RANK, MARKOV_CHUNK, BLOCK, FP8
            )
        else:
            predecessor = tl.load(Pending + request_row) if STEP == 0 else tl.load(Drafts + request_row * DRAFTS + STEP - 1)
            predecessor = tl.minimum(tl.maximum(predecessor, 0), VOCAB - 1)
            value += _transition_bias(
                Embedding, Head, HeadScale, predecessor, local_id, present, RANK, MARKOV_CHUNK, BLOCK, FP8
            )
    slot = tl.minimum(tl.maximum(tl.load(Slots + request_row).to(tl.int64), 0), CAPACITY - 1)
    temperature = tl.load(Params + slot * PARAMETERS)
    repeat = tl.load(Params + slot * PARAMETERS + 3)
    presence = tl.load(Params + slot * PARAMETERS + 4)
    frequency = tl.load(Params + slot * PARAMETERS + 5)
    if (repeat != 1) | (presence.to(tl.int32, bitcast=True) != 0) | (frequency.to(tl.int32, bitcast=True) != 0):
        count = tl.load(Histogram + slot * hist_stride + global_id, present, other=0)
        for preceding in tl.static_range(PREFIX):
            if preceding < position:
                count += (global_id == tl.load(Drafts + request_row * DRAFTS + preceding)).to(tl.int32)
        repeated = tl.where(value > 0, tl.div_rn(value, repeat), value * repeat)
        value = tl.where(count > 0, repeated, value)
        value -= (count > 0).to(tl.float32) * presence
        value -= count.to(tl.float32) * frequency
    value = tl.div_rn(value, tl.where(temperature > 0, temperature, 1.0))
    if tl.load(GrammarEnabled + slot) != 0:
        allowed = tl.load(Grammar + slot * mask_stride + global_id // 32, present, other=0)
        present &= ((allowed >> (global_id % 32)) & 1) != 0
    value = tl.where(present, value, -float("inf"))
    invalid = tl.sum(((value != value) | (value == float("inf"))).to(tl.int32), 0) != 0
    if tile == 0:
        invalid |= ~_row_live(Slots, Generations, LiveRows, Generation, Status, request_row, CAPACITY, BATCH, RUNNING)
    if not SAMPLE:
        top_k = tl.load(TopK + slot)
        invalid |= (top_k > 0) & (top_k < VOCAB)
        invalid |= (tl.load(Params + slot * PARAMETERS + 1) != 1) | (tl.load(Params + slot * PARAMETERS + 2) != 0)
    maximum = tl.max(value, 0)
    stable_max = tl.where(tl.abs(maximum) < float("inf"), maximum, 0.0)
    exp_val = tl.exp(value - stable_max)
    mass = tl.sum(exp_val, 0)
    if HAS_CONFIDENCE:
        mass2 = tl.sum(exp_val * exp_val, 0)
    choice = value
    if SAMPLE:
        choice += _token_noise(tl.load(Seeds + request_row), tl.load(Offsets + request_row) + 4 * STEP, global_id)
    winner = tl.argmax(choice, 0, tie_break_left=True)
    # Scores are consumed before this same region becomes retained probabilities.
    tl.store(Probabilities + phys * LOCAL + local_id, value, local_id < LOCAL)
    tl.store(partial, maximum)
    tl.store(partial + BLOCKS, mass)
    tl.store(partial + 2 * BLOCKS, tl.max(choice, 0))
    tl.store(partial + 3 * BLOCKS, (tl.load(VocabularyOffset) + tile * BLOCK + winner).to(tl.float32))
    tl.store(partial + 4 * BLOCKS, invalid.to(tl.float32))
    if HAS_CONFIDENCE:
        tl.store(partial + 5 * BLOCKS, mass2)
    if FUSE_SUMMARY:
        _gpu_release_fence()
        tl.debug_barrier()
        arrived = tl.atomic_add(ArrivalCounts + lane_row, 1, sem="acq_rel", scope="gpu")
        if arrived == BLOCKS - 1:
            tl.atomic_xchg(ArrivalCounts + lane_row, 0, sem="release", scope="gpu")
            _gpu_acquire_fence()
            _reduce_row_summary_cg(
                Partials,
                Summary,
                RawStats,
                Requested,
                Slots,
                LiveRows,
                lane_row,
                BLOCKS,
                SUMMARY_PAD,
                WIDTH,
                CAPACITY,
                BATCH,
                RAW_TILES,
                RAW_PAD,
                HAS_CONFIDENCE,
            )


@triton.jit
def _score_tiles_markov_batched(
    VocabularyOffset,
    Logits,
    Probabilities,
    Partials,
    Embedding,
    Head,
    HeadScale,
    Pending,
    Drafts,
    Histogram,
    Slots,
    Generations,
    LiveRows,
    Generation,
    Status,
    Params,
    TopK,
    Grammar,
    GrammarEnabled,
    Seeds,
    Offsets,
    Limits,
    Gate,
    Summary,
    ArrivalCounts,
    logit_row_stride,
    logit_step_stride,
    hist_stride,
    mask_stride,
    LOCAL: tl.constexpr,
    VOCAB: tl.constexpr,
    WIDTH: tl.constexpr,
    DRAFTS: tl.constexpr,
    PREFIX: tl.constexpr,
    BLOCKS: tl.constexpr,
    CAPACITY: tl.constexpr,
    BATCH: tl.constexpr,
    RUNNING: tl.constexpr,
    MARKOV: tl.constexpr,
    RANK: tl.constexpr,
    FP8: tl.constexpr,
    SAMPLE: tl.constexpr,
    STEP: tl.constexpr,
    BLOCK: tl.constexpr,
    ROWS_PER_CTA: tl.constexpr,
    HAS_LIMITS: tl.constexpr = False,
    STAGED: tl.constexpr = False,
    PARAMETERS: tl.constexpr = 6,
    HAS_GATE: tl.constexpr = False,
    FUSE_SUMMARY: tl.constexpr = False,
    SUMMARY_PAD: tl.constexpr = 1,
    OPT_BATCHED_SUMMARY: tl.constexpr = True,
    HAS_CONFIDENCE: tl.constexpr = False,
):
    """Multi-row 2D-vectorized Tensor-Core Markov proposal scorer sharing Head loads across ROWS_PER_CTA requests."""
    if HAS_GATE:
        if tl.load(Gate) == 0:
            return
    PARTIAL_WORDS: tl.constexpr = 6 if HAS_CONFIDENCE else 5
    tile = tl.program_id(0)
    r_base = tl.program_id(1) * ROWS_PER_CTA
    cols = tl.arange(0, 16)
    r_idx = tl.minimum(r_base + cols, BATCH - 1)
    r_valid = (cols < ROWS_PER_CTA) & (r_base + cols < BATCH)
    if HAS_LIMITS:
        row_limits = tl.load(Limits + r_idx, r_valid, other=0)
        row_active = r_valid & (STEP < row_limits - 1)
        any_active = tl.sum(row_active.to(tl.int32), 0) != 0
        if not any_active:
            if FUSE_SUMMARY:
                if tile == 0:
                    word = tl.arange(0, _WORDS)
                    neutral = tl.where(
                        word == 0,
                        -float("inf"),
                        tl.where(
                            word == 1,
                            0.0,
                            tl.where(
                                word == 2,
                                -float("inf"),
                                tl.where(word == 3, 0.0, tl.where(word == 4, float(BLOCKS), 0.0)),
                            ),
                        ),
                    )
                    tl.store(
                        Summary + r_idx[:, None] * _WORDS + word[None, :],
                        tl.broadcast_to(neutral[None, :], (16, _WORDS)),
                        tl.broadcast_to(r_valid[:, None], (16, _WORDS)),
                    )
            else:
                part_ptrs = Partials + r_idx * (PARTIAL_WORDS * BLOCKS) + tile
                tl.store(part_ptrs, tl.full((16,), -float("inf"), tl.float32), r_valid)
                tl.store(part_ptrs + BLOCKS, tl.zeros((16,), tl.float32), r_valid)
                tl.store(part_ptrs + 2 * BLOCKS, tl.full((16,), -float("inf"), tl.float32), r_valid)
                tl.store(part_ptrs + 3 * BLOCKS, tl.zeros((16,), tl.float32), r_valid)
                tl.store(part_ptrs + 4 * BLOCKS, tl.full((16,), 1.0, tl.float32), r_valid)
                if HAS_CONFIDENCE:
                    tl.store(part_ptrs + 5 * BLOCKS, tl.zeros((16,), tl.float32), r_valid)
            return
    else:
        row_active = r_valid

    raw_slots = tl.load(Slots + r_idx, r_valid, other=0)
    slots = tl.minimum(tl.maximum(raw_slots, 0), CAPACITY - 1)
    invalid_live = tl.zeros((16,), dtype=tl.int1)
    if BATCH >= 16:
        if tile == 0:
            live_rows = tl.load(LiveRows)
            live_ok = (live_rows >= 0) & (live_rows <= BATCH)
            my_sel = (
                r_valid
                & live_ok
                & (r_idx < live_rows)
                & (raw_slots >= 0)
                & (raw_slots < CAPACITY)
                & (tl.load(Generation + slots, r_valid, other=-1) == tl.load(Generations + r_idx, r_valid, other=-2))
            )
            sharing = tl.zeros((16,), dtype=tl.int32)
            for o_base in tl.static_range(0, BATCH, 16):
                o_idx = tl.minimum(o_base + cols, BATCH - 1)
                o_valid = (o_base + cols) < BATCH
                o_slot = tl.load(Slots + o_idx, o_valid, other=-1)
                o_safe = tl.minimum(tl.maximum(o_slot, 0), CAPACITY - 1)
                o_sel = (
                    o_valid
                    & live_ok
                    & (o_idx < live_rows)
                    & (o_slot >= 0)
                    & (o_slot < CAPACITY)
                    & (tl.load(Generation + o_safe, o_valid, other=-1) == tl.load(Generations + o_idx, o_valid, other=-2))
                )
                sharing += tl.sum((o_sel[:, None] & (o_slot[:, None] == raw_slots[None, :])).to(tl.int32), axis=0)
            row_live = my_sel & (sharing <= 1) & (tl.load(Status + slots, r_valid, other=-1) == RUNNING)
            invalid_live = ~row_live

    vocab_offset = tl.load(VocabularyOffset)
    local_id = tile * BLOCK + tl.arange(0, BLOCK)
    global_id = vocab_offset + local_id
    present_base = (local_id < LOCAL) & (global_id < VOCAB)

    if STAGED:
        embed_row_off = r_idx * RANK
    else:
        if STEP == 0:
            preds = tl.load(Pending + r_idx, r_valid, other=0)
        else:
            preds = tl.load(Drafts + r_idx * DRAFTS + STEP - 1, r_valid, other=0)
        embed_row_off = tl.minimum(tl.maximum(preds, 0), VOCAB - 1).to(tl.int64) * RANK

    acc = tl.zeros((BLOCK, 16), dtype=tl.float32)
    for start in range(0, RANK, 64):
        col_k = start + tl.arange(0, 64)
        w = tl.load(
            Head + local_id[:, None] * RANK + col_k[None, :],
            present_base[:, None],
            other=0.0,
            eviction_policy="evict_last",
        ).to(tl.bfloat16)
        e = tl.load(
            Embedding + embed_row_off[None, :] + col_k[:, None],
            r_valid[None, :],
            other=0.0,
        ).to(tl.bfloat16)
        acc = tl.dot(w, e, acc, out_dtype=tl.float32)

    if FP8:
        scale = tl.load(HeadScale + local_id, present_base, other=0.0).to(tl.float32)
        acc = acc * scale[:, None]

    logits_ptrs = (
        Logits
        + r_idx[None, :].to(tl.int64) * logit_row_stride
        + STEP * logit_step_stride
        + local_id[:, None]
    )
    value = tl.load(logits_ptrs, present_base[:, None] & row_active[None, :], other=0.0).to(tl.float32) + acc

    params_base = Params + slots * PARAMETERS
    temperature = tl.load(params_base, row_active, other=1.0)
    repeat = tl.load(params_base + 3, row_active, other=1.0)
    presence = tl.load(params_base + 4, row_active, other=0.0)
    frequency = tl.load(params_base + 5, row_active, other=0.0)
    has_penalty = row_active & (
        (repeat != 1.0)
        | (presence.to(tl.int32, bitcast=True) != 0)
        | (frequency.to(tl.int32, bitcast=True) != 0)
    )
    if tl.sum(has_penalty.to(tl.int32), 0) != 0:
        hist_ptrs = Histogram + slots[None, :].to(tl.int64) * hist_stride + global_id[:, None]
        count = tl.load(hist_ptrs, present_base[:, None] & has_penalty[None, :], other=0)
        for preceding in tl.static_range(PREFIX):
            if preceding < STEP:
                prev_tok = tl.load(Drafts + r_idx * DRAFTS + preceding, has_penalty, other=-1)
                count += (global_id[:, None] == prev_tok[None, :]).to(tl.int32)
        inv_repeat = tl.div_rn(1.0, repeat)
        repeated = tl.where(value > 0, value * inv_repeat[None, :], value * repeat[None, :])
        penalized = tl.where(count > 0, repeated, value)
        penalized -= (count > 0).to(tl.float32) * presence[None, :]
        penalized -= count.to(tl.float32) * frequency[None, :]
        value = tl.where(has_penalty[None, :], penalized, value)

    safe_temp = tl.where(temperature > 0, temperature, 1.0)
    inv_temp = tl.div_rn(1.0, safe_temp)
    value = value * inv_temp[None, :]

    present = tl.broadcast_to(present_base[:, None], (BLOCK, 16))
    gram_on = row_active & (tl.load(GrammarEnabled + slots, row_active, other=0) != 0)
    if tl.sum(gram_on.to(tl.int32), 0) != 0:
        gram_ptrs = Grammar + slots[None, :].to(tl.int64) * mask_stride + (global_id // 32)[:, None]
        allowed = tl.load(gram_ptrs, present_base[:, None] & gram_on[None, :], other=0)
        bit_ok = ((allowed >> (global_id % 32)[:, None]) & 1) != 0
        present = present & tl.where(gram_on[None, :], bit_ok, True)

    value = tl.where(present, value, -float("inf"))
    prob_ptrs = Probabilities + (r_idx[None, :].to(tl.int64) * WIDTH + STEP) * LOCAL + local_id[:, None]
    tl.store(prob_ptrs, value, (local_id[:, None] < LOCAL) & row_active[None, :], cache_modifier=".cs")

    invalid = tl.sum(((value != value) | (value == float("inf"))).to(tl.int32), axis=0) != 0
    if BATCH >= 16:
        invalid = invalid | invalid_live
    else:
        if tile == 0:
            live_rows = tl.load(LiveRows)
            live_ok = (live_rows >= 0) & (live_rows <= BATCH)
            my_sel = (
                r_valid
                & live_ok
                & (r_idx < live_rows)
                & (raw_slots >= 0)
                & (raw_slots < CAPACITY)
                & (tl.load(Generation + slots, r_valid, other=-1) == tl.load(Generations + r_idx, r_valid, other=-2))
            )
            sharing = tl.zeros((16,), dtype=tl.int32)
            for o_base in tl.static_range(0, BATCH, 16):
                o_idx = tl.minimum(o_base + cols, BATCH - 1)
                o_valid = (o_base + cols) < BATCH
                o_slot = tl.load(Slots + o_idx, o_valid, other=-1)
                o_safe = tl.minimum(tl.maximum(o_slot, 0), CAPACITY - 1)
                o_sel = (
                    o_valid
                    & live_ok
                    & (o_idx < live_rows)
                    & (o_slot >= 0)
                    & (o_slot < CAPACITY)
                    & (tl.load(Generation + o_safe, o_valid, other=-1) == tl.load(Generations + o_idx, o_valid, other=-2))
                )
                sharing += tl.sum((o_sel[:, None] & (o_slot[:, None] == raw_slots[None, :])).to(tl.int32), axis=0)
            row_live = my_sel & (sharing <= 1) & (tl.load(Status + slots, r_valid, other=-1) == RUNNING)
            invalid = invalid | (~row_live)
    if not SAMPLE:
        top_k = tl.load(TopK + slots, row_active, other=0)
        invalid = invalid | ((top_k > 0) & (top_k < VOCAB))
        invalid = invalid | (tl.load(params_base + 1, row_active, other=1.0) != 1) | (
            tl.load(params_base + 2, row_active, other=0.0) != 0
        )

    maximum = tl.max(value, axis=0)
    stable_max = tl.where(tl.abs(maximum) < float("inf"), maximum, 0.0)
    exp_val = tl.exp(value - stable_max[None, :])
    mass = tl.sum(exp_val, axis=0)
    if HAS_CONFIDENCE:
        mass2 = tl.sum(exp_val * exp_val, axis=0)
    if SAMPLE:
        seeds = tl.load(Seeds + r_idx, row_active, other=0)
        offsets = tl.load(Offsets + r_idx, row_active, other=0) + 4 * STEP
        choice = value + _token_noise(
            tl.broadcast_to(seeds[None, :], (BLOCK, 16)),
            tl.broadcast_to(offsets[None, :], (BLOCK, 16)),
            tl.broadcast_to(global_id[:, None], (BLOCK, 16)),
        )
    else:
        choice = value
    choice_max, winner = tl.max(choice, axis=0, return_indices=True, return_indices_tie_break_left=True)

    part_ptrs = Partials + r_idx * (PARTIAL_WORDS * BLOCKS) + tile
    out_max = tl.where(row_active, maximum, -float("inf"))
    out_mass = tl.where(row_active, mass, 0.0)
    out_cmax = tl.where(row_active, choice_max, -float("inf"))
    out_win = tl.where(row_active, (vocab_offset + tile * BLOCK + winner).to(tl.float32), 0.0)
    out_inv = tl.where(row_active, invalid.to(tl.float32), 1.0)
    part_mask = row_active if FUSE_SUMMARY else r_valid
    tl.store(part_ptrs, out_max, part_mask)
    tl.store(part_ptrs + BLOCKS, out_mass, part_mask)
    tl.store(part_ptrs + 2 * BLOCKS, out_cmax, part_mask)
    tl.store(part_ptrs + 3 * BLOCKS, out_win, part_mask)
    tl.store(part_ptrs + 4 * BLOCKS, out_inv, part_mask)
    if HAS_CONFIDENCE:
        out_mass2 = tl.where(row_active, mass2, 0.0)
        tl.store(part_ptrs + 5 * BLOCKS, out_mass2, part_mask)

    if FUSE_SUMMARY:
        if HAS_LIMITS and tile == 0:
            inactive_mask = r_valid & (~row_active)
            if tl.sum(inactive_mask.to(tl.int32), 0) != 0:
                word = tl.arange(0, _WORDS)
                neutral = tl.where(
                    word == 0,
                    -float("inf"),
                    tl.where(
                        word == 1,
                        0.0,
                        tl.where(
                            word == 2,
                            -float("inf"),
                            tl.where(word == 3, 0.0, tl.where(word == 4, float(BLOCKS), 0.0)),
                        ),
                    ),
                )
                tl.store(
                    Summary + r_idx[:, None] * _WORDS + word[None, :],
                    tl.broadcast_to(neutral[None, :], (16, _WORDS)),
                    tl.broadcast_to(inactive_mask[:, None], (16, _WORDS)),
                )
        _gpu_release_fence()
        tl.debug_barrier()
        if OPT_BATCHED_SUMMARY:
            group_id = tl.program_id(1)
            arrived = tl.atomic_add(ArrivalCounts + group_id, 1, sem="acq_rel", scope="gpu")
            if arrived == BLOCKS - 1:
                tl.atomic_xchg(ArrivalCounts + group_id, 0, sem="release", scope="gpu")
                _gpu_acquire_fence()
                _reduce_rows_summary_cg_2d(
                    Partials,
                    Summary,
                    Limits,
                    r_base,
                    BLOCKS,
                    SUMMARY_PAD,
                    ROWS_PER_CTA,
                    BATCH,
                    STEP,
                    HAS_LIMITS,
                    HAS_CONFIDENCE,
                )
        else:
            arrived = tl.atomic_add(ArrivalCounts + r_idx, 1, mask=row_active, sem="acq_rel", scope="gpu")
            done = row_active & (arrived == BLOCKS - 1)
            done_bits = tl.sum(tl.where(done, 1 << cols, 0), 0)
            if done_bits != 0:
                tl.atomic_xchg(ArrivalCounts + r_idx, 0, mask=done, sem="release", scope="gpu")
                _gpu_acquire_fence()
                for i in range(ROWS_PER_CTA):
                    if (done_bits & (1 << i)) != 0:
                        _reduce_row_summary_cg(
                            Partials,
                            Summary,
                            None,
                            None,
                            None,
                            None,
                            r_base + i,
                            BLOCKS,
                            SUMMARY_PAD,
                            WIDTH,
                            CAPACITY,
                            BATCH,
                            0,
                            0,
                            HAS_CONFIDENCE,
                        )


@triton.jit
def _score_tiles_markov_batched_t(
    VocabularyOffset,
    Logits,
    Probabilities,
    Partials,
    Embedding,
    Head,
    HeadScale,
    Pending,
    Drafts,
    Histogram,
    Slots,
    Generations,
    LiveRows,
    Generation,
    Status,
    Params,
    TopK,
    Grammar,
    GrammarEnabled,
    Seeds,
    Offsets,
    Limits,
    Gate,
    Summary,
    ArrivalCounts,
    logit_row_stride,
    logit_step_stride,
    hist_stride,
    mask_stride,
    LOCAL: tl.constexpr,
    VOCAB: tl.constexpr,
    WIDTH: tl.constexpr,
    DRAFTS: tl.constexpr,
    PREFIX: tl.constexpr,
    BLOCKS: tl.constexpr,
    CAPACITY: tl.constexpr,
    BATCH: tl.constexpr,
    RUNNING: tl.constexpr,
    MARKOV: tl.constexpr,
    RANK: tl.constexpr,
    FP8: tl.constexpr,
    SAMPLE: tl.constexpr,
    STEP: tl.constexpr,
    BLOCK: tl.constexpr,
    ROWS_PER_CTA: tl.constexpr,
    HAS_LIMITS: tl.constexpr = False,
    STAGED: tl.constexpr = False,
    PARAMETERS: tl.constexpr = 6,
    HAS_GATE: tl.constexpr = False,
    FUSE_SUMMARY: tl.constexpr = False,
    SUMMARY_PAD: tl.constexpr = 1,
    OPT_BATCHED_SUMMARY: tl.constexpr = True,
    HAS_CONFIDENCE: tl.constexpr = False,
):
    """Transposed ``(16, BLOCK=128)`` Tensor-Core Markov proposal scorer (OPT=3).

    Uses ``tl.dot(e, tl.trans(w))`` so ``Logits``, ``Probabilities``, ``Histogram``, and ``Grammar``
    accesses are 100% coalesced along the inner vocab dimension, ``axis=1`` reductions are warp-local
    (zero shared-memory reduction barriers), and hoisted ``tile==0`` liveness + int32 indexing keep
    stack usage strictly 0 B across all specializations.
    """
    if HAS_GATE:
        if tl.load(Gate) == 0:
            return
    PARTIAL_WORDS: tl.constexpr = 6 if HAS_CONFIDENCE else 5
    tile = tl.program_id(0)
    r_base = tl.program_id(1) * ROWS_PER_CTA
    rows = tl.arange(0, 16)
    r_idx = tl.minimum(r_base + rows, BATCH - 1)
    r_valid = (rows < ROWS_PER_CTA) & (r_base + rows < BATCH)
    if HAS_LIMITS:
        row_limits = tl.load(Limits + r_idx, r_valid, other=0)
        row_active = r_valid & (STEP < row_limits - 1)
        any_active = tl.sum(row_active.to(tl.int32), 0) != 0
        if not any_active:
            if FUSE_SUMMARY:
                if tile == 0:
                    word = tl.arange(0, _WORDS)
                    neutral = tl.where(
                        word == 0,
                        -float("inf"),
                        tl.where(
                            word == 1,
                            0.0,
                            tl.where(
                                word == 2,
                                -float("inf"),
                                tl.where(word == 3, 0.0, tl.where(word == 4, float(BLOCKS), 0.0)),
                            ),
                        ),
                    )
                    tl.store(
                        Summary + r_idx[:, None] * _WORDS + word[None, :],
                        tl.broadcast_to(neutral[None, :], (16, _WORDS)),
                        tl.broadcast_to(r_valid[:, None], (16, _WORDS)),
                    )
            else:
                part_ptrs = Partials + r_idx * (PARTIAL_WORDS * BLOCKS) + tile
                tl.store(part_ptrs, tl.full((16,), -float("inf"), tl.float32), r_valid)
                tl.store(part_ptrs + BLOCKS, tl.zeros((16,), tl.float32), r_valid)
                tl.store(part_ptrs + 2 * BLOCKS, tl.full((16,), -float("inf"), tl.float32), r_valid)
                tl.store(part_ptrs + 3 * BLOCKS, tl.zeros((16,), tl.float32), r_valid)
                tl.store(part_ptrs + 4 * BLOCKS, tl.full((16,), 1.0, tl.float32), r_valid)
                if HAS_CONFIDENCE:
                    tl.store(part_ptrs + 5 * BLOCKS, tl.zeros((16,), tl.float32), r_valid)
            return
    else:
        row_active = r_valid

    raw_slots = tl.load(Slots + r_idx, r_valid, other=0)
    slots = tl.minimum(tl.maximum(raw_slots, 0), CAPACITY - 1)
    invalid_live = tl.zeros((16,), dtype=tl.int1)
    if tile == 0:
        live_rows = tl.load(LiveRows)
        live_ok = (live_rows >= 0) & (live_rows <= BATCH)
        my_sel = (
            r_valid
            & live_ok
            & (r_idx < live_rows)
            & (raw_slots >= 0)
            & (raw_slots < CAPACITY)
            & (tl.load(Generation + slots, r_valid, other=-1) == tl.load(Generations + r_idx, r_valid, other=-2))
        )
        sharing = tl.zeros((16,), dtype=tl.int32)
        for o_base in tl.static_range(0, BATCH, 16):
            o_idx = tl.minimum(o_base + rows, BATCH - 1)
            o_valid = (o_base + rows) < BATCH
            o_slot = tl.load(Slots + o_idx, o_valid, other=-1)
            o_safe = tl.minimum(tl.maximum(o_slot, 0), CAPACITY - 1)
            o_sel = (
                o_valid
                & live_ok
                & (o_idx < live_rows)
                & (o_slot >= 0)
                & (o_slot < CAPACITY)
                & (tl.load(Generation + o_safe, o_valid, other=-1) == tl.load(Generations + o_idx, o_valid, other=-2))
            )
            sharing += tl.sum((o_sel[:, None] & (o_slot[:, None] == raw_slots[None, :])).to(tl.int32), axis=0)
        row_live = my_sel & (sharing <= 1) & (tl.load(Status + slots, r_valid, other=-1) == RUNNING)
        invalid_live = ~row_live

    vocab_offset = tl.load(VocabularyOffset)
    local_id = tile * BLOCK + tl.arange(0, BLOCK)
    global_id = vocab_offset + local_id
    present_base = (local_id < LOCAL) & (global_id < VOCAB)

    if STAGED:
        embed_row_off = r_idx * RANK
    else:
        if STEP == 0:
            preds = tl.load(Pending + r_idx, r_valid, other=0)
        else:
            preds = tl.load(Drafts + r_idx * DRAFTS + STEP - 1, r_valid, other=0)
        embed_row_off = tl.minimum(tl.maximum(preds, 0), VOCAB - 1).to(tl.int64) * RANK

    acc = tl.zeros((16, BLOCK), dtype=tl.float32)
    for start in range(0, RANK, 64):
        col_k = start + tl.arange(0, 64)
        e = tl.load(
            Embedding + embed_row_off[:, None] + col_k[None, :],
            r_valid[:, None],
            other=0.0,
        ).to(tl.bfloat16)
        w = tl.load(
            Head + local_id[:, None] * RANK + col_k[None, :],
            present_base[:, None],
            other=0.0,
            eviction_policy="evict_last",
        ).to(tl.bfloat16)
        acc = tl.dot(e, tl.trans(w), acc, out_dtype=tl.float32)

    if FP8:
        scale = tl.load(HeadScale + local_id, present_base, other=0.0).to(tl.float32)
        acc = acc * scale[None, :]

    logits_ptrs = (
        Logits
        + r_idx[:, None].to(tl.int64) * logit_row_stride
        + STEP * logit_step_stride
        + local_id[None, :]
    )
    value = tl.load(logits_ptrs, row_active[:, None] & present_base[None, :], other=0.0).to(tl.float32) + acc

    params_base = Params + slots * PARAMETERS
    temperature = tl.load(params_base, row_active, other=1.0)
    repeat = tl.load(params_base + 3, row_active, other=1.0)
    presence = tl.load(params_base + 4, row_active, other=0.0)
    frequency = tl.load(params_base + 5, row_active, other=0.0)
    has_penalty = row_active & (
        (repeat != 1.0)
        | (presence.to(tl.int32, bitcast=True) != 0)
        | (frequency.to(tl.int32, bitcast=True) != 0)
    )
    if tl.sum(has_penalty.to(tl.int32), 0) != 0:
        hist_ptrs = Histogram + slots[:, None].to(tl.int64) * hist_stride + global_id[None, :]
        count = tl.load(hist_ptrs, has_penalty[:, None] & present_base[None, :], other=0)
        for preceding in tl.static_range(PREFIX):
            if preceding < STEP:
                prev_tok = tl.load(Drafts + r_idx * DRAFTS + preceding, has_penalty, other=-1)
                count += (global_id[None, :] == prev_tok[:, None]).to(tl.int32)
        inv_repeat = tl.div_rn(1.0, repeat)
        repeated = tl.where(value > 0, value * inv_repeat[:, None], value * repeat[:, None])
        penalized = tl.where(count > 0, repeated, value)
        penalized -= (count > 0).to(tl.float32) * presence[:, None]
        penalized -= count.to(tl.float32) * frequency[:, None]
        value = tl.where(has_penalty[:, None], penalized, value)

    safe_temp = tl.where(temperature > 0, temperature, 1.0)
    inv_temp = tl.div_rn(1.0, safe_temp)
    value = value * inv_temp[:, None]

    present = tl.broadcast_to(present_base[None, :], (16, BLOCK))
    gram_on = row_active & (tl.load(GrammarEnabled + slots, row_active, other=0) != 0)
    if tl.sum(gram_on.to(tl.int32), 0) != 0:
        gram_ptrs = Grammar + slots[:, None].to(tl.int64) * mask_stride + (global_id // 32)[None, :]
        allowed = tl.load(gram_ptrs, gram_on[:, None] & present_base[None, :], other=0)
        bit_ok = ((allowed >> (global_id % 32)[None, :]) & 1) != 0
        present = present & tl.where(gram_on[:, None], bit_ok, True)

    value = tl.where(present, value, -float("inf"))
    prob_ptrs = Probabilities + (r_idx[:, None].to(tl.int64) * WIDTH + STEP) * LOCAL + local_id[None, :]
    tl.store(prob_ptrs, value, row_active[:, None] & (local_id[None, :] < LOCAL), cache_modifier=".cs")

    invalid = (tl.sum(((value != value) | (value == float("inf"))).to(tl.int32), axis=1) != 0) | invalid_live
    if not SAMPLE:
        top_k = tl.load(TopK + slots, row_active, other=0)
        invalid = invalid | ((top_k > 0) & (top_k < VOCAB))
        invalid = invalid | (tl.load(params_base + 1, row_active, other=1.0) != 1) | (
            tl.load(params_base + 2, row_active, other=0.0) != 0
        )

    maximum = tl.max(value, axis=1)
    stable_max = tl.where(tl.abs(maximum) < float("inf"), maximum, 0.0)
    exp_val = tl.exp(value - stable_max[:, None])
    mass = tl.sum(exp_val, axis=1)
    if HAS_CONFIDENCE:
        mass2 = tl.sum(exp_val * exp_val, axis=1)
    if SAMPLE:
        seeds = tl.load(Seeds + r_idx, row_active, other=0)
        offsets = tl.load(Offsets + r_idx, row_active, other=0) + 4 * STEP
        choice = value + _token_noise(
            tl.broadcast_to(seeds[:, None], (16, BLOCK)),
            tl.broadcast_to(offsets[:, None], (16, BLOCK)),
            tl.broadcast_to(global_id[None, :], (16, BLOCK)),
        )
    else:
        choice = value
    choice_max, winner = tl.max(choice, axis=1, return_indices=True, return_indices_tie_break_left=True)

    part_ptrs = Partials + r_idx * (PARTIAL_WORDS * BLOCKS) + tile
    out_max = tl.where(row_active, maximum, -float("inf"))
    out_mass = tl.where(row_active, mass, 0.0)
    out_cmax = tl.where(row_active, choice_max, -float("inf"))
    out_win = tl.where(row_active, (vocab_offset + tile * BLOCK + winner).to(tl.float32), 0.0)
    out_inv = tl.where(row_active, invalid.to(tl.float32), 1.0)
    part_mask = row_active if FUSE_SUMMARY else r_valid
    tl.store(part_ptrs, out_max, part_mask)
    tl.store(part_ptrs + BLOCKS, out_mass, part_mask)
    tl.store(part_ptrs + 2 * BLOCKS, out_cmax, part_mask)
    tl.store(part_ptrs + 3 * BLOCKS, out_win, part_mask)
    tl.store(part_ptrs + 4 * BLOCKS, out_inv, part_mask)
    if HAS_CONFIDENCE:
        out_mass2 = tl.where(row_active, mass2, 0.0)
        tl.store(part_ptrs + 5 * BLOCKS, out_mass2, part_mask)

    if FUSE_SUMMARY:
        if HAS_LIMITS and tile == 0:
            inactive_mask = r_valid & (~row_active)
            if tl.sum(inactive_mask.to(tl.int32), 0) != 0:
                word = tl.arange(0, _WORDS)
                neutral = tl.where(
                    word == 0,
                    -float("inf"),
                    tl.where(
                        word == 1,
                        0.0,
                        tl.where(
                            word == 2,
                            -float("inf"),
                            tl.where(word == 3, 0.0, tl.where(word == 4, float(BLOCKS), 0.0)),
                        ),
                    ),
                )
                tl.store(
                    Summary + r_idx[:, None] * _WORDS + word[None, :],
                    tl.broadcast_to(neutral[None, :], (16, _WORDS)),
                    tl.broadcast_to(inactive_mask[:, None], (16, _WORDS)),
                )
        _gpu_release_fence()
        tl.debug_barrier()
        if OPT_BATCHED_SUMMARY:
            group_id = tl.program_id(1)
            arrived = tl.atomic_add(ArrivalCounts + group_id, 1, sem="acq_rel", scope="gpu")
            if arrived == BLOCKS - 1:
                tl.atomic_xchg(ArrivalCounts + group_id, 0, sem="release", scope="gpu")
                _gpu_acquire_fence()
                _reduce_rows_summary_cg_2d(
                    Partials,
                    Summary,
                    Limits,
                    r_base,
                    BLOCKS,
                    SUMMARY_PAD,
                    ROWS_PER_CTA,
                    BATCH,
                    STEP,
                    HAS_LIMITS,
                    HAS_CONFIDENCE,
                )
        else:
            arrived = tl.atomic_add(ArrivalCounts + r_idx, 1, mask=row_active, sem="acq_rel", scope="gpu")
            done = row_active & (arrived == BLOCKS - 1)
            done_bits = tl.sum(tl.where(done, 1 << rows, 0), 0)
            if done_bits != 0:
                tl.atomic_xchg(ArrivalCounts + r_idx, 0, mask=done, sem="release", scope="gpu")
                _gpu_acquire_fence()
                for i in range(ROWS_PER_CTA):
                    if (done_bits & (1 << i)) != 0:
                        _reduce_row_summary_cg(
                            Partials,
                            Summary,
                            None,
                            None,
                            None,
                            None,
                            r_base + i,
                            BLOCKS,
                            SUMMARY_PAD,
                            WIDTH,
                            CAPACITY,
                            BATCH,
                            0,
                            0,
                            HAS_CONFIDENCE,
                        )


# ---------------------------------------------------------------------------
# OPT=4: High-Occupancy CuTeDSL SM120 L2-Hot Markov Kernel
# ---------------------------------------------------------------------------
# 8 warps (256 threads), BLOCK_N=128 (16 vocab cols/warp), min_blocks_per_mp=4
# (<= 64 regs -> 4 CTAs/SM = 32 warps/SM, 4x occupancy vs Triton OPT=1/OPT=3),
# ld.global.nc.L2::256B + L2::evict_last FP8 Head, 0-bank-conflict Emb SMEM,
# warp-local quad-reduction max/sum_exp/Philox-4x32-10 Gumbel-max, 0 B stack.

try:
    import cuda.bindings.driver as _cuda_drv
    import cutlass as _cutlass
    import cutlass.cute as _cute
    from cutlass import Float32 as _F32, Int32 as _I32, Int64 as _I64, Uint32 as _U32, Uint64 as _U64
    from cutlass._mlir.dialects import llvm as _llvm
    from cutlass.cutlass_dsl import T as _T, dsl_user_op as _dsl_user_op
    from b12x._lib.compile_plan import (
        attach_programs as _attach_programs,
        compile_only_launches_enabled as _compile_only_launches_enabled,
        load_programs as _load_programs,
        planning as _compile_planning,
    )
    from b12x._lib.compiler import KernelCompileSpec as _KernelCompileSpec, compile as _b12x_compile, run_compiled as _run_compiled
    from b12x._lib.intrinsics.memory import shared_ptr_to_u32 as _shared_ptr_to_u32
    from b12x._lib.intrinsics.mma import bf16_mma_m16n8k16_f32 as _bf16_mma_m16n8k16_f32
    from b12x._lib.program_cache import program_cache as _program_cache
    from b12x._lib.utils.device import current_cuda_stream as _current_cuda_stream
    from b12x._lib.utils.pointers import make_ptr as _make_ptr

    _HAS_MARKOV_OPT4_CUTE = True
except Exception:
    _HAS_MARKOV_OPT4_CUTE = False

_MARKOV_OPT4_HANDLES = itertools.count(1)
_MARKOV_OPT4_RUNNERS: weakref.WeakValueDictionary[int, object] = weakref.WeakValueDictionary()


if _HAS_MARKOV_OPT4_CUTE:

    def _opt4_smem_allocator():
        memory_mod = getattr(_cutlass, "memory", None)
        if memory_mod is not None and hasattr(memory_mod, "SmemAllocator"):
            return memory_mod.SmemAllocator()
        return _cutlass.utils.SmemAllocator()

    @_dsl_user_op
    def _opt4_create_l2_evict_last(*, loc=None, ip=None) -> _U64:
        return _U64(
            _llvm.inline_asm(
                _T.i64(), [],
                "createpolicy.fractional.L2::evict_last.b64 $0, 1.0;",
                "=l", has_side_effects=False, is_align_stack=False,
                asm_dialect=_llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
            )
        )

    @_dsl_user_op
    def _opt4_ld_nc_l2_256b_hint_v4_u32(addr: _I64, policy: _U64, *, loc=None, ip=None):
        res = _llvm.inline_asm(
            _llvm.StructType.get_literal([_T.i32(), _T.i32(), _T.i32(), _T.i32()]),
            [_I64(addr).ir_value(loc=loc, ip=ip), _U64(policy).ir_value(loc=loc, ip=ip)],
            "ld.global.nc.L2::256B.L2::cache_hint.v4.u32 {$0, $1, $2, $3}, [$4], $5;",
            "=r,=r,=r,=r,l,l", has_side_effects=False, is_align_stack=False,
            asm_dialect=_llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
        )
        return (
            _U32(_llvm.extractvalue(_T.i32(), res, [0], loc=loc, ip=ip)),
            _U32(_llvm.extractvalue(_T.i32(), res, [1], loc=loc, ip=ip)),
            _U32(_llvm.extractvalue(_T.i32(), res, [2], loc=loc, ip=ip)),
            _U32(_llvm.extractvalue(_T.i32(), res, [3], loc=loc, ip=ip)),
        )

    @_dsl_user_op
    def _opt4_ld_nc_v2_u32(addr: _I64, *, loc=None, ip=None):
        res = _llvm.inline_asm(
            _llvm.StructType.get_literal([_T.i32(), _T.i32()]),
            [_I64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.nc.v2.u32 {$0, $1}, [$2];",
            "=r,=r,l", has_side_effects=False, is_align_stack=False,
            asm_dialect=_llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
        )
        return (
            _U32(_llvm.extractvalue(_T.i32(), res, [0], loc=loc, ip=ip)),
            _U32(_llvm.extractvalue(_T.i32(), res, [1], loc=loc, ip=ip)),
        )

    @_dsl_user_op
    def _opt4_ld_nc_u16(addr: _I64, *, loc=None, ip=None) -> _U32:
        return _U32(
            _llvm.inline_asm(
                _T.i32(), [_I64(addr).ir_value(loc=loc, ip=ip)],
                "ld.global.nc.u16 $0, [$1];",
                "=r,l", has_side_effects=False, is_align_stack=False,
                asm_dialect=_llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
            )
        )

    @_dsl_user_op
    def _opt4_ld_nc_u32(addr: _I64, *, loc=None, ip=None) -> _U32:
        return _U32(
            _llvm.inline_asm(
                _T.i32(), [_I64(addr).ir_value(loc=loc, ip=ip)],
                "ld.global.nc.u32 $0, [$1];",
                "=r,l", has_side_effects=False, is_align_stack=False,
                asm_dialect=_llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
            )
        )

    @_dsl_user_op
    def _opt4_ld_u32(addr: _I64, *, loc=None, ip=None) -> _U32:
        return _U32(
            _llvm.inline_asm(
                _T.i32(), [_I64(addr).ir_value(loc=loc, ip=ip)],
                "ld.global.u32 $0, [$1];",
                "=r,l", has_side_effects=True, is_align_stack=False,
                asm_dialect=_llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
            )
        )

    @_dsl_user_op
    def _opt4_ld_i32(addr: _I64, *, loc=None, ip=None) -> _I32:
        return _I32(
            _llvm.inline_asm(
                _T.i32(), [_I64(addr).ir_value(loc=loc, ip=ip)],
                "ld.global.s32 $0, [$1];",
                "=r,l", has_side_effects=True, is_align_stack=False,
                asm_dialect=_llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
            )
        )

    @_dsl_user_op
    def _opt4_ld_i64(addr: _I64, *, loc=None, ip=None) -> _I64:
        return _I64(
            _llvm.inline_asm(
                _T.i64(), [_I64(addr).ir_value(loc=loc, ip=ip)],
                "ld.global.s64 $0, [$1];",
                "=l,l", has_side_effects=True, is_align_stack=False,
                asm_dialect=_llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
            )
        )

    @_dsl_user_op
    def _opt4_ld_nc_f32(addr: _I64, *, loc=None, ip=None) -> _F32:
        return _F32(
            _llvm.inline_asm(
                _T.f32(), [_I64(addr).ir_value(loc=loc, ip=ip)],
                "ld.global.nc.f32 $0, [$1];",
                "=f,l", has_side_effects=False, is_align_stack=False,
                asm_dialect=_llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
            )
        )

    @_dsl_user_op
    def _opt4_ld_f32(addr: _I64, *, loc=None, ip=None) -> _F32:
        return _F32(
            _llvm.inline_asm(
                _T.f32(), [_I64(addr).ir_value(loc=loc, ip=ip)],
                "ld.global.f32 $0, [$1];",
                "=f,l", has_side_effects=True, is_align_stack=False,
                asm_dialect=_llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
            )
        )

    @_dsl_user_op
    def _opt4_ld_cg_f32(addr: _I64, *, loc=None, ip=None) -> _F32:
        return _F32(
            _llvm.inline_asm(
                _T.f32(), [_I64(addr).ir_value(loc=loc, ip=ip)],
                "ld.global.cg.f32 $0, [$1];",
                "=f,l", has_side_effects=True, is_align_stack=False,
                asm_dialect=_llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
            )
        )

    @_dsl_user_op
    def _opt4_st_f32(addr: _I64, val: _F32, *, loc=None, ip=None) -> None:
        _llvm.inline_asm(
            None, [_I64(addr).ir_value(loc=loc, ip=ip), _F32(val).ir_value(loc=loc, ip=ip)],
            "st.global.f32 [$0], $1;",
            "l,f", has_side_effects=True, is_align_stack=False,
            asm_dialect=_llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
        )

    @_dsl_user_op
    def _opt4_st_cs_f32(addr: _I64, val: _F32, *, loc=None, ip=None) -> None:
        _llvm.inline_asm(
            None, [_I64(addr).ir_value(loc=loc, ip=ip), _F32(val).ir_value(loc=loc, ip=ip)],
            "st.global.cs.f32 [$0], $1;",
            "l,f", has_side_effects=True, is_align_stack=False,
            asm_dialect=_llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
        )

    @_dsl_user_op
    def _opt4_st_shared_v2_u32(addr: _U32, v0: _U32, v1: _U32, *, loc=None, ip=None) -> None:
        _llvm.inline_asm(
            None,
            [_U32(addr).ir_value(loc=loc, ip=ip), _U32(v0).ir_value(loc=loc, ip=ip), _U32(v1).ir_value(loc=loc, ip=ip)],
            "st.shared.v2.u32 [$0], {$1, $2};",
            "r,r,r", has_side_effects=True, is_align_stack=False,
            asm_dialect=_llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
        )

    @_dsl_user_op
    def _opt4_ld_shared_v2_u32(addr: _U32, *, loc=None, ip=None):
        res = _llvm.inline_asm(
            _llvm.StructType.get_literal([_T.i32(), _T.i32()]),
            [_U32(addr).ir_value(loc=loc, ip=ip)],
            "ld.shared.v2.u32 {$0, $1}, [$2];",
            "=r,=r,r", has_side_effects=True, is_align_stack=False,
            asm_dialect=_llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
        )
        return (
            _U32(_llvm.extractvalue(_T.i32(), res, [0], loc=loc, ip=ip)),
            _U32(_llvm.extractvalue(_T.i32(), res, [1], loc=loc, ip=ip)),
        )

    @_dsl_user_op
    def _opt4_e4m3x4_to_bf16x2_pair(packed: _U32, *, loc=None, ip=None):
        res = _llvm.inline_asm(
            _llvm.StructType.get_literal([_T.i32(), _T.i32()]),
            [_U32(packed).ir_value(loc=loc, ip=ip)],
            """{
                .reg .b16 lo, hi;
                mov.b32 {lo, hi}, $2;
                cvt.rn.bf16x2.e4m3x2 $0, lo;
                cvt.rn.bf16x2.e4m3x2 $1, hi;
            }""",
            "=r,=r,r", has_side_effects=False, is_align_stack=False,
            asm_dialect=_llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
        )
        return (
            _U32(_llvm.extractvalue(_T.i32(), res, [0], loc=loc, ip=ip)),
            _U32(_llvm.extractvalue(_T.i32(), res, [1], loc=loc, ip=ip)),
        )

    @_dsl_user_op
    def _opt4_bf16_u16_to_f32(bits16: _U32, *, loc=None, ip=None) -> _F32:
        return _F32(
            _llvm.inline_asm(
                _T.f32(), [_U32(bits16).ir_value(loc=loc, ip=ip)],
                "{ .reg .b32 t; shl.b32 t, $1, 16; mov.b32 $0, t; }",
                "=f,r", has_side_effects=False, is_align_stack=False,
                asm_dialect=_llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
            )
        )

    @_dsl_user_op
    def _opt4_f32_as_u32(val: _F32, *, loc=None, ip=None) -> _U32:
        return _U32(
            _llvm.inline_asm(
                _T.i32(), [_F32(val).ir_value(loc=loc, ip=ip)],
                "mov.b32 $0, $1;",
                "=r,f", has_side_effects=False, is_align_stack=False,
                asm_dialect=_llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
            )
        )

    @_dsl_user_op
    def _opt4_u32_as_f32(val: _U32, *, loc=None, ip=None) -> _F32:
        return _F32(
            _llvm.inline_asm(
                _T.f32(), [_U32(val).ir_value(loc=loc, ip=ip)],
                "mov.b32 $0, $1;",
                "=f,r", has_side_effects=False, is_align_stack=False,
                asm_dialect=_llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
            )
        )

    @_dsl_user_op
    def _opt4_div_rn_f32(a: _F32, b: _F32, *, loc=None, ip=None) -> _F32:
        return _F32(
            _llvm.inline_asm(
                _T.f32(), [_F32(a).ir_value(loc=loc, ip=ip), _F32(b).ir_value(loc=loc, ip=ip)],
                "div.rn.f32 $0, $1, $2;",
                "=f,f,f", has_side_effects=False, is_align_stack=False,
                asm_dialect=_llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
            )
        )

    @_dsl_user_op
    def _opt4_exp_f32(x: _F32, *, loc=None, ip=None) -> _F32:
        return _F32(
            _llvm.inline_asm(
                _T.f32(), [_F32(x).ir_value(loc=loc, ip=ip)],
                "{ .reg .f32 s; mul.f32 s, $1, 0f3FB8AA3B; ex2.approx.f32 $0, s; }",
                "=f,f", has_side_effects=False, is_align_stack=False,
                asm_dialect=_llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
            )
        )

    @_dsl_user_op
    def _opt4_shfl_bfly_f32(val: _F32, mask: _I32, *, loc=None, ip=None) -> _F32:
        return _F32(
            _llvm.inline_asm(
                _T.f32(), [_F32(val).ir_value(loc=loc, ip=ip), _I32(mask).ir_value(loc=loc, ip=ip)],
                "shfl.sync.bfly.b32 $0, $1, $2, 0x1f, 0xffffffff;",
                "=f,f,r", has_side_effects=False, is_align_stack=False,
                asm_dialect=_llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
            )
        )

    @_dsl_user_op
    def _opt4_shfl_bfly_i32(val: _I32, mask: _I32, *, loc=None, ip=None) -> _I32:
        return _I32(
            _llvm.inline_asm(
                _T.i32(), [_I32(val).ir_value(loc=loc, ip=ip), _I32(mask).ir_value(loc=loc, ip=ip)],
                "shfl.sync.bfly.b32 $0, $1, $2, 0x1f, 0xffffffff;",
                "=r,r,r", has_side_effects=False, is_align_stack=False,
                asm_dialect=_llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
            )
        )

    @_dsl_user_op
    def _opt4_fence_release_gpu(*, loc=None, ip=None) -> None:
        _llvm.inline_asm(
            None, [], "fence.release.gpu;", "",
            has_side_effects=True, is_align_stack=False,
            asm_dialect=_llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
        )

    @_dsl_user_op
    def _opt4_fence_acquire_gpu(*, loc=None, ip=None) -> None:
        _llvm.inline_asm(
            None, [], "fence.acquire.gpu;", "",
            has_side_effects=True, is_align_stack=False,
            asm_dialect=_llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
        )

    @_dsl_user_op
    def _opt4_atomic_add_gpu_u32(addr: _I64, val: _U32, *, loc=None, ip=None) -> _U32:
        return _U32(
            _llvm.inline_asm(
                _T.i32(), [_I64(addr).ir_value(loc=loc, ip=ip), _U32(val).ir_value(loc=loc, ip=ip)],
                "atom.acq_rel.gpu.global.add.u32 $0, [$1], $2;",
                "=r,l,r", has_side_effects=True, is_align_stack=False,
                asm_dialect=_llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
            )
        )

    @_dsl_user_op
    def _opt4_st_release_gpu_u32(addr: _I64, val: _U32, *, loc=None, ip=None) -> None:
        _llvm.inline_asm(
            None, [_I64(addr).ir_value(loc=loc, ip=ip), _U32(val).ir_value(loc=loc, ip=ip)],
            "st.global.release.gpu.u32 [$0], $1;",
            "l,r", has_side_effects=True, is_align_stack=False,
            asm_dialect=_llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
        )

    @_dsl_user_op
    def _opt4_philox4x32_10(
        seed_lo: _U32, seed_hi: _U32, tok: _U32, draw_lo: _U32, draw_hi: _U32, *, loc=None, ip=None
    ) -> _U32:
        """Exact 10-round Philox-4x32-10 matching Triton ``tl.philox`` with GUMBEL_COUNTER_DOMAIN=0x47554D42."""
        return _U32(
            _llvm.inline_asm(
                _T.i32(),
                [
                    _U32(seed_lo).ir_value(loc=loc, ip=ip),
                    _U32(seed_hi).ir_value(loc=loc, ip=ip),
                    _U32(tok).ir_value(loc=loc, ip=ip),
                    _U32(draw_lo).ir_value(loc=loc, ip=ip),
                    _U32(draw_hi).ir_value(loc=loc, ip=ip),
                ],
                """{
                    .reg .u32 c0, c1, c2, c3, k0, k1, hi0, lo0, hi1, lo1, nc0, nc2;
                    mov.u32 k0, $1;
                    mov.u32 k1, $2;
                    mov.u32 c0, $3;
                    mov.u32 c1, $4;
                    mov.u32 c2, $5;
                    mov.u32 c3, 0x47554D42;
                    // 9 full rounds
                    .pragma "nounroll";
                    mul.hi.u32 hi1, 0xCD9E8D57, c2; mul.lo.u32 lo1, 0xCD9E8D57, c2;
                    mul.hi.u32 hi0, 0xD2511F53, c0; mul.lo.u32 lo0, 0xD2511F53, c0;
                    xor.b32 nc0, hi1, c1; xor.b32 c0, nc0, k0;
                    xor.b32 nc2, hi0, c3; xor.b32 c2, nc2, k1;
                    mov.u32 c1, lo1; mov.u32 c3, lo0;
                    add.u32 k0, k0, 0x9E3779B9; add.u32 k1, k1, 0xBB67AE85;

                    mul.hi.u32 hi1, 0xCD9E8D57, c2; mul.lo.u32 lo1, 0xCD9E8D57, c2;
                    mul.hi.u32 hi0, 0xD2511F53, c0; mul.lo.u32 lo0, 0xD2511F53, c0;
                    xor.b32 nc0, hi1, c1; xor.b32 c0, nc0, k0;
                    xor.b32 nc2, hi0, c3; xor.b32 c2, nc2, k1;
                    mov.u32 c1, lo1; mov.u32 c3, lo0;
                    add.u32 k0, k0, 0x9E3779B9; add.u32 k1, k1, 0xBB67AE85;

                    mul.hi.u32 hi1, 0xCD9E8D57, c2; mul.lo.u32 lo1, 0xCD9E8D57, c2;
                    mul.hi.u32 hi0, 0xD2511F53, c0; mul.lo.u32 lo0, 0xD2511F53, c0;
                    xor.b32 nc0, hi1, c1; xor.b32 c0, nc0, k0;
                    xor.b32 nc2, hi0, c3; xor.b32 c2, nc2, k1;
                    mov.u32 c1, lo1; mov.u32 c3, lo0;
                    add.u32 k0, k0, 0x9E3779B9; add.u32 k1, k1, 0xBB67AE85;

                    mul.hi.u32 hi1, 0xCD9E8D57, c2; mul.lo.u32 lo1, 0xCD9E8D57, c2;
                    mul.hi.u32 hi0, 0xD2511F53, c0; mul.lo.u32 lo0, 0xD2511F53, c0;
                    xor.b32 nc0, hi1, c1; xor.b32 c0, nc0, k0;
                    xor.b32 nc2, hi0, c3; xor.b32 c2, nc2, k1;
                    mov.u32 c1, lo1; mov.u32 c3, lo0;
                    add.u32 k0, k0, 0x9E3779B9; add.u32 k1, k1, 0xBB67AE85;

                    mul.hi.u32 hi1, 0xCD9E8D57, c2; mul.lo.u32 lo1, 0xCD9E8D57, c2;
                    mul.hi.u32 hi0, 0xD2511F53, c0; mul.lo.u32 lo0, 0xD2511F53, c0;
                    xor.b32 nc0, hi1, c1; xor.b32 c0, nc0, k0;
                    xor.b32 nc2, hi0, c3; xor.b32 c2, nc2, k1;
                    mov.u32 c1, lo1; mov.u32 c3, lo0;
                    add.u32 k0, k0, 0x9E3779B9; add.u32 k1, k1, 0xBB67AE85;

                    mul.hi.u32 hi1, 0xCD9E8D57, c2; mul.lo.u32 lo1, 0xCD9E8D57, c2;
                    mul.hi.u32 hi0, 0xD2511F53, c0; mul.lo.u32 lo0, 0xD2511F53, c0;
                    xor.b32 nc0, hi1, c1; xor.b32 c0, nc0, k0;
                    xor.b32 nc2, hi0, c3; xor.b32 c2, nc2, k1;
                    mov.u32 c1, lo1; mov.u32 c3, lo0;
                    add.u32 k0, k0, 0x9E3779B9; add.u32 k1, k1, 0xBB67AE85;

                    mul.hi.u32 hi1, 0xCD9E8D57, c2; mul.lo.u32 lo1, 0xCD9E8D57, c2;
                    mul.hi.u32 hi0, 0xD2511F53, c0; mul.lo.u32 lo0, 0xD2511F53, c0;
                    xor.b32 nc0, hi1, c1; xor.b32 c0, nc0, k0;
                    xor.b32 nc2, hi0, c3; xor.b32 c2, nc2, k1;
                    mov.u32 c1, lo1; mov.u32 c3, lo0;
                    add.u32 k0, k0, 0x9E3779B9; add.u32 k1, k1, 0xBB67AE85;

                    mul.hi.u32 hi1, 0xCD9E8D57, c2; mul.lo.u32 lo1, 0xCD9E8D57, c2;
                    mul.hi.u32 hi0, 0xD2511F53, c0; mul.lo.u32 lo0, 0xD2511F53, c0;
                    xor.b32 nc0, hi1, c1; xor.b32 c0, nc0, k0;
                    xor.b32 nc2, hi0, c3; xor.b32 c2, nc2, k1;
                    mov.u32 c1, lo1; mov.u32 c3, lo0;
                    add.u32 k0, k0, 0x9E3779B9; add.u32 k1, k1, 0xBB67AE85;

                    mul.hi.u32 hi1, 0xCD9E8D57, c2; mul.lo.u32 lo1, 0xCD9E8D57, c2;
                    mul.hi.u32 hi0, 0xD2511F53, c0; mul.lo.u32 lo0, 0xD2511F53, c0;
                    xor.b32 nc0, hi1, c1; xor.b32 c0, nc0, k0;
                    xor.b32 nc2, hi0, c3; xor.b32 c2, nc2, k1;
                    mov.u32 c1, lo1; mov.u32 c3, lo0;
                    add.u32 k0, k0, 0x9E3779B9; add.u32 k1, k1, 0xBB67AE85;

                    // Round 10: only c0 is needed
                    mul.hi.u32 hi1, 0xCD9E8D57, c2;
                    xor.b32 nc0, hi1, c1;
                    xor.b32 $0, nc0, k0;
                }""",
                "=r,r,r,r,r,r", has_side_effects=False, is_align_stack=False,
                asm_dialect=_llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
            )
        )

    @_cute.jit
    def _opt4_exact_log_f32(x: _F32) -> _F32:
        bits = _I32(_opt4_f32_as_u32(x))
        e = (bits - _I32(0x3F3504F3)) >> _I32(23)
        m = _opt4_u32_as_f32(_U32(bits - (e << _I32(23))))
        s = _opt4_div_rn_f32(m - _F32(1.0), m + _F32(1.0))
        s2 = s * s
        p = (((_F32(1.0 / 9.0) * s2 + _F32(1.0 / 7.0)) * s2 + _F32(1.0 / 5.0)) * s2 + _F32(1.0 / 3.0))
        two_s = _F32(2.0) * s
        ln_m = two_s + (two_s * s2) * p
        ef = _F32(e)
        return ef * _F32(0.693145751953125) + (ef * _F32(1.428606765330187e-6) + ln_m)

    @_cute.jit
    def _opt4_gumbel_noise(seed_lo: _U32, seed_hi: _U32, draw_lo: _U32, draw_hi: _U32, tok: _U32) -> _F32:
        bits = _opt4_philox4x32_10(seed_lo, seed_hi, tok, draw_lo, draw_hi)
        hi16 = _F32(bits >> _U32(16))
        lo16 = _F32(bits & _U32(65535))
        u = (hi16 * _F32(65536.0) + lo16 + _F32(0.5)) * _F32(2.3283064365386963e-10)
        u = _cutlass.min(u, _F32(0.9999999403953552))
        log1p_val = _F32(0.0)
        if u < _F32(0.5):
            s = _opt4_div_rn_f32(-u, _F32(2.0) - u)
            s2 = s * s
            p = (
                (((((_F32(1.0 / 13.0) * s2 + _F32(1.0 / 11.0)) * s2 + _F32(1.0 / 9.0)) * s2 + _F32(1.0 / 7.0)) * s2
                  + _F32(1.0 / 5.0)) * s2 + _F32(1.0 / 3.0))
            )
            two_s = _F32(2.0) * s
            log1p_val = two_s + (two_s * s2) * p
        else:
            log1p_val = _opt4_exact_log_f32(_F32(1.0) - u)
        return -_opt4_exact_log_f32(-log1p_val)

    class MarkovScoreOpt4Kernel:
        """High-occupancy SM120 CuTeDSL Markov proposal scorer (OPT=4, BLOCK_N=128, <=64 regs)."""

        def __init__(
            self,
            *,
            local: int,
            vocab: int,
            width: int,
            drafts: int,
            prefix: int,
            blocks: int,
            capacity: int,
            batch: int,
            running: int,
            rank: int,
            fp8: bool,
            step: int,
            rows_per_cta: int,
            has_limits: bool,
            staged: bool,
            parameters: int,
            has_gate: bool,
            fuse_summary: bool,
        ):
            self.local = int(local)
            self.vocab = int(vocab)
            self.width = int(width)
            self.drafts = int(drafts)
            self.prefix = int(prefix)
            self.blocks = int(blocks)
            self.capacity = int(capacity)
            self.batch = int(batch)
            self.running = int(running)
            self.rank = int(rank)
            self.fp8 = bool(fp8)
            self.step = int(step)
            self.rows_per_cta = int(rows_per_cta)
            self.has_limits = bool(has_limits)
            self.staged = bool(staged)
            self.parameters = int(parameters)
            self.has_gate = bool(has_gate)
            self.fuse_summary = bool(fuse_summary)
            # 0-bank-conflict Emb SMEM stride: +4 BF16 (+2 u32 = +8 B) per row.
            self.emb_stride_u32 = (self.rank // 2) + 2

        def _shared_storage_cls(self):
            class SharedStorage:
                pass

            SharedStorage.__annotations__ = {
                "emb_smem": _cute.struct.Align[_cute.struct.MemRange[_U32, 16 * self.emb_stride_u32], 16],
                "red_smem": _cute.struct.Align[_cute.struct.MemRange[_F32, 8 * 16 * 5], 16],
                "flags": _cute.struct.Align[_cute.struct.MemRange[_U32, 4], 16],
            }
            return _cute.struct(SharedStorage)

        @_cute.jit
        def __call__(
            self,
            vocab_offset: _cute.Pointer,
            logits: _cute.Pointer,
            probabilities: _cute.Pointer,
            partials: _cute.Pointer,
            embedding: _cute.Pointer,
            head: _cute.Pointer,
            head_scale: _cute.Pointer,
            pending: _cute.Pointer,
            drafts: _cute.Pointer,
            histogram: _cute.Pointer,
            slots: _cute.Pointer,
            generations: _cute.Pointer,
            live_rows: _cute.Pointer,
            generation: _cute.Pointer,
            status: _cute.Pointer,
            params: _cute.Pointer,
            grammar: _cute.Pointer,
            grammar_enabled: _cute.Pointer,
            seeds: _cute.Pointer,
            offsets: _cute.Pointer,
            limits: _cute.Pointer,
            gate: _cute.Pointer,
            summary: _cute.Pointer,
            arrival_counts: _cute.Pointer,
            logit_row_stride: _I64,
            logit_step_stride: _I64,
            hist_stride: _I64,
            mask_stride: _I64,
            stream: _cuda_drv.CUstream,
        ):
            grid_y = (self.batch + self.rows_per_cta - 1) // self.rows_per_cta
            self.kernel(
                vocab_offset, logits, probabilities, partials, embedding, head, head_scale,
                pending, drafts, histogram, slots, generations, live_rows, generation, status,
                params, grammar, grammar_enabled, seeds, offsets, limits, gate, summary, arrival_counts,
                logit_row_stride, logit_step_stride, hist_stride, mask_stride,
            ).launch(
                grid=(self.blocks, grid_y, 1),
                block=(256, 1, 1),
                min_blocks_per_mp=3 if self.rows_per_cta > 1 else 4,
                preferred_smem_carveout=50,
                stream=stream,
            )

        @_cute.jit
        def _score_row_4(
            self,
            r_local: _I32,
            r_idx: _I32,
            warp: _I32,
            quad: _I32,
            vocab_offset: _I32,
            c0: _I32, c1: _I32, c2: _I32, c3: _I32,
            v0: _F32, v1: _F32, v2: _F32, v3: _F32,
            logits_base: _I64,
            prob_base: _I64,
            drafts_base: _I64,
            hist_base: _I64,
            slots_base: _I64,
            params_base: _I64,
            gram_base: _I64,
            gram_en_base: _I64,
            seeds_base: _I64,
            offsets_base: _I64,
            limits_base: _I64,
            logit_row_stride: _I64,
            logit_step_stride: _I64,
            hist_stride: _I64,
            mask_stride: _I64,
            red_smem,
        ):
            row_ok = (r_local < _I32(self.rows_per_cta)) and (r_idx < _I32(self.batch))
            row_active = row_ok
            if _cutlass.const_expr(self.has_limits):
                if row_ok:
                    lim = _opt4_ld_i32(limits_base + _I64(r_idx) * _I64(4))
                    row_active = _I32(self.step) < (lim - _I32(1))
                else:
                    row_active = False

            neg_inf = _F32(-float("inf"))
            pos_inf = _F32(float("inf"))
            bad = _I32(0)
            m_val = neg_inf
            cmax = neg_inf
            cwin = _I32(0)
            if row_active:
                g0 = vocab_offset + c0
                g1 = vocab_offset + c1
                g2 = vocab_offset + c2
                g3 = vocab_offset + c3
                p0 = (c0 < _I32(self.local)) and (g0 < _I32(self.vocab))
                p1 = (c1 < _I32(self.local)) and (g1 < _I32(self.vocab))
                p2 = (c2 < _I32(self.local)) and (g2 < _I32(self.vocab))
                p3 = (c3 < _I32(self.local)) and (g3 < _I32(self.vocab))

                l_row_base = logits_base + (_I64(r_idx) * logit_row_stride + _I64(self.step) * logit_step_stride) * _I64(2)
                if p0:
                    v0 = v0 + _opt4_bf16_u16_to_f32(_opt4_ld_nc_u16(l_row_base + _I64(c0) * _I64(2)))
                if p1:
                    v1 = v1 + _opt4_bf16_u16_to_f32(_opt4_ld_nc_u16(l_row_base + _I64(c1) * _I64(2)))
                if p2:
                    v2 = v2 + _opt4_bf16_u16_to_f32(_opt4_ld_nc_u16(l_row_base + _I64(c2) * _I64(2)))
                if p3:
                    v3 = v3 + _opt4_bf16_u16_to_f32(_opt4_ld_nc_u16(l_row_base + _I64(c3) * _I64(2)))

                raw_slot = _opt4_ld_i32(slots_base + _I64(r_idx) * _I64(4))
                slot = _cutlass.min(_cutlass.max(raw_slot, _I32(0)), _I32(self.capacity - 1))
                p_ptr = params_base + _I64(slot) * _I64(self.parameters * 4)
                temperature = _opt4_ld_f32(p_ptr)
                repeat = _opt4_ld_f32(p_ptr + _I64(12))
                presence = _opt4_ld_f32(p_ptr + _I64(16))
                frequency = _opt4_ld_f32(p_ptr + _I64(20))
                has_pen = (
                    (repeat != _F32(1.0))
                    or (_opt4_f32_as_u32(presence) != _U32(0))
                    or (_opt4_f32_as_u32(frequency) != _U32(0))
                )
                if has_pen:
                    h_row = hist_base + _I64(slot) * hist_stride * _I64(4)
                    cnt0 = _opt4_ld_i32(h_row + _I64(g0) * _I64(4)) if p0 else _I32(0)
                    cnt1 = _opt4_ld_i32(h_row + _I64(g1) * _I64(4)) if p1 else _I32(0)
                    cnt2 = _opt4_ld_i32(h_row + _I64(g2) * _I64(4)) if p2 else _I32(0)
                    cnt3 = _opt4_ld_i32(h_row + _I64(g3) * _I64(4)) if p3 else _I32(0)
                    for prec in _cutlass.range_constexpr(self.prefix):
                        if _cutlass.const_expr(prec < self.step):
                            ptok = _opt4_ld_i64(drafts_base + _I64(r_idx * self.drafts + prec) * _I64(8))
                            if _I64(g0) == ptok:
                                cnt0 = cnt0 + _I32(1)
                            if _I64(g1) == ptok:
                                cnt1 = cnt1 + _I32(1)
                            if _I64(g2) == ptok:
                                cnt2 = cnt2 + _I32(1)
                            if _I64(g3) == ptok:
                                cnt3 = cnt3 + _I32(1)
                    inv_rep = _opt4_div_rn_f32(_F32(1.0), repeat)
                    if cnt0 > _I32(0):
                        v0 = (v0 * inv_rep if v0 > _F32(0.0) else v0 * repeat) - presence - _F32(cnt0) * frequency
                    if cnt1 > _I32(0):
                        v1 = (v1 * inv_rep if v1 > _F32(0.0) else v1 * repeat) - presence - _F32(cnt1) * frequency
                    if cnt2 > _I32(0):
                        v2 = (v2 * inv_rep if v2 > _F32(0.0) else v2 * repeat) - presence - _F32(cnt2) * frequency
                    if cnt3 > _I32(0):
                        v3 = (v3 * inv_rep if v3 > _F32(0.0) else v3 * repeat) - presence - _F32(cnt3) * frequency

                safe_temp = temperature if temperature > _F32(0.0) else _F32(1.0)
                inv_temp = _opt4_div_rn_f32(_F32(1.0), safe_temp)
                v0 = v0 * inv_temp
                v1 = v1 * inv_temp
                v2 = v2 * inv_temp
                v3 = v3 * inv_temp

                if _opt4_ld_i32(gram_en_base + _I64(slot) * _I64(4)) != _I32(0):
                    g_row = gram_base + _I64(slot) * mask_stride * _I64(4)
                    if p0:
                        w_g0 = _opt4_ld_u32(g_row + _I64(g0 >> _I32(5)) * _I64(4))
                        p0 = ((w_g0 >> _U32(g0 & _I32(31))) & _U32(1)) != _U32(0)
                    if p1:
                        w_g1 = _opt4_ld_u32(g_row + _I64(g1 >> _I32(5)) * _I64(4))
                        p1 = ((w_g1 >> _U32(g1 & _I32(31))) & _U32(1)) != _U32(0)
                    if p2:
                        w_g2 = _opt4_ld_u32(g_row + _I64(g2 >> _I32(5)) * _I64(4))
                        p2 = ((w_g2 >> _U32(g2 & _I32(31))) & _U32(1)) != _U32(0)
                    if p3:
                        w_g3 = _opt4_ld_u32(g_row + _I64(g3 >> _I32(5)) * _I64(4))
                        p3 = ((w_g3 >> _U32(g3 & _I32(31))) & _U32(1)) != _U32(0)

                v0 = v0 if p0 else neg_inf
                v1 = v1 if p1 else neg_inf
                v2 = v2 if p2 else neg_inf
                v3 = v3 if p3 else neg_inf

                pr_row = prob_base + (_I64(r_idx * self.width + self.step) * _I64(self.local)) * _I64(4)
                if c0 < _I32(self.local):
                    _opt4_st_cs_f32(pr_row + _I64(c0) * _I64(4), v0)
                if c1 < _I32(self.local):
                    _opt4_st_cs_f32(pr_row + _I64(c1) * _I64(4), v1)
                if c2 < _I32(self.local):
                    _opt4_st_cs_f32(pr_row + _I64(c2) * _I64(4), v2)
                if c3 < _I32(self.local):
                    _opt4_st_cs_f32(pr_row + _I64(c3) * _I64(4), v3)

                if (v0 != v0) or (v0 == pos_inf) or (v1 != v1) or (v1 == pos_inf) or (v2 != v2) or (v2 == pos_inf) or (v3 != v3) or (v3 == pos_inf):
                    bad = _I32(1)
                m_val = _cutlass.max(_cutlass.max(v0, v1), _cutlass.max(v2, v3))

                seed64 = _U64(_opt4_ld_i64(seeds_base + _I64(r_idx) * _I64(8)))
                draw64 = _U64(_opt4_ld_i64(offsets_base + _I64(r_idx) * _I64(8)) + _I64(4 * self.step))
                seed_lo = _U32(seed64 & _U64(0xFFFFFFFF))
                seed_hi = _U32(seed64 >> _U64(32))
                draw_lo = _U32(draw64 & _U64(0xFFFFFFFF))
                draw_hi = _U32(draw64 >> _U64(32))

                ch0 = v0 + _opt4_gumbel_noise(seed_lo, seed_hi, draw_lo, draw_hi, _U32(g0)) if v0 > neg_inf else neg_inf
                ch1 = v1 + _opt4_gumbel_noise(seed_lo, seed_hi, draw_lo, draw_hi, _U32(g1)) if v1 > neg_inf else neg_inf
                ch2 = v2 + _opt4_gumbel_noise(seed_lo, seed_hi, draw_lo, draw_hi, _U32(g2)) if v2 > neg_inf else neg_inf
                ch3 = v3 + _opt4_gumbel_noise(seed_lo, seed_hi, draw_lo, draw_hi, _U32(g3)) if v3 > neg_inf else neg_inf

                # Exact tie_break_left=True across c0 < c1 < c2 < c3
                cmax = ch0
                cwin = c0
                if ch1 > cmax:
                    cmax = ch1
                    cwin = c1
                if ch2 > cmax:
                    cmax = ch2
                    cwin = c2
                if ch3 > cmax:
                    cmax = ch3
                    cwin = c3

            # Warp-convergent quad butterflies (all 32 lanes execute shfl.sync with 0xffffffff).
            bad = bad | _opt4_shfl_bfly_i32(bad, _I32(1))
            bad = bad | _opt4_shfl_bfly_i32(bad, _I32(2))

            m_val = _cutlass.max(m_val, _opt4_shfl_bfly_f32(m_val, _I32(1)))
            m_val = _cutlass.max(m_val, _opt4_shfl_bfly_f32(m_val, _I32(2)))

            o_cmax = _opt4_shfl_bfly_f32(cmax, _I32(1))
            o_cwin = _opt4_shfl_bfly_i32(cwin, _I32(1))
            if (o_cmax > cmax) or ((o_cmax == cmax) and (o_cwin < cwin)):
                cmax = o_cmax
                cwin = o_cwin

            o_cmax = _opt4_shfl_bfly_f32(cmax, _I32(2))
            o_cwin = _opt4_shfl_bfly_i32(cwin, _I32(2))
            if (o_cmax > cmax) or ((o_cmax == cmax) and (o_cwin < cwin)):
                cmax = o_cmax
                cwin = o_cwin

            mass = _F32(0.0)
            if row_active:
                stab = m_val if ((m_val > neg_inf) and (m_val < pos_inf)) else _F32(0.0)
                mass = (
                    (_opt4_exp_f32(v0 - stab) if v0 > neg_inf else _F32(0.0))
                    + (_opt4_exp_f32(v1 - stab) if v1 > neg_inf else _F32(0.0))
                    + (_opt4_exp_f32(v2 - stab) if v2 > neg_inf else _F32(0.0))
                    + (_opt4_exp_f32(v3 - stab) if v3 > neg_inf else _F32(0.0))
                )
            mass = mass + _opt4_shfl_bfly_f32(mass, _I32(1))
            mass = mass + _opt4_shfl_bfly_f32(mass, _I32(2))

            if row_active and (quad == _I32(0)):
                rbase_sm = (warp * _I32(16) + r_local) * _I32(5)
                red_smem[rbase_sm + _I32(0)] = m_val
                red_smem[rbase_sm + _I32(1)] = mass
                red_smem[rbase_sm + _I32(2)] = cmax
                red_smem[rbase_sm + _I32(3)] = _F32(vocab_offset + cwin)
                red_smem[rbase_sm + _I32(4)] = _F32(bad)

        @_cute.kernel
        def kernel(
            self,
            vocab_offset_p: _cute.Pointer,
            logits_p: _cute.Pointer,
            probabilities_p: _cute.Pointer,
            partials_p: _cute.Pointer,
            embedding_p: _cute.Pointer,
            head_p: _cute.Pointer,
            head_scale_p: _cute.Pointer,
            pending_p: _cute.Pointer,
            drafts_p: _cute.Pointer,
            histogram_p: _cute.Pointer,
            slots_p: _cute.Pointer,
            generations_p: _cute.Pointer,
            live_rows_p: _cute.Pointer,
            generation_p: _cute.Pointer,
            status_p: _cute.Pointer,
            params_p: _cute.Pointer,
            grammar_p: _cute.Pointer,
            grammar_enabled_p: _cute.Pointer,
            seeds_p: _cute.Pointer,
            offsets_p: _cute.Pointer,
            limits_p: _cute.Pointer,
            gate_p: _cute.Pointer,
            summary_p: _cute.Pointer,
            arrival_counts_p: _cute.Pointer,
            logit_row_stride: _I64,
            logit_step_stride: _I64,
            hist_stride: _I64,
            mask_stride: _I64,
        ):
            tid, _, _ = _cute.arch.thread_idx()
            tile, group_id, _ = _cute.arch.block_idx()
            tid_i = _I32(tid)
            tile_i = _I32(tile)
            group_i = _I32(group_id)
            warp = tid_i >> _I32(5)
            lane = tid_i & _I32(31)
            group = lane >> _I32(2)
            quad = lane & _I32(3)
            r_base = group_i * _I32(self.rows_per_cta)

            gate_base = _I64(gate_p.toint())
            gate_open = True
            if _cutlass.const_expr(self.has_gate):
                gate_open = _opt4_ld_i32(gate_base) != _I32(0)

            if gate_open:
                storage = _opt4_smem_allocator().allocate(self._shared_storage_cls())
                emb_smem_ptr = _shared_ptr_to_u32(storage.emb_smem.data_ptr())
                red_smem = storage.red_smem.get_tensor(_cute.make_layout((8 * 16 * 5,)))
                flags_smem = storage.flags.get_tensor(_cute.make_layout((4,)))

                limits_base = _I64(limits_p.toint())
                partials_base = _I64(partials_p.toint())
                summary_base = _I64(summary_p.toint())
                neg_inf = _F32(-float("inf"))

                any_active = True
                if _cutlass.const_expr(self.has_limits):
                    if tid_i == _I32(0):
                        flags_smem[_I32(0)] = _U32(0)
                    _cute.arch.sync_threads()
                    if tid_i < _I32(self.rows_per_cta):
                        ri = r_base + tid_i
                        if ri < _I32(self.batch):
                            if _I32(self.step) < (_opt4_ld_i32(limits_base + _I64(ri) * _I64(4)) - _I32(1)):
                                flags_smem[_I32(0)] = _U32(1)
                    _cute.arch.sync_threads()
                    any_active = flags_smem[_I32(0)] != _U32(0)
                    if not any_active:
                        if _cutlass.const_expr(self.fuse_summary):
                            if tile_i == _I32(0):
                                if tid_i < _I32(self.rows_per_cta):
                                    ri = r_base + tid_i
                                    if ri < _I32(self.batch):
                                        s_row = summary_base + _I64(ri * SUMMARY_WORDS) * _I64(4)
                                        _opt4_st_f32(s_row + _I64(0), neg_inf)
                                        _opt4_st_f32(s_row + _I64(4), _F32(0.0))
                                        _opt4_st_f32(s_row + _I64(8), neg_inf)
                                        _opt4_st_f32(s_row + _I64(12), _F32(0.0))
                                        _opt4_st_f32(s_row + _I64(16), _F32(self.blocks))
                                        for w_i in _cutlass.range_constexpr(5, SUMMARY_WORDS):
                                            _opt4_st_f32(s_row + _I64(w_i * 4), _F32(0.0))
                        else:
                            if tid_i < _I32(self.rows_per_cta):
                                ri = r_base + tid_i
                                if ri < _I32(self.batch):
                                    p_off = partials_base + _I64(ri * 5 * self.blocks + tile_i) * _I64(4)
                                    _opt4_st_f32(p_off, neg_inf)
                                    _opt4_st_f32(p_off + _I64(self.blocks * 4), _F32(0.0))
                                    _opt4_st_f32(p_off + _I64(2 * self.blocks * 4), neg_inf)
                                    _opt4_st_f32(p_off + _I64(3 * self.blocks * 4), _F32(0.0))
                                    _opt4_st_f32(p_off + _I64(4 * self.blocks * 4), _F32(1.0))

                if any_active:
                    self._kernel_active_body(
                        tid_i, tile_i, group_i, warp, lane, group, quad, r_base,
                        vocab_offset_p, logits_p, probabilities_p, partials_base, embedding_p,
                        head_p, head_scale_p, pending_p, drafts_p, histogram_p, slots_p,
                        generations_p, live_rows_p, generation_p, status_p, params_p,
                        grammar_p, grammar_enabled_p, seeds_p, offsets_p, limits_base,
                        summary_base, arrival_counts_p,
                        logit_row_stride, logit_step_stride, hist_stride, mask_stride,
                        emb_smem_ptr, red_smem, flags_smem,
                    )

        @_cute.jit
        def _kernel_active_body(
            self,
            tid_i: _I32, tile_i: _I32, group_i: _I32, warp: _I32, lane: _I32, group: _I32, quad: _I32, r_base: _I32,
            vocab_offset_p: _cute.Pointer, logits_p: _cute.Pointer, probabilities_p: _cute.Pointer, partials_base: _I64,
            embedding_p: _cute.Pointer, head_p: _cute.Pointer, head_scale_p: _cute.Pointer,
            pending_p: _cute.Pointer, drafts_p: _cute.Pointer, histogram_p: _cute.Pointer,
            slots_p: _cute.Pointer, generations_p: _cute.Pointer, live_rows_p: _cute.Pointer,
            generation_p: _cute.Pointer, status_p: _cute.Pointer, params_p: _cute.Pointer,
            grammar_p: _cute.Pointer, grammar_enabled_p: _cute.Pointer,
            seeds_p: _cute.Pointer, offsets_p: _cute.Pointer, limits_base: _I64,
            summary_base: _I64, arrival_counts_p: _cute.Pointer,
            logit_row_stride: _I64, logit_step_stride: _I64, hist_stride: _I64, mask_stride: _I64,
            emb_smem_ptr: _U32, red_smem, flags_smem,
        ):
            neg_inf = _F32(-float("inf"))
            # Cooperative load of Embedding[rows_per_cta, RANK] BF16 -> emb_smem (0-bank-conflict stride)
            emb_base = _I64(embedding_p.toint())
            pending_base = _I64(pending_p.toint())
            drafts_base = _I64(drafts_p.toint())
            vecs_per_row = self.rank // 4
            total_e_vecs = 16 * vecs_per_row
            iters_e = (total_e_vecs + 255) // 256
            for ei in _cutlass.range_constexpr(iters_e):
                vidx = tid_i + _I32(ei * 256)
                if _cutlass.const_expr(total_e_vecs % 256 == 0) or vidx < _I32(total_e_vecs):
                    er = vidx // _I32(vecs_per_row)
                    ek4 = vidx % _I32(vecs_per_row)
                    e0 = _U32(0)
                    e1 = _U32(0)
                    if (er < _I32(self.rows_per_cta)) and (r_base + er < _I32(self.batch)):
                        er_idx = r_base + er
                        emb_row = _I64(er_idx)
                        if _cutlass.const_expr(not self.staged):
                            if _cutlass.const_expr(self.step == 0):
                                pred = _opt4_ld_i64(pending_base + _I64(er_idx) * _I64(8))
                            else:
                                pred = _opt4_ld_i64(drafts_base + _I64(er_idx * self.drafts + self.step - 1) * _I64(8))
                            emb_row = _cutlass.min(_cutlass.max(pred, _I64(0)), _I64(self.vocab - 1))
                        e0, e1 = _opt4_ld_nc_v2_u32(emb_base + (emb_row * _I64(self.rank) + _I64(ek4 * 4)) * _I64(2))
                    sm_off = _U32((er * _I32(self.emb_stride_u32) + ek4 * _I32(2)) * _I32(4))
                    _opt4_st_shared_v2_u32(emb_smem_ptr + sm_off, e0, e1)

            _cute.arch.sync_threads()

            vocab_offset = _opt4_ld_i32(_I64(vocab_offset_p.toint()))
            head_base = _I64(head_p.toint())
            l2_pin = _opt4_create_l2_evict_last()
            col_base = tile_i * _I32(128) + warp * _I32(16)
            hc0 = col_base + group
            hc1 = col_base + _I32(8) + group
            hc0_ok = (hc0 < _I32(self.local)) and (vocab_offset + hc0 < _I32(self.vocab))
            hc1_ok = (hc1 < _I32(self.local)) and (vocab_offset + hc1 < _I32(self.vocab))

            d0 = _F32(0.0); d1 = _F32(0.0); d2 = _F32(0.0); d3 = _F32(0.0)
            d4 = _F32(0.0); d5 = _F32(0.0); d6 = _F32(0.0); d7 = _F32(0.0)

            if _cutlass.const_expr(self.fp8):
                for k_chunk in _cutlass.range_constexpr(0, self.rank, 64):
                    w0_0 = _U32(0); w0_1 = _U32(0); w0_2 = _U32(0); w0_3 = _U32(0)
                    w1_0 = _U32(0); w1_1 = _U32(0); w1_2 = _U32(0); w1_3 = _U32(0)
                    k_byte_off = _I64(k_chunk) + _I64(quad * 16)
                    if hc0_ok:
                        w0_0, w0_1, w0_2, w0_3 = _opt4_ld_nc_l2_256b_hint_v4_u32(
                            head_base + _I64(hc0) * _I64(self.rank) + k_byte_off, l2_pin
                        )
                    if hc1_ok:
                        w1_0, w1_1, w1_2, w1_3 = _opt4_ld_nc_l2_256b_hint_v4_u32(
                            head_base + _I64(hc1) * _I64(self.rank) + k_byte_off, l2_pin
                        )
                    w0_arr = (w0_0, w0_1, w0_2, w0_3)
                    w1_arr = (w1_0, w1_1, w1_2, w1_3)
                    for s in _cutlass.range_constexpr(4):
                        k_u32 = _I32(k_chunk // 2) + quad * _I32(8) + _I32(s * 2)
                        a0, a2 = _opt4_ld_shared_v2_u32(
                            emb_smem_ptr + _U32((group * _I32(self.emb_stride_u32) + k_u32) * _I32(4))
                        )
                        a1 = _U32(0); a3 = _U32(0)
                        if _cutlass.const_expr(self.rows_per_cta > 8):
                            a1, a3 = _opt4_ld_shared_v2_u32(
                                emb_smem_ptr + _U32(((group + _I32(8)) * _I32(self.emb_stride_u32) + k_u32) * _I32(4))
                            )
                        b0, b1 = _opt4_e4m3x4_to_bf16x2_pair(w0_arr[s])
                        d0, d1, d2, d3 = _bf16_mma_m16n8k16_f32(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1)
                        b2, b3 = _opt4_e4m3x4_to_bf16x2_pair(w1_arr[s])
                        d4, d5, d6, d7 = _bf16_mma_m16n8k16_f32(d4, d5, d6, d7, a0, a1, a2, a3, b2, b3)
            else:
                for k_chunk in _cutlass.range_constexpr(0, self.rank, 32):
                    w0_0 = _U32(0); w0_1 = _U32(0); w0_2 = _U32(0); w0_3 = _U32(0)
                    w1_0 = _U32(0); w1_1 = _U32(0); w1_2 = _U32(0); w1_3 = _U32(0)
                    k_byte_off = (_I64(k_chunk) + _I64(quad * 8)) * _I64(2)
                    if hc0_ok:
                        w0_0, w0_1, w0_2, w0_3 = _opt4_ld_nc_l2_256b_hint_v4_u32(
                            head_base + _I64(hc0) * _I64(self.rank * 2) + k_byte_off, l2_pin
                        )
                    if hc1_ok:
                        w1_0, w1_1, w1_2, w1_3 = _opt4_ld_nc_l2_256b_hint_v4_u32(
                            head_base + _I64(hc1) * _I64(self.rank * 2) + k_byte_off, l2_pin
                        )
                    w0_pairs = ((w0_0, w0_1), (w0_2, w0_3))
                    w1_pairs = ((w1_0, w1_1), (w1_2, w1_3))
                    for s in _cutlass.range_constexpr(2):
                        k_u32 = _I32(k_chunk // 2) + quad * _I32(4) + _I32(s * 2)
                        a0, a2 = _opt4_ld_shared_v2_u32(
                            emb_smem_ptr + _U32((group * _I32(self.emb_stride_u32) + k_u32) * _I32(4))
                        )
                        a1 = _U32(0); a3 = _U32(0)
                        if _cutlass.const_expr(self.rows_per_cta > 8):
                            a1, a3 = _opt4_ld_shared_v2_u32(
                                emb_smem_ptr + _U32(((group + _I32(8)) * _I32(self.emb_stride_u32) + k_u32) * _I32(4))
                            )
                        d0, d1, d2, d3 = _bf16_mma_m16n8k16_f32(
                            d0, d1, d2, d3, a0, a1, a2, a3, w0_pairs[s][0], w0_pairs[s][1]
                        )
                        d4, d5, d6, d7 = _bf16_mma_m16n8k16_f32(
                            d4, d5, d6, d7, a0, a1, a2, a3, w1_pairs[s][0], w1_pairs[s][1]
                        )

            c0 = col_base + quad * _I32(2)
            c1 = c0 + _I32(1)
            c2 = col_base + _I32(8) + quad * _I32(2)
            c3 = c2 + _I32(1)

            if _cutlass.const_expr(self.fp8):
                hs_base = _I64(head_scale_p.toint())
                sc0 = _opt4_ld_nc_f32(hs_base + _I64(c0) * _I64(4)) if (c0 < _I32(self.local) and vocab_offset + c0 < _I32(self.vocab)) else _F32(0.0)
                sc1 = _opt4_ld_nc_f32(hs_base + _I64(c1) * _I64(4)) if (c1 < _I32(self.local) and vocab_offset + c1 < _I32(self.vocab)) else _F32(0.0)
                sc2 = _opt4_ld_nc_f32(hs_base + _I64(c2) * _I64(4)) if (c2 < _I32(self.local) and vocab_offset + c2 < _I32(self.vocab)) else _F32(0.0)
                sc3 = _opt4_ld_nc_f32(hs_base + _I64(c3) * _I64(4)) if (c3 < _I32(self.local) and vocab_offset + c3 < _I32(self.vocab)) else _F32(0.0)
                d0 = d0 * sc0; d1 = d1 * sc1; d4 = d4 * sc2; d5 = d5 * sc3
                if _cutlass.const_expr(self.rows_per_cta > 8):
                    d2 = d2 * sc0; d3 = d3 * sc1; d6 = d6 * sc2; d7 = d7 * sc3

            logits_base = _I64(logits_p.toint())
            prob_base = _I64(probabilities_p.toint())
            hist_base = _I64(histogram_p.toint())
            slots_base = _I64(slots_p.toint())
            params_base = _I64(params_p.toint())
            gram_base = _I64(grammar_p.toint())
            gram_en_base = _I64(grammar_enabled_p.toint())
            seeds_base = _I64(seeds_p.toint())
            offsets_base = _I64(offsets_p.toint())

            self._score_row_4(
                group, r_base + group, warp, quad, vocab_offset,
                c0, c1, c2, c3, d0, d1, d4, d5,
                logits_base, prob_base, drafts_base, hist_base, slots_base, params_base,
                gram_base, gram_en_base, seeds_base, offsets_base, limits_base,
                logit_row_stride, logit_step_stride, hist_stride, mask_stride, red_smem,
            )
            if _cutlass.const_expr(self.rows_per_cta > 8):
                self._score_row_4(
                    group + _I32(8), r_base + group + _I32(8), warp, quad, vocab_offset,
                    c0, c1, c2, c3, d2, d3, d6, d7,
                    logits_base, prob_base, drafts_base, hist_base, slots_base, params_base,
                    gram_base, gram_en_base, seeds_base, offsets_base, limits_base,
                    logit_row_stride, logit_step_stride, hist_stride, mask_stride, red_smem,
                )

            _cute.arch.sync_threads()

            # Cross-warp CTA reduction: Warp 0 lanes 0..rows_per_cta-1 reduce across 8 warps.
            if tid_i < _I32(self.rows_per_cta):
                ri = r_base + tid_i
                if ri < _I32(self.batch):
                    row_active = True
                    if _cutlass.const_expr(self.has_limits):
                        row_active = _I32(self.step) < (_opt4_ld_i32(limits_base + _I64(ri) * _I64(4)) - _I32(1))
                    if row_active:
                        m_all = red_smem[tid_i * _I32(5) + _I32(0)]
                        cmax_all = red_smem[tid_i * _I32(5) + _I32(2)]
                        cwin_all = red_smem[tid_i * _I32(5) + _I32(3)]
                        bad_all = red_smem[tid_i * _I32(5) + _I32(4)]
                        for w_i in _cutlass.range_constexpr(1, 8):
                            off_w = (w_i * _I32(16) + tid_i) * _I32(5)
                            mw = red_smem[off_w + _I32(0)]
                            cmw = red_smem[off_w + _I32(2)]
                            winw = red_smem[off_w + _I32(3)]
                            bw = red_smem[off_w + _I32(4)]
                            if mw > m_all:
                                m_all = mw
                            # Strict > preserves tie_break_left=True because w_i is strictly ascending in vocab ID.
                            if cmw > cmax_all:
                                cmax_all = cmw
                                cwin_all = winw
                            bad_all = bad_all + bw
                        pos_inf = _F32(float("inf"))
                        stab_all = m_all if ((m_all > neg_inf) and (m_all < pos_inf)) else _F32(0.0)
                        mass_all = _F32(0.0)
                        for w_i in _cutlass.range_constexpr(8):
                            off_w = (w_i * _I32(16) + tid_i) * _I32(5)
                            mw = red_smem[off_w + _I32(0)]
                            sw = red_smem[off_w + _I32(1)]
                            if mw > neg_inf:
                                mass_all = mass_all + sw * _opt4_exp_f32(mw - stab_all)
                        inv_flag = _F32(1.0) if (bad_all > _F32(0.0)) else _F32(0.0)
                        if tile_i == _I32(0):
                            live_n = _opt4_ld_i32(_I64(live_rows_p.toint()))
                            live_ok = (live_n >= _I32(0)) and (live_n <= _I32(self.batch))
                            raw_s = _opt4_ld_i32(slots_base + _I64(ri) * _I64(4))
                            safe_s = _cutlass.min(_cutlass.max(raw_s, _I32(0)), _I32(self.capacity - 1))
                            gen_tbl_base = _I64(generation_p.toint())
                            gens_base = _I64(generations_p.toint())
                            st_tbl_base = _I64(status_p.toint())
                            my_sel = (
                                live_ok
                                and (ri < live_n)
                                and (raw_s >= _I32(0))
                                and (raw_s < _I32(self.capacity))
                                and (_opt4_ld_i64(gen_tbl_base + _I64(safe_s) * _I64(8)) == _opt4_ld_i64(gens_base + _I64(ri) * _I64(8)))
                            )
                            sharing = _I32(0)
                            if my_sel:
                                for oi in _cutlass.range(self.batch, unroll=1):
                                    oslot = _opt4_ld_i32(slots_base + _I64(oi) * _I64(4))
                                    if oslot == raw_s:
                                        osafe = _cutlass.min(_cutlass.max(oslot, _I32(0)), _I32(self.capacity - 1))
                                        if (
                                            (oi < live_n)
                                            and (_opt4_ld_i64(gen_tbl_base + _I64(osafe) * _I64(8)) == _opt4_ld_i64(gens_base + _I64(oi) * _I64(8)))
                                        ):
                                            sharing = sharing + _I32(1)
                            row_live = my_sel and (sharing <= _I32(1)) and (_opt4_ld_i32(st_tbl_base + _I64(safe_s) * _I64(4)) == _I32(self.running))
                            if not row_live:
                                inv_flag = _F32(1.0)
                        p_off = partials_base + _I64(ri * 5 * self.blocks + tile_i) * _I64(4)
                        _opt4_st_f32(p_off, m_all)
                        _opt4_st_f32(p_off + _I64(self.blocks * 4), mass_all)
                        _opt4_st_f32(p_off + _I64(2 * self.blocks * 4), cmax_all)
                        _opt4_st_f32(p_off + _I64(3 * self.blocks * 4), cwin_all)
                        _opt4_st_f32(p_off + _I64(4 * self.blocks * 4), inv_flag)
                    else:
                        if _cutlass.const_expr(not self.fuse_summary):
                            p_off = partials_base + _I64(ri * 5 * self.blocks + tile_i) * _I64(4)
                            _opt4_st_f32(p_off, neg_inf)
                            _opt4_st_f32(p_off + _I64(self.blocks * 4), _F32(0.0))
                            _opt4_st_f32(p_off + _I64(2 * self.blocks * 4), neg_inf)
                            _opt4_st_f32(p_off + _I64(3 * self.blocks * 4), _F32(0.0))
                            _opt4_st_f32(p_off + _I64(4 * self.blocks * 4), _F32(1.0))
                        elif tile_i == _I32(0):
                            s_row = summary_base + _I64(ri * SUMMARY_WORDS) * _I64(4)
                            _opt4_st_f32(s_row + _I64(0), neg_inf)
                            _opt4_st_f32(s_row + _I64(4), _F32(0.0))
                            _opt4_st_f32(s_row + _I64(8), neg_inf)
                            _opt4_st_f32(s_row + _I64(12), _F32(0.0))
                            _opt4_st_f32(s_row + _I64(16), _F32(self.blocks))
                            for w_i in _cutlass.range_constexpr(5, SUMMARY_WORDS):
                                _opt4_st_f32(s_row + _I64(w_i * 4), _F32(0.0))

            if _cutlass.const_expr(self.fuse_summary):
                _opt4_fence_release_gpu()
                _cute.arch.sync_threads()
                arr_addr = _I64(arrival_counts_p.toint()) + _I64(group_i) * _I64(4)
                if tid_i == _I32(0):
                    arrived = _opt4_atomic_add_gpu_u32(arr_addr, _U32(1))
                    if arrived == _U32(self.blocks - 1):
                        _opt4_st_release_gpu_u32(arr_addr, _U32(0))
                        flags_smem[_I32(1)] = _U32(1)
                    else:
                        flags_smem[_I32(1)] = _U32(0)
                _cute.arch.sync_threads()
                if flags_smem[_I32(1)] == _U32(1):
                    _opt4_fence_acquire_gpu()
                    pos_inf = _F32(float("inf"))
                    for pass_r in _cutlass.range_constexpr(2):
                        r_loc = warp + _I32(pass_r * 8)
                        ri = r_base + r_loc
                        if (r_loc < _I32(self.rows_per_cta)) and (ri < _I32(self.batch)):
                            r_act = True
                            if _cutlass.const_expr(self.has_limits):
                                r_act = _I32(self.step) < (_opt4_ld_i32(limits_base + _I64(ri) * _I64(4)) - _I32(1))
                            if r_act:
                                row_p_base = partials_base + _I64(ri * 5 * self.blocks) * _I64(4)
                                loc_max = neg_inf
                                loc_cmax = neg_inf
                                loc_btile = _I32(0)
                                loc_bad = _F32(0.0)
                                t_idx = lane
                                while t_idx < _I32(self.blocks):
                                    t_off = _I64(t_idx) * _I64(4)
                                    mt = _opt4_ld_cg_f32(row_p_base + t_off)
                                    cmt = _opt4_ld_cg_f32(row_p_base + _I64(2 * self.blocks * 4) + t_off)
                                    bt = _opt4_ld_cg_f32(row_p_base + _I64(4 * self.blocks * 4) + t_off)
                                    if mt > loc_max:
                                        loc_max = mt
                                    if (cmt > loc_cmax) or ((t_idx == lane) and (loc_cmax == neg_inf)):
                                        loc_cmax = cmt
                                        loc_btile = t_idx
                                    loc_bad = loc_bad + bt
                                    t_idx = t_idx + _I32(32)
                                if lane >= _I32(self.blocks):
                                    loc_btile = _I32(self.blocks)
                                # Warp-reduce max, (cmax, best_tile) tie_break_left, bad
                                for sh_i in _cutlass.range_constexpr(5):
                                    sh = 16 >> sh_i
                                    om = _opt4_shfl_bfly_f32(loc_max, _I32(sh))
                                    if om > loc_max:
                                        loc_max = om
                                    ocm = _opt4_shfl_bfly_f32(loc_cmax, _I32(sh))
                                    obt = _opt4_shfl_bfly_i32(loc_btile, _I32(sh))
                                    if (ocm > loc_cmax) or ((ocm == loc_cmax) and (obt < loc_btile)):
                                        loc_cmax = ocm
                                        loc_btile = obt
                                    loc_bad = loc_bad + _opt4_shfl_bfly_f32(loc_bad, _I32(sh))
                                origin = loc_max if ((loc_max > neg_inf) and (loc_max < pos_inf)) else _F32(0.0)
                                loc_mass = _F32(0.0)
                                t_idx = lane
                                while t_idx < _I32(self.blocks):
                                    t_off = _I64(t_idx) * _I64(4)
                                    mt = _opt4_ld_cg_f32(row_p_base + t_off)
                                    wt = _opt4_ld_cg_f32(row_p_base + _I64(self.blocks * 4) + t_off)
                                    if mt > neg_inf:
                                        loc_mass = loc_mass + wt * _opt4_exp_f32(mt - origin)
                                    t_idx = t_idx + _I32(32)
                                for sh_i in _cutlass.range_constexpr(5):
                                    sh = 16 >> sh_i
                                    loc_mass = loc_mass + _opt4_shfl_bfly_f32(loc_mass, _I32(sh))
                                winner_id = (
                                    _opt4_ld_cg_f32(row_p_base + _I64((3 * self.blocks + loc_btile) * 4))
                                    if loc_btile < _I32(self.blocks)
                                    else _F32(0.0)
                                )
                                if lane < _I32(SUMMARY_WORDS):
                                    s_val = _F32(0.0)
                                    if lane == _I32(0):
                                        s_val = loc_max
                                    elif lane == _I32(1):
                                        s_val = loc_mass
                                    elif lane == _I32(2):
                                        s_val = loc_cmax
                                    elif lane == _I32(3):
                                        s_val = winner_id
                                    elif lane == _I32(4):
                                        s_val = loc_bad
                                    _opt4_st_f32(summary_base + _I64(ri * SUMMARY_WORDS + lane) * _I64(4), s_val)

    @_program_cache
    def _compile_markov_opt4_cached(
        ordinal: int,
        local: int,
        vocab: int,
        width: int,
        drafts: int,
        prefix: int,
        blocks: int,
        capacity: int,
        batch: int,
        running: int,
        rank: int,
        fp8: bool,
        step: int,
        rows_per_cta: int,
        has_limits: bool,
        staged: bool,
        parameters: int,
        has_gate: bool,
        fuse_summary: bool,
    ):
        kernel = MarkovScoreOpt4Kernel(
            local=local, vocab=vocab, width=width, drafts=drafts, prefix=prefix, blocks=blocks,
            capacity=capacity, batch=batch, running=running, rank=rank, fp8=fp8, step=step,
            rows_per_cta=rows_per_cta, has_limits=has_limits, staged=staged, parameters=parameters,
            has_gate=has_gate, fuse_summary=fuse_summary,
        )
        key = (
            local, vocab, width, drafts, prefix, blocks, capacity, batch, running, rank,
            fp8, step, rows_per_cta, has_limits, staged, parameters, has_gate, fuse_summary,
        )
        fake_ptrs = (
            _make_ptr(_I32, 16, _cute.AddressSpace.gmem, assumed_align=4),    # vocab_offset
            _make_ptr(_U32, 16, _cute.AddressSpace.gmem, assumed_align=4),    # logits
            _make_ptr(_F32, 16, _cute.AddressSpace.gmem, assumed_align=4),    # probabilities
            _make_ptr(_F32, 16, _cute.AddressSpace.gmem, assumed_align=4),    # partials
            _make_ptr(_U32, 16, _cute.AddressSpace.gmem, assumed_align=16),   # embedding
            _make_ptr(_U32, 16, _cute.AddressSpace.gmem, assumed_align=16),   # head
            _make_ptr(_F32, 16, _cute.AddressSpace.gmem, assumed_align=4),    # head_scale
            _make_ptr(_I64, 16, _cute.AddressSpace.gmem, assumed_align=8),    # pending
            _make_ptr(_I64, 16, _cute.AddressSpace.gmem, assumed_align=8),    # drafts
            _make_ptr(_I32, 16, _cute.AddressSpace.gmem, assumed_align=4),    # histogram
            _make_ptr(_I32, 16, _cute.AddressSpace.gmem, assumed_align=4),    # slots
            _make_ptr(_I64, 16, _cute.AddressSpace.gmem, assumed_align=8),    # generations
            _make_ptr(_I32, 16, _cute.AddressSpace.gmem, assumed_align=4),    # live_rows
            _make_ptr(_I64, 16, _cute.AddressSpace.gmem, assumed_align=8),    # generation
            _make_ptr(_I32, 16, _cute.AddressSpace.gmem, assumed_align=4),    # status
            _make_ptr(_F32, 16, _cute.AddressSpace.gmem, assumed_align=4),    # params
            _make_ptr(_I32, 16, _cute.AddressSpace.gmem, assumed_align=4),    # grammar
            _make_ptr(_I32, 16, _cute.AddressSpace.gmem, assumed_align=4),    # grammar_enabled
            _make_ptr(_I64, 16, _cute.AddressSpace.gmem, assumed_align=8),    # seeds
            _make_ptr(_I64, 16, _cute.AddressSpace.gmem, assumed_align=8),    # offsets
            _make_ptr(_I32, 16, _cute.AddressSpace.gmem, assumed_align=4),    # limits
            _make_ptr(_I32, 16, _cute.AddressSpace.gmem, assumed_align=4),    # gate
            _make_ptr(_F32, 16, _cute.AddressSpace.gmem, assumed_align=4),    # summary
            _make_ptr(_I32, 16, _cute.AddressSpace.gmem, assumed_align=4),    # arrival_counts
        )
        with torch.cuda.device(ordinal):
            raw = _b12x_compile(
                kernel,
                *fake_ptrs,
                _I64(local * width), _I64(local), _I64(vocab), _I64((vocab + 31) // 32),
                _current_cuda_stream(),
                compile_spec=_KernelCompileSpec.from_key("flare.markov_score_opt4", 3, key),
            )

        def run(
            vocab_offset, logits, probabilities, partials, embedding, head, head_scale,
            pending, drafts, histogram, slots, generations, live_rows, generation, status,
            params, grammar, grammar_enabled, seeds, offsets, limits, gate, summary, arrival_counts,
            logit_row_stride, logit_step_stride, hist_stride, mask_stride,
        ):
            def _ptr(t, ty, align=4, fallback=vocab_offset):
                src = fallback if t is None else t
                return _make_ptr(ty, src.data_ptr(), _cute.AddressSpace.gmem, assumed_align=align)

            _run_compiled(
                raw,
                (
                    _ptr(vocab_offset, _I32, 4),
                    _ptr(logits, _U32, 4),
                    _ptr(probabilities, _F32, 4),
                    _ptr(partials, _F32, 4),
                    _ptr(embedding, _U32, 16),
                    _ptr(head, _U32, 16),
                    _ptr(head_scale, _F32, 4),
                    _ptr(pending, _I64, 8),
                    _ptr(drafts, _I64, 8),
                    _ptr(histogram, _I32, 4),
                    _ptr(slots, _I32, 4),
                    _ptr(generations, _I64, 8),
                    _ptr(live_rows, _I32, 4),
                    _ptr(generation, _I64, 8),
                    _ptr(status, _I32, 4),
                    _ptr(params, _F32, 4),
                    _ptr(grammar, _I32, 4),
                    _ptr(grammar_enabled, _I32, 4),
                    _ptr(seeds, _I64, 8),
                    _ptr(offsets, _I64, 8),
                    _ptr(limits, _I32, 4),
                    _ptr(gate, _I32, 4),
                    _ptr(summary, _F32, 4),
                    _ptr(arrival_counts, _I32, 4),
                    _I64(logit_row_stride),
                    _I64(logit_step_stride),
                    _I64(hist_stride),
                    _I64(mask_stride),
                    _current_cuda_stream(),
                ),
            )

        return _attach_programs(run, raw)


@torch.library.custom_op(
    "flare::markov_score_opt4",
    mutates_args=("probabilities", "partials", "summary", "arrival_counts"),
)
def _markov_score_opt4_op(
    vocab_offset: torch.Tensor,
    logits: torch.Tensor,
    probabilities: torch.Tensor,
    partials: torch.Tensor,
    embedding: torch.Tensor,
    head: torch.Tensor,
    head_scale: torch.Tensor | None,
    pending: torch.Tensor,
    drafts: torch.Tensor,
    histogram: torch.Tensor,
    slots: torch.Tensor,
    generations: torch.Tensor,
    live_rows: torch.Tensor,
    generation: torch.Tensor,
    status: torch.Tensor,
    params: torch.Tensor,
    grammar: torch.Tensor,
    grammar_enabled: torch.Tensor,
    seeds: torch.Tensor,
    offsets: torch.Tensor,
    limits: torch.Tensor | None,
    gate: torch.Tensor | None,
    summary: torch.Tensor,
    arrival_counts: torch.Tensor | None,
    logit_row_stride: int,
    logit_step_stride: int,
    hist_stride: int,
    mask_stride: int,
    runner_handle: int,
) -> None:
    _MARKOV_OPT4_RUNNERS[runner_handle](
        vocab_offset, logits, probabilities, partials, embedding, head, head_scale,
        pending, drafts, histogram, slots, generations, live_rows, generation, status,
        params, grammar, grammar_enabled, seeds, offsets, limits, gate, summary, arrival_counts,
        logit_row_stride, logit_step_stride, hist_stride, mask_stride,
    )


@_markov_score_opt4_op.register_fake
def _markov_score_opt4_op_fake(
    vocab_offset, logits, probabilities, partials, embedding, head, head_scale,
    pending, drafts, histogram, slots, generations, live_rows, generation, status,
    params, grammar, grammar_enabled, seeds, offsets, limits, gate, summary, arrival_counts,
    logit_row_stride, logit_step_stride, hist_stride, mask_stride, runner_handle,
) -> None:
    pass


class _PreparedMarkovOpt4Op:
    """Prepared CuTeDSL OPT=4 Markov operation matching PreparedTritonOperation's functional slot contract."""

    def __init__(self, args: tuple, runner_handle: int, runner: object = None):
        self.args = args
        self.runner_handle = runner_handle
        self._runner = runner
        self.local_slots: tuple = ()
        if runner is not None:
            if _HAS_MARKOV_OPT4_CUTE and hasattr(runner, "__b12x_programs__"):
                _attach_programs(self, runner)
            weakref.finalize(self, _MARKOV_OPT4_RUNNERS.pop, runner_handle, None)

    def launch(self, args: tuple) -> None:
        (
            vocab_offset, logits, probabilities, partials, embedding, head, head_scale,
            pending, drafts, histogram, slots, generations, live_rows, generation, status,
            params, _top_k, grammar, grammar_enabled, seeds, offsets, limits,
            gate, summary, arrival_counts,
            logit_row_stride, logit_step_stride, hist_stride, mask_stride,
        ) = args
        _markov_score_opt4_op(
            vocab_offset, logits, probabilities, partials, embedding, head, head_scale,
            pending, drafts, histogram, slots, generations, live_rows, generation, status,
            params, grammar, grammar_enabled, seeds, offsets, limits,
            gate, summary, arrival_counts,
            int(logit_row_stride), int(logit_step_stride), int(hist_stride), int(mask_stride),
            self.runner_handle,
        )

    def __call__(self) -> None:
        self.launch(self.args)


@triton.jit
def _stage_markov_rows(
    Embedding,
    Pending,
    Drafts,
    Staged,
    Gate,
    DRAFTS: tl.constexpr,
    VOCAB: tl.constexpr,
    RANK: tl.constexpr,
    RANK_PAD: tl.constexpr,
    STEP: tl.constexpr,
    HAS_GATE: tl.constexpr = False,
):
    """Copy each request's Markov predecessor row from the embedding table (often host-parked) into VRAM."""
    if HAS_GATE:
        if tl.load(Gate) == 0:
            return
    row = tl.program_id(0)
    predecessor = tl.load(Pending + row) if STEP == 0 else tl.load(Drafts + row * DRAFTS + STEP - 1)
    predecessor = tl.minimum(tl.maximum(predecessor, 0), VOCAB - 1).to(tl.int64)
    column = tl.arange(0, RANK_PAD)
    inside = column < RANK
    tl.store(Staged + row * RANK + column, tl.load(Embedding + predecessor * RANK + column, inside), inside)


@triton.jit
def _extract_and_stage_markov(
    Gathered,
    Valid,
    Tokens,
    Embedding,
    StagedNext,
    Limits,
    Slots,
    Generations,
    LiveRows,
    Generation,
    Status,
    Gate,
    VocabularyOffset,
    NormStats,
    Confidence=None,
    VOCAB: tl.constexpr = 1,
    WIDTH: tl.constexpr = 1,
    STEP: tl.constexpr = 0,
    WORLD: tl.constexpr = 1,
    CAPACITY: tl.constexpr = 1,
    BATCH: tl.constexpr = 1,
    RUNNING: tl.constexpr = 1,
    RANK_PAD: tl.constexpr = 1,
    STAGE_NEXT: tl.constexpr = False,
    RANK: tl.constexpr = 1,
    EMBED_PAD: tl.constexpr = 1,
    HAS_LIMITS: tl.constexpr = False,
    HAS_GATE: tl.constexpr = False,
    LOCAL: tl.constexpr = 1,
    WRITE_NORM_STATS: tl.constexpr = False,
    HAS_CONFIDENCE: tl.constexpr = False,
):
    """Extract the sampled draft token for ``STEP`` directly from the gathered summary, optionally
    copy its Markov embedding row into ``StagedNext`` and/or record compact per-step normalization
    statistics ``[max, total, local_mass, token]`` so downstream verification normalizes raw scores
    on-the-fly without a full-vocabulary DRAM read+write pass.
    """
    if HAS_GATE:
        if tl.load(Gate) == 0:
            return
    row = tl.program_id(0)
    rank = tl.arange(0, RANK_PAD)
    records = Gathered + (row * WORLD + rank) * _WORDS
    maxima = tl.load(records, rank < WORLD, other=-float("inf"))
    masses = tl.load(records + 1, rank < WORLD, other=0.0)
    maximum = tl.max(maxima, 0)
    origin = tl.where(tl.abs(maximum) < float("inf"), maximum, 0.0)
    scale = tl.exp(maxima - origin)
    total = tl.sum(masses * scale, 0)
    invalid = tl.sum(tl.load(records + 4, rank < WORLD, other=0.0), 0)
    row_live = _row_live(Slots, Generations, LiveRows, Generation, Status, row, CAPACITY, BATCH, RUNNING)
    valid = (
        (tl.abs(maximum) < float("inf"))
        & (total > 0)
        & (total < float("inf"))
        & (invalid == 0)
        & row_live
    )
    active_step = (STEP < tl.load(Limits + row) - 1) if HAS_LIMITS else True
    if HAS_LIMITS:
        valid = valid & active_step
    winners = tl.load(records + 2, rank < WORLD, other=-float("inf"))
    winning_rank = tl.argmax(winners, 0, tie_break_left=True)
    ids = tl.load(records + 3, rank < WORLD, other=0.0)
    token = tl.sum(tl.where(rank == winning_rank, ids, 0.0), 0).to(tl.int64)
    out_token = tl.where(valid, token, 0)
    tl.store(Valid + row * WIDTH + STEP, valid)
    tl.store(Tokens + row * WIDTH + STEP, out_token)
    if HAS_CONFIDENCE:
        masses2 = tl.load(records + 5, rank < WORLD, other=0.0)
        total2 = tl.sum(masses2 * scale * scale, 0)
        denom = tl.where(total > 0.0, total * total, 1.0)
        conf = tl.minimum(tl.maximum(total2 / denom, 0.0), 1.0)
        tl.store(Confidence + row * WIDTH + STEP, tl.where(valid, conf, 0.0))
    if WRITE_NORM_STATS:
        my_offset = tl.load(VocabularyOffset)
        my_rank = my_offset // LOCAL
        my_max = tl.sum(tl.where(rank == my_rank, maxima, 0.0), 0)
        my_mass = tl.sum(tl.where(rank == my_rank, masses, 0.0), 0)
        my_scaled = tl.where(my_mass > 0.0, my_mass * tl.exp(my_max - origin), 0.0)
        norm_mass = tl.where(valid, my_scaled / total, tl.where(my_offset == 0, 1.0, 0.0))
        norm_mass = tl.where(active_step, norm_mass, 0.0)
        ns_base = (row * WIDTH + STEP) * 4
        tl.store(NormStats + ns_base, maximum)
        tl.store(NormStats + ns_base + 1, total)
        tl.store(NormStats + ns_base + 2, norm_mass)
        tl.store(NormStats + ns_base + 3, out_token.to(tl.float32))
    if STAGE_NEXT:
        predecessor = tl.minimum(tl.maximum(out_token, 0), VOCAB - 1).to(tl.int64)
        column = tl.arange(0, EMBED_PAD)
        inside = column < RANK
        tl.store(StagedNext + row * RANK + column, tl.load(Embedding + predecessor * RANK + column, inside), inside)


@triton.jit
def _markov_gemm_bias(
    Staged, Head, HeadScale, Out, Gate,
    LOCAL: tl.constexpr, RANK: tl.constexpr, BATCH: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    HAS_GATE: tl.constexpr = False,
):
    """Compute Out[b, local] = (Head[local, rank].bf16 * scale) @ Staged[b, rank].T in one pass over Head.

    Used for multi-row (17 <= b <= 32) FP8 Markov sampling to avoid re-reading the Markov head once per request row.
    """
    if HAS_GATE:
        if tl.load(Gate) == 0:
            return
    pid_m = tl.program_id(0)
    m_off = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = m_off < LOCAL
    n_off = tl.arange(0, BLOCK_N)
    n_mask = n_off < BATCH
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in tl.static_range(0, RANK, BLOCK_K):
        k_off = k0 + tl.arange(0, BLOCK_K)
        h = tl.load(Head + m_off[:, None].to(tl.int64) * RANK + k_off[None, :], mask=m_mask[:, None], other=0.0).to(tl.bfloat16)
        e = tl.load(Staged + n_off[None, :].to(tl.int64) * RANK + k_off[:, None], mask=n_mask[None, :], other=0.0).to(tl.bfloat16)
        acc = tl.dot(h, e, acc, out_dtype=tl.float32)
    scale = tl.load(HeadScale + m_off, mask=m_mask, other=0.0).to(tl.float32)
    acc = acc * scale[:, None]
    tl.store(Out + n_off[None, :].to(tl.int64) * LOCAL + m_off[:, None], acc, mask=m_mask[:, None] & n_mask[None, :])


@triton.jit
def _refresh_copied_markov_rows(
    Embedding, Drafts, Copied, Staged,
    DRAFTS: tl.constexpr, VOCAB: tl.constexpr, BATCH: tl.constexpr,
    RANK: tl.constexpr, RANK_PAD: tl.constexpr,
):
    """Overwrite staged predecessor rows only where copied history proposals replaced learned drafts."""
    row, pos = tl.program_id(0), tl.program_id(1)
    if tl.load(Copied + row * DRAFTS + pos) != 0:
        predecessor = tl.minimum(tl.maximum(tl.load(Drafts + row * DRAFTS + pos), 0), VOCAB - 1).to(tl.int64)
        column = tl.arange(0, RANK_PAD)
        inside = column < RANK
        tl.store(
            Staged + ((pos + 1) * BATCH + row) * RANK + column,
            tl.load(Embedding + predecessor * RANK + column, inside),
            inside,
        )


@triton.jit
def _raw_logprob_requested(Requested, Slots, LiveRows, row, CAPACITY: tl.constexpr, BATCH: tl.constexpr):
    slot = tl.load(Slots + row)
    live = tl.load(LiveRows)
    present = (row < live) & (live <= BATCH) & (slot >= 0) & (slot < CAPACITY)
    return tl.load(Requested + slot, present, other=0) != 0


@triton.jit
def _softmax_records(
    Partials,
    Summary,
    RawStats,
    Requested,
    Slots,
    LiveRows,
    Gate,
    BLOCKS: tl.constexpr,
    PAD: tl.constexpr,
    WIDTH: tl.constexpr = 1,
    CAPACITY: tl.constexpr = 1,
    BATCH: tl.constexpr = 1,
    RAW_TILES: tl.constexpr = 0,
    RAW_PAD: tl.constexpr = 0,
    HAS_GATE: tl.constexpr = False,
    HAS_CONFIDENCE: tl.constexpr = False,
):
    if HAS_GATE:
        if tl.load(Gate) == 0:
            return
    PARTIAL_WORDS: tl.constexpr = 6 if HAS_CONFIDENCE else 5
    row = tl.program_id(0)
    tile = tl.arange(0, PAD)
    base = Partials + row * PARTIAL_WORDS * BLOCKS + tile
    maxima = tl.load(base, tile < BLOCKS, other=-float("inf"))
    weights = tl.load(base + BLOCKS, tile < BLOCKS, other=0.0)
    maximum = tl.max(maxima, 0)
    origin = tl.where(tl.abs(maximum) < float("inf"), maximum, 0.0)
    scale = tl.exp(maxima - origin)
    mass = tl.sum(weights * scale, 0)
    candidates = tl.load(base + 2 * BLOCKS, tile < BLOCKS, other=-float("inf"))
    selected = tl.argmax(candidates, 0, tie_break_left=True)
    ids = tl.load(base + 3 * BLOCKS, tile < BLOCKS, other=0.0)
    identifier = tl.sum(tl.where(tile == selected, ids, 0.0), 0)
    bad = tl.sum(tl.load(base + 4 * BLOCKS, tile < BLOCKS, other=0.0), 0)
    word = tl.arange(0, _WORDS)
    record = tl.where(
        word == 0,
        maximum,
        tl.where(
            word == 1,
            mass,
            tl.where(word == 2, tl.max(candidates, 0), tl.where(word == 3, identifier, tl.where(word == 4, bad, 0.0))),
        ),
    )
    if HAS_CONFIDENCE:
        weights2 = tl.load(base + 5 * BLOCKS, tile < BLOCKS, other=0.0)
        mass2 = tl.sum(weights2 * scale * scale, 0)
        record = tl.where(word == 5, mass2, record)
    if RAW_TILES:
        raw_maximum, raw_mass = -float("inf"), 0.0
        if _raw_logprob_requested(Requested, Slots, LiveRows, row // WIDTH, CAPACITY, BATCH):
            raw_maximum, raw_mass = _raw_local_statistics(RawStats, row, RAW_TILES, RAW_PAD)
        record = tl.where(
            word == _RAW_STAT_WORD,
            raw_maximum,
            tl.where(word == _RAW_STAT_WORD + 1, raw_mass, record),
        )
    tl.store(Summary + row * _WORDS + word, record)


@triton.jit
def _finish_distribution(
    VocabularyOffset,
    Probabilities,
    Gathered,
    Valid,
    Tokens,
    TileMass,
    Confidence,
    Limits,
    Slots,
    Generations,
    LiveRows,
    Generation,
    Status,
    Params,
    Requested,
    RawLse,
    SampleIndices,
    SampleLimits,
    Gate,
    LOCAL: tl.constexpr,
    VOCAB: tl.constexpr,
    WIDTH: tl.constexpr,
    STEP: tl.constexpr,
    WORLD: tl.constexpr,
    CAPACITY: tl.constexpr,
    BATCH: tl.constexpr,
    RUNNING: tl.constexpr,
    SAMPLE: tl.constexpr,
    BLOCK: tl.constexpr,
    BLOCKS: tl.constexpr,
    RANK_PAD: tl.constexpr,
    HAS_MASSES: tl.constexpr = False,
    HAS_LIMITS: tl.constexpr = False,
    HAS_CONFIDENCE: tl.constexpr = False,
    RAW_LOGPROBS: tl.constexpr = False,
    PARAMETERS: tl.constexpr = 6,
    HAS_INDICES: tl.constexpr = False,
    HAS_GATE: tl.constexpr = False,
):
    if HAS_GATE:
        if tl.load(Gate) == 0:
            return
    tile, distribution = tl.program_id(0), tl.program_id(1)
    row = distribution if SAMPLE else distribution // WIDTH
    position = STEP if SAMPLE else distribution % WIDTH
    if HAS_INDICES:
        sample_limit = tl.load(SampleLimits + row)
        if position >= sample_limit:
            if HAS_MASSES:
                tl.store(TileMass + (row * WIDTH + position) * BLOCKS + tile, 0.0)
            if tile == 0:
                tl.store(Valid + row * WIDTH + position, False)
                if HAS_CONFIDENCE:
                    tl.store(Confidence + row * WIDTH + position, 0.0)
            return
    if HAS_LIMITS:
        limit = tl.load(Limits + row)
        active = (position < limit - 1) if SAMPLE else (position < limit)
        if not active:
            if HAS_MASSES:
                tl.store(TileMass + (row * WIDTH + position) * BLOCKS + tile, 0.0)
            if tile == 0:
                tl.store(Valid + row * WIDTH + position, False)
                if SAMPLE:
                    tl.store(Tokens + row * WIDTH + position, 0)
                if HAS_CONFIDENCE:
                    tl.store(Confidence + row * WIDTH + position, 0.0)
            return
    rank = tl.arange(0, RANK_PAD)
    records = Gathered + (distribution * WORLD + rank) * _WORDS
    maxima = tl.load(records, rank < WORLD, other=-float("inf"))
    masses = tl.load(records + 1, rank < WORLD, other=0.0)
    maximum = tl.max(maxima, 0)
    origin = tl.where(tl.abs(maximum) < float("inf"), maximum, 0.0)
    scale = tl.exp(maxima - origin)
    total = tl.sum(masses * scale, 0)
    invalid = tl.sum(tl.load(records + 4, rank < WORLD, other=0.0), 0)
    row_live = _row_live(Slots, Generations, LiveRows, Generation, Status, row, CAPACITY, BATCH, RUNNING)
    valid = (
        (tl.abs(maximum) < float("inf"))
        & (total > 0)
        & (total < float("inf"))
        & (invalid == 0)
        & row_live
    )
    winners = tl.load(records + 2, rank < WORLD, other=-float("inf"))
    winning_rank = tl.argmax(winners, 0, tie_break_left=True)
    ids = tl.load(records + 3, rank < WORLD, other=0.0)
    token = tl.sum(tl.where(rank == winning_rank, ids, 0.0), 0).to(tl.int64)
    col = tile * BLOCK + tl.arange(0, BLOCK)
    token_id = tl.load(VocabularyOffset) + col
    prob_row = tl.load(SampleIndices + distribution) if HAS_INDICES else (row * WIDTH + position)
    destination = Probabilities + prob_row * LOCAL + col
    score = tl.load(destination, col < LOCAL, other=-float("inf"))
    probability = tl.exp(score - maximum) / total
    if not SAMPLE:
        slot = tl.minimum(tl.maximum(tl.load(Slots + row).to(tl.int64), 0), CAPACITY - 1)
        probability = tl.where(tl.load(Params + slot * PARAMETERS) > 0, probability, (token_id == token).to(tl.float32))
    final_prob = tl.where(valid, probability, (token_id == 0).to(tl.float32))
    tl.store(destination, final_prob, col < LOCAL)
    if HAS_MASSES:
        masked_prob = tl.where(col < LOCAL, final_prob, 0.0)
        bad_prob = (
            tl.sum(
                ((masked_prob < 0) | (masked_prob != masked_prob) | (masked_prob == float("inf"))).to(tl.int32), 0
            )
            != 0
        )
        tl.store(
            TileMass + (row * WIDTH + position) * BLOCKS + tile,
            tl.where(bad_prob, float("nan"), tl.sum(masked_prob, 0)),
        )
    if tile == 0:
        tl.store(Valid + row * WIDTH + position, valid)
        if SAMPLE:
            tl.store(Tokens + row * WIDTH + position, tl.where(valid, token, 0))
        if HAS_CONFIDENCE:
            masses2 = tl.load(records + 5, rank < WORLD, other=0.0)
            total2 = tl.sum(masses2 * scale * scale, 0)
            denom = tl.where(total > 0.0, total * total, 1.0)
            conf = tl.minimum(tl.maximum(total2 / denom, 0.0), 1.0)
            tl.store(Confidence + row * WIDTH + position, tl.where(valid, conf, 0.0))
        if RAW_LOGPROBS:
            if row_live & _raw_logprob_requested(Requested, Slots, LiveRows, row, CAPACITY, BATCH):
                lse = _raw_global_lse(Gathered, distribution, WORLD, RANK_PAD, _WORDS, _RAW_STAT_WORD)
                tl.store(RawLse + distribution, lse)


@triton.jit(do_not_specialize=("step_offset",))
def _finish_distribution_batched(
    VocabularyOffset,
    Probabilities,
    Gathered,
    Valid,
    Tokens,
    TileMass,
    Confidence,
    Limits,
    Slots,
    Generations,
    LiveRows,
    Generation,
    Status,
    StepGates,
    step_offset,
    LOCAL: tl.constexpr,
    WIDTH: tl.constexpr,
    WORLD: tl.constexpr,
    CAPACITY: tl.constexpr,
    BATCH: tl.constexpr,
    RUNNING: tl.constexpr,
    BLOCK: tl.constexpr,
    BLOCKS: tl.constexpr,
    RANK_PAD: tl.constexpr,
    HAS_MASSES: tl.constexpr = False,
    HAS_LIMITS: tl.constexpr = False,
    HAS_CONFIDENCE: tl.constexpr = False,
    HAS_GATE: tl.constexpr = False,
):
    """Normalize sampled Markov steps in one launch from step-major ``Gathered[step, row]``."""
    tile, distribution = tl.program_id(0), tl.program_id(1)
    position = step_offset + distribution // BATCH
    if HAS_GATE:
        if tl.load(StepGates + position * 4) == 0:
            return
    row = distribution % BATCH
    if HAS_LIMITS:
        limit = tl.load(Limits + row)
        if position >= limit - 1:
            if HAS_MASSES:
                tl.store(TileMass + (row * WIDTH + position) * BLOCKS + tile, 0.0)
            if tile == 0:
                tl.store(Valid + row * WIDTH + position, False)
                tl.store(Tokens + row * WIDTH + position, 0)
                if HAS_CONFIDENCE:
                    tl.store(Confidence + row * WIDTH + position, 0.0)
            return
    rank = tl.arange(0, RANK_PAD)
    records = Gathered + ((position * BATCH + row) * WORLD + rank) * _WORDS
    maxima = tl.load(records, rank < WORLD, other=-float("inf"))
    masses = tl.load(records + 1, rank < WORLD, other=0.0)
    maximum = tl.max(maxima, 0)
    origin = tl.where(tl.abs(maximum) < float("inf"), maximum, 0.0)
    scale = tl.exp(maxima - origin)
    total = tl.sum(masses * scale, 0)
    invalid = tl.sum(tl.load(records + 4, rank < WORLD, other=0.0), 0)
    row_live = _row_live(Slots, Generations, LiveRows, Generation, Status, row, CAPACITY, BATCH, RUNNING)
    valid = (
        (tl.abs(maximum) < float("inf"))
        & (total > 0)
        & (total < float("inf"))
        & (invalid == 0)
        & row_live
    )
    winners = tl.load(records + 2, rank < WORLD, other=-float("inf"))
    winning_rank = tl.argmax(winners, 0, tie_break_left=True)
    ids = tl.load(records + 3, rank < WORLD, other=0.0)
    token = tl.sum(tl.where(rank == winning_rank, ids, 0.0), 0).to(tl.int64)
    col = tile * BLOCK + tl.arange(0, BLOCK)
    token_id = tl.load(VocabularyOffset) + col
    destination = Probabilities + (row * WIDTH + position) * LOCAL + col
    score = tl.load(destination, col < LOCAL, other=-float("inf"))
    probability = tl.exp(score - maximum) / total
    final_prob = tl.where(valid, probability, (token_id == 0).to(tl.float32))
    tl.store(destination, final_prob, col < LOCAL)
    if HAS_MASSES:
        masked_prob = tl.where(col < LOCAL, final_prob, 0.0)
        bad_prob = (
            tl.sum(
                ((masked_prob < 0) | (masked_prob != masked_prob) | (masked_prob == float("inf"))).to(tl.int32), 0
            )
            != 0
        )
        tl.store(
            TileMass + (row * WIDTH + position) * BLOCKS + tile,
            tl.where(bad_prob, float("nan"), tl.sum(masked_prob, 0)),
        )
    if tile == 0:
        tl.store(Valid + row * WIDTH + position, valid)
        tl.store(Tokens + row * WIDTH + position, tl.where(valid, token, 0))
        if HAS_CONFIDENCE:
            masses2 = tl.load(records + 5, rank < WORLD, other=0.0)
            total2 = tl.sum(masses2 * scale * scale, 0)
            denom = tl.where(total > 0.0, total * total, 1.0)
            conf = tl.minimum(tl.maximum(total2 / denom, 0.0), 1.0)
            tl.store(Confidence + row * WIDTH + position, tl.where(valid, conf, 0.0))


@triton.jit
def _finalize_distribution_stats(
    VocabularyOffset,
    Gathered,
    NormStats,
    Valid,
    Tokens,
    Confidence,
    Limits,
    Slots,
    Generations,
    LiveRows,
    Generation,
    Status,
    Params,
    Requested,
    RawLse,
    SampleLimits,
    Gate,
    LOCAL: tl.constexpr,
    VOCAB: tl.constexpr,
    WIDTH: tl.constexpr,
    STEP: tl.constexpr,
    WORLD: tl.constexpr,
    CAPACITY: tl.constexpr,
    BATCH: tl.constexpr,
    RUNNING: tl.constexpr,
    SAMPLE: tl.constexpr,
    RANK_PAD: tl.constexpr,
    HAS_LIMITS: tl.constexpr = False,
    HAS_CONFIDENCE: tl.constexpr = False,
    RAW_LOGPROBS: tl.constexpr = False,
    PARAMETERS: tl.constexpr = 6,
    HAS_INDICES: tl.constexpr = False,
    HAS_GATE: tl.constexpr = False,
):
    """Scalar ``(summary_rows, 1, 1)`` finalize kernel replacing full-vocab ``_finish_distribution``.

    Leaves raw FP32 scores untouched in ``Probabilities`` and records compact ``[max, total,
    local_mass, token]`` normalization stats for on-the-fly normalization in verification.
    """
    if HAS_GATE:
        if tl.load(Gate) == 0:
            return
    distribution = tl.program_id(0)
    row = distribution if SAMPLE else distribution // WIDTH
    position = STEP if SAMPLE else distribution % WIDTH
    ns_base = (row * WIDTH + position) * 4
    if HAS_INDICES:
        sample_limit = tl.load(SampleLimits + row)
        if position >= sample_limit:
            tl.store(Valid + row * WIDTH + position, False)
            if HAS_CONFIDENCE:
                tl.store(Confidence + row * WIDTH + position, 0.0)
            tl.store(NormStats + ns_base, 0.0)
            tl.store(NormStats + ns_base + 1, 1.0)
            tl.store(NormStats + ns_base + 2, 0.0)
            tl.store(NormStats + ns_base + 3, 0.0)
            return
    if HAS_LIMITS:
        limit = tl.load(Limits + row)
        active = (position < limit - 1) if SAMPLE else (position < limit)
        if not active:
            tl.store(Valid + row * WIDTH + position, False)
            if SAMPLE:
                tl.store(Tokens + row * WIDTH + position, 0)
            if HAS_CONFIDENCE:
                tl.store(Confidence + row * WIDTH + position, 0.0)
            tl.store(NormStats + ns_base, 0.0)
            tl.store(NormStats + ns_base + 1, 1.0)
            tl.store(NormStats + ns_base + 2, 0.0)
            tl.store(NormStats + ns_base + 3, 0.0)
            return
    rank = tl.arange(0, RANK_PAD)
    records = Gathered + (distribution * WORLD + rank) * _WORDS
    maxima = tl.load(records, rank < WORLD, other=-float("inf"))
    masses = tl.load(records + 1, rank < WORLD, other=0.0)
    maximum = tl.max(maxima, 0)
    origin = tl.where(tl.abs(maximum) < float("inf"), maximum, 0.0)
    scale = tl.exp(maxima - origin)
    total = tl.sum(masses * scale, 0)
    invalid = tl.sum(tl.load(records + 4, rank < WORLD, other=0.0), 0)
    row_live = _row_live(Slots, Generations, LiveRows, Generation, Status, row, CAPACITY, BATCH, RUNNING)
    valid = (
        (tl.abs(maximum) < float("inf"))
        & (total > 0)
        & (total < float("inf"))
        & (invalid == 0)
        & row_live
    )
    winners = tl.load(records + 2, rank < WORLD, other=-float("inf"))
    winning_rank = tl.argmax(winners, 0, tie_break_left=True)
    ids = tl.load(records + 3, rank < WORLD, other=0.0)
    token = tl.sum(tl.where(rank == winning_rank, ids, 0.0), 0).to(tl.int64)
    my_offset = tl.load(VocabularyOffset)
    my_rank = my_offset // LOCAL
    my_max = tl.sum(tl.where(rank == my_rank, maxima, 0.0), 0)
    my_mass = tl.sum(tl.where(rank == my_rank, masses, 0.0), 0)
    my_scaled = tl.where(my_mass > 0.0, my_mass * tl.exp(my_max - origin), 0.0)
    local_mass = my_scaled / total
    if not SAMPLE:
        slot = tl.minimum(tl.maximum(tl.load(Slots + row).to(tl.int64), 0), CAPACITY - 1)
        temp = tl.load(Params + slot * PARAMETERS)
        in_shard = (token >= my_offset) & (token < my_offset + LOCAL) & (token < VOCAB)
        local_mass = tl.where(temp > 0, local_mass, in_shard.to(tl.float32))
    local_mass = tl.where(valid, local_mass, (my_offset == 0).to(tl.float32))
    tl.store(NormStats + ns_base, maximum)
    tl.store(NormStats + ns_base + 1, total)
    tl.store(NormStats + ns_base + 2, local_mass)
    tl.store(NormStats + ns_base + 3, token.to(tl.float32))
    tl.store(Valid + row * WIDTH + position, valid)
    if SAMPLE:
        tl.store(Tokens + row * WIDTH + position, tl.where(valid, token, 0))
    if HAS_CONFIDENCE:
        masses2 = tl.load(records + 5, rank < WORLD, other=0.0)
        total2 = tl.sum(masses2 * scale * scale, 0)
        denom = tl.where(total > 0.0, total * total, 1.0)
        conf = tl.minimum(tl.maximum(total2 / denom, 0.0), 1.0)
        tl.store(Confidence + row * WIDTH + position, tl.where(valid, conf, 0.0))
    if RAW_LOGPROBS:
        if row_live & _raw_logprob_requested(Requested, Slots, LiveRows, row, CAPACITY, BATCH):
            lse = _raw_global_lse(Gathered, distribution, WORLD, RANK_PAD, _WORDS, _RAW_STAT_WORD)
            tl.store(RawLse + distribution, lse)


@triton.jit
def _distribution_masses(
    P, Q, Partials, Limits, LOCAL: tl.constexpr, WIDTH: tl.constexpr,
    BLOCKS: tl.constexpr, BLOCK: tl.constexpr, HAS_LIMITS: tl.constexpr = False,
):
    tile, distribution = tl.program_id(0), tl.program_id(1)
    row, step = distribution // WIDTH, distribution % WIDTH
    col = tile * BLOCK + tl.arange(0, BLOCK)
    limit = tl.load(Limits + row) if HAS_LIMITS else WIDTH
    step_active = (step < limit) if HAS_LIMITS else True
    p = tl.load(P + distribution * LOCAL + col, (col < LOCAL) & step_active, other=0.0)
    q = tl.full((BLOCK,), 0.0, tl.float32)
    draft_active = (step < WIDTH - 1) & ((step < limit - 1) if HAS_LIMITS else True)
    if draft_active:
        q = tl.load(Q + (row * (WIDTH - 1) + step) * LOCAL + col, col < LOCAL, other=0.0)
    invalid = (
        tl.sum(((p < 0) | (q < 0) | (p != p) | (q != q) | (p == float("inf")) | (q == float("inf"))).to(tl.int32), 0)
        != 0
    )
    base = Partials + distribution * 3 * BLOCKS + tile
    tl.store(base, tl.where(invalid, float("nan"), tl.sum(p, 0)))
    tl.store(base + BLOCKS, tl.where(invalid, float("nan"), tl.sum(q, 0)))


@triton.jit
def _selected_records(
    VocabularyOffset,
    P,
    Q,
    Drafts,
    Partials,
    PMass,
    QMass,
    Summary,
    Limits,
    SampleIndices,
    SampleLimits,
    LOCAL: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCKS: tl.constexpr,
    PAD: tl.constexpr,
    WORDS: tl.constexpr,
    PRECOMPUTED_MASSES: tl.constexpr = False,
    HAS_LIMITS: tl.constexpr = False,
    HAS_INDICES: tl.constexpr = False,
    POINT_MASS_PROPOSAL: tl.constexpr = False,
):
    row = tl.program_id(0)
    word = tl.arange(0, WORDS)
    tl.store(Summary + row * WORDS + word, 0.0)
    tile = tl.arange(0, PAD)
    limit = tl.load(Limits + row) if HAS_LIMITS else WIDTH
    sample_limit = tl.load(SampleLimits + row) if HAS_INDICES else limit
    for step in tl.static_range(WIDTH):
        if ((not HAS_LIMITS) or (step < limit)) and ((not HAS_INDICES) or (step < sample_limit)):
            if PRECOMPUTED_MASSES:
                pmass = tl.sum(tl.load(PMass + (row * WIDTH + step) * BLOCKS + tile, tile < BLOCKS, other=0.0), 0)
            else:
                base = Partials + (row * WIDTH + step) * 3 * BLOCKS + tile
                pmass = tl.sum(tl.load(base, tile < BLOCKS, other=0.0), 0)
            tl.store(Summary + row * WORDS + 2 * (WORDS // 4) + step, pmass)
            if step < WIDTH - 1:
                if ((not HAS_LIMITS) or (step < limit - 1)) and ((not HAS_INDICES) or (step < sample_limit - 1)):
                    local_token = tl.load(Drafts + row * (WIDTH - 1) + step) - tl.load(VocabularyOffset)
                    present = (local_token >= 0) & (local_token < LOCAL)
                    if POINT_MASS_PROPOSAL:
                        qmass = tl.where(present, 1.0, 0.0)
                        q = tl.where(present, 1.0, 0.0)
                    else:
                        if PRECOMPUTED_MASSES:
                            qmass = tl.sum(
                                tl.load(QMass + (row * (WIDTH - 1) + step) * BLOCKS + tile, tile < BLOCKS, other=0.0), 0
                            )
                        else:
                            base = Partials + (row * WIDTH + step) * 3 * BLOCKS + tile
                            qmass = tl.sum(tl.load(base + BLOCKS, tile < BLOCKS, other=0.0), 0)
                        q = tl.load(Q + (row * (WIDTH - 1) + step) * LOCAL + local_token, present, other=0.0)
                    tl.store(Summary + row * WORDS + 3 * (WORDS // 4) + step, qmass)
                    p_row = tl.load(SampleIndices + row * WIDTH + step) if HAS_INDICES else (row * WIDTH + step)
                    p = tl.load(P + p_row * LOCAL + local_token, present, other=0.0)
                    tl.store(Summary + row * WORDS + step, p)
                    tl.store(Summary + row * WORDS + WORDS // 4 + step, q)


@triton.jit
def _selected_records_deferred(
    VocabularyOffset,
    P,
    Q,
    Drafts,
    TargetNormStats,
    DraftNormStats,
    TargetValid,
    DraftValid,
    Params,
    Slots,
    Summary,
    Limits,
    SampleIndices,
    SampleLimits,
    CAPACITY: tl.constexpr,
    LOCAL: tl.constexpr,
    WIDTH: tl.constexpr,
    WORDS: tl.constexpr,
    PARAMETERS: tl.constexpr = 6,
    HAS_LIMITS: tl.constexpr = False,
    HAS_INDICES: tl.constexpr = False,
    POINT_MASS_PROPOSAL: tl.constexpr = False,
):
    """Extract selected-token ``p``/``q`` and shard masses on-the-fly from raw scores + NormStats."""
    row = tl.program_id(0)
    word = tl.arange(0, WORDS)
    tl.store(Summary + row * WORDS + word, 0.0)
    limit = tl.load(Limits + row) if HAS_LIMITS else WIDTH
    sample_limit = tl.load(SampleLimits + row) if HAS_INDICES else limit
    slot = tl.minimum(tl.maximum(tl.load(Slots + row).to(tl.int64), 0), CAPACITY - 1)
    temp = tl.load(Params + slot * PARAMETERS)
    my_offset = tl.load(VocabularyOffset)
    for step in tl.static_range(WIDTH):
        if ((not HAS_LIMITS) or (step < limit)) and ((not HAS_INDICES) or (step < sample_limit)):
            p_ns = TargetNormStats + (row * WIDTH + step) * 4
            pmass = tl.load(p_ns + 2)
            tl.store(Summary + row * WORDS + 2 * (WORDS // 4) + step, pmass)
            if step < WIDTH - 1:
                if ((not HAS_LIMITS) or (step < limit - 1)) and ((not HAS_INDICES) or (step < sample_limit - 1)):
                    draft_token = tl.load(Drafts + row * (WIDTH - 1) + step)
                    local_token = draft_token - my_offset
                    present = (local_token >= 0) & (local_token < LOCAL)
                    if POINT_MASS_PROPOSAL:
                        qmass = tl.where(present, 1.0, 0.0)
                        q = tl.where(present, 1.0, 0.0)
                    else:
                        q_ns = DraftNormStats + (row * (WIDTH - 1) + step) * 4
                        qmass = tl.load(q_ns + 2)
                        q_max = tl.load(q_ns)
                        q_total = tl.load(q_ns + 1)
                        q_valid = tl.load(DraftValid + row * (WIDTH - 1) + step)
                        q_score = tl.load(Q + (row * (WIDTH - 1) + step) * LOCAL + local_token, present, other=-float("inf"))
                        q_prob = tl.exp(q_score - q_max) / q_total
                        q = tl.where(present, tl.where(q_valid, q_prob, (draft_token == 0).to(tl.float32)), 0.0)
                    tl.store(Summary + row * WORDS + 3 * (WORDS // 4) + step, qmass)
                    p_row = tl.load(SampleIndices + row * WIDTH + step) if HAS_INDICES else (row * WIDTH + step)
                    p_max = tl.load(p_ns)
                    p_total = tl.load(p_ns + 1)
                    p_winner = tl.load(p_ns + 3).to(tl.int64)
                    p_valid = tl.load(TargetValid + row * WIDTH + step)
                    p_score = tl.load(P + p_row * LOCAL + local_token, present, other=-float("inf"))
                    p_prob = tl.exp(p_score - p_max) / p_total
                    p_prob = tl.where(temp > 0, p_prob, (draft_token == p_winner).to(tl.float32))
                    p = tl.where(present, tl.where(p_valid, p_prob, (draft_token == 0).to(tl.float32)), 0.0)
                    tl.store(Summary + row * WORDS + step, p)
                    tl.store(Summary + row * WORDS + WORDS // 4 + step, q)


@triton.jit
def _correction_tiles_deferred(
    VocabularyOffset,
    P,
    Q,
    TargetNormStats,
    DraftNormStats,
    TargetValid,
    DraftValid,
    Params,
    Selected,
    Partials,
    Limits,
    Seeds,
    RngGeneration,
    RngOffset,
    Slots,
    Generations,
    SampleIndices,
    SampleLimits,
    LiveRows=None,
    CAPACITY: tl.constexpr = 1,
    LOCAL: tl.constexpr = 1,
    VOCAB: tl.constexpr = 1,
    WIDTH: tl.constexpr = 1,
    POS_PAD: tl.constexpr = 1,
    WORLD: tl.constexpr = 1,
    RANK_PAD: tl.constexpr = 1,
    BLOCKS: tl.constexpr = 1,
    BLOCK: tl.constexpr = 256,
    HAS_LIMITS: tl.constexpr = False,
    WORDS: tl.constexpr = 32,
    PARAMETERS: tl.constexpr = 6,
    HAS_INDICES: tl.constexpr = False,
    POINT_MASS_PROPOSAL: tl.constexpr = False,
    BATCH: tl.constexpr = 0,
    HAS_LIVE_ROWS: tl.constexpr = False,
):
    """Speculative block correction normalizing raw FP32 P/Q scores on-the-fly in registers."""
    tile, row = tl.program_id(0), tl.program_id(1)
    pos_group = tl.program_id(2)
    first_position = pos_group * POS_PAD
    position = first_position + tl.arange(0, POS_PAD)
    if HAS_LIVE_ROWS:
        live_rows = tl.load(LiveRows)
        if (row >= live_rows) | (live_rows <= 0) | (live_rows > BATCH):
            base = Partials + (row * WIDTH + position) * 3 * BLOCKS + tile
            tl.store(base, tl.full((POS_PAD,), 0.0, tl.float32), position < WIDTH)
            tl.store(base + BLOCKS, tl.full((POS_PAD,), -float("inf"), tl.float32), position < WIDTH)
            tl.store(base + 2 * BLOCKS, tl.full((POS_PAD,), 0.0, tl.float32), position < WIDTH)
            return
    limit = tl.load(Limits + row) if HAS_LIMITS else WIDTH
    if HAS_LIMITS:
        if first_position >= limit:
            base = Partials + (row * WIDTH + position) * 3 * BLOCKS + tile
            tl.store(base, tl.full((POS_PAD,), 0.0, tl.float32), position < WIDTH)
            tl.store(base + BLOCKS, tl.full((POS_PAD,), -float("inf"), tl.float32), position < WIDTH)
            tl.store(base + 2 * BLOCKS, tl.full((POS_PAD,), 0.0, tl.float32), position < WIDTH)
            return
    rank = tl.arange(0, RANK_PAD)
    selected = Selected + (row * WORLD + rank) * WORDS
    log_prefix = tl.full((), 0.0, tl.float32)
    prefix = tl.full((POS_PAD,), 0.0, tl.float32)
    for step in tl.static_range(WIDTH):
        if (step >= first_position) & (step < first_position + POS_PAD):
            prefix = tl.where(position == step, tl.exp(log_prefix), prefix)
        if step < WIDTH - 1:
            if step < first_position + POS_PAD - 1:
                p_chosen = tl.sum(tl.load(selected + step, rank < WORLD, other=0.0), 0)
                q_chosen = tl.sum(tl.load(selected + WORDS // 4 + step, rank < WORLD, other=0.0), 0)
                log_prefix = tl.minimum(log_prefix + tl.log(p_chosen) - tl.log(q_chosen), 0.0)
    local = tile * BLOCK + tl.arange(0, BLOCK)
    token = tl.load(VocabularyOffset) + local
    active_pos = (position < limit) if HAS_LIMITS else (position < WIDTH)
    inside = active_pos[:, None] & (position[:, None] < WIDTH) & (local[None, :] < LOCAL) & (token[None, :] < VOCAB)
    slot = tl.minimum(tl.maximum(tl.load(Slots + row).to(tl.int64), 0), CAPACITY - 1)
    temp = tl.load(Params + slot * PARAMETERS)
    if HAS_INDICES:
        sample_limit = tl.load(SampleLimits + row)
        p_pos = active_pos & (position < sample_limit) & (position < WIDTH)
        p_row = tl.load(SampleIndices + row * WIDTH + position, p_pos, other=0)
        p_mask = inside & (position[:, None] < sample_limit)
        p_score = tl.load(P + p_row[:, None] * LOCAL + local[None, :], p_mask, other=-float("inf"))
        q_pos = active_pos & (position < limit - 1) & (position < sample_limit - 1) & (position < WIDTH - 1)
        q_mask = (
            inside
            & (position[:, None] < limit - 1)
            & (position[:, None] < sample_limit - 1)
            & (position[:, None] < WIDTH - 1)
        )
    else:
        p_pos = active_pos & (position < WIDTH)
        p_mask = inside
        p_score = tl.load(P + (row * WIDTH + position[:, None]) * LOCAL + local[None, :], p_mask, other=-float("inf"))
        q_pos = active_pos & (position < limit - 1) & (position < WIDTH - 1)
        q_mask = inside & (position[:, None] < limit - 1) & (position[:, None] < WIDTH - 1)
    p_ns = TargetNormStats + (row * WIDTH + position) * 4
    p_max = tl.load(p_ns, p_pos, other=0.0)
    p_total = tl.load(p_ns + 1, p_pos, other=1.0)
    p_winner = tl.load(p_ns + 3, p_pos, other=0.0).to(tl.int64)
    p_valid = tl.load(TargetValid + row * WIDTH + position, p_pos, other=False)
    p_prob = tl.exp(p_score - p_max[:, None]) / p_total[:, None]
    p_prob = tl.where(temp > 0, p_prob, (token[None, :].to(tl.int64) == p_winner[:, None]).to(tl.float32))
    p = tl.where(p_mask, tl.where(p_valid[:, None], p_prob, (token[None, :] == 0).to(tl.float32)), 0.0)
    if POINT_MASS_PROPOSAL:
        draft_tok = tl.load(
            Q + row * (WIDTH - 1) + position,
            (position < WIDTH - 1) & (position < limit - 1),
            other=-1,
        )
        q = tl.where(q_mask & (token[None, :].to(tl.int64) == draft_tok[:, None]), 1.0, 0.0)
    else:
        q_score = tl.load(
            Q + (row * (WIDTH - 1) + position[:, None]) * LOCAL + local[None, :],
            q_mask,
            other=-float("inf"),
        )
        q_ns = DraftNormStats + (row * (WIDTH - 1) + position) * 4
        q_max = tl.load(q_ns, q_pos, other=0.0)
        q_total = tl.load(q_ns + 1, q_pos, other=1.0)
        q_valid = tl.load(DraftValid + row * (WIDTH - 1) + position, q_pos, other=False)
        q_prob = tl.exp(q_score - q_max[:, None]) / q_total[:, None]
        q = tl.where(q_mask, tl.where(q_valid[:, None], q_prob, (token[None, :] == 0).to(tl.float32)), 0.0)
    correction = tl.where(position[:, None] < limit - 1, tl.maximum(prefix[:, None] * p - q, 0.0), p)
    seed = tl.load(Seeds + slot).to(tl.int64) ^ _TARGET_DOMAIN
    offset = tl.where(tl.load(RngGeneration + slot) == tl.load(Generations + row), tl.load(RngOffset + slot), 0)
    score = tl.log(correction) + _token_noise(seed, offset + position[:, None], token[None, :])
    score = tl.where(inside & (correction > 0) & (score == score), score, -float("inf"))
    selected_local = tl.argmax(score, 1, tie_break_left=True)
    base = Partials + (row * WIDTH + position) * 3 * BLOCKS + tile
    tl.store(base, tl.sum(correction, 1), position < WIDTH)
    tl.store(base + BLOCKS, tl.max(score, 1), position < WIDTH)
    tl.store(
        base + 2 * BLOCKS, (tl.load(VocabularyOffset) + tile * BLOCK + selected_local).to(tl.float32), position < WIDTH
    )


@triton.jit
def _correction_tiles(
    VocabularyOffset,
    P,
    Q,
    Selected,
    Partials,
    Limits,
    Seeds,
    RngGeneration,
    RngOffset,
    Slots,
    Generations,
    SampleIndices,
    SampleLimits,
    CAPACITY: tl.constexpr,
    LOCAL: tl.constexpr,
    VOCAB: tl.constexpr,
    WIDTH: tl.constexpr,
    POS_PAD: tl.constexpr,
    WORLD: tl.constexpr,
    RANK_PAD: tl.constexpr,
    BLOCKS: tl.constexpr,
    BLOCK: tl.constexpr,
    HAS_LIMITS: tl.constexpr,
    WORDS: tl.constexpr,
    HAS_INDICES: tl.constexpr = False,
    POINT_MASS_PROPOSAL: tl.constexpr = False,
):
    tile, row = tl.program_id(0), tl.program_id(1)
    first_position = tl.program_id(2) * POS_PAD
    position = first_position + tl.arange(0, POS_PAD)
    limit = tl.load(Limits + row) if HAS_LIMITS else WIDTH
    if HAS_LIMITS:
        if first_position >= limit:
            base = Partials + (row * WIDTH + position) * 3 * BLOCKS + tile
            tl.store(base, tl.full((POS_PAD,), 0.0, tl.float32), position < WIDTH)
            tl.store(base + BLOCKS, tl.full((POS_PAD,), -float("inf"), tl.float32), position < WIDTH)
            tl.store(base + 2 * BLOCKS, tl.full((POS_PAD,), 0.0, tl.float32), position < WIDTH)
            return
    rank = tl.arange(0, RANK_PAD)
    selected = Selected + (row * WORLD + rank) * WORDS
    log_prefix = tl.full((), 0.0, tl.float32)
    prefix = tl.full((POS_PAD,), 0.0, tl.float32)
    for step in tl.static_range(WIDTH):
        if (step >= first_position) & (step < first_position + POS_PAD):
            prefix = tl.where(position == step, tl.exp(log_prefix), prefix)
        if step < WIDTH - 1:
            if step < first_position + POS_PAD - 1:
                p_chosen = tl.sum(tl.load(selected + step, rank < WORLD, other=0.0), 0)
                q_chosen = tl.sum(tl.load(selected + WORDS // 4 + step, rank < WORLD, other=0.0), 0)
                log_prefix = tl.minimum(log_prefix + tl.log(p_chosen) - tl.log(q_chosen), 0.0)
    local = tile * BLOCK + tl.arange(0, BLOCK)
    token = tl.load(VocabularyOffset) + local
    active_pos = (position < limit) if HAS_LIMITS else (position < WIDTH)
    inside = active_pos[:, None] & (position[:, None] < WIDTH) & (local[None, :] < LOCAL) & (token[None, :] < VOCAB)
    if HAS_INDICES:
        sample_limit = tl.load(SampleLimits + row)
        p_pos = active_pos & (position < sample_limit) & (position < WIDTH)
        p_row = tl.load(SampleIndices + row * WIDTH + position, p_pos, other=0)
        p = tl.load(P + p_row[:, None] * LOCAL + local[None, :], inside & (position[:, None] < sample_limit), other=0.0)
        q_mask = (
            inside
            & (position[:, None] < limit - 1)
            & (position[:, None] < sample_limit - 1)
            & (position[:, None] < WIDTH - 1)
        )
    else:
        p = tl.load(P + (row * WIDTH + position[:, None]) * LOCAL + local[None, :], inside, other=0.0)
        q_mask = inside & (position[:, None] < limit - 1) & (position[:, None] < WIDTH - 1)
    if POINT_MASS_PROPOSAL:
        # Q carries Drafts [batch, WIDTH - 1] (int64) directly, eliminating the dense Q buffer.
        draft_tok = tl.load(
            Q + row * (WIDTH - 1) + position,
            (position < WIDTH - 1) & (position < limit - 1),
            other=-1,
        )
        q = tl.where(q_mask & (token[None, :].to(tl.int64) == draft_tok[:, None]), 1.0, 0.0)
    else:
        q = tl.load(
            Q + (row * (WIDTH - 1) + position[:, None]) * LOCAL + local[None, :],
            q_mask,
            other=0.0,
        )
    correction = tl.where(position[:, None] < limit - 1, tl.maximum(prefix[:, None] * p - q, 0.0), p)
    slot = tl.minimum(tl.maximum(tl.load(Slots + row).to(tl.int64), 0), CAPACITY - 1)
    seed = tl.load(Seeds + slot).to(tl.int64) ^ _TARGET_DOMAIN
    offset = tl.where(tl.load(RngGeneration + slot) == tl.load(Generations + row), tl.load(RngOffset + slot), 0)
    score = tl.log(correction) + _token_noise(seed, offset + position[:, None], token[None, :])
    score = tl.where(inside & (correction > 0) & (score == score), score, -float("inf"))
    selected_local = tl.argmax(score, 1, tie_break_left=True)
    base = Partials + (row * WIDTH + position) * 3 * BLOCKS + tile
    tl.store(base, tl.sum(correction, 1), position < WIDTH)
    tl.store(base + BLOCKS, tl.max(score, 1), position < WIDTH)
    tl.store(
        base + 2 * BLOCKS, (tl.load(VocabularyOffset) + tile * BLOCK + selected_local).to(tl.float32), position < WIDTH
    )


@triton.jit
def _correction_records(Partials, Summary, BLOCKS: tl.constexpr, PAD: tl.constexpr, WORDS: tl.constexpr):
    distribution = tl.program_id(0)
    tile = tl.arange(0, PAD)
    base = Partials + distribution * 3 * BLOCKS + tile
    masses = tl.load(base, tile < BLOCKS, other=0.0)
    scores = tl.load(base + BLOCKS, tile < BLOCKS, other=-float("inf"))
    ids = tl.load(base + 2 * BLOCKS, tile < BLOCKS, other=0.0)
    winner = tl.argmax(scores, 0, tie_break_left=True)
    token = tl.sum(tl.where(tile == winner, ids, 0.0), 0)
    word = tl.arange(0, WORDS)
    record = tl.where(
        word == 0, tl.sum(masses, 0), tl.where(word == 1, tl.max(scores, 0), tl.where(word == 2, token, 0.0))
    )
    tl.store(Summary + distribution * WORDS + word, record)


@triton.jit
def _complete_block(
    Selected,
    Residual,
    Drafts,
    DraftValid,
    TargetValid,
    Limits,
    Slots,
    Generations,
    LiveRows,
    Generation,
    Status,
    Seeds,
    RngGeneration,
    RngOffset,
    Tokens,
    Count,
    Accepted,
    Offered,
    Valid,
    Increment,
    Survival,
    WIDTH: tl.constexpr,
    WORLD: tl.constexpr,
    RANK_PAD: tl.constexpr,
    CAPACITY: tl.constexpr,
    BATCH: tl.constexpr,
    VOCAB: tl.constexpr,
    RUNNING: tl.constexpr,
    RESERVATION: tl.constexpr,
    HAS_LIMITS: tl.constexpr,
    WORDS: tl.constexpr,
    SURVIVAL: tl.constexpr,
    POSITIONS: tl.constexpr,
):
    row = tl.program_id(0)
    rank = tl.arange(0, RANK_PAD)
    records = Selected + (row * WORLD + rank) * WORDS
    limit = tl.load(Limits + row) if HAS_LIMITS else WIDTH
    valid = (
        (limit >= 1)
        & (limit <= WIDTH)
        & _row_live(Slots, Generations, LiveRows, Generation, Status, row, CAPACITY, BATCH, RUNNING)
    )
    slot = tl.minimum(tl.maximum(tl.load(Slots + row).to(tl.int64), 0), CAPACITY - 1)
    seed = tl.load(Seeds + slot).to(tl.int64) ^ _TARGET_DOMAIN
    offset = tl.where(tl.load(RngGeneration + slot) == tl.load(Generations + row), tl.load(RngOffset + slot), 0)
    log_prefix = tl.full((), 0.0, tl.float32)
    accepted = tl.full((), 0, tl.int32)
    step_ids = tl.arange(0, POSITIONS)
    probs = tl.full((POSITIONS,), 0.0, tl.float32)
    survivals = tl.full((POSITIONS,), -1.0, tl.float32)
    for step in tl.static_range(WIDTH):
        if step < limit:
            mass = tl.sum(tl.load(records + 2 * (WORDS // 4) + step, rank < WORLD, other=0.0), 0)
            valid &= (tl.abs(mass - 1) <= 1e-4) & tl.load(TargetValid + row * WIDTH + step)
            if step < WIDTH - 1:
                if step < limit - 1:
                    qmass = tl.sum(tl.load(records + 3 * (WORDS // 4) + step, rank < WORLD, other=0.0), 0)
                    token = tl.load(Drafts + row * (WIDTH - 1) + step)
                    q = tl.sum(tl.load(records + WORDS // 4 + step, rank < WORLD, other=0.0), 0)
                    p = tl.sum(tl.load(records + step, rank < WORLD, other=0.0), 0)
                    valid &= (
                        (tl.abs(qmass - 1) <= 1e-4)
                        & (q > 0)
                        & (token >= 0)
                        & (token < VOCAB)
                        & tl.load(DraftValid + row * (WIDTH - 1) + step)
                    )
                    log_prefix = tl.minimum(log_prefix + tl.log(p) - tl.log(q), 0.0)
                    prefix = tl.exp(log_prefix)
                    probability = prefix
                    if step < limit - 2:
                        next_record = Residual + ((row * WIDTH + step + 1) * WORLD + rank) * WORDS
                        mass = tl.sum(tl.load(next_record, rank < WORLD, other=0.0), 0)
                        denominator = mass + 1.0 - prefix
                        probability = tl.where(denominator > 0, mass / denominator, 1.0)
                    counter = (offset + step).to(tl.uint64)
                    bits, _, _, _ = tl.philox(seed, counter.to(tl.uint32), (counter >> 32).to(tl.uint32), 0, 0)
                    draw = (bits.to(tl.float32) + 0.5) * 2.3283064365386963e-10
                    accepted = tl.where(draw <= probability, step + 1, accepted)
                    clamped_prob = tl.where(
                        probability == probability, tl.minimum(tl.maximum(probability, 0.0), 1.0), 0.0
                    )
                    probs = tl.where(step_ids == step, clamped_prob, probs)
    # Block verification accepts prefix >= s + 1 iff at least one independent test
    # k in s..(limit - 2) satisfies draw_k <= h_k, giving conditional survival
    # P(accepted >= s + 1 | drafts) = 1 - prod_{k=s}^{limit - 2} (1 - h_k).
    # Evaluating backward via S_s = S_{s+1} + h_s * (1 - S_{s+1}) preserves FP32
    # monotonicity and avoids catastrophic cancellation near 0.
    suffix = tl.full((), 0.0, tl.float32)
    for back in tl.static_range(WIDTH - 1):
        step = WIDTH - 2 - back
        if step < limit - 1:
            h = tl.sum(tl.where(step_ids == step, probs, 0.0), 0)
            suffix = tl.minimum(suffix + h * (1.0 - suffix), 1.0)
            survivals = tl.where(step_ids == step, suffix, survivals)
    correction = Residual + ((row * WIDTH + accepted) * WORLD + rank) * WORDS
    winners = tl.load(correction + 1, rank < WORLD, other=-float("inf"))
    selected_rank = tl.argmax(winners, 0, tie_break_left=True)
    ids = tl.load(correction + 2, rank < WORLD, other=0.0)
    next_token = tl.sum(tl.where(rank == selected_rank, ids, 0.0), 0).to(tl.int64)
    valid &= tl.max(winners, 0) > -float("inf")
    draft = tl.load(Drafts + row * (WIDTH - 1) + step_ids, step_ids < WIDTH - 1, other=-1)
    output = tl.where(step_ids < accepted, draft, next_token)
    tl.store(Tokens + row * WIDTH + step_ids, tl.where(valid & (step_ids <= accepted), output, -1), step_ids < WIDTH)
    tl.store(Survival + row * SURVIVAL + step_ids, tl.where(valid, survivals, -1.0), step_ids < SURVIVAL)
    tl.store(Valid + row, valid)
    tl.store(Offered + row, tl.minimum(tl.maximum(limit - 1, 0), WIDTH - 1))
    tl.store(Accepted + row, tl.where(valid, accepted, 0))
    tl.store(Count + row, tl.where(valid, accepted + 1, 0))
    tl.store(Increment + row, tl.where(valid, RESERVATION, 0))


class PreparedVocabularySoftmax:
    """Full-softmax or greedy target distributions, retaining only local FP32 p.

    Top-k, top-p and min-p filters must be disabled in the declared serving
    policy. Unexpected device filter state invalidates the row. Penalties,
    temperature and grammar use global token IDs and the committed histogram.
    """

    def __init__(
        self,
        logits,
        probabilities,
        valid,
        requests,
        slots,
        generations,
        live_rows,
        candidates,
        *,
        start,
        runtime,
        session,
        coordinator,
        name,
        workspace=None,
        embedding=None,
        head=None,
        pending=None,
        seeds=None,
        offsets=None,
        tokens=None,
        tile_masses=None,
        norm_stats=None,
        token_limits=None,
        confidence=None,
        stage_rows: bool = False,
        tile_rows: int | None = None,
        raw_lse=None,
        logprob_requested=None,
        sample_indices=None,
        sample_limits=None,
        active_steps=None,
        score_block: int = DEFAULT_VERIFY_SCORE_BLOCK,
        markov_batched_opt: int = DEFAULT_MARKOV_BATCHED_OPT,
        fused_summary: bool = True,
    ):
        sample = tokens is not None
        has_indices = sample_indices is not None
        if has_indices:
            if sample:
                raise ValueError("indexed compact vocabulary logits apply only to target softmax")
            if token_limits is None or sample_limits is None:
                raise ValueError("indexed compact vocabulary logits require token_limits and sample_limits")
            if (
                logits.ndim != 2
                or logits.dtype not in (torch.bfloat16, torch.float32)
                or logits.stride(-1) != 1
                or valid.ndim != 2
            ):
                raise ValueError("indexed vocabulary logits require 2D BF16/FP32 [tokens,local vocabulary] and 2D valid")
            b, w = valid.shape
            local = logits.shape[1]
            prob_shape = tuple(logits.shape)
        else:
            if logits.ndim != 3 or logits.dtype not in (torch.bfloat16, torch.float32) or logits.stride(-1) != 1:
                raise ValueError("vocabulary logits require BF16/FP32 [batch,width,local vocabulary]")
            b, w, local = logits.shape
            prob_shape = (b, w, local)
        _geometry(b, w + 1 if sample else w)
        world = 1 if runtime is None else runtime.world_size
        if (
            type(start) is not int
            or start < 0
            or start % local
            or start + local > local * world
            or not (local * (world - 1) < requests.vocab_size <= local * world)
            or requests.vocab_size > 2**24
        ):
            raise ValueError("vocabulary shards require equal contiguous partitions covering exactly the vocabulary")
        device = logits.device
        _metadata(requests, slots, generations, live_rows, b, device)
        _tensor(probabilities, prob_shape, torch.float32, device, "local probabilities")
        _tensor(valid, (b, w), torch.bool, device, "distribution validity")
        _tensor(candidates, (b, w if sample else w - 1), torch.int64, device, "candidate prefix IDs")
        if has_indices:
            _tensor(sample_indices, (b * w,), torch.int64, device, "sample indices")
            _tensor(sample_limits, (b,), torch.int32, device, "sample limits")
        if active_steps is not None:
            if not sample or type(active_steps) is not int or not 0 <= active_steps <= w:
                raise ValueError("active_steps must be an integer within 0..=width for proposal sampling")
        self.active_steps = w if (not sample or active_steps is None) else active_steps
        self.sample_indices, self.sample_limits, self.has_indices = sample_indices, sample_limits, has_indices
        if type(score_block) is not int or score_block not in ALLOWED_VERIFY_SCORE_BLOCKS:
            raise ValueError(f"score_block must be one of {ALLOWED_VERIFY_SCORE_BLOCKS}, got {score_block!r}")
        if type(markov_batched_opt) is not int or markov_batched_opt not in ALLOWED_MARKOV_BATCHED_OPTS:
            raise ValueError(
                f"markov_batched_opt must be one of {ALLOWED_MARKOV_BATCHED_OPTS}, got {markov_batched_opt!r}"
            )
        if type(fused_summary) is not bool:
            raise TypeError("fused_summary must be a boolean")
        blocks = triton.cdiv(local, 256)
        if tile_masses is not None and norm_stats is not None:
            raise ValueError("vocabulary distribution accepts either tile_masses or norm_stats, not both")
        if tile_masses is not None:
            _tensor(tile_masses, (b, w, blocks), torch.float32, device, "tile probability masses")
        if norm_stats is not None:
            _tensor(norm_stats, (b, w, NORM_STATS_WORDS), torch.float32, device, "deferred normalization stats")
        if token_limits is not None:
            _tensor(token_limits, (b,), torch.int32, device, "token limits")
        if confidence is not None:
            _tensor(confidence, (b, w), torch.float32, device, "distribution confidence")
        if (raw_lse is None) != (logprob_requested is None) or (sample and raw_lse is not None):
            raise ValueError("raw logprobs require a target distribution, raw LSE output and request flags")
        self.raw_lse, self.logprob_requested = raw_lse, logprob_requested
        self.has_raw_lse = raw_lse is not None
        if self.has_raw_lse:
            if not logits.is_contiguous():
                raise ValueError("raw logprobs require contiguous target logits")
            _tensor(raw_lse, (b, w), torch.float32, device, "raw logprob LSE")
            _tensor(logprob_requested, (requests.capacity,), torch.int32, device, "logprob_requested")
        self.markov = embedding is not None
        fp8 = isinstance(head, RowScaledFP8MarkovWeight)
        values = head.values if fp8 else head
        scale = head.scale if fp8 else None
        if sample:
            _tensor(tokens, (b, w), torch.int64, device, "proposal tokens")
            _tensor(seeds, (b,), torch.int64, device, "proposal seeds")
            _tensor(offsets, (b,), torch.int64, device, "proposal offsets")
            if self.markov:
                if (
                    embedding.dtype != torch.bfloat16
                    or embedding.ndim != 2
                    or embedding.shape[0] != requests.vocab_size
                    or not embedding.is_contiguous()
                    or values.shape != (local, embedding.shape[1])
                    or not values.is_contiguous()
                    or values.dtype != (torch.float8_e4m3fn if fp8 else torch.bfloat16)
                    or embedding.shape[1] % 64
                    or values.device != device
                    or embedding.device != device
                ):
                    raise ValueError(
                        "Markov proposals require replicated BF16 embeddings and a contiguous BF16/E4M3 head shard"
                    )
                _tensor(pending, (b,), torch.int64, device, "pending tokens")
                if fp8:
                    record_numeric_tensor(values)
                    record_numeric_tensor(scale)
        elif self.markov:
            raise ValueError("target softmax cannot attach proposal Markov weights")
        if type(stage_rows) is not bool:
            raise TypeError("stage_rows must be a boolean")
        if stage_rows and not (sample and self.markov):
            raise ValueError("stage_rows needs Markov proposals")
        self.stage_rows = stage_rows
        if tile_rows is not None and (type(tile_rows) is not int or tile_rows < 1):
            raise ValueError("tile_rows must be a positive integer or None")
        if tile_rows is not None and not (sample and self.markov):
            raise ValueError("tile_rows needs Markov proposals")
        self.tile_rows = tile_rows
        self.logits, self.probabilities, self.valid = logits, probabilities, valid
        self.tile_masses, self.has_masses = tile_masses, tile_masses is not None
        self.norm_stats, self.deferred_normalize = norm_stats, norm_stats is not None
        self.limits, self.has_token_limits = token_limits, token_limits is not None
        self.confidence, self.has_confidence = confidence, confidence is not None
        self.state, self.slots, self.generations, self.live_rows = requests, slots, generations, live_rows
        self.candidates, self.start, self.world, self.batch, self.width, self.local = (
            candidates,
            start,
            world,
            b,
            w,
            local,
        )
        # Rank-local vocabulary placement is a binding, so TP peers reuse the
        # same compiled computation while retaining their own global token IDs.
        self.vocabulary_offset = persistent_copy(torch.tensor([start], dtype=torch.int32, device=device))
        self.embedding, self.head, self.scale, self.pending = embedding, values, scale, pending
        self.seeds, self.offsets, self.tokens, self.sample = seeds, offsets, tokens, sample
        self.step_gated = bool(sample and self.has_token_limits and self.width > 1 and self.active_steps > 0)
        self.batched_finish = bool(sample and self.markov and self.active_steps > 1)
        self.use_tiled_markov = bool(
            self.batched_finish and self.markov and stage_rows and scale is not None
            and tile_rows is None and 17 <= b <= 32 and values.shape[1] % 64 == 0
        )
        self.markov_batched_opt = int(markov_batched_opt)
        self.use_batched_markov = bool(
            not self.use_tiled_markov
            and self.markov
            and self.sample
            and (b >= 2 or self.markov_batched_opt == 4)
            and values.shape[1] >= 64
            and self.tile_rows != 1
        )
        # 1-wave C1 (B=1, non-batched non-tiled Markov) uses BLOCK=256 / CHUNK=32 / num_warps=8;
        # 2D batched Markov uses BLOCK=128 / num_warps=8; target verify defaults to score_block=2048.
        self._c1_markov = bool(self.markov and self.sample and not self.use_tiled_markov and not self.use_batched_markov)
        self.score_block = 256
        self.markov_chunk = 32 if self._c1_markov else 64
        self.score_num_warps = 8 if self._c1_markov else 4
        if not self.sample:
            self.score_block = int(score_block)
            self.score_num_warps = 8 if self.score_block >= 1024 else 4
        elif self.use_batched_markov:
            self.score_block = 128
            self.score_num_warps = 8
        score_blocks = triton.cdiv(local, self.score_block)
        self.raw_tiles = score_blocks if self.has_raw_lse else 0
        summary_rows = b if sample else b * w
        self.fused_summary = bool(fused_summary)
        if self.use_batched_markov and self.markov_batched_opt == 2 and b >= 8:
            self.fused_summary = False
        self.arrival_counts = (
            persistent_zeros((summary_rows,), torch.int32, device) if self.fused_summary else None
        )
        gathered_shape = (
            (self.active_steps, b, world * SUMMARY_WORDS)
            if self.batched_finish
            else (summary_rows, world * SUMMARY_WORDS)
        )
        staged_shape = (
            ((self.active_steps, b, embedding.shape[1]) if self.batched_finish else (b, embedding.shape[1]))
            if stage_rows
            else None
        )
        partial_words = 6 if self.has_confidence else 5
        self.scratch = bind_scratch(
            dict(
                partials=((summary_rows, partial_words, score_blocks), torch.float32),
                summary=((summary_rows, SUMMARY_WORDS), torch.float32),
                gathered=(gathered_shape, torch.float32),
                **({"step_gates": ((self.active_steps, 4), torch.int32)} if self.step_gated else {}),
                **({"raw_stats": ((b, w, self.raw_tiles, 2), torch.float32)} if self.raw_tiles else {}),
                **({"staged": (staged_shape, torch.bfloat16)} if stage_rows else {}),
                **({"markov_bias": ((b, local), torch.float32)} if self.use_tiled_markov else {}),
            ),
            device=device,
            workspace=workspace,
        )
        self._gathered_views = (
            tuple(self.scratch["gathered"][i] for i in range(self.active_steps)) if self.batched_finish else ()
        )
        self._staged_views = (
            tuple(self.scratch["staged"][i] for i in range(self.active_steps))
            if (stage_rows and self.batched_finish)
            else ()
        )
        self._step_gate_views = (
            tuple(self.scratch["step_gates"][i, :1] for i in range(self.active_steps)) if self.step_gated else ()
        )
        gather_output = self._gathered_views[0] if self.batched_finish else self.scratch["gathered"]
        self.gather = PreparedAllGather(
            self.scratch["summary"],
            gather_output,
            runtime=runtime,
            session=session,
            coordinator=coordinator,
            name=name + ".statistics",
            has_gate=self.step_gated,
        )
        self.step_gate_kernel = None
        self.steps = None
        self.batched_normalize = None

    def prepare(self):
        from ignition.components.sampling import RUNNING

        b, w, local, s, state = self.batch, self.width, self.local, self.scratch, self.state
        blocks = triton.cdiv(local, 256)
        score_blocks = triton.cdiv(local, self.score_block)
        use_batched_markov = self.use_batched_markov
        rows_per_cta = min(b, self.tile_rows or 16, 16) if use_batched_markov else 1
        if self.step_gated:
            self.step_gate_kernel = prepare_triton(
                _prepare_proposal_step_gates,
                (
                    self.limits,
                    self.valid,
                    self.tokens,
                    self.confidence,
                    s["step_gates"],
                    self.slots,
                    self.generations,
                    self.live_rows,
                    state.generation,
                    state.status,
                ),
                (1, 1, 1),
                BATCH=b,
                WIDTH=w,
                ACTIVE_STEPS=self.active_steps,
                BATCH_PAD=triton.next_power_of_2(b),
                STEP_PAD=triton.next_power_of_2(w),
                CAPACITY=state.capacity,
                RUNNING=RUNNING,
                HAS_CONFIDENCE=self.has_confidence,
                HAS_LIVENESS=True,
                num_warps=4,
            )
        steps = []
        logit_step_stride = 0 if self.has_indices else self.logits.stride(1)
        for step in range(self.active_steps if self.sample else 1):
            summary_rows = b if self.sample else b * w
            step_gate_arg = self._step_gate_views[step] if self.step_gated else None
            staged_step = self._staged_views[step] if (self.stage_rows and self.batched_finish) else s.get("staged")
            score_embedding = (
                s["markov_bias"]
                if self.use_tiled_markov
                else staged_step
                if self.stage_rows
                else self.embedding
            )
            score_prefix_args = (
                self.vocabulary_offset,
                self.logits,
                self.probabilities,
                s["partials"],
                score_embedding,
                self.head,
                self.scale,
                self.pending,
                self.candidates,
                state.histogram,
                self.slots,
                self.generations,
                self.live_rows,
                state.generation,
                state.status,
                state.parameters,
                state.top_k,
                state.grammar_mask,
                state.grammar_enabled,
                self.seeds,
                self.offsets,
                self.limits,
            )
            score_stride_args = (
                self.logits.stride(0),
                logit_step_stride,
                state.histogram.stride(0),
                state.grammar_mask.stride(0),
            )
            score_kwargs = dict(
                LOCAL=local,
                VOCAB=state.vocab_size,
                WIDTH=w,
                DRAFTS=self.candidates.shape[1],
                PREFIX=step if self.sample else w - 1,
                BLOCKS=score_blocks,
                CAPACITY=state.capacity,
                BATCH=b,
                RUNNING=RUNNING,
                MARKOV=self.markov,
                RANK=64 if self.head is None else self.head.shape[1],
                FP8=self.scale is not None,
                SAMPLE=self.sample,
                STEP=step,
                BLOCK=self.score_block,
                HAS_LIMITS=self.has_token_limits,
                STAGED=self.stage_rows,
                PARAMETERS=state.parameters.shape[1],
                HAS_GATE=self.step_gated,
                HAS_CONFIDENCE=self.has_confidence,
                num_warps=self.score_num_warps,
                enable_fp_fusion=False,
            )
            pre_ops = []
            if self.stage_rows and (not self.batched_finish or step == 0):
                pre_ops.append(
                    prepare_triton(
                        _stage_markov_rows,
                        (self.embedding, self.pending, self.candidates, staged_step, step_gate_arg),
                        (b, 1, 1),
                        DRAFTS=self.candidates.shape[1],
                        VOCAB=state.vocab_size,
                        RANK=self.head.shape[1],
                        RANK_PAD=triton.next_power_of_2(self.head.shape[1]),
                        STEP=step,
                        HAS_GATE=self.step_gated,
                        num_warps=1,
                    )
                )
            if self.use_tiled_markov:
                pre_ops.append(
                    prepare_triton(
                        _markov_gemm_bias,
                        (staged_step, self.head, self.scale, s["markov_bias"], step_gate_arg),
                        (triton.cdiv(local, 256), 1, 1),
                        LOCAL=local,
                        RANK=self.head.shape[1],
                        BATCH=b,
                        BLOCK_M=256,
                        BLOCK_N=max(16, triton.next_power_of_2(b)),
                        BLOCK_K=64,
                        HAS_GATE=self.step_gated,
                        num_warps=4,
                    )
                )
            if use_batched_markov:
                opt4_ok = bool(
                    self.markov_batched_opt == 4
                    and not self.has_confidence
                    and _HAS_MARKOV_OPT4_CUTE
                    and self.logits.is_cuda
                    and self.logits.dtype == torch.bfloat16
                    and (self.stage_rows or self.embedding.dtype == torch.bfloat16)
                    and self.score_block == 128
                    and self.head.shape[1] % 64 == 0
                    and rows_per_cta <= 16
                    and (
                        (
                            self.scale is not None
                            and self.head.dtype == torch.float8_e4m3fn
                            and self.scale.dtype == torch.float32
                        )
                        or (self.scale is None and self.head.dtype == torch.bfloat16)
                    )
                )
                if opt4_ok:
                    runner = _compile_markov_opt4_cached(
                        self.logits.device.index if self.logits.device.index is not None else 0,
                        local,
                        state.vocab_size,
                        w,
                        self.candidates.shape[1],
                        step,
                        score_blocks,
                        state.capacity,
                        b,
                        RUNNING,
                        self.head.shape[1],
                        self.scale is not None,
                        step,
                        rows_per_cta,
                        self.has_token_limits,
                        self.stage_rows,
                        state.parameters.shape[1],
                        self.step_gated,
                        self.fused_summary,
                    )
                    if not _compile_planning() and not _compile_only_launches_enabled():
                        _load_programs(runner)
                    handle = next(_MARKOV_OPT4_HANDLES)
                    _MARKOV_OPT4_RUNNERS[handle] = runner
                    score = _PreparedMarkovOpt4Op(
                        (*score_prefix_args, step_gate_arg, s["summary"], self.arrival_counts, *score_stride_args),
                        handle,
                        runner,
                    )
                else:
                    batched_kernel = (
                        _score_tiles_markov_batched_t
                        if self.markov_batched_opt in (3, 4)
                        else _score_tiles_markov_batched
                    )
                    score = prepare_triton(
                        batched_kernel,
                        (*score_prefix_args, step_gate_arg, s["summary"], self.arrival_counts, *score_stride_args),
                        (score_blocks, triton.cdiv(b, rows_per_cta), 1),
                        ROWS_PER_CTA=rows_per_cta,
                        FUSE_SUMMARY=self.fused_summary,
                        SUMMARY_PAD=triton.next_power_of_2(score_blocks),
                        OPT_BATCHED_SUMMARY=(self.markov_batched_opt != 0),
                        **score_kwargs,
                    )
            else:
                score = prepare_triton(
                    _score_tiles,
                    (
                        *score_prefix_args,
                        self.sample_indices,
                        self.sample_limits,
                        step_gate_arg,
                        *score_stride_args,
                        self.logprob_requested if self.has_raw_lse else None,
                        s.get("raw_stats"),
                        s["summary"],
                        self.arrival_counts,
                    ),
                    (score_blocks, summary_rows, 1),
                    PRECOMPUTED_BIAS=self.use_tiled_markov,
                    HAS_INDICES=self.has_indices,
                    MARKOV_CHUNK=self.markov_chunk,
                    HAS_RAW_LSE=self.has_raw_lse,
                    FUSE_SUMMARY=self.fused_summary,
                    SUMMARY_PAD=triton.next_power_of_2(score_blocks),
                    RAW_TILES=self.raw_tiles,
                    RAW_PAD=triton.next_power_of_2(self.raw_tiles) if self.raw_tiles else 0,
                    **score_kwargs,
                )
            summary = (
                None
                if self.fused_summary
                else prepare_triton(
                    _softmax_records,
                    (
                        s["partials"],
                        s["summary"],
                        s.get("raw_stats"),
                        self.logprob_requested,
                        self.slots if self.has_raw_lse else None,
                        self.live_rows if self.has_raw_lse else None,
                        step_gate_arg,
                    ),
                    (summary_rows, 1, 1),
                    BLOCKS=score_blocks,
                    PAD=triton.next_power_of_2(score_blocks),
                    WIDTH=w,
                    CAPACITY=state.capacity,
                    BATCH=b,
                    RAW_TILES=self.raw_tiles,
                    RAW_PAD=triton.next_power_of_2(self.raw_tiles) if self.raw_tiles else 0,
                    HAS_GATE=self.step_gated,
                    HAS_CONFIDENCE=self.has_confidence,
                    num_warps=4,
                )
            )
            if self.batched_finish:
                stage_next = bool(self.stage_rows and step + 1 < self.active_steps)
                if step + 1 < self.active_steps or self.deferred_normalize:
                    rank = 1 if not stage_next else self.head.shape[1]
                    write_conf = bool(self.has_confidence and self.deferred_normalize)
                    normalize = prepare_triton(
                        _extract_and_stage_markov,
                        (
                            self._gathered_views[step],
                            self.valid,
                            self.tokens,
                            self.embedding if stage_next else self.tokens,
                            self._staged_views[step + 1] if stage_next else self.tokens,
                            self.limits,
                            self.slots,
                            self.generations,
                            self.live_rows,
                            state.generation,
                            state.status,
                            step_gate_arg,
                            self.vocabulary_offset if self.deferred_normalize else None,
                            self.norm_stats if self.deferred_normalize else None,
                            self.confidence if write_conf else None,
                        ),
                        (b, 1, 1),
                        VOCAB=state.vocab_size,
                        WIDTH=w,
                        STEP=step,
                        WORLD=self.world,
                        CAPACITY=state.capacity,
                        BATCH=b,
                        RUNNING=RUNNING,
                        RANK_PAD=triton.next_power_of_2(self.world),
                        STAGE_NEXT=stage_next,
                        RANK=rank,
                        EMBED_PAD=triton.next_power_of_2(rank),
                        HAS_LIMITS=self.has_token_limits,
                        HAS_GATE=self.step_gated,
                        LOCAL=local,
                        WRITE_NORM_STATS=self.deferred_normalize,
                        HAS_CONFIDENCE=write_conf,
                        num_warps=1,
                    )
                else:
                    normalize = None
            elif self.deferred_normalize:
                normalize = prepare_triton(
                    _finalize_distribution_stats,
                    (
                        self.vocabulary_offset,
                        s["gathered"],
                        self.norm_stats,
                        self.valid,
                        self.tokens,
                        self.confidence,
                        self.limits,
                        self.slots,
                        self.generations,
                        self.live_rows,
                        state.generation,
                        state.status,
                        state.parameters,
                        self.logprob_requested,
                        self.raw_lse,
                        self.sample_limits,
                        step_gate_arg,
                    ),
                    (summary_rows, 1, 1),
                    LOCAL=local,
                    VOCAB=state.vocab_size,
                    WIDTH=w,
                    STEP=step,
                    WORLD=self.world,
                    CAPACITY=state.capacity,
                    BATCH=b,
                    RUNNING=RUNNING,
                    SAMPLE=self.sample,
                    RANK_PAD=triton.next_power_of_2(self.world),
                    HAS_LIMITS=self.has_token_limits,
                    HAS_CONFIDENCE=self.has_confidence,
                    RAW_LOGPROBS=self.has_raw_lse,
                    PARAMETERS=state.parameters.shape[1],
                    HAS_INDICES=self.has_indices,
                    HAS_GATE=self.step_gated,
                    num_warps=1,
                    enable_fp_fusion=False,
                )
            else:
                normalize = prepare_triton(
                    _finish_distribution,
                    (
                        self.vocabulary_offset,
                        self.probabilities,
                        s["gathered"],
                        self.valid,
                        self.tokens,
                        self.tile_masses,
                        self.confidence,
                        self.limits,
                        self.slots,
                        self.generations,
                        self.live_rows,
                        state.generation,
                        state.status,
                        state.parameters,
                        self.logprob_requested,
                        self.raw_lse,
                        self.sample_indices,
                        self.sample_limits,
                        step_gate_arg,
                    ),
                    (blocks, summary_rows, 1),
                    LOCAL=local,
                    VOCAB=state.vocab_size,
                    WIDTH=w,
                    STEP=step,
                    WORLD=self.world,
                    CAPACITY=state.capacity,
                    BATCH=b,
                    RUNNING=RUNNING,
                    SAMPLE=self.sample,
                    BLOCK=256,
                    BLOCKS=blocks,
                    RANK_PAD=triton.next_power_of_2(self.world),
                    HAS_MASSES=self.has_masses,
                    HAS_LIMITS=self.has_token_limits,
                    HAS_CONFIDENCE=self.has_confidence,
                    RAW_LOGPROBS=self.has_raw_lse,
                    PARAMETERS=state.parameters.shape[1],
                    HAS_INDICES=self.has_indices,
                    HAS_GATE=self.step_gated,
                    num_warps=4,
                    enable_fp_fusion=False,
                )
            steps.append((score, summary, normalize, *pre_ops))
        if self.batched_finish and not self.deferred_normalize:
            self.batched_normalize = prepare_triton(
                _finish_distribution_batched,
                (
                    self.vocabulary_offset,
                    self.probabilities,
                    s["gathered"],
                    self.valid,
                    self.tokens,
                    self.tile_masses,
                    self.confidence,
                    self.limits,
                    self.slots,
                    self.generations,
                    self.live_rows,
                    state.generation,
                    state.status,
                    s["step_gates"] if self.step_gated else None,
                    0,
                ),
                (blocks, self.active_steps * b, 1),
                LOCAL=local,
                WIDTH=w,
                WORLD=self.world,
                CAPACITY=state.capacity,
                BATCH=b,
                RUNNING=RUNNING,
                BLOCK=256,
                BLOCKS=blocks,
                RANK_PAD=triton.next_power_of_2(self.world),
                HAS_MASSES=self.has_masses,
                HAS_LIMITS=self.has_token_limits,
                HAS_CONFIDENCE=self.has_confidence,
                HAS_GATE=self.step_gated,
                num_warps=4,
                enable_fp_fusion=False,
            )
        self.steps = tuple(steps)

    def functional(self, *, session):
        if self.steps is None:
            raise RuntimeError("vocabulary distributions require preparation before functional conversion")
        values = dict(
            self.scratch,
            logits=self.logits,
            probabilities=self.probabilities,
            valid=self.valid,
            candidates=self.candidates,
            pending=self.pending,
            seeds=self.seeds,
            offsets=self.offsets,
            tokens=self.tokens,
            tile_masses=self.tile_masses,
            norm_stats=self.norm_stats,
            limits=self.limits,
            confidence=self.confidence,
            raw_lse=self.raw_lse,
            sample_indices=self.sample_indices,
            sample_limits=self.sample_limits,
        )
        self.local_layout = {
            name: (tuple(value.shape), value.dtype) for name, value in values.items() if value is not None
        }
        names = {id(value): name for name, value in values.items() if value is not None}
        for i, view in enumerate(self._gathered_views):
            names[id(view)] = ("gathered", i)
        for i, view in enumerate(self._staged_views):
            names[id(view)] = ("staged", i)
        for i, view in enumerate(self._step_gate_views):
            names[id(view)] = f"step_gate_{i}"
        ops = [op for operations in self.steps for op in operations if op is not None]
        if self.step_gate_kernel is not None:
            ops.append(self.step_gate_kernel)
        if self.batched_normalize is not None:
            ops.append(self.batched_normalize)
        for operation in ops:
            operation.local_slots = tuple(
                (index, names[id(value)]) for index, value in enumerate(operation.args) if id(value) in names
            )
            operation.args = tuple(None if id(value) in names else value for value in operation.args)
        self.gather.functional(session=session)
        self.logits = self.probabilities = self.valid = self.candidates = self.pending = None
        self.seeds = self.offsets = self.tokens = self.scratch = self.tile_masses = self.norm_stats = None
        self.limits = self.confidence = self.raw_lse = None
        self.sample_indices = self.sample_limits = None
        self._gathered_views = self._staged_views = self._step_gate_views = ()
        return self

    def prepare_proposal_step_gates(self, token_limits, *, valid, tokens, confidence=None):
        """Compute per-step proposal execution gates and clear inactive slots once per round."""
        if not self.step_gated:
            return None
        if self.step_gate_kernel is None:
            raise RuntimeError("vocabulary distributions require preparation")
        if token_limits is None:
            raise ValueError("vocabulary distribution token limits must match the prepared mask contract")
        if self.has_confidence and confidence is None:
            raise ValueError("vocabulary distribution requires caller-owned confidence when prepared with confidence")
        if self.scratch is not None:
            self.step_gate_kernel()
            return self.scratch["step_gates"]
        shape, dtype = self.local_layout["step_gates"]
        step_gates = torch.empty(shape, dtype=dtype, device=token_limits.device)
        local = {
            "limits": token_limits,
            "valid": valid,
            "tokens": tokens,
            "confidence": confidence,
            "step_gates": step_gates,
        }
        self._launch_op(self.step_gate_kernel, local)
        return step_gates

    def _launch_op(self, operation, local, *, grid_override=None, arg_overrides=None):
        args = list(operation.args)
        for index, slot_ref in operation.local_slots:
            if isinstance(slot_ref, tuple):
                name, step_idx = slot_ref
                args[index] = local[name][step_idx]
            else:
                args[index] = local[slot_ref]
        if arg_overrides:
            for index, value in arg_overrides.items():
                args[index] = value
        if isinstance(operation, _PreparedMarkovOpt4Op):
            operation.launch(tuple(args))
            return
        grid = operation.grid if grid_override is None else grid_override
        launch_triton(operation.kernel, operation.compiled, tuple(args), grid, **operation.options)

    def run(
        self,
        logits,
        candidates,
        *,
        pending=None,
        seeds=None,
        offsets=None,
        probabilities=None,
        valid=None,
        tokens=None,
        tile_masses=None,
        norm_stats=None,
        token_limits=None,
        confidence=None,
        raw_lse=None,
        staged=None,
        sample_indices=None,
        sample_limits=None,
        step_gates=None,
    ):
        return self._run_steps(
            self.steps,
            logits,
            candidates,
            pending=pending,
            seeds=seeds,
            offsets=offsets,
            probabilities=probabilities,
            valid=valid,
            tokens=tokens,
            tile_masses=tile_masses,
            norm_stats=norm_stats,
            token_limits=token_limits,
            confidence=confidence,
            raw_lse=raw_lse,
            staged=staged,
            sample_indices=sample_indices,
            sample_limits=sample_limits,
            step_gates=step_gates,
            start_step=0,
            is_single_step=False,
        )

    def run_step(
        self,
        step,
        logits,
        candidates,
        *,
        pending=None,
        seeds=None,
        offsets=None,
        probabilities=None,
        valid=None,
        tokens=None,
        tile_masses=None,
        norm_stats=None,
        token_limits=None,
        confidence=None,
        raw_lse=None,
        staged=None,
        sample_indices=None,
        sample_limits=None,
        step_gates=None,
    ):
        """Draw one prepared position after its recurrent correction becomes available."""
        if not self.sample or not 0 <= step < self.active_steps:
            raise ValueError("a proposal step must select one prepared sampling position")
        if self.batched_finish and self.stage_rows and staged is None:
            raise ValueError("run_step with staged batched Markov proposals requires caller-owned staged buffer")
        return self._run_steps(
            self.steps[step : step + 1],
            logits,
            candidates,
            pending=pending,
            seeds=seeds,
            offsets=offsets,
            probabilities=probabilities,
            valid=valid,
            tokens=tokens,
            tile_masses=tile_masses,
            norm_stats=norm_stats,
            token_limits=token_limits,
            confidence=confidence,
            raw_lse=raw_lse,
            staged=staged,
            sample_indices=sample_indices,
            sample_limits=sample_limits,
            step_gates=step_gates,
            start_step=step,
            is_single_step=True,
        )

    def _run_steps(
        self,
        steps,
        logits,
        candidates,
        *,
        pending,
        seeds,
        offsets,
        probabilities,
        valid,
        tokens,
        tile_masses=None,
        norm_stats=None,
        token_limits=None,
        confidence=None,
        raw_lse=None,
        staged=None,
        sample_indices=None,
        sample_limits=None,
        step_gates=None,
        start_step=0,
        is_single_step=False,
    ):
        if (token_limits is not None) != self.has_token_limits:
            raise ValueError("vocabulary distribution token limits must match the prepared mask contract")
        if self.has_masses and tile_masses is None:
            raise ValueError("vocabulary distribution requires caller-owned tile_masses when prepared with masses")
        if self.deferred_normalize and norm_stats is None:
            raise ValueError("vocabulary distribution requires caller-owned norm_stats when prepared deferred")
        if self.has_confidence and confidence is None:
            raise ValueError("vocabulary distribution requires caller-owned confidence when prepared with confidence")
        if (sample_indices is not None) != self.has_indices or (sample_limits is not None) != self.has_indices:
            raise ValueError("vocabulary distribution sample indices must match the prepared compact contract")
        if self.has_indices:
            _tensor(sample_indices, (self.batch * self.width,), torch.int64, logits.device, "sample indices")
            _tensor(sample_limits, (self.batch,), torch.int32, logits.device, "sample limits")
        if (raw_lse is not None) != self.has_raw_lse:
            raise ValueError("raw LSE output must match the prepared vocabulary distribution")
        if raw_lse is not None:
            if not logits.is_contiguous():
                raise ValueError("raw logprobs require contiguous target logits")
            _tensor(raw_lse, (self.batch, self.width), torch.float32, logits.device, "raw logprob LSE")
        if step_gates is not None and not self.step_gated:
            raise ValueError("proposal step gates require a step-gated proposal distribution")
        skip = {
            "logits",
            "candidates",
            "pending",
            "seeds",
            "offsets",
            "limits",
            "tile_masses",
            "norm_stats",
            "confidence",
            "raw_lse",
            "sample_indices",
            "sample_limits",
        }
        if step_gates is not None:
            skip.add("step_gates")
        if staged is not None:
            skip.add("staged")
        local = {
            name: torch.empty(shape, dtype=dtype, device=logits.device)
            for name, (shape, dtype) in self.local_layout.items()
            if name not in skip
        }
        local.update(
            logits=logits,
            candidates=candidates,
            pending=pending,
            seeds=seeds,
            offsets=offsets,
            limits=token_limits,
            raw_lse=raw_lse,
            sample_indices=sample_indices,
            sample_limits=sample_limits,
        )
        for name, value in (
            ("probabilities", probabilities),
            ("valid", valid),
            ("tokens", tokens),
            ("tile_masses", tile_masses),
            ("norm_stats", norm_stats),
            ("confidence", confidence),
            ("staged", staged),
        ):
            if value is not None:
                local[name] = value
        if self.step_gate_kernel is not None:
            if step_gates is not None:
                _tensor(
                    step_gates,
                    self.local_layout["step_gates"][0],
                    torch.int32,
                    logits.device,
                    "proposal step gates",
                )
                local["step_gates"] = step_gates
            else:
                self._launch_op(self.step_gate_kernel, local)
            gates_tensor = local["step_gates"]
            for offset in range(len(steps)):
                idx = start_step + offset
                local[f"step_gate_{idx}"] = gates_tensor[idx, :1]
        for offset, (score, summary, normalize, *pre_ops) in enumerate(steps):
            step_idx = start_step + offset
            step_gate = local[f"step_gate_{step_idx}"] if self.step_gated else None
            for operation in (*pre_ops, score, summary):
                if operation is not None:
                    self._launch_op(operation, local)
            if self.batched_finish:
                self.gather(local["summary"], output=local["gathered"][step_idx], gate=step_gate)
            else:
                local["gathered"] = self.gather(local["summary"], gate=step_gate)
            if normalize is not None and not (
                is_single_step and self.batched_finish and not self.deferred_normalize and not self.stage_rows
            ):
                self._launch_op(normalize, local)
        if self.batched_normalize is not None:
            if is_single_step:
                self._launch_op(
                    self.batched_normalize,
                    local,
                    grid_override=(self.batched_normalize.grid[0], self.batch, 1),
                    arg_overrides={len(self.batched_normalize.args) - 1: start_step},
                )
            else:
                self._launch_op(self.batched_normalize, local)
        return local["probabilities"], local["valid"], local.get("tokens")

    def __call__(self):
        if self.steps is None:
            raise RuntimeError("vocabulary distributions require preparation")
        if self.step_gate_kernel is not None:
            self.step_gate_kernel()
        for step_idx, (score, summary, normalize, *pre_ops) in enumerate(self.steps):
            step_gate = self._step_gate_views[step_idx] if self.step_gated else None
            for operation in pre_ops:
                operation()
            score()
            if summary is not None:
                summary()
            if self.batched_finish:
                self.gather(self.scratch["summary"], output=self._gathered_views[step_idx], gate=step_gate)
            else:
                self.gather(self.scratch["summary"], gate=step_gate)
            if normalize is not None:
                normalize()
        if self.batched_normalize is not None:
            self.batched_normalize()
        return self.probabilities


class PreparedVocabularyBlockVerification:
    """Speculative block acceptance with local FP32 proposal and target probabilities.

    For target probabilities p_i and the actual conditional proposals q_i, the
    block recurrence starts with r_0=1 and updates
    r_(i+1)=min(r_i*p_i(x_i)/q_i(x_i),1). Correction i has unnormalized mass
    d_i(x)=max(r_i*p_i(x)-q_i(x),0). The decision after draft i uses
    h_i=sum(d_(i+1))/(sum(d_(i+1))+1-r_(i+1)) when another draft follows,
    and h_i=r_(i+1) otherwise. The last successful decision selects the emitted
    prefix; its correction is sampled from d_i, or from p at the bonus position.
    The last successful decision determines the prefix; stopping at its first failed decision would
    implement a different algorithm. Log-domain recurrence preserves zero
    prefixes without overflow in a later p/q ratio.

    Normalized p and q remain on their vocabulary owner. Selected-token
    probabilities and residual winners cross ranks in fixed-size summaries.
    Scalar acceptance and token-wise residual draws use the request's target
    seed domain and complete 64-bit offsets; no batch coordinate enters RNG.
    The seeded trace differs from FlashInfer's serial-chain CDF sampling.
    """

    def __init__(
        self,
        draft_probs,
        drafts,
        target_probs,
        requests,
        slots,
        generations,
        live_rows,
        *,
        start,
        runtime,
        session,
        coordinator,
        name,
        rng,
        draft_valid,
        target_valid,
        token_limits=None,
        output=None,
        workspace=None,
        draft_tile_masses=None,
        target_tile_masses=None,
        draft_norm_stats=None,
        target_norm_stats=None,
        sample_indices=None,
        sample_limits=None,
        point_mass_proposal=False,
        correction_block: int = DEFAULT_VERIFY_CORRECTION_BLOCK,
    ):
        self.point_mass_proposal = bool(point_mass_proposal)
        self.deferred_norm = target_norm_stats is not None
        if self.deferred_norm and (draft_tile_masses is not None or target_tile_masses is not None):
            raise ValueError("block verification accepts either tile_masses or norm_stats, not both")
        if not self.deferred_norm and draft_norm_stats is not None:
            raise ValueError("deferred block verification requires both target_norm_stats and draft_norm_stats")
        if type(correction_block) is not int or correction_block not in ALLOWED_VERIFY_CORRECTION_BLOCKS:
            raise ValueError(
                f"correction_block must be one of {ALLOWED_VERIFY_CORRECTION_BLOCKS}, got {correction_block!r}"
            )
        has_indices = sample_indices is not None
        if has_indices:
            if target_probs.ndim != 2 or target_valid.ndim != 2:
                raise ValueError("indexed block verification requires 2D [tokens,local] target_probs and 2D target_valid")
            if token_limits is None or sample_limits is None:
                raise ValueError("indexed block verification requires token_limits and sample_limits")
            if not self.deferred_norm and (
                target_tile_masses is None or (not self.point_mass_proposal and draft_tile_masses is None)
            ):
                raise ValueError("indexed block verification requires precomputed tile masses or norm_stats")
            b, w = target_valid.shape
            local = target_probs.shape[1]
            target_prob_shape = tuple(target_probs.shape)
        else:
            b, w, local = target_probs.shape
            target_prob_shape = (b, w, local)
        _geometry(b, w)
        device = target_probs.device
        world = 1 if runtime is None else runtime.world_size
        if (
            type(start) is not int
            or start < 0
            or start % local
            or start + local > local * world
            or not local * (world - 1) < requests.vocab_size <= local * world
        ):
            raise ValueError("block verification requires equal contiguous vocabulary partitions")
        checks = [
            (target_probs, target_prob_shape, torch.float32, "target probabilities"),
            (drafts, (b, w - 1), torch.int64, "draft tokens"),
            (draft_valid, (b, w - 1), torch.bool, "draft validity"),
            (target_valid, (b, w), torch.bool, "target validity"),
            (rng.generation, (requests.capacity,), torch.int64, "RNG generation"),
            (rng.target_offset, (requests.capacity,), torch.int64, "RNG offset"),
        ]
        if not self.point_mass_proposal:
            checks.insert(0, (draft_probs, (b, w - 1, local), torch.float32, "proposal probabilities"))
        for value, shape, dtype, label in checks:
            _tensor(value, shape, dtype, device, label)
        _metadata(requests, slots, generations, live_rows, b, device)
        if token_limits is not None:
            _tensor(token_limits, (b,), torch.int32, device, "token limits")
        if has_indices:
            _tensor(sample_indices, (b * w,), torch.int64, device, "sample indices")
            _tensor(sample_limits, (b,), torch.int32, device, "sample limits")
        self.sample_indices, self.sample_limits, self.has_indices = sample_indices, sample_limits, has_indices
        blocks = triton.cdiv(local, 256)
        self.draft_norm_stats = draft_norm_stats
        self.target_norm_stats = target_norm_stats
        if self.deferred_norm:
            _tensor(target_norm_stats, (b, w, NORM_STATS_WORDS), torch.float32, device, "target norm stats")
            if not self.point_mass_proposal:
                if draft_norm_stats is None:
                    raise ValueError("deferred block verification requires draft_norm_stats")
                _tensor(draft_norm_stats, (b, w - 1, NORM_STATS_WORDS), torch.float32, device, "proposal norm stats")
            self.p, self.q, self.drafts = target_probs, (None if self.point_mass_proposal else draft_probs), drafts
            self.draft_tile_masses = self.target_tile_masses = None
            self.precomputed_masses = True
        elif self.point_mass_proposal:
            if target_tile_masses is None:
                raise ValueError("point-mass block verification requires precomputed target tile masses")
            _tensor(target_tile_masses, (b, w, blocks), torch.float32, device, "target tile masses")
            self.p, self.q, self.drafts = target_probs, None, drafts
            self.draft_tile_masses, self.target_tile_masses = None, target_tile_masses
            self.precomputed_masses = True
        else:
            if (draft_tile_masses is None) != (target_tile_masses is None):
                raise ValueError("precomputed tile masses require both draft and target tensors")
            if draft_tile_masses is not None:
                _tensor(draft_tile_masses, (b, w - 1, blocks), torch.float32, device, "proposal tile masses")
                _tensor(target_tile_masses, (b, w, blocks), torch.float32, device, "target tile masses")
            self.p, self.q, self.drafts = target_probs, draft_probs, drafts
            self.draft_tile_masses, self.target_tile_masses = draft_tile_masses, target_tile_masses
            self.precomputed_masses = draft_tile_masses is not None
        self.state, self.slots, self.generations, self.live_rows, self.rng = (
            requests,
            slots,
            generations,
            live_rows,
            rng,
        )
        self.draft_valid, self.target_valid, self.limits = draft_valid, target_valid, token_limits
        self.has_token_limits = token_limits is not None
        self.batch, self.width, self.local, self.start, self.world = b, w, local, start, world
        # Rank-local vocabulary placement is a binding, so TP peers reuse the
        # same compiled computation while retaining their own global token IDs.
        self.vocabulary_offset = persistent_copy(torch.tensor([start], dtype=torch.int32, device=device))
        self.output = SpeculativeAcceptance.allocate(b, w, device) if output is None else output
        self.output.validate(b, w, device)
        self.draw_reservation = 4 * ((w + 1 + 3) // 4)
        self.summary_words = verification_summary_words(w)
        self.corr_block = int(correction_block) if self.deferred_norm else 256
        self.corr_blocks = triton.cdiv(local, self.corr_block)
        self.corr_pos_pad = min(w, 2)
        self.corr_pos_groups = triton.cdiv(w, self.corr_pos_pad)
        partials_blocks = self.corr_blocks if self.deferred_norm else blocks
        self.scratch = bind_scratch(
            dict(
                partials=((b, w, 3, partials_blocks), torch.float32),
                selected_summary=((b, self.summary_words), torch.float32),
                selected=((b, world * self.summary_words), torch.float32),
                residual_summary=((b * w, self.summary_words), torch.float32),
                residual=((b * w, world * self.summary_words), torch.float32),
            ),
            device=device,
            workspace=workspace,
        )
        self.selected_gather = PreparedAllGather(
            self.scratch["selected_summary"],
            self.scratch["selected"],
            runtime=runtime,
            session=session,
            coordinator=coordinator,
            name=name + ".selected",
        )
        self.residual_gather = PreparedAllGather(
            self.scratch["residual_summary"],
            self.scratch["residual"],
            runtime=runtime,
            session=session,
            coordinator=coordinator,
            name=name + ".residual",
        )
        self.kernels = None

    def prepare(self):
        from ignition.components.sampling import RUNNING

        b, w, local, state, s, out = self.batch, self.width, self.local, self.state, self.scratch, self.output
        blocks = triton.cdiv(local, 256)
        partials = (
            None
            if self.precomputed_masses
            else prepare_triton(
                _distribution_masses,
                (self.p, self.q, s["partials"], self.limits),
                (blocks, b * w, 1),
                LOCAL=local,
                WIDTH=w,
                BLOCKS=blocks,
                BLOCK=256,
                HAS_LIMITS=self.has_token_limits,
                num_warps=4,
            )
        )
        if self.deferred_norm:
            selected = prepare_triton(
                _selected_records_deferred,
                (
                    self.vocabulary_offset,
                    self.p,
                    self.p if self.point_mass_proposal else self.q,
                    self.drafts,
                    self.target_norm_stats,
                    self.target_norm_stats if self.point_mass_proposal else self.draft_norm_stats,
                    self.target_valid,
                    self.draft_valid,
                    state.parameters,
                    self.slots,
                    s["selected_summary"],
                    self.limits,
                    self.sample_indices,
                    self.sample_limits,
                ),
                (b, 1, 1),
                CAPACITY=state.capacity,
                LOCAL=local,
                WIDTH=w,
                WORDS=self.summary_words,
                PARAMETERS=state.parameters.shape[1],
                HAS_LIMITS=self.has_token_limits,
                HAS_INDICES=self.has_indices,
                POINT_MASS_PROPOSAL=self.point_mass_proposal,
                num_warps=1,
                enable_fp_fusion=False,
            )
        else:
            selected = prepare_triton(
                _selected_records,
                (
                    self.vocabulary_offset,
                    self.p,
                    self.p if self.point_mass_proposal else self.q,
                    self.drafts,
                    s["partials"],
                    self.target_tile_masses,
                    self.target_tile_masses if self.point_mass_proposal else self.draft_tile_masses,
                    s["selected_summary"],
                    self.limits,
                    self.sample_indices,
                    self.sample_limits,
                ),
                (b, 1, 1),
                LOCAL=local,
                WIDTH=w,
                BLOCKS=blocks,
                PAD=triton.next_power_of_2(blocks),
                WORDS=self.summary_words,
                PRECOMPUTED_MASSES=self.precomputed_masses,
                HAS_LIMITS=self.has_token_limits,
                HAS_INDICES=self.has_indices,
                POINT_MASS_PROPOSAL=self.point_mass_proposal,
                num_warps=4,
            )
        # Two positions share prefix work while retaining enough independent
        # vocabulary tiles to occupy the GPU for a single request.
        positions = min(w, 2)
        if self.deferred_norm:
            corr_blocks = self.corr_blocks
            corr_pos_pad = self.corr_pos_pad
            corr_warps = 8 if self.corr_block >= 1024 else 4
            residual = prepare_triton(
                _correction_tiles_deferred,
                (
                    self.vocabulary_offset,
                    self.p,
                    self.drafts if self.point_mass_proposal else self.q,
                    self.target_norm_stats,
                    self.target_norm_stats if self.point_mass_proposal else self.draft_norm_stats,
                    self.target_valid,
                    self.draft_valid,
                    state.parameters,
                    s["selected"],
                    s["partials"],
                    self.limits,
                    state.seed,
                    self.rng.generation,
                    self.rng.target_offset,
                    self.slots,
                    self.generations,
                    self.sample_indices,
                    self.sample_limits,
                    self.live_rows,
                ),
                (corr_blocks, b, self.corr_pos_groups),
                CAPACITY=state.capacity,
                LOCAL=local,
                VOCAB=state.vocab_size,
                WIDTH=w,
                POS_PAD=corr_pos_pad,
                WORLD=self.world,
                RANK_PAD=triton.next_power_of_2(self.world),
                BLOCKS=corr_blocks,
                BLOCK=self.corr_block,
                HAS_LIMITS=self.limits is not None,
                WORDS=self.summary_words,
                PARAMETERS=state.parameters.shape[1],
                HAS_INDICES=self.has_indices,
                POINT_MASS_PROPOSAL=self.point_mass_proposal,
                BATCH=b,
                HAS_LIVE_ROWS=True,
                num_warps=corr_warps,
                enable_fp_fusion=False,
            )
        else:
            residual = prepare_triton(
                _correction_tiles,
                (
                    self.vocabulary_offset,
                    self.p,
                    self.drafts if self.point_mass_proposal else self.q,
                    s["selected"],
                    s["partials"],
                    self.limits,
                    state.seed,
                    self.rng.generation,
                    self.rng.target_offset,
                    self.slots,
                    self.generations,
                    self.sample_indices,
                    self.sample_limits,
                ),
                (blocks, b, triton.cdiv(w, positions)),
                CAPACITY=state.capacity,
                LOCAL=local,
                VOCAB=state.vocab_size,
                WIDTH=w,
                POS_PAD=positions,
                WORLD=self.world,
                RANK_PAD=triton.next_power_of_2(self.world),
                BLOCKS=blocks,
                BLOCK=256,
                HAS_LIMITS=self.limits is not None,
                WORDS=self.summary_words,
                HAS_INDICES=self.has_indices,
                POINT_MASS_PROPOSAL=self.point_mass_proposal,
                num_warps=4,
                enable_fp_fusion=False,
            )
        summary = prepare_triton(
            _correction_records,
            (s["partials"], s["residual_summary"]),
            (b * w, 1, 1),
            BLOCKS=self.corr_blocks if self.deferred_norm else blocks,
            PAD=triton.next_power_of_2(self.corr_blocks if self.deferred_norm else blocks),
            WORDS=self.summary_words,
            num_warps=4,
        )
        finish = prepare_triton(
            _complete_block,
            (
                s["selected"],
                s["residual"],
                self.drafts,
                self.draft_valid,
                self.target_valid,
                self.limits,
                self.slots,
                self.generations,
                self.live_rows,
                state.generation,
                state.status,
                state.seed,
                self.rng.generation,
                self.rng.target_offset,
                out.token_ids,
                out.proposed_count,
                out.accepted_drafts,
                out.offered_drafts,
                out.valid,
                out.rng_increment,
                out.survival,
            ),
            (b, 1, 1),
            WIDTH=w,
            WORLD=self.world,
            RANK_PAD=triton.next_power_of_2(self.world),
            CAPACITY=state.capacity,
            BATCH=b,
            VOCAB=state.vocab_size,
            RUNNING=RUNNING,
            RESERVATION=self.draw_reservation,
            HAS_LIMITS=self.limits is not None,
            WORDS=self.summary_words,
            SURVIVAL=out.survival.shape[1],
            POSITIONS=triton.next_power_of_2(max(w, out.survival.shape[1])),
            num_warps=4,
            enable_fp_fusion=False,
        )
        self.kernels = partials, selected, residual, summary, finish

    def functional(self, *, session):
        if self.kernels is None:
            raise RuntimeError("vocabulary verification requires preparation before functional conversion")
        values = dict(
            self.scratch,
            p=self.p,
            drafts=self.drafts,
            draft_valid=self.draft_valid,
            target_valid=self.target_valid,
        )
        if not self.point_mass_proposal:
            values["q"] = self.q
        if self.has_token_limits:
            values["limits"] = self.limits
        if self.deferred_norm:
            if not self.point_mass_proposal:
                values["draft_norm_stats"] = self.draft_norm_stats
            values["target_norm_stats"] = self.target_norm_stats
        elif self.precomputed_masses:
            if not self.point_mass_proposal:
                values["draft_tile_masses"] = self.draft_tile_masses
            values["target_tile_masses"] = self.target_tile_masses
        if self.has_indices:
            values["sample_indices"] = self.sample_indices
            values["sample_limits"] = self.sample_limits
        values.update({"output." + name: getattr(self.output, name) for name in self.output.__dataclass_fields__})
        self.local_layout = {name: (tuple(value.shape), value.dtype) for name, value in values.items()}
        names = {id(value): name for name, value in values.items()}
        for operation in self.kernels:
            if operation is None:
                continue
            operation.local_slots = tuple(
                (index, names[id(value)]) for index, value in enumerate(operation.args) if id(value) in names
            )
            operation.args = tuple(None if id(value) in names else value for value in operation.args)
        self.selected_gather.functional(session=session)
        self.residual_gather.functional(session=session)
        self.p = self.q = self.drafts = self.draft_valid = self.target_valid = self.output = self.scratch = self.limits = None
        self.draft_tile_masses = self.target_tile_masses = self.draft_norm_stats = self.target_norm_stats = None
        self.sample_indices = self.sample_limits = None
        return self

    def run(
        self,
        draft_probs,
        drafts,
        target_probs,
        draft_valid,
        target_valid,
        *,
        token_limits=None,
        draft_tile_masses=None,
        target_tile_masses=None,
        draft_norm_stats=None,
        target_norm_stats=None,
        sample_indices=None,
        sample_limits=None,
    ):
        if (token_limits is not None) != self.has_token_limits:
            raise ValueError("vocabulary verification token limits must match the prepared mask contract")
        if self.deferred_norm:
            if target_norm_stats is None or (not self.point_mass_proposal and draft_norm_stats is None):
                raise ValueError("deferred vocabulary verification requires norm_stats")
        elif self.point_mass_proposal:
            if target_tile_masses is None:
                raise ValueError("point-mass vocabulary verification requires target tile masses")
        elif (draft_tile_masses is not None) != self.precomputed_masses or (
            target_tile_masses is not None
        ) != self.precomputed_masses:
            raise ValueError("vocabulary verification tile masses must match the prepared contract")
        if (sample_indices is not None) != self.has_indices or (sample_limits is not None) != self.has_indices:
            raise ValueError("vocabulary verification sample indices must match the prepared compact contract")
        if token_limits is not None:
            _tensor(token_limits, (self.batch,), torch.int32, target_probs.device, "token limits")
        if self.has_indices:
            _tensor(sample_indices, (self.batch * self.width,), torch.int64, target_probs.device, "sample indices")
            _tensor(sample_limits, (self.batch,), torch.int32, target_probs.device, "sample limits")
        out = SpeculativeAcceptance.allocate_empty(self.batch, self.width, target_probs.device)
        local = {
            name: torch.empty(shape, dtype=dtype, device=target_probs.device)
            for name, (shape, dtype) in self.local_layout.items()
            if name
            not in (
                "p",
                "q",
                "drafts",
                "draft_valid",
                "target_valid",
                "limits",
                "draft_tile_masses",
                "target_tile_masses",
                "draft_norm_stats",
                "target_norm_stats",
                "sample_indices",
                "sample_limits",
            )
            and not name.startswith("output.")
        }
        local.update(
            p=target_probs,
            q=draft_probs,
            drafts=drafts,
            draft_valid=draft_valid,
            target_valid=target_valid,
            limits=token_limits,
            draft_tile_masses=draft_tile_masses,
            target_tile_masses=target_tile_masses,
            draft_norm_stats=draft_norm_stats,
            target_norm_stats=target_norm_stats,
            sample_indices=sample_indices,
            sample_limits=sample_limits,
        )
        local.update({"output." + name: getattr(out, name) for name in out.__dataclass_fields__})
        partials, selected, residual, summary, finish = self.kernels
        for operation in (partials, selected, residual, summary, finish):
            if operation is None:
                continue
            if operation is residual:
                local["selected"] = self.selected_gather(local["selected_summary"])
            if operation is finish:
                local["residual"] = self.residual_gather(local["residual_summary"])
            args = list(operation.args)
            for index, name in operation.local_slots:
                args[index] = local[name]
            launch_triton(operation.kernel, operation.compiled, tuple(args), operation.grid, **operation.options)
        return out

    def __call__(self):
        if self.kernels is None:
            raise RuntimeError("vocabulary block verification requires preparation")
        partials, selected, residual, summary, finish = self.kernels
        if partials is not None:
            partials()
        selected()
        self.selected_gather(self.scratch["selected_summary"])
        residual()
        if summary is not None:
            summary()
        self.residual_gather(self.scratch["residual_summary"])
        finish()
        return self.output
