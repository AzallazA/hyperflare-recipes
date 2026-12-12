# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU regression tests for Qwen-3.8 packed verification across MTP and DFlash2."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import os
import subprocess
import sys

import pytest
import torch

from hyperflare_recipes.components.parallel_draft import (
    DraftProposalState,
    PreparedParallelDraftRound,
    _supports_compact_logits,
)
from hyperflare_recipes.components.speculation import (
    PreparedSpeculativeCommit,
    PreparedSpeculativeDistributions,
    SpeculativeAcceptance,
)
from hyperflare_recipes.recipes.qwen38.bootstrap import PreparationConfig
from hyperflare_recipes.recipes.qwen38.dflash import PreparedTarget, PreparedTargetState
from hyperflare_recipes.recipes.qwen38.recipe import QWEN4_35B_RECIPE, RECIPE
from hyperflare_recipes.recipes.qwen38.speculative_model import PreparedSpeculativeRound
from hyperflare_recipes.recipes.qwen38.staged import (
    _SpeculativeBeginStage,
    _SpeculativeTailStage,
    build_speculative_stages,
)


def _cpu_filter_probabilities(flat_scores, _top_k, _top_p, _s0, _s1, out, _ws):
    probs = torch.softmax(flat_scores.float(), dim=-1)
    out.copy_(probs)


def _dummy_requests(*, capacity: int = 4, vocab: int = 16, device: str = "cpu"):
    params = torch.zeros((capacity, 6), dtype=torch.float32, device=device)
    params[:, 0] = 0.8  # temperature
    params[:, 1] = 0.9  # top_p
    params[:, 3] = 1.15  # repetition penalty
    params[:, 4] = 0.1  # presence penalty
    params[:, 5] = 0.05  # frequency penalty
    return SimpleNamespace(
        capacity=capacity,
        vocab_size=vocab,
        vocab_ids=torch.arange(vocab, dtype=torch.int64, device=device),
        generation=torch.arange(1, capacity + 1, dtype=torch.int64, device=device),
        status=torch.ones((capacity,), dtype=torch.int32, device=device),
        error_code=torch.zeros((capacity,), dtype=torch.int32, device=device),
        pending_token=torch.arange(capacity, dtype=torch.int64, device=device),
        consumed_tokens=torch.full((capacity,), 10, dtype=torch.int64, device=device),
        generated_tokens=torch.zeros((capacity,), dtype=torch.int32, device=device),
        max_new_tokens=torch.full((capacity,), 64, dtype=torch.int32, device=device),
        eos_token_ids=torch.full((capacity, 1), -1, dtype=torch.int64, device=device),
        eos_count=torch.zeros((capacity,), dtype=torch.int32, device=device),
        ignore_eos=torch.zeros((capacity,), dtype=torch.int32, device=device),
        rng_counter=torch.zeros((capacity,), dtype=torch.int64, device=device),
        seed=torch.arange(capacity, dtype=torch.int64, device=device),
        histogram=torch.zeros((capacity, vocab), dtype=torch.int32, device=device),
        parameters=params,
        top_k=torch.full((capacity,), 8, dtype=torch.int32, device=device),
        grammar_mask=torch.full((capacity, (vocab + 31) // 32), -1, dtype=torch.int32, device=device),
        grammar_enabled=torch.zeros((capacity,), dtype=torch.int32, device=device),
        ple_history=None,
    )


def test_qwen38_recipes_default_to_packed_graph_budget_64_and_offload_clamping_stays_intact():
    from ignition.cli import parse_args
    from ignition.parameters import ParameterContext
    from hyperflare_recipes.recipes import recipes

    for recipe in (RECIPE, QWEN4_35B_RECIPE):
        assert recipe.speculation.packed_verification is True
        assert recipe.speculation.graph_budget == 64

    params = replace(
        QWEN4_35B_RECIPE.parameters,
        max_concurrency=8,
        speculation=replace(
            QWEN4_35B_RECIPE.speculation,
            draft_tokens=7,
            token_capacity=128,
            method="dflash2",
        ),
    )
    cfg = PreparationConfig(parameters=params, draft_snapshot=Path("/tmp/dflash"))
    c8_packed = sorted(p for b, w, p in cfg.speculative_round_shapes if b == 8 and w == 8)
    assert len(c8_packed) > 4
    assert c8_packed == sorted(set(c8_packed))
    assert c8_packed[0] >= 12 and c8_packed[-1] == 64
    assert 32 in c8_packed
    assert max(hi / lo for lo, hi in zip(c8_packed, c8_packed[1:], strict=False)) < 1.5

    ctx = ParameterContext(command="export", gpus=(), explicit_flags=frozenset())
    offload_root = replace(
        QWEN4_35B_RECIPE.parameters,
        tiered_moe_offload=replace(QWEN4_35B_RECIPE.parameters.tiered_moe_offload, enabled=True, offload_only=True),
    )
    clamped = offload_root.tiered_moe_offload.adjust_resolved(offload_root, ctx)
    assert clamped.speculation.graph_budget is None
    assert clamped.speculation.draft_tokens == offload_root.tiered_moe_offload.default_draft_tokens
    assert clamped.speculation.token_capacity == 8

    args_explicit = parse_args(
        ["export", "qwen3.8-flash", "--enable-offload", "--offload-only", "--speculative-graph-budget", "32"],
        recipes=recipes(),
    )
    assert args_explicit.speculative_graph_budget == 32


@pytest.mark.parametrize(
    ("batch", "width", "tokens", "limits", "chunk_width"),
    [
        (1, 5, 4, [4], 2),
        (4, 5, 9, [2, 5, 0, 1], 2),
        (4, 6, 12, [2, 6, 3, 0], None),
    ],
)
def test_compact_speculative_distributions_run_matches_dense_3d_across_odd_chunks_and_nan_scratch(
    batch, width, tokens, limits, chunk_width,
):
    torch.manual_seed(11 + batch * 100 + width)
    vocab = 16
    requests = _dummy_requests(capacity=4, vocab=vocab)
    requests.histogram[0, 3] = 2
    if batch > 1:
        requests.histogram[1, 5] = 1
        requests.grammar_enabled[1] = 1
        requests.grammar_mask[1, 0] = 0b1010101010101010

    slots = torch.arange(batch, dtype=torch.int32)
    generations = requests.generation[:batch].clone()
    live_rows = torch.tensor([batch], dtype=torch.int32)
    token_limits = torch.tensor(limits, dtype=torch.int32)
    candidates = torch.randint(0, vocab, (batch, width - 1), dtype=torch.int64)

    compact_logits = torch.randn((tokens, vocab), dtype=torch.bfloat16)
    cu = []
    pos = 0
    for lim in limits:
        cu.append(pos)
        pos = min(tokens, pos + max(lim, 0))
    cu_t = torch.tensor(cu, dtype=torch.int64)
    cols = torch.arange(width, dtype=torch.int64)
    sample_indices = (cu_t[:, None] + cols[None, :]).clamp(0, tokens - 1).reshape(-1)
    dense_logits = compact_logits[sample_indices].view(batch, width, vocab).contiguous()

    dense_dist = PreparedSpeculativeDistributions(
        dense_logits, requests, slots, generations, live_rows, candidates,
        token_limits=token_limits, chunk_width=chunk_width,
    )
    compact_dist = PreparedSpeculativeDistributions(
        compact_logits, requests, slots, generations, live_rows, candidates,
        token_limits=token_limits, chunk_width=chunk_width,
        sample_indices=sample_indices, batch=batch, width=width,
    )
    dense_dist._prepared = True
    compact_dist._prepared = True
    dense_dist.library_scratch = None
    compact_dist.library_scratch = None
    dense_dist.normalization = SimpleNamespace(run=lambda probs, _params, out, _valid: out.copy_(probs))
    compact_dist.normalization = SimpleNamespace(run=lambda probs, _params, out, _valid: out.copy_(probs))

    def _cpu_softmax(flat_scores, _top_k, _top_p, _s0, _s1, out, _ws):
        out.copy_(torch.softmax(flat_scores, dim=-1))

    d_scratch = {name: torch.empty(shape, dtype=dtype) for name, (shape, dtype) in dense_dist.layout.items()}
    c_scratch = {name: torch.empty(shape, dtype=dtype) for name, (shape, dtype) in compact_dist.layout.items()}
    # Prefill score and probability scratch with NaNs to verify every output entry is overwritten.
    for sc in (d_scratch, c_scratch):
        sc["scores"].fill_(float("nan"))
        sc["probabilities"].fill_(float("nan"))

    with patch("hyperflare_recipes.components.speculation.filter_probabilities_out", _cpu_softmax):
        d_probs = dense_dist.run(d_scratch, dense_logits)
        c_probs = compact_dist.run(c_scratch, compact_logits, sample_indices=sample_indices)

    assert torch.equal(c_probs, d_probs)
    assert torch.equal(c_scratch["valid"], d_scratch["valid"])
    assert not torch.isnan(c_probs).any()
    for row_idx, lim in enumerate(limits):
        for col_idx in range(width):
            if col_idx >= lim:
                assert not bool(c_scratch["valid"][row_idx, col_idx])
                assert c_probs[row_idx, col_idx, 0].item() == pytest.approx(1.0)


def test_compact_speculative_distributions_fail_closed_on_oob_indices_and_invalid_shapes():
    batch, width, tokens, vocab = 2, 4, 3, 16
    requests = _dummy_requests(capacity=4, vocab=vocab)
    slots = torch.tensor([0, 1], dtype=torch.int32)
    generations = requests.generation[:batch].clone()
    live_rows = torch.tensor([2], dtype=torch.int32)
    token_limits = torch.tensor([2, 2], dtype=torch.int32)
    candidates = torch.zeros((batch, width - 1), dtype=torch.int64)

    empty_logits = torch.empty((0, vocab), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="non-empty 2D"):
        PreparedSpeculativeDistributions(
            empty_logits, requests, slots, generations, live_rows, candidates,
            token_limits=token_limits, sample_indices=torch.zeros((batch * width,), dtype=torch.int64),
            batch=batch, width=width,
        )

    compact_logits = torch.randn((tokens, vocab), dtype=torch.bfloat16)
    # Row 0 col 1 has out-of-range index == tokens (3); row 1 col 0 has negative index (-1).
    oob_indices = torch.tensor([0, tokens, 0, 0, -1, 1, 0, 0], dtype=torch.int64)
    dist = PreparedSpeculativeDistributions(
        compact_logits, requests, slots, generations, live_rows, candidates,
        token_limits=token_limits, sample_indices=oob_indices, batch=batch, width=width,
    )
    scratch = {name: torch.empty(shape, dtype=dtype) for name, (shape, dtype) in dist.layout.items()}
    dist._prepare_scores(scratch, compact_logits, sample_indices=oob_indices)
    assert bool(scratch["valid"][0, 0]) is True
    assert bool(scratch["valid"][0, 1]) is False
    assert bool(scratch["valid"][1, 0]) is False
    assert bool(scratch["valid"][1, 1]) is True

    with pytest.raises(ValueError, match="sample_indices"):
        dist._prepare_scores(scratch, compact_logits, sample_indices=torch.zeros((batch * width - 1,), dtype=torch.int64))

    # Short or strided runtime token_limits overrides must be rejected before writing scratch.
    sentinel_scores = torch.full_like(scratch["scores"], -99.0)
    scratch["scores"].copy_(sentinel_scores)
    with pytest.raises(ValueError, match="token_limits"):
        dist._prepare_scores(
            scratch, compact_logits,
            sample_indices=oob_indices,
            token_limits=torch.tensor([2], dtype=torch.int32),
        )
    assert torch.equal(scratch["scores"], sentinel_scores)
    with pytest.raises(ValueError, match="token_limits"):
        dist._prepare_scores(
            scratch, compact_logits,
            sample_indices=oob_indices,
            token_limits=torch.tensor([2, 0, 2, 0], dtype=torch.int32)[::2],
        )
    assert torch.equal(scratch["scores"], sentinel_scores)

    # Full-tensor validation in run() must reject oversized sample_indices before chunk slicing or writing scratch.
    b1_dist = PreparedSpeculativeDistributions(
        compact_logits, requests, slots[:1], generations[:1], torch.tensor([1], dtype=torch.int32),
        torch.zeros((1, 4), dtype=torch.int64), token_limits=torch.tensor([3], dtype=torch.int32), chunk_width=2,
        sample_indices=torch.zeros((5,), dtype=torch.int64), batch=1, width=5,
    )
    b1_dist._prepared = True
    b1_dist.library_scratch = None
    b1_scratch = {name: torch.zeros(shape, dtype=dtype) for name, (shape, dtype) in b1_dist.layout.items()}
    with pytest.raises(ValueError, match="sample_indices"):
        b1_dist.run(b1_scratch, compact_logits, sample_indices=torch.zeros((6,), dtype=torch.int64))
    with pytest.raises(ValueError, match="on request device"):
        b1_dist.run(
            b1_scratch,
            torch.empty((tokens, vocab), dtype=torch.bfloat16, device="meta"),
            sample_indices=torch.empty((5,), dtype=torch.int64, device="meta"),
        )
    sentinel_b1 = torch.full_like(b1_scratch["scores"], -77.0)
    b1_scratch["scores"].copy_(sentinel_b1)
    with pytest.raises(ValueError, match="token_limits"):
        b1_dist.run(
            b1_scratch, compact_logits,
            sample_indices=torch.zeros((5,), dtype=torch.int64),
            token_limits=torch.tensor([1, 2], dtype=torch.int32),
        )
    assert torch.equal(b1_scratch["scores"], sentinel_b1)

    dist.functional(dynamic_inputs=True)
    with pytest.raises(ValueError, match="sample indices must match"):
        dist._prepare_scores(
            scratch, compact_logits, slots=slots, generations=generations,
            live_rows=live_rows, candidates=candidates, token_limits=token_limits,
        )


def test_replicated_compact_commit_validates_pre_mutation_releases_example_and_gathers_logprobs():
    batch, width, tokens, vocab = 2, 4, 5, 16
    requests = _dummy_requests(capacity=4, vocab=vocab)
    slots = torch.tensor([0, 1], dtype=torch.int32)
    generations = torch.tensor([1, 2], dtype=torch.int64)
    live_rows = torch.tensor([2], dtype=torch.int32)
    input_ids = torch.tensor([[0, 2, 3, 4], [1, 6, 7, 8]], dtype=torch.int64)
    acceptance = SpeculativeAcceptance.allocate(batch, width, torch.device("cpu"))
    acceptance.valid.fill_(True)
    acceptance.offered_drafts.fill_(width - 1)
    acceptance.accepted_drafts.copy_(torch.tensor([1, 2], dtype=torch.int32))
    acceptance.proposed_count.copy_(torch.tensor([2, 3], dtype=torch.int32))
    acceptance.token_ids[:, 0] = torch.tensor([2, 6])
    acceptance.token_ids[:, 1] = torch.tensor([9, 7])
    acceptance.token_ids[:, 2] = torch.tensor([0, 13])

    from ignition.components.completion import CompletionOutputs

    completion = CompletionOutputs.allocate((2, requests.capacity, 16 + width), device=torch.device("cpu"))
    frame = torch.zeros((1,), dtype=torch.int32)
    seq = torch.zeros((1,), dtype=torch.int64)
    compact_logits = torch.randn((tokens, vocab), dtype=torch.bfloat16)
    sample_indices = torch.tensor([0, 1, 1, 1, 2, 3, 4, 4], dtype=torch.int64)

    seen_logprobs = []
    released = []

    class _FakeLogprobs:
        def __init__(self, logits, *_args):
            self.init_shape = tuple(logits.shape)

        def prepare(self):
            pass

        def release_logits(self):
            released.append(True)

        def functional(self, **_kw):
            return self

        def run(self, logits, **_kw):
            seen_logprobs.append(logits.clone())

    with patch("hyperflare_recipes.components.speculation.PreparedLogprobs", _FakeLogprobs):
        with pytest.raises(ValueError, match="on request device"):
            PreparedSpeculativeCommit(
                requests, acceptance, input_ids, slots, generations, live_rows,
                completion, frame, seq,
                logits=torch.empty((tokens, vocab), dtype=torch.bfloat16, device="meta"),
                compact_logits=True, verification_width=width,
            )
        commit = PreparedSpeculativeCommit(
            requests, acceptance, input_ids, slots, generations, live_rows,
            completion, frame, seq, logits=compact_logits, compact_logits=True,
            verification_width=width,
        )
    assert commit.logprobs.init_shape == (batch, width, vocab)
    commit.prepare()
    assert released == [True]

    # Missing runtime logits or sample_indices must fail before mutating request/completion state.
    consumed_before = requests.consumed_tokens.clone()
    generated_before = requests.generated_tokens.clone()
    records_before = completion.records.clone()
    with pytest.raises(ValueError, match="requires runtime logits and sample_indices"):
        commit(None, sample_indices=sample_indices)
    from ignition.components.logprobs import PreparedLogprobs as RealPreparedLogprobs

    assert callable(getattr(RealPreparedLogprobs, "release_logits", None))

    with pytest.raises(ValueError, match="requires runtime logits and sample_indices"):
        commit(compact_logits)
    with pytest.raises(ValueError, match="on request device"):
        commit(
            torch.empty((tokens, vocab), dtype=torch.bfloat16, device="meta"),
            sample_indices=torch.empty((batch * width,), dtype=torch.int64, device="meta"),
        )
    assert torch.equal(requests.consumed_tokens, consumed_before)
    assert torch.equal(requests.generated_tokens, generated_before)
    assert torch.equal(completion.records, records_before)

    # Eager call with logprobs not requested does not invoke PreparedLogprobs.run.
    commit(compact_logits, sample_indices=sample_indices)
    assert seen_logprobs == []

    # Eager call with logprobs requested gathers compact_logits[sample_indices] into [B, W, V].
    completion.requested[0] = 1
    requests.consumed_tokens.copy_(consumed_before)
    requests.generated_tokens.copy_(generated_before)
    requests.pending_token.copy_(torch.tensor([0, 1, 2, 3], dtype=torch.int64))
    commit(compact_logits, sample_indices=sample_indices)
    assert len(seen_logprobs) == 1
    expected = compact_logits[sample_indices].view(batch, width, vocab)
    assert torch.equal(seen_logprobs[0], expected)


def test_requested_logit_row_gather_gates_rows_and_matches_dense_gather():
    """The gated gather copies only requested rows; runs under Triton's CPU interpreter."""
    result = subprocess.run([sys.executable, str(Path(__file__).resolve())],
        env=dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES=""),
        text=True, capture_output=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr


def test_compact_logprob_gather_falls_back_to_dense_gather_for_strided_operands():
    """Strided slots or requested flags route the compact gather to the dense torch path."""
    from hyperflare_recipes.components.speculation import _compact_gather_operands_supported

    batch, width, tokens, vocab = 2, 4, 5, 16
    logits = torch.randn((tokens, vocab), dtype=torch.bfloat16)
    indices = torch.arange(batch * width, dtype=torch.int64)
    slots = torch.tensor([0, 1], dtype=torch.int32)
    requested = torch.zeros((4,), dtype=torch.int32)
    assert _compact_gather_operands_supported(logits, indices, slots, requested)
    for strided in (torch.tensor([0, 1, 0, 1], dtype=torch.int32)[::2],
                    torch.zeros((8,), dtype=torch.int32)[::2]):
        assert not _compact_gather_operands_supported(logits, indices, slots, strided)
        assert not _compact_gather_operands_supported(logits, indices, strided, requested)

    # The fallback reproduces the old advanced-indexing gather for strided operands.
    compact_logits = torch.randn((tokens, vocab), dtype=torch.bfloat16)
    sample_indices = torch.tensor([0, 1, 1, 1, 2, 3, 4, 4], dtype=torch.int64)
    seen = []
    commit = object.__new__(PreparedSpeculativeCommit)
    commit._replicated_compact_logits, commit._batch, commit._width = True, batch, width
    commit.requested = torch.zeros((8,), dtype=torch.int32)[::2]
    commit.logprobs = SimpleNamespace(run=lambda value, **_kw: seen.append(value.clone()))
    commit._publish_logprobs(
        compact_logits, slots=torch.tensor([0, 1, 0, 1], dtype=torch.int32)[::2],
        generations=torch.tensor([1, 2], dtype=torch.int64),
        live_rows=torch.tensor([2], dtype=torch.int32), sample_indices=sample_indices)
    expected = compact_logits[sample_indices.clamp(0, tokens - 1)].view(batch, width, vocab)
    assert len(seen) == 1 and torch.equal(seen[0], expected)


def test_qwen38_dflash_compact_logits_capability_and_target_state():
    assert _supports_compact_logits(PreparedTarget) is True
    assert not hasattr(PreparedTarget, "supports_replicated_compact_logits")
    assert not hasattr(PreparedTarget, "supports_vocabulary_parallel_compact_logits")

    def _no_compact_decoder(*, mode="verify"):
        return None

    assert _supports_compact_logits(_no_compact_decoder) is False

    tokens, b, w, hidden_size = 4, 2, 4, 16
    owner = SimpleNamespace(
        inputs=SimpleNamespace(
            row_slot_ids=torch.tensor([0, 1], dtype=torch.int32),
            row_generations=torch.tensor([1, 2], dtype=torch.int64),
            live_rows=torch.tensor([2], dtype=torch.int32),
        ),
        requests=_dummy_requests(capacity=4, vocab=16),
        pool=SimpleNamespace(reserved_region=lambda _n: torch.zeros((4, 1), dtype=torch.int64)),
        context=128,
        target_weights=SimpleNamespace(geometry=SimpleNamespace(hidden_size=hidden_size)),
        previous_accepted=torch.ones((4,), dtype=torch.int32),
    )
    metadata = SimpleNamespace(
        token_ids=torch.zeros((tokens,), dtype=torch.int64),
        starts=torch.zeros((b,), dtype=torch.int64),
        lengths=torch.tensor([2, 2], dtype=torch.int32),
        query_start_loc=torch.tensor([0, 2, 4], dtype=torch.int32),
        max_query_tokens=w,
        sample_indices=torch.tensor([0, 1, 1, 1, 2, 3, 3, 3], dtype=torch.int64),
    )

    class _FakeTokenState:
        def __init__(self, *_a, **_kw):
            self.history = torch.zeros((b, 2), dtype=torch.int64)

        def prepare(self):
            pass

    with patch("hyperflare_recipes.recipes.qwen38.dflash.PreparedTokenState", _FakeTokenState):
        compact_state = PreparedTargetState(owner, metadata, compact_logits=True)
        expanded_state = PreparedTargetState(owner, metadata, compact_logits=False)

    hidden = torch.randn((tokens, hidden_size), dtype=torch.bfloat16)
    compact_state.prepare_hidden(hidden, torch.empty((tokens, hidden_size), dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="logical verification rows"):
        compact_state.prepare_hidden(hidden, torch.empty((b * w, hidden_size), dtype=torch.bfloat16))
    out_compact = compact_state.finish_runtime(SimpleNamespace(metadata=metadata), hidden, None)
    assert out_compact.shape == (tokens, hidden_size)
    assert torch.equal(out_compact, hidden)

    expanded_state.prepare_hidden(hidden, torch.empty((b * w, hidden_size), dtype=torch.bfloat16))
    out_expanded = expanded_state.finish_runtime(SimpleNamespace(metadata=metadata), hidden, None)
    assert out_expanded.shape == (b * w, hidden_size)
    assert torch.equal(out_expanded, hidden[metadata.sample_indices])


def test_parallel_draft_replicated_compact_prepare_and_verify():
    vocab, hidden_size = 16, 8
    b, w, tokens = 2, 8, 4
    requests = _dummy_requests(capacity=4, vocab=vocab)
    inputs = SimpleNamespace(
        row_slot_ids=torch.tensor([0, 1, 2, 3], dtype=torch.int32),
        row_generations=requests.generation.clone(),
        live_rows=torch.tensor([2], dtype=torch.int32),
        query_lengths=torch.tensor([2, 2, 0, 0], dtype=torch.int32),
        page_tables=torch.zeros((4, 4), dtype=torch.int32),
        request_state_rows=torch.arange(4, dtype=torch.int32)[:, None].expand(4, 8).contiguous(),
    )
    decoder_calls = []

    class _FakeDecoder:
        def __init__(self, compact_logits: bool, rows: int):
            self.compact_logits = compact_logits
            self.auxiliary = None
            self.scratch = SimpleNamespace(logits=torch.zeros((rows, vocab), dtype=torch.bfloat16))
            self.committed = []

        def release_outputs(self):
            pass

        def __call__(self, metadata):
            h = torch.arange(tokens * hidden_size, dtype=torch.bfloat16).view(tokens, hidden_size)
            lg = torch.randn((tokens, vocab), dtype=torch.bfloat16)
            return h, lg, None, None

        def commit(self, counts, records, metadata):
            self.committed.append(counts.tolist())

    def fake_decoder(_weights, _tables, _scratch, metadata, _pool, *, compact_logits=False, **_kw):
        decoder_calls.append(compact_logits)
        rows = metadata.token_ids.numel() if compact_logits else metadata.sample_indices.numel()
        return _FakeDecoder(compact_logits, rows)


    def fake_draft(*_a, **_kw):
        return SimpleNamespace(
            logit_shape=(b * w, vocab),
            logit_dtype=torch.bfloat16,
            logit_pre_sliced=False,
            selector=None,
            recurrent=None,
            release_outputs=lambda: None,
        )

    last_hidden = torch.zeros((4, hidden_size), dtype=torch.bfloat16)
    owner = SimpleNamespace(
        vocabulary_parallel_sampling=False,
        pool=SimpleNamespace(backing=torch.empty(0), last_hidden=last_hidden),
        inputs=inputs,
        requests=requests,
        weights=SimpleNamespace(
            shard=SimpleNamespace(world_size=1),
            config=SimpleNamespace(
                text={"hidden_size": hidden_size},
                draft=SimpleNamespace(noise_token=0),
            ),
            draft=SimpleNamespace(),
        ),
        tables=None,
        scratch=SimpleNamespace(rows=lambda t, s: SimpleNamespace(tokens=t, sample_rows=s)),
        draft_scratch=SimpleNamespace(rows=lambda t, s: SimpleNamespace(tokens=t, sample_rows=s)),
        collectives=dict(runtime=None, vocabulary_runtime=None, coordinator=None),
        session=None,
        workspace=None,
        page_tokens=64,
        block_size=w,
        logit_offset=0,
        markov_runtime=None,
        rng=None,
        completion=None,
        frame=torch.zeros((1,), dtype=torch.int32),
        sequence=torch.zeros((1,), dtype=torch.int64),
        study_width=w,
        forwards=SimpleNamespace(
            decoder=fake_decoder,
            context=lambda *_a, **_kw: None,
            draft=fake_draft,
            markov=None,
        ),
    )

    with (
        patch("hyperflare_recipes.components.parallel_draft.prepare_batch", return_value=SimpleNamespace(
            validation_input=torch.zeros((1, 8), dtype=torch.bfloat16),
            validation_sum=torch.zeros((1, 8), dtype=torch.bfloat16),
            functional=lambda: None,
        )),
        patch("hyperflare_recipes.components.parallel_draft.PreparedAllReduce",
              return_value=SimpleNamespace(functional=lambda **_kw: None)),
    ):
        rd = PreparedParallelDraftRound(owner, b, w, "spec2x8p4", target_token_capacity=tokens)

    assert decoder_calls == [True]
    assert rd.use_compact_target_logits is True

    created_proposals = []
    created_targets = []
    verify_target_calls = []
    verify_commit_calls = []

    class _FakeDist:
        layout = {
            "probabilities": ((b, w, vocab), torch.float32),
            "valid": ((b, w), torch.bool),
        }

        def __init__(self, logits, *args, **kwargs):
            created_targets.append((tuple(logits.shape), kwargs.get("sample_indices") is not None,
                                    kwargs.get("batch"), kwargs.get("width")))
            self.probabilities = torch.zeros((b, w, vocab), dtype=torch.float32)
            self.valid = torch.ones((b, w), dtype=torch.bool)

        def prepare(self):
            pass

        def functional(self, **_kw):
            return self

        def run(self, scratch, logits, *, sample_indices=None, **_kw):
            verify_target_calls.append((tuple(logits.shape), None if sample_indices is None else tuple(sample_indices.shape)))
            scratch["valid"].fill_(True)
            scratch["probabilities"].fill_(1.0 / vocab)
            return scratch["probabilities"]

    class _FakeProposal:
        def __init__(self, *args, **kwargs):
            created_proposals.append(kwargs["prefix_offset"])

        def bind_logits(self, *_a):
            pass

        def prepare(self):
            pass

        def functional(self, **_kw):
            return self

    class _FakeVerify:
        layout = {}

        def __init__(self, *_a, **_kw):
            self.output = SpeculativeAcceptance.allocate(b, w, torch.device("cpu"))

        def prepare(self):
            pass

        def functional(self, **_kw):
            return self

        def run(self, *_a, **_kw):
            acc = SpeculativeAcceptance.allocate(b, w, torch.device("cpu"))
            acc.valid.fill_(True)
            return acc

    class _FakeCommit:
        logprobs = None

        def __init__(self, *_a, **_kw):
            pass

        def prepare(self):
            pass

        def functional(self, **_kw):
            return self

        def __call__(self, logits, *, sample_indices=None, **_kw):
            verify_commit_calls.append((tuple(logits.shape), None if sample_indices is None else tuple(sample_indices.shape)))
            return SimpleNamespace(emitted_count=torch.tensor([2, 1], dtype=torch.int32))

    with (
        patch("hyperflare_recipes.components.parallel_draft.PreparedSpeculativeDistributions", _FakeDist),
        patch("hyperflare_recipes.components.parallel_draft.PreparedDraftDistribution", _FakeProposal),
        patch("hyperflare_recipes.components.parallel_draft.PreparedStochasticVerification", _FakeVerify),
        patch("hyperflare_recipes.components.parallel_draft.prepare_sampling_broadcasts"),
        patch("hyperflare_recipes.components.speculation.PreparedSpeculativeStateCommit", _FakeCommit),
    ):
        rd.prepare()

    assert created_targets == [((tokens, vocab), True, b, w)]
    # Proposal samplers are bounded to min(w - 1, tokens - 1) = 3.
    assert created_proposals == [0, 1, 2]

    # Exercise verify() end-to-end on the replicated compact path.
    proposal = DraftProposalState(
        before=torch.tensor([10, 10], dtype=torch.int64),
        active=torch.tensor([True, True]),
        candidates=torch.zeros((b, w), dtype=torch.int64),
        drafts=torch.zeros((b, w - 1), dtype=torch.int64),
        valid=torch.ones((b, w - 1), dtype=torch.bool),
        base_offset=torch.zeros((b,), dtype=torch.int64),
        metadata=None,
    )
    fake_meta = SimpleNamespace(
        token_ids=torch.zeros((tokens,), dtype=torch.int64),
        sample_indices=torch.tensor([0, 1, 1, 1, 1, 1, 1, 1, 2, 3, 3, 3, 3, 3, 3, 3], dtype=torch.int64),
        lengths=torch.tensor([2, 2], dtype=torch.int32),
        state_rows=torch.tensor([0, 1], dtype=torch.int32),
    )
    with (
        patch("hyperflare_recipes.components.parallel_draft.Metadata.pack", return_value=fake_meta),
        patch("hyperflare_recipes.components.sm103_inkling2_seams_kernel.loaded_if_ready", return_value=None),
    ):
        rd.verify(probabilities=torch.full((b, w - 1, vocab), 1.0 / vocab), proposal=proposal)

    assert verify_target_calls == [((tokens, vocab), (b * w,))]
    assert verify_commit_calls == [((tokens, vocab), (b * w,))]
    # Row 0 emitted 2 tokens -> packed row 1; row 1 emitted 1 token -> packed row 2.
    expected_hidden = torch.arange(tokens * hidden_size, dtype=torch.bfloat16).view(tokens, hidden_size)
    assert torch.equal(last_hidden[0], expected_hidden[1])
    assert torch.equal(last_hidden[1], expected_hidden[2])

    # Rejected row (counts == 0) with out-of-range sample_indices[row, 0] == tokens must not OOB-index hidden
    # and must leave the rejected slot's saved hidden state untouched.
    sentinel_slot0 = torch.full((hidden_size,), 77.0, dtype=torch.bfloat16)
    last_hidden[0].copy_(sentinel_slot0)
    last_hidden[1].zero_()

    class _RejectFirstCommit(_FakeCommit):
        def __call__(self, logits, *, sample_indices=None, **_kw):
            return SimpleNamespace(emitted_count=torch.tensor([0, 1], dtype=torch.int32))

    rd.operations = (rd.operations[0], rd.operations[1], rd.operations[2], _RejectFirstCommit())
    oob_rejected_meta = SimpleNamespace(
        token_ids=torch.zeros((tokens,), dtype=torch.int64),
        sample_indices=torch.tensor([tokens, tokens, 0, 0, 0, 0, 0, 0, 2, 3, 3, 3, 3, 3, 3, 3], dtype=torch.int64),
        lengths=torch.tensor([0, 2], dtype=torch.int32),
        state_rows=torch.tensor([0, 1], dtype=torch.int32),
    )
    with (
        patch("hyperflare_recipes.components.parallel_draft.Metadata.pack", return_value=oob_rejected_meta),
        patch("hyperflare_recipes.components.sm103_inkling2_seams_kernel.loaded_if_ready", return_value=None),
    ):
        rd.verify(probabilities=torch.full((b, w - 1, vocab), 1.0 / vocab), proposal=proposal)

    assert torch.equal(last_hidden[0], sentinel_slot0)
    assert torch.equal(last_hidden[1], expected_hidden[2])


def test_qwen38_mtp_constructor_derives_effective_width_and_validates_bounds():
    vocab, residual_width = 16, 32
    requests = _dummy_requests(capacity=4, vocab=vocab)
    inputs = SimpleNamespace(
        row_slot_ids=torch.arange(4, dtype=torch.int32),
        row_generations=requests.generation.clone(),
        live_rows=torch.tensor([1], dtype=torch.int32),
        query_lengths=torch.tensor([2, 0, 0, 0], dtype=torch.int32),
        page_tables=torch.zeros((4, 4), dtype=torch.int32),
    )
    owner = SimpleNamespace(
        verification_width=6,
        pool=SimpleNamespace(backing=torch.empty(0)),
        inputs=inputs,
        requests=requests,
        candidates=torch.zeros((4, 8), dtype=torch.int64),
        previous_accepted=torch.ones((4,), dtype=torch.int32),
        scratch=SimpleNamespace(rows=lambda t, s: SimpleNamespace(tokens=t, sample_rows=s)),
        verification_residual=torch.zeros((16, residual_width), dtype=torch.bfloat16),
        weights=SimpleNamespace(shard=SimpleNamespace(world_size=1)),
        cache=None,
        rotary=None,
        table=None,
        workspaces=None,
        completion=None,
        frame=None,
        sequence=None,
        session=None,
        max_cache_pages=4,
        gdn_records=None,
        collectives={},
        decoders=[],
        residual_width=residual_width,
        raw_backup=None,
        draft_metadata=lambda t, b: SimpleNamespace(tokens=t, batch=b),
        mtp=lambda meta, name, **_kw: SimpleNamespace(meta=meta, name=name),
    )

    with patch("hyperflare_recipes.recipes.qwen38.speculative_model.PreparedVerificationState",
               return_value=SimpleNamespace()):
        rd_1x6p2 = PreparedSpeculativeRound(
            owner, 1, 6, "spec1x6p2", decoder_factory=lambda *_a, **_kw: SimpleNamespace(),
            target_token_capacity=2,
        )
        assert rd_1x6p2.effective_width == 2
        assert rd_1x6p2.use_compact_logits is False
        assert rd_1x6p2.drafts.shape == (1, 1)

        rd_2x6p4 = PreparedSpeculativeRound(
            owner, 2, 6, "spec2x6p4", decoder_factory=lambda *_a, **_kw: SimpleNamespace(),
            target_token_capacity=4,
        )
        assert rd_2x6p4.effective_width == 4
        assert rd_2x6p4.use_compact_logits is True
        assert rd_2x6p4.drafts.shape == (2, 3)

        with pytest.raises(ValueError, match="packed verification capacity"):
            PreparedSpeculativeRound(
                owner, 2, 6, "bad", decoder_factory=lambda *_a, **_kw: SimpleNamespace(),
                target_token_capacity=1,
            )
        with pytest.raises(ValueError, match="packed verification capacity"):
            PreparedSpeculativeRound(
                owner, 2, 6, "bad_hi", decoder_factory=lambda *_a, **_kw: SimpleNamespace(),
                target_token_capacity=13,
            )


@pytest.mark.parametrize(
    ("batch", "width", "tokens", "limits", "expected_ew", "expected_compact", "expected_active_by_step"),
    [
        # 1x6p2: effective_width=2 -> 1 draft step, zero-copy view (use_compact=False).
        (1, 6, 2, [2], 2, False, [[1]]),
        # 1x6p2 with limit=1 (0 drafts): step 0 has draft_active=0.
        (1, 6, 2, [1], 2, False, [[0]]),
        # 2x6p4 with ragged limits=[1, 3]: effective_width=4 -> 3 draft steps, step 2 has draft_active=[0, 0].
        (2, 6, 4, [1, 3], 4, True, [[0, 1], [0, 1], [0, 0]]),
        # 2x6p12 with batch > 1 uses compact logits for ragged cumsum offsets.
        (2, 6, 12, [2, 6], 6, True, [[1, 1], [0, 1], [0, 1], [0, 1], [0, 1]]),
    ],
)
def test_qwen38_mtp_packed_round_and_staged_cap_drafts_and_fix_active_off_by_one(
    batch, width, tokens, limits, expected_ew, expected_compact, expected_active_by_step,
):
    vocab, hidden_size, residual_width = 16, 8, 32
    requests = _dummy_requests(capacity=4, vocab=vocab)
    inputs = SimpleNamespace(
        token_ids=torch.zeros((tokens,), dtype=torch.int64),
        row_slot_ids=torch.arange(4, dtype=torch.int32),
        row_generations=requests.generation.clone(),
        live_rows=torch.tensor([batch], dtype=torch.int32),
        query_lengths=torch.tensor(limits + [0] * (4 - batch), dtype=torch.int32),
        page_tables=torch.zeros((4, 4), dtype=torch.int32),
        request_state_rows=torch.arange(4, dtype=torch.int32)[:, None].expand(4, 8).contiguous(),
    )
    target_res = torch.zeros((4, residual_width), dtype=torch.bfloat16)
    target_rope = torch.zeros((4, 3), dtype=torch.int64)
    pool = SimpleNamespace(
        backing=torch.empty(0),
        rope_delta=torch.zeros((4,), dtype=torch.int64),
        region=lambda name: target_res if name == "target_residual" else target_rope,
    )
    mtp_cache = SimpleNamespace(
        raw_k=torch.zeros((2, 2)),
        raw_v=torch.zeros((2, 2)),
        raw_k_scale=torch.zeros((2,)),
        raw_v_scale=torch.zeros((2,)),
        raw_lengths=torch.zeros((2,), dtype=torch.int32),
        raw_positions=torch.zeros((2,), dtype=torch.int64),
        raw_slot_mapping=torch.zeros((2,), dtype=torch.int64),
    )

    owner = SimpleNamespace(
        inputs=inputs,
        requests=requests,
        pool=pool,
        cache={48: mtp_cache},
        mtp_layer_idx=48,
        residual_width=residual_width,
        draft_tables=torch.zeros((4, 4), dtype=torch.int32),
        draft_rng_generation=torch.zeros((4,), dtype=torch.int64),
        draft_rng_offset=torch.zeros((4,), dtype=torch.int64),
    )

    draft_active_calls = []

    class _FakeDraftMeta:
        def set(self, slots, active_long, *_rest, **_kw):
            draft_active_calls.append(active_long.tolist())
            return SimpleNamespace(
                token_ids=torch.zeros((batch,), dtype=torch.int64),
                hidden=torch.zeros((batch, residual_width), dtype=torch.bfloat16),
                qsa=None,
                output_indices=torch.arange(batch, dtype=torch.int64),
            )

    class _FakeDraft:
        def __call__(self, *_a):
            return SimpleNamespace(
                residual=torch.zeros((batch, residual_width), dtype=torch.bfloat16),
                logits=torch.zeros((batch, vocab), dtype=torch.bfloat16),
            )

    class _FakeProposal:
        layout = {"valid": ((batch, 1), torch.bool)}

        def run(self, scratch, _logits, *, sampled, **_kw):
            scratch["valid"].fill_(True)
            sampled.fill_(3)
            return torch.full((batch, 1, vocab), 1.0 / vocab, dtype=torch.float32)

    cu = [0]
    for lim in limits:
        cu.append(min(tokens, cu[-1] + lim))
    cu_t = torch.tensor(cu, dtype=torch.int32)

    class _FakeState:
        def begin_runtime(self, candidates, _inputs):
            return SimpleNamespace(
                gdn=SimpleNamespace(query_start_loc=cu_t),
                ple=SimpleNamespace(
                    token_ids=torch.arange(tokens, dtype=torch.int64),
                    committed_history=torch.zeros((batch, 2), dtype=torch.int64),
                ),
                qsa=SimpleNamespace(rope_positions=torch.zeros((tokens, 3), dtype=torch.int64)),
                values={
                    "pending_tokens": torch.zeros((batch,), dtype=torch.int64),
                    "positions": torch.zeros((batch,), dtype=torch.int64),
                    "active": torch.ones((batch,), dtype=torch.int32),
                },
            )

        def commit_runtime(self, *_a):
            pass

    target_calls = []
    commit_calls = []
    absorb_caps = []

    class _FakeTarget:
        layout = {"valid": ((batch, expected_ew), torch.bool)}

        def run(self, scratch, logits, *, sample_indices=None, **_kw):
            target_calls.append((tuple(logits.shape), sample_indices is not None))
            scratch["valid"].fill_(True)
            return torch.full((batch, expected_ew, vocab), 1.0 / vocab, dtype=torch.float32)

    class _FakeVerify:
        def run(self, *_a, **_kw):
            acc = SpeculativeAcceptance.allocate(batch, expected_ew, torch.device("cpu"))
            acc.valid.fill_(True)
            return acc

    def _fake_commit(logits, *, sample_indices=None, **_kw):
        commit_calls.append((tuple(logits.shape), sample_indices is not None))
        return SimpleNamespace(emitted_count=torch.ones((batch,), dtype=torch.int32))

    class _FakeAbsorbMeta:
        def set(self, *_a, capacity, **_kw):
            absorb_caps.append(capacity)
            return SimpleNamespace(token_ids=None, hidden=None, qsa=None, output_indices=None)

    rd = PreparedSpeculativeRound.__new__(PreparedSpeculativeRound)
    rd.owner = owner
    rd.batch = batch
    rd.width = width
    rd.target_token_capacity = tokens
    rd.effective_width = min(width, tokens)
    rd.use_compact_logits = batch > 1
    rd.name = f"spec{batch}x{width}p{tokens}"
    rd.state = _FakeState()
    rd.draft_metadata = _FakeDraftMeta()
    rd.draft = _FakeDraft()
    rd.absorb_metadata = _FakeAbsorbMeta()
    rd.absorb = lambda *_a: None
    rd.gdn_commit = None
    rd.decoder = lambda _rt: (
        torch.zeros((tokens, hidden_size), dtype=torch.bfloat16),
        torch.zeros((tokens, vocab), dtype=torch.bfloat16),
        SimpleNamespace(residual=torch.zeros((tokens, residual_width), dtype=torch.bfloat16)),
        None,
    )
    proposals = tuple(_FakeProposal() for _ in range(rd.effective_width - 1))
    rd.operations = (_FakeTarget(), proposals, _FakeVerify(), _fake_commit)

    assert rd.effective_width == expected_ew
    assert rd.use_compact_logits is expected_compact

    with patch("hyperflare_recipes.recipes.qwen38.speculative_model.DRAFT_RAW_FIELDS", ("raw_k",)):
        rd.run()

    assert draft_active_calls == expected_active_by_step
    assert owner.draft_rng_offset[:batch].tolist() == [4 * (expected_ew - 1)] * batch
    expected_logits_shape = (tokens, vocab) if expected_compact else (batch, expected_ew, vocab)
    assert target_calls == [(expected_logits_shape, expected_compact)]
    assert commit_calls == [(expected_logits_shape, expected_compact)]
    assert absorb_caps == [expected_ew]

    # Exercise _SpeculativeBeginStage and _SpeculativeTailStage directly on CPU.
    draft_active_calls.clear()
    target_calls.clear()
    commit_calls.clear()
    absorb_caps.clear()
    owner.draft_rng_offset.zero_()
    owner.draft_rng_generation.zero_()
    rd.decoder = SimpleNamespace(
        record_layout=None,
        tokens=tokens,
        state=SimpleNamespace(finish_runtime=lambda _rt, h, _res: h),
        sample=True,
        _single_row_final_mixer=False,
        final_mixer=SimpleNamespace(mix_runtime=lambda res, _norm: (torch.zeros((tokens, hidden_size), dtype=torch.bfloat16), None)),
        lm_head=lambda sample: torch.zeros((sample.shape[0], vocab), dtype=torch.bfloat16),
        layers=[(None, None, SimpleNamespace(has_combine_mix_mlp=False, has_combine_mix=False), None)],
        reductions=None,
        _tiered_moe=None,
    )
    with patch("hyperflare_recipes.recipes.qwen38.staged.DRAFT_RAW_FIELDS", ("raw_k",)):
        begin_stage = _SpeculativeBeginStage(rd)
        tail_stage = _SpeculativeTailStage(rd, enter_kind="res", incoming_pred=False, has_gdn_records=False)
        assert begin_stage.effective_width == expected_ew
        assert tail_stage.effective_width == expected_ew
        assert tail_stage.use_compact_logits is expected_compact
        with (
            patch("hyperflare_recipes.recipes.qwen38.staged._flatten_gdn", return_value=((), ())),
            patch("hyperflare_recipes.recipes.qwen38.staged._flatten_qsa", return_value=()),
        ):
            out = begin_stage()
        assert draft_active_calls == expected_active_by_step
        assert owner.draft_rng_offset[:batch].tolist() == [4 * (expected_ew - 1)] * batch
        assert any(isinstance(t, torch.Tensor) and tuple(t.shape) == (batch, expected_ew - 1, vocab) for t in out)

        # Construct tail_stage inputs and execute _SpeculativeTailStage.__call__.
        gdn_shared = (cu_t, torch.tensor([batch], dtype=torch.int32), torch.tensor([tokens], dtype=torch.int32))
        gdn_only = tuple(torch.zeros((batch,), dtype=torch.int32) for _ in range(8))
        qsa_t = tuple(torch.zeros((tokens, 3), dtype=torch.int64) for _ in range(8))
        token_ids = torch.arange(tokens, dtype=torch.int64)
        tail_meta = (
            torch.zeros((batch,), dtype=torch.int64),
            torch.zeros((batch,), dtype=torch.int64),
            torch.ones((batch,), dtype=torch.int32),
        )
        before = torch.full((batch,), 10, dtype=torch.int64)
        previous = torch.zeros((batch, residual_width), dtype=torch.bfloat16)
        previous_rope = torch.zeros((batch, 3), dtype=torch.int64)
        drafts = torch.zeros((batch, expected_ew - 1), dtype=torch.int64)
        draft_valid = torch.ones((batch, expected_ew - 1), dtype=torch.bool)
        draft_probs = torch.full((batch, expected_ew - 1, vocab), 1.0 / vocab, dtype=torch.float32)
        candidates = torch.zeros((batch, 8), dtype=torch.int64)
        raw_backup = (mtp_cache.raw_k.clone(),)
        spec_tail = (before, previous, previous_rope, drafts, draft_valid, draft_probs, candidates, *raw_backup)
        carry = (torch.zeros((tokens, residual_width), dtype=torch.bfloat16),)
        fake_runtime = SimpleNamespace(
            gdn=SimpleNamespace(query_start_loc=cu_t),
            ple=SimpleNamespace(token_ids=token_ids),
            qsa=SimpleNamespace(rope_positions=torch.zeros((tokens, 3), dtype=torch.int64)),
        )
        with (
            patch("hyperflare_recipes.recipes.qwen38.staged._rebuild_runtime", return_value=fake_runtime),
            patch("hyperflare_recipes.recipes.qwen38.staged._run_layer_body", return_value=(carry, None)),
        ):
            tail_stage(*gdn_shared, *gdn_only, *qsa_t, token_ids, *tail_meta, *spec_tail, *carry)

    assert target_calls == [(expected_logits_shape, expected_compact)]
    assert commit_calls == [(expected_logits_shape, expected_compact)]
    assert absorb_caps == [expected_ew]


def test_target_scores_kernel_exposes_token_limits_packed_rows_and_sample_indices():
    from hyperflare_recipes.components.speculation import _target_scores_kernel

    params = set(_target_scores_kernel.arg_names)
    for name in ("TokenLimits", "SampleIndices", "packed_rows", "HAS_TOKEN_LIMITS", "HAS_SAMPLE_INDICES", "COL_OFFSET"):
        assert name in params


def test_build_speculative_stages_sizes_draft_specs_to_effective_width():
    b, w, tokens, vocab, residual_width = 1, 6, 2, 16, 32
    requests = _dummy_requests(capacity=4, vocab=vocab)
    inputs = SimpleNamespace(
        token_ids=torch.zeros((tokens,), dtype=torch.int64),
        row_slot_ids=torch.arange(4, dtype=torch.int32),
        row_generations=requests.generation.clone(),
        live_rows=torch.tensor([b], dtype=torch.int32),
        query_lengths=torch.tensor([2, 0, 0, 0], dtype=torch.int32),
        page_tables=torch.zeros((4, 4), dtype=torch.int32),
        request_state_rows=torch.zeros((4, 8), dtype=torch.int32),
    )
    pool = SimpleNamespace(
        backing=torch.empty(0),
        rope_delta=torch.zeros((4,), dtype=torch.int64),
        region=lambda _n: torch.zeros((4, residual_width), dtype=torch.bfloat16),
    )
    mtp_cache = SimpleNamespace(raw_k=torch.zeros((2, 2)))
    owner = SimpleNamespace(
        inputs=inputs, requests=requests, pool=pool, cache={48: mtp_cache},
        mtp_layer_idx=48, residual_width=residual_width,
        draft_tables=torch.zeros((4, 4), dtype=torch.int32),
        draft_rng_generation=torch.zeros((4,), dtype=torch.int64),
        draft_rng_offset=torch.zeros((4,), dtype=torch.int64),
    )
    decoder = SimpleNamespace(
        geometry=SimpleNamespace(hidden_size=8, residual_width=residual_width, num_experts_per_tok=8),
        tokens=tokens, record_layout=None, layers=[(None, None, None, None)],
        state=None, sample=True, _single_row_final_mixer=False,
        final_mixer=None, lm_head=None, reductions=None, _tiered_moe=None,
    )
    spec_round = SimpleNamespace(
        owner=owner, decoder=decoder, batch=b, width=w, effective_width=2,
        use_compact_logits=False, name="speculative1x6p2",
        state=SimpleNamespace(inputs=inputs),
        operations=(None, (), None, None),
        draft=None, draft_metadata=None, gdn_commit=None,
        absorb=None, absorb_metadata=None,
    )
    with (
        patch("hyperflare_recipes.recipes.qwen38.staged._decoder_can_stage", return_value=True),
        patch("hyperflare_recipes.recipes.qwen38.staged._build_body_stages", return_value=((), "res", False)),
        patch("hyperflare_recipes.recipes.qwen38.staged.DRAFT_RAW_FIELDS", ("raw_k",)),
    ):
        stages = build_speculative_stages(spec_round)
    assert stages is not None and len(stages) == 2
    tail_stage = stages[-1]
    shapes = [spec.shape for spec in tail_stage.example_args]
    assert (b, 1, vocab) in shapes
    assert (b, w - 1, vocab) not in shapes


def test_dense_and_compact_distributions_reject_noncontiguous_logits_and_bad_metadata_without_mutating_scratch():
    vocab, batch, width = 16, 2, 3
    requests = _dummy_requests(capacity=4, vocab=vocab)
    slots = torch.tensor([0, 1], dtype=torch.int32)
    generations = requests.generation[:batch].clone()
    live_rows = torch.tensor([batch], dtype=torch.int32)
    candidates = torch.zeros((batch, width - 1), dtype=torch.int64)
    token_limits = torch.tensor([3, 2], dtype=torch.int32)

    dense_op = PreparedSpeculativeDistributions(
        torch.zeros((batch, width, vocab), dtype=torch.bfloat16),
        requests, slots, generations, live_rows, candidates,
        token_limits=token_limits,
    )
    dense_op.functional(dynamic_inputs=True)
    dense_op._prepared = True
    dense_scratch = {k: torch.empty(s, dtype=d) for k, (s, d) in dense_op.layout.items()}
    for tensor in dense_scratch.values():
        if tensor.is_floating_point():
            tensor.fill_(7.25)
    before_scores = dense_scratch["scores"].clone()

    # Non-contiguous broadcast [1, 1, V] -> [batch, width, V] must be rejected before dispatch.
    non_contig = torch.zeros((1, 1, vocab), dtype=torch.bfloat16).expand(batch, width, vocab)
    with pytest.raises(ValueError, match="contiguous 3D"):
        dense_op.run(
            dense_scratch, non_contig, candidates=candidates,
            slots=slots, generations=generations, live_rows=live_rows,
            token_limits=token_limits,
        )
    assert torch.equal(dense_scratch["scores"], before_scores)

    # Short runtime slots must be rejected before dispatch on both dense and compact paths.
    with pytest.raises(ValueError, match="slots"):
        dense_op.run(
            dense_scratch, torch.zeros((batch, width, vocab), dtype=torch.bfloat16),
            candidates=candidates, slots=slots[:1], generations=generations,
            live_rows=live_rows, token_limits=token_limits,
        )
    assert torch.equal(dense_scratch["scores"], before_scores)

    compact_op = PreparedSpeculativeDistributions(
        torch.zeros((4, vocab), dtype=torch.bfloat16),
        requests, slots, generations, live_rows, candidates,
        token_limits=token_limits,
        sample_indices=torch.zeros((batch * width,), dtype=torch.int64),
        batch=batch, width=width,
    )
    compact_op.functional(dynamic_inputs=True)
    compact_op._prepared = True
    compact_scratch = {k: torch.empty(s, dtype=d) for k, (s, d) in compact_op.layout.items()}
    for tensor in compact_scratch.values():
        if tensor.is_floating_point():
            tensor.fill_(3.5)
    before_compact = compact_scratch["scores"].clone()
    with pytest.raises(ValueError, match="slots"):
        compact_op.run(
            compact_scratch, torch.zeros((4, vocab), dtype=torch.bfloat16),
            candidates=candidates, slots=slots[:1], generations=generations,
            live_rows=live_rows, token_limits=token_limits,
            sample_indices=torch.zeros((batch * width,), dtype=torch.int64),
        )
    assert torch.equal(compact_scratch["scores"], before_compact)

    # Short-batch and strided-column runtime candidates must be rejected before dispatch.
    with pytest.raises(ValueError, match="candidate_prefix_ids"):
        compact_op.run(
            compact_scratch, torch.zeros((4, vocab), dtype=torch.bfloat16),
            candidates=candidates[:1], slots=slots, generations=generations,
            live_rows=live_rows, token_limits=token_limits,
            sample_indices=torch.zeros((batch * width,), dtype=torch.int64),
        )
    assert torch.equal(compact_scratch["scores"], before_compact)

    strided_candidates = torch.zeros((batch, 6), dtype=torch.int64)[:, ::2]
    with pytest.raises(ValueError, match="candidate_prefix_ids"):
        compact_op.run(
            compact_scratch, torch.zeros((4, vocab), dtype=torch.bfloat16),
            candidates=strided_candidates, slots=slots, generations=generations,
            live_rows=live_rows, token_limits=token_limits,
            sample_indices=torch.zeros((batch * width,), dtype=torch.int64),
        )
    assert torch.equal(compact_scratch["scores"], before_compact)

    # prepare_scores() must reject chunked distributions (chunk_width < width) instead of overrunning scratch.
    chunked_op = PreparedSpeculativeDistributions(
        torch.zeros((4, vocab), dtype=torch.bfloat16),
        requests, slots, generations, live_rows, candidates,
        token_limits=token_limits,
        sample_indices=torch.zeros((batch * width,), dtype=torch.int64),
        batch=batch, width=width, chunk_width=2,
    )
    with pytest.raises(ValueError, match="chunk_width < width"):
        chunked_op.prepare_scores()


def test_mtp_callers_preserve_raw_oob_sample_indices_for_fail_closed_scoring():
    from hyperflare_recipes.recipes.qwen38.staged import _SpeculativeTailStage

    batch, width, tokens, vocab, hidden_size, residual_width = 2, 6, 4, 16, 8, 32
    ew = 4
    requests = _dummy_requests(capacity=4, vocab=vocab)
    slots = torch.tensor([0, 1], dtype=torch.int32)
    generations = requests.generation[:batch].clone()
    live_rows = torch.tensor([batch], dtype=torch.int32)
    # Row 1 has cu=3 and token_limit=2 -> column 1 maps to raw_idx=4 (OOB for tokens=4).
    token_limits = torch.tensor([2, 2], dtype=torch.int32)
    cu_oob = torch.tensor([0, 3, 5], dtype=torch.int32)

    real_target = PreparedSpeculativeDistributions(
        torch.zeros((tokens, vocab), dtype=torch.bfloat16),
        requests, slots, generations, live_rows,
        torch.zeros((batch, ew - 1), dtype=torch.int64),
        token_limits=token_limits,
        sample_indices=torch.zeros((batch * ew,), dtype=torch.int64),
        batch=batch, width=ew,
    )
    real_target.functional(dynamic_inputs=True)
    real_target._prepared = True
    real_target.normalization = SimpleNamespace(run=lambda probs, _params, out, _valid: out.copy_(probs))

    logits_2d = torch.randn((tokens, vocab), dtype=torch.bfloat16)
    seen_indices = []
    seen_valid = []

    class _WrappingTarget:
        layout = real_target.layout

        def run(self, scratch, logits, **kw):
            seen_indices.append(kw["sample_indices"].clone())
            probs = real_target.run(scratch, logits, **kw)
            seen_valid.append(scratch["valid"].clone())
            return probs

    def _fake_verify(scratch, draft_probs, target_probs, target_valid, **_kw):
        return SimpleNamespace(valid=target_valid)

    def _fake_commit(logits, *, acceptance, inputs, **kw):
        return SimpleNamespace(emitted_count=torch.ones((batch,), dtype=torch.int32))

    inputs = SimpleNamespace(
        token_ids=torch.zeros((tokens,), dtype=torch.int64),
        row_slot_ids=torch.tensor([0, 1, 2, 3], dtype=torch.int32),
        row_generations=requests.generation.clone(),
        live_rows=live_rows,
        query_lengths=torch.tensor([2, 2, 0, 0], dtype=torch.int32),
        request_state_rows=torch.zeros((4, 8), dtype=torch.int32),
    )
    mtp_cache = SimpleNamespace(raw_k=torch.zeros((2, 2)))
    pool = SimpleNamespace(
        backing=torch.empty(0),
        rope_delta=torch.zeros((4,), dtype=torch.int64),
        region=lambda _name: torch.zeros((4, residual_width), dtype=torch.bfloat16),
    )
    owner = SimpleNamespace(
        inputs=inputs, requests=requests, pool=pool, cache={48: mtp_cache},
        mtp_layer_idx=48, residual_width=residual_width,
        draft_tables=torch.zeros((4, 4), dtype=torch.int32),
        draft_rng_generation=torch.zeros((4,), dtype=torch.int64),
        draft_rng_offset=torch.zeros((4,), dtype=torch.int64),
    )

    def _make_runtime():
        return SimpleNamespace(
            gdn=SimpleNamespace(query_start_loc=cu_oob),
            ple=SimpleNamespace(token_ids=torch.arange(tokens, dtype=torch.int64)),
            qsa=SimpleNamespace(rope_positions=torch.zeros((tokens, 3), dtype=torch.int64)),
        )

    # 1) Monolithic PreparedSpeculativeRound.run
    spec = PreparedSpeculativeRound.__new__(PreparedSpeculativeRound)
    spec.owner = owner
    spec.batch, spec.width, spec.effective_width = batch, width, ew
    spec.target_token_capacity = tokens
    spec.use_compact_logits = True
    spec.state = SimpleNamespace(
        begin_runtime=lambda _c, _i: _make_runtime(),
        commit_runtime=lambda *_a, **_kw: None,
    )
    spec.decoder = lambda _rt: (
        torch.zeros((tokens, hidden_size), dtype=torch.bfloat16),
        logits_2d,
        SimpleNamespace(residual=torch.zeros((tokens, residual_width), dtype=torch.bfloat16)),
        None,
    )
    spec.gdn_commit = None
    spec.draft_metadata = SimpleNamespace(
        set=lambda *_a, **_kw: SimpleNamespace(
            token_ids=torch.zeros((batch,), dtype=torch.int64),
            hidden=torch.zeros((batch, residual_width), dtype=torch.bfloat16),
            qsa=None,
            output_indices=torch.arange(batch, dtype=torch.int64),
        )
    )
    spec.draft = lambda *_a: SimpleNamespace(
        residual=torch.zeros((batch, residual_width), dtype=torch.bfloat16),
        logits=torch.zeros((batch, vocab), dtype=torch.bfloat16),
    )
    spec.absorb_metadata = SimpleNamespace(
        set=lambda *_a, **_kw: SimpleNamespace(
            token_ids=None, hidden=None, qsa=None, output_indices=None
        )
    )
    spec.absorb = lambda *_a: None
    proposals = tuple(
        SimpleNamespace(
            layout={"valid": ((batch, 1), torch.bool)},
            run=lambda scratch, *_a, **kw: (
                scratch["valid"].fill_(True),
                kw["sampled"].fill_(1),
                torch.full((batch, 1, vocab), 1.0 / vocab, dtype=torch.float32),
            )[2],
        )
        for _ in range(ew - 1)
    )
    spec.operations = (
        _WrappingTarget(),
        proposals,
        SimpleNamespace(run=_fake_verify),
        _fake_commit,
    )
    with (
        patch("hyperflare_recipes.recipes.qwen38.speculative_model.DRAFT_RAW_FIELDS", ("raw_k",)),
        patch("hyperflare_recipes.components.speculation.filter_probabilities_out", _cpu_filter_probabilities),
    ):
        spec.run()

    # 2) Staged _SpeculativeTailStage.__call__ (via real constructor)
    spec_for_tail = SimpleNamespace(
        owner=owner,
        batch=batch,
        width=width,
        effective_width=ew,
        use_compact_logits=True,
        operations=spec.operations,
        state=spec.state,
        gdn_commit=None,
        absorb=spec.absorb,
        absorb_metadata=spec.absorb_metadata,
        decoder=SimpleNamespace(
            state=SimpleNamespace(
                finish_runtime=lambda _rt, h, _r: h,
                commit_runtime=lambda *_a, **_kw: None,
            ),
            tokens=tokens,
            sample=True,
            _single_row_final_mixer=False,
            final_mixer=SimpleNamespace(mix_runtime=lambda r, _n: (r[:, :hidden_size], None)),
            lm_head=lambda _s: logits_2d,
            layers=[(None, None, SimpleNamespace(has_combine_mix_mlp=False, has_combine_mix=False, has_combine_only=False), None)],
            reductions=[],
            _tiered_moe=None,
            record_layout=None,
        ),
    )
    with patch("hyperflare_recipes.recipes.qwen38.staged.DRAFT_RAW_FIELDS", ("raw_k",)):
        tail = _SpeculativeTailStage(spec_for_tail, enter_kind="res", incoming_pred=False, has_gdn_records=False)

    gdn_shared = (torch.zeros(1), torch.zeros(1), torch.zeros(1))
    gdn_only = tuple(torch.zeros(1) for _ in range(8))
    qsa_t = tuple(torch.zeros(1) for _ in range(8))
    token_ids = torch.zeros((tokens,), dtype=torch.int64)
    tail_meta = (torch.zeros(1), torch.zeros(1), torch.zeros(1))
    spec_tail = (
        torch.ones((batch,), dtype=torch.int64),
        torch.zeros((batch, residual_width), dtype=torch.bfloat16),
        torch.zeros((batch, 3), dtype=torch.int64),
        torch.zeros((batch, ew - 1), dtype=torch.int64),
        torch.ones((batch, ew - 1), dtype=torch.bool),
        torch.full((batch, ew - 1, vocab), 1.0 / vocab, dtype=torch.float32),
        torch.zeros((batch, 8), dtype=torch.int64),
        mtp_cache.raw_k.clone(),
    )
    carry = (torch.zeros((tokens, residual_width), dtype=torch.bfloat16),)
    with (
        patch("hyperflare_recipes.recipes.qwen38.staged.DRAFT_RAW_FIELDS", ("raw_k",)),
        patch("hyperflare_recipes.recipes.qwen38.staged._rebuild_runtime", return_value=_make_runtime()),
        patch("hyperflare_recipes.recipes.qwen38.staged._run_layer_body", return_value=(carry, None)),
        patch("hyperflare_recipes.components.speculation.filter_probabilities_out", _cpu_filter_probabilities),
    ):
        tail(*gdn_shared, *gdn_only, *qsa_t, token_ids, *tail_meta, *spec_tail, *carry)

    assert len(seen_indices) == 2
    for idx_flat, valid in zip(seen_indices, seen_valid):
        # Row 1 column 1 received raw index 4 (unclamped OOB) and failed closed as invalid!
        assert idx_flat.view(batch, ew)[1, 1].item() == 4
        assert valid[0].tolist() == [True, True, False, False]
        assert valid[1].tolist() == [True, False, False, False]


def test_narrowed_compact_commit_reports_declared_verification_width_and_supports_effective_width_one():
    from ignition.components.completion import CompletionOutputs, VECTOR_TOKENS_FIELD

    vocab = 16
    # 1) Narrowed MTP commit (effective_width=2, declared verification_width=6, completion.token_capacity=6).
    batch, ew, declared_w, tokens = 2, 2, 6, 3
    requests = _dummy_requests(capacity=4, vocab=vocab)
    slots = torch.tensor([0, 1], dtype=torch.int32)
    generations = requests.generation[:batch].clone()
    live_rows = torch.tensor([batch], dtype=torch.int32)
    inputs = torch.tensor([[0, 4], [1, 6]], dtype=torch.int64)
    acceptance = SpeculativeAcceptance.allocate(batch, ew, "cpu")
    acceptance.token_ids.copy_(torch.tensor([[4, 8], [9, 10]], dtype=torch.int64))
    acceptance.proposed_count.copy_(torch.tensor([2, 1], dtype=torch.int32))
    acceptance.accepted_drafts.copy_(torch.tensor([1, 0], dtype=torch.int32))
    acceptance.offered_drafts.copy_(torch.tensor([1, 1], dtype=torch.int32))
    acceptance.valid.fill_(True)
    acceptance.survival.fill_(0.5)
    completion = CompletionOutputs.allocate((2, requests.capacity, VECTOR_TOKENS_FIELD + declared_w), device="cpu")
    commit = PreparedSpeculativeCommit(
        requests, acceptance, inputs, slots, generations, live_rows,
        completion, torch.tensor([0], dtype=torch.int32), torch.tensor([11]),
        logits=torch.zeros((tokens, vocab), dtype=torch.bfloat16),
        compact_logits=True,
        verification_width=declared_w,
    )
    with patch("ignition.components.logprobs.PreparedLogprobs.prepare", lambda self: None):
        commit.prepare()
    assert commit.logprobs.logits is None
    commit.functional()
    commit(
        torch.randn((tokens, vocab), dtype=torch.bfloat16),
        acceptance=acceptance,
        inputs=inputs,
        sample_indices=torch.tensor([0, 1, 2, 2], dtype=torch.int64),
    )
    records = completion.records[0, :batch]
    assert records[:, 15].tolist() == [declared_w, declared_w]
    assert records[:, 8].tolist() == [2, 1]
    assert records[:, 9].tolist() == [1, 1]
    assert records[0, VECTOR_TOKENS_FIELD:VECTOR_TOKENS_FIELD + declared_w].tolist() == [4, 8, -1, -1, -1, -1]
    assert records[1, VECTOR_TOKENS_FIELD:VECTOR_TOKENS_FIELD + declared_w].tolist() == [9, -1, -1, -1, -1, -1]

    # 2) effective_width == 1 (1x6p1) works cleanly in constructor, verification, and commit.
    b1, w1, t1 = 1, 6, 1
    req1 = _dummy_requests(capacity=4, vocab=vocab)
    slots1 = torch.tensor([0], dtype=torch.int32)
    gen1 = req1.generation[:1].clone()
    live1 = torch.tensor([1], dtype=torch.int32)
    in1 = torch.tensor([[0]], dtype=torch.int64)
    acc1 = SpeculativeAcceptance.allocate(b1, 1, "cpu")
    acc1.token_ids.copy_(torch.tensor([[12]], dtype=torch.int64))
    acc1.proposed_count.fill_(1)
    acc1.accepted_drafts.fill_(0)
    acc1.offered_drafts.fill_(0)
    acc1.valid.fill_(True)
    comp1 = CompletionOutputs.allocate((2, req1.capacity, VECTOR_TOKENS_FIELD + w1), device="cpu")
    commit1 = PreparedSpeculativeCommit(
        req1, acc1, in1, slots1, gen1, live1,
        comp1, torch.tensor([0], dtype=torch.int32), torch.tensor([13]),
        logits=torch.zeros((t1, vocab), dtype=torch.bfloat16),
        compact_logits=True,
        verification_width=w1,
    )
    with patch("ignition.components.logprobs.PreparedLogprobs.prepare", lambda self: None):
        commit1.prepare()
    assert commit1.logprobs.logits is None
    commit1.functional()
    commit1(
        torch.randn((t1, vocab), dtype=torch.bfloat16),
        acceptance=acc1,
        inputs=in1,
        sample_indices=torch.tensor([0], dtype=torch.int64),
    )
    assert comp1.records[0, 0, 15].item() == w1
    assert comp1.records[0, 0, VECTOR_TOKENS_FIELD:VECTOR_TOKENS_FIELD + w1].tolist() == [12, -1, -1, -1, -1, -1]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_compact_target_scores_odd_chunk_early_return_and_oob_fail_closed():
    device = torch.device("cuda")
    batch, width, tokens, vocab = 2, 5, 6, 32
    requests = _dummy_requests(capacity=4, vocab=vocab, device=device)
    slots = torch.tensor([0, 1], dtype=torch.int32, device=device)
    generations = requests.generation[:batch].clone()
    live_rows = torch.tensor([batch], dtype=torch.int32, device=device)
    candidates = torch.zeros((batch, width - 1), dtype=torch.int64, device=device)
    limits1 = torch.tensor([5, 1], dtype=torch.int32, device=device)
    idx1 = torch.tensor([0, 1, 2, 3, 4, 5, 5, 5, 5, 5], dtype=torch.int64, device=device)
    logits = torch.randn((tokens, vocab), dtype=torch.bfloat16, device=device)

    op = PreparedSpeculativeDistributions(
        logits, requests, slots, generations, live_rows, candidates,
        token_limits=limits1, sample_indices=idx1, batch=batch, width=width, chunk_width=2,
    )
    op.prepare()
    op.functional(dynamic_inputs=True)
    scratch = {k: torch.empty(s, dtype=d, device=device) for k, (s, d) in op.layout.items()}
    # Run 1: populates valid columns across all chunks (including odd tail col 4).
    op.run(
        scratch, logits, candidates=candidates, slots=slots,
        generations=generations, live_rows=live_rows,
        token_limits=limits1, sample_indices=idx1,
    )
    assert scratch["valid"][0].tolist() == [True, True, True, True, True]

    # Run 2: reuse dirty scratch, deactivate cols 2..4 on row 0 and pass active OOB index on row 1 col 1.
    limits2 = torch.tensor([2, 2], dtype=torch.int32, device=device)
    idx2 = torch.tensor([0, 1, 99, 99, 99, 5, tokens, 99, 99, 99], dtype=torch.int64, device=device)
    probs = op.run(
        scratch, logits, candidates=candidates, slots=slots,
        generations=generations, live_rows=live_rows,
        token_limits=limits2, sample_indices=idx2,
    )
    assert scratch["valid"][0].tolist() == [True, True, False, False, False]
    assert scratch["valid"][1].tolist() == [True, False, False, False, False]
    assert torch.isfinite(probs[0, :2]).all()
    assert torch.isfinite(probs[1, :1]).all()
    # Invalidated columns must be overwritten by _mask_invalid_scores to one-hot token 0 (no stale scores).
    expected_fallback = torch.zeros((vocab,), dtype=torch.float32, device=device)
    expected_fallback[0] = 1.0
    for col in (2, 3, 4):
        assert torch.allclose(probs[0, col], expected_fallback, atol=1e-5)
    for col in (1, 2, 3, 4):
        assert torch.allclose(probs[1, col], expected_fallback, atol=1e-5)


def test_draft_block_broadcast_supports_partial_proposal_chain_and_clears_tail():
    from hyperflare_recipes.components.draft_sampling import DRAFT_CANDIDATES, PreparedDraftBlockBroadcast

    batch, depth, active_depth, vocab = 2, 7, 3, 16
    drafts = torch.full((batch, depth), 9, dtype=torch.int64)
    probabilities = torch.full((batch, depth, vocab), 0.5, dtype=torch.float32)
    valid = torch.ones((batch, depth), dtype=torch.bool)
    sampled = torch.zeros((batch,), dtype=torch.int64)
    bound_supports = []

    class _FakeProposal:
        broadcast = None

        def __init__(self, idx):
            self.idx = idx
            self.proposal = SimpleNamespace(
                bind_support=lambda ids, probs, *, write_dense=False: bound_supports.append(
                    (idx, tuple(ids.shape), tuple(probs.shape), write_dense)
                )
            )

    class _FakeBroadcast:
        def __init__(self, tensors, **_kw):
            self.shapes = [tuple(t.shape) for t in tensors]

        def functional(self, *, session=None):
            return lambda _tensors: None

    with patch("hyperflare_recipes.components.collectives.PreparedBroadcast", _FakeBroadcast):
        # Empty or over-depth proposal chains are rejected.
        with pytest.raises(ValueError, match="1..depth"):
            PreparedDraftBlockBroadcast(
                (), drafts, probabilities, valid, sampled,
                runtime=None, session=None, coordinator=None, name="empty",
            )
        with pytest.raises(ValueError, match="1..depth"):
            PreparedDraftBlockBroadcast(
                tuple(_FakeProposal(i) for i in range(depth + 1)),
                drafts, probabilities, valid, sampled,
                runtime=None, session=None, coordinator=None, name="too_many",
            )

        block = PreparedDraftBlockBroadcast(
            tuple(_FakeProposal(i) for i in range(active_depth)),
            drafts, probabilities, valid, sampled,
            runtime=None, session=None, coordinator=None, name="partial",
        )

    assert block.active_depth == active_depth
    assert block.layout["sampled"] == ((active_depth, batch), torch.int64)
    assert len(bound_supports) == active_depth
    assert all(shape_ids == (batch, DRAFT_CANDIDATES) and not wd for _, shape_ids, _, wd in bound_supports)

    state = block.begin(torch.device("cpu"))
    for pos in range(active_depth):
        support_ids = torch.zeros((batch, DRAFT_CANDIDATES), dtype=torch.int64)
        support_ids[:, 0] = pos + 1
        support_probs = torch.zeros((batch, DRAFT_CANDIDATES), dtype=torch.float32)
        support_probs[:, 0] = 1.0
        scratch = {
            "support_ids": support_ids,
            "support_probabilities": support_probs,
            "valid": torch.ones((batch, 1), dtype=torch.bool),
        }
        block.retain(state, pos, scratch, torch.tensor([pos + 1, pos + 5], dtype=torch.int64))

    active = torch.tensor([True, True], dtype=torch.bool)
    limits = torch.tensor([4, 2], dtype=torch.int32)
    block.finish(state, drafts, probabilities, valid, sampled, active, limits)

    assert drafts[:, :active_depth].tolist() == [[1, 2, 3], [5, 6, 7]]
    assert drafts[:, active_depth:].tolist() == [[0, 0, 0, 0], [0, 0, 0, 0]]
    assert sampled.tolist() == [3, 7]
    assert valid.tolist() == [
        [True, True, True, False, False, False, False],
        [True, False, False, False, False, False, False],
    ]
    assert torch.allclose(probabilities[0, 0, 1], torch.tensor(1.0))
    assert torch.allclose(probabilities[0, 2, 3], torch.tensor(1.0))
    assert torch.equal(probabilities[:, active_depth:], torch.zeros((batch, depth - active_depth, vocab)))


def test_parallel_draft_prepare_with_block_proposal_broadcast_and_narrowed_capacity():
    vocab, hidden_size = 16, 8
    b, w, tokens = 2, 8, 4
    requests = _dummy_requests(capacity=4, vocab=vocab)
    inputs = SimpleNamespace(
        row_slot_ids=torch.tensor([0, 1, 2, 3], dtype=torch.int32),
        row_generations=requests.generation.clone(),
        live_rows=torch.tensor([2], dtype=torch.int32),
        query_lengths=torch.tensor([2, 2, 0, 0], dtype=torch.int32),
        page_tables=torch.zeros((4, 4), dtype=torch.int32),
        request_state_rows=torch.arange(4, dtype=torch.int32)[:, None].expand(4, 8).contiguous(),
    )

    class _FakeDecoder:
        compact_logits = True
        auxiliary = None

        def __init__(self):
            self.scratch = SimpleNamespace(logits=torch.zeros((tokens, vocab), dtype=torch.bfloat16))

        def release_outputs(self):
            pass

    def fake_decoder(_weights, _tables, _scratch, _metadata, _pool, *, compact_logits=False, **_kw):
        assert compact_logits is True
        return _FakeDecoder()

    def fake_draft(*_a, **_kw):
        return SimpleNamespace(
            logit_shape=(b * w, vocab),
            logit_dtype=torch.bfloat16,
            logit_pre_sliced=False,
            selector=None,
            recurrent=None,
            release_outputs=lambda: None,
        )

    owner = SimpleNamespace(
        vocabulary_parallel_sampling=False,
        block_proposal_broadcast=True,
        pool=SimpleNamespace(backing=torch.empty(0), last_hidden=torch.zeros((4, hidden_size), dtype=torch.bfloat16)),
        inputs=inputs,
        requests=requests,
        weights=SimpleNamespace(
            shard=SimpleNamespace(world_size=1),
            config=SimpleNamespace(text={"hidden_size": hidden_size}, draft=SimpleNamespace(noise_token=0)),
            draft=SimpleNamespace(),
        ),
        tables=None,
        scratch=SimpleNamespace(rows=lambda t, s: SimpleNamespace(tokens=t, sample_rows=s)),
        draft_scratch=SimpleNamespace(rows=lambda t, s: SimpleNamespace(tokens=t, sample_rows=s)),
        collectives=dict(runtime=None, vocabulary_runtime=None, coordinator=None),
        session=None,
        workspace=None,
        page_tokens=64,
        block_size=w,
        logit_offset=0,
        markov_runtime=None,
        rng=None,
        completion=None,
        frame=torch.zeros((1,), dtype=torch.int32),
        sequence=torch.zeros((1,), dtype=torch.int64),
        study_width=w,
        forwards=SimpleNamespace(
            decoder=fake_decoder,
            context=lambda *_a, **_kw: None,
            draft=fake_draft,
            markov=None,
        ),
    )

    class _FakeDraftDist:
        broadcast = None

        def __init__(self, *_a, **_kw):
            self.proposal = SimpleNamespace(bind_support=lambda *_a, **_kw: None)

        def bind_logits(self, *_a):
            pass

        def prepare(self):
            pass

        def functional(self, **_kw):
            return self

    class _FakeTargetDist:
        def __init__(self, logits, *_a, **kw):
            tb = kw.get("batch", logits.shape[0])
            tw = kw.get("width", logits.shape[1])
            self.probabilities = torch.zeros((tb, tw, vocab), dtype=torch.float32)
            self.valid = torch.ones((tb, tw), dtype=torch.bool)

        def prepare(self):
            pass

        def functional(self, **_kw):
            return self

    class _FakeVerify:
        def __init__(self, _dp, _d, target_probs, *_a, **_kw):
            vb, vw = target_probs.shape[:2]
            self.output = SpeculativeAcceptance.allocate(vb, vw, "cpu")

        def prepare(self):
            pass

        def functional(self, **_kw):
            return self

    class _FakeCommit:
        def __init__(self, *_a, **_kw):
            pass

        def prepare(self):
            pass

        def functional(self, **_kw):
            return self

    class _FakeBroadcast:
        def __init__(self, *_a, **_kw):
            pass

        def functional(self, **_kw):
            return lambda _tensors: None

    with (
        patch("hyperflare_recipes.components.parallel_draft.prepare_batch", return_value=SimpleNamespace(
            validation_input=torch.zeros((1, 8), dtype=torch.bfloat16),
            validation_sum=torch.zeros((1, 8), dtype=torch.bfloat16),
            functional=lambda: None,
        )),
        patch("hyperflare_recipes.components.parallel_draft.PreparedAllReduce", lambda *_a, **_kw: SimpleNamespace(
            functional=lambda **_fkw: None,
        )),
        patch("hyperflare_recipes.components.parallel_draft.PreparedSpeculativeDistributions", _FakeTargetDist),
        patch("hyperflare_recipes.components.parallel_draft.PreparedDraftDistribution", _FakeDraftDist),
        patch("hyperflare_recipes.components.parallel_draft.PreparedStochasticVerification", _FakeVerify),
        patch("hyperflare_recipes.components.parallel_draft.PreparedSpeculativeCommit", _FakeCommit),
        patch("hyperflare_recipes.components.parallel_draft.prepare_sampling_broadcasts", lambda *_a, **_kw: None),
        patch("hyperflare_recipes.components.collectives.PreparedBroadcast", _FakeBroadcast),
    ):
        rd = PreparedParallelDraftRound(owner, b, w, "verify2x8p4", target_token_capacity=tokens)
        rd.prepare()

    assert rd.proposal_block is not None
    assert rd.proposal_block.active_depth == tokens - 1 == 3
    assert len(rd.operations[1]) == 3

    # Narrowed 1x6p1 (tokens == 1) caps proposal_count to 0 and skips block broadcast cleanly.
    with (
        patch("hyperflare_recipes.components.parallel_draft.prepare_batch", return_value=SimpleNamespace(
            validation_input=torch.zeros((1, 8), dtype=torch.bfloat16),
            validation_sum=torch.zeros((1, 8), dtype=torch.bfloat16),
            functional=lambda: None,
        )),
        patch("hyperflare_recipes.components.parallel_draft.PreparedAllReduce", lambda *_a, **_kw: SimpleNamespace(
            functional=lambda **_fkw: None,
        )),
        patch("hyperflare_recipes.components.parallel_draft.PreparedSpeculativeDistributions", _FakeTargetDist),
        patch("hyperflare_recipes.components.parallel_draft.PreparedDraftDistribution", _FakeDraftDist),
        patch("hyperflare_recipes.components.parallel_draft.PreparedStochasticVerification", _FakeVerify),
        patch("hyperflare_recipes.components.parallel_draft.PreparedSpeculativeCommit", _FakeCommit),
        patch("hyperflare_recipes.components.parallel_draft.prepare_sampling_broadcasts", lambda *_a, **_kw: None),
        patch("hyperflare_recipes.components.collectives.PreparedBroadcast", _FakeBroadcast),
    ):
        rd_p1 = PreparedParallelDraftRound(owner, 1, 6, "verify1x6p1", target_token_capacity=1)
        rd_p1.prepare()
    assert rd_p1.proposal_block is None
    assert rd_p1.operations[1] == ()


def test_qwen38_and_ergo_decoders_negotiate_compact_logits_from_layout():
    # Qwen3.8 PreparedTarget enables compact_logits on replicated path and disables it on VP path.
    tokens, b, w, hidden_size, vocab = 4, 2, 4, 16, 32
    owner = SimpleNamespace(
        inputs=SimpleNamespace(
            row_slot_ids=torch.tensor([0, 1], dtype=torch.int32),
            row_generations=torch.tensor([1, 2], dtype=torch.int64),
            live_rows=torch.tensor([2], dtype=torch.int32),
        ),
        requests=_dummy_requests(capacity=4, vocab=vocab),
        pool=SimpleNamespace(reserved_region=lambda _n: torch.zeros((4, 1), dtype=torch.int64), gdn={}),
        context=128,
        target_weights=SimpleNamespace(
            geometry=SimpleNamespace(hidden_size=hidden_size, linear_num_key_heads=4),
            shard=SimpleNamespace(world_size=1),
        ),
        weights=SimpleNamespace(config=SimpleNamespace(draft=SimpleNamespace())),
        previous_accepted=torch.ones((4,), dtype=torch.int32),
        qsa_gather_runtime=None,
        cache=None, rotary=None, table=None, completion=None, frame=None, sequence=None,
        max_cache_pages=4, records=None, examples={}, decoders=[],
    )
    metadata = SimpleNamespace(
        token_ids=torch.zeros((tokens,), dtype=torch.int64),
        starts=torch.zeros((b,), dtype=torch.int64),
        lengths=torch.tensor([2, 2], dtype=torch.int32),
        query_start_loc=torch.tensor([0, 2, 4], dtype=torch.int32),
        max_query_tokens=1,
        sample_indices=torch.tensor([0, 1, 1, 1, 2, 3, 3, 3], dtype=torch.int64),
    )
    scratch = SimpleNamespace(
        rows=lambda t, s: SimpleNamespace(logits=torch.zeros((s, vocab)), sample_hidden=torch.zeros((s, hidden_size))),
        logits=torch.zeros((b * w, vocab)),
        local_logits=torch.zeros((b * w, vocab // 2)),
        sample_hidden=torch.zeros((b * w, hidden_size)),
    )

    class _FakeTokenState:
        def __init__(self, *_a, **_kw):
            self.history = torch.zeros((b, 2), dtype=torch.int64)

        def prepare(self):
            pass

    class _FakePreparedDecoder:
        def __init__(self, _w, sc, *_a, **_kw):
            self.scratch = sc
            self.auxiliary = None
            self.local_logits = getattr(sc, "local_logits", None)

        def capture_context(self, *_a, **_kw):
            pass

    with (
        patch("hyperflare_recipes.recipes.qwen38.dflash.PreparedTokenState", _FakeTokenState),
        patch("hyperflare_recipes.recipes.qwen38.dflash.PreparedDecoder", _FakePreparedDecoder),
    ):
        replicated = PreparedTarget(
            owner, scratch, metadata, session=None, name="rep", workspace=None, mode="verify", compact_logits=True
        )
        vp = PreparedTarget(
            owner, scratch, metadata, session=None, name="vp", workspace=None, mode="verify",
            compact_logits=True, vocabulary_parallel=True,
        )
    assert replicated.compact_logits is True
    assert replicated.scratch.logits.shape == (tokens, vocab)
    assert vp.compact_logits is False
    assert vp.scratch.logits.shape == (b * w, vocab)

    # PreparedParallelDraftRound reconciles use_compact_target_logits from decoder.compact_logits on both VP and replicated paths.
    vp_owner = SimpleNamespace(
        vocabulary_parallel_sampling=True,
        pool=SimpleNamespace(backing=torch.empty(0), last_hidden=torch.zeros((4, hidden_size), dtype=torch.bfloat16)),
        inputs=SimpleNamespace(
            row_slot_ids=torch.tensor([0, 1, 2, 3], dtype=torch.int32),
            row_generations=owner.requests.generation.clone(),
            live_rows=torch.tensor([2], dtype=torch.int32),
            query_lengths=torch.tensor([2, 2, 0, 0], dtype=torch.int32),
            page_tables=torch.zeros((4, 4), dtype=torch.int32),
            request_state_rows=torch.arange(4, dtype=torch.int32)[:, None].expand(4, 8).contiguous(),
        ),
        requests=owner.requests,
        weights=SimpleNamespace(
            shard=SimpleNamespace(world_size=2),
            config=SimpleNamespace(text={"hidden_size": hidden_size}, draft=SimpleNamespace(noise_token=0)),
            draft=SimpleNamespace(),
        ),
        tables=None,
        scratch=scratch,
        draft_scratch=scratch,
        collectives=dict(runtime=None, vocabulary_runtime=None, coordinator=None),
        session=None,
        workspace=None,
        page_tokens=64,
        block_size=w,
        logit_offset=0,
        markov_runtime=None,
        rng=None,
        completion=None,
        frame=torch.zeros((1,), dtype=torch.int32),
        sequence=torch.zeros((1,), dtype=torch.int64),
        study_width=w,
        forwards=SimpleNamespace(
            decoder=lambda _w, _t, _s, _m, _p, *, compact_logits=False, vocabulary_parallel=False, **_kw: SimpleNamespace(
                compact_logits=bool(compact_logits and not vocabulary_parallel),
                auxiliary=None,
                scratch=SimpleNamespace(logits=torch.zeros((b * w, vocab), dtype=torch.bfloat16)),
            ),
            context=lambda *_a, **_kw: None,
            draft=lambda *_a, **_kw: None,
            markov=None,
        ),
    )
    with (
        patch("hyperflare_recipes.components.parallel_draft.prepare_batch", return_value=SimpleNamespace(
            validation_input=torch.zeros((1, 8), dtype=torch.bfloat16),
            validation_sum=torch.zeros((1, 8), dtype=torch.bfloat16),
            functional=lambda: None,
        )),
        patch("hyperflare_recipes.components.parallel_draft.PreparedAllReduce", lambda *_a, **_kw: SimpleNamespace(
            functional=lambda **_fkw: None,
        )),
    ):
        vp_round = PreparedParallelDraftRound(vp_owner, b, w, "vp2x4p4", target_token_capacity=tokens, generate_proposals=False)
    assert vp_round.decoder.compact_logits is False
    assert vp_round.use_compact_target_logits is False

    # Ergo PreparedDecoder negotiates compact_logits=False instead of raising when vocabulary_parallel=False.
    from hyperflare_recipes.recipes.ergo import decoder as ergo_decoder

    class _StopAfterNegotiation(Exception):
        pass

    ergo_weights = SimpleNamespace(
        config=SimpleNamespace(hidden=hidden_size),
        shard=SimpleNamespace(world_size=1),
        embedding=torch.empty(0),
    )
    ergo_scratch = SimpleNamespace(tokens=tokens, logits=torch.zeros((b * w, vocab)))
    for vp_flag, expected_compact in ((False, False), (True, True)):
        ergo_dec = ergo_decoder.PreparedDecoder.__new__(ergo_decoder.PreparedDecoder)
        with patch("hyperflare_recipes.recipes.ergo.decoder.declaration_tensor", side_effect=_StopAfterNegotiation):
            with pytest.raises(_StopAfterNegotiation):
                ergo_decoder.PreparedDecoder.__init__(
                    ergo_dec, ergo_weights, ergo_scratch, metadata, None,
                    mode="verify", runtime=None, route_runtime=None, embedding_runtime=None,
                    vocabulary_runtime=None, coordinator=None,
                    session=None, name=f"ergo_{vp_flag}", workspace=None,
                    vocabulary_parallel=vp_flag, compact_logits=True,
                )
        assert ergo_dec.compact_logits is expected_compact


def test_distributions_functional_releases_sample_indices_and_validates_once_per_run():
    batch, width, tokens, vocab = 2, 5, 6, 16
    requests = _dummy_requests(capacity=4, vocab=vocab)
    slots = torch.tensor([0, 1], dtype=torch.int32)
    generations = requests.generation[:batch].clone()
    live_rows = torch.tensor([batch], dtype=torch.int32)
    candidates = torch.zeros((batch, width - 1), dtype=torch.int64)
    limits = torch.tensor([5, 3], dtype=torch.int32)
    sample_indices = torch.tensor([0, 1, 2, 3, 4, 5, 5, 5, 5, 5], dtype=torch.int64)
    logits = torch.randn((tokens, vocab), dtype=torch.bfloat16)

    op = PreparedSpeculativeDistributions(
        logits, requests, slots, generations, live_rows, candidates,
        token_limits=limits, sample_indices=sample_indices, batch=batch, width=width, chunk_width=2,
    )
    # functional(dynamic_inputs=False) must unconditionally release preparation example sample_indices.
    op.functional(dynamic_inputs=False)
    op._prepared = True
    op.normalization = SimpleNamespace(run=lambda probs, _params, out, _valid: out.copy_(probs))
    assert op.sample_indices is None
    scratch = {k: torch.empty(s, dtype=d) for k, (s, d) in op.layout.items()}

    # Calling run() without runtime sample_indices must fail closed rather than falling back to stale example indices.
    with pytest.raises(ValueError, match="sample indices"):
        op.run(scratch, logits, candidates=candidates)

    # Calling run() across 3 chunks (W=5, chunk_width=2) validates runtime inputs exactly once.
    validate_calls = 0
    orig_validate = op._validate_runtime_inputs

    def _counting_validate(*args, **kwargs):
        nonlocal validate_calls
        validate_calls += 1
        return orig_validate(*args, **kwargs)

    op._validate_runtime_inputs = _counting_validate
    with patch("hyperflare_recipes.components.speculation.filter_probabilities_out", _cpu_filter_probabilities):
        op.run(scratch, logits, candidates=candidates, sample_indices=sample_indices)
    assert validate_calls == 1


def test_draft_block_broadcast_write_dense_false_pads_partial_proposal_chain():
    """Partial proposal chains with write_dense=False pad sparse support outputs to full depth."""
    from hyperflare_recipes.components.draft_sampling import DRAFT_CANDIDATES, PreparedDraftBlockBroadcast

    batch, depth, active_depth = 2, 4, 2

    class _FakeProposalOp:
        def __init__(self):
            self.bound = None

        def bind_support(self, ids, probs, *, write_dense=False):
            self.bound = (tuple(ids.shape), tuple(probs.shape), write_dense)

    class _FakeProposal:
        def __init__(self):
            self.broadcast = None
            self.proposal = _FakeProposalOp()

    class _FakeBroadcast:
        def __init__(self, examples, **_kw):
            self.shapes = tuple(tuple(t.shape) for t in examples)

        def functional(self, **_kw):
            return self

        def __call__(self, tensors):
            self.called_shapes = tuple(tuple(t.shape) for t in tensors)

    drafts = torch.full((batch, depth), 99, dtype=torch.int64)
    valid = torch.ones((batch, depth), dtype=torch.bool)
    sampled = torch.zeros((batch,), dtype=torch.int64)
    proposals = tuple(_FakeProposal() for _ in range(active_depth))

    with patch("hyperflare_recipes.components.collectives.PreparedBroadcast", _FakeBroadcast):
        block = PreparedDraftBlockBroadcast(
            proposals, drafts, None, valid, sampled,
            runtime=object(), session=None, coordinator=object(), name="test.sparse_partial",
            write_dense=False,
        )

    assert block.active_depth == active_depth
    state = block.begin("cpu")
    for pos in range(active_depth):
        ids = torch.zeros((batch, DRAFT_CANDIDATES), dtype=torch.int64)
        ids[:, 0] = pos + 1
        probs = torch.zeros((batch, DRAFT_CANDIDATES), dtype=torch.float32)
        probs[:, 0] = 1.0
        block.retain(
            state, pos,
            {"support_ids": ids, "support_probabilities": probs, "valid": torch.ones((batch, 1), dtype=torch.bool)},
            torch.tensor([pos + 1, pos + 1], dtype=torch.int64),
        )
    active = torch.tensor([True, True], dtype=torch.bool)
    limits = torch.tensor([3, 2], dtype=torch.int32)
    support_ids, support_probs = block.finish(state, drafts, None, valid, sampled, active, limits)
    assert support_ids.shape == (batch, depth, DRAFT_CANDIDATES)
    assert support_probs.shape == (batch, depth, DRAFT_CANDIDATES)
    assert torch.equal(drafts[:, active_depth:], torch.zeros((batch, depth - active_depth), dtype=torch.int64))
    assert torch.equal(valid[:, active_depth:], torch.zeros((batch, depth - active_depth), dtype=torch.bool))
    assert torch.equal(support_ids[:, active_depth:], torch.zeros((batch, depth - active_depth, DRAFT_CANDIDATES), dtype=torch.int64))
    assert torch.equal(support_probs[:, active_depth:, 0], torch.ones((batch, depth - active_depth), dtype=torch.float32))
    assert torch.equal(support_probs[:, active_depth:, 1:], torch.zeros((batch, depth - active_depth, DRAFT_CANDIDATES - 1), dtype=torch.float32))


def test_sparse_verification_keeps_compact_target_logits_disabled_and_triton_commit_routes_logprobs():
    """Sparse vocabulary_top_k verification keeps full [B, W, local_v] logits while _run_logprobs supports compact."""
    from hyperflare_recipes.components.parallel_draft import PreparedParallelDraftRound
    from hyperflare_recipes.components.speculation import PreparedSpeculativeStateCommit

    # 1. Verify PreparedTarget disables compact_logits when vocabulary_parallel=True (used by sparse_verification).
    tokens, b, w, hidden_size, vocab = 4, 2, 4, 16, 32
    owner = SimpleNamespace(
        inputs=SimpleNamespace(
            row_slot_ids=torch.tensor([0, 1], dtype=torch.int32),
            row_generations=torch.tensor([1, 2], dtype=torch.int64),
            live_rows=torch.tensor([2], dtype=torch.int32),
        ),
        requests=_dummy_requests(capacity=4, vocab=vocab),
        pool=SimpleNamespace(reserved_region=lambda _n: torch.zeros((4, 1), dtype=torch.int64), gdn={}),
        context=128,
        target_weights=SimpleNamespace(
            geometry=SimpleNamespace(hidden_size=hidden_size, linear_num_key_heads=4),
            shard=SimpleNamespace(world_size=1),
        ),
        weights=SimpleNamespace(config=SimpleNamespace(draft=SimpleNamespace())),
        previous_accepted=torch.ones((4,), dtype=torch.int32),
        qsa_gather_runtime=None,
        cache=None, rotary=None, table=None, completion=None, frame=None, sequence=None,
        max_cache_pages=4, records=None, examples={}, decoders=[],
    )
    metadata = SimpleNamespace(
        token_ids=torch.zeros((tokens,), dtype=torch.int64),
        starts=torch.zeros((b,), dtype=torch.int64),
        lengths=torch.tensor([2, 2], dtype=torch.int32),
        query_start_loc=torch.tensor([0, 2, 4], dtype=torch.int32),
        max_query_tokens=1,
        sample_indices=torch.tensor([0, 1, 1, 1, 2, 3, 3, 3], dtype=torch.int64),
    )
    scratch = SimpleNamespace(
        rows=lambda t, s: SimpleNamespace(logits=torch.zeros((s, vocab)), local_logits=torch.zeros((s, vocab)), sample_hidden=torch.zeros((s, hidden_size))),
        logits=torch.zeros((b * w, vocab)),
        local_logits=torch.zeros((b * w, vocab)),
        sample_hidden=torch.zeros((b * w, hidden_size)),
    )

    class _FakeTokenState:
        def __init__(self, *_a, **_kw):
            self.history = torch.zeros((b, 2), dtype=torch.int64)
        def prepare(self):
            pass

    class _FakePreparedDecoder:
        def __init__(self, _w, sc, *_a, vocabulary_parallel=False, **_kw):
            self.scratch = sc
            self.auxiliary = None
            self.local_logits = getattr(sc, "local_logits", None)
            self.vocabulary_parallel = vocabulary_parallel
        def capture_context(self, *_a, **_kw):
            pass

    with (
        patch("hyperflare_recipes.recipes.qwen38.dflash.PreparedTokenState", _FakeTokenState),
        patch("hyperflare_recipes.recipes.qwen38.dflash.PreparedDecoder", _FakePreparedDecoder),
    ):
        vp_target = PreparedTarget(
            owner, scratch, metadata, session=None, name="vp", workspace=None, mode="verify",
            vocabulary_parallel=True, compact_logits=True,
        )
    assert vp_target.compact_logits is False
    assert vp_target.forward.vocabulary_parallel is True
    assert vp_target.local_logits.shape == (b * w, vocab)

    # 2. Verify PreparedSpeculativeStateCommit._run_logprobs delegates to _publish_logprobs for compact logits.
    calls = []
    commit = object.__new__(PreparedSpeculativeStateCommit)
    commit.records = torch.zeros((1, 2, 4), dtype=torch.int64)
    commit._replicated_compact_logits = True
    commit._batch = 2
    commit._width = 2
    commit._logprobs_requested = lambda _slots, _live: True
    commit.logprobs = SimpleNamespace(run=lambda g, **kw: calls.append((tuple(g.shape), kw)))
    compact_logits = torch.arange(3 * 5, dtype=torch.float32).view(3, 5)
    sample_indices = torch.tensor([0, 1, 2, 2], dtype=torch.int64)
    slots = torch.tensor([0, 1], dtype=torch.int32)
    gens = torch.tensor([1, 2], dtype=torch.int64)
    live = torch.tensor([2], dtype=torch.int32)
    commit._run_logprobs(compact_logits, slots, gens, live, sample_indices)
    assert len(calls) == 1 and calls[0][0] == (2, 2, 5)
    assert PreparedParallelDraftRound.sparse_verification is False
    assert PreparedParallelDraftRound.use_compact_target_logits is False


def test_sparse_verification_zero_proposal_capacity_supplies_inactive_support_and_emits_one_token():
    """Sparse verification with batch=1, width=6, target_token_capacity=1 (proposal_count=0) supplies inactive support and emits 1 token."""
    from hyperflare_recipes.components.draft_sampling import DRAFT_CANDIDATES
    from hyperflare_recipes.components.parallel_draft import PreparedParallelDraftRound
    from hyperflare_recipes.components.speculation import PreparedSpeculativeStateCommit, SpeculativeRngState
    from hyperflare_recipes.components.vocabulary_topk import PreparedSparseChainVerification

    batch, width, tokens, vocab = 1, 6, 1, 16
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    state = _dummy_requests(capacity=2, vocab=vocab, device=device)
    slots = torch.tensor([0], dtype=torch.int32, device=device)
    gens = state.generation[:1].clone()
    live = torch.tensor([1], dtype=torch.int32, device=device)
    limits = torch.tensor([1], dtype=torch.int32, device=device)

    round_op = object.__new__(PreparedParallelDraftRound)
    round_op.owner = SimpleNamespace(
        requests=state,
        inputs=SimpleNamespace(
            row_slot_ids=slots,
            row_generations=gens,
            live_rows=live,
            query_lengths=limits,
            page_tables=torch.zeros((2, 1), dtype=torch.int32, device=device),
            request_state_rows=torch.zeros((2, 1), dtype=torch.int64, device=device),
        ),
        pool=SimpleNamespace(
            backing=torch.zeros(1, device=device),
            memory_capacity=torch.tensor([16, 16], dtype=torch.int64, device=device),
            last_hidden=torch.zeros((2, 4), device=device),
        ),
        weights=SimpleNamespace(
            shard=SimpleNamespace(rank=0, world_size=1),
            config=SimpleNamespace(draft=SimpleNamespace(noise_token=0), text={"hidden_size": 4}),
        ),
        generation=state.generation.clone(),
        offset=torch.zeros((2,), dtype=torch.int64, device=device),
        block_size=width,
        logit_offset=0,
        completion=None,
    )
    round_op.batch = batch
    round_op.width = width
    round_op.target_token_capacity = tokens
    round_op.generate_proposals = True
    round_op.proposal_only = False
    round_op.vocabulary_parallel = False
    round_op.sparse_verification = True
    round_op.use_compact_target_logits = False
    round_op.proposal_block = None
    round_op.full_proposal = None

    class _FakeDraft:
        shortlist_output = False
        recurrent_only = True

        def __call__(self, _md):
            return None, None

    round_op.draft = _FakeDraft()
    round_op.shortlisted_selector = None
    round_op.selector = None
    round_op.markov = None
    round_op.validator = SimpleNamespace(
        page_tokens=16,
        validate=lambda: (torch.zeros(1, device=device), torch.ones((batch,), dtype=torch.bool, device=device)),
        begin=lambda _v, **_kw: SimpleNamespace(lengths=torch.ones((batch,), dtype=torch.int32, device=device)),
    )
    round_op.validation = lambda x: x
    round_op.context = None

    class _FakeDecoder:
        def __call__(self, _md):
            return (
                torch.zeros((batch * width, 4), dtype=torch.float32, device=device),
                torch.zeros((batch * width, vocab), dtype=torch.float32, device=device),
                None,
                None,
            )

        def commit(self, *_a, **_kw):
            pass

    round_op.decoder = _FakeDecoder()

    target_ids = torch.zeros((batch, width, 4), dtype=torch.int64, device=device)
    target_ids[:, :, 0] = 3
    target_probs = torch.zeros((batch, width, 4), dtype=torch.float32, device=device)
    target_probs[:, :, 0] = 1.0
    target_valid = torch.zeros((batch, width), dtype=torch.bool, device=device)
    target_valid[:, 0] = True

    seen_support = {}
    rng = SpeculativeRngState.allocate(device, capacity=state.capacity)
    rng.generation.copy_(state.generation)
    if device.type == "cuda":
        real_verify = PreparedSparseChainVerification(
            torch.zeros((batch, width - 1, DRAFT_CANDIDATES), dtype=torch.int64, device=device),
            torch.zeros((batch, width - 1, DRAFT_CANDIDATES), dtype=torch.float32, device=device),
            torch.zeros((batch, width - 1), dtype=torch.int64, device=device),
            target_ids,
            target_probs,
            state,
            slots,
            gens,
            live,
            rng=rng,
            draft_valid=torch.zeros((batch, width - 1), dtype=torch.bool, device=device),
            target_valid=target_valid,
            token_limits=limits,
        )
        real_verify.prepare()
        real_verify.functional()
        verify_op = real_verify
    else:
        class _FakeSparseVerify:
            def run(self, d_ids, d_probs, drafts, t_ids, t_probs, *, draft_valid, target_valid, token_limits=None):
                assert d_ids is not None and d_probs is not None
                assert d_ids.shape == (batch, width - 1, DRAFT_CANDIDATES)
                assert d_probs.shape == (batch, width - 1, DRAFT_CANDIDATES)
                assert torch.equal(draft_valid, torch.zeros((batch, width - 1), dtype=torch.bool))
                seen_support["checked"] = True
                emitted = torch.full((batch, width), -1, dtype=torch.int64)
                emitted[:, 0] = t_ids[:, 0, 0]
                return SpeculativeAcceptance(
                    token_ids=emitted,
                    proposed_count=target_valid[:, 0].to(torch.int32),
                    accepted_drafts=torch.zeros((batch,), dtype=torch.int32),
                    offered_drafts=torch.zeros((batch,), dtype=torch.int32),
                    valid=target_valid[:, 0].clone(),
                    rng_increment=torch.ones((batch,), dtype=torch.int64),
                    survival=torch.full((batch, width - 1), -1.0, dtype=torch.float32),
                )

        verify_op = _FakeSparseVerify()

    class _FakeTarget:
        def run(self, _logits, _drafts, **_kw):
            return target_ids, target_probs, target_valid

    commit = PreparedSpeculativeStateCommit(
        state, SpeculativeAcceptance.allocate(batch, width, device),
        torch.zeros((batch, width), dtype=torch.int64, device=device), slots, gens, live,
        None, None, None, rng=rng, token_limits=limits,
    )
    round_op.operations = (_FakeTarget(), (), verify_op, commit)

    proposal = round_op.propose(advance_rng=False, probabilities=None)
    assert proposal.support_ids is not None and proposal.support_probabilities is not None
    assert proposal.support_ids.shape == (batch, width - 1, DRAFT_CANDIDATES)
    assert proposal.support_probabilities.shape == (batch, width - 1, DRAFT_CANDIDATES)
    assert torch.equal(proposal.support_ids, torch.zeros((batch, width - 1, DRAFT_CANDIDATES), dtype=torch.int64, device=device))
    assert torch.equal(proposal.support_probabilities[:, :, 0], torch.ones((batch, width - 1), dtype=torch.float32, device=device))
    assert torch.equal(proposal.valid, torch.zeros((batch, width - 1), dtype=torch.bool, device=device))

    _, acceptance, committed = round_op.verify(probabilities=None, proposal=proposal)
    assert acceptance.valid.tolist() == [True]
    assert acceptance.accepted_drafts.tolist() == [0]
    assert acceptance.token_ids[:, 0].tolist() == [3]
    assert committed.emitted_count.tolist() == [1]
    assert state.pending_token.tolist() == [3, 1]
    assert state.generated_tokens.tolist() == [1, 0]
    assert state.consumed_tokens.tolist() == [11, 10]
    assert state.error_code.tolist() == [0, 0]
    if device.type != "cuda":
        assert seen_support.get("checked") is True


# (requested flags, live rows, slots, rows that must be copied from the dense gather)
_GATHER_CASES = (
    ((0, 0, 0, 0), 2, (0, 1), ()),
    ((1, 0, 0, 0), 2, (0, 1), (0,)),
    ((1, 1, 0, 0), 2, (0, 1), (0, 1)),
    ((1, 1, 0, 0), 0, (0, 1), ()),
    ((1, 1, 0, 0), 2, (9, 1), (1,)),
)


def _requested_gather_kernel_cases():
    import triton

    from hyperflare_recipes.components.speculation import (
        _LOGPROB_GATHER_BLOCK,
        _requested_logit_row_gather,
    )

    batch, width, tokens, vocab = 2, 4, 5, 16
    sample_indices = torch.tensor([0, 1, 1, 1, 2, 3, 4, tokens + 4], dtype=torch.int64)
    for dtype in (torch.float32, torch.bfloat16):
        logits = torch.arange(tokens * vocab, dtype=torch.float32).view(tokens, vocab).to(dtype)
        expected = logits[sample_indices.clamp(0, tokens - 1)].view(batch, width, vocab)
        for requested, live, slots, copied in _GATHER_CASES:
            gathered = torch.full((batch, width, vocab), 7.0, dtype=dtype)
            _requested_logit_row_gather[(batch * width, triton.cdiv(vocab, _LOGPROB_GATHER_BLOCK))](
                logits, sample_indices, torch.tensor(requested, dtype=torch.int32),
                torch.tensor(slots, dtype=torch.int32), torch.tensor((live,), dtype=torch.int32),
                gathered, tokens, V=vocab, WIDTH=width, CAPACITY=4, BLOCK=_LOGPROB_GATHER_BLOCK,
            )
            for row in range(batch):
                if row in copied:
                    assert torch.equal(gathered[row], expected[row])
                else:
                    assert (gathered[row] == 7.0).all()


if __name__ == "__main__":
    _requested_gather_kernel_cases()
