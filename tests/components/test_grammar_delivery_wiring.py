# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Tests for shared asynchronous grammar delivery wiring across recipe components."""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components.grammar_delivery import attach_recipe_grammar_delivery


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="set FLARE_RUN_CUDA_TESTS=1 to run live CUDA grammar delivery component tests",
)
def test_cuda_vocabulary_topk_and_softmax_async_grammar_masks():
    from hyperflare_recipes.components.speculation import (
        PreparedSpeculativeCommit,
        SpeculativeAcceptance,
    )
    from hyperflare_recipes.components.vocabulary_sampling import PreparedVocabularySoftmax
    from hyperflare_recipes.components.vocabulary_topk import PreparedVocabularyTopKDistributions
    from ignition.components.completion import CompletionOutputs, VECTOR_TOKENS_FIELD
    from ignition.components.grammar_delivery import (
        publish_single_token_grammar_proposals,
        track_capture_grammar_delivery,
    )
    from ignition.components.sampling import DeviceRequestState, RequestAdmission

    device = torch.device("cuda", 0)
    capacity, vocab, batch, width = 4, 128, 2, 3
    frame = torch.zeros((1,), dtype=torch.int32, device=device)
    sequence = torch.tensor([17], dtype=torch.int64, device=device)
    requests = DeviceRequestState.allocate(device, vocab_size=vocab, capacity=capacity)
    completion = CompletionOutputs.allocate((2, capacity, VECTOR_TOKENS_FIELD + 8), device=device)
    fake_cfg = SimpleNamespace(speculative_round_shapes=((2, 3, 6), (4, 1, 4)))
    gd = attach_recipe_grammar_delivery(requests, fake_cfg, completion, frame=frame)
    try:
        assert requests.grammar_delivery is gd
        assert gd.max_packed_rows == 6
        assert gd.commit_token_capacity == 8
        assert gd.readiness_interval == 0
        assert gd.timings is not None

        # Admit two live slots: slot 0 uses async per-row masks, slot 1 stays unconstrained (row_mask_index = -1).
        for slot in (0, 1):
            requests.admit(
                slot,
                RequestAdmission(
                    generation=slot + 1,
                    seed=100 + slot,
                    temperature=1.0,
                    top_p=1.0,
                    min_p=0.0,
                    top_k=4,
                    repetition_penalty=1.0,
                    presence_penalty=0.0,
                    frequency_penalty=0.0,
                    max_new_tokens=16,
                    eos_token_ids=(),
                ),
                [1, 2],
                consumed_tokens=2,
            )

        slots = torch.tensor([0, 1], dtype=torch.int32, device=device)
        generations = torch.tensor([1, 2], dtype=torch.int64, device=device)
        live_rows = torch.tensor([2], dtype=torch.int32, device=device)
        drafts = torch.tensor([[10, 20], [30, 40]], dtype=torch.int64, device=device)
        limits = torch.tensor([3, 3], dtype=torch.int32, device=device)
        row_offsets = torch.tensor([0, 3], dtype=torch.int32, device=device)

        # Configure compact async masks for lane 0 packed rows 0, 1, 2 -> only tokens 5, 67, 100 respectively.
        # Lane 1 packed rows 3, 4, 5 stay -1 (unconstrained fast path).
        gd.row_mask_index.fill_(-1)
        gd.row_mask_index[0] = 0
        gd.row_mask_index[1] = 1
        gd.row_mask_index[2] = 2
        gd.masks.zero_()
        for r, allowed_tok in enumerate((5, 67, 100)):
            gd.masks[r, allowed_tok // 32] = 1 << (allowed_tok % 32)

        # High decoy logits at token 0 everywhere, moderate logits at allowed tokens.
        logits = torch.full((batch, width, vocab), -4.0, dtype=torch.bfloat16, device=device)
        logits[:, :, 0] = 8.0
        logits[0, 0, 5] = 2.0
        logits[0, 1, 67] = 2.0
        logits[0, 2, 100] = 2.0
        logits[1, :, 42] = 10.0

        # 1. PreparedVocabularyTopKDistributions auto-inherits requests.grammar_delivery and waits on grammar_ready.
        topk = PreparedVocabularyTopKDistributions(
            logits,
            requests,
            slots,
            generations,
            live_rows,
            drafts,
            start=0,
            runtime=None,
            session=None,
            coordinator=None,
            name="test.topk",
            max_top_k=4,
            token_limits=limits,
            row_offsets=row_offsets,
        )
        assert topk.grammar_delivery is gd
        topk.prepare()
        topk.functional()
        with track_capture_grammar_delivery() as trace_topk:
            ids, probs, valid = topk.run(logits, drafts, token_limits=limits, row_offsets=row_offsets)
        assert gd.ready.cuda_event in trace_topk.freeze().waited_events
        assert valid.all().item()
        assert ids[0, 0, 0].item() == 5 and probs[0, 0, 0].item() == pytest.approx(1.0, abs=1e-4)
        assert ids[0, 1, 0].item() == 67 and probs[0, 1, 0].item() == pytest.approx(1.0, abs=1e-4)
        assert ids[0, 2, 0].item() == 100 and probs[0, 2, 0].item() == pytest.approx(1.0, abs=1e-4)
        # Unconstrained lane 1 uses BF16 fast path and picks token 42 across all 3 positions.
        assert ids[1, :, 0].tolist() == [42, 42, 42]

        # 2. PreparedVocabularySoftmax target verification auto-inherits requests.grammar_delivery and enforces masks.
        # Full-softmax requires top_k <= 0 (unfiltered vocabulary).
        requests.top_k[:2].fill_(-1)
        probs_buf = torch.empty((batch, width, vocab), dtype=torch.float32, device=device)
        valid_buf = torch.empty((batch, width), dtype=torch.bool, device=device)
        vp = PreparedVocabularySoftmax(
            logits,
            probs_buf,
            valid_buf,
            requests,
            slots,
            generations,
            live_rows,
            drafts,
            start=0,
            runtime=None,
            session=None,
            coordinator=None,
            name="test.vp_target",
            token_limits=limits,
            row_offsets=row_offsets,
        )
        assert vp.grammar_delivery is gd
        vp.prepare()
        vp.functional(session=None)
        with track_capture_grammar_delivery() as trace_vp:
            vp_probs, vp_valid, _ = vp.run(logits, drafts, token_limits=limits, row_offsets=row_offsets)
        assert gd.ready.cuda_event in trace_vp.freeze().waited_events
        assert vp_valid.all().item()
        assert vp_probs[0, 0].argmax().item() == 5 and vp_probs[0, 0, 0].item() == 0.0
        assert vp_probs[0, 1].argmax().item() == 67 and vp_probs[0, 1, 0].item() == 0.0
        assert vp_probs[0, 2].argmax().item() == 100 and vp_probs[0, 2, 0].item() == 0.0
        assert vp_probs[1, 0].argmax().item() == 42

        # 3. PreparedVocabularySoftmax proposal mode (tokens != None) opts out of grammar delivery.
        vp_proposal = PreparedVocabularySoftmax(
            logits[:, : width - 1].contiguous(),
            torch.empty((batch, width - 1, vocab), dtype=torch.float32, device=device),
            torch.empty((batch, width - 1), dtype=torch.bool, device=device),
            requests,
            slots,
            generations,
            live_rows,
            drafts,
            start=0,
            runtime=None,
            session=None,
            coordinator=None,
            name="test.vp_proposal",
            seeds=torch.zeros((batch,), dtype=torch.int64, device=device),
            offsets=torch.zeros((batch,), dtype=torch.int64, device=device),
            tokens=drafts,
            token_limits=limits,
        )
        assert vp_proposal.grammar_delivery is None

        # 4. PreparedSpeculativeCommit auto-records depth-1 commit carryover into gd, and supports opt-out.
        acceptance = SpeculativeAcceptance(
            token_ids=torch.tensor([[5, 67, 100], [42, 43, 44]], dtype=torch.int64, device=device),
            proposed_count=torch.tensor([2, 1], dtype=torch.int32, device=device),
            accepted_drafts=torch.tensor([1, 0], dtype=torch.int32, device=device),
            offered_drafts=torch.tensor([2, 2], dtype=torch.int32, device=device),
            valid=torch.tensor([True, True], dtype=torch.bool, device=device),
            rng_increment=torch.zeros((batch,), dtype=torch.int64, device=device),
            survival=torch.ones((batch, width - 1), dtype=torch.float32, device=device),
        )
        candidates = torch.tensor([[1, 5, 67], [2, 42, 43]], dtype=torch.int64, device=device)
        requests.pending_token[0] = 1
        requests.pending_token[1] = 2
        commit_opt_out = PreparedSpeculativeCommit(
            requests,
            acceptance,
            candidates,
            slots,
            generations,
            live_rows,
            completion,
            frame,
            sequence,
            logits=logits,
            token_limits=limits,
            grammar_delivery=False,
        )
        assert commit_opt_out.grammar_delivery is None
        commit = PreparedSpeculativeCommit(
            requests,
            acceptance,
            candidates,
            slots,
            generations,
            live_rows,
            completion,
            frame,
            sequence,
            logits=logits,
            token_limits=limits,
        )
        assert commit.grammar_delivery is gd
        commit.prepare()
        commit.functional(session=None)
        commit(logits, acceptance=acceptance, inputs=candidates, token_limits=limits)
        torch.cuda.synchronize(device)
        assert gd.last_commit_seq[0].item() == 17
        assert gd.last_emitted_count[0].item() == 2
        assert gd.last_emitted_tokens[0, :3].tolist() == [5, 67, -1]
        assert gd.last_commit_seq[1].item() == 17
        assert gd.last_emitted_count[1].item() == 1
        assert gd.last_emitted_tokens[1, :2].tolist() == [42, -1]

        # 5. publish_single_token_grammar_proposals records publish trace cleanly.
        with track_capture_grammar_delivery() as trace_pub:
            publish_single_token_grammar_proposals(requests, slots, generations, live_rows, sequence)
        torch.cuda.synchronize(device)
        assert int(gd.mailbox.device_view.data_ptr()) in trace_pub.freeze().published_mailboxes
        assert gd.mailbox.host_view[-1].item() == 17
    finally:
        gd.close()
