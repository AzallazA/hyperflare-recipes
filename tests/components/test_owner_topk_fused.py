# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Bit-exact CPU oracle tests for fused ``flare::owner_topk_fused`` and ``PreparedOwnerTopK``."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components import owner_topk
from hyperflare_recipes.components.owner_topk import (
    PreparedOwnerTopK,
    _ordered_key_cpu,
    owner_topk_fused,
)
from hyperflare_recipes.recipes.kimi31.indexer import SharedBuffers


def _original_6kernel_oracle(
    indices: torch.Tensor,
    scores: torch.Tensor,
    counts: torch.Tensor | None,
    active: torch.Tensor,
    rank: int,
    *,
    rows: int,
    owner_rows: int,
    world: int,
    local_topk: int,
    topk: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Step-by-step reference of the original 6-kernel pipeline:
    _owner_candidates(_counted) -> _count -> _unpack -> _radix_cutoff_counts -> _emit -> _encode_owned_rows.
    """
    width = world * local_topk
    score_bits_src = scores.contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF

    # Step 1: _owner_candidates / _owner_candidates_counted
    packed_bits = torch.full((owner_rows, width), 0xFF800000, dtype=torch.int64)
    packed_ids = torch.full((owner_rows, width), -1, dtype=torch.int32)
    owner_active = torch.zeros((owner_rows,), dtype=torch.bool)
    for r in range(owner_rows):
        g_row = rank * owner_rows + r
        is_act = g_row < rows and bool(active[g_row].item())
        owner_active[r] = is_act
        if not is_act:
            continue
        for c in range(width):
            if counts is not None:
                peer = c // local_topk
                off = c % local_topk
                cnt = max(0, min(int(counts[r, peer].item()), local_topk))
                live = off < cnt
            else:
                live = True
            if live:
                packed_ids[r, c] = indices[r, c]
                packed_bits[r, c] = score_bits_src[r, c]

    # Step 2 & 3: PreparedCandidateRows (_count + _unpack)
    unpacked_bits = torch.full((owner_rows, width), 0xFF800000, dtype=torch.int64)
    unpacked_ids = torch.full((owner_rows, width), -1, dtype=torch.int32)
    lengths = torch.zeros((owner_rows,), dtype=torch.int32)
    for r in range(owner_rows):
        if not bool(owner_active[r].item()):
            lengths[r] = 0
            continue
        row_ids = packed_ids[r]
        row_bits = packed_bits[r]
        valid = row_ids >= 0
        nonfinite = (row_bits & 0x7FFFFFFF) >= 0x7F800000
        malformed = (row_ids < 0) & ((row_ids != -1) | (row_bits != 0xFF800000))
        total = int(valid.sum().item())
        exc = int(((valid & nonfinite) | malformed).sum().item())
        if total <= topk and exc == 0:
            unpacked_ids[r, :total] = row_ids[valid]
            unpacked_bits[r, :total] = row_bits[valid]
            lengths[r] = total
        else:
            unpacked_ids[r] = row_ids
            unpacked_bits[r] = row_bits
            lengths[r] = width

    # Step 4 & 5: PreparedOrderedRowTopK (_radix_cutoff_counts + _emit)
    selected_ids = torch.full((owner_rows, topk), -1, dtype=torch.int32)
    for r in range(owner_rows):
        length = int(lengths[r].item())
        if length <= topk:
            if length > 0:
                selected_ids[r, :length] = torch.clamp(unpacked_ids[r, :length], min=-1)
        else:
            keys = _ordered_key_cpu(unpacked_bits[r, :length])
            sorted_keys, _ = torch.sort(keys, descending=True)
            cutoff = int(sorted_keys[topk - 1].item())
            gt = keys > cutoff
            eq = keys == cutoff
            needed = topk - int(gt.sum().item())
            tie_prefix = torch.cumsum(eq.to(torch.int32), dim=0)
            accepted = gt | (eq & (tie_prefix <= needed))
            chosen = unpacked_ids[r, :length][accepted]
            selected_ids[r, : int(chosen.numel())] = torch.where(chosen >= 0, chosen, -1)

    # Step 6: _encode_owned_rows
    send_bf16 = torch.zeros((rows, topk * 4), dtype=torch.bfloat16)
    for g_row in range(rows):
        local_row = g_row - rank * owner_rows
        if 0 <= local_row < owner_rows:
            row_u8 = selected_ids[local_row].view(torch.uint8).reshape(topk * 4)
            send_bf16[g_row].copy_(row_u8.to(torch.float32).to(torch.bfloat16))

    return selected_ids, send_bf16


def _build_adversarial_inputs(
    *, owner_rows: int, world: int, local_topk: int, seed: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Construct adversarial candidate rows exercising every bit-exact edge case."""
    torch.manual_seed(seed)
    width = world * local_topk
    indices = torch.randint(0, 1_000_000, (owner_rows, width), dtype=torch.int32)
    scores = torch.randn((owner_rows, width), dtype=torch.float32)

    # Row 0: 0 valid entries (all canonical (-1, -inf))
    if owner_rows >= 1:
        indices[0].fill_(-1)
        scores[0].fill_(-float("inf"))

    # Row 1: ordinary underfull row (< K valid, canonical padding scattered throughout)
    if owner_rows >= 2:
        indices[1].fill_(-1)
        scores[1].fill_(-float("inf"))
        n_valid = min(local_topk // 2 + 3, width)
        pos = torch.linspace(0, width - 1, n_valid).long()
        indices[1, pos] = torch.arange(100, 100 + n_valid, dtype=torch.int32)
        scores[1, pos] = torch.randn(n_valid)

    # Row 2: heavy cutoff ties + duplicate scores across all peers
    if owner_rows >= 3:
        scores[2].fill_(0.25)
        scores[2, ::7] = 1.5
        scores[2, 1::11] = -0.5

    # Row 3: exceptional float bit patterns (+qNaN, -qNaN, +inf, -inf, +0.0, -0.0, subnormals)
    if owner_rows >= 4:
        bits = scores[3].view(torch.int32)
        bits[0] = 0x7FC00001  # +qNaN payload 1
        bits[1] = -0x003FFFFF  # -qNaN
        bits[2] = 0x7F800000  # +inf
        bits[3] = -0x00800000  # -inf
        bits[4] = 0x00000000  # +0.0
        bits[5] = -0x80000000  # -0.0
        bits[6] = 0x00000001  # +min_subnormal
        bits[7] = -0x7FFFFFFF  # -min_subnormal
        # Underfull count with NaN score must trigger non-compact path
        indices[3, 8:] = -1
        scores[3, 8:] = -float("inf")

    # Row 4: malformed negative ID padding (id=-2 with -inf, and id=-1 with finite score 0.0)
    if owner_rows >= 5:
        indices[4].fill_(-1)
        scores[4].fill_(-float("inf"))
        indices[4, 0:5] = torch.tensor([10, 20, -2, -1, 30], dtype=torch.int32)
        scores[4, 0:5] = torch.tensor([1.0, 2.0, -float("inf"), 0.0, 3.0], dtype=torch.float32)

    # Row 5: all identical cutoff bits (0x3F800000 == 1.0)
    if owner_rows >= 6:
        scores[5].fill_(1.0)

    return indices.contiguous(), scores.contiguous()


@pytest.mark.parametrize("world", (2, 3, 4))
@pytest.mark.parametrize("topk", (512, 2048))
@pytest.mark.parametrize("use_counts", (False, True))
def test_owner_topk_fused_bit_exact_vs_original_oracle(
    world: int, topk: int, use_counts: bool
):
    """Verify owner_topk_fused matches the original 6-kernel pipeline bit-for-bit on K=512 & K=2048."""
    # Choose rows not divisible by world to exercise partial tail ownership on last rank.
    owner_rows = 7
    rows = world * owner_rows - 1
    active = torch.ones((rows,), dtype=torch.bool)
    active[rows - 1] = False  # Inactive row on last rank
    if rows > 6:
        active[6] = False  # Inactive row on rank 0

    indices, scores = _build_adversarial_inputs(
        owner_rows=owner_rows, world=world, local_topk=topk, seed=4740 + world * 100 + topk
    )
    counts = (
        torch.randint(-2, topk + 5, (owner_rows, world), dtype=torch.int32).contiguous()
        if use_counts
        else None
    )

    for r in range(world):
        rank_t = torch.tensor([r], dtype=torch.int64)
        exp_ids, exp_send = _original_6kernel_oracle(
            indices,
            scores,
            counts,
            active,
            r,
            rows=rows,
            owner_rows=owner_rows,
            world=world,
            local_topk=topk,
            topk=topk,
        )

        # 1. Raw int32 mode (encode_bf16=False)
        out_raw = torch.empty((owner_rows, topk), dtype=torch.int32)
        owner_topk_fused(
            indices,
            scores,
            counts,
            active,
            rank_t,
            out_raw,
            rows=rows,
            owner_rows=owner_rows,
            world=world,
            local_topk=topk,
            topk=topk,
            encode_bf16=False,
        )
        assert torch.equal(out_raw, exp_ids)

        # 2. Fused BF16-encoded broadcast tx_buf mode (encode_bf16=True)
        out_send = torch.full((rows, topk * 4), 123.0, dtype=torch.bfloat16)
        owner_topk_fused(
            indices,
            scores,
            counts,
            active,
            rank_t,
            out_send,
            rows=rows,
            owner_rows=owner_rows,
            world=world,
            local_topk=topk,
            topk=topk,
            encode_bf16=True,
        )
        assert torch.equal(out_send.view(torch.uint16), exp_send.view(torch.uint16))


@pytest.mark.parametrize("world", (2, 3, 4))
def test_prepared_owner_topk_fused_multi_rank_end_to_end(monkeypatch, world: int):
    """End-to-end multi-rank PreparedOwnerTopK with fused op + BF16 AllReduce sum matches oracle."""
    topk = 512
    rows = 10
    owner_rows = -(-rows // world)
    torch.manual_seed(9000 + world)
    per_rank_ids = [torch.randint(-1, 50_000, (rows, topk), dtype=torch.int32) for _ in range(world)]
    per_rank_scores = [torch.randn((rows, topk), dtype=torch.float32) for _ in range(world)]
    for r in range(world):
        per_rank_scores[r] = torch.where(per_rank_ids[r] >= 0, per_rank_scores[r], -float("inf"))
    active = torch.tensor([True] * (rows - 1) + [False], dtype=torch.bool)

    # Assemble rank-major staged candidates per owner rank.
    staged_ids_by_rank = []
    staged_scores_by_rank = []
    for owner in range(world):
        start = owner * owner_rows
        end = min(rows, start + owner_rows)
        s_ids = torch.full((owner_rows, world * topk), -1, dtype=torch.int32)
        s_sc = torch.full((owner_rows, world * topk), -float("inf"), dtype=torch.float32)
        for p in range(world):
            if end > start:
                s_ids[: end - start, p * topk : (p + 1) * topk] = per_rank_ids[p][start:end]
                s_sc[: end - start, p * topk : (p + 1) * topk] = per_rank_scores[p][start:end]
        staged_ids_by_rank.append(s_ids.contiguous())
        staged_scores_by_rank.append(s_sc.contiguous())

    # Capture each rank's BF16 send buffer from fused PreparedOwnerTopK, sum them, and decode.
    rank_sends: list[torch.Tensor] = []

    class _FakeStage:
        def __init__(self, local_indices, local_scores, *, runtime, **_kw):
            self.local_indices = local_indices
            self.local_scores = local_scores
            self.counts = None
            self._rank = runtime.rank

        def functional(self, *, session):
            return self

        def __call__(self, *_a, **_kw):
            return staged_ids_by_rank[self._rank], staged_scores_by_rank[self._rank]

    class _FakeAllReduce:
        def __init__(self, send, received, **_kw):
            self.received = received

        def functional(self, *, session):
            return self

        def __call__(self, send):
            rank_sends.append(send.clone())
            return send

    monkeypatch.setattr(owner_topk, "PreparedCandidateOwnerStage", _FakeStage)
    monkeypatch.setattr("hyperflare_recipes.components.row_ownership.PreparedAllReduce", _FakeAllReduce)

    owners = []
    for r in range(world):
        rt = SimpleNamespace(world_size=world, rank=r)
        op = PreparedOwnerTopK(
            per_rank_ids[r],
            per_rank_scores[r],
            active,
            torch.tensor([r], dtype=torch.int64),
            torch.empty((rows, topk), dtype=torch.int32),
            owner_runtime=rt,
            reduction_runtime=rt,
            session=None,
            coordinator=None,
            name=f"fused_test_r{r}",
            buffers=SharedBuffers({}, "cpu"),
        )
        assert op.use_fused is True
        assert op.candidates is None
        assert op.fold is None
        owners.append(op.functional(session=None))

    for r in range(world):
        owners[r](per_rank_ids[r], per_rank_scores[r], active)

    assert len(rank_sends) == world
    # Exact BF16 sum across all ranks reconstructs every byte of every row bit-identically.
    summed = torch.zeros_like(rank_sends[0], dtype=torch.float32)
    for s in rank_sends:
        summed += s.float()
    decoded = summed.to(torch.uint8).contiguous().view(torch.int32).reshape(rows, topk)

    # Compare against oracle per-row output across all owner ranks.
    expected = torch.full((rows, topk), -1, dtype=torch.int32)
    for r in range(world):
        exp_ids, _ = _original_6kernel_oracle(
            staged_ids_by_rank[r],
            staged_scores_by_rank[r],
            None,
            active,
            r,
            rows=rows,
            owner_rows=owner_rows,
            world=world,
            local_topk=topk,
            topk=topk,
        )
        start = r * owner_rows
        end = min(rows, start + owner_rows)
        if end > start:
            expected[start:end] = exp_ids[: end - start]

    assert torch.equal(decoded, expected)


def test_owner_topk_fused_meta_fake_tracing():
    """Verify flare::owner_topk_fused has a valid register_fake for TorchInductor/Dynamo tracing."""
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        indices = torch.empty((4, 1536), dtype=torch.int32)
        scores = torch.empty((4, 1536), dtype=torch.float32)
        active = torch.empty((12,), dtype=torch.bool)
        rank = torch.empty((1,), dtype=torch.int64)
        out = torch.empty((12, 2048), dtype=torch.bfloat16)
        owner_topk_fused(
            indices,
            scores,
            None,
            active,
            rank,
            out,
            rows=12,
            owner_rows=4,
            world=3,
            local_topk=512,
            topk=512,
            encode_bf16=True,
        )
        assert tuple(out.shape) == (12, 2048)
        assert out.dtype == torch.bfloat16
