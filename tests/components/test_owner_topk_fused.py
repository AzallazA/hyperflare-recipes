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
    """Verify flare::owner_topk_fused and flare::owned_row_allgather have valid register_fake for Dynamo."""
    from torch._subclasses.fake_tensor import FakeTensorMode
    from hyperflare_recipes.components.row_ownership import _owned_row_allgather_op

    with FakeTensorMode():
        indices = torch.empty((4, 1536), dtype=torch.int32)
        scores = torch.empty((4, 1536), dtype=torch.float32)
        active = torch.empty((12,), dtype=torch.bool)
        rank = torch.empty((1,), dtype=torch.int64)
        out_bf16 = torch.empty((12, 2048), dtype=torch.bfloat16)
        owner_topk_fused(
            indices,
            scores,
            None,
            active,
            rank,
            out_bf16,
            rows=12,
            owner_rows=4,
            world=3,
            local_topk=512,
            topk=512,
            encode_bf16=True,
            group_records=0,
        )
        assert tuple(out_bf16.shape) == (12, 2048)
        assert out_bf16.dtype == torch.bfloat16

        out_i32 = torch.empty((4, 512), dtype=torch.int32)
        owner_topk_fused(
            indices,
            scores,
            None,
            active,
            rank,
            out_i32,
            rows=12,
            owner_rows=4,
            world=3,
            local_topk=512,
            topk=512,
            encode_bf16=False,
            group_records=8,
        )
        assert tuple(out_i32.shape) == (4, 512)
        assert out_i32.dtype == torch.int32

        gathered = torch.empty((3, 4, 512), dtype=torch.int32)
        _owned_row_allgather_op(out_i32, gathered, [out_i32], 0)
        assert tuple(gathered.shape) == (3, 4, 512)
        assert gathered.dtype == torch.int32


@pytest.mark.parametrize("world", (2, 3, 4))
@pytest.mark.parametrize("topk,group_records", ((512, 8), (512, 16), (2048, 2)))
def test_owner_topk_fused_l2g_bit_exact_with_uneven_local_lengths(
    world: int, topk: int, group_records: int
):
    """Target C 2a: fused L2G inside owner_topk_fused matches explicit local_to_global + score mask bit-for-bit,
    including uneven per-rank local_lengths, garbage scores on negative IDs, ties, NaNs, and partial tails."""
    from hyperflare_recipes.recipes.deepseek41.dcp import local_to_global_dcp_index_tensor

    owner_rows = 6
    rows = world * owner_rows - 1  # Non-divisible tail
    active = torch.ones((rows,), dtype=torch.bool)
    active[rows - 1] = False
    if rows > 5:
        active[5] = False

    torch.manual_seed(7700 + world * 100 + topk + group_records)
    width = world * topk
    # Simulate uneven per-rank local_lengths differing by >= 128 tokens across ranks!
    per_peer_local_ids = []
    per_peer_local_scores = []
    for p in range(world):
        # Peer p has distinct max local index (uneven local_lengths across ranks).
        local_len_p = 1000 + p * 193
        ids_p = torch.randint(0, local_len_p, (owner_rows, topk), dtype=torch.int32)
        sc_p = torch.randn((owner_rows, topk), dtype=torch.float32)
        # Row 0: empty on all peers (all -1 with garbage finite/NaN scores!)
        ids_p[0].fill_(-1)
        sc_p[0].fill_(42.0)
        sc_p[0, 0] = float("nan")
        # Row 1: underfull with uneven counts per peer + negative IDs (-1 and -2) carrying garbage scores!
        ids_p[1].fill_(-1)
        sc_p[1].fill_(999.0)
        keep_p = (p + 1) * 17
        ids_p[1, :keep_p] = torch.arange(keep_p, dtype=torch.int32)
        sc_p[1, :keep_p] = torch.randn(keep_p)
        ids_p[1, keep_p] = -2
        sc_p[1, keep_p] = 123.45
        # Row 2: heavy cross-rank ties
        sc_p[2].fill_(0.5)
        sc_p[2, ::5] = 2.0
        # Row 3: valid entries with +inf / +qNaN / -0.0 + negative padding with finite score
        bits = sc_p[3].view(torch.int32)
        bits[0] = 0x7FC00001  # +qNaN
        bits[1] = 0x7F800000  # +inf
        bits[2] = -0x80000000  # -0.0
        ids_p[3, 10:20] = -1
        sc_p[3, 10:20] = 50.0
        per_peer_local_ids.append(ids_p)
        per_peer_local_scores.append(sc_p)

    # Staged local inputs (as TopKOwnerStageLaunch delivers them to the owner rank).
    staged_local_ids = torch.cat(per_peer_local_ids, dim=1).contiguous()
    staged_local_scores = torch.cat(per_peer_local_scores, dim=1).contiguous()

    # Reference: run local_to_global_dcp_index_tensor + score masking per rank BEFORE staging!
    ref_global_ids = torch.cat(
        [
            local_to_global_dcp_index_tensor(
                per_peer_local_ids[p],
                torch.tensor([p], dtype=torch.int64),
                world,
                group_records,
            )
            for p in range(world)
        ],
        dim=1,
    ).contiguous()
    ref_global_scores = torch.where(ref_global_ids >= 0, staged_local_scores, -float("inf")).contiguous()

    for r in range(world):
        rank_t = torch.tensor([r], dtype=torch.int64)
        exp_ids, exp_send = _original_6kernel_oracle(
            ref_global_ids,
            ref_global_scores,
            None,
            active,
            r,
            rows=rows,
            owner_rows=owner_rows,
            world=world,
            local_topk=topk,
            topk=topk,
        )

        out_raw = torch.empty((owner_rows, topk), dtype=torch.int32)
        owner_topk_fused(
            staged_local_ids,
            staged_local_scores,
            None,
            active,
            rank_t,
            out_raw,
            rows=rows,
            owner_rows=owner_rows,
            world=world,
            local_topk=topk,
            topk=topk,
            encode_bf16=False,
            group_records=group_records,
        )
        assert torch.equal(out_raw, exp_ids)

        out_send = torch.full((rows, topk * 4), 77.0, dtype=torch.bfloat16)
        owner_topk_fused(
            staged_local_ids,
            staged_local_scores,
            None,
            active,
            rank_t,
            out_send,
            rows=rows,
            owner_rows=owner_rows,
            world=world,
            local_topk=topk,
            topk=topk,
            encode_bf16=True,
            group_records=group_records,
        )
        assert torch.equal(out_send.view(torch.uint16), exp_send.view(torch.uint16))


@pytest.mark.parametrize("world", (2, 3, 4))
@pytest.mark.parametrize("divisible", (True, False))
def test_prepared_owner_topk_raw_int32_allgather_and_dcp_topk_end_to_end(
    monkeypatch, world: int, divisible: bool
):
    """Target C 2a+2b: PreparedDCPTopK + PreparedOwnerTopK with raw-int32 PCIeSmP2PAllGather
    skips external local_to_global, writes directly into out when rows % world == 0,
    and matches dcp_topk_merge_reference bit-for-bit across all ranks."""
    from hyperflare_recipes.recipes.deepseek41 import dcp as dcp_mod
    from hyperflare_recipes.recipes.deepseek41.dcp import (
        DCPShards,
        PreparedDCPTopK,
        dcp_topk_merge_reference,
    )

    topk = 512
    group_records = 8
    rows = world * 4 if divisible else world * 4 - 1
    owner_rows = -(-rows // world)
    torch.manual_seed(9500 + world * 10 + int(divisible))

    per_rank_local_ids = []
    per_rank_local_scores = []
    for r in range(world):
        ids_r = torch.randint(-1, 2000 + r * 256, (rows, topk), dtype=torch.int32)
        sc_r = torch.randn((rows, topk), dtype=torch.float32)
        # Put non-inf garbage on negative IDs to verify fused L2G masks them identically.
        sc_r = torch.where(ids_r >= 0, sc_r, torch.full_like(sc_r, 99.0))
        per_rank_local_ids.append(ids_r)
        per_rank_local_scores.append(sc_r)
    active = torch.ones((rows,), dtype=torch.bool)
    active[rows - 1] = False

    # Build exact rank-major staged LOCAL inputs per owner rank.
    staged_ids_by_rank = []
    staged_scores_by_rank = []
    for owner in range(world):
        start = owner * owner_rows
        end = min(rows, start + owner_rows)
        s_ids = torch.full((owner_rows, world * topk), -1, dtype=torch.int32)
        s_sc = torch.full((owner_rows, world * topk), -float("inf"), dtype=torch.float32)
        for p in range(world):
            if end > start:
                s_ids[: end - start, p * topk : (p + 1) * topk] = per_rank_local_ids[p][start:end]
                s_sc[: end - start, p * topk : (p + 1) * topk] = per_rank_local_scores[p][start:end]
        staged_ids_by_rank.append(s_ids.contiguous())
        staged_scores_by_rank.append(s_sc.contiguous())

    # Collect every rank's raw int32 owner shard before replaying all_gather_to_dst.
    collected_shards: list[torch.Tensor | None] = [None] * world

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

    class _FakeSmP2PAllGather:
        SM_P2P_ALL_GATHER = True
        USES_DMA_COPY = False

        def __init__(self, rank: int):
            self.rank = rank
            self.world_size = world
            self.shard_capacity = owner_rows * topk * 4
            self.direct_dst_ptrs: list[int] = []

        def all_gather_to_dst(self, src: torch.Tensor, *, out: torch.Tensor):
            assert src.dtype == torch.int32
            assert out.dtype == torch.int32
            assert tuple(src.shape) == (owner_rows, topk)
            assert tuple(out.shape) == (world, owner_rows, topk)
            collected_shards[self.rank] = src.clone()
            self.direct_dst_ptrs.append(out.data_ptr())
            if all(s is not None for s in collected_shards):
                for p, shard in enumerate(collected_shards):
                    out[p].copy_(shard)
            return out

    # Fail loudly if external local_to_global_dcp_index_tensor is still invoked when fused L2G is active!
    def _forbid_external_l2g(*_a, **_kw):
        raise AssertionError("PreparedDCPTopK must fuse L2G inside owner_topk_fused instead of calling external L2G")

    monkeypatch.setattr(owner_topk, "PreparedCandidateOwnerStage", _FakeStage)
    monkeypatch.setattr(dcp_mod, "local_to_global_dcp_index_tensor", _forbid_external_l2g)

    ag_runtimes = [_FakeSmP2PAllGather(r) for r in range(world)]
    dcp_ops = []
    for r in range(world):
        owner_rt = SimpleNamespace(world_size=world, rank=r, max_rows=rows)
        shards = DCPShards.on(r, world, torch.device("cpu"))
        op = PreparedDCPTopK(
            rows,
            topk,
            group_records=group_records,
            shards=shards,
            owner_runtime=owner_rt,
            reduction_runtime=None,  # Must work with reduction_runtime=None when allgather_runtime is supplied!
            allgather_runtime=ag_runtimes[r],
            session=None,
            coordinator=None,
            name=f"dcp_ag_r{r}",
            device=torch.device("cpu"),
        )
        assert op.owner.allgather is not None
        assert op.owner.broadcast is None
        assert op.owner._encode_bf16 is False
        assert op.owner.converts_l2g is True
        dcp_ops.append(op)

    # Pass 1: every rank populates its raw int32 shard.
    for r in range(world):
        dcp_ops[r](per_rank_local_ids[r], per_rank_local_scores[r], active)
    # Pass 2: all shards are available; verify bit-exact output and zero-copy direct-to-out when divisible!
    outputs = []
    for r in range(world):
        dst = torch.full((rows, topk), -77, dtype=torch.int32)
        res = dcp_ops[r](per_rank_local_ids[r], per_rank_local_scores[r], active, out=dst)
        assert res is dst
        if divisible:
            # Direct-to-dst: all_gather_to_dst wrote straight into dst.view(world, owner_rows, topk)!
            assert ag_runtimes[r].direct_dst_ptrs[-1] == dst.data_ptr()
        outputs.append(res)

    # 1. Exact bit-for-bit equality (including input-column order) against _original_6kernel_oracle!
    from b12x.attention.dsa_indexer import local_to_global_dcp_index

    expected_oracle = torch.full((rows, topk), -1, dtype=torch.int32)
    for owner in range(world):
        start = owner * owner_rows
        end = min(rows, start + owner_rows)
        if end <= start:
            continue
        ref_g_ids = torch.cat(
            [
                local_to_global_dcp_index(
                    staged_ids_by_rank[owner][:, p * topk : (p + 1) * topk], p, world, group_records
                )
                for p in range(world)
            ],
            dim=1,
        )
        ref_g_sc = torch.where(ref_g_ids >= 0, staged_scores_by_rank[owner], -float("inf"))
        exp_owner_ids, _ = _original_6kernel_oracle(
            ref_g_ids,
            ref_g_sc,
            None,
            active,
            owner,
            rows=rows,
            owner_rows=owner_rows,
            world=world,
            local_topk=topk,
            topk=topk,
        )
        expected_oracle[start:end] = exp_owner_ids[: end - start]

    # 2. Exact selected-ID set match against dcp_topk_merge_reference (which sorts by descending score).
    expected_ref = dcp_topk_merge_reference(
        per_rank_local_ids,
        per_rank_local_scores,
        world_size=world,
        group_records=group_records,
        topk=topk,
    )
    expected_ref[rows - 1].fill_(-1)
    for r in range(world):
        assert torch.equal(outputs[r], expected_oracle)
        assert torch.equal(outputs[r].sort(dim=1).values, expected_ref.sort(dim=1).values)


def test_prepared_owner_topk_registers_warmup_and_prepare_kernel_finalizers(monkeypatch):
    """Audit HIGH #4 + 2b: CUDA PreparedOwnerTopK registers warmup_triton + _init_handles()
    and PreparedOwnedRowAllGather registers runtime.prepare_kernel on session before capture."""
    from hyperflare_recipes.components import row_ownership as ro_mod
    from ignition.preparation import triton as triton_prep

    finalizers: list[object] = []
    warmup_calls: list[tuple[object, tuple, dict]] = []
    init_handles_calls: list[bool] = []
    prepare_kernel_calls: list[bool] = []

    class _FakeCompiled:
        def _init_handles(self):
            init_handles_calls.append(True)

    def _spy_register_finalizer(session, cb, **_kw):
        finalizers.append((session, cb))

    def _spy_warmup_triton(kernel, args, grid, **opts):
        warmup_calls.append((kernel, grid, opts))
        return _FakeCompiled()

    class _FakeStage:
        def __init__(self, local_indices, local_scores, **_kw):
            self.local_indices = local_indices
            self.local_scores = local_scores
            self.counts = None

    class _FakeTensorMeta:
        def __init__(self, shape, dtype):
            self.shape = shape
            self.ndim = len(shape)
            self.dtype = dtype
            self.device = SimpleNamespace(type="cuda")

        def is_contiguous(self):
            return True

        def numel(self):
            n = 1
            for s in self.shape:
                n *= s
            return n

        def element_size(self):
            return torch.empty((), dtype=self.dtype).element_size()

        def data_ptr(self):
            return 4096

    class _FakeBuffers:
        def zeros(self, shape, dtype):
            return _FakeTensorMeta(tuple(shape), dtype)

    # Intercept torch.device("cuda") checks + torch.empty inside _warmup_fused_triton without touching any GPU.
    real_torch_device = torch.device
    real_torch_empty = torch.empty

    def _fake_device(arg):
        if getattr(arg, "type", None) == "cuda":
            return SimpleNamespace(type="cuda")
        return real_torch_device(arg)

    def _fake_empty(shape, *, dtype=None, device=None):
        if getattr(device, "type", None) == "cuda":
            return _FakeTensorMeta(tuple(shape), dtype)
        return real_torch_empty(shape, dtype=dtype, device=device)

    monkeypatch.setattr(owner_topk, "PreparedCandidateOwnerStage", _FakeStage)
    monkeypatch.setattr(owner_topk, "register_finalizer", _spy_register_finalizer)
    monkeypatch.setattr(ro_mod, "register_finalizer", _spy_register_finalizer)
    monkeypatch.setattr(triton_prep, "warmup_triton", _spy_warmup_triton)
    monkeypatch.setattr(torch, "device", _fake_device)
    monkeypatch.setattr(torch, "empty", _fake_empty)

    rows, topk, world = 64, 512, 3
    owner_rt = SimpleNamespace(world_size=world, rank=0)
    ag_rt = SimpleNamespace(
        world_size=world,
        rank=0,
        shard_capacity=22 * 512 * 4,
        all_gather_to_dst=lambda src, out=None: out,
        prepare_kernel=lambda: prepare_kernel_calls.append(True),
    )
    fake_session = object()
    op = PreparedOwnerTopK(
        _FakeTensorMeta((rows, topk), torch.int32),
        _FakeTensorMeta((rows, topk), torch.float32),
        _FakeTensorMeta((rows,), torch.bool),
        _FakeTensorMeta((1,), torch.int64),
        _FakeTensorMeta((rows, topk), torch.int32),
        owner_runtime=owner_rt,
        allgather_runtime=ag_rt,
        group_records=8,
        session=fake_session,
        coordinator=None,
        name="warm_test",
        buffers=_FakeBuffers(),
    )
    # Both prepare_kernel (for PCIeSmP2PAllGather) and _warmup_fused_triton (for _fused_owner_topk_kernel) registered!
    assert len(finalizers) == 2
    assert all(s is fake_session for s, _ in finalizers)
    for _, cb in finalizers:
        cb()
    assert prepare_kernel_calls == [True]
    assert len(warmup_calls) == 1
    kernel, grid, opts = warmup_calls[0]
    assert kernel is owner_topk._fused_owner_topk_kernel
    assert grid == (op.owner_rows,)
    assert opts["ROWS"] == 64
    assert opts["OWNER_ROWS"] == 22
    assert opts["WORLD"] == 3
    assert opts["LOCAL_TOPK"] == 512
    assert opts["WIDTH"] == 1536
    assert opts["K"] == 512
    assert opts["HAS_COUNTS"] is False
    assert opts["ENCODE_BF16"] is False
    assert opts["CONVERT_L2G"] is True
    assert opts["GROUP_RECS"] == 8
    assert opts["num_warps"] == 4
    assert opts["num_ctas"] == 1
    assert opts["num_stages"] == 3
    assert init_handles_calls == [True]
    assert op._compiled_fused is not None
