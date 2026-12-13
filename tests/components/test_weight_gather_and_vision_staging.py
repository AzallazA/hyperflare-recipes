# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU unit tests for weight_gather helpers, vision_staging, side_streams, and ReadinessTimings compat."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components import side_streams, weight_gather
from hyperflare_recipes.components.vision_staging import (
    PackedLayout,
    WeightStaging,
    map_tensors,
    pack_tree,
    stage_copies,
    tensor_leaves,
)
from hyperflare_recipes.components.weight_gather import (
    DS41AttentionWeightGatherer,
    PendingDS41WobGather,
    WeightGatherPolicy,
    _precompact_wob_config,
    _runtime_supports_all_gather_to_dst,
    _runtime_supports_direct_dst_targets,
    _runtime_supports_segmented_all_gather,
)


def test_weight_gather_policy_from_policy_and_helpers():
    default = WeightGatherPolicy.from_policy(None)
    assert default == WeightGatherPolicy()
    assert default.direct_dst_wg is False
    assert default.precompact_wob_mode == "off"
    assert default.unpack_evict_first is False
    assert WeightGatherPolicy.from_policy(default) is default

    nested = SimpleNamespace(
        prefill=SimpleNamespace(
            weight_prepack=False,
            direct_dst_wg=True,
            precompact_wob_mode="l0",
            unpack_evict_first=True,
        )
    )
    resolved = WeightGatherPolicy.from_policy(nested)
    assert resolved.weight_prepack is False
    assert resolved.direct_dst_wg is True
    assert resolved.precompact_wob_mode == "l0"
    assert resolved.unpack_evict_first is True
    assert resolved.phased_wg_l1_19 is True

    assert _precompact_wob_config("off", 20) == (frozenset(), False)
    assert _precompact_wob_config("", 20) == (frozenset(), False)
    assert _precompact_wob_config("l0", 20) == (frozenset({0}), True)
    assert _precompact_wob_config("l0", 0) == (frozenset(), True)
    assert _precompact_wob_config("hiprio", 20) == (frozenset(), True)
    assert _precompact_wob_config("all", 3) == (frozenset({0, 1, 2}), False)
    with pytest.raises(ValueError, match="precompact_wob_mode"):
        _precompact_wob_config("bogus", 20)

    assert _runtime_supports_direct_dst_targets(None) is False
    assert _runtime_supports_direct_dst_targets(SimpleNamespace(all_gather_to_dst_targets=lambda *a: None)) is True
    assert _runtime_supports_all_gather_to_dst(None) is False
    assert _runtime_supports_all_gather_to_dst(SimpleNamespace(all_gather_to_dst=lambda *a: None)) is True
    assert _runtime_supports_segmented_all_gather(None) is False


def test_start_wo_b_unpack_clears_deferred_args_with_replace(monkeypatch):
    captured: list[tuple] = []

    def _fake_unpack(*args):
        captured.append(args)

    monkeypatch.setattr(weight_gather, "_weight_dma_unpack_wob_views_on_aux", _fake_unpack)

    gatherer = DS41AttentionWeightGatherer.__new__(DS41AttentionWeightGatherer)
    gatherer.use_aux_stream = False
    gatherer.stream_handle = 0
    gatherer.geom = SimpleNamespace(
        world=3,
        hidden_size=256,
        local_o_cols=64,
        full_o_cols=192,
        wo_b_m_tiles=2,
        local_wo_b_k_tiles=1,
        full_wo_b_k_tiles=3,
    )

    # No-op when deferred_unpack_args is None.
    plain = PendingDS41WobGather(layer_index=0, wob_vals_bufs=(), wob_sc_bufs=(), done_ev=None)
    assert gatherer.start_wo_b_unpack(plain, []) is plain
    assert captured == []

    # Deferred unpack path invokes the custom op and returns a dataclasses.replace copy clearing deferred args.
    wob_pre = torch.zeros((4,), dtype=torch.uint8)
    wob_vals_out = torch.zeros((4,), dtype=torch.uint8)
    wob_sc_out = torch.zeros((4,), dtype=torch.uint8)
    tok = torch.zeros((1,), dtype=torch.int32)
    dep = torch.zeros((1,), dtype=torch.float32)
    pending = PendingDS41WobGather(
        layer_index=2,
        wob_vals_bufs=(),
        wob_sc_bufs=(),
        done_ev=None,
        wob_vals_out=wob_vals_out,
        wob_sc_out=wob_sc_out,
        wob_packed=True,
        wob_asym=True,
        deferred_unpack_args=(wob_pre, 7, True, tok),
    )

    updated = gatherer.start_wo_b_unpack(pending, [dep])
    assert updated is not pending
    assert updated.deferred_unpack_args is None
    assert updated.layer_index == 2
    assert updated.wob_vals_out is wob_vals_out
    assert pending.deferred_unpack_args is not None
    assert len(captured) == 1
    assert captured[0][5] == 7
    assert captured[0][-1] is True


@pytest.mark.parametrize("kernel_copy", [False, True])
def test_vision_staging_stage_copies_and_slots_cpu(kernel_copy: bool):
    token = torch.zeros((1,), dtype=torch.int32)
    src_a = torch.randn((8, 16), dtype=torch.bfloat16)
    src_b = torch.arange(32, dtype=torch.int32).reshape(4, 8)
    sources = {"a": src_a, "b": src_b}

    staged = stage_copies(token, sources, kernel_copy=kernel_copy)
    assert set(staged) == {"a", "b"}
    assert staged["a"].data_ptr() != src_a.data_ptr()
    assert torch.equal(staged["a"], src_a)
    assert torch.equal(staged["b"], src_b)

    ws = WeightStaging(sources, slots=2, kernel_copy=kernel_copy)
    assert ws.matches(sources)
    assert ws.nbytes == 2 * (src_a.nbytes + src_b.nbytes)
    assert ws.slot(0) is ws.slot(2)
    assert ws.slot(1) is not ws.slot(0)

    ws.stage(0, sources)
    ws.join(0, token)
    assert torch.equal(ws.slot(0)["a"], src_a)
    assert torch.equal(ws.slot(0)["b"], src_b)

    with pytest.raises(ValueError, match="slot count or preallocated slots"):
        WeightStaging(sources)
    with pytest.raises(ValueError, match="at least one slot"):
        WeightStaging(sources, slots=0)


@dataclass(frozen=True)
class _DummyWeightTree:
    weight: torch.Tensor
    scales: torch.Tensor
    tag: str


def test_vision_staging_packed_layout_and_pack_tree_cpu():
    shared = torch.arange(128, dtype=torch.float32)
    tree = {
        "block": _DummyWeightTree(
            weight=shared[:64].view(8, 8),
            scales=shared[64:96].view(4, 8),
            tag="mxfp8",
        ),
        "extra": (torch.randn((4, 16), dtype=torch.bfloat16), [torch.arange(16, dtype=torch.uint8)]),
    }

    leaves = tensor_leaves(tree)
    assert len(leaves) == 4
    rebuilt = map_tensors(tree, lambda t: t.clone())
    assert rebuilt["block"].tag == "mxfp8"
    assert torch.equal(rebuilt["block"].weight, tree["block"].weight)

    layout, flat, bound = pack_tree(tree, lambda n: torch.zeros((n,), dtype=torch.uint8))
    assert flat.dtype == torch.uint8 and flat.numel() == layout.nbytes
    assert layout.signature == PackedLayout(tree).signature
    assert torch.equal(bound["block"].weight, tree["block"].weight)
    assert torch.equal(bound["block"].scales, tree["block"].scales)
    assert torch.equal(bound["extra"][0], tree["extra"][0])
    assert torch.equal(bound["extra"][1][0], tree["extra"][1][0])
    assert bound["block"].weight.untyped_storage().data_ptr() == flat.untyped_storage().data_ptr()
    assert bound["block"].scales.untyped_storage().data_ptr() == flat.untyped_storage().data_ptr()


def test_side_streams_validation_and_streams_on_cpu():
    with pytest.raises(ValueError, match="low_priority and high_priority"):
        side_streams.side_stream("cuda:0", "unpack", low_priority=True, high_priority=True)
    assert side_streams.streams_on(torch.device("cuda", 99)) == ()
    assert side_streams.streams_on(torch.device("cuda", 99), purposes=("unpack",)) == ()


def test_readiness_timings_disabled_compat_cpu():
    import inspect
    from hyperflare_recipes.components.delivered_fp8_projection import DeliveredFP8Projection

    # Verify DeliveredFP8Projection resolves max_intervals from timings.intervals when timestamps is (0, 0).
    src = inspect.getsource(DeliveredFP8Projection.__init__)
    assert 'getattr(timings, "intervals", timings.timestamps.shape[1] // 3)' in src

    disabled = SimpleNamespace(intervals=4, timestamps=torch.empty((0, 0), dtype=torch.int64))
    assert getattr(disabled, "intervals", disabled.timestamps.shape[1] // 3) == 4

    legacy = SimpleNamespace(timestamps=torch.zeros((2, 12), dtype=torch.int64))
    assert getattr(legacy, "intervals", legacy.timestamps.shape[1] // 3) == 4
