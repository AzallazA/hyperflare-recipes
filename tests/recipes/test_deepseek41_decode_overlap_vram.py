# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU and FLARE_RUN_CUDA_TESTS=1 unit tests for DeepSeek V4.1 decode overlap and VRAM reclaim wins."""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components import collectives as collectives_mod
from hyperflare_recipes.components import compressed_mla as compressed_mla_mod
from hyperflare_recipes.components import ds41_mxfp4_megakernel as mega_mod
from hyperflare_recipes.components import linear as linear_mod
from hyperflare_recipes.components import mhc as mhc_mod
from hyperflare_recipes.components import mhc_overlap as mhc_overlap_mod
from hyperflare_recipes.components import moe as moe_mod
from hyperflare_recipes.components import ring_commit as ring_commit_mod
from hyperflare_recipes.components.tiered_moe import packer as packer_mod
from hyperflare_recipes.recipes.deepseek41 import bootstrap as bootstrap_mod
from hyperflare_recipes.recipes.deepseek41 import dspark as dspark_mod
from hyperflare_recipes.recipes.deepseek41 import staged as staged_mod
from hyperflare_recipes.recipes.deepseek41.engram import LookaheadInputs
from hyperflare_recipes.recipes.deepseek41.tp3_policy import (
    DecodeFusionPolicy,
    DeepSeek41TP3Policy,
    PrefillSchedulePolicy,
)


def test_tp3_policy_decode_overlap_and_vram_reclaim_defaults():
    pol = DeepSeek41TP3Policy.resolve(
        world_size=3,
        tiered_offload=False,
        prefill_chunk_size=18432,
        row_shard_attention=True,
        row_shard_prefill=True,
        vocabulary_parallel_sampling=True,
    )
    assert pol.memory.skip_unused_bf16_twoshot is True
    assert pol.memory.share_bf16_gemv_flags is True
    assert pol.memory.engram_single_chunk_decode is False
    assert pol.prefill.use_memop_sync is True
    assert pol.prefill.sym_ag_fast_mode == 1
    assert pol.decode.defer_mhc_join_max_m == 18

    # Larger GPU budgets keep engram_single_chunk_decode=True while retaining safe VRAM wins.
    pol_wide = DeepSeek41TP3Policy.resolve(
        world_size=3,
        tiered_offload=False,
        prefill_chunk_size=18432,
        row_shard_attention=True,
        row_shard_prefill=True,
        vocabulary_parallel_sampling=True,
        resident_budget_bytes=180 << 30,
    )
    assert pol_wide.memory.engram_single_chunk_decode is True
    assert pol_wide.memory.skip_unused_bf16_twoshot is True
    assert pol_wide.memory.share_bf16_gemv_flags is True

    # Validation checks on new policy fields.
    with pytest.raises(ValueError, match="sym_ag_fast_mode"):
        PrefillSchedulePolicy(sym_ag_fast_mode=4)
    with pytest.raises(ValueError, match="defer_mhc_join_max_m"):
        DecodeFusionPolicy(defer_mhc_join_max_m=-1)


def test_lookahead_inputs_uses_persistent_zeros(monkeypatch):
    from hyperflare_recipes.recipes.deepseek41 import engram as engram_mod

    recorded = []
    real_persistent_zeros = engram_mod.persistent_zeros

    def _spy_persistent_zeros(shape, dtype, device, **kw):
        recorded.append((tuple(shape) if isinstance(shape, (tuple, list)) else (shape,), dtype, device))
        return real_persistent_zeros(shape, dtype, device, **kw)

    monkeypatch.setattr(engram_mod, "persistent_zeros", _spy_persistent_zeros)

    la = LookaheadInputs.allocate(18432, 64, torch.device("cpu"))
    assert recorded == [
        ((18432,), torch.int64, torch.device("cpu")),
        ((64,), torch.int32, torch.device("cpu")),
    ]
    assert la.lookahead_token_ids.shape == (18432,)
    assert la.lookahead_token_ids.dtype == torch.int64
    assert torch.all(la.lookahead_token_ids == 0)
    assert la.lookahead_query_lengths.shape == (64,)
    assert la.lookahead_query_lengths.dtype == torch.int32
    assert torch.all(la.lookahead_query_lengths == 0)
    assert set(la.buffers().keys()) == {"lookahead_token_ids", "lookahead_query_lengths"}


def test_unquantized_projection_persistent_flags_cross_graph_sharing(monkeypatch):
    from b12x.preparation import types as b12x_types
    from ignition.preparation import persistent as persistent_mod

    alloc_calls = []

    def _fake_persistent_zeros(shape, dtype, device, *, stride=None, alignment=256):
        alloc_calls.append((tuple(shape), dtype, alignment))
        return torch.zeros(shape, dtype=dtype, device=torch.device("cpu"))

    monkeypatch.setattr(persistent_mod, "persistent_zeros", _fake_persistent_zeros)
    monkeypatch.setattr(
        b12x_types,
        "require_prepared",
        lambda plan, component, device: SimpleNamespace(persistent_flags_bytes=plan.flags_bytes),
    )

    def _make_proj(name: str, session, flags_bytes: int = 128):
        proj = linear_mod.UnquantizedProjection.__new__(linear_mod.UnquantizedProjection)
        proj.dense = False
        proj.fused = False
        proj.persistent_flags = None
        proj._device = torch.device("cuda", 0)
        proj._name = name
        proj._session = session
        proj.plan = SimpleNamespace(flags_bytes=flags_bytes)
        return proj

    class _FakeSession:
        pass

    session = _FakeSession()
    linear_mod.set_share_bf16_gemv_flags_by_suffix(session, True)
    assert not hasattr(session, "_share_bf16_gemv_flags_by_suffix")
    p_d1_router = _make_proj("decode1.layers.0.router", session, 96)
    p_d2_router = _make_proj("decode2.layers.0.router", session, 96)
    p_d1_gates = _make_proj("decode1.layers.0.index.gates", session, 1280)
    p_d1_router_dup = _make_proj("decode1.layers.0.router", session, 96)

    for p in (p_d1_router, p_d2_router, p_d1_gates, p_d1_router_dup):
        p._finalize_persistent_flags()
        assert p._session is None
        assert "_session" not in p.__getstate__()

    assert p_d1_router.persistent_flags is p_d2_router.persistent_flags
    assert p_d1_router.persistent_flags is not p_d1_gates.persistent_flags
    assert p_d1_router.persistent_flags is not p_d1_router_dup.persistent_flags
    assert len(alloc_calls) == 3
    assert all(align == 128 for _, _, align in alloc_calls)

    # _release_preparation_session_owners clears WeakKeyDictionary session pools cleanly.
    bootstrap_mod._release_preparation_session_owners(session, tight_tp3_resident=False)
    assert linear_mod._BF16_GEMV_FLAGS_SESSIONS[session] == ({}, {})

    alloc_calls.clear()
    session_off = _FakeSession()
    q1 = _make_proj("decode1.layers.0.router", session_off, 96)
    q2 = _make_proj("decode2.layers.0.router", session_off, 96)
    q1._finalize_persistent_flags()
    q2._finalize_persistent_flags()
    assert q1.persistent_flags is not q2.persistent_flags
    assert len(alloc_calls) == 2

    # __slots__-only session objects without __dict__ or __weakref__ must never raise AttributeError.
    class _SlottedSession:
        __slots__ = ()

    slotted = _SlottedSession()
    linear_mod.set_share_bf16_gemv_flags_by_suffix(slotted, True)
    q_slot = _make_proj("decode1.layers.0.router", slotted, 96)
    q_slot._finalize_persistent_flags()
    assert q_slot.persistent_flags is not None
    bootstrap_mod._release_preparation_session_owners(slotted, tight_tp3_resident=False)


def test_create_all_reduce_runtime_skip_unused_bf16_twoshot_and_tiered_offload(monkeypatch):
    import torch.distributed as dist
    from b12x.comm import pcie as pcie_mod

    calls = []

    class _FakeOneshotPool:
        @classmethod
        def from_exchange_group(cls, **kw):
            calls.append(("OneshotAllReducePool.from_exchange_group", kw))
            return SimpleNamespace(rank=0, world_size=3, device=kw["device"], tag="oneshot_pool")

    class _FakeAllReduce:
        def __init__(self, runtime, algorithm, island_rs=None, *, algorithm_override=None, bf16_twoshot=None):
            calls.append(("AllReduce.__init__", algorithm, bf16_twoshot))
            self._runtime = runtime
            self.algorithm = algorithm
            self._bf16_twoshot = bf16_twoshot

        @classmethod
        def from_exchange_group(cls, **kw):
            calls.append(("AllReduce.from_exchange_group", kw))
            return SimpleNamespace(tag="full_with_twoshot")

    monkeypatch.setattr(pcie_mod, "AllReduce", _FakeAllReduce)
    monkeypatch.setattr(pcie_mod, "OneshotAllReducePool", _FakeOneshotPool)
    monkeypatch.setattr(dist, "get_world_size", lambda _group: 3)

    rt_no_ts = collectives_mod.create_all_reduce_runtime(
        group="fake_pg",
        device=torch.device("cpu"),
        max_tokens=128,
        hidden_size=5120,
        enable_bf16_twoshot=False,
    )
    assert isinstance(rt_no_ts, _FakeAllReduce)
    assert rt_no_ts.algorithm == "oneshot"
    assert rt_no_ts._bf16_twoshot is None
    assert [c[0] for c in calls] == ["OneshotAllReducePool.from_exchange_group", "AllReduce.__init__"]

    calls.clear()
    rt_default = collectives_mod.create_all_reduce_runtime(
        group="fake_pg",
        device=torch.device("cpu"),
        max_tokens=128,
        hidden_size=5120,
    )
    assert rt_default.tag == "full_with_twoshot"
    assert [c[0] for c in calls] == ["AllReduce.from_exchange_group"]

    # Verify bootstrap._collective_runtimes honors skip_unused_bf16_twoshot under BOTH
    # tiered_moe_offload=True and resident mode.
    ar_kwargs_seen = []

    def _spy_ar(*args, **kw):
        ar_kwargs_seen.append(dict(kw))
        return SimpleNamespace(tag="ar")

    monkeypatch.setattr(bootstrap_mod, "create_all_reduce_runtime", _spy_ar)
    monkeypatch.setattr(bootstrap_mod, "create_all_gather_runtime", lambda *a, **kw: SimpleNamespace(tag="ag"))
    monkeypatch.setattr(bootstrap_mod, "vocabulary_channels", lambda cfg, rows: (1, False))

    pol = SimpleNamespace(
        memory=SimpleNamespace(
            skip_unused_bf16_twoshot=True,
            compact_oneshot=True,
            engram_single_chunk_decode=False,
        ),
        prefill=SimpleNamespace(
            rs_only_dma=False,
            use_memop_sync=True,
            sym_ag_fast_mode=1,
            prefill_dma=False,
            index_row_split=(),
        ),
    )
    cfg_offload = SimpleNamespace(
        policy=pol,
        devices=(0, 1, 2),
        tiered_moe_offload=SimpleNamespace(enabled=True),
        pcie_all_reduce_tokens=128,
        prefill_chunk_size=4096,
        vocabulary_parallel_sampling=True,
        dspark=False,
        is_dfly2=False,
        row_shard_prefill=False,
        row_shard_attention=False,
        stream_overlap=False,
        prompt_logprobs=False,
        prefill_capacities=(4096,),
        scored_prefill_capacities=(),
        decode_tokens=64,
        request_capacity=64,
        draft_block_size=3,
    )
    core_storage = SimpleNamespace(peer_storage="ipc")
    bootstrap_mod._collective_runtimes(
        cfg_offload,
        group="fake_pg",
        device=torch.device("cpu"),
        coordinator=SimpleNamespace(spans_hosts=False),
        core_storage=core_storage,
        verification_samples=64,
    )
    assert ar_kwargs_seen[-1].get("enable_bf16_twoshot") is False

    cfg_resident = SimpleNamespace(**{**cfg_offload.__dict__, "tiered_moe_offload": SimpleNamespace(enabled=False)})
    bootstrap_mod._collective_runtimes(
        cfg_resident,
        group="fake_pg",
        device=torch.device("cpu"),
        coordinator=SimpleNamespace(spans_hosts=False),
        core_storage=core_storage,
        verification_samples=64,
    )
    assert ar_kwargs_seen[-1].get("enable_bf16_twoshot") is False


def test_create_dma_all_reduce_runtime_forwards_memop_sync_and_sym_ag_fast_mode(monkeypatch):
    from b12x.comm import pcie as pcie_mod

    seen = []

    class _FakeDmaAR:
        def __init__(self, *, exchange_group, device, max_bytes, ipc=None, use_memop_sync=False, sym_ag_fast_mode=0):
            seen.append(
                dict(
                    max_bytes=max_bytes,
                    use_memop_sync=use_memop_sync,
                    sym_ag_fast_mode=sym_ag_fast_mode,
                )
            )

    monkeypatch.setattr(pcie_mod, "DmaAllReduce", _FakeDmaAR)
    collectives_mod.create_dma_all_reduce_runtime(
        "pg", torch.device("cpu"), max_tokens=256, hidden_size=5120, use_memop_sync=True, sym_ag_fast_mode=2
    )
    assert seen == [dict(max_bytes=256 * 5120 * 2, use_memop_sync=True, sym_ag_fast_mode=2)]

    # Legacy DmaAllReduce without use_memop_sync / sym_ag_fast_mode must not receive unsupported kwargs.
    legacy_seen = []

    class _LegacyDmaAR:
        def __init__(self, *, exchange_group, device, max_bytes, ipc=None):
            legacy_seen.append(max_bytes)

    monkeypatch.setattr(pcie_mod, "DmaAllReduce", _LegacyDmaAR)
    collectives_mod.create_dma_all_reduce_runtime(
        "pg", torch.device("cpu"), max_tokens=256, hidden_size=5120, use_memop_sync=True, sym_ag_fast_mode=2
    )
    assert legacy_seen == [256 * 5120 * 2]


def test_prepared_draft_and_staged_hoist_shared_mega_workspace(monkeypatch):
    sentinel_ws = SimpleNamespace(tag="shared_mega_ws")
    owner_allocs = []
    seen_workspaces = []

    class _FakeOwner:
        workspace_nbytes = 4096
        uses_pool_workspace = True

        def allocate_pool_workspace(self, device):
            owner_allocs.append(device)
            return sentinel_ws

    class _FakeLayer:
        cute_megakernel_full_layer = True

        def __init__(self, owner):
            self.cute_megakernel = owner

        def __call__(self, incoming, pre_mix, metadata, indices, selection, **kwargs):
            seen_workspaces.append(kwargs.get("mega_workspace"))
            return incoming, pre_mix, None, selection

    owner = _FakeOwner()
    monkeypatch.setattr(dspark_mod, "_select_pool_workspace_owner", lambda layers: owner)
    monkeypatch.setattr(dspark_mod, "allocate_mma_pads", lambda layouts, device: None)
    monkeypatch.setattr(
        dspark_mod,
        "collapse_rmsnorm",
        lambda residual, pre_mix, norm, eps, *, indices=None, write_unnormed=False, slice_range=None: (
            residual[:, 0, :],
            residual[:, 0, :],
        ),
    )

    draft = dspark_mod.PreparedDraft.__new__(dspark_mod.PreparedDraft)
    draft.glue_pass2 = False
    draft.host_rows = None
    draft.embedding = lambda *, token_ids, num_rows: torch.zeros((2, 4), dtype=torch.bfloat16)
    draft.window_metadata = lambda metadata: SimpleNamespace(pre_mix=None)
    draft.layers = (_FakeLayer(owner), _FakeLayer(owner))
    draft.weights = SimpleNamespace(
        draft=SimpleNamespace(norm=None),
        config=SimpleNamespace(text={"rms_norm_eps": 1e-6}),
    )
    draft._mma_pads = None
    draft.mma_pad_layouts = None
    draft.logit_slice = None
    draft.head = lambda x: x
    draft.draft_columns = None

    metadata = SimpleNamespace(
        token_ids=torch.zeros((2,), dtype=torch.int64),
        live_counts=torch.tensor([2], dtype=torch.int32),
        sample_indices=torch.tensor([0, 1], dtype=torch.int32),
        starts=torch.tensor([0, 1], dtype=torch.int32),
    )
    logits, _, features = draft(metadata)
    assert owner_allocs == [torch.device("cpu")]
    assert seen_workspaces == [sentinel_ws, sentinel_ws]
    assert logits.shape == (2, 4)
    assert features["head_hidden"].shape == (2, 1, 4)

    # allocate_layer_pool_workspace produces zeroed uint8 workspace on CPU fallback.
    ws = mega_mod.allocate_layer_pool_workspace(64, torch.device("cpu"))
    assert ws.shape == (64,)
    assert ws.dtype == torch.uint8
    assert torch.all(ws == 0)

    # _mega_pool_workspace_spec resolves the largest pool-workspace owner.
    fake_decoder = SimpleNamespace(layers=(_FakeLayer(owner),))
    spec = staged_mod._mega_pool_workspace_spec(fake_decoder, torch.device("cpu"))
    assert spec is not None
    assert spec.shape == (4096,)
    assert spec.dtype == torch.uint8


def test_decode_overlap_component_helpers_and_staged_sigs(tmp_path: Path):
    assert moe_mod._ASYNC_CSF_PERSISTENT_CTAS == 376
    assert isinstance(compressed_mla_mod.supports_kv_ready_before_pdl(), bool)
    assert isinstance(mhc_mod.supports_inplace_finalize_mxfp8(), bool)
    assert isinstance(mhc_overlap_mod.supports_readonly_fn_fused_m18(), bool)

    # RingCommit exposes compact_staging parameter.
    import inspect

    assert "compact_staging" in inspect.signature(ring_commit_mod.PreparedRingCommit.__init__).parameters

    # Staged signatures reflect arrive_counter, kv_ready_before_pdl, enable_steering, and defer_mhc_join_max_m.
    assert staged_mod._mhc_sig(SimpleNamespace(arrive_counter=None)) != staged_mod._mhc_sig(
        SimpleNamespace(arrive_counter=torch.zeros(1, dtype=torch.int32))
    )
    attn_a = SimpleNamespace(attention=SimpleNamespace(kv_ready_before_pdl=False), fuse_window_writer=False, ratio=0, dfly_indexed=False)
    attn_b = SimpleNamespace(attention=SimpleNamespace(kv_ready_before_pdl=True), fuse_window_writer=True, ratio=0, dfly_indexed=False)
    assert staged_mod._attention_sig(attn_a) != staged_mod._attention_sig(attn_b)

    l_steer_off = SimpleNamespace(cute_megakernel=SimpleNamespace(enable_steering=False))
    l_steer_on = SimpleNamespace(cute_megakernel=SimpleNamespace(enable_steering=True))
    assert staged_mod._cute_megakernel_sig(l_steer_off) != staged_mod._cute_megakernel_sig(l_steer_on)

    l_mhc_18 = SimpleNamespace(defer_mhc_join_max_m=18)
    l_mhc_0 = SimpleNamespace(defer_mhc_join_max_m=0)
    assert staged_mod._layer_structural_signature(l_mhc_18, in_mode="single", out_mode="single") != (
        staged_mod._layer_structural_signature(l_mhc_0, in_mode="single", out_mode="single")
    )

    # TieredExpertExtentPacker._check_existing invalidates cache when weight_pack mismatches.
    manifest_path = tmp_path / "manifest.json"
    dir_path = tmp_path / "dir.bin"
    seg_path = tmp_path / "seg0.bin"
    dir_path.write_bytes(b"\x00" * 16)
    seg_path.write_bytes(b"\x00" * 16)
    manifest_path.write_text(
        json.dumps(
            {
                "format": "single_slab_v1",
                "num_layers": 1,
                "num_experts": 1,
                "intermediate_size": 768,
                "rank": 0,
                "world_size": 3,
                "slab_bytes": 4096,
                "b_w1": 1024,
                "b_w2": 1024,
                "b_w1s": 512,
                "b_w2s": 512,
                "csf_resident_scales": False,
                "w13_normalized": False,
                "weight_pack": "standard",
                "segments": ["seg0.bin"],
            }
        )
    )
    packer = packer_mod.TieredExpertExtentPacker.__new__(packer_mod.TieredExpertExtentPacker)
    packer._manifest_path = manifest_path
    packer._dir_path = dir_path
    packer.extents_dir = tmp_path
    packer.config = SimpleNamespace(num_layers=1, num_experts=1, intermediate_size=768, rank=0, world_size=3)
    layout_mismatch = SimpleNamespace(
        slab_bytes=4096,
        b_w1=1024,
        b_w2=1024,
        b_w1s=512,
        b_w2s=512,
        csf_resident_scales=False,
        csf_destination=0,
        template_w13_normalized=False,
        weight_pack="canonical_presplit",
    )
    assert packer._check_existing(layout_mismatch) is False


def test_create_all_reduce_runtime_resolves_algorithm_override_and_warns_on_fallback(monkeypatch):
    """enable_bf16_twoshot=False resolves module _algorithm_override() and warns when fallback cannot honor it."""
    import sys
    import types
    import torch.distributed as dist
    from b12x.comm import pcie as pcie_mod

    fake_mod = types.ModuleType("_fake_pcie_ar_mod")
    fake_mod._algorithm_override = lambda: "hierarchical"
    monkeypatch.setitem(sys.modules, fake_mod.__name__, fake_mod)

    fallback_calls = []

    class _FakeAR:
        __module__ = fake_mod.__name__

        @classmethod
        def from_exchange_group(cls, **kw):
            fallback_calls.append(kw)
            return SimpleNamespace(tag="fallback")

    monkeypatch.setattr(pcie_mod, "AllReduce", _FakeAR)
    monkeypatch.setattr(dist, "get_world_size", lambda _g: 3)

    with pytest.warns(RuntimeWarning, match="enable_bf16_twoshot=False"):
        rt = collectives_mod.create_all_reduce_runtime(
            group="pg",
            device=torch.device("cpu"),
            max_tokens=128,
            hidden_size=5120,
            enable_bf16_twoshot=False,
        )
    assert rt.tag == "fallback"
    assert len(fallback_calls) == 1


@pytest.mark.parametrize(
    ("split_swa_h24", "uses_kv_ready", "finalized", "expected_kv_ready"),
    [
        (False, False, True, False),
        (False, False, False, False),
        (True, True, True, True),
        (True, False, True, False),
    ],
)
def test_prepared_attention_decode_fuse_window_writer_kv_ready_contract(
    split_swa_h24, uses_kv_ready, finalized, expected_kv_ready
):
    """PreparedAttention._run() must never pass kv_ready_before_pdl=True in pure-SWA decode when split_swa_h24=False or attention was planned with kv_ready_before_pdl=False."""
    from hyperflare_recipes.recipes.deepseek41 import attention as ds41_attn

    seen_kv_ready = []

    class _FakeMLA:
        def __init__(self):
            self.kv_ready_before_pdl = uses_kv_ready

        def uses_split_swa(self):
            return split_swa_h24

        def uses_kv_ready_before_pdl(self):
            return uses_kv_ready

        def uses_q_rope(self):
            return False

        def uses_mxfp8_inv_rope_out(self):
            return False

        def __call__(self, query, window_indices, window_lengths, *, kv_ready_before_pdl=False, **kw):
            seen_kv_ready.append(kv_ready_before_pdl)
            return torch.zeros_like(query)

    class _FakeNormQuant:
        def project_and_normalize(self, qkv, source, encoded_bases, **kw):
            q_low = torch.zeros((source.shape[0], 16), dtype=source.dtype)
            return q_low, q_low, None, None

    attn = object.__new__(ds41_attn.PreparedAttention)
    attn.layer = 0
    attn.mode = "decode"
    attn.ratio = 0
    attn.dfly_indexed = False
    attn.split_swa_h24 = split_swa_h24
    attn.split_k_norm = True
    attn.fuse_window_writer = True
    attn.staging_page_size = 128
    attn.window_page_size = 128
    attn.window = torch.zeros((1, 128 * 528), dtype=torch.uint8)
    attn.owns_window_metadata = False
    attn.shard_rows = None
    attn.row_shard_attention = False
    attn.selectors = ()
    attn.index_query_uses_norm_quant = False
    attn.concurrent_query = None
    attn.index_side = None
    attn.global_kv = None
    attn.window_writer = SimpleNamespace(history=None)
    attn.norm_quant = _FakeNormQuant()
    attn.angles = SimpleNamespace(split=False, apply=lambda q, a: None)
    attn.q_b_fused_rope = False
    attn.q_b_dense_rope = False
    attn.fused_qkv_norm_rope = False
    attn.query_shape = (1, 24, 16)
    attn.token_offsets = torch.zeros((1,), dtype=torch.int32)
    attn.mla_fused_q_rope = False
    attn.mla_fuses_mxfp8_wo = False
    attn._want_mxfp8_wo = False
    attn.fused_mxfp8_wo = False
    attn.external_tail = False
    attn.mla_uses_request_page_table = False
    attn.dedup_map_indexed = False
    attn.standalone_q_rope = False
    attn.projections = {
        "qkv_a": object(),
        "q_b": lambda q_low: torch.zeros((q_low.shape[0], 24 * 16), dtype=q_low.dtype),
    }
    attn.attention = _FakeMLA()
    attn.output_projection = lambda attended, **kw: torch.zeros((attended.shape[0], 16), dtype=attended.dtype)
    attn._attention_accepts_kv_ready_before_pdl = True
    attn._attention_uses_kv_ready_before_pdl = None

    if finalized:
        attn._finalize_standalone_rope()
        assert attn._attention_uses_kv_ready_before_pdl is uses_kv_ready

    src = torch.zeros((1, 16), dtype=torch.bfloat16)
    meta = SimpleNamespace(starts=torch.zeros((1,), dtype=torch.int32), state_rows=torch.zeros((1,), dtype=torch.int32))
    indices = SimpleNamespace(
        angles={(False, 0): torch.zeros((1, 16), dtype=torch.float32)},
        window_indices=torch.zeros((1, 128), dtype=torch.int32),
        window_lengths=torch.ones((1,), dtype=torch.int32),
        window_slots=torch.zeros((1,), dtype=torch.int32),
    )

    attn._run(src, meta, (None, None, None), indices=indices, window_cache=attn.window)
    assert seen_kv_ready == [expected_kv_ready]


@pytest.mark.parametrize("after_q_b_early", [True, False])
def test_prepared_attention_after_q_b_early_behavioral_ordering(after_q_b_early: bool):
    """PreparedAttention._run orders after_q_b strictly by after_q_b_early regardless of callback __name__."""
    from hyperflare_recipes.recipes.deepseek41 import attention as ds41_attn

    events: list[str] = []

    class _FakeNormQuant:
        fuse_kv_rope = False

        def __call__(self, projected, **kw):
            q_low = torch.zeros((1, 16), dtype=torch.bfloat16)
            wv = torch.zeros((1, 16), dtype=torch.bfloat16)
            return q_low, wv, None

    class _FakeConcurrentQuery:
        has_indexer = False

        def start(self, query_low, source, angles, *, index_angles=None, encoded_bases=None, anchors=()):
            events.append("start_query")
            return SimpleNamespace(tag="pending_q")

        def finish(self, pending, dep):
            events.append("finish_query")
            return torch.zeros((1, 24 * 16), dtype=torch.bfloat16)

    class _FakeIndexSide:
        runs_selector = True

        def start(self, source, query_low, angles, *, encoded_bases=None, selector_inputs=None):
            events.append("start_index_side")
            return SimpleNamespace(tag="side_handle")

        def finish_selected(self, side, dep):
            events.append("finish_selected")
            return torch.zeros((1, 4), dtype=torch.int32)

    class _FakeMLA:
        def __call__(self, q, kv_a, *args, **kw):
            events.append("mla")
            return torch.zeros((1, 24 * 16), dtype=torch.bfloat16)

    attn = ds41_attn.PreparedAttention.__new__(ds41_attn.PreparedAttention)
    attn.mode = "decode"
    attn.layer = 1
    attn.ratio = 2
    attn.dfly_indexed = False
    attn.split_swa_h24 = False
    attn.split_k_norm = False
    attn.fuse_window_writer = False
    attn.staging_page_size = 128
    attn.window_page_size = 128
    attn.window = torch.zeros((1, 128 * 528), dtype=torch.uint8)
    attn.owns_window_metadata = False
    attn.shard_rows = None
    attn.row_shard_attention = False
    attn.selectors = (SimpleNamespace(cache=torch.zeros((1,), dtype=torch.int32)),)
    attn.index_query_uses_norm_quant = False
    attn.concurrent_query = _FakeConcurrentQuery()
    attn.index_side = _FakeIndexSide()
    attn.global_kv = None
    attn.window_norm = None
    class _FakeWindowWriter:
        history = None

        def __call__(self, *a, **kw):
            events.append("window_writer")

    attn.window_writer = _FakeWindowWriter()
    attn.norm_quant = _FakeNormQuant()
    attn.angles = SimpleNamespace(split=False, apply=lambda q, a: None)
    attn.q_b_fused_rope = False
    attn.q_b_dense_rope = False
    attn.fused_qkv_norm_rope = False
    attn.query_shape = (1, 24, 16)
    attn.token_offsets = torch.zeros((1,), dtype=torch.int32)
    attn.mla_fused_q_rope = False
    attn.mla_fuses_mxfp8_wo = False
    attn._want_mxfp8_wo = False
    attn.fused_mxfp8_wo = False
    attn.external_tail = False
    attn.mla_uses_request_page_table = False
    attn.dedup_map_indexed = False
    attn.standalone_q_rope = False
    attn.dsa_mhc_early_start = True
    attn.projections = {"qkv_a": lambda x: x}
    attn.attention = _FakeMLA()
    attn.output_projection = lambda attended, **kw: torch.zeros((attended.shape[0], 16), dtype=attended.dtype)
    attn._attention_accepts_kv_ready_before_pdl = False
    attn._attention_uses_kv_ready_before_pdl = False

    def _finish_attn_hc_before_mla(_anchor):
        # Deliberately uses the historical callback name to prove ordering follows after_q_b_early only.
        events.append("after_q_b")

    src = torch.zeros((1, 16), dtype=torch.bfloat16)
    meta = SimpleNamespace(
        starts=torch.zeros((1,), dtype=torch.int32),
        state_rows=torch.zeros((1,), dtype=torch.int32),
        token_page_table=torch.zeros((1, 4), dtype=torch.int32),
        page_table=torch.zeros((1, 4), dtype=torch.int32),
        query_start_loc=torch.tensor([0, 1], dtype=torch.int32),
    )
    comp_geom = SimpleNamespace(
        lengths=torch.ones((1,), dtype=torch.int32),
        index_lengths=torch.ones((1,), dtype=torch.int32),
        active_width=4,
    )
    indices = SimpleNamespace(
        angles={
            (False, 0): torch.zeros((1, 16), dtype=torch.float32),
            (True, 0): torch.zeros((1, 16), dtype=torch.float32),
            (False, 2): torch.zeros((1, 16), dtype=torch.float32),
        },
        window_indices=torch.zeros((1, 128), dtype=torch.int32),
        window_lengths=torch.ones((1,), dtype=torch.int32),
        window_slots=torch.zeros((1,), dtype=torch.int32),
        compressed=lambda _r: comp_geom,
    )
    selection = (None, torch.zeros((1, 4), dtype=torch.int32), torch.ones((1,), dtype=torch.int32))

    attn._run(
        src,
        meta,
        selection,
        indices=indices,
        window_cache=attn.window,
        after_q_b=_finish_attn_hc_before_mla,
        after_q_b_early=after_q_b_early,
    )
    if after_q_b_early:
        assert events.index("after_q_b") < events.index("finish_selected") < events.index("finish_query") < events.index("mla")
    else:
        assert events.index("finish_selected") < events.index("finish_query") < events.index("after_q_b") < events.index("mla")


def test_supports_finalize_mxfp8_independent_of_inplace_op(monkeypatch):
    """supports_finalize_mxfp8() must not require post_pre_lagged_inplace_mxfp8 for bound MXFP8 paths."""
    fake_mhc_bound_only = SimpleNamespace(
        supports_fused_finalize_mxfp8=lambda: True,
        bound_mxfp8_op=object(),
    )
    monkeypatch.setattr(mhc_mod, "mhc", fake_mhc_bound_only)
    assert mhc_mod.supports_inplace_finalize_mxfp8() is False
    assert mhc_mod.supports_finalize_mxfp8() is True


def test_create_all_reduce_runtime_guards_incompatible_allreduce_init(monkeypatch):
    """Incompatible AllReduce.__init__ or TypeError falls back with warning without leaking pool."""
    import torch.distributed as dist
    from b12x.comm import pcie as pcie_mod

    events: list[str] = []

    class _FakePool:
        def __init__(self):
            self.closed = False

        def close(self):
            self.closed = True
            events.append("pool_closed")

        @classmethod
        def from_exchange_group(cls, **kw):
            events.append("pool_created")
            return cls()

    class _IncompatibleAllReduce:
        def __init__(self, runtime_only):
            pass

        @classmethod
        def from_exchange_group(cls, **kw):
            events.append("factory_fallback")
            return SimpleNamespace(tag="factory_fallback", kw=kw)

    monkeypatch.setattr(dist, "get_world_size", lambda _g: 3)
    monkeypatch.setattr(pcie_mod, "OneshotAllReducePool", _FakePool)
    monkeypatch.setattr(pcie_mod, "AllReduce", _IncompatibleAllReduce)

    with pytest.warns(RuntimeWarning, match="signature does not match"):
        rt = collectives_mod.create_all_reduce_runtime(
            group=object(),
            device=torch.device("cpu"),
            max_tokens=16,
            hidden_size=5120,
            enable_bf16_twoshot=False,
        )
    assert rt.tag == "factory_fallback"
    assert events == ["factory_fallback"]  # OneshotAllReducePool was never allocated.

    # Also verify TypeError during direct construction closes pool and falls back with warning.
    events.clear()

    class _RaisingAllReduce:
        def __init__(self, *args, **kwargs):
            raise TypeError("unexpected kwarg")

        @classmethod
        def from_exchange_group(cls, **kw):
            events.append("factory_fallback")
            return SimpleNamespace(tag="factory_after_typeerror", kw=kw)

    monkeypatch.setattr(pcie_mod, "AllReduce", _RaisingAllReduce)
    with pytest.warns(RuntimeWarning, match="Direct AllReduce construction failed"):
        rt2 = collectives_mod.create_all_reduce_runtime(
            group=object(),
            device=torch.device("cpu"),
            max_tokens=16,
            hidden_size=5120,
            enable_bf16_twoshot=False,
        )
    assert rt2.tag == "factory_after_typeerror"
    assert events == ["pool_created", "pool_closed", "factory_fallback"]



def test_create_all_reduce_runtime_guards_pool_import_and_preserves_hierarchical_and_override(
    monkeypatch,
):
    """Should Fix #1 regression: guard OneshotAllReducePool import/factory, preserve hierarchical_* and algorithm_override."""
    import torch.distributed as dist
    from b12x.comm import pcie as pcie_mod

    monkeypatch.setattr(dist, "get_world_size", lambda _g: 3)

    # 1) Direct fallback preserves caller's algorithm_override (None stays None) when hierarchical_* are None.
    recorded_direct: list[dict] = []

    class _DirectOKAllReduce:
        def __init__(self, runtime, algorithm, island_rs=None, *, algorithm_override=None, bf16_twoshot=None):
            recorded_direct.append(
                {
                    "rt": runtime,
                    "mode": algorithm,
                    "island_rs": island_rs,
                    "algorithm_override": algorithm_override,
                    "bf16_twoshot": bf16_twoshot,
                }
            )

        @classmethod
        def from_exchange_group(cls, **kw):
            return SimpleNamespace(tag="factory", kw=kw)

    class _OKPool:
        @classmethod
        def from_exchange_group(cls, **kw):
            return SimpleNamespace(tag="pool", kw=kw)

    monkeypatch.setattr(pcie_mod, "AllReduce", _DirectOKAllReduce)
    monkeypatch.setattr(pcie_mod, "OneshotAllReducePool", _OKPool)
    rt_direct = collectives_mod.create_all_reduce_runtime(
        group=object(),
        device=torch.device("cpu"),
        max_tokens=16,
        hidden_size=5120,
        enable_bf16_twoshot=False,
    )
    assert isinstance(rt_direct, _DirectOKAllReduce)
    assert len(recorded_direct) == 1
    assert recorded_direct[0]["algorithm_override"] is None
    assert recorded_direct[0]["bf16_twoshot"] is None

    # 2) Non-None hierarchical_deferred_consumption / hierarchical_threads bypasses direct fallback and preserves kwargs.
    with pytest.warns(RuntimeWarning, match="cannot be honored"):
        rt_hier = collectives_mod.create_all_reduce_runtime(
            group=object(),
            device=torch.device("cpu"),
            max_tokens=16,
            hidden_size=5120,
            hierarchical_deferred_consumption=True,
            hierarchical_threads=256,
            enable_bf16_twoshot=False,
        )
    assert rt_hier.tag == "factory"
    assert rt_hier.kw["hierarchical_deferred_consumption"] is True
    assert rt_hier.kw["hierarchical_threads"] == 256

    # 3) TypeError raised by OneshotAllReducePool.from_exchange_group is caught and falls back with warning.
    class _BadFactoryPool:
        @classmethod
        def from_exchange_group(cls, **kw):
            raise TypeError("unexpected pool kwarg")

    monkeypatch.setattr(pcie_mod, "OneshotAllReducePool", _BadFactoryPool)
    with pytest.warns(RuntimeWarning, match="Direct AllReduce construction failed"):
        rt_pool_err = collectives_mod.create_all_reduce_runtime(
            group=object(),
            device=torch.device("cpu"),
            max_tokens=16,
            hidden_size=5120,
            enable_bf16_twoshot=False,
        )
    assert rt_pool_err.tag == "factory"

    # 4) Missing OneshotAllReducePool symbol (ImportError) is caught and falls back with warning.
    import sys
    import types

    fake_pcie = types.ModuleType("b12x.comm.pcie")
    fake_pcie.AllReduce = _DirectOKAllReduce
    monkeypatch.setitem(sys.modules, "b12x.comm.pcie", fake_pcie)
    with pytest.warns(RuntimeWarning, match="Direct AllReduce construction failed"):
        rt_imp_err = collectives_mod.create_all_reduce_runtime(
            group=object(),
            device=torch.device("cpu"),
            max_tokens=16,
            hidden_size=5120,
            enable_bf16_twoshot=False,
        )
    assert rt_imp_err.tag == "factory"

    # 5) Uninspectable AllReduce.from_exchange_group (inspect.signature raises ValueError/TypeError)
    #    falls through cleanly without aborting preparation.
    import inspect

    orig_sig = inspect.signature

    class _UninspectableFactoryAllReduce(_DirectOKAllReduce):
        pass

    fake_pcie_uninsp = types.ModuleType("b12x.comm.pcie")
    fake_pcie_uninsp.AllReduce = _UninspectableFactoryAllReduce
    fake_pcie_uninsp.OneshotAllReducePool = _OKPool
    monkeypatch.setitem(sys.modules, "b12x.comm.pcie", fake_pcie_uninsp)
    monkeypatch.setattr(
        inspect,
        "signature",
        lambda obj, *a, **kw: (_ for _ in ()).throw(ValueError("no signature"))
        if obj == _UninspectableFactoryAllReduce.from_exchange_group
        else orig_sig(obj, *a, **kw),
    )
    rt_uninsp = collectives_mod.create_all_reduce_runtime(
        group=object(),
        device=torch.device("cpu"),
        max_tokens=16,
        hidden_size=5120,
        enable_bf16_twoshot=False,
    )
    assert isinstance(rt_uninsp, _UninspectableFactoryAllReduce)


def test_create_all_reduce_runtime_rejects_mismatched_pos_names_and_closes_pool_on_any_exception(
    monkeypatch,
):
    """Round-4 Should Fix #1: reject reordered/renamed positional params and close oneshot_runtime on any BaseException."""
    import torch.distributed as dist
    from b12x.comm import pcie as pcie_mod

    monkeypatch.setattr(dist, "get_world_size", lambda _g: 3)
    events: list[str] = []

    class _TrackedPool:
        def close(self):
            events.append("pool_closed")

        @classmethod
        def from_exchange_group(cls, **kw):
            events.append("pool_created")
            return cls()

    monkeypatch.setattr(pcie_mod, "OneshotAllReducePool", _TrackedPool)

    # 1) Positional parameter names/order mismatch (e.g. swapped algorithm/runtime) must be rejected
    #    before allocating OneshotAllReducePool.
    class _SwappedPosAllReduce:
        def __init__(self, algorithm, runtime, island_rs=None, *, algorithm_override=None, bf16_twoshot=None):
            raise AssertionError("must not be called with mismatched positional names")

        @classmethod
        def from_exchange_group(cls, **kw):
            events.append("factory_fallback")
            return SimpleNamespace(tag="factory_fallback", kw=kw)

    monkeypatch.setattr(pcie_mod, "AllReduce", _SwappedPosAllReduce)
    with pytest.warns(RuntimeWarning, match="signature does not match"):
        rt = collectives_mod.create_all_reduce_runtime(
            group=object(),
            device=torch.device("cpu"),
            max_tokens=16,
            hidden_size=5120,
            enable_bf16_twoshot=False,
        )
    assert rt.tag == "factory_fallback"
    assert events == ["factory_fallback"]

    # 2) Non-fallback exceptions (RuntimeError / ValueError) raised by AllReduce(...) must close
    #    oneshot_runtime before propagating (no IPC slab leak).
    for exc_cls in (RuntimeError, ValueError):
        events.clear()

        class _BoomAllReduce:
            def __init__(self, runtime, algorithm, island_rs=None, *, algorithm_override=None, bf16_twoshot=None):
                raise exc_cls(f"boom:{exc_cls.__name__}")

            @classmethod
            def from_exchange_group(cls, **kw):
                raise AssertionError("non-fallback error must propagate rather than falling back")

        monkeypatch.setattr(pcie_mod, "AllReduce", _BoomAllReduce)
        with pytest.raises(exc_cls, match=f"boom:{exc_cls.__name__}"):
            collectives_mod.create_all_reduce_runtime(
                group=object(),
                device=torch.device("cpu"),
                max_tokens=16,
                hidden_size=5120,
                enable_bf16_twoshot=False,
            )
        assert events == ["pool_created", "pool_closed"]


def test_dma_wrapper_branch_signature_gates_legacy_all_reduce_capable_wrapper(monkeypatch):
    """Both 'wrapper' DMA branches gate use_memop_sync/sym_ag_fast_mode via _dma_runtime_kwargs for legacy wrappers."""
    assert not hasattr(bootstrap_mod, "_dma_memop_sync_kwargs")

    wrapper_calls: list[dict] = []

    def _legacy_wrapper(group, device, *, max_tokens, hidden_size, ipc=None, all_reduce_capable=True):
        wrapper_calls.append(
            {
                "max_tokens": max_tokens,
                "hidden_size": hidden_size,
                "all_reduce_capable": all_reduce_capable,
            }
        )
        return SimpleNamespace(tag="legacy_dma_wrapper", all_reduce_capable=all_reduce_capable)

    monkeypatch.setattr(bootstrap_mod, "_dma_all_reduce_capable_target", lambda: ("wrapper", _legacy_wrapper))
    monkeypatch.setattr(bootstrap_mod, "create_all_reduce_runtime", lambda *a, **kw: SimpleNamespace(tag="ar"))
    monkeypatch.setattr(bootstrap_mod, "create_all_gather_runtime", lambda *a, **kw: SimpleNamespace(tag="ag"))
    monkeypatch.setattr(bootstrap_mod, "_prefill_uses_dma", lambda *a, **kw: True)
    monkeypatch.setattr(bootstrap_mod, "vocabulary_channels", lambda *a, **kw: (0, False))

    pol = DeepSeek41TP3Policy.resolve(
        world_size=3,
        prefill_chunk_size=18432,
        row_shard_prefill=True,
        row_shard_attention=True,
        stream_overlap=True,
        resident_budget_bytes=96 << 30,
    )
    cfg = SimpleNamespace(
        devices=(0, 1, 2),
        hosts=None,
        policy=pol,
        tiered_moe_offload=SimpleNamespace(enabled=False),
        prefill_chunk_size=18432,
        prefill_capacities=(18432,),
        packed_prefill_shapes=(),
        decode_tokens=8,
        batch_capacities=(1,),
        request_capacity=1,
        draft_block_size=1,
        draft_tokens=0,
        row_shard_prefill=True,
        row_shard_attention=True,
        stream_overlap=True,
        dspark=False,
        mtp_only=False,
        is_dfly2=False,
        vocabulary_parallel_sampling=False,
        prompt_logprobs=False,
        pcie_all_reduce_tokens=16,
        packed_prefill_max_tokens=0,
    )
    core_storage = SimpleNamespace(peer_storage=object())
    coordinator = SimpleNamespace(spans_hosts=False)

    # 1) _collective_runtimes 'wrapper' branch does not raise TypeError on legacy wrapper.
    _coll, prefill_coll, *_rest = bootstrap_mod._collective_runtimes(
        cfg,
        group=object(),
        device=torch.device("cpu"),
        coordinator=coordinator,
        core_storage=core_storage,
        verification_samples=8,
        load_engram_full=False,
        small_ipc=object(),
    )
    assert prefill_coll.tag == "legacy_dma_wrapper"
    assert len(wrapper_calls) == 1
    assert wrapper_calls[0]["all_reduce_capable"] is False

    # 2) _kv_gather_runtime 'wrapper' branch does not raise TypeError on legacy wrapper.
    kv_coll = bootstrap_mod._kv_gather_runtime(
        cfg,
        group=object(),
        device=torch.device("cpu"),
        coordinator=coordinator,
        core_storage=core_storage,
        prefill_collective=prefill_coll,
        small_ipc=object(),
    )
    assert kv_coll.tag == "legacy_dma_wrapper"
    assert len(wrapper_calls) == 2
    assert wrapper_calls[1]["all_reduce_capable"] is False


def test_prepared_mhc_inplace_emit_mxfp8_requires_out_of_place_fallback_support(monkeypatch):
    """Should Fix #2 regression: PreparedMHC(emit_mxfp8=True, in_place_post_pre=True) checks bound_mxfp8 fallback."""
    rows, hidden = 128, 4096
    x = torch.zeros((rows, hidden), dtype=torch.bfloat16)
    res = torch.zeros((rows, 4, hidden), dtype=torch.bfloat16)
    prev_post = torch.ones((rows, 4), dtype=torch.float32)
    prev_comb = torch.eye(4, dtype=torch.float32).expand(rows, -1, -1).contiguous()
    pre_mix = torch.ones((rows, 4), dtype=torch.float32)
    pre_out = torch.empty_like(pre_mix)
    weights = mhc_mod.MHCWeights(
        fn=torch.zeros((24, 4 * hidden), dtype=torch.float32),
        scale=torch.ones((3,), dtype=torch.float32),
        base=torch.zeros((24,), dtype=torch.float32),
        norm=torch.ones((hidden,), dtype=torch.bfloat16),
    )
    scratch = mhc_mod.MHCScratch.allocate(rows, hidden, torch.device("cpu"))

    monkeypatch.setattr(mhc_mod, "supports_inplace_post_pre", lambda: True)
    monkeypatch.setattr(mhc_mod, "supports_inplace_finalize_mxfp8", lambda: True)
    monkeypatch.setattr(mhc_mod, "supports_finalize_mxfp8", lambda: False)
    with pytest.raises(ValueError, match="does not support emit_mxfp8"):
        mhc_mod.PreparedMHC(
            (x, res, prev_post, prev_comb),
            weights,
            scratch,
            session=None,
            name="test.mhc.inplace_fallback",
            workspace=None,
            rms_eps=1e-6,
            hc_eps=1e-6,
            sinkhorn_iters=1,
            norm_eps=1e-6,
            pre_mix=pre_mix,
            pre_out=pre_out,
            in_place_post_pre=True,
            emit_mxfp8=True,
        )

    # _finalize_plan also fails fast if an out-of-place tactic is chosen without bound_mxfp8 support.
    op = object.__new__(mhc_mod.PreparedMHC)
    op.plan = object()
    op.emit_mxfp8 = True
    monkeypatch.setattr(mhc_mod, "require_prepared", lambda plan, name: SimpleNamespace(partial_shape=(4,)))
    monkeypatch.setattr(mhc_mod.mhc, "supports_inplace_post_pre", lambda _s: False, raising=False)
    with pytest.raises(RuntimeError, match="does not expose bound_mxfp8_op"):
        op._finalize_plan()


def test_prepare_rank_exception_cleanup_closes_all_nine_collectives_and_dma_kwargs_simplified(
    monkeypatch,
):
    """Should Fix #3 + Subtract #1 + Subtract #2 regression tests."""
    # Subtract #1: _dma_runtime_kwargs omits sym_ag_fast_mode when None and accepts explicit value.
    def _modern_fn(*, use_memop_sync=False, sym_ag_fast_mode=1):
        pass

    assert bootstrap_mod._dma_runtime_kwargs(_modern_fn, use_memop_sync=True) == {"use_memop_sync": True}
    assert bootstrap_mod._dma_runtime_kwargs(_modern_fn, use_memop_sync=True, sym_ag_fast_mode=2) == {
        "use_memop_sync": True,
        "sym_ag_fast_mode": 2,
    }

    # Subtract #2: SplitLaggedMHC uses persistent_zeros directly for arrive_counter.
    pzeros_calls: list[tuple] = []

    def _fake_persistent_zeros(shape, dtype, device):
        pzeros_calls.append((shape, dtype, device))
        return torch.zeros(shape, dtype=dtype, device=device)

    monkeypatch.setattr(mhc_overlap_mod, "persistent_zeros", _fake_persistent_zeros)
    monkeypatch.setattr(mhc_overlap_mod, "supports_readonly_fn_fused_m18", lambda: True)
    monkeypatch.setattr(mhc_overlap_mod, "register_finalizer", lambda *_a, **_kw: None)
    import b12x.norm.mhc as b12x_mhc

    monkeypatch.setattr(b12x_mhc, "supports_split_lagged", lambda *_a, **_kw: True)
    monkeypatch.setattr(b12x_mhc, "split_lagged_partials_shape", lambda t, h: (t, 24))
    from ignition.preparation.scratch import ScratchArena

    class _FakeArena(ScratchArena):
        overlap = True
        auxiliary_stream = SimpleNamespace(cuda_stream=0)

    arena = object.__new__(_FakeArena)
    hidden = 5120
    sl = mhc_overlap_mod.SplitLaggedMHC(
        (torch.zeros((4, 4, hidden), dtype=torch.bfloat16),),
        mhc_mod.MHCWeights(
            fn=torch.zeros((24, 4 * hidden), dtype=torch.float32),
            scale=torch.ones((3,), dtype=torch.float32),
            base=torch.zeros((24,), dtype=torch.float32),
            norm=torch.ones((hidden,), dtype=torch.bfloat16),
        ),
        session=None,
        workspace=arena,
        rms_eps=1e-6,
        hc_eps=1e-6,
        sinkhorn_iters=1,
        norm_eps=1e-6,
    )
    assert len(pzeros_calls) == 1
    assert pzeros_calls[0][0] == (1,) and pzeros_calls[0][1] == torch.int32
    assert sl.arrive_counter is not None and int(sl.arrive_counter.item()) == 0

    # Should Fix #3 (behavioral): execute bootstrap.prepare_rank() with stubbed factories so
    # all 9 collectives + small_peer_slab + push_v2_inbox + grammar_delivery + tiered are
    # created, then raise inside session.tune() and verify EVERY resource's .close() runs!
    closed_resources = _run_prepare_rank_tune_failure(monkeypatch)
    expected_closed = {
        "collective",
        "prefill_collective",
        "draft_vocabulary_collective",
        "vocabulary_collective",
        "sampling_collective",
        "logprob_collective",
        "kv_collective",
        "context_collective",
        "result_collective",
        "small_peer_slab",
        "push_v2_inbox",
        "grammar_delivery",
        "tiered",
    }
    assert expected_closed <= set(closed_resources)


def _run_prepare_rank_tune_failure(
    monkeypatch,
    *,
    failing_closers: tuple[str, ...] = (),
) -> list[str]:
    import contextlib
    from dataclasses import dataclass, replace
    import json
    import sys
    import tempfile
    import types
    from pathlib import Path
    from hyperflare_recipes.recipes.deepseek41 import bootstrap as bootstrap_mod

    closed_resources: list[str] = []
    fail_set = set(failing_closers)

    class _CloseTracker:
        def __init__(self, label: str, **attrs):
            self.label = label
            for k, v in attrs.items():
                setattr(self, k, v)

        def close(self):
            closed_resources.append(self.label)
            if self.label in fail_set:
                raise RuntimeError(f"simulated close failure in {self.label}")

    @dataclass
    class _StubTables:
        timings: object = None
        geometry: object = None
        prefetch_mailboxes: object = None
        readiness_runtime: object = None
        share_token_map: bool = False

        def buffers(self):
            return {}

    @dataclass
    class _StubDataclass:
        field_a: int = 0
        grammar_mask: object = None
        pending_token: object = None

        def buffers(self):
            return {}

    with tempfile.TemporaryDirectory() as tmpdir:
        meta_dir = Path(tmpdir)
        (meta_dir / "config.json").write_text(json.dumps({"max_position_embeddings": 131072}))

        class _StubPeerSlab(_CloseTracker):
            def __init__(self, *_a, **_kw):
                super().__init__("small_peer_slab")

        fake_peer_storage_mod = types.ModuleType("ignition.preparation.peer_storage")
        fake_peer_storage_mod.PeerSlab = _StubPeerSlab
        monkeypatch.setitem(sys.modules, "ignition.preparation.peer_storage", fake_peer_storage_mod)
        fake_h24_mod = types.ModuleType("b12x.attention._shared.mla.h24_decode")
        fake_h24_mod.shared_split_arrive = lambda _dev: None
        monkeypatch.setitem(sys.modules, "b12x.attention._shared.mla.h24_decode", fake_h24_mod)

        # Lightweight stubs for CUDA calls & factories prior to session.tune().
        monkeypatch.setattr(torch.cuda, "set_device", lambda *_a, **_kw: None)
        monkeypatch.setattr(torch.cuda, "memory_allocated", lambda *_a, **_kw: 0)
        monkeypatch.setattr(torch.cuda, "empty_cache", lambda *_a, **_kw: None)
        monkeypatch.setattr(bootstrap_mod, "release_unused", lambda: None)
        monkeypatch.setattr(bootstrap_mod, "inspect_indexed_checkpoint", lambda _p: SimpleNamespace(metadata_path=meta_dir, snapshot=meta_dir, shards=()))
        monkeypatch.setattr(
            "hyperflare_recipes.components.model.validate_max_position_embeddings",
            lambda *_a, **_kw: None,
        )
        monkeypatch.setattr(
            bootstrap_mod,
            "CollectivePreparation",
            lambda _g: SimpleNamespace(spans_hosts=False),
        )
        monkeypatch.setattr(
            "hyperflare_recipes.components.sm103.is_sm103",
            lambda *_a, **_kw: False,
        )
        monkeypatch.setattr(
            "hyperflare_recipes.recipes.deepseek41.trellismx.resolve_trellismx_source",
            lambda *_a, **_kw: None,
        )
        monkeypatch.setattr(
            "hyperflare_recipes.recipes.deepseek41.trellismx.trellismx_predictor_model_tag",
            lambda *_a, **_kw: None,
        )
        monkeypatch.setattr(
            bootstrap_mod,
            "_resolve_resident_canonical_offload_params",
            lambda params, **_kw: params,
        )
        tiered_stub = _CloseTracker(
            "tiered",
            enabled=False,
            shares_resident_slabs=False,
            packer=None,
            bind_weights=lambda *_a, **_kw: None,
            identity_fields=lambda: {},
            register_buffers=lambda *_a, **_kw: None,
        )
        monkeypatch.setattr(
            "hyperflare_recipes.components.tiered_moe_offload.TieredMoeAttachment.configure",
            classmethod(lambda cls, *_a, **_kw: tiered_stub),
        )
        fake_model_cfg = SimpleNamespace(
            decoder_start=None,
            is_exl3=False,
            text={"candidate_source_layer_id": 0},
        )
        @dataclass
        class _StubWeights:
            config: object
            allocated_bytes: int = 0
            vision: object = None
            steering: object = None
            draft: object = None
            head: object = None

        fake_weights = _StubWeights(config=fake_model_cfg)
        monkeypatch.setattr(
            bootstrap_mod.ModelWeights,
            "load",
            staticmethod(lambda *_a, **_kw: fake_weights),
        )
        monkeypatch.setattr(bootstrap_mod, "persistent_zeros", lambda *_a, **_kw: torch.zeros(1))
        monkeypatch.setattr(bootstrap_mod, "grammar_delivery_enabled", lambda **_kw: False)
        monkeypatch.setattr(
            bootstrap_mod.Tables,
            "prepare",
            staticmethod(lambda *_a, **_kw: _StubTables(geometry=SimpleNamespace(layer_ids=()))),
        )
        monkeypatch.setattr(
            bootstrap_mod,
            "continuation_layout",
            lambda *_a, **_kw: SimpleNamespace(snapshot_capacity=lambda _b: 1, row_bytes=1024),
        )
        monkeypatch.setattr(bootstrap_mod, "page_bytes", lambda *_a, **_kw: 1024)
        monkeypatch.setattr(bootstrap_mod, "virtual_device_memory", lambda *_a, **_kw: 64 << 30)
        monkeypatch.setattr(
            bootstrap_mod.ContinuationPool,
            "allocate",
            staticmethod(
                lambda *_a, **_kw: SimpleNamespace(
                    backing=None,
                    memory_capacity=1,
                    clear_for_preparation=lambda: None,
                )
            ),
        )
        monkeypatch.setattr(bootstrap_mod, "_pack_dataclass_persistent", lambda obj, **_kw: (obj, ()))
        monkeypatch.setattr(bootstrap_mod.DeviceRequestState, "allocate", staticmethod(lambda *_a, **_kw: _StubDataclass()))
        monkeypatch.setattr(bootstrap_mod.BatchInputs, "allocate", staticmethod(lambda *_a, **_kw: _StubDataclass()))
        monkeypatch.setattr(bootstrap_mod.AdmissionBuffers, "allocate", staticmethod(lambda *_a, **_kw: _StubDataclass()))
        monkeypatch.setattr(bootstrap_mod.StateCommands, "allocate", staticmethod(lambda *_a, **_kw: _StubDataclass()))
        monkeypatch.setattr(bootstrap_mod.CompletionOutputs, "allocate", staticmethod(lambda *_a, **_kw: _StubDataclass()))
        monkeypatch.setattr(
            bootstrap_mod,
            "attach_recipe_grammar_delivery",
            lambda *_a, **_kw: _CloseTracker("grammar_delivery"),
        )
        monkeypatch.setattr(
            bootstrap_mod,
            "_small_peer_slab_bytes",
            lambda *_a, **_kw: 2 << 20,
        )
        monkeypatch.setattr(
            bootstrap_mod,
            "_collective_runtimes",
            lambda *_a, **_kw: (
                _CloseTracker("collective"),
                _CloseTracker("prefill_collective", all_reduce_capable=True, max_bytes=1024),
                _CloseTracker("vocabulary_collective"),
                _CloseTracker("result_collective"),
                _CloseTracker("draft_vocabulary_collective"),
            ),
        )
        monkeypatch.setattr(
            bootstrap_mod,
            "_kv_gather_runtime",
            lambda *_a, **_kw: _CloseTracker("kv_collective"),
        )
        monkeypatch.setattr(
            bootstrap_mod,
            "_context_gather_runtime",
            lambda *_a, **_kw: _CloseTracker("context_collective"),
        )
        ag_labels = iter(("sampling_collective", "logprob_collective"))
        monkeypatch.setattr(
            bootstrap_mod,
            "create_all_gather_runtime",
            lambda *_a, **_kw: _CloseTracker(next(ag_labels)),
        )
        monkeypatch.setattr(
            bootstrap_mod,
            "_allocate_push_v2_inbox",
            lambda *_a, **_kw: _CloseTracker("push_v2_inbox", peer_ptrs=None),
        )
        monkeypatch.setattr(
            bootstrap_mod,
            "effective_backbone_scale_compression",
            lambda *_a, **_kw: "none",
        )
        monkeypatch.setattr(bootstrap_mod, "_preparation_identity_payload", lambda *_a, **_kw: {})
        monkeypatch.setattr(bootstrap_mod, "build_forward_namespace", lambda *_a, **_kw: {})

        class _BoomSession:
            def __init__(self, *_a, **_kw):
                pass

            def __enter__(self):
                return self

            def register_benchmark_resource(self, *_a, **_kw):
                pass

            def register_scratch(self, *_a, **_kw):
                pass

            def tune(self, *_a, **_kw):
                raise RuntimeError("simulated tune failure")

        monkeypatch.setattr(bootstrap_mod, "RecordedPreparationSession", _BoomSession)
        monkeypatch.setattr(bootstrap_mod, "ScratchArena", lambda *_a, **_kw: SimpleNamespace())
        monkeypatch.setattr(bootstrap_mod.Scratch, "allocate", staticmethod(lambda *_a, **_kw: SimpleNamespace()))
        monkeypatch.setattr(bootstrap_mod, "_forward_factories", lambda *_a, **_kw: (None, None))
        monkeypatch.setattr(bootstrap_mod.PromptScoring, "allocate", staticmethod(lambda *_a, **_kw: None))
        monkeypatch.setattr(bootstrap_mod, "_has_terminal_prefill_op", lambda: False)
        monkeypatch.setattr(bootstrap_mod, "serving_modes", lambda *_a, **_kw: (False,))
        monkeypatch.setattr(bootstrap_mod, "_prepare_speculation_catalog", lambda *_a, **_kw: None)
        monkeypatch.setattr(bootstrap_mod, "_tuning_growth_scope", lambda *_a, **_kw: contextlib.nullcontext())
        monkeypatch.setattr(bootstrap_mod, "_compile_worker_scope", lambda *_a, **_kw: contextlib.nullcontext())
        monkeypatch.setattr(bootstrap_mod, "_materialize_unbacked_pools", lambda *_a, **_kw: None)
        monkeypatch.setattr(
            bootstrap_mod,
            "with_autotune_effort",
            lambda fn: fn,
        )

        pol = DeepSeek41TP3Policy.resolve(world_size=3, resident_budget_bytes=128 << 30)
        pol = replace(
            pol,
            memory=replace(
                pol.memory,
                tight_vram_export=False,
                peer_slab=True,
                examples_pool_flush_bytes=0,
                scratch_pool_split=0,
            ),
            prefill=replace(pol.prefill, staged_compile=False),
        )
        cfg = SimpleNamespace(
            sm103=None,
            devices=(0, 1, 2),
            lcm_shards=None,
            policy=pol,
            context=8192,
            tiered_moe_offload=SimpleNamespace(enabled=False, uses_shared_extents=False),
            prefill_capacities=(),
            batch_capacities=(),
            packed_prefill_max_tokens=0,
            packed_prefill_shapes_for=lambda **_kw: (),
            speculative_shapes=(),
            packed_speculative_shapes=(),
            speculative_widths=(1,),
            row_shard_prefill=False,
            row_shard_attention=False,
            is_exl3=False,
            trellismx_source=None,
            tuning_replica=None,
            kernel_cache=None,
            dspark=False,
            mtp_only=False,
            is_dfly2=False,
            draft_tokens=0,
            expert_scale_compression="none",
            draft_head_quantization=None,
            markov_head_quantization=None,
            vocabulary_parallel_sampling=True,
            steering_sidecar=None,
            prefill_chunk_size=1024,
            decode_tokens=8,
            snapshot_budget_bytes=1 << 20,
            request_capacity=1,
            kv_pages=4,
            packed_verification=False,
            completion_token_capacity=16,
            compile_workers=0,
            autotune_effort="default",
            native_dense_activations=False,
            lock_gpu_clocks=False,
            headroom_bytes=0,
            stream_overlap=False,
            prompt_logprobs=False,
            image_concurrency=0,
            mla_compute_mode="bf16",
            compile_decoder=False,
        )
        class _StubScratchPool:
            def __init__(self):
                self.unbacked = False

            def __enter__(self):
                return self

            def __exit__(self, *_a):
                return False

            def release_backing(self):
                self.unbacked = True

            def materialize(self):
                self.unbacked = False

            def retire(self, *, discard_unbacked: bool = False):
                self.unbacked = False

        monkeypatch.setattr(torch.cuda, "synchronize", lambda *_a, **_kw: None)
        core_storage = SimpleNamespace(
            peer_storage=object(),
            transient=lambda: contextlib.nullcontext(),
            host_allocate=lambda *_a, **_kw: None,
            scratch_pool=lambda: _StubScratchPool(),
        )
        with pytest.raises(RuntimeError, match="simulated tune failure"):
            bootstrap_mod.prepare_rank(
                meta_dir,
                cfg,
                rank=0,
                group=object(),
                progress=None,
                core_storage=core_storage,
            )

    return closed_resources


@pytest.mark.parametrize(
    "failing_closers",
    [
        ("grammar_delivery",),
        ("tiered",),
        ("push_v2_inbox",),
        ("grammar_delivery", "tiered", "push_v2_inbox"),
    ],
)
def test_prepare_rank_exception_cleanup_survives_failing_early_closers(
    monkeypatch, failing_closers: tuple[str, ...]
):
    """Failing grammar_delivery/tiered/push_v2_inbox .close() must not prevent closing all 9 collectives or mask the primary exception."""
    closed_resources = _run_prepare_rank_tune_failure(
        monkeypatch, failing_closers=failing_closers
    )
    expected_closed = {
        "collective",
        "prefill_collective",
        "draft_vocabulary_collective",
        "vocabulary_collective",
        "sampling_collective",
        "logprob_collective",
        "kv_collective",
        "context_collective",
        "result_collective",
        "small_peer_slab",
        "push_v2_inbox",
        "grammar_delivery",
        "tiered",
    }
    assert expected_closed <= set(closed_resources)


def test_ffn_hc_mxfp8_guard_requires_inplace_finalize_when_inplace_post_pre(monkeypatch):
    """_can_post_pre_mxfp8 mirrors PreparedMHC.__init__ so partial b12x builds fall back cleanly on ffn_hc."""
    from hyperflare_recipes.recipes.deepseek41 import decoder as dec_mod

    st_large = mhc_mod.POST_PRE_INPLACE_MIN_TOKENS
    st_small = max(1, mhc_mod.POST_PRE_INPLACE_MIN_TOKENS - 1)

    # Partial b12x: finalize_mxfp8 + inplace_post_pre present, but inplace_finalize_mxfp8 missing.
    monkeypatch.setattr(dec_mod, "supports_finalize_mxfp8", lambda: True)
    monkeypatch.setattr(dec_mod, "supports_inplace_post_pre", lambda: True)
    monkeypatch.setattr(dec_mod, "supports_inplace_finalize_mxfp8", lambda: False)
    assert dec_mod._can_post_pre_mxfp8(st_large, in_place=True) is False
    assert dec_mod._can_post_pre_mxfp8(st_large, in_place=False) is True
    assert dec_mod._can_post_pre_mxfp8(st_small, in_place=True) is True

    # Missing out-of-place finalize_mxfp8 fails closed in all modes.
    monkeypatch.setattr(dec_mod, "supports_finalize_mxfp8", lambda: False)
    monkeypatch.setattr(dec_mod, "supports_inplace_finalize_mxfp8", lambda: True)
    assert dec_mod._can_post_pre_mxfp8(st_large, in_place=True) is False
    assert dec_mod._can_post_pre_mxfp8(st_large, in_place=False) is False

    # Missing inplace_post_pre fails closed when in_place=True and st >= POST_PRE_INPLACE_MIN_TOKENS.
    monkeypatch.setattr(dec_mod, "supports_finalize_mxfp8", lambda: True)
    monkeypatch.setattr(dec_mod, "supports_inplace_post_pre", lambda: False)
    monkeypatch.setattr(dec_mod, "supports_inplace_finalize_mxfp8", lambda: True)
    assert dec_mod._can_post_pre_mxfp8(st_large, in_place=True) is False
    assert dec_mod._can_post_pre_mxfp8(st_large, in_place=False) is True

    # Full support returns True.
    monkeypatch.setattr(dec_mod, "supports_inplace_post_pre", lambda: True)
    assert dec_mod._can_post_pre_mxfp8(st_large, in_place=True) is True


_CUDA_ONLY = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires FLARE_RUN_CUDA_TESTS=1 and an assigned SM120+ GPU",
)


@_CUDA_ONLY
def test_cuda_split_lagged_mhc_arrive_counter_multi_graph_replay():
    """Layer-2 GPU test: SplitLaggedMHC + arrive_counter self-resets across >=3 captured CUDA-graph replays."""
    from b12x.norm.mhc import supports_split_lagged
    from b12x.preparation import PreparationSession
    from ignition.preparation.scratch import ScratchArena

    device = torch.device("cuda")
    tokens, hidden = 4, 5120
    if not supports_split_lagged(device, tokens, hidden, torch.bfloat16):
        pytest.skip("device does not support SplitLaggedMHC")

    torch.manual_seed(5101)
    x = torch.randn((tokens, hidden), dtype=torch.bfloat16, device=device) * 0.25
    residual = torch.randn((tokens, 4, hidden), dtype=torch.bfloat16, device=device) * 0.25
    prev_post = torch.rand((tokens, 4), dtype=torch.float32, device=device)
    prev_comb = torch.softmax(torch.randn((tokens, 4, 4), dtype=torch.float32, device=device), dim=-1)
    pre_mix = torch.softmax(torch.randn((tokens, 4), dtype=torch.float32, device=device), dim=-1)
    weights = mhc_mod.MHCWeights(
        fn=torch.randn((24, 4 * hidden), dtype=torch.float32, device=device) * 0.02,
        scale=torch.full((3,), 0.1, dtype=torch.float32, device=device),
        base=torch.zeros((24,), dtype=torch.float32, device=device),
        norm=torch.ones((hidden,), dtype=torch.bfloat16, device=device),
    )

    arena = ScratchArena(device, overlap=True)
    sl = mhc_overlap_mod.SplitLaggedMHC(
        (x, residual, prev_post, prev_comb),
        weights,
        session=PreparationSession(compile_workers=0),
        workspace=arena,
        rms_eps=1e-20,
        hc_eps=1e-6,
        sinkhorn_iters=20,
        norm_eps=1e-20,
    )
    if mhc_overlap_mod.supports_readonly_fn_fused_m18():
        assert sl.arrive_counter is not None
        assert int(sl.arrive_counter.item()) == 0

    def _step(x_, r_, pp_, pc_, pm_):
        out_, y_, _, _ = sl.post_y_norm(x_, r_, pp_, pc_, pre_mix=pm_)
        pend = sl.start_sinkhorn(out_, y_)
        dep = y_ + 0.0
        post_, comb_, pre_ = sl.finish_sinkhorn(pend, dep)
        return out_, y_, post_, comb_, pre_

    cap_stream = torch.cuda.Stream(device=device)
    gx, gr, gpp, gpc, gpm = x.clone(), residual.clone(), prev_post.clone(), prev_comb.clone(), pre_mix.clone()
    torch.cuda.synchronize()
    with torch.cuda.stream(cap_stream):
        _step(gx, gr, gpp, gpc, gpm)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=cap_stream):
        g_out = _step(gx, gr, gpp, gpc, gpm)

    # Replay 3 times with distinct inputs and verify parity + arrive_counter self-reset to 0 after every replay.
    for seed in (5102, 5103, 5104):
        torch.manual_seed(seed)
        nx = torch.randn_like(gx) * 0.25
        nr = torch.randn_like(gr) * 0.25
        npp = torch.rand_like(gpp)
        npc = torch.softmax(torch.randn_like(gpc), dim=-1)
        npm = torch.softmax(torch.randn_like(gpm), dim=-1)
        with torch.cuda.stream(cap_stream):
            gx.copy_(nx)
            gr.copy_(nr)
            gpp.copy_(npp)
            gpc.copy_(npc)
            gpm.copy_(npm)
            graph.replay()
        torch.cuda.synchronize()
        replayed = tuple(t.clone() for t in g_out)
        if sl.arrive_counter is not None:
            assert int(sl.arrive_counter.item()) == 0
        expected = _step(nx, nr, npp, npc, npm)
        torch.cuda.synchronize()
        for got, exp in zip(replayed, expected, strict=True):
            assert torch.isfinite(got).all()
            torch.testing.assert_close(got.float(), exp.float(), atol=1e-3, rtol=1e-3)


@_CUDA_ONLY
def test_cuda_shared_pool0_megakernel_workspace_graph_replay():
    """Layer-2 GPU test: shared pool0 workspace cuMemsetD8Async zeroing holds across repeated CUDA-graph replays."""
    device = torch.device("cuda")
    ws_nbytes = 1 << 20  # 1 MiB representative shared workspace
    cap_stream = torch.cuda.Stream(device=device)
    probe = torch.empty((2,), dtype=torch.int64, device=device)

    def _run():
        ws = mega_mod.allocate_layer_pool_workspace(ws_nbytes, device)
        before_sum = ws.to(torch.int64).sum()
        ws.fill_(0xA5)
        after_sum = ws.to(torch.int64).sum()
        probe[0] = before_sum
        probe[1] = after_sum
        return ws

    torch.cuda.synchronize()
    with torch.cuda.stream(cap_stream):
        _run()
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=cap_stream):
        _run()

    for _ in range(3):
        with torch.cuda.stream(cap_stream):
            graph.replay()
        torch.cuda.synchronize()
        assert int(probe[0].item()) == 0
        assert int(probe[1].item()) == 0xA5 * ws_nbytes


@_CUDA_ONLY
def test_cuda_ring_commit_compact_staging_graph_replay():
    """Layer-2 GPU test: PreparedRingCommit(compact_staging=True) commits exact wraparound bytes in CUDA graphs."""
    device = torch.device("cuda")
    window_tokens, token_capacity, record_bytes = 16, 6, 64
    offsets = (0, window_tokens * record_bytes)
    num_rows, batch = 4, 2
    backing = torch.zeros((num_rows, 2 * window_tokens * record_bytes), dtype=torch.uint8, device=device)
    rows = torch.tensor([1, 2], dtype=torch.int64, device=device)
    starts = torch.tensor([13, 0], dtype=torch.int64, device=device)

    commit = ring_commit_mod.PreparedRingCommit(
        backing,
        offsets,
        rows,
        starts,
        token_capacity=token_capacity,
        window_tokens=window_tokens,
        record_bytes=record_bytes,
        compact_staging=True,
    )
    assert commit.staging_offset == 0
    assert commit.staging_shape == (2, batch, token_capacity * record_bytes)
    staging = commit.staging.clone()
    commit.functional()

    counts = torch.tensor([5, 3], dtype=torch.int32, device=device)
    torch.manual_seed(5109)
    staging.copy_(torch.randint(1, 250, staging.shape, dtype=torch.uint8, device=device))

    cap_stream = torch.cuda.Stream(device=device)
    torch.cuda.synchronize()
    with torch.cuda.stream(cap_stream):
        commit(counts, staging=staging, rows=rows, starts=starts)
    torch.cuda.synchronize()

    backing.zero_()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=cap_stream):
        commit(counts, staging=staging, rows=rows, starts=starts)

    with torch.cuda.stream(cap_stream):
        graph.replay()
    torch.cuda.synchronize()

    # Row 0 (unused) and row 3 (untouched) remain all zero.
    assert int(backing[0].sum().item()) == 0
    assert int(backing[3].sum().item()) == 0
    # Verify exact wraparound commits for both regions and both requests.
    for reg_idx, off in enumerate(offsets):
        for req_idx, (r, st, cnt) in enumerate([(1, 13, 5), (2, 0, 3)]):
            for tok in range(cnt):
                slot = (st + tok) % window_tokens
                got = backing[r, off + slot * record_bytes : off + (slot + 1) * record_bytes]
                exp = staging[reg_idx, req_idx, tok * record_bytes : (tok + 1) * record_bytes]
                assert torch.equal(got, exp)


def test_prepared_attention_kv_ready_before_pdl_fallback_when_split_k_projection_returns_false(
    monkeypatch,
):
    """When prepare_split_k_projection returns False at finalize time, kv_ready_before_pdl is cleanly disabled instead of raising RuntimeError."""
    from b12x.preparation.types import FrozenMapping
    from hyperflare_recipes.recipes.deepseek41 import attention as ds41_attn

    # 1) PreparedAttention: prepare_projection_norm fallback disables kv_ready_before_pdl cleanly,
    #    _finalize_standalone_rope does not raise RuntimeError, and _run passes kv_ready_before_pdl=False.
    seen_kv_ready: list[bool] = []
    writer_calls: list[int] = []
    disable_calls: list[int] = []

    class _FakeRevisableMLA:
        def __init__(self):
            self.kv_ready_before_pdl = True

        def disable_kv_ready_before_pdl(self):
            disable_calls.append(1)
            self.kv_ready_before_pdl = False

        def uses_split_swa(self):
            return True

        def uses_kv_ready_before_pdl(self):
            return self.kv_ready_before_pdl

        def uses_q_rope(self):
            return False

        def uses_mxfp8_inv_rope_out(self):
            return False

        def __call__(self, query, window_indices, window_lengths, *, kv_ready_before_pdl=False, **kw):
            seen_kv_ready.append(kv_ready_before_pdl)
            return torch.zeros_like(query)

    class _FakeNormQuantFallback:
        fuse_kv_rope = False

        def prepare_split_k_projection(self, qkv, **kw):
            assert kw["fuse_swa_write"] is True
            assert kw["write_kv"] is False
            return False

        def __call__(self, projected, **kw):
            q_low = torch.zeros((projected.shape[0], 16), dtype=projected.dtype)
            wv = torch.zeros((projected.shape[0], 16), dtype=projected.dtype)
            return q_low, wv, None

    class _FakeWindowWriter:
        history = None

        def __call__(self, values, slots, **kw):
            writer_calls.append(int(values.shape[0]))

    attn = object.__new__(ds41_attn.PreparedAttention)
    attn.layer = 0
    attn.mode = "decode"
    attn.ratio = 0
    attn.dfly_indexed = False
    attn.split_swa_h24 = True
    attn._want_fuse_window_writer = True
    attn.split_k_norm = False
    attn.fuse_window_writer = False
    attn.staging_page_size = 16
    attn.window_page_size = 16
    attn._window_slot_dtype = torch.int32
    attn.window = torch.zeros((1, 128 * 528), dtype=torch.uint8)
    attn.owns_window_metadata = False
    attn.shard_rows = None
    attn.row_shard_attention = False
    attn.selectors = ()
    attn.index_query_uses_norm_quant = False
    attn.concurrent_query = None
    attn.index_side = None
    attn.global_kv = None
    attn.window_writer = _FakeWindowWriter()
    attn.window_norm = None
    attn.norm_quant = _FakeNormQuantFallback()
    attn.angles = SimpleNamespace(split=False, apply=lambda q, a: None)
    attn.q_b_fused_rope = False
    attn.q_b_dense_rope = False
    attn.fused_qkv_norm_rope = False
    attn.query_shape = (1, 24, 16)
    attn.token_offsets = torch.zeros((1,), dtype=torch.int32)
    attn.mla_fused_q_rope = False
    attn.mla_fuses_mxfp8_wo = False
    attn._want_mxfp8_wo = False
    attn.fused_mxfp8_wo = False
    attn.external_tail = False
    attn.mla_uses_request_page_table = False
    attn.dedup_map_indexed = False
    attn.standalone_q_rope = False

    class _FakeQKVProj:
        def __call__(self, x, **kw):
            return torch.zeros((x.shape[0], 32), dtype=x.dtype)

    monkeypatch.setattr(ds41_attn, "_is_quantized_projection", lambda p: isinstance(p, _FakeQKVProj))
    attn.projections = {
        "qkv_a": _FakeQKVProj(),
        "q_b": lambda q_low: torch.zeros((q_low.shape[0], 24 * 16), dtype=q_low.dtype),
    }
    attn.attention = _FakeRevisableMLA()
    attn.output_projection = lambda attended, **kw: torch.zeros((attended.shape[0], 16), dtype=attended.dtype)
    attn._attention_accepts_kv_ready_before_pdl = True
    attn._attention_uses_kv_ready_before_pdl = None

    attn.prepare_projection_norm()
    assert attn.split_k_norm is False
    assert attn.fuse_window_writer is False
    assert disable_calls == [1]
    assert attn.attention.kv_ready_before_pdl is False
    assert attn._attention_uses_kv_ready_before_pdl is False

    # _finalize_standalone_rope must succeed without raising RuntimeError.
    attn._finalize_standalone_rope()
    assert attn._attention_uses_kv_ready_before_pdl is False

    src = torch.zeros((1, 16), dtype=torch.bfloat16)
    meta = SimpleNamespace(starts=torch.zeros((1,), dtype=torch.int32), state_rows=torch.zeros((1,), dtype=torch.int32))
    indices = SimpleNamespace(
        angles={(False, 0): torch.zeros((1, 16), dtype=torch.float32)},
        window_indices=torch.zeros((1, 128), dtype=torch.int32),
        window_lengths=torch.ones((1,), dtype=torch.int32),
        window_slots=torch.zeros((1,), dtype=torch.int32),
    )
    attn._run(src, meta, (None, None, None), indices=indices, window_cache=attn.window)
    assert writer_calls == [1]
    assert seen_kv_ready == [False]

    # 2) Direct _finalize_standalone_rope fallback when kv_ready_before_pdl was still True on an
    #    attribute-only attention stub (without prepare_projection_norm having disabled it first).
    class _AttrOnlyMLA:
        def __init__(self):
            self.kv_ready_before_pdl = True

        def uses_split_swa(self):
            return True

        def uses_kv_ready_before_pdl(self):
            return self.kv_ready_before_pdl

    attn.attention = _AttrOnlyMLA()
    attn._attention_uses_kv_ready_before_pdl = None
    attn._finalize_standalone_rope()
    assert attn.attention.kv_ready_before_pdl is False
    assert attn._attention_uses_kv_ready_before_pdl is False

    # 3) Real PreparedCompressedMLA.disable_kv_ready_before_pdl() re-plans with kv_ready_before_pdl
    #    stripped from invocation, prepares via session.prepare(..., autotune=False), releases old_plan,
    #    and updates self.plan + self.kv_ready_before_pdl cleanly.
    plan_calls: list[tuple[object, object, object]] = []
    prepared_reqs: list[tuple[tuple, bool | None]] = []
    released_plans: list[object] = []
    result_closed: list[int] = []
    finalizers: list[object] = []

    class _FakeMLAPlan:
        def __init__(self, caps, invocation, override):
            self.caps = caps
            self.invocation = invocation
            self.override = override
            self.selection = SimpleNamespace(config="selected_cfg")
            self.uses_kv_ready = bool(invocation.get("kv_ready_before_pdl", False))

        def request(self, **kwargs):
            return SimpleNamespace(plan=self, **kwargs)

        def scratch_specs(self):
            return (SimpleNamespace(shape=(64,), dtype=torch.uint8, device=torch.device("cpu")),)

    class _FakeSession:
        prime = False

        def prepare(self, requests, *, autotune=None):
            prepared_reqs.append((tuple(requests), autotune))
            return SimpleNamespace(close=lambda: result_closed.append(1))

        def release(self, plan):
            released_plans.append(plan)

    def _fake_invocation_from_tensors(
        *, q, swa_k_cache, indexed_k_cache=None, attn_sink=None, out=None,
        swa_history_present=False, kv_ready_before_pdl=False,
    ):
        payload = {"swa_history_present": bool(swa_history_present)}
        if kv_ready_before_pdl:
            payload["kv_ready_before_pdl"] = True
        return FrozenMapping(payload)

    def _fake_mla_plan(caps, *, invocation=FrozenMapping(), override=None):
        p = _FakeMLAPlan(caps, invocation, override)
        plan_calls.append((caps, invocation, override))
        return p

    monkeypatch.setattr(compressed_mla_mod.mla, "invocation_from_tensors", _fake_invocation_from_tensors)
    monkeypatch.setattr(compressed_mla_mod.mla, "Caps", lambda **kw: SimpleNamespace(**kw))
    monkeypatch.setattr(compressed_mla_mod.mla, "plan", _fake_mla_plan)
    monkeypatch.setattr(compressed_mla_mod, "declare", lambda sess, reqs: None)
    monkeypatch.setattr(
        compressed_mla_mod,
        "register_finalizer",
        lambda sess, fn, workspace=None: finalizers.append(fn),
    )
    monkeypatch.setattr(compressed_mla_mod, "candidate_inputs", lambda factory, session=None: factory)
    monkeypatch.setattr(
        compressed_mla_mod,
        "require_prepared",
        lambda plan, name, device: SimpleNamespace(uses_kv_ready_before_pdl=plan.uses_kv_ready),
    )

    fake_session = _FakeSession()
    q = torch.zeros((1, 24, 512), dtype=torch.bfloat16)
    win = torch.zeros((1, 16 * 528), dtype=torch.uint8)
    idx = torch.zeros((1, 128), dtype=torch.int32)
    lens = torch.ones((1,), dtype=torch.int32)
    sink = torch.zeros((24,), dtype=torch.bfloat16)
    out = torch.zeros((1, 24, 512), dtype=torch.bfloat16)
    ws = torch.zeros((1024,), dtype=torch.uint8)

    comp = compressed_mla_mod.PreparedCompressedMLA(
        q, win, idx, lens, sink, out,
        window_page_size=16, mode="decode", decode_row_capacity=1,
        session=fake_session, name="layer0.attention", workspace=ws,
        swa_history_present=True, kv_ready_before_pdl=True,
    )
    old_plan = comp.plan
    assert comp.kv_ready_before_pdl is True
    assert comp.uses_kv_ready_before_pdl() is True
    assert len(plan_calls) == 1 and plan_calls[0][1].get("kv_ready_before_pdl") is True

    comp.disable_kv_ready_before_pdl()
    assert comp.kv_ready_before_pdl is False
    assert comp.uses_kv_ready_before_pdl() is False
    assert comp.plan is not old_plan
    assert len(plan_calls) == 2
    assert "kv_ready_before_pdl" not in plan_calls[1][1]
    assert plan_calls[1][2] == "selected_cfg"
    assert len(prepared_reqs) == 1
    assert prepared_reqs[0][1] is False
    assert prepared_reqs[0][0][0].name == "layer0.attention.no_kv_ready_pdl"
    assert result_closed == [1]
    assert released_plans == [old_plan]
    assert comp._kv_ready_fallback is None

    # Idempotent on repeated calls.
    comp.disable_kv_ready_before_pdl()
    assert len(plan_calls) == 2 and len(prepared_reqs) == 1

    # Functional finalization binds scratch_layout from the revised plan and clears inputs/fallback.
    comp.functional(session=fake_session, window=None)
    comp._finalize_functional()
    assert comp.scratch_layout == (((64,), torch.uint8),)
    assert comp.inputs is None and comp._kv_ready_fallback is None


def test_prepared_compressed_mla_disable_kv_ready_fail_closed_bound_cleanup_and_frozen_arena(
    monkeypatch,
):
    """disable_kv_ready_before_pdl fails closed without mutating state, avoids bound leaks, and handles frozen ScratchArena."""
    import gc
    import weakref

    from b12x.preparation.types import FrozenMapping
    from ignition.preparation.scratch import ScratchArena

    def _setup_stubs(*, fallback_scratch_bytes: int = 64, raise_on_release: bool = False):
        plan_calls: list[tuple[object, object, object]] = []
        prepared_reqs: list[tuple[tuple, bool | None]] = []
        released_plans: list[object] = []
        bind_calls: list[tuple[torch.Tensor, dict]] = []

        class _FakeMLAPlan:
            def __init__(self, caps, invocation, override):
                self.caps = caps
                self.invocation = invocation
                self.override = override
                self.selection = SimpleNamespace(config="selected_cfg")
                self.uses_kv_ready = bool(invocation.get("kv_ready_before_pdl", False))
                self.prepared = None
                self._nbytes = 64 if self.uses_kv_ready else fallback_scratch_bytes

            def request(self, **kwargs):
                return SimpleNamespace(plan=self, **kwargs)

            def scratch_specs(self):
                return (
                    SimpleNamespace(
                        shape=(self._nbytes,),
                        dtype=torch.uint8,
                        device=torch.device("cpu"),
                        nbytes=self._nbytes,
                    ),
                )

        class _FakeState:
            def __init__(self, plan):
                self._plan = plan
                self.uses_kv_ready_before_pdl = plan.uses_kv_ready

            def scratch_specs(self):
                return self._plan.scratch_specs()

            def bind_for_preparation(self, *, scratch, **inputs):
                bind_calls.append((scratch, dict(inputs)))
                return SimpleNamespace(scratch=scratch)

        class _FakeSession:
            prime = False

            def prepare(self, requests, *, autotune=None):
                prepared_reqs.append((tuple(requests), autotune))
                for req in requests:
                    state = _FakeState(req.plan)
                    if req.prepare_call is not None:
                        req.prepare_call(state)
                    req.plan.prepared = SimpleNamespace(state=state)
                return SimpleNamespace(close=lambda: None)

            def release(self, plan):
                released_plans.append(plan)
                if raise_on_release:
                    raise RuntimeError("simulated release failure")

        def _fake_invocation_from_tensors(
            *, q, swa_k_cache, indexed_k_cache=None, attn_sink=None, out=None,
            swa_history_present=False, kv_ready_before_pdl=False,
        ):
            payload = {"swa_history_present": bool(swa_history_present)}
            if kv_ready_before_pdl:
                payload["kv_ready_before_pdl"] = True
            return FrozenMapping(payload)

        def _fake_mla_plan(caps, *, invocation=FrozenMapping(), override=None):
            p = _FakeMLAPlan(caps, invocation, override)
            plan_calls.append((caps, invocation, override))
            return p

        monkeypatch.setattr(compressed_mla_mod.mla, "invocation_from_tensors", _fake_invocation_from_tensors)
        monkeypatch.setattr(compressed_mla_mod.mla, "Caps", lambda **kw: SimpleNamespace(**kw))
        monkeypatch.setattr(compressed_mla_mod.mla, "plan", _fake_mla_plan)
        monkeypatch.setattr(compressed_mla_mod, "declare", lambda sess, reqs: None)
        monkeypatch.setattr(compressed_mla_mod, "register_finalizer", lambda sess, fn, workspace=None: None)
        monkeypatch.setattr(compressed_mla_mod, "candidate_inputs", lambda factory, session=None: factory)
        monkeypatch.setattr(
            compressed_mla_mod,
            "require_prepared",
            lambda plan, name, device: SimpleNamespace(uses_kv_ready_before_pdl=plan.uses_kv_ready),
        )
        return _FakeSession, plan_calls, prepared_reqs, released_plans, bind_calls

    def _make_comp(session, workspace):
        q = torch.zeros((1, 24, 512), dtype=torch.bfloat16)
        win = torch.zeros((1, 16 * 528), dtype=torch.uint8)
        idx = torch.zeros((1, 128), dtype=torch.int32)
        lens = torch.ones((1,), dtype=torch.int32)
        sink = torch.zeros((24,), dtype=torch.bfloat16)
        out = torch.zeros((1, 24, 512), dtype=torch.bfloat16)
        return compressed_mla_mod.PreparedCompressedMLA(
            q, win, idx, lens, sink, out,
            window_page_size=16, mode="decode", decode_row_capacity=1,
            session=session, name="layer0.attention", workspace=workspace,
            swa_history_present=True, kv_ready_before_pdl=True,
        )

    # (a1) Fail closed when session is None or lacks .prepare: no new plan, no flag mutation.
    _FakeSession, plan_calls, prepared_reqs, released_plans, _ = _setup_stubs()
    for bad_session in (None, SimpleNamespace()):
        comp = _make_comp(bad_session, torch.zeros((256,), dtype=torch.uint8))
        old_plan = comp.plan
        before_plans = len(plan_calls)
        with pytest.raises(RuntimeError, match="without an active preparation session"):
            comp.disable_kv_ready_before_pdl()
        assert comp.kv_ready_before_pdl is True
        assert comp.plan is old_plan
        assert len(plan_calls) == before_plans

    # (a2) Fail closed after fallback metadata is released (no state divergence).
    live_session = _FakeSession()
    comp = _make_comp(live_session, torch.zeros((256,), dtype=torch.uint8))
    old_plan = comp.plan
    comp.release_kv_ready_fallback()
    with pytest.raises(RuntimeError, match="fallback metadata was released"):
        comp.disable_kv_ready_before_pdl()
    assert comp.kv_ready_before_pdl is True
    assert comp.plan is old_plan

    # (a3) Fail closed if declaration inputs were already released.
    comp = _make_comp(live_session, torch.zeros((256,), dtype=torch.uint8))
    old_plan = comp.plan
    comp.inputs = None
    with pytest.raises(RuntimeError, match="released declaration inputs"):
        comp.disable_kv_ready_before_pdl()
    assert comp.kv_ready_before_pdl is True
    assert comp.plan is old_plan

    # (a4) session.release(old_plan) errors are NOT silently swallowed.
    _FakeSessionBoom, _, _, _, _ = _setup_stubs(raise_on_release=True)
    boom_session = _FakeSessionBoom()
    comp = _make_comp(boom_session, torch.zeros((256,), dtype=torch.uint8))
    old_plan = comp.plan
    with pytest.raises(RuntimeError, match="simulated release failure"):
        comp.disable_kv_ready_before_pdl()
    assert comp.plan is not old_plan
    assert comp.kv_ready_before_pdl is False

    # (c) Bound-mode cleanup: _kv_ready_fallback holds zero tensors, zero workspace, and
    #     only a weakref to session so session is garbage-collected immediately once dropped.
    _FakeSession, _, _, _, _ = _setup_stubs()
    ephemeral_session = _FakeSession()
    session_ref = weakref.ref(ephemeral_session)
    bound_arena = ScratchArena(torch.device("cpu"))
    comp_bound = _make_comp(ephemeral_session, bound_arena)
    assert comp_bound._kv_ready_fallback is not None
    assert not any(
        isinstance(item, (torch.Tensor, ScratchArena))
        for item in comp_bound._kv_ready_fallback
    )
    del ephemeral_session
    gc.collect()
    assert session_ref() is None
    old_bound_plan = comp_bound.plan
    with pytest.raises(RuntimeError, match="without an active preparation session"):
        comp_bound.disable_kv_ready_before_pdl()
    assert comp_bound.kv_ready_before_pdl is True
    assert comp_bound.plan is old_bound_plan

    # (d1) Frozen ScratchArena fitting revised plan in bound mode: succeeds and rebinds cleanly.
    _FakeSession, _, _, released_plans, bind_calls = _setup_stubs(fallback_scratch_bytes=64)
    sess = _FakeSession()
    arena_ok = ScratchArena(torch.device("cpu"))
    comp_fit = _make_comp(sess, arena_ok)
    comp_fit.rebind()
    arena_ok.freeze()
    old_fit_plan = comp_fit.plan
    comp_fit.disable_kv_ready_before_pdl()
    assert comp_fit.kv_ready_before_pdl is False
    assert comp_fit.plan is not old_fit_plan
    assert comp_fit.scratch.untyped_storage().data_ptr() == arena_ok.tensor.untyped_storage().data_ptr()
    assert released_plans == [old_fit_plan]
    assert len(bind_calls) == 1

    # (d2) Frozen ScratchArena too small in bound mode: fails closed without mutating plan/flag/arena.
    _FakeSession, _, _, released_plans, _ = _setup_stubs(fallback_scratch_bytes=512)
    sess = _FakeSession()
    arena_small_bound = ScratchArena(torch.device("cpu"))
    comp_small_bound = _make_comp(sess, arena_small_bound)
    comp_small_bound.rebind()
    arena_small_bound.freeze()
    old_sb_plan = comp_small_bound.plan
    with pytest.raises(RuntimeError, match="frozen scratch arena cannot fit"):
        comp_small_bound.disable_kv_ready_before_pdl()
    assert comp_small_bound.kv_ready_before_pdl is True
    assert comp_small_bound.plan is old_sb_plan
    assert arena_small_bound.nbytes == 256

    # (d3) Frozen ScratchArena too small in functional mode: uses transient preparation scratch
    #      without touching the frozen ScratchArena and binds scratch_layout from the revised plan.
    _FakeSession, _, _, released_plans, bind_calls = _setup_stubs(fallback_scratch_bytes=512)
    sess = _FakeSession()
    arena_small_fn = ScratchArena(torch.device("cpu"))
    comp_small_fn = _make_comp(sess, arena_small_fn)
    comp_small_fn.functional(session=sess, window=None)
    comp_small_fn.rebind()
    arena_small_fn.freeze()
    old_sf_plan = comp_small_fn.plan
    comp_small_fn.disable_kv_ready_before_pdl()
    assert comp_small_fn.kv_ready_before_pdl is False
    assert comp_small_fn.plan is not old_sf_plan
    assert comp_small_fn.scratch is None
    assert arena_small_fn.nbytes == 256
    assert len(bind_calls) == 1
    assert bind_calls[0][0].untyped_storage().data_ptr() != arena_small_fn.tensor.untyped_storage().data_ptr()
    assert released_plans == [old_sf_plan]
    comp_small_fn._finalize_functional()
    assert comp_small_fn.scratch_layout == (((512,), torch.uint8),)
    assert comp_small_fn.inputs is None and comp_small_fn._kv_ready_fallback is None


def test_real_prepared_attention_finalizer_ordering_and_kv_ready_fallback_on_frozen_arena(
    monkeypatch,
):
    """Real PreparedAttention registers prepare_projection_norm -> _finalize_standalone_rope -> attention._finalize_functional -> release_examples."""
    from b12x.preparation.types import FrozenMapping
    from hyperflare_recipes.components.paged_batch import Metadata
    from hyperflare_recipes.recipes.deepseek41 import attention as ds41_attn
    from ignition.preparation.scratch import ScratchArena

    class _PackedMXFP8:
        pass

    finalizer_log: list[tuple[str, object]] = []
    released_plans: list[object] = []
    prepared_names: list[str] = []

    class _FakeMLAPlan:
        def __init__(self, caps, invocation, override):
            self.caps = caps
            self.invocation = invocation
            self.override = override
            self.selection = SimpleNamespace(config="selected_cfg")
            self.uses_kv_ready = bool(invocation.get("kv_ready_before_pdl", False))
            self.prepared = None

        def request(self, **kwargs):
            return SimpleNamespace(plan=self, **kwargs)

        def scratch_specs(self):
            return (SimpleNamespace(shape=(64,), dtype=torch.uint8, device=torch.device("cpu")),)

    class _FakeState:
        def __init__(self, plan):
            self._plan = plan
            self.uses_kv_ready_before_pdl = plan.uses_kv_ready

        def scratch_specs(self):
            return self._plan.scratch_specs()

        def bind_for_preparation(self, *, scratch, **inputs):
            return SimpleNamespace(scratch=scratch)

    class _FakeSession:
        prime = False
        native_dense_activations = False

        def prepare(self, requests, *, autotune=None):
            assert autotune is False
            for req in requests:
                prepared_names.append(req.name)
                state = _FakeState(req.plan)
                if req.prepare_call is not None:
                    req.prepare_call(state)
                req.plan.prepared = SimpleNamespace(state=state)
            return SimpleNamespace(close=lambda: None)

        def release(self, plan):
            released_plans.append(plan)

    class _FakeQuantProj(SimpleNamespace):
        encoded = None
        encoded_layout = None

        def functional(self, **kw):
            return self

    class _FakeNormQuant:
        def __init__(self, *a, **kw):
            self.encoded = object()
            self.plan = object()
            self.weights = (torch.ones(1280), torch.ones(512))
            self.kv_rope_dim = 0

        @staticmethod
        def supports_reduce_norm():
            return True

        @staticmethod
        def supports_fuse_kv_rope():
            return False

        @staticmethod
        def supports_kv_rope():
            return False

        def functional(self, **kw):
            return self

        def prepare_split_k_projection(self, qkv, **kw):
            return False

    class _FakeWriter:
        def __init__(self, *a, **kw):
            self.history = None
            self.plan = object()

        def functional(self, **kw):
            return self

    class _FakeOutProj:
        def __init__(self, *a, **kw):
            self.plan = object()
            self._fused_inv_rope = False

        def functional(self, **kw):
            return self

        def supports_prequantized(self):
            return False

    def _record_finalizer(sess, fn, workspace=None):
        if workspace is None:
            finalizer_log.append((getattr(fn, "__name__", repr(fn)), fn))

    def _fake_invocation_from_tensors(
        *, q, swa_k_cache, indexed_k_cache=None, attn_sink=None, out=None,
        swa_history_present=False, kv_ready_before_pdl=False,
    ):
        payload = {"swa_history_present": bool(swa_history_present)}
        if kv_ready_before_pdl:
            payload["kv_ready_before_pdl"] = True
        return FrozenMapping(payload)

    monkeypatch.setattr(ds41_attn.mxfp8, "MXFP8Rows", _PackedMXFP8)
    monkeypatch.setattr(ds41_attn.sm103_projection, "is_sm103", lambda dev: False)
    monkeypatch.setattr(ds41_attn.mla_norm_mxfp8, "is_supported", lambda dev: True)
    monkeypatch.setattr(ds41_attn, "QuantizedProjection", lambda *a, **kw: _FakeQuantProj(plan=object()))
    monkeypatch.setattr(ds41_attn, "_is_quantized_projection", lambda p: isinstance(p, _FakeQuantProj))
    monkeypatch.setattr(ds41_attn, "PreparedMLANormQuant", _FakeNormQuant)
    monkeypatch.setattr(ds41_attn, "PreparedCompressedCacheWriter", _FakeWriter)
    monkeypatch.setattr(ds41_attn, "PreparedGroupedOutputProjection", _FakeOutProj)
    monkeypatch.setattr(ds41_attn, "supports_split_swa_h24", lambda: True)
    monkeypatch.setattr(ds41_attn, "resolve_split_swa_h24", lambda **kw: True)
    monkeypatch.setattr(ds41_attn, "supports_kv_ready_before_pdl", lambda: True)
    monkeypatch.setattr(ds41_attn, "supports_prefill_mg_q_angles", lambda: False)
    monkeypatch.setattr(ds41_attn, "supports_prefill_mg_mxfp8_inv_rope_out", lambda: False)
    monkeypatch.setattr(ds41_attn, "register_finalizer", _record_finalizer)
    monkeypatch.setattr(compressed_mla_mod, "register_finalizer", _record_finalizer)
    monkeypatch.setattr(compressed_mla_mod, "declare", lambda sess, reqs: None)
    monkeypatch.setattr(compressed_mla_mod, "candidate_inputs", lambda factory, session=None: factory)
    monkeypatch.setattr(compressed_mla_mod.mla, "invocation_from_tensors", _fake_invocation_from_tensors)
    monkeypatch.setattr(compressed_mla_mod.mla, "Caps", lambda **kw: SimpleNamespace(**kw))
    monkeypatch.setattr(
        compressed_mla_mod.mla,
        "plan",
        lambda caps, *, invocation=FrozenMapping(), override=None: _FakeMLAPlan(caps, invocation, override),
    )
    monkeypatch.setattr(
        compressed_mla_mod,
        "require_prepared",
        lambda plan, name, device: SimpleNamespace(
            uses_swa_history=True,
            uses_kv_ready_before_pdl=plan.uses_kv_ready,
            uses_q_rope=False,
            uses_mxfp8_inv_rope_out=False,
        ),
    )

    session = _FakeSession()
    arena = ScratchArena(torch.device("cpu"))
    metadata = Metadata.allocate(4, 1, 1, "cpu", max_query_tokens=4)
    scratch = ds41_attn.AttentionScratch.allocate(4, 3, "cpu")
    config = SimpleNamespace(
        text={"compress_ratios": [0], "rms_norm_eps": 1e-20, "candidate_source_layer_id": 0},
        source=lambda layer: None,
    )
    pool = SimpleNamespace(
        config=config,
        window=lambda *a, **kw: torch.zeros((2, 128 * 528), dtype=torch.uint8),
    )
    weights = {
        "qkv_a": SimpleNamespace(weight=_PackedMXFP8()),
        "q_b": SimpleNamespace(weight=_PackedMXFP8()),
        "q_norm": torch.ones(1280, dtype=torch.bfloat16),
        "kv_norm": torch.ones(512, dtype=torch.bfloat16),
        "output": SimpleNamespace(groups=3, group_width=4096),
        "sink": torch.zeros(24, dtype=torch.bfloat16),
    }
    pol = DeepSeek41TP3Policy.resolve(world_size=3, resident_budget_bytes=128 << 30)

    attn = ds41_attn.PreparedAttention(
        0,
        weights,
        torch.zeros((4, 5120), dtype=torch.bfloat16),
        scratch,
        metadata,
        pool,
        None,
        mode="verify",
        world=3,
        session=session,
        name="layer0.attn",
        workspace=arena,
        policy=pol,
        pin_small_qproj=True,
    )

    names = [n for n, _ in finalizer_log]
    assert names.index("prepare_projection_norm") < names.index("_finalize_standalone_rope")
    assert names.index("_finalize_standalone_rope") < names.index("_finalize_functional")
    assert names.index("_finalize_functional") < names.index("release_examples")

    assert attn.attention.kv_ready_before_pdl is True
    assert attn.attention._is_functional is True
    old_plan = attn.attention.plan

    # Simulate RecordedPreparationSession.tune(): rebind + freeze ScratchArena, then run session finalizers.
    attn.attention.rebind()
    arena.freeze()
    for _, fn in finalizer_log:
        fn()

    assert attn.fuse_window_writer is False
    assert attn.attention.kv_ready_before_pdl is False
    assert attn._attention_uses_kv_ready_before_pdl is False
    assert attn.attention.plan is not old_plan
    assert prepared_names == ["layer0.attn.attention.no_kv_ready_pdl"]
    assert released_plans == [old_plan]
    assert attn.attention.scratch_layout == (((64,), torch.uint8),)
    assert attn.attention.inputs is None
    assert attn.attention._kv_ready_fallback is None

    # Also verify fallback triggered directly inside _finalize_standalone_rope (when
    # prepare_projection_norm is skipped) still runs BEFORE _finalize_functional!
    finalizer_log.clear()
    released_plans.clear()
    prepared_names.clear()
    arena2 = ScratchArena(torch.device("cpu"))
    attn2 = ds41_attn.PreparedAttention(
        0,
        weights,
        torch.zeros((4, 5120), dtype=torch.bfloat16),
        scratch,
        metadata,
        pool,
        None,
        mode="verify",
        world=3,
        session=session,
        name="layer0.attn2",
        workspace=arena2,
        policy=pol,
        pin_small_qproj=True,
    )
    old_plan2 = attn2.attention.plan
    attn2.attention.rebind()
    arena2.freeze()
    for fn_name, fn in finalizer_log:
        if fn_name == "prepare_projection_norm":
            continue  # Skip prepare_projection_norm so _finalize_standalone_rope handles the fallback
        fn()
    assert attn2.attention.kv_ready_before_pdl is False
    assert attn2._attention_uses_kv_ready_before_pdl is False
    assert attn2.attention.plan is not old_plan2
    assert prepared_names == ["layer0.attn2.attention.no_kv_ready_pdl"]
    assert released_plans == [old_plan2]
    assert attn2.attention._kv_ready_fallback is None


def test_disable_kv_ready_before_pdl_functional_mode_primed_session_uses_saved_window_descriptor(
    monkeypatch,
):
    """disable_kv_ready_before_pdl() succeeds in functional mode (window=None) under session.prime=True."""
    from b12x.preparation.types import FrozenMapping
    from hyperflare_recipes.components import compressed_mla as compressed_mla_mod
    from ignition.preparation.scratch import ScratchArena

    run_calls: list[dict[str, object]] = []
    released_plans: list[object] = []

    class _FakeMLAPlan:
        def __init__(self, caps, invocation, override):
            self.caps = caps
            self.invocation = invocation
            self.override = override
            self.selection = SimpleNamespace(config="selected_cfg")
            self.uses_kv_ready = bool(invocation.get("kv_ready_before_pdl", False))
            self.prepared = SimpleNamespace(
                state=SimpleNamespace(
                    uses_swa_history=True,
                    uses_kv_ready_before_pdl=self.uses_kv_ready,
                    uses_q_rope=False,
                    uses_mxfp8_inv_rope_out=False,
                )
            )

        def request(self, **kwargs):
            return SimpleNamespace(plan=self, **kwargs)

        def scratch_specs(self):
            return (SimpleNamespace(shape=(64,), dtype=torch.uint8, device=torch.device("cpu")),)

    class _FakeState:
        uses_swa_history = True
        uses_kv_ready_before_pdl = False
        uses_q_rope = False
        uses_mxfp8_inv_rope_out = False

        def scratch_specs(self):
            return (SimpleNamespace(shape=(64,), dtype=torch.uint8, device=torch.device("cpu")),)

        def bind_for_preparation(self, *, scratch, **bind_args):
            return SimpleNamespace(scratch=scratch, bind_args=bind_args)

        def run(self, binding, **kw):
            run_calls.append({"binding": binding, **kw})

    class _PrimedSession:
        prime = True

        def prepare(self, requests, *, autotune=None):
            assert autotune is False
            for req in requests:
                prepared_call = req.prepare_call(_FakeState())
                prepared_call.run()
            return SimpleNamespace(close=lambda: None)

        def release(self, plan):
            released_plans.append(plan)

    def _fake_invocation_from_tensors(
        *, q, swa_k_cache, indexed_k_cache=None, attn_sink=None, out=None,
        swa_history_present=False, kv_ready_before_pdl=False,
    ):
        payload = {"swa_history_present": bool(swa_history_present)}
        if kv_ready_before_pdl:
            payload["kv_ready_before_pdl"] = True
        return FrozenMapping(payload)

    monkeypatch.setattr(compressed_mla_mod.mla, "invocation_from_tensors", _fake_invocation_from_tensors)
    monkeypatch.setattr(compressed_mla_mod.mla, "Caps", lambda **kw: SimpleNamespace(**kw))
    monkeypatch.setattr(
        compressed_mla_mod.mla,
        "plan",
        lambda caps, *, invocation=FrozenMapping(), override=None: _FakeMLAPlan(caps, invocation, override),
    )
    monkeypatch.setattr(compressed_mla_mod, "declare", lambda sess, reqs: None)
    monkeypatch.setattr(compressed_mla_mod, "register_finalizer", lambda sess, fn, workspace=None: None)
    monkeypatch.setattr(compressed_mla_mod, "candidate_inputs", lambda factory, session=None: factory)
    monkeypatch.setattr(
        compressed_mla_mod,
        "require_prepared",
        lambda plan, name, device: plan.prepared.state,
    )

    page_size = 16
    row_bytes = page_size * 528
    padded_stride = row_bytes + 64
    window = torch.zeros((2, padded_stride), dtype=torch.uint8)[:, :row_bytes]
    assert window.shape == (2, row_bytes)
    assert window.stride() == (padded_stride, 1)

    session = _PrimedSession()
    arena = ScratchArena(torch.device("cpu"))
    q = torch.zeros((1, 24, 512), dtype=torch.bfloat16)
    idx = torch.zeros((1, 16), dtype=torch.int32)
    lens = torch.full((1,), 16, dtype=torch.int32)
    sink = torch.zeros((24,), dtype=torch.bfloat16)
    out = torch.zeros((1, 24, 512), dtype=torch.bfloat16)

    comp = compressed_mla_mod.PreparedCompressedMLA(
        q, window, idx, lens, sink, out,
        window_page_size=page_size, mode="decode", decode_row_capacity=1,
        session=session, name="layer0.primed_functional", workspace=arena,
        swa_history_present=True, kv_ready_before_pdl=True,
    )
    # Fallback metadata must retain zero tensor references (only primitive descriptors + weak session ref).
    assert comp._kv_ready_fallback is not None
    assert not any(isinstance(item, torch.Tensor) for item in comp._kv_ready_fallback)

    # functional(..., window=None) eagerly clears comp.window before finalizers execute.
    comp.functional(session=session, window=None)
    assert comp.window is None
    assert comp._is_functional is True
    old_plan = comp.plan

    comp.rebind()
    arena.freeze()
    comp.disable_kv_ready_before_pdl()

    assert comp.kv_ready_before_pdl is False
    assert comp.plan is not old_plan
    assert released_plans == [old_plan]
    assert comp._kv_ready_fallback is None
    assert len(run_calls) == 1
    swa_cache = run_calls[0]["swa_k_cache"]
    assert isinstance(swa_cache, torch.Tensor)
    assert tuple(swa_cache.shape) == (1, row_bytes)
    assert tuple(swa_cache.stride()) == (padded_stride, 1)
    assert run_calls[0]["swa_history"] is not None
    assert run_calls[0]["swa_history_rows"] is not None
    assert run_calls[0]["indexed_k_cache"] is None
