"""CPU-only unit tests for Wave 47.3 safe VRAM reclaim wins (both DCP=3 and non-DCP)."""

from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components import collectives as collectives_mod
from hyperflare_recipes.components import linear as linear_mod
from hyperflare_recipes.recipes.deepseek41 import bootstrap as bootstrap_mod
from hyperflare_recipes.recipes.deepseek41 import dspark as dspark_mod
from hyperflare_recipes.recipes.deepseek41.engram import LookaheadInputs
from hyperflare_recipes.recipes.deepseek41.tp3_policy import DeepSeek41TP3Policy


def test_lookahead_inputs_uses_persistent_zeros(monkeypatch):
    from ignition.preparation import persistent as persistent_mod

    recorded = []
    real_persistent_zeros = persistent_mod.persistent_zeros

    def _spy_persistent_zeros(shape, dtype, device, **kw):
        recorded.append((tuple(shape) if isinstance(shape, (tuple, list)) else (shape,), dtype, device))
        return real_persistent_zeros(shape, dtype, device, **kw)

    monkeypatch.setattr(persistent_mod, "persistent_zeros", _spy_persistent_zeros)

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

    session = SimpleNamespace(_share_bf16_gemv_flags_by_suffix=True)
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

    alloc_calls.clear()
    session_off = SimpleNamespace(_share_bf16_gemv_flags_by_suffix=False)
    q1 = _make_proj("decode1.layers.0.router", session_off, 96)
    q2 = _make_proj("decode2.layers.0.router", session_off, 96)
    q1._finalize_persistent_flags()
    q2._finalize_persistent_flags()
    assert q1.persistent_flags is not q2.persistent_flags
    assert len(alloc_calls) == 2


def test_create_all_reduce_runtime_skip_unused_bf16_twoshot(monkeypatch):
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


@pytest.mark.parametrize("dcp", [False, True])
def test_tp3_policy_safe_vram_reclaim_flags_and_no_regressive_w46_2_flags(dcp):
    policy = DeepSeek41TP3Policy.resolve(
        world_size=3,
        tiered_offload=False,
        prefill_chunk_size=18432,
        row_shard_attention=True,
        row_shard_prefill=True,
        vocabulary_parallel_sampling=True,
        dcp=dcp,
    )
    assert policy.dcp_degree == (3 if dcp else 1)
    assert policy.memory.skip_unused_bf16_twoshot is True
    assert policy.memory.share_bf16_gemv_flags is True
    assert policy.memory.trim_vocab_gather is True
    assert policy.prefill.staged_row_shard_max_tokens == 0
    assert not hasattr(policy.prefill, "early_woa_max_h")
    assert not hasattr(policy.prefill, "defer_engram_half1_past_cr_mlp")
    assert not hasattr(policy.decode, "early_woa_max_h")
    assert not hasattr(policy.decode, "defer_engram_half1_past_cr_mlp")


@pytest.mark.parametrize("dcp", [False, True])
def test_vocabulary_channels_trims_to_1_row_for_dcp_and_non_dcp(dcp):
    policy = DeepSeek41TP3Policy.resolve(
        world_size=3,
        tiered_offload=False,
        prefill_chunk_size=18432,
        row_shard_attention=True,
        row_shard_prefill=True,
        vocabulary_parallel_sampling=True,
        dcp=dcp,
    )
    # Use a config where dspark=True, mtp_only=False (full serving mode) and trim_vocab_gather=True.
    config = SimpleNamespace(
        policy=policy,
        vocabulary_parallel_sampling=True,
        dspark=True,
        mtp_only=False,
        is_dfly2=False,
        batch_capacities=(1, 2, 4, 8, 16, 32, 64),
        prefill_capacities=(256, 512, 1024, 2048, 4096, 6144, 12288, 18432),
        prefill_chunk_size=18432,
        row_shard_attention=True,
        row_shard_prefill=True,
        devices=(0, 1, 2),
        dcp=dcp,
    )
    rows, draft_gather = bootstrap_mod.vocabulary_channels(config, sample_rows=192)
    assert draft_gather is False
    # Under DCP=3, index_row_split expansion is skipped so rows stays 1.
    if dcp:
        assert rows == 1
    else:
        assert rows == 1


def test_vocabulary_channels_skips_index_row_split_expansion_under_dcp():
    policy = DeepSeek41TP3Policy.resolve(
        world_size=3,
        tiered_offload=False,
        prefill_chunk_size=18432,
        row_shard_attention=False,
        row_shard_prefill=False,
        vocabulary_parallel_sampling=True,
    )
    # Force index_row_split active to prove DCP=3 never expands vocabulary_collective.
    policy_with_split = SimpleNamespace(
        memory=policy.memory,
        prefill=SimpleNamespace(
            index_row_split=(18432,),
            row_shard_attn_min_tokens=0,
        ),
    )
    base_kw = dict(
        policy=policy_with_split,
        vocabulary_parallel_sampling=True,
        dspark=True,
        mtp_only=False,
        is_dfly2=False,
        batch_capacities=(1, 8, 64),
        prefill_capacities=(18432,),
        prefill_chunk_size=18432,
        row_shard_attention=False,
        row_shard_prefill=False,
        devices=(0, 1, 2),
    )
    rows_dcp, _ = bootstrap_mod.vocabulary_channels(SimpleNamespace(dcp=True, **base_kw), sample_rows=192)
    rows_non_dcp, _ = bootstrap_mod.vocabulary_channels(SimpleNamespace(dcp=False, **base_kw), sample_rows=192)
    assert rows_dcp == 1
    assert rows_non_dcp > 1


def test_register_cublas_auxiliary_streams_seeds_only_two_cublas_streams(monkeypatch):
    from hyperflare_recipes.components import side_streams as side_streams_mod

    seen_purposes = []
    added_streams = []
    skip_seed_calls = []

    def _fake_streams_on(device, purposes):
        seen_purposes.append((device, tuple(purposes)))
        return tuple(f"stream:{p}" for p in purposes)

    class _FakeSession:
        def add_auxiliary_streams(self, streams):
            added_streams.extend(streams)

        def set_skip_arena_aux_cublas_seed(self, value):
            skip_seed_calls.append(value)

    monkeypatch.setattr(side_streams_mod, "streams_on", _fake_streams_on)
    session = _FakeSession()
    policy = SimpleNamespace(decode=SimpleNamespace(index_side_stream=True))

    bootstrap_mod._register_cublas_auxiliary_streams(session, torch.device("cpu"), policy=policy)
    assert seen_purposes == [(torch.device("cpu"), ("ds41-index", "dspark-context"))]
    assert added_streams == ["stream:ds41-index", "stream:dspark-context"]
    assert skip_seed_calls == [True]


def test_w4a8_resident_repack_chunk_experts_tp3_vs_other():
    assert bootstrap_mod._w4a8_resident_repack_chunk_experts(3) == 2
    assert bootstrap_mod._w4a8_resident_repack_chunk_experts(4) == 16
    assert bootstrap_mod._w4a8_resident_repack_chunk_experts(8) == 16


def test_small_peer_slab_bytes_packs_push_v2_and_preserves_dcp(monkeypatch):
    policy = DeepSeek41TP3Policy.resolve(
        world_size=3,
        tiered_offload=False,
        prefill_chunk_size=18432,
        row_shard_attention=True,
        row_shard_prefill=True,
        vocabulary_parallel_sampling=True,
        dcp=True,
    )
    base_kw = dict(
        policy=policy,
        vocabulary_parallel_sampling=True,
        dspark=True,
        mtp_only=False,
        is_dfly2=False,
        request_capacity=64,
        draft_block_size=3,
        decode_tokens=64,
        packed_prefill_max_tokens=1024,
        batch_capacities=(1, 8, 64),
        prefill_capacities=(18432,),
        prefill_chunk_size=18432,
        row_shard_attention=True,
        row_shard_prefill=True,
        devices=(0, 1, 2),
    )

    monkeypatch.setattr(bootstrap_mod, "_push_v2_inbox_aligned_bytes", lambda _p, _w: 0)
    non_dcp_no_push = bootstrap_mod._small_peer_slab_bytes(
        SimpleNamespace(dcp=False, **base_kw), verification_samples=192, world=3
    )
    dcp_no_push = bootstrap_mod._small_peer_slab_bytes(
        SimpleNamespace(dcp=True, **base_kw), verification_samples=192, world=3
    )
    assert non_dcp_no_push % (2 << 20) == 0
    assert dcp_no_push % (2 << 20) == 0
    assert dcp_no_push >= non_dcp_no_push

    monkeypatch.setattr(bootstrap_mod, "_push_v2_inbox_aligned_bytes", lambda _p, _w: 4 << 20)
    dcp_with_push = bootstrap_mod._small_peer_slab_bytes(
        SimpleNamespace(dcp=True, **base_kw), verification_samples=192, world=3
    )
    assert dcp_with_push % (2 << 20) == 0
    assert dcp_with_push >= dcp_no_push + (4 << 20)


def test_prepared_draft_hoists_shared_mega_workspace(monkeypatch):
    sentinel_ws = SimpleNamespace(tag="shared_mega_ws")
    owner_allocs = []
    seen_workspaces = []

    class _FakeOwner:
        def allocate_pool_workspace(self, device):
            owner_allocs.append(device)
            return sentinel_ws

    class _FakeLayer:
        def __call__(self, incoming, pre_mix, metadata, indices, selection, **kwargs):
            seen_workspaces.append(kwargs.get("mega_workspace"))
            return incoming, pre_mix, None, selection

    monkeypatch.setattr(dspark_mod, "_select_pool_workspace_owner", lambda layers: _FakeOwner())
    monkeypatch.setattr(dspark_mod, "allocate_mma_pads", lambda layouts, device: None)
    monkeypatch.setattr(
        dspark_mod,
        "_collapse_and_normalize",
        lambda residual, pre_mix, norm, eps, *, samples=None, return_collapsed=False: (
            residual[:, 0, :],
            residual[:, 0, :],
        ),
    )

    draft = dspark_mod.PreparedDraft.__new__(dspark_mod.PreparedDraft)
    draft.glue_pass2 = False
    draft.host_rows = None
    draft.embedding = lambda *, token_ids, num_rows: torch.zeros((2, 4), dtype=torch.bfloat16)
    draft.window_metadata = lambda metadata: SimpleNamespace(pre_mix=None)
    draft.layers = (_FakeLayer(), _FakeLayer())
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
