# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Regression and contract tests for SM120 shared-component fixes."""

from __future__ import annotations

import inspect
import os
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components import (
    attention_output,
    block_fp8_weights,
    expert_overlap,
    mhc,
    mla_norm_quant,
    mxfp4_indexer,
    vocabulary,
    vocabulary_sampling,
)


# ---------------------------------------------------------------------------
# Blocker #1: expert_overlap.py bound-mode Stream-K workspace disjointness
# ---------------------------------------------------------------------------


def test_expert_overlap_bound_mode_streamk_disjoint_from_bases(monkeypatch):
    """Bound-mode refresh carves Stream-K workspace after MXFP8 bases, never aliasing offset 0."""
    layout = (
        ((32, 256), torch.float8_e4m3fn),
        ((1, 1), torch.uint8),
        ((1, 1, 2, 32, 4, 4), torch.uint8),
    )
    bases_nbytes = expert_overlap._mxfp8_activation_bases_nbytes(layout)
    sk_nbytes = 1024

    class _FakePlan:
        def __init__(self, scratch_nbytes):
            self._scratch_nbytes = scratch_nbytes

        def memory_requirements(self):
            return SimpleNamespace(scratch_nbytes=self._scratch_nbytes)

    class _FakeArena:
        def views(self, *specs):
            return tuple(torch.zeros(shape, dtype=dtype) for shape, dtype in specs)

    up_proj = SimpleNamespace(is_fused_swiglu_down=False, plan=_FakePlan(256))
    down_proj = SimpleNamespace(
        is_fused_swiglu_down=True,
        encoded_layout=layout,
        rows=32,
        _bases_nbytes=bases_nbytes,
        streamk_nbytes=sk_nbytes,
        plan=_FakePlan(bases_nbytes + sk_nbytes),
    )
    owner = expert_overlap.ConcurrentSharedExpert.__new__(expert_overlap.ConcurrentSharedExpert)
    owner.outputs = [torch.zeros((32, 512)), torch.zeros((32, 256)), torch.zeros((32, 64))]
    owner.projections = (up_proj, down_proj)
    owner.bound_encoded = []

    owner.refresh((_FakePlan(512),), _FakeArena())

    assert owner.streamk_offset == bases_nbytes
    assert owner.streamk_nbytes == sk_nbytes
    assert owner.workspace.nbytes >= bases_nbytes + sk_nbytes
    assert len(owner.bound_encoded) == 3

    sk_ws = expert_overlap._carve_streamk_workspace(owner.workspace, owner.streamk_offset, owner.streamk_nbytes)
    assert sk_ws is not None
    assert sk_ws.dtype == torch.float32
    assert sk_ws.nbytes == sk_nbytes

    ws_base = owner.workspace.data_ptr()
    sk_begin = sk_ws.data_ptr()
    sk_end = sk_begin + sk_ws.nbytes
    assert sk_begin == ws_base + bases_nbytes
    for base in owner.bound_encoded:
        b_begin = base.data_ptr()
        b_end = b_begin + base.nbytes
        assert b_end <= sk_begin or b_begin >= sk_end

    # Mutating Stream-K scratch must never touch any bound activation base byte.
    for base in owner.bound_encoded:
        base.view(torch.uint8).fill_(0x5A)
    sk_ws.fill_(123.0)
    for base in owner.bound_encoded:
        assert torch.all(base.view(torch.uint8) == 0x5A)


def test_expert_overlap_carve_streamk_none_when_zero_and_validates_capacity():
    ws = torch.zeros(256, dtype=torch.uint8)
    assert expert_overlap._carve_streamk_workspace(ws, 0, 0) is None
    assert expert_overlap._carve_streamk_workspace(ws, 128, 0) is None
    with pytest.raises(ValueError, match="smaller than"):
        expert_overlap._carve_streamk_workspace(ws, 200, 128)
    with pytest.raises(ValueError, match="multiple of 4"):
        expert_overlap._carve_streamk_workspace(ws, 3, 16)


def test_expert_overlap_run_passes_none_streamk_when_nbytes_zero(monkeypatch):
    """Even when workspace.numel() >= 4, streamk_nbytes == 0 passes streamk_workspace=None."""
    seen = {}

    class _NullStream:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(torch.cuda, "stream", lambda _s: _NullStream())
    monkeypatch.setattr(expert_overlap, "is_fused_swiglu_down_plan", lambda h: h == 42)
    monkeypatch.setattr(
        expert_overlap,
        "run_fused_swiglu_down",
        lambda *args, **kwargs: seen.setdefault("kwargs", kwargs),
    )

    from hyperflare_recipes.components import sm103_projection

    monkeypatch.setattr(sm103_projection, "bf16_out", lambda *args: None)
    monkeypatch.setattr(
        expert_overlap,
        "order_barrier",
        lambda *args: None,
    )
    # Stub plan_from_handle for the up projection bf16_out branch.
    from b12x.preparation import types as b12x_types

    monkeypatch.setattr(b12x_types, "plan_from_handle", lambda _h: SimpleNamespace(component_id="other"))

    source = torch.zeros((4, 8), dtype=torch.bfloat16)
    outputs = [torch.zeros((4, 16), dtype=torch.bfloat16), torch.zeros((4, 8), dtype=torch.bfloat16), torch.zeros((4, 8), dtype=torch.bfloat16)]
    bases = [torch.zeros((4, 8), dtype=torch.uint8), torch.zeros((1, 1), dtype=torch.uint8), torch.zeros((1, 1, 1, 32, 4, 4), dtype=torch.uint8)]
    ws = torch.zeros(1024, dtype=torch.uint8)

    expert_overlap._run_shared_expert(
        source=source,
        weights=[torch.zeros((16, 8), dtype=torch.bfloat16), torch.zeros((8, 8), dtype=torch.uint8)],
        scales=[None, torch.zeros((8,), dtype=torch.uint8)],
        gains=[None, None],
        activation_scales=[None, None],
        scale_kinds=[0, 0],
        outputs=outputs,
        workspace=ws,
        plans=[1, 42, 0],
        activation="swiglu",
        limit=float("inf"),
        round_silu=True,
        auxiliary=object(),
        encoded=bases,
        encoding_offsets=[0, 0, 3],
        quantizers=[0, 0],
        streamk_offset=0,
        streamk_nbytes=0,
    )
    assert seen["kwargs"]["streamk_workspace"] is None


# ---------------------------------------------------------------------------
# Blocker #2 + Should Fix #2 + Nit #2: mla_norm_quant.py
# ---------------------------------------------------------------------------


def test_mla_norm_quant_fuse_kv_rope_fails_fast_when_unsupported(monkeypatch):
    monkeypatch.setattr(mla_norm_quant, "_supports_fuse_kv_rope", lambda: False)
    projected = torch.zeros((4, 1792), dtype=torch.bfloat16)
    query = torch.zeros((4, 1280), dtype=torch.bfloat16)
    kv = torch.zeros((4, 512), dtype=torch.bfloat16)
    weights = (torch.ones((1280,), dtype=torch.bfloat16), torch.ones((512,), dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="fuse_kv_rope"):
        mla_norm_quant.PreparedMLANormQuant(
            projected, weights, query, kv, eps=1e-20, session=None, name="test.norm", fuse_kv_rope=True
        )


def test_mla_norm_quant_call_validates_angles_for_fuse_kv_rope():
    op = mla_norm_quant.PreparedMLANormQuant.__new__(mla_norm_quant.PreparedMLANormQuant)
    op.kv_rope_dim = 0
    op.fuse_kv_rope = True
    op.query = torch.zeros((4, 1280), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="requires angles"):
        op(torch.zeros((4, 1792), dtype=torch.bfloat16))

    op.fuse_kv_rope = False
    with pytest.raises(ValueError, match="requires fuse_kv_rope=True"):
        op(torch.zeros((4, 1792), dtype=torch.bfloat16), angles=torch.zeros((4, 32, 2)))


def test_mla_norm_quant_padded_mma_layout_non_functional_returns_none():
    op = mla_norm_quant.PreparedMLANormQuant.__new__(mla_norm_quant.PreparedMLANormQuant)
    assert op.padded_mma_layout is None


def test_mla_norm_quant_split_k_write_scale_rows_single_source_of_truth(monkeypatch):
    recorded = []
    op = mla_norm_quant.PreparedMLANormQuant.__new__(mla_norm_quant.PreparedMLANormQuant)
    op.device = torch.device("cpu")
    op.plan = SimpleNamespace(handle=11)
    op.write_scale_rows = True
    op.weights = (torch.ones(1280, dtype=torch.bfloat16), torch.ones(512, dtype=torch.bfloat16))
    op.layouts = (
        ((4, 1280), torch.bfloat16),
        ((4, 512), torch.bfloat16),
        ((4, 1280), torch.float8_e4m3fn),
        ((1, 4, 40), torch.uint8),
        ((1, 1, 10, 32, 4, 4), torch.uint8),
    )

    from b12x.preparation import types as b12x_types

    monkeypatch.setattr(mla_norm_quant, "supports_reduce_norm", lambda: True)
    monkeypatch.setattr(b12x_types, "require_prepared", lambda plan, *_a: plan)
    monkeypatch.setattr(
        mla_norm_quant.mla_norm_mxfp8,
        "prepare_reduce_norm",
        lambda *_a, **kw: recorded.append(("prepare", kw["write_scale_rows"])) or True,
    )
    monkeypatch.setattr(
        mla_norm_quant.mla_norm_mxfp8,
        "run_reduce_norm",
        lambda *_a, **kw: recorded.append(("run", kw["write_scale_rows"])),
    )
    monkeypatch.setattr(
        mla_norm_quant.mla_norm_mxfp8,
        "run_reduce_norm_with_swa",
        lambda *_a, **kw: recorded.append(("run_swa", kw["write_scale_rows"], kw["write_kv"])),
    )

    proj = SimpleNamespace(
        plan=SimpleNamespace(handle=99),
        output_layout=((4, 1792), (1792, 1), torch.bfloat16),
        workspace_nbytes=64,
        parts=(torch.zeros((1792, 64), dtype=torch.uint8), torch.zeros((64,), dtype=torch.uint8)),
        quantizer_plan=None,
    )

    with pytest.raises(ValueError, match="write_kv=True"):
        op.prepare_split_k_projection(proj, fuse_swa_write=False, write_kv=False)

    assert op.prepare_split_k_projection(proj, write_scale_rows=False) is True

    bases = (torch.zeros((4, 64), dtype=torch.uint8), None, torch.zeros((64,), dtype=torch.uint8))
    src = torch.zeros((4, 64), dtype=torch.bfloat16)

    with pytest.raises(ValueError, match="write_kv=True"):
        op.project_and_normalize(proj, src, bases, prequantized=True, swa_cache=None, write_kv=False)

    op.project_and_normalize(proj, src, bases, prequantized=True)
    op.project_and_normalize(
        proj, src, bases, prequantized=True, swa_cache=torch.zeros(4), swa_slots=torch.zeros(4, dtype=torch.int64), write_kv=False
    )

    assert recorded == [
        ("prepare", False),
        ("run", False),
        ("run_swa", False, False),
    ]


def test_mla_norm_quant_split_k_project_and_normalize_fullgraph_compile(monkeypatch):
    """project_and_normalize compiles with fullgraph=True even when plan.handle is an unbacked SymInt."""
    op = mla_norm_quant.PreparedMLANormQuant.__new__(mla_norm_quant.PreparedMLANormQuant)
    op.device = torch.device("cpu")
    op.write_scale_rows = True
    op.plan = SimpleNamespace(handle=7)
    op.weights = (torch.ones(1280), torch.ones(512))
    op.layouts = (
        ((4, 1280), torch.bfloat16),
        ((4, 512), torch.bfloat16),
        ((4, 1280), torch.float8_e4m3fn),
        ((1, 4, 40), torch.uint8),
        ((1, 1, 10, 32, 4, 4), torch.uint8),
    )

    from b12x.preparation import types as b12x_types

    seen_wsr: list[bool] = []

    def fake_run_reduce_norm(*_args, write_scale_rows, **_kwargs):
        seen_wsr.append(bool(write_scale_rows))

    monkeypatch.setattr(mla_norm_quant, "supports_reduce_norm", lambda: True)
    monkeypatch.setattr(b12x_types, "require_prepared", lambda plan, *_a: plan)
    monkeypatch.setattr(mla_norm_quant.mla_norm_mxfp8, "prepare_reduce_norm", lambda *_a, **_kw: True)
    monkeypatch.setattr(mla_norm_quant.mla_norm_mxfp8, "run_reduce_norm", fake_run_reduce_norm)

    class _Plan:
        def __init__(self, handle_box: torch.Tensor):
            self._box = handle_box

        @property
        def handle(self):
            return self._box.item()

    handle_box_a = torch.tensor(99, dtype=torch.int64)
    handle_box_b = torch.tensor(101, dtype=torch.int64)
    proj_a = SimpleNamespace(
        plan=_Plan(handle_box_a),
        output_layout=((4, 1792), (1792, 1), torch.bfloat16),
        workspace_nbytes=64,
        parts=(torch.zeros((1792, 64), dtype=torch.uint8), torch.zeros((64,), dtype=torch.uint8)),
        quantizer_plan=None,
    )
    proj_b = SimpleNamespace(
        plan=_Plan(handle_box_b),
        output_layout=((4, 1792), (1792, 1), torch.bfloat16),
        workspace_nbytes=64,
        parts=(torch.zeros((1792, 64), dtype=torch.uint8), torch.zeros((64,), dtype=torch.uint8)),
        quantizer_plan=None,
    )

    bases = (torch.zeros((4, 64), dtype=torch.uint8), None, torch.zeros((64,), dtype=torch.uint8))
    src = torch.zeros((4, 64), dtype=torch.bfloat16)

    # Uniform write_scale_rows=False path under fullgraph=True with unbacked SymInt handle.
    assert op.prepare_split_k_projection(proj_a, write_scale_rows=False) is True
    assert op._split_k_write_scale_rows_uniform is False

    torch._dynamo.reset()

    @torch.compile(fullgraph=True, backend="eager")
    def fn_uniform(x, b0, b2):
        projected, query, kv, _ = op.project_and_normalize(proj_a, x, (b0, None, b2), prequantized=True)
        return projected, query, kv

    fn_uniform(src, bases[0], bases[2])
    assert seen_wsr == [False]

    # Mixed write_scale_rows (False on proj_a, True on proj_b) falls back to id(projection) cleanly.
    assert op.prepare_split_k_projection(proj_b, write_scale_rows=True) is True
    assert op._split_k_write_scale_rows_uniform is None

    torch._dynamo.reset()

    @torch.compile(fullgraph=True, backend="eager")
    def fn_mixed(x, b0, b2):
        op.project_and_normalize(proj_a, x, (b0, None, b2), prequantized=True)
        projected, query, kv, _ = op.project_and_normalize(proj_b, x, (b0, None, b2), prequantized=True)
        return projected, query, kv

    fn_mixed(src, bases[0], bases[2])
    assert seen_wsr == [False, False, True]


# ---------------------------------------------------------------------------
# Blocker #3: attention_output.py micro-chunked WO guards
# ---------------------------------------------------------------------------


def test_attention_output_micro_chunk_guards(monkeypatch):
    monkeypatch.setattr(attention_output, "supports_wo_split_ab", lambda: True)
    op = attention_output.PreparedGroupedOutputProjection.__new__(attention_output.PreparedGroupedOutputProjection)
    op.micro_chunks = 2
    op.micro_rows = 1536
    op.prequantized = False
    op.prequantized_input = True
    op.inv_rope = False
    op._fused_inv_rope = False
    op.weights = object()
    op.output = torch.zeros((3072, 64), dtype=torch.bfloat16)
    op.scratch = torch.zeros((64,), dtype=torch.uint8)
    op.plan = object()

    assert op.supports_split_wo_ab(prequantized=True) is False
    assert op.supports_split_wo_ab(prequantized=False) is False

    with pytest.raises(ValueError, match="micro_chunks == 1"):
        op.run_prequantized_split(op.scratch, wo_a=None, finish_wo_b_fn=lambda _: None)
    with pytest.raises(ValueError, match="micro_chunks == 1"):
        op.run_split(torch.zeros((3072, 1, 64)), wo_a=None, finish_wo_b_fn=lambda _: None)
    with pytest.raises(ValueError, match="micro_chunks == 1"):
        op.run_prequantized(op.scratch)

    # Odd row count > micro_rows must raise rather than overflowing the half-sized plan.
    with pytest.raises(ValueError, match="without divisibility"):
        op(torch.zeros((1537, 1, 64), dtype=torch.bfloat16))
    # Even row count exceeding 2 * micro_rows must also raise.
    with pytest.raises(ValueError, match="exceed planned micro_rows"):
        op(torch.zeros((3074, 1, 64), dtype=torch.bfloat16))


# ---------------------------------------------------------------------------
# Blocker #4: mhc.py emit_mxfp8 / run_with_mxfp8 fail-fast
# ---------------------------------------------------------------------------


def test_mhc_emit_mxfp8_fails_fast_when_unsupported_or_unprepared(monkeypatch):
    residual = torch.zeros((128, 4, 4096), dtype=torch.bfloat16)
    weights = mhc.MHCWeights(
        fn=torch.zeros((24, 4 * 4096), dtype=torch.float32),
        scale=torch.ones((3,), dtype=torch.float32),
        base=torch.zeros((24,), dtype=torch.float32),
        norm=torch.ones((4096,), dtype=torch.bfloat16),
    )
    scratch = mhc.MHCScratch.allocate(128, 4096, torch.device("cpu"))

    monkeypatch.setattr(mhc, "supports_finalize_mxfp8", lambda: False)
    with pytest.raises(ValueError, match="does not support emit_mxfp8"):
        mhc.PreparedMHC(
            (residual,),
            weights,
            scratch,
            session=None,
            name="test.mhc",
            workspace=None,
            rms_eps=1e-6,
            hc_eps=1e-6,
            sinkhorn_iters=1,
            norm_eps=1e-6,
            emit_mxfp8=True,
        )

    # Calling run_with_mxfp8 on a chunked or unchunked instance when unsupported raises RuntimeError (never IndexError).
    op = mhc.PreparedMHC.__new__(mhc.PreparedMHC)
    op.operation = "pre"
    op.emit_mxfp8 = True
    op.write_bf16 = True
    op.mxfp8_min_amax = 1e-4
    op.composed = None
    op.row_calls = [(0, 128, object())]
    with pytest.raises(RuntimeError, match="does not support emit_mxfp8"):
        op.run_with_mxfp8(residual)

    # Even when b12x supports emit_mxfp8, calling run_with_mxfp8 on an unprepared instance fails fast.
    monkeypatch.setattr(mhc, "supports_finalize_mxfp8", lambda: True)
    op.emit_mxfp8 = False
    op.row_calls = None
    with pytest.raises(ValueError, match="prepared with emit_mxfp8=True|emit_mxfp8=True"):
        op.run_with_mxfp8(residual)

    # Mismatched write_bf16 / min_amax vs preparation also raises ValueError.
    op.emit_mxfp8 = True
    with pytest.raises(ValueError, match="must match PreparedMHC preparation options"):
        op.run_with_mxfp8(residual, write_bf16=False)


# ---------------------------------------------------------------------------
# Blocker #5 + Simplify #5: vocabulary_sampling.py valid PTX & opt4 removal
# ---------------------------------------------------------------------------


def test_vocabulary_sampling_ptx_syntax_and_no_opt4():
    assert vocabulary_sampling.ALLOWED_MARKOV_BATCHED_OPTS == (0, 1, 2, 3)
    src = inspect.getsource(vocabulary_sampling)
    assert "fence.release.gpu" not in src
    assert "fence.acquire.gpu" not in src
    assert "st.global.release.gpu" not in src
    assert "fence.acq_rel.gpu" in src
    assert "MarkovScoreOpt4Kernel" not in src
    assert "b12x._lib" not in src


# ---------------------------------------------------------------------------
# Should Fix #1: vocabulary.py non-divisible chunk + tail all-gather
# ---------------------------------------------------------------------------


def test_vocabulary_projection_non_divisible_gather_uses_main_plus_tail(monkeypatch):
    created_gathers = []

    class _FakeAllGather:
        def __init__(self, source, output, *, runtime, session, coordinator, name):
            self.rows = source.shape[0]
            self.cols = output.shape[1]
            self.output = output
            self.name = name
            self.calls = 0
            created_gathers.append(self)

        def functional(self, *, session):
            self.output = None
            return self

        def __call__(self, source):
            self.calls += 1
            assert source.shape[0] == self.rows
            # Simulate world=2 gather by concatenating [source, source + 100].
            gathered = torch.cat([source, source + 100.0], dim=1)
            if self.output is not None:
                self.output.copy_(gathered)
                return self.output
            return gathered

    class _FakeUnquantizedProjection:
        def __init__(self, source, weight, local_output, *, session, name):
            self.local_output = local_output

        def functional(self, *, session):
            self.local_output = None
            return self

        def __call__(self, source):
            # Identity-like deterministic projection to local_output shape [rows, 4].
            out = source[:, :4].clone()
            if self.local_output is not None:
                self.local_output.copy_(out)
                return self.local_output
            return out

    monkeypatch.setattr(vocabulary, "PreparedAllGather", _FakeAllGather)
    monkeypatch.setattr(vocabulary, "UnquantizedProjection", _FakeUnquantizedProjection)

    runtime = SimpleNamespace(world_size=2, max_batch_size=6)
    source = torch.arange(10 * 8, dtype=torch.float32).reshape(10, 8)
    weight = torch.zeros((4, 8), dtype=torch.float32)
    local_out = torch.empty((10, 4), dtype=torch.float32)
    full_out = torch.empty((10, 8), dtype=torch.float32)

    proj = vocabulary.PreparedVocabularyProjection(
        source, weight, local_out, full_out, runtime=runtime, session=None, coordinator=None, name="vocab"
    )
    # 10 rows with max_batch_size=6 -> 1 main (6 rows) + 1 tail (4 rows), NOT 10x 1-row gathers!
    assert proj.gather_chunk == 6
    assert proj.gather_remainder == 4
    assert len(created_gathers) == 2
    assert [g.rows for g in created_gathers] == [6, 4]

    # Bound mode
    bound_res = proj(source)
    expected = torch.cat([source[:, :4], source[:, :4] + 100.0], dim=1)
    assert torch.equal(bound_res, expected)
    assert [g.calls for g in created_gathers] == [1, 1]

    # Functional mode
    proj.functional(session=None)
    func_res = proj(source)
    assert torch.equal(func_res, expected)
    assert [g.calls for g in created_gathers] == [2, 2]


# ---------------------------------------------------------------------------
# Blocker #7: block_fp8_weights.py unit tests
# ---------------------------------------------------------------------------


def test_block_fp8_untiled_and_wo_allocate_routing(monkeypatch):
    persistent_calls = []

    def fake_persistent_empty(shape, dtype, device, **kwargs):
        persistent_calls.append((tuple(shape), dtype))
        return torch.empty(shape, dtype=dtype, device=device)

    monkeypatch.setattr(block_fp8_weights, "persistent_empty", fake_persistent_empty)

    # 5D float8_e4m3fn goes transient under _untiled_allocate, 2D/6D go persistent.
    t5 = block_fp8_weights._untiled_allocate((1, 2, 1, 64, 128), torch.float8_e4m3fn, torch.device("cpu"))
    assert t5.shape == (1, 2, 1, 64, 128)
    assert persistent_calls == []

    block_fp8_weights._untiled_allocate((128, 128), torch.float8_e4m3fn, torch.device("cpu"))
    block_fp8_weights._untiled_allocate((1, 1, 1, 32, 4, 4), torch.float8_e8m0fnu, torch.device("cpu"))
    assert len(persistent_calls) == 2

    # _wo_allocate(tiled=False, retain_scale_rows=False) keeps both 5D values_tiled and 3D scale_rows transient.
    persistent_calls.clear()
    alloc = block_fp8_weights._wo_allocate(tiled=False, retain_scale_rows=False)
    alloc((1, 2, 1, 64, 128), torch.float8_e4m3fn, torch.device("cpu"))
    alloc((1, 128, 4), torch.float8_e8m0fnu, torch.device("cpu"))
    assert persistent_calls == []
    alloc((1, 1, 1, 32, 4, 4), torch.float8_e8m0fnu, torch.device("cpu"))
    assert len(persistent_calls) == 1


def test_block_fp8_retain_linear_scale_rows_and_pack_blocks(monkeypatch):
    """retain_linear_scale_rows=False keeps expanded scales transient and sets retain_scale_rows=False."""
    calls = []
    pcat_calls = []

    def fake_pack_weight(values, scales, *, recipe, **options):
        calls.append((values.shape, scales.shape, recipe, options))
        return SimpleNamespace(weight=SimpleNamespace(values=values, scale_rows=None if not options.get("retain_scale_rows", True) else scales))

    def fake_persistent_cat(tensors, dim=0):
        pcat_calls.append(tuple(t.shape for t in tensors))
        return torch.cat(tensors, dim=dim)

    import b12x.gemm.blockscaled as bs

    monkeypatch.setattr(bs, "pack_weight", fake_pack_weight)
    monkeypatch.setattr(block_fp8_weights, "persistent_cat", fake_persistent_cat)

    loader = block_fp8_weights.BlockFP8WeightLoader.__new__(block_fp8_weights.BlockFP8WeightLoader)
    loader._session = SimpleNamespace(flush=lambda: None)
    part = (torch.zeros((128, 128), dtype=torch.float8_e4m3fn), torch.full((4, 4), 127, dtype=torch.uint8), 32, 32)

    loader.retain_linear_scale_rows = False
    loader._pack_blocks([part], dim=0, temporary=False)
    assert calls[-1][3]["retain_scale_rows"] is False
    assert pcat_calls == []

    loader.retain_linear_scale_rows = True
    loader._pack_blocks([part], dim=0, temporary=False)
    assert "retain_scale_rows" not in calls[-1][3]
    assert len(pcat_calls) == 1


def test_block_fp8_load_attention_wo_b_uses_public_pack_mxfp8(monkeypatch):
    seen = {}

    def fake_pack_mxfp8_linear_weight(weight, weight_scale, *, allocate=None, k_alignment=128, retain_scale_rows=True):
        seen.update(
            shape=tuple(weight.shape),
            scale_shape=tuple(weight_scale.shape),
            scale_dtype=weight_scale.dtype,
            k_alignment=k_alignment,
            retain_scale_rows=retain_scale_rows,
        )
        return SimpleNamespace(
            weight=SimpleNamespace(
                values=weight,
                scale_rows=weight_scale.unsqueeze(0) if retain_scale_rows else None,
                scale_mma=torch.zeros((1, 1, 1, 32, 4, 4), dtype=torch.float8_e8m0fnu),
                values_tiled=None,
            )
        )

    import b12x.gemm.blockscaled as bs

    monkeypatch.setattr(bs, "pack_mxfp8_linear_weight", fake_pack_mxfp8_linear_weight)

    loader = block_fp8_weights.BlockFP8WeightLoader.__new__(block_fp8_weights.BlockFP8WeightLoader)
    loader._session = SimpleNamespace(flush=lambda: None)
    loader.config = SimpleNamespace(text={"o_lora_rank": 128, "hidden_size": 256})
    loader._dense_blocks = lambda *_a, **_kw: (
        torch.zeros((256, 256), dtype=torch.float8_e4m3fn),
        torch.full((8, 8), 127, dtype=torch.uint8),
        32,
        32,
    )

    wo_b = loader.load_attention_wo_b("layer.attn", (0, 256), retain_scale_rows=False)
    assert wo_b.values_tiled is None
    assert wo_b.scale_rows is None
    assert seen == {
        "shape": (256, 256),
        "scale_shape": (256, 8),
        "scale_dtype": torch.float8_e8m0fnu,
        "k_alignment": 128,
        "retain_scale_rows": False,
    }

    wo_b_retained = loader.load_attention_wo_b("layer.attn", (0, 256), retain_scale_rows=True)
    assert wo_b_retained.scale_rows is not None
    assert seen["retain_scale_rows"] is True


def test_block_fp8_contiguous_pair_packing_512b_aligned():
    from dataclasses import dataclass

    @dataclass
    class _Rows:
        values: torch.Tensor
        scale_rows: torch.Tensor | None
        scale_mma: torch.Tensor
        values_tiled: torch.Tensor | None = None

    vals = torch.arange(128 * 128, dtype=torch.int64).remainder(120).to(torch.float8_e4m3fn).reshape(128, 128)
    # Physical [1, 1, 1, 32, 4, 4] = 512 bytes, permuted to canonical MMA layout [32, 4, 1, 4, 1, 1]
    sc_phys = torch.arange(512, dtype=torch.uint8).reshape(1, 1, 1, 32, 4, 4).view(torch.float8_e8m0fnu)
    sc_mma = sc_phys.permute(3, 4, 1, 5, 2, 0)
    rows = _Rows(values=vals, scale_rows=None, scale_mma=sc_mma, values_tiled=None)

    packed = block_fp8_weights._pack_mxfp8_pair_persistent(rows)
    assert torch.equal(packed.values.view(torch.uint8), vals.view(torch.uint8))
    assert torch.equal(
        packed.scale_mma.permute(5, 2, 4, 0, 1, 3).view(torch.uint8),
        sc_phys.view(torch.uint8),
    )
    # Values and scale_mma share one contiguous buffer with scale_mma right after values (both 512B aligned).
    v_ptr = packed.values.data_ptr()
    s_ptr = packed.scale_mma.data_ptr()
    assert s_ptr == v_ptr + packed.values.nbytes
    assert v_ptr % 512 == 0 or (s_ptr - v_ptr) % 512 == 0


# ---------------------------------------------------------------------------
# mxfp4_indexer.py: persistent_merge_state skips ctas_per_row=1 (numel == 0)
# ---------------------------------------------------------------------------


def test_mxfp4_indexer_persistent_merge_state_zero_numel_returns_zero(monkeypatch):
    """Declared persistent_merge_state returns 0 when a candidate uses merge_state_numel == 0."""
    monkeypatch.setattr(mxfp4_indexer, "_state_supports_persistent_merge_state", lambda _state: True)

    pms_operand = torch.empty((1,), dtype=torch.int32)
    state_zero = SimpleNamespace(
        layout=SimpleNamespace(merge_state_numel=0),
        query=SimpleNamespace(operands={"persistent_merge_state": pms_operand}),
    )
    assert mxfp4_indexer._state_needs_persistent_merge_state(state_zero) == 0

    state_nonzero = SimpleNamespace(
        layout=SimpleNamespace(merge_state_numel=128),
        query=SimpleNamespace(operands={"persistent_merge_state": pms_operand}),
    )
    assert mxfp4_indexer._state_needs_persistent_merge_state(state_nonzero) == 128

    state_attr_zero = SimpleNamespace(
        merge_state_numel=0,
        layout=SimpleNamespace(merge_state_numel=64),
        query=SimpleNamespace(operands={"persistent_merge_state": pms_operand}),
    )
    assert mxfp4_indexer._state_needs_persistent_merge_state(state_attr_zero) == 0


def test_mxfp4_indexer_fixture_benchmark_call_skips_merge_state_when_zero(monkeypatch):
    """fixtures.mxfp4_indexer.benchmark_call omits persistent_merge_state when merge_state_numel == 0."""
    from hyperflare_recipes.fixtures import mxfp4_indexer as mxfp4_fixture

    fake_inputs = SimpleNamespace(
        query=torch.zeros((4, 16), dtype=torch.float32),
        bind_arguments=lambda _state: {"query": torch.zeros((4, 16))},
        producers=(lambda: None,),
    )
    monkeypatch.setattr(mxfp4_fixture, "acquire_inputs", lambda state, arguments, session: fake_inputs)
    monkeypatch.setattr(mxfp4_fixture, "planned_scratch", lambda specs, workspace: SimpleNamespace(kind="scratch"))

    bind_calls: list[dict] = []

    def make_state(numel: int):
        def fake_bind(**kwargs):
            bind_calls.append(dict(kwargs))
            return SimpleNamespace(bound=kwargs)

        return SimpleNamespace(
            query=SimpleNamespace(operands={"persistent_merge_state": torch.empty((1,), dtype=torch.int32)}),
            layout=SimpleNamespace(merge_state_numel=numel, views=(), scratch_specs=lambda: ()),
            bind=fake_bind,
            run=lambda _binding: None,
        )

    call_zero = mxfp4_fixture.benchmark_call(make_state(0), arguments={}, session=None, workspace=None)
    assert "persistent_merge_state" not in bind_calls[-1]
    assert len(call_zero.owners) == 3

    call_nonzero = mxfp4_fixture.benchmark_call(make_state(64), arguments={}, session=None, workspace=None)
    pms = bind_calls[-1].get("persistent_merge_state")
    assert isinstance(pms, torch.Tensor)
    assert pms.shape == (64,) and pms.dtype == torch.int32
    assert len(call_nonzero.owners) == 4


# ---------------------------------------------------------------------------
# CUDA regression tests (SM120): fused_gather cross-rank validation & mHC MXFP8
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires an explicitly assigned CUDA device",
)
@torch.no_grad()
def test_packed_speculation_fused_gather_cross_rank_divergence_cuda():
    """Should Fix #3: fused_gather rejects cross-rank prefix_limit, slot, and submitted divergence."""
    import triton

    from hyperflare_recipes.components.packed_speculation import (
        _pack_confidence_and_valid_kernel,
        _unpack_and_publish_confidence_kernel,
        packed_broadcast_layout,
    )

    device = torch.device("cuda:0")
    rows, width, cap, world = 4, 3, 8, 2
    offsets, size = packed_broadcast_layout(
        (
            ((rows, width), torch.float32),
            ((rows,), torch.int64),
            ((rows,), torch.int32),
            ((rows,), torch.bool),
            ((rows,), torch.bool),
        )
    )
    _, slot_off, pl_off, sv_off, sub_off = offsets
    row_bytes = ((size + 15) // 16) * 16
    assert row_bytes % 8 == 0

    def pack_rank(conf, active, slots, prefix_limits, submitted):
        send = torch.zeros((row_bytes,), dtype=torch.uint8, device=device)
        _pack_confidence_and_valid_kernel[(1,)](
            conf,
            active,
            slots,
            prefix_limits,
            submitted,
            send,
            conf.stride(0),
            B=rows,
            D=width,
            SLOT_OFFSET=slot_off,
            PL_OFFSET=pl_off,
            SV_OFFSET=sv_off,
            SUB_OFFSET=sub_off,
            BLOCK_B=max(16, triton.next_power_of_2(rows)),
            num_warps=1,
        )
        return send

    def unpack(received, submitted):
        frame = torch.zeros((1,), dtype=torch.int64, device=device)
        conf_out = torch.zeros((rows, width), dtype=torch.float32, device=device)
        valid_out = torch.zeros((rows,), dtype=torch.bool, device=device)
        conf_frame = torch.zeros((2, cap, width), dtype=torch.float32, device=device)
        _unpack_and_publish_confidence_kernel[(1,)](
            received,
            submitted,
            frame,
            conf_out,
            valid_out,
            conf_frame,
            B=rows,
            D=width,
            CAP=cap,
            OUT_D=width,
            SLOT_OFFSET=slot_off,
            PL_OFFSET=pl_off,
            SV_OFFSET=sv_off,
            SUB_OFFSET=sub_off,
            ROW_BYTES=row_bytes,
            WORLD=world,
            BLOCK_CAP=max(16, triton.next_power_of_2(cap)),
            num_warps=1,
        )
        torch.cuda.synchronize()
        return conf_out, valid_out

    conf = torch.full((rows, width), 0.5, dtype=torch.float32, device=device)
    active = torch.tensor([True, True, False, True], device=device)
    slots = torch.tensor([0, 1, 2, 3], dtype=torch.int64, device=device)
    pl = torch.tensor([3, 2, 1, 3], dtype=torch.int32, device=device)
    sub = torch.tensor([True, True, False, True], device=device)

    # Matching ranks -> valid follows active & sub.
    r0 = pack_rank(conf, active, slots, pl, sub)
    r1 = pack_rank(conf, active, slots, pl, sub)
    _, valid = unpack(torch.cat([r0, r1]), sub)
    assert valid.tolist() == [True, True, False, True]

    # Prefix-limit mismatch on rank 1 -> all-False valid.
    pl_bad = pl.clone()
    pl_bad[0] = 2
    _, valid_pl = unpack(torch.cat([r0, pack_rank(conf, active, slots, pl_bad, sub)]), sub)
    assert not valid_pl.any()

    # Slot mismatch on rank 1 -> all-False valid.
    slots_bad = slots.clone()
    slots_bad[1] = 5
    _, valid_sl = unpack(torch.cat([r0, pack_rank(conf, active, slots_bad, pl, sub)]), sub)
    assert not valid_sl.any()

    # Submitted mismatch on rank 1 -> all-False valid.
    sub_bad = sub.clone()
    sub_bad[3] = False
    _, valid_sub = unpack(torch.cat([r0, pack_rank(conf, active, slots, pl, sub_bad)]), sub)
    assert not valid_sub.any()


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires an explicitly assigned CUDA device",
)
@torch.no_grad()
def test_mhc_emit_mxfp8_public_only_cudagraph_cuda():
    """Blocker #4 & #6: PreparedMHC(emit_mxfp8=True) warms via public API and replays in a frozen CUDAGraph."""
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession

    if not mhc.supports_finalize_mxfp8():
        pytest.skip("b12x fused mHC finalize_mxfp8 not supported on this device")

    device = torch.device("cuda:0")
    rows, streams, hidden = 256, 4, 5120
    residual = torch.randn((rows, streams, hidden), dtype=torch.bfloat16, device=device)
    weights = mhc.MHCWeights(
        fn=torch.randn((24, streams * hidden), dtype=torch.float32, device=device) * 0.01,
        scale=torch.tensor([0.1, 0.1, 0.1], dtype=torch.float32, device=device),
        base=torch.zeros((24,), dtype=torch.float32, device=device),
        norm=torch.ones((hidden,), dtype=torch.bfloat16, device=device),
    )
    scratch = mhc.MHCScratch.allocate(rows, hidden, device)

    arena = ScratchArena(device, overlap=True)
    with RecordedPreparationSession(
        device=device,
        checkpoint="test-mhc-mxfp8",
        workload_schema="test",
        numerical_policy="default",
        compile_workers=1,
        autotune_effort="default",
    ) as session:
        session.register_scratch(arena)
        op = mhc.PreparedMHC(
            (residual,),
            weights,
            scratch,
            session=session,
            name="mhc.test",
            workspace=arena,
            rms_eps=1e-6,
            hc_eps=1e-6,
            sinkhorn_iters=20,
            norm_eps=1e-6,
            emit_mxfp8=True,
            write_bf16=True,
            mxfp8_min_amax=1e-4,
        ).functional()
        session.tune(show_progress=False)

        residual_ref = residual.clone()
        _, _, _, bf16_ref, fp8_ref, sc_ref = op.run_with_mxfp8(residual_ref)
        torch.cuda.synchronize()
        assert fp8_ref.dtype == torch.float8_e4m3fn
        assert sc_ref.dtype == torch.uint8

        residual_g = residual.clone()
        graph = torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(graph):
            _, _, _, bf16_g, fp8_g, sc_g = op.run_with_mxfp8(residual_g)
        try:
            residual_g.copy_(residual)
            graph.replay()
            torch.cuda.synchronize()
            assert torch.equal(bf16_g, bf16_ref)
            assert torch.equal(fp8_g.view(torch.uint8), fp8_ref.view(torch.uint8))
            assert torch.equal(sc_g, sc_ref)
        finally:
            graph.reset()

