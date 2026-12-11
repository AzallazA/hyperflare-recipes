# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Regression and contract tests for SM120 shared-component fixes."""

from __future__ import annotations

import gc
import inspect
import os
import weakref
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components import (
    attention_output,
    block_fp8_weights,
    dense_epilogues,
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
    bases_nbytes = dense_epilogues._mxfp8_activation_bases_nbytes(layout)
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

    # Trigger lazy import of mla_norm_mxfp8._preparation before monkeypatching require_prepared
    # so _preparation does not bind the temporary mock across subsequent CUDA tests.
    getattr(mla_norm_quant.mla_norm_mxfp8, "prepare_reduce_norm", None)
    monkeypatch.setattr(mla_norm_quant, "supports_reduce_norm", lambda: True)
    monkeypatch.setattr(b12x_types, "require_prepared", lambda plan, *_a: plan)
    monkeypatch.setattr(
        mla_norm_quant.mla_norm_mxfp8,
        "prepare_reduce_norm",
        lambda *_a, **kw: recorded.append(("prepare", kw["write_scale_rows"])) or True,
        raising=False,
    )
    monkeypatch.setattr(
        mla_norm_quant.mla_norm_mxfp8,
        "run_reduce_norm",
        lambda *_a, **kw: recorded.append(("run", kw["write_scale_rows"])),
        raising=False,
    )
    monkeypatch.setattr(
        mla_norm_quant.mla_norm_mxfp8,
        "run_reduce_norm_with_swa",
        lambda *_a, **kw: recorded.append(("run_swa", kw["write_scale_rows"], kw["write_kv"])),
        raising=False,
    )

    class _Proj:
        def __init__(self, plan_handle: int):
            self.plan = SimpleNamespace(handle=plan_handle)
            self.output_layout = ((4, 1792), (1792, 1), torch.bfloat16)
            self.workspace_nbytes = 64
            self.parts = (torch.zeros((1792, 64), dtype=torch.uint8), torch.zeros((64,), dtype=torch.uint8))
            self.quantizer_plan = None

    proj = _Proj(99)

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

    # WeakKeyDictionary drops entries automatically once a projection is collected (no id() reuse hazard).
    temp_proj = _Proj(100)
    assert op.prepare_split_k_projection(temp_proj, write_scale_rows=False) is True
    assert len(mla_norm_quant._SPLIT_K_WRITE_SCALE_ROWS[op]) == 2
    del temp_proj
    gc.collect()
    assert len(mla_norm_quant._SPLIT_K_WRITE_SCALE_ROWS[op]) == 1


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

    getattr(mla_norm_quant.mla_norm_mxfp8, "prepare_reduce_norm", None)
    monkeypatch.setattr(mla_norm_quant, "supports_reduce_norm", lambda: True)
    monkeypatch.setattr(b12x_types, "require_prepared", lambda plan, *_a: plan)
    monkeypatch.setattr(mla_norm_quant.mla_norm_mxfp8, "prepare_reduce_norm", lambda *_a, **_kw: True, raising=False)
    monkeypatch.setattr(mla_norm_quant.mla_norm_mxfp8, "run_reduce_norm", fake_run_reduce_norm, raising=False)

    class _Plan:
        def __init__(self, handle_box: torch.Tensor):
            self._box = handle_box

        @property
        def handle(self):
            return self._box.item()

    class _Proj:
        def __init__(self, handle_box: torch.Tensor):
            self.plan = _Plan(handle_box)
            self.output_layout = ((4, 1792), (1792, 1), torch.bfloat16)
            self.workspace_nbytes = 64
            self.parts = (torch.zeros((1792, 64), dtype=torch.uint8), torch.zeros((64,), dtype=torch.uint8))
            self.quantizer_plan = None

    handle_box_a = torch.tensor(99, dtype=torch.int64)
    handle_box_b = torch.tensor(101, dtype=torch.int64)
    proj_a = _Proj(handle_box_a)
    proj_b = _Proj(handle_box_b)

    bases = (torch.zeros((4, 64), dtype=torch.uint8), None, torch.zeros((64,), dtype=torch.uint8))
    src = torch.zeros((4, 64), dtype=torch.bfloat16)

    # Per-projection lookup compiles under fullgraph=True with unbacked SymInt handles AND
    # does not mask an unprepared projection (proj_b falls back to op.write_scale_rows == True).
    assert op.prepare_split_k_projection(proj_a, write_scale_rows=False) is True

    torch._dynamo.reset()

    @torch.compile(fullgraph=True, backend="eager")
    def fn_prepared_and_unprepared(x, b0, b2):
        op.project_and_normalize(proj_a, x, (b0, None, b2), prequantized=True)
        projected, query, kv, _ = op.project_and_normalize(proj_b, x, (b0, None, b2), prequantized=True)
        return projected, query, kv

    fn_prepared_and_unprepared(src, bases[0], bases[2])
    assert seen_wsr == [False, True]

    # Preparing proj_b with write_scale_rows=False updates its own per-projection setting cleanly.
    assert op.prepare_split_k_projection(proj_b, write_scale_rows=False) is True
    torch._dynamo.reset()
    fn_prepared_and_unprepared(src, bases[0], bases[2])
    assert seen_wsr == [False, True, False, False]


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


def test_vocabulary_sampling_markov_opts_and_fused_summary_contracts():
    """Behavioral checks: opt4 op is absent, markov_batched_opt=4 is rejected, fused_summary defaults False."""
    assert vocabulary_sampling.ALLOWED_MARKOV_BATCHED_OPTS == (0, 1, 2, 3)
    assert not hasattr(torch.ops.flare, "markov_score_opt4")
    assert not hasattr(vocabulary_sampling, "MarkovScoreOpt4Kernel")
    sig = inspect.signature(vocabulary_sampling.PreparedVocabularySoftmax.__init__)
    assert sig.parameters["fused_summary"].default is False

    logits = torch.zeros((2, 4, 8), dtype=torch.bfloat16)
    probs = torch.zeros((2, 4, 8), dtype=torch.float32)
    valid = torch.zeros((2, 4), dtype=torch.bool)
    req = SimpleNamespace(
        capacity=4,
        vocab_size=8,
        status=torch.zeros(4, dtype=torch.int32),
        generation=torch.zeros(4, dtype=torch.int64),
        seed=torch.zeros(4, dtype=torch.int64),
        parameters=torch.zeros((4, 6), dtype=torch.float32),
        top_k=torch.zeros(4, dtype=torch.int32),
        histogram=torch.zeros((4, 8), dtype=torch.int32),
    )
    slots = torch.zeros(2, dtype=torch.int32)
    gens = torch.zeros(2, dtype=torch.int64)
    live = torch.tensor([2], dtype=torch.int32)
    candidates = torch.zeros((2, 3), dtype=torch.int64)
    with pytest.raises(ValueError, match="markov_batched_opt"):
        vocabulary_sampling.PreparedVocabularySoftmax(
            logits, probs, valid, req, slots, gens, live, candidates,
            start=0, runtime=None, session=None, coordinator=None, name="bad.opt4",
            markov_batched_opt=4,
        )
    with pytest.raises(TypeError, match="fused_summary"):
        vocabulary_sampling.PreparedVocabularySoftmax(
            logits, probs, valid, req, slots, gens, live, candidates,
            start=0, runtime=None, session=None, coordinator=None, name="bad.fs",
            fused_summary=1,
        )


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

        def __call__(self, source, output=None):
            self.calls += 1
            assert source.shape[0] == self.rows
            # Simulate world=2 gather by concatenating [source, source + 100].
            gathered = torch.cat([source, source + 100.0], dim=1)
            dst = self.output if output is None else output
            if dst is not None:
                dst.copy_(gathered)
                return dst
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

        scratch_calls: list[bool] = []

        def fake_scratch_specs(*, persistent_merge_state: bool = False):
            scratch_calls.append(persistent_merge_state)
            return ()

        return (
            SimpleNamespace(
                query=SimpleNamespace(operands={"persistent_merge_state": torch.empty((1,), dtype=torch.int32)}),
                layout=SimpleNamespace(merge_state_numel=numel, scratch_specs=fake_scratch_specs),
                bind=fake_bind,
                run=lambda _binding: None,
            ),
            scratch_calls,
        )

    state_zero, scratch_zero = make_state(0)
    call_zero = mxfp4_fixture.benchmark_call(state_zero, arguments={}, session=None, workspace=None)
    assert "persistent_merge_state" not in bind_calls[-1]
    assert scratch_zero == [False]
    assert len(call_zero.owners) == 3

    state_nonzero, scratch_nonzero = make_state(64)
    call_nonzero = mxfp4_fixture.benchmark_call(state_nonzero, arguments={}, session=None, workspace=None)
    pms = bind_calls[-1].get("persistent_merge_state")
    assert isinstance(pms, torch.Tensor)
    assert pms.shape == (64,) and pms.dtype == torch.int32
    assert scratch_nonzero == [True]
    assert len(call_nonzero.owners) == 4


# ---------------------------------------------------------------------------
# Round-2 fixes: defaults, fail-closed async CSF, collective/indexer/dense/mHC/WO
# ---------------------------------------------------------------------------


def test_shared_components_opt_in_defaults_are_false():
    """Shared-component opt-in accelerations default to False so existing recipes stay unchanged."""
    from hyperflare_recipes.components import moe, paged_batch

    assert inspect.signature(moe.PreparedRoutedExperts.__init__).parameters["async_csf_decode"].default is False
    assert inspect.signature(paged_batch.pack_engram_metadata).parameters["fuse_decode_prologue"].default is False
    assert inspect.signature(paged_batch.Metadata.pack).parameters["fuse_decode_prologue"].default is False
    assert inspect.signature(paged_batch.PreparedBatch.__init__).parameters["fuse_decode_prologue"].default is False
    assert paged_batch.PreparedBatch.fuse_decode_prologue is False
    assert inspect.signature(vocabulary_sampling.PreparedVocabularySoftmax.__init__).parameters["fused_summary"].default is False
    assert (
        inspect.signature(mxfp4_indexer.PreparedMXFP4Indexer.__init__).parameters["persistent_merge_state_max_rows"].default
        == 0
    )
    assert not hasattr(mxfp4_indexer, "_FALLBACK_DSA_MERGE_STATE")
    assert not hasattr(moe, "_b12x_dynamic_supports_strided_a")


def test_moe_async_csf_decode_fails_closed_without_companion_support(monkeypatch):
    """Explicit async_csf_decode=True fails closed instead of silently degrading when b12x lacks support."""
    from hyperflare_recipes.components import moe

    monkeypatch.setattr(moe, "_b12x_moe_op_supports_skip_w1_csf", lambda _op: False)
    fake_experts = SimpleNamespace(
        has_csf_blocks=True,
        plan=SimpleNamespace(activation=SimpleNamespace(outer_scale="token")),
    )
    with pytest.raises(RuntimeError, match="async_csf_decode=True requires b12x fused_moe skip_w1_csf_decode"):
        moe.PreparedRoutedExperts(
            torch.zeros((4, 8), dtype=torch.bfloat16),
            fake_experts,
            torch.zeros((4, 2), dtype=torch.int32),
            torch.zeros((4, 2), dtype=torch.float32),
            torch.zeros((4, 8), dtype=torch.bfloat16),
            session=None,
            name="moe.fail_closed",
            async_csf_decode=True,
        )


def test_chunked_allreduce_validates_dynamic_live_rows_before_any_chunk_launch():
    """Mixed non-dynamic/dynamic chunks must fail before launching chunk 0 when live_rows is None."""
    from hyperflare_recipes.components import collectives

    launched: list[int] = []

    class _FakePart:
        def __init__(self, idx: int, dynamic: bool):
            self.idx = idx
            self.dynamic_live_rows = dynamic

        def __call__(self, src, dst, **kwargs):
            launched.append(self.idx)
            dst.copy_(src)
            return dst

    op = collectives.PreparedChunkedAllReduce.__new__(collectives.PreparedChunkedAllReduce)
    op.bounds = [(0, 4), (4, 8)]
    op.parts = [_FakePart(0, False), _FakePart(1, True)]
    op.output = torch.zeros((8, 4), dtype=torch.bfloat16)

    with pytest.raises(ValueError, match="requires live_rows"):
        op(torch.ones((8, 4), dtype=torch.bfloat16), live_rows=None)
    assert launched == []


def test_mxfp4_indexer_select_uses_explicit_merge_state_only(monkeypatch):
    """_select never pulls merge_state from an implicit global dict."""
    assert not hasattr(mxfp4_indexer, "_PLAN_MERGE_STATES")

    bound_pms: list[object] = []
    monkeypatch.setattr(mxfp4_indexer, "plan_from_handle", lambda handle: SimpleNamespace(handle=handle))
    monkeypatch.setattr(
        mxfp4_indexer,
        "_bind_mxfp4_plan",
        lambda _plan, **kw: bound_pms.append(kw.get("persistent_merge_state")) or SimpleNamespace(),
    )
    monkeypatch.setattr(mxfp4_indexer.dsa, "run", lambda _binding: None)

    z = torch.zeros(1)
    mxfp4_indexer._select._init_fn(z, z, z, z, z, z, z, z, z, None, None, None, None, None, 42)
    explicit = torch.zeros((8,), dtype=torch.int32)
    mxfp4_indexer._select._init_fn(z, z, z, z, z, z, z, z, z, None, None, None, None, None, 42, None, explicit)
    assert bound_pms[0] is None
    assert bound_pms[1] is explicit


def test_dense_epilogues_list_tiler_guard_and_contiguous_scale_guard(monkeypatch):
    """register_dense_gemm_rope rejects list [128, 256] tiler; run_encoded_projection_rope checks scale contiguity."""
    from hyperflare_recipes.components import dense_epilogues

    assert not hasattr(dense_epilogues, "run_quantized_projection_accum")
    monkeypatch.setattr(dense_epilogues, "supports_dense_rope_epilogue", lambda: True)
    monkeypatch.setattr(
        dense_epilogues.blockscaled,
        "dense_rope_lowering",
        lambda _plan: SimpleNamespace(m=512, mma_tiler_mn=[128, 256]),
    )
    plan = SimpleNamespace(handle=987654)
    assert dense_epilogues.register_dense_gemm_rope(plan, head_dim=512, rope_dim=64) is False

    # Non-contiguous scale_mma must raise ValueError in run_encoded_projection_rope.
    proj = SimpleNamespace(
        output_layout=((4, 16), (16, 1), torch.bfloat16),
        workspace_nbytes=64,
        plan=SimpleNamespace(handle=1),
        parts=(torch.zeros((16, 16), dtype=torch.float8_e4m3fn), torch.zeros((16,), dtype=torch.uint8)),
    )
    bad_scale = torch.zeros((1, 4, 1, 32, 4, 4), dtype=torch.uint8)[:, ::2].permute(3, 4, 1, 5, 2, 0)
    bad_weight = SimpleNamespace(
        weight=SimpleNamespace(values=torch.zeros((16, 16), dtype=torch.float8_e4m3fn), scale_mma=bad_scale)
    )
    with pytest.raises(ValueError, match="contiguous in F8_128x4 layout"):
        dense_epilogues.run_encoded_projection_rope(
            proj,
            torch.zeros((4, 16), dtype=torch.float8_e4m3fn),
            torch.zeros((1, 1, 1, 32, 4, 4), dtype=torch.uint8),
            torch.zeros((4, 64), dtype=torch.float32),
            head_dim=512,
            weight=bad_weight,
        )


def test_mhc_prepare_call_includes_mxfp8_owners_in_output(monkeypatch):
    """PreparedMHC(emit_mxfp8=True) includes emitted FP8/scale buffers in PreparedCall.output."""
    captured_requests: list = []

    monkeypatch.setattr(mhc, "supports_finalize_mxfp8", lambda: True)
    monkeypatch.setattr(mhc, "supports_inplace_post_pre", lambda: False)
    monkeypatch.setattr(mhc, "declare", lambda _session, reqs: captured_requests.extend(reqs))
    monkeypatch.setattr(mhc, "register_finalizer", lambda *_a, **_kw: None)
    monkeypatch.setattr(mhc, "planned_scratch", lambda _specs, _ws: torch.zeros(16, dtype=torch.uint8))

    class _FakePlan:
        def request(self, *, name, prepare_call, benchmark_call):
            return SimpleNamespace(name=name, prepare_call=prepare_call, benchmark_call=benchmark_call)

    monkeypatch.setattr(mhc.mhc, "plan", lambda *_a, **_kw: _FakePlan())
    monkeypatch.setattr(mhc.mhc, "run_prepared", lambda *_a, **_kw: None)

    rows, hidden = 128, 4096
    residual = torch.zeros((rows, 4, hidden), dtype=torch.bfloat16)
    weights = mhc.MHCWeights(
        fn=torch.zeros((24, 4 * hidden), dtype=torch.float32),
        scale=torch.ones((3,), dtype=torch.float32),
        base=torch.zeros((24,), dtype=torch.float32),
        norm=torch.ones((hidden,), dtype=torch.bfloat16),
    )
    scratch = mhc.MHCScratch.allocate(rows, hidden, torch.device("cpu"))
    mhc.PreparedMHC(
        (residual,),
        weights,
        scratch,
        session=None,
        name="mhc.out_meta",
        workspace=torch.zeros(64, dtype=torch.uint8),
        rms_eps=1e-6,
        hc_eps=1e-6,
        sinkhorn_iters=20,
        norm_eps=1e-6,
        emit_mxfp8=True,
    )
    assert len(captured_requests) == 1
    fake_state = SimpleNamespace(
        scratch_specs=lambda: (),
        bind=lambda **_kw: SimpleNamespace(),
    )
    prep_call = captured_requests[0].prepare_call(fake_state)
    fp8_outputs = [t for t in prep_call.output if isinstance(t, torch.Tensor) and t.dtype == torch.float8_e4m3fn]
    scale_outputs = [t for t in prep_call.output if isinstance(t, torch.Tensor) and t.dtype == torch.uint8]
    assert len(fp8_outputs) == 1 and fp8_outputs[0].shape == (rows, hidden)
    assert len(scale_outputs) == 1 and scale_outputs[0].shape == (1, 1, hidden // 128, 32, 4, 4)


def test_attention_output_benchmark_inputs_shared_via_benchmark_resource(monkeypatch):
    """WO declarations with matching shapes share one _WOBenchmarkInputs via benchmark_resource."""
    cache: dict[object, object] = {}
    factory_calls: list[object] = []

    def fake_benchmark_resource(_session, key, factory):
        if key not in cache:
            factory_calls.append(key)
            cache[key] = factory()
        return cache[key]

    captured_requests: list = []
    monkeypatch.setattr(attention_output, "benchmark_resource", fake_benchmark_resource)
    monkeypatch.setattr(attention_output, "declare", lambda _session, reqs: captured_requests.extend(reqs))
    monkeypatch.setattr(attention_output, "register_finalizer", lambda *_a, **_kw: None)
    monkeypatch.setattr(attention_output, "planned_scratch", lambda _specs, _ws: torch.zeros(16, dtype=torch.uint8))

    class _FakePlan:
        def request(self, *, name, prepare_call, benchmark_call):
            return SimpleNamespace(name=name, prepare_call=prepare_call, benchmark_call=benchmark_call)

    monkeypatch.setattr(attention_output.wo_projection, "plan", lambda *_a, **_kw: _FakePlan())

    weight_mat = SimpleNamespace(
        values=torch.zeros((128, 128), dtype=torch.float8_e4m3fn),
        scale_rows=None,
        scale_mma=torch.zeros((128,), dtype=torch.uint8),
        values_tiled=None,
    )
    weights = SimpleNamespace(groups=2, group_width=128, rank=128, hidden=128, wo_a=weight_mat, wo_b=weight_mat)
    source = torch.zeros((4, 2, 128), dtype=torch.bfloat16)
    output = torch.zeros((4, 128), dtype=torch.bfloat16)
    ws = torch.zeros(64, dtype=torch.uint8)
    for idx in range(2):
        attention_output.PreparedGroupedOutputProjection(
            source, weights, output, session=None, name=f"wo.{idx}", workspace=ws
        )
    assert len(captured_requests) == 2
    fake_state = SimpleNamespace(scratch_specs=lambda: (), bind=lambda **_kw: SimpleNamespace(), run=lambda _b: None)
    c0 = captured_requests[0].benchmark_call(fake_state)
    c1 = captured_requests[1].benchmark_call(fake_state)
    assert len(factory_calls) == 1
    assert c0.owners[0] is c1.owners[0]


def test_expert_overlap_missing_activation_plan_raises(monkeypatch):
    """Non-fused shared expert with missing activation plan handle (0) raises ValueError."""
    import b12x.gemm as b12x_gemm

    import b12x.preparation.types as b12x_prep_types

    class _FakeStream:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(torch.cuda, "stream", lambda _s: _FakeStream())
    monkeypatch.setattr(expert_overlap, "is_fused_swiglu_down_plan", lambda _h: False)
    monkeypatch.setattr(b12x_gemm, "mxfp8_mm_bases", lambda *_a, **_kw: None)
    monkeypatch.setattr(b12x_prep_types, "plan_from_handle", lambda h: SimpleNamespace(handle=h))

    src = torch.zeros((4, 16), dtype=torch.bfloat16)
    gate_up = torch.zeros((4, 32), dtype=torch.bfloat16)
    inter = torch.zeros((4, 16), dtype=torch.bfloat16)
    proj = torch.zeros((4, 16), dtype=torch.bfloat16)
    ws = torch.zeros(64, dtype=torch.uint8)
    w = torch.zeros((32, 16), dtype=torch.float8_e4m3fn)
    s = torch.zeros((32,), dtype=torch.uint8)
    enc = [torch.zeros((4, 16), dtype=torch.float8_e4m3fn), torch.zeros(1), torch.zeros(1)]

    with pytest.raises(ValueError, match="missing shared-expert activation plan"):
        expert_overlap._run_shared_expert(
            src,
            [w, w],
            [s, s],
            [None, None],
            [None, None],
            [0, 0],
            [gate_up, inter, proj],
            ws,
            [11, 22, 0],
            "swiglu",
            0.0,
            False,
            _FakeStream(),
            [],
            [0, 0, 0],
            [0, 0],
            external_encoded=enc,
        )


# ---------------------------------------------------------------------------
# Round-3 fixes: Stream-K 4B alignment/sizing, MoE skip_zero_scatter fail-fast,
# vocabulary gather buffers pooling, and packed_speculation policy getattr
# ---------------------------------------------------------------------------


def test_dense_epilogues_carve_sk_workspace_rounds_non_aligned_and_rejects_undersized(monkeypatch):
    """_carve_sk_workspace & _finalize_preparation align non-4B sk_bytes and reject undersized workspaces."""
    from hyperflare_recipes.components import dense_epilogues
    from ignition.preparation.scratch import ScratchArena

    assert dense_epilogues._align_streamk_nbytes(0) == 0
    assert dense_epilogues._align_streamk_nbytes(-4) == 0
    assert dense_epilogues._align_streamk_nbytes(1) == 4
    assert dense_epilogues._align_streamk_nbytes(13) == 16
    assert dense_epilogues._align_streamk_nbytes(16) == 16

    device = torch.device("cpu")
    bases_nbytes = 256
    assert dense_epilogues._carve_sk_workspace(None, bases_nbytes, 0, device) is None

    # Non-4-byte-aligned sk_bytes=13 rounds to 16 bytes (4 float32s) on ScratchArena, Tensor, and None.
    arena = ScratchArena(device, overlap=False)
    sk_arena = dense_epilogues._carve_sk_workspace(arena, bases_nbytes, 13, device)
    assert sk_arena is not None and sk_arena.dtype == torch.float32 and sk_arena.shape == (4,)

    ws_exact = torch.zeros(bases_nbytes + 16, dtype=torch.uint8, device=device)
    sk_tensor = dense_epilogues._carve_sk_workspace(ws_exact, bases_nbytes, 13, device)
    assert sk_tensor is not None and sk_tensor.dtype == torch.float32 and sk_tensor.shape == (4,)
    assert sk_tensor.data_ptr() == ws_exact.data_ptr() + bases_nbytes

    sk_none = dense_epilogues._carve_sk_workspace(None, bases_nbytes, 13, device)
    assert sk_none is not None and sk_none.dtype == torch.float32 and sk_none.shape == (4,)

    # Undersized tensor workspaces (including bases + raw=13 < bases + aligned=16) must raise ValueError.
    ws_unaligned_short = torch.zeros(bases_nbytes + 13, dtype=torch.uint8, device=device)
    with pytest.raises(ValueError, match="smaller than"):
        dense_epilogues._carve_sk_workspace(ws_unaligned_short, bases_nbytes, 13, device)

    ws_too_small = torch.zeros(bases_nbytes, dtype=torch.uint8, device=device)
    with pytest.raises(ValueError, match="smaller than"):
        dense_epilogues._carve_sk_workspace(ws_too_small, bases_nbytes, 13, device)

    with pytest.raises(ValueError, match="multiple of 4"):
        dense_epilogues._carve_sk_workspace(ws_exact, 3, 16, device)

    with pytest.raises(ValueError, match="contiguous 1D uint8"):
        dense_epilogues._carve_sk_workspace(torch.zeros((2, 140), dtype=torch.uint8), bases_nbytes, 13, device)

    # End-to-end _finalize_preparation rounds unaligned Stream-K sizes from swiglu_down_streamk_bytes.
    from b12x.gemm.blockscaled import MXFP8LinearWeight
    from b12x.quantization import mxfp8

    rows, width, out_features = 32, 128, 64
    values = torch.zeros((out_features, width), dtype=torch.float8_e4m3fn)
    scale_rows = torch.full((1, out_features, width // 32), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu)
    scale_mma = torch.full((1, 1, 1, 32, 4, 4), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu).permute(
        3, 4, 1, 5, 2, 0
    )
    weight = MXFP8LinearWeight(
        weight=mxfp8.MXFP8Rows(values=values, scale_rows=scale_rows, scale_mma=scale_mma),
        out_features=out_features,
        in_features=width,
        padded_in_features=width,
    )
    finalizers = []
    monkeypatch.setattr(dense_epilogues, "declare", lambda _s, _r: None)
    monkeypatch.setattr(dense_epilogues, "register_finalizer", lambda _s, cb, **_kw: finalizers.append(cb))
    monkeypatch.setattr(
        dense_epilogues.blockscaled,
        "swiglu_down_streamk_bytes",
        lambda *_a, **_kw: 13,
        raising=False,
    )
    prep_arena = ScratchArena(device, overlap=False)
    fused = dense_epilogues.PreparedFusedSwiGLUDown(
        torch.zeros((rows, 2 * width), dtype=torch.bfloat16),
        weight,
        torch.zeros((rows, out_features), dtype=torch.bfloat16),
        session=object(),
        name="sk.align",
        workspace=prep_arena,
    )
    fused.plan._install(
        SimpleNamespace(
            config=None,
            state=SimpleNamespace(uses_128x256=True),
            scratch=(),
            closed=False,
            device=SimpleNamespace(ordinal=0),
        )
    )
    for cb in finalizers:
        cb()
    assert fused.streamk_nbytes == 16
    assert fused.streamk_workspace is not None
    assert fused.streamk_workspace.dtype == torch.float32
    assert fused.streamk_workspace.numel() == 4


def test_moe_skip_zero_scatter_public_predicate_and_fail_fast(monkeypatch):
    """skip_zero_scatter=True uses public plan_uses_split_materialized_dynamic and fails fast when unsupported."""
    from hyperflare_recipes.components import moe

    # 1) __init__ fails closed when op lacks skip_zero_scatter support.
    monkeypatch.setattr(moe, "_b12x_moe_op_supports_preinit", lambda _op: False)
    monkeypatch.setattr(moe.fused_moe, "materialize_scale_templates", lambda _e: None)
    monkeypatch.setattr(moe, "record_routed_expert_tensors", lambda _e: None)
    fake_experts = SimpleNamespace(
        has_csf_blocks=False,
        num_experts=8,
        plan=SimpleNamespace(activation=SimpleNamespace(outer_scale="token")),
    )
    with pytest.raises(RuntimeError, match="skip_zero_scatter=True requires b12x fused_moe skip_zero_scatter"):
        moe.PreparedRoutedExperts(
            torch.zeros((4, 8), dtype=torch.bfloat16),
            fake_experts,
            torch.zeros((4, 2), dtype=torch.int32),
            torch.zeros((4, 2), dtype=torch.float32),
            torch.zeros((4, 8), dtype=torch.bfloat16),
            session=None,
            name="moe.skip_zero_fail_init",
            skip_zero_scatter=True,
        )

    # 2) _finalize_functional collapses onto public fused_moe.plan_uses_split_materialized_dynamic
    #    (no private launcher.kernel probe) and fails fast if skip_zero_scatter=True lacks predicate support.
    from b12x.moe import fused_moe as fm

    monkeypatch.setattr(fm, "scale_buffers", lambda _binding: ((), ()))
    monkeypatch.setattr(fm, "supports_prequant_mxfp8", lambda _plan, _tok: False)
    monkeypatch.setattr(fm, "supports_prequant_a4", lambda _plan, _tok: False)

    def _make_moe_op(*, requested: bool, capacity: bool):
        op = moe.PreparedRoutedExperts.__new__(moe.PreparedRoutedExperts)
        op.experts = SimpleNamespace(
            has_csf_blocks=False,
            release_weight_views=lambda: None,
        )
        op.num_experts = 8
        op.top_k = 2
        op.precision = {}
        op.output_layout = ((16, 64), (64, 1), torch.bfloat16)
        op.integrated_routing = False
        op.grouped_output = False
        op.binding = SimpleNamespace()
        op.preparation_arena = None
        op._async_csf_enabled = False
        op._moe_asym_csf_enabled = False
        op._op_accepts_skip_w1_csf = False
        op._skip_zero_scatter_requested = requested
        op._capacity_skip_zero_scatter = capacity
        op._is_trellismx_p8 = False
        launch_plan = SimpleNamespace(implementation="dynamic", deterministic_output=False)
        caps = SimpleNamespace(output_layout="token")
        # Even when private kernel attrs exist on launchers, they must never be probed.
        private_launcher = SimpleNamespace(kernel=SimpleNamespace(split_phase_launch=2, skip_zero_scatter=True))
        state = SimpleNamespace(
            scratch=SimpleNamespace(launch_plan=launch_plan, caps=caps),
            launchers=(private_launcher,),
        )
        op.plan = SimpleNamespace(
            scratch_specs=lambda: (SimpleNamespace(dtype=torch.uint8, nbytes=64),),
            _prepared=SimpleNamespace(state=state),
        )
        return op

    monkeypatch.setattr(fm, "plan_uses_split_materialized_dynamic", None, raising=False)
    op_missing = _make_moe_op(requested=True, capacity=True)
    with pytest.raises(RuntimeError, match="plan_uses_split_materialized_dynamic"):
        op_missing._finalize_functional()

    # Without explicit skip_zero_scatter=True, missing predicate does not raise and never falls back to private attrs.
    op_default = _make_moe_op(requested=False, capacity=False)
    op_default._finalize_functional()
    assert op_default.supports_preinit_scatter is False

    # With public predicate returning True, supports_preinit_scatter is enabled.
    monkeypatch.setattr(fm, "plan_uses_split_materialized_dynamic", lambda _lp, _c: True, raising=False)
    op_ok = _make_moe_op(requested=True, capacity=True)
    op_ok._finalize_functional()
    assert op_ok.supports_preinit_scatter is True

    # With public predicate returning False (non-split-materialized shape), stays False without raising.
    monkeypatch.setattr(fm, "plan_uses_split_materialized_dynamic", lambda _lp, _c: False, raising=False)
    op_false = _make_moe_op(requested=True, capacity=True)
    op_false._finalize_functional()
    assert op_false.supports_preinit_scatter is False


def test_vocabulary_projection_chunked_gather_uses_buffers_pool(monkeypatch):
    """gather_dst and tail_dst route through buffers.zeros(...) when a buffer pool is supplied."""
    pool_allocs: list[tuple[tuple[int, ...], torch.dtype]] = []

    class _FakeBuffers:
        def zeros(self, shape, dtype):
            pool_allocs.append((tuple(shape), dtype))
            return torch.zeros(shape, dtype=dtype)

    class _FakeAllGather:
        def __init__(self, source, output, **_kw):
            self.source = source
            self.output = output

    class _FakeUnquantizedProjection:
        def __init__(self, *_a, **_kw):
            pass

    monkeypatch.setattr(vocabulary, "PreparedAllGather", _FakeAllGather)
    monkeypatch.setattr(vocabulary, "UnquantizedProjection", _FakeUnquantizedProjection)

    runtime = SimpleNamespace(world_size=2, max_batch_size=6)
    source = torch.zeros((10, 8), dtype=torch.float32)
    weight = torch.zeros((4, 8), dtype=torch.float32)
    local_out = torch.empty((10, 4), dtype=torch.float32)
    full_out = torch.empty((10, 8), dtype=torch.float32)

    vocabulary.PreparedVocabularyProjection(
        source,
        weight,
        local_out,
        full_out,
        runtime=runtime,
        session=None,
        coordinator=None,
        name="vocab.pool",
        buffers=_FakeBuffers(),
    )
    assert pool_allocs == [((6, 8), torch.float32), ((4, 8), torch.float32)]


def test_packed_speculation_missing_decode_policy_attr_defaults_false(monkeypatch):
    """PreparedPackedSpeculativeRound defaults fuse_decode_prologue/early_engram_publish safely via getattr."""
    from hyperflare_recipes.components import packed_speculation

    monkeypatch.setattr(
        packed_speculation,
        "PreparedCausalPrefixAllocation",
        lambda *_a, **_kw: SimpleNamespace(functional=lambda: SimpleNamespace()),
    )

    owner = SimpleNamespace(
        inputs=SimpleNamespace(query_lengths=torch.zeros(4, dtype=torch.int32)),
        requests=SimpleNamespace(capacity=4),
        pool=SimpleNamespace(backing=torch.zeros(1)),
        weights=SimpleNamespace(draft=SimpleNamespace(confidence_head=None), shard=SimpleNamespace(world_size=1)),
        policy=SimpleNamespace(decode=SimpleNamespace()),
        result_runtime=None,
        collectives={"vocabulary_runtime": None},
    )
    source = SimpleNamespace(owner=owner, batch=2, width=3, distribution_confidence=True)
    target = SimpleNamespace(owner=owner, batch=2, width=3, target_token_capacity=8)
    round_op = packed_speculation.PreparedPackedSpeculativeRound(
        source,
        target,
        torch.zeros(4, dtype=torch.int32),
        torch.zeros((2, 4, 2), dtype=torch.float32),
        name="packed.getattr",
    )
    assert round_op.fuse_decode_prologue is False
    assert round_op.early_engram_publish is False


# ---------------------------------------------------------------------------
# Round-4 fixes: post-validation early Engram, MoE scale_storage & side_streams
# consolidation, mHC in_place_pre default, SwiGLU write_scale_rows probe,
# Stream-K scratch unification, and collectives has_live_rows fail-fast/metadata
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("use_broadcast", [False, True])
def test_packed_speculation_early_engram_runs_after_validation_in_both_branches(use_broadcast):
    """_maybe_publish_early_engram must run AFTER _run_validation and see post-validation admitted/q_lengths."""
    from hyperflare_recipes.components import packed_speculation
    from hyperflare_recipes.components.parallel_draft import DraftProposalState

    events: list[tuple[str, object]] = []
    batch, width, cap = 2, 3, 4
    q_lengths = torch.tensor([3, 2, 0, 0], dtype=torch.int32)
    row_slot_ids = torch.tensor([0, 1, 0, 0], dtype=torch.int32)
    row_generations = torch.zeros((cap,), dtype=torch.int64)
    live_rows = torch.tensor([2], dtype=torch.int32)
    req_state_rows = torch.zeros((cap, 1), dtype=torch.int32)

    owner = SimpleNamespace(
        inputs=SimpleNamespace(
            row_slot_ids=row_slot_ids,
            row_generations=row_generations,
            query_lengths=q_lengths,
            live_rows=live_rows,
            request_state_rows=req_state_rows,
        ),
        requests=SimpleNamespace(
            capacity=cap,
            generation=torch.zeros((cap,), dtype=torch.int64),
            status=torch.ones((cap,), dtype=torch.int32),
        ),
        frame=torch.tensor([0], dtype=torch.int64),
    )

    proposal = DraftProposalState(
        before=torch.zeros((batch,), dtype=torch.int32),
        active=torch.tensor([True, True]),
        candidates=torch.zeros((batch, width), dtype=torch.int64),
        drafts=torch.zeros((batch, width - 1), dtype=torch.int64),
        valid=torch.ones((batch, width - 1), dtype=torch.bool),
        base_offset=torch.zeros((batch,), dtype=torch.int64),
        metadata=None,
        confidence=torch.full((batch, width - 1), 0.9, dtype=torch.float32),
    )

    source = SimpleNamespace(
        owner=owner,
        batch=batch,
        width=width,
        probability_shape=(batch, width - 1, 4),
        propose=lambda **_kw: proposal,
        commit_draft_rng=lambda **_kw: None,
    )

    verify_calls: list[dict] = []

    class _FakeTarget:
        width = 3
        target_token_capacity = 6
        supports_early_engram_publish = True
        decoder = SimpleNamespace(table_requests=lambda _meta: "engram_handle")

        def verify(self, admitted, **kwargs):
            verify_calls.append({"admitted": admitted, **kwargs})
            return "verified"

    op = packed_speculation.PreparedPackedSpeculativeRound.__new__(
        packed_speculation.PreparedPackedSpeculativeRound
    )
    op.source = source
    op.target = _FakeTarget()
    op.prefix_limits = torch.tensor([3, 2, 0, 0], dtype=torch.int32)
    op.confidence_output = torch.zeros((2, cap, width - 1), dtype=torch.float32)
    op.confidence_head = None
    op.fused_gather = False
    op.fuse_decode_prologue = False
    op.early_engram_publish = True
    op.world = 2
    op.validation_shape = (2, cap)
    op.broadcast = (lambda _bufs: events.append(("broadcast", None))) if use_broadcast else None
    op.allocator = lambda _conf, _slots, _sub, _sv, _pl, _ql: torch.tensor([True, True])

    def fake_validation(val_buf):
        events.append(("validation", val_buf[0, :batch].tolist()))
        # Simulate cross-rank divergence: rank sum == 1 < world (2) so validation rejects the batch!
        out = torch.zeros_like(val_buf)
        out[0, 0] = 1.0
        out[0, 1] = 2.0
        return out

    op.validation = fake_validation

    def fake_publish(prop, adm, _row_slots, ql):
        events.append(("early_engram", (adm.tolist(), ql.tolist())))
        return "published_after_validation"

    op._maybe_publish_early_engram = fake_publish

    result = op()
    assert result == "verified"
    event_names = [name for name, _ in events]
    assert event_names.index("validation") < event_names.index("early_engram")
    # Post-validation admitted is all-False and q_lengths is zeroed when a submitted row diverges.
    engram_payload = dict(events)["early_engram"]
    assert engram_payload == ([False, False], [0, 0])
    assert verify_calls[-1]["prepublished_raw_history"] == "published_after_validation"


def test_parallel_draft_supports_early_engram_publish_gated_on_decoder(monkeypatch):
    """supports_early_engram_publish is gated on target decoder support and dead vocab_fused_summary is absent."""
    from hyperflare_recipes.components import parallel_draft

    assert parallel_draft.PreparedParallelDraftRound.supports_early_engram_publish is False
    assert not hasattr(parallel_draft.PreparedParallelDraftRound, "vocab_fused_summary")
    assert parallel_draft._decoder_accepts_prepublished_raw_history(None) is False

    class _LegacyDecoder:
        auxiliary = None

        def __call__(self, metadata, *, draft_ctx=None, draft_surv=None, skip_embed_prefetch=False):
            return None

    class _NewDecoder:
        auxiliary = None

        def __call__(self, metadata, *, prepublished_raw_history=None, draft_ctx=None):
            return None

    class _ExplicitDecoder:
        auxiliary = None
        supports_prepublished_raw_history = True

        def __call__(self, metadata):
            return None

    class _ExplicitDisabledDecoder:
        auxiliary = None
        supports_prepublished_raw_history = False

        def __call__(self, metadata, *, prepublished_raw_history=None):
            return None

    assert parallel_draft._decoder_accepts_prepublished_raw_history(_LegacyDecoder()) is False
    assert parallel_draft._decoder_accepts_prepublished_raw_history(_NewDecoder()) is True
    assert parallel_draft._decoder_accepts_prepublished_raw_history(_ExplicitDecoder()) is True
    assert parallel_draft._decoder_accepts_prepublished_raw_history(_ExplicitDisabledDecoder()) is False
    assert parallel_draft._decoder_accepts_prepublished_raw_history(lambda metadata: None) is False
    assert (
        parallel_draft._decoder_accepts_prepublished_raw_history(
            lambda metadata, *, prepublished_raw_history=None: None
        )
        is True
    )

    # End-to-end PreparedParallelDraftRound.__init__ gating on target decoder signature.
    monkeypatch.setattr(
        parallel_draft,
        "prepare_batch",
        lambda *_a, **_kw: SimpleNamespace(
            validation_input=torch.zeros((2, 2)), validation_sum=torch.zeros((2, 2))
        ),
    )
    monkeypatch.setattr(parallel_draft, "PreparedAllReduce", lambda *_a, **_kw: SimpleNamespace())

    def _make_round(decoder_instance, *, proposal_only: bool = False):
        owner = SimpleNamespace(
            vocabulary_parallel_sampling=False,
            vocabulary_top_k=None,
            policy=SimpleNamespace(decode=SimpleNamespace(vocab_fused_summary=True)),
            pool=SimpleNamespace(backing=torch.zeros(1)),
            inputs=SimpleNamespace(page_tables=torch.zeros((2, 4), dtype=torch.int32)),
            weights=SimpleNamespace(
                shard=SimpleNamespace(world_size=1),
                config=SimpleNamespace(draft=SimpleNamespace(noise_token=0)),
                draft=SimpleNamespace(markov_head=None),
            ),
            requests=SimpleNamespace(capacity=4, vocab_size=8),
            tables=None,
            scratch=SimpleNamespace(rows=lambda *_a: None),
            draft_scratch=SimpleNamespace(rows=lambda *_a: None),
            session=None,
            workspace=None,
            collectives={"runtime": None, "coordinator": None},
            page_tokens=16,
            block_size=1,
            logit_offset=0,
        )
        forwards = SimpleNamespace(
            decoder=lambda *_a, **_kw: decoder_instance,
            context=lambda *_a, **_kw: None,
            draft=lambda *_a, **_kw: None,
        )
        return parallel_draft.PreparedParallelDraftRound(
            owner,
            batch=1,
            width=1,
            name="pd.engram_gate",
            generate_proposals=False,
            proposal_only=proposal_only,
            forwards=forwards,
        )

    r_legacy = _make_round(_LegacyDecoder())
    assert r_legacy.supports_early_engram_publish is False
    assert not hasattr(r_legacy, "vocab_fused_summary")

    r_new = _make_round(_NewDecoder())
    assert r_new.supports_early_engram_publish is True
    assert not hasattr(r_new, "vocab_fused_summary")

    r_prop_only = _make_round(_NewDecoder(), proposal_only=True)
    assert r_prop_only.supports_early_engram_publish is False


def test_moe_skip_w1_csf_decode_requires_validated_scale_storage():
    """skip_w1_csf_decode=True rejects scale_storage=None and validates shape/stride/dtype/device."""
    from hyperflare_recipes.components import moe

    op = moe.PreparedRoutedExperts.__new__(moe.PreparedRoutedExperts)
    op.output = None
    op.output_layout = ((4, 8), (8, 1), torch.bfloat16)
    op.workspace_nbytes = 64
    op.scale_inputs = []
    op.scale_layouts = (((4, 8), (8, 1), torch.uint8),)
    op.integrated_routing = False
    op.grouped_output = False
    op.prequantized_input = False
    op.supports_preinit_scatter = False
    op.supports_w1_scale_reuse = True
    op.supports_async_csf_decode = True
    op.precision = {}
    op.plan = SimpleNamespace(handle=1)

    src = torch.zeros((4, 8), dtype=torch.bfloat16)
    ids = torch.zeros((4, 2), dtype=torch.int32)
    weights = torch.ones((4, 2), dtype=torch.float32)

    with pytest.raises(ValueError, match="requires caller-provided pre-decoded scale_storage"):
        op(src, ids, weights, skip_w1_csf_decode=True, scale_storage=None)

    # Wrong shape
    with pytest.raises(ValueError, match=r"caller scale_storage\[0\] must match"):
        op(src, ids, weights, skip_w1_csf_decode=True, scale_storage=[torch.zeros((4, 4), dtype=torch.uint8)])

    # Wrong stride (transposed non-contiguous view of same shape)
    bad_stride = torch.zeros((8, 4), dtype=torch.uint8).t()
    assert tuple(bad_stride.shape) == (4, 8) and bad_stride.stride() != (8, 1)
    with pytest.raises(ValueError, match=r"caller scale_storage\[0\] must match"):
        op(src, ids, weights, skip_w1_csf_decode=True, scale_storage=[bad_stride])

    # Wrong dtype
    with pytest.raises(ValueError, match=r"caller scale_storage\[0\] must match"):
        op(src, ids, weights, skip_w1_csf_decode=True, scale_storage=[torch.zeros((4, 8), dtype=torch.int8)])

    # Wrong device (meta vs cpu)
    with pytest.raises(ValueError, match=r"caller scale_storage\[0\] must match"):
        op(
            src,
            ids,
            weights,
            skip_w1_csf_decode=True,
            scale_storage=[torch.empty((4, 8), dtype=torch.uint8, device="meta")],
        )


def test_moe_async_csf_consolidated_onto_side_streams_and_guards_lifecycle(monkeypatch):
    """Async CSF W1 decode reuses side_streams.Task (no bespoke flare:: ops) and guards launch/join lifecycle."""
    from hyperflare_recipes.components import moe, side_streams

    assert not hasattr(torch.ops.flare, "async_csf_decode_w1_start")
    assert not hasattr(torch.ops.flare, "async_csf_decode_w1_join")
    assert not hasattr(moe, "_ASYNC_CSF_OPS")
    assert not hasattr(moe, "_ASYNC_CSF_EVENTS")

    decoded_calls: list[int] = []
    monkeypatch.setattr(
        moe,
        "_exec_async_csf_w1",
        lambda _experts, _cta, storage: decoded_calls.append(len(storage)),
    )

    op = moe.PreparedRoutedExperts.__new__(moe.PreparedRoutedExperts)
    op.supports_async_csf_decode = True
    op.scale_layouts = (((4, 8), (8, 1), torch.uint8),)
    op.experts = SimpleNamespace()
    op._async_csf_task = None
    op._async_csf_cta_cap_kwarg = None
    op._async_csf_sync_pending = False

    anchor = torch.zeros((4, 8), dtype=torch.bfloat16)

    # 1) Synchronous fallback path: join without start fails, overlapping launch fails, clean launch/join succeeds.
    with pytest.raises(RuntimeError, match="without a preceding launch"):
        op.join_async_csf_w1(None, anchor)
    with pytest.raises(RuntimeError, match="without a preceding launch"):
        op.join_async_csf_w1(([torch.zeros((4, 8), dtype=torch.uint8)], None), anchor)

    pending = op.start_async_csf_w1(anchor)
    assert decoded_calls == [1]
    with pytest.raises(RuntimeError, match="still in flight"):
        op.start_async_csf_w1(anchor)
    storage = op.join_async_csf_w1(pending, anchor)
    assert len(storage) == 1 and storage[0].shape == (4, 8)
    with pytest.raises(RuntimeError, match="without a preceding launch"):
        op.join_async_csf_w1(pending, anchor)

    # 2) CUDA side_streams.Task path: delegates to Task.launch / Task.join with overlapping/join-without-start guards.
    class _FakeStream:
        def __init__(self, handle=0, device=None):
            self.cuda_stream = handle
            self.device = device

        def wait_stream(self, _other):
            pass

        def wait_event(self, _ev):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    class _FakeEvent:
        def record(self, _stream):
            pass

    monkeypatch.setattr(torch.cuda, "ExternalStream", lambda handle, device=None: _FakeStream(handle, device))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: _FakeStream(0, device))
    monkeypatch.setattr(torch.cuda, "stream", lambda s: s)
    monkeypatch.setattr(torch.cuda, "Event", _FakeEvent)

    handle = 999_992
    task = side_streams.Task.__new__(side_streams.Task)
    task.purpose = "ds41-csf-decode"
    task.run = lambda _ins, outs: decoded_calls.append(len(outs))
    task.low_priority = False
    task.high_priority = False
    task.stream_handle = 4567
    task.handle = handle
    side_streams._TASKS[handle] = task
    side_streams._EVENTS.pop(handle, None)
    try:
        # Exercise Task.launch / Task.join lifecycle via side_streams custom ops.
        launch_impl = side_streams._launch._init_fn
        join_impl = side_streams._join._init_fn
        out_bufs = [torch.zeros((4, 8), dtype=torch.uint8)]
        launch_impl(anchor, [], out_bufs, handle, 4567)
        assert decoded_calls == [1, 1]
        with pytest.raises(RuntimeError, match="still in flight"):
            launch_impl(anchor, [], out_bufs, handle, 4567)
        join_impl(anchor, [], out_bufs, handle)
        with pytest.raises(RuntimeError, match="without a preceding launch"):
            join_impl(anchor, [], out_bufs, handle)
    finally:
        side_streams._EVENTS.pop(handle, None)
        side_streams._TASKS.pop(handle, None)


def test_mhc_in_place_pre_defaults_false_and_opt_in_works(monkeypatch):
    """PreparedMHC defaults in_place_pre to False (opt-in) while honoring explicit in_place_pre=True."""
    monkeypatch.setattr(mhc, "supports_inplace_post_pre", lambda: False)
    monkeypatch.setattr(mhc, "declare", lambda *_a, **_kw: None)
    monkeypatch.setattr(mhc, "register_finalizer", lambda *_a, **_kw: None)
    monkeypatch.setattr(mhc.mhc, "plan", lambda *_a, **_kw: SimpleNamespace(request=lambda **_kw: None))

    rows, hidden = 16, 4096
    residual = torch.zeros((rows, 4, hidden), dtype=torch.bfloat16)
    branch = torch.zeros((rows, hidden), dtype=torch.bfloat16)
    post = torch.zeros((rows, 4), dtype=torch.float32)
    comb = torch.zeros((rows, 4, 4), dtype=torch.float32)
    weights = mhc.MHCWeights(
        fn=torch.zeros((24, 4 * hidden), dtype=torch.float32),
        scale=torch.ones((3,), dtype=torch.float32),
        base=torch.zeros((24,), dtype=torch.float32),
        norm=torch.ones((hidden,), dtype=torch.bfloat16),
    )
    scratch = mhc.MHCScratch.allocate(rows, hidden, torch.device("cpu"))
    common = dict(
        session=None,
        name="mhc.in_place_pre",
        workspace=torch.zeros(64, dtype=torch.uint8),
        rms_eps=1e-6,
        hc_eps=1e-6,
        sinkhorn_iters=20,
        norm_eps=1e-6,
    )

    op_default = mhc.PreparedMHC((residual,), weights, scratch, **common)
    assert op_default.in_place_pre is False

    op_opt_in = mhc.PreparedMHC((residual,), weights, scratch, in_place_pre=True, **common)
    assert op_opt_in.in_place_pre is True

    with pytest.raises(ValueError, match="in_place_pre is only supported for operation='pre'"):
        mhc.PreparedMHC((branch, residual, post, comb), weights, scratch, in_place_pre=True, **common)


def test_dense_epilogues_write_scale_rows_contract_and_unified_scratch_layout(monkeypatch):
    """PreparedFusedSwiGLUDown declares write_scale_rows=False unconditionally and unifies Stream-K scratch sizing."""
    from b12x.gemm.blockscaled import MXFP8LinearWeight
    from b12x.quantization import mxfp8
    from ignition.preparation.scratch import ScratchArena

    rows, width, out_features = 32, 128, 64
    values = torch.zeros((out_features, width), dtype=torch.float8_e4m3fn)
    scale_rows = torch.full((1, out_features, width // 32), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu)
    scale_mma = (
        torch.full((1, 1, 1, 32, 4, 4), 127, dtype=torch.uint8)
        .view(torch.float8_e8m0fnu)
        .permute(3, 4, 1, 5, 2, 0)
    )
    weight = MXFP8LinearWeight(
        weight=mxfp8.MXFP8Rows(values=values, scale_rows=scale_rows, scale_mma=scale_mma),
        out_features=out_features,
        in_features=width,
        padded_in_features=width,
    )

    captured_queries: list[object] = []
    captured_requests: list[dict[str, object]] = []

    class _FakePlan:
        def __init__(self, query, scratch_bytes):
            self.query = query
            self._scratch_bytes = scratch_bytes
            self._prepared = None

        def request(self, **kw):
            captured_requests.append(kw)
            return SimpleNamespace()

        def memory_requirements(self):
            return SimpleNamespace(scratch_nbytes=self._scratch_bytes)

    monkeypatch.setattr(
        dense_epilogues.blockscaled,
        "plan_swiglu_down",
        lambda q, *, device, scratch_bytes: captured_queries.append(q) or _FakePlan(q, scratch_bytes),
    )
    monkeypatch.setattr(dense_epilogues, "declare", lambda _s, _r: None)
    monkeypatch.setattr(dense_epilogues, "register_finalizer", lambda *_a, **_kw: None)
    monkeypatch.setattr(dense_epilogues.blockscaled, "swiglu_down_streamk_bytes", lambda *_a, **_kw: 21, raising=False)
    monkeypatch.setattr(dense_epilogues, "supports_dense_residual_epilogue", lambda: True)

    fused = dense_epilogues.PreparedFusedSwiGLUDown(
        torch.zeros((rows, 2 * width), dtype=torch.bfloat16),
        weight,
        torch.zeros((rows, out_features), dtype=torch.bfloat16),
        session=object(),
        name="sk.write_scale_rows_contract",
        workspace=ScratchArena(torch.device("cpu"), overlap=False),
    )
    assert captured_queries[-1].write_scale_rows is False
    assert fused.encoded_layout[1] == ((1, 1), torch.uint8)

    # Unified scratch_layout matches expert_overlap._fused_swiglu_down_scratch_layout.
    fused.plan._prepared = SimpleNamespace(state=SimpleNamespace(uses_128x256=True))
    assert fused.scratch_layout() == (fused._bases_nbytes, 24)
    assert expert_overlap._fused_swiglu_down_scratch_layout(fused) == fused.scratch_layout()

    # _benchmark_call includes residual when supports_residual=True for both non-Stream-K and Stream-K states.
    bench_fn = captured_requests[-1]["benchmark_call"]
    seen_calls: list[dict[str, object]] = []

    class _RecordingState:
        def __init__(self, uses_128x256: bool):
            self.uses_128x256 = uses_128x256

        def run(self, *_args, **kw):
            seen_calls.append(kw)

    call_dp = bench_fn(_RecordingState(False))
    call_dp.run()
    assert "residual" in seen_calls[-1]
    assert "streamk_workspace" not in seen_calls[-1]
    assert any(o is seen_calls[-1]["residual"] for o in call_dp.owners)

    call_sk = bench_fn(_RecordingState(True))
    call_sk.run()
    assert "residual" in seen_calls[-1]
    assert "streamk_workspace" in seen_calls[-1]
    assert any(o is seen_calls[-1]["residual"] for o in call_sk.owners)
    assert seen_calls[-1]["streamk_workspace"].dtype == torch.float32

    # When supports_residual=False, _benchmark_call omits residual.
    monkeypatch.setattr(dense_epilogues, "supports_dense_residual_epilogue", lambda: False)
    dense_epilogues.PreparedFusedSwiGLUDown(
        torch.zeros((rows, 2 * width), dtype=torch.bfloat16),
        weight,
        torch.zeros((rows, out_features), dtype=torch.bfloat16),
        session=object(),
        name="sk.no_residual",
        workspace=ScratchArena(torch.device("cpu"), overlap=False),
    )
    bench_no_res = captured_requests[-1]["benchmark_call"](_RecordingState(True))
    bench_no_res.run()
    assert "residual" not in seen_calls[-1]
    assert "streamk_workspace" in seen_calls[-1]


def test_collectives_has_live_rows_fails_fast_and_validates_metadata(monkeypatch):
    """has_live_rows=True fails fast without b12x support; dynamic calls validate static live_rows metadata."""
    from b12x.comm import pcie
    from hyperflare_recipes.components import collectives

    class _LegacyOneshotRuntime:
        world_size = 2
        algorithm = "oneshot"
        single_channel = True
        exchange_group = object()

        def for_stream(self):
            return SimpleNamespace(eager_buffer_bytes=1 << 20)

        def plan(self, source, out=None, has_addend=False):
            raise AssertionError("should fail fast before runtime.plan is called")

    monkeypatch.setattr(pcie, "channel_has_eager_ptrs", lambda _ch: True)
    src = torch.zeros((4, 8), dtype=torch.bfloat16)
    out = torch.zeros((4, 8), dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match=r"has_live_rows=True requires b12x PCIe oneshot"):
        collectives.PreparedAllReduce(
            src,
            out,
            runtime=_LegacyOneshotRuntime(),
            session=None,
            coordinator=None,
            name="ar.fail_fast",
            has_live_rows=True,
        )

    # Static trace-time metadata validation on PreparedAllReduce.__call__ (no GPU-CPU sync).
    ar = collectives.PreparedAllReduce.__new__(collectives.PreparedAllReduce)
    ar.single = False
    ar.dynamic_live_rows = True
    ar.fused_addend = False
    ar.output = out
    ar.handle = 1

    with pytest.raises(ValueError, match="requires live_rows"):
        ar(src, live_rows=None)
    with pytest.raises(ValueError, match="1-element int32 tensor"):
        ar(src, live_rows=2)
    with pytest.raises(ValueError, match="1-element int32 tensor"):
        ar(src, live_rows=torch.tensor([2], dtype=torch.int64))
    with pytest.raises(ValueError, match="1-element int32 tensor"):
        ar(src, live_rows=torch.tensor([2, 3], dtype=torch.int32))
    with pytest.raises(ValueError, match="1-element int32 tensor"):
        ar(src, live_rows=torch.empty((1,), dtype=torch.int32, device="meta"))

    called: list[int] = []
    monkeypatch.setattr(collectives, "_all_reduce_live_rows", lambda *_a: called.append(1))
    ar(src, live_rows=torch.tensor([2], dtype=torch.int32))
    assert called == [1]

    # PreparedChunkedAllReduce also rejects malformed live_rows before launching any chunk.
    launched: list[int] = []
    chunked = collectives.PreparedChunkedAllReduce.__new__(collectives.PreparedChunkedAllReduce)
    chunked.bounds = [(0, 4)]
    chunked.parts = [
        SimpleNamespace(dynamic_live_rows=True, __call__=lambda *_a, **_kw: launched.append(0))
    ]
    chunked.output = out
    with pytest.raises(ValueError, match="1-element int32 tensor"):
        chunked(src, live_rows=torch.tensor([2], dtype=torch.int64))
    assert launched == []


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


# ---------------------------------------------------------------------------
# Round-5 fixes: PreparedMLANormQuant pickling, vocabulary_sampling fence
# constexpr (no TRITON_INTERPRET env switch), expert_overlap encoded_bases
# validation, and collectives create_dma_all_reduce_runtime cleanup
# ---------------------------------------------------------------------------


def test_mla_norm_quant_picklable_and_weakref_table_cleanup(monkeypatch):
    """PreparedMLANormQuant stores split-K write_scale_rows out-of-band so pickle round-trips cleanly."""
    import gc
    import pickle

    op = mla_norm_quant.PreparedMLANormQuant.__new__(mla_norm_quant.PreparedMLANormQuant)
    op.device = torch.device("cpu")
    op.plan = None
    op.write_scale_rows = True
    op.weights = (torch.ones(1280, dtype=torch.bfloat16), torch.ones(512, dtype=torch.bfloat16))
    op.query = None
    op.kv = None
    op.encoded_bases = None
    op.encoded = None
    op.kv_rope_dim = 0
    op.fuse_kv_rope = False
    op.split_angles = False
    op.write_qbf = True

    class _DummyProj:
        def __init__(self):
            self.plan = None

    proj = _DummyProj()
    getattr(mla_norm_quant.mla_norm_mxfp8, "prepare_reduce_norm", None)
    monkeypatch.setattr(mla_norm_quant, "supports_reduce_norm", lambda: True)
    monkeypatch.setattr("b12x.preparation.types.require_prepared", lambda p, *_a: p)
    monkeypatch.setattr(
        mla_norm_quant.mla_norm_mxfp8,
        "prepare_reduce_norm",
        lambda *_a, **_kw: True,
        raising=False,
    )

    assert op.prepare_split_k_projection(proj, write_scale_rows=False) is True
    assert not any(isinstance(v, weakref.WeakKeyDictionary) for v in op.__dict__.values())
    assert mla_norm_quant._get_split_k_write_scale_rows(op, proj, True) is False

    # Instance must pickle and unpickle cleanly (required by torch._dynamo.package ForwardCache guards_state).
    restored = pickle.loads(pickle.dumps(op))
    assert isinstance(restored, mla_norm_quant.PreparedMLANormQuant)
    assert restored.write_scale_rows is True
    assert mla_norm_quant._get_split_k_write_scale_rows(restored, proj, True) is True

    # Dropping projection and owner cleans up weakref entries automatically.
    del proj
    gc.collect()
    assert op in mla_norm_quant._SPLIT_K_WRITE_SCALE_ROWS
    assert len(mla_norm_quant._SPLIT_K_WRITE_SCALE_ROWS[op]) == 0
    del op
    gc.collect()
    assert restored not in mla_norm_quant._SPLIT_K_WRITE_SCALE_ROWS


def test_vocabulary_sampling_no_env_switch_and_explicit_fence_constexpr():
    """vocabulary_sampling exposes no TRITON_INTERPRET env switch and defaults EMIT_GPU_FENCE=True."""
    import inspect

    assert not hasattr(vocabulary_sampling, "_TRITON_INTERPRET")
    assert "os" not in vocabulary_sampling.__dict__

    for fn in (
        vocabulary_sampling._gpu_release_fence,
        vocabulary_sampling._gpu_acquire_fence,
        vocabulary_sampling._score_tiles,
        vocabulary_sampling._score_tiles_markov_batched,
        vocabulary_sampling._score_tiles_markov_batched_t,
    ):
        sig = inspect.signature(fn.fn)
        assert "EMIT_GPU_FENCE" in sig.parameters
        assert sig.parameters["EMIT_GPU_FENCE"].default is True


def test_expert_overlap_start_validates_encoded_bases_and_bound_mode(monkeypatch):
    """ConcurrentSharedExpert.start validates encoded_bases length in functional mode and rejects it in bound mode."""
    source = torch.zeros((4, 8), dtype=torch.bfloat16)

    # Bound mode must reject non-None encoded_bases.
    bound = expert_overlap.ConcurrentSharedExpert.__new__(expert_overlap.ConcurrentSharedExpert)
    bound.outputs = [torch.zeros((4, 16)), torch.zeros((4, 8)), torch.zeros((4, 8))]
    with pytest.raises(ValueError, match="only supported in functional mode"):
        bound.start(source, encoded_bases=(torch.zeros(1), torch.zeros(1), torch.zeros(1)))

    # Functional mode must reject encoded_bases with fewer than 3 tensors before invoking custom ops.
    func = expert_overlap.ConcurrentSharedExpert.__new__(expert_overlap.ConcurrentSharedExpert)
    func.outputs = None
    func.output_layouts = (
        ((4, 16), (16, 1), torch.bfloat16),
        ((4, 8), (8, 1), torch.bfloat16),
        ((4, 8), (8, 1), torch.bfloat16),
    )
    func.workspace_nbytes = 16
    func.encoded_layouts = ()
    func.fused_down_layout = None
    for bad in ((), (torch.zeros(1),), (torch.zeros(1), torch.zeros(1))):
        with pytest.raises(ValueError, match="values, scale_rows, scale_mma"):
            func.start(source, encoded_bases=bad)


def test_create_dma_all_reduce_runtime_has_no_unused_all_reduce_capable_kwarg():
    """create_dma_all_reduce_runtime no longer carries a fail-open unused all_reduce_capable parameter."""
    import inspect
    from hyperflare_recipes.components import collectives

    sig = inspect.signature(collectives.create_dma_all_reduce_runtime)
    assert "all_reduce_capable" not in sig.parameters


def test_mxfp4_indexer_persistent_merge_state_opt_in_fail_fast_and_session_lifetime(monkeypatch):
    """persistent_merge_state is opt-in, fails fast without b12x support, and scopes non-CoreStorage state to session."""
    import gc

    rows, blocks = 8, 16
    query = torch.zeros((rows, 32, 128), dtype=torch.bfloat16)
    weights = torch.ones((rows, 32), dtype=torch.float32)
    cache = torch.zeros((blocks, 64 * 68), dtype=torch.uint8)
    pages = torch.zeros((rows, blocks), dtype=torch.int32)
    lengths = torch.full((rows,), 640, dtype=torch.int32)
    active = torch.tensor([640], dtype=torch.int32)
    output = torch.empty((rows, 512), dtype=torch.int32)

    declared_caps: list[dict] = []
    declared_invocations: list[dict] = []

    monkeypatch.setattr(mxfp4_indexer, "declare", lambda *_a, **_kw: None)
    monkeypatch.setattr(mxfp4_indexer, "register_finalizer", lambda *_a, **_kw: None)
    def _fake_caps(**kw):
        declared_caps.append(kw)
        return SimpleNamespace(**kw)

    _fake_caps.__dataclass_fields__ = {"persistent_merge_state": object()}
    monkeypatch.setattr(mxfp4_indexer.dsa, "Caps", _fake_caps)
    monkeypatch.setattr(
        mxfp4_indexer.dsa,
        "invocation_from_tensors",
        lambda _caps, **kw: declared_invocations.append(kw) or SimpleNamespace(operands=kw),
    )
    monkeypatch.setattr(
        mxfp4_indexer.dsa,
        "plan",
        lambda _caps, invocation=None: SimpleNamespace(request=lambda **kw: kw, handle=1),
    )

    def _bind_with_pms(plan, *, scratch, persistent_merge_state=None):
        return None

    def _bind_without_pms(plan, *, scratch):
        return None

    # Default persistent_merge_state_max_rows == 0 leaves persistent merge state off even when b12x supports it.
    monkeypatch.setattr(mxfp4_indexer.dsa, "bind", _bind_with_pms)
    idx_default = mxfp4_indexer.PreparedMXFP4Indexer(
        query, weights, cache, pages, lengths, active, output,
        page_size=64, session=SimpleNamespace(), name="idx.default", workspace=SimpleNamespace(), mode="decode",
    )
    assert idx_default._declared_persistent_merge_state is False
    assert "persistent_merge_state" not in declared_invocations[-1]

    # Explicit opt-in enables declaration when rows <= max_rows and b12x supports persistent_merge_state.
    idx_opt_in = mxfp4_indexer.PreparedMXFP4Indexer(
        query, weights, cache, pages, lengths, active, output,
        page_size=64, session=SimpleNamespace(), name="idx.opt_in", workspace=SimpleNamespace(), mode="decode",
        persistent_merge_state_max_rows=16,
    )
    assert idx_opt_in._declared_persistent_merge_state is True
    assert "persistent_merge_state" in declared_invocations[-1]

    # Invalid negative or boolean thresholds raise ValueError.
    for bad_max_rows in (-1, True, False):
        with pytest.raises(ValueError, match="non-negative integer"):
            mxfp4_indexer.PreparedMXFP4Indexer(
                query, weights, cache, pages, lengths, active, output,
                page_size=64, session=SimpleNamespace(), name="idx.bad", workspace=SimpleNamespace(), mode="decode",
                persistent_merge_state_max_rows=bad_max_rows,
            )

    # Explicit persistent_merge_state_max_rows > 0 fails fast when b12x lacks persistent_merge_state support.
    monkeypatch.setattr(mxfp4_indexer.dsa, "bind", _bind_without_pms)
    with pytest.raises(RuntimeError, match="persistent_merge_state support"):
        mxfp4_indexer.PreparedMXFP4Indexer(
            query, weights, cache, pages, lengths, active, output,
            page_size=64, session=SimpleNamespace(), name="idx.unsupported", workspace=SimpleNamespace(), mode="decode",
            persistent_merge_state_max_rows=16,
        )

    # Outside CoreStorage, shared_dsa_merge_state requires a weakrefable session and releases state on session GC.
    with pytest.raises(RuntimeError, match="active CoreStorage or preparation session"):
        mxfp4_indexer.shared_dsa_merge_state("cpu", min_elements=32, session=None)
    with pytest.raises(RuntimeError, match="weakrefable preparation session"):
        mxfp4_indexer.shared_dsa_merge_state("cpu", min_elements=32, session=object())

    class _FakeSession:
        pass

    sess = _FakeSession()
    buf_small = mxfp4_indexer.shared_dsa_merge_state("cpu", min_elements=32, session=sess)
    buf_reused = mxfp4_indexer.shared_dsa_merge_state("cpu", min_elements=16, session=sess)
    assert buf_reused is buf_small and buf_small.shape == (32,)
    buf_grown = mxfp4_indexer.shared_dsa_merge_state("cpu", min_elements=64, session=sess)
    assert buf_grown.shape == (64,)
    assert sess in mxfp4_indexer._SESSION_DSA_MERGE_STATE
    del buf_small, buf_reused, buf_grown, sess
    gc.collect()
    assert len(mxfp4_indexer._SESSION_DSA_MERGE_STATE) == 0


def test_chunked_allreduce_dma_rejects_explicit_zero_undersized_and_rejected_row(monkeypatch):
    """PreparedChunkedAllReduce honors explicit all_reduce_max_bytes == 0 and guards step < 1 / should_allreduce."""
    from b12x.comm import pcie
    from hyperflare_recipes.components import collectives

    class _FakeDmaRuntime(pcie.DmaAllReduce):
        def __init__(self, *, max_bytes: int, all_reduce_max_bytes, accept_max_rows: int = 8):
            self.max_bytes = max_bytes
            if all_reduce_max_bytes is not _UNSET:
                self.all_reduce_max_bytes = all_reduce_max_bytes
            self._accept_max_rows = accept_max_rows

        def should_allreduce(self, tensor):
            return int(tensor.shape[0]) <= self._accept_max_rows

    _UNSET = object()
    # 4 rows x 8 bf16 = 16 bytes per row (64 bytes total).
    source = torch.zeros((4, 8), dtype=torch.bfloat16)
    output = torch.zeros((4, 8), dtype=torch.bfloat16)

    # Explicit all_reduce_max_bytes == 0 must not fall back to runtime.max_bytes.
    rt_zero = _FakeDmaRuntime(max_bytes=1024, all_reduce_max_bytes=0)
    with pytest.raises(ValueError, match="does not support all_reduce"):
        collectives.PreparedChunkedAllReduce(
            source, output, runtime=rt_zero, session=None, coordinator=None, name="ar.zero"
        )

    # 0 < all_reduce_max_bytes < row_bytes (8 < 16) must raise ValueError instead of crashing in range(..., 0).
    rt_undersized = _FakeDmaRuntime(max_bytes=1024, all_reduce_max_bytes=8)
    with pytest.raises(ValueError, match="exceeds DmaAllReduce all_reduce capacity"):
        collectives.PreparedChunkedAllReduce(
            source, output, runtime=rt_undersized, session=None, coordinator=None, name="ar.undersized"
        )

    # Even when step >= 1 by byte budget, should_allreduce(source[:1]) == False must raise ValueError.
    rt_reject_row = _FakeDmaRuntime(max_bytes=1024, all_reduce_max_bytes=64, accept_max_rows=0)
    with pytest.raises(ValueError, match="rejected even a single reduction row"):
        collectives.PreparedChunkedAllReduce(
            source, output, runtime=rt_reject_row, session=None, coordinator=None, name="ar.reject_row"
        )

    # Missing all_reduce_max_bytes (None) falls back to runtime.max_bytes and chunks properly.
    created_slices: list[int] = []

    class _StubPart:
        fused_addend = False
        dynamic_live_rows = False

        def __init__(self, src, _dst, **_kw):
            created_slices.append(int(src.shape[0]))

    monkeypatch.setattr(collectives, "PreparedAllReduce", _StubPart)
    rt_none = _FakeDmaRuntime(max_bytes=32, all_reduce_max_bytes=None, accept_max_rows=2)
    chunked = collectives.PreparedChunkedAllReduce(
        source, output, runtime=rt_none, session=None, coordinator=None, name="ar.none"
    )
    assert chunked.bounds == [(0, 2), (2, 4)]
    assert created_slices == [2, 2]

    created_slices.clear()
    rt_unset = _FakeDmaRuntime(max_bytes=32, all_reduce_max_bytes=_UNSET, accept_max_rows=1)
    chunked_unset = collectives.PreparedChunkedAllReduce(
        source, output, runtime=rt_unset, session=None, coordinator=None, name="ar.unset"
    )
    assert chunked_unset.bounds == [(0, 1), (1, 2), (2, 3), (3, 4)]
    assert created_slices == [1, 1, 1, 1]


def test_mhc_in_place_post_pre_fails_fast_when_b12x_support_absent(monkeypatch):
    monkeypatch.setattr(mhc, "supports_inplace_post_pre", lambda: False)
    rows, hidden = 128, 64
    branch = torch.zeros((rows, hidden), dtype=torch.bfloat16)
    residual = torch.zeros((rows, 4, hidden), dtype=torch.bfloat16)
    post = torch.zeros((rows, 4), dtype=torch.float32)
    comb = torch.zeros((rows, 4, 4), dtype=torch.float32)
    weights = mhc.MHCWeights(
        fn=torch.zeros((24, 4 * hidden), dtype=torch.float32),
        scale=torch.zeros((3,), dtype=torch.float32),
        base=torch.zeros((24,), dtype=torch.float32),
        norm=torch.ones((hidden,), dtype=torch.bfloat16),
    )
    scratch = SimpleNamespace()
    with pytest.raises(RuntimeError, match="in_place_post_pre=True requires b12x"):
        mhc.PreparedMHC(
            (branch, residual, post, comb),
            weights,
            scratch,
            session=None,
            name="mhc.failfast",
            workspace=None,
            rms_eps=1e-6,
            hc_eps=1e-6,
            sinkhorn_iters=20,
            norm_eps=1e-6,
            in_place_post_pre=True,
        )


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

