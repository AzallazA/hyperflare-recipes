# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU unit tests for DeepSeek V4.1 prefill overlap, 18K ladder, and row-split helpers."""

from __future__ import annotations

from dataclasses import replace
import os
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components import dense_epilogues, index_row_split, mxfp4_indexer
from hyperflare_recipes.recipes.deepseek41 import attention as ds41_attention
from hyperflare_recipes.recipes.deepseek41 import bootstrap as ds41_bootstrap
from hyperflare_recipes.recipes.deepseek41 import staged as ds41_staged
from hyperflare_recipes.recipes.deepseek41.recipe import DeepSeek41Parameters
from hyperflare_recipes.recipes.deepseek41.tp3_policy import (
    DeepSeek41TP3Policy,
    PrefillSchedulePolicy,
    default_tp3_prefill_ladder,
    default_tp3_skip_suffix,
    parse_row_shard_weights,
)


def test_18k_prefill_ladder_and_terminal_prefill_skip_suffix():
    ladder = default_tp3_prefill_ladder(18432)
    assert ladder == (64, 128, 256, 768, 1536, 3072, 4608, 8448, 12288, 18432)
    assert ladder[-1] == 18432
    assert list(ladder) == sorted(ladder)
    assert all(bucket % 64 == 0 for bucket in ladder)

    assert default_tp3_skip_suffix(18432) == (18432,)
    assert default_tp3_skip_suffix(15360) == (15360,)
    assert default_tp3_skip_suffix(7680) == (3072, 4608, 7680)


def test_tp3_resident_18k_prefill_overlap_policy_defaults():
    pol = DeepSeek41TP3Policy.resolve(
        world_size=3,
        prefill_chunk_size=18432,
        row_shard_prefill=True,
        row_shard_attention=True,
        packed_prefill=True,
        vocabulary_parallel_sampling=True,
    )
    m = pol.memory
    p = pol.prefill

    assert m.host_embed_max_ctas == 256
    assert m.host_embed_overlap_max_ctas == 64

    assert p.prefill_skip_suffix == (18432,)
    assert p.staged_row_shard_max_tokens == 0
    assert p.precompact_wob_mode == "off"
    assert p.unpack_evict_first is True
    assert p.moe_reserve_sms == 6
    assert p.hide_wob_max_h == 7680
    assert p.row_shard_attn_min_tokens == 6144
    assert p.index_row_split == (18432,)
    assert p.index_row_split_min_context == 258048
    assert not hasattr(p, "index_row_split_variants")
    assert index_row_split.base_max_kv_len(p.index_row_split_min_context, 18432) == 276479
    assert p.decollide_l0_h2d is True
    assert p.l0_decouple_qb is True
    assert p.l0_decouple_h2d_wob is True
    assert p.comp_early_kva_overlap is True
    assert p.boundary_fifo_pack is True
    assert p.l19_epilogue_overlap is True
    assert p.decollide_wob_unpack is True
    assert p.fix_l13_engram0_hide is True
    assert p.pace_engram_cr_mlp1 == 2
    assert p.defer_engram_qb_woa is True
    assert p.l0_early_woa is False

    # Capability-gated features remain booleans and stay consistent with fingerprint fields.
    assert isinstance(p.direct_dst_wg, bool)
    assert isinstance(p.direct_dst_ffn_ag, bool)
    assert isinstance(p.strided_compressor_gemm, bool)
    assert isinstance(p.fused_swiglu_up_quant, bool)
    assert isinstance(p.shdn_dp_tactics, bool)
    assert pol.target_weight_fingerprint_fields().get("strided_compressor_gemm", False) is p.strided_compressor_gemm
    pol_no_strided = replace(pol, prefill=replace(p, strided_compressor_gemm=False))
    pol_strided = replace(pol, prefill=replace(p, strided_compressor_gemm=True))
    assert "strided_compressor_gemm" not in pol_no_strided.target_weight_fingerprint_fields()
    assert pol_strided.target_weight_fingerprint_fields()["strided_compressor_gemm"] is True
    assert pol_no_strided.target_weight_layout_fingerprint() != pol_strided.target_weight_layout_fingerprint()


def test_prefill_policy_validation_rejects_invalid_values():
    with pytest.raises(ValueError, match="precompact_wob_mode"):
        PrefillSchedulePolicy(precompact_wob_mode="bogus")
    with pytest.raises(ValueError, match="moe_reserve_sms"):
        PrefillSchedulePolicy(moe_reserve_sms=-1)
    with pytest.raises(ValueError, match="row_shard_attn_min_tokens"):
        PrefillSchedulePolicy(row_shard_attn_min_tokens=-64)
    with pytest.raises(ValueError, match="index_row_split_min_context"):
        PrefillSchedulePolicy(index_row_split_min_context=0)


def test_row_shard_weights_parsing_and_parameters_validation():
    assert parse_row_shard_weights(None, world_size=3) is None
    assert parse_row_shard_weights("uniform", world_size=3) is None
    assert parse_row_shard_weights("34,34,34", world_size=3) is None
    assert parse_row_shard_weights("tp3_thermal_mild", world_size=3) == (34, 34, 32)
    assert parse_row_shard_weights("tp3_thermal_strong", world_size=3) == (35, 34, 31)
    assert parse_row_shard_weights("5,4,4", world_size=3) == (5, 4, 4)

    with pytest.raises(ValueError):
        parse_row_shard_weights("invalid_preset", world_size=3)
    with pytest.raises(ValueError):
        parse_row_shard_weights("34,34", world_size=3)
    with pytest.raises(ValueError):
        parse_row_shard_weights((34, 0, 32), world_size=3)

    pol = DeepSeek41TP3Policy.resolve(
        world_size=3,
        prefill_chunk_size=18432,
        row_shard_prefill=True,
        row_shard_attention=True,
    )
    updated = pol.with_row_shard_weights("tp3_thermal_mild")
    assert updated.prefill.row_shard_weights == (34, 34, 32)

    params = DeepSeek41Parameters(
        prefill_chunk=18432,
        row_shard_prefill=True,
        row_shard_attention=True,
        row_shard_weights="tp3_thermal_mild",
    )
    from ignition.parameters import ParameterContext

    sm120 = SimpleNamespace(capability=(12, 0), total_bytes=96 << 30, integrated=False)
    ctx = ParameterContext(world_size=3, gpus=(sm120,) * 3)
    resolved = params.resolve_policy(ctx)
    assert resolved.prefill.row_shard_weights == (34, 34, 32)


def test_index_row_split_context_variants_and_capacities():
    assert not hasattr(index_row_split, "PreparedIndexExchange")
    assert not hasattr(index_row_split, "exchange_rows")
    assert not hasattr(index_row_split, "split_capacities")
    assert not hasattr(index_row_split, "parse_context_variant")

    vname = index_row_split.context_variant_name("prefill18432", 258048)
    assert vname == "prefill18432-split-ctx258048"
    with pytest.raises(ValueError, match="no context variant"):
        index_row_split.context_variant_name(vname, 258048)
    with pytest.raises(ValueError, match="no context variant"):
        index_row_split.context_variant_name("prefill18432", 0)
    assert index_row_split.base_max_kv_len(258048, 18432) == 276479
    with pytest.raises(ValueError, match="must be positive"):
        index_row_split.base_max_kv_len(0, 18432)

    pol = SimpleNamespace(
        prefill=SimpleNamespace(
            index_row_split=(18432,),
            index_row_split_min_context=258048,
        )
    )
    assert index_row_split.split_variants(pol, mode="prefill", capacity=6144, scoring=None, world=3) == (None,)
    assert index_row_split.split_variants(pol, mode="prefill", capacity=18432, scoring=None, world=3) == (False, True)
    # terminal_prefill graphs emit (None,) so decoder does not cap max_kv_len on terminal graphs.
    assert (
        index_row_split.split_variants(
            pol, mode="prefill", capacity=18432, scoring=None, world=3, graph="terminal_prefill"
        )
        == (None,)
    )
    assert index_row_split.split_variants(pol, mode="decode", capacity=18432, scoring=None, world=3) == (None,)

    # Confirm b12x DEEP_CTX_QT11_C2_MIN_KV_LEN boundary semantics: base prefill18432
    # max_kv_len = 258048 + 18432 - 1 = 276479 stays strictly below 276480 while the
    # unbounded -split-ctx258048 variant (max_kv_len=0) uses full static width >= 276480.
    from b12x.attention.dsa_indexer._mxfp4_tuning import (
        DEEP_CTX_QT11_C2_MIN_KV_LEN,
        query_tuning_width,
    )

    assert DEEP_CTX_QT11_C2_MIN_KV_LEN == 276480
    base_cap = index_row_split.base_max_kv_len(258048, 18432)
    assert base_cap == DEEP_CTX_QT11_C2_MIN_KV_LEN - 1
    q_base = SimpleNamespace(max_candidates=0, max_page_table_width=8192, page_size=128, max_kv_len=base_cap)
    q_deep = SimpleNamespace(max_candidates=0, max_page_table_width=8192, page_size=128, max_kv_len=0)
    assert query_tuning_width(q_base) == 276479 < DEEP_CTX_QT11_C2_MIN_KV_LEN
    assert query_tuning_width(q_deep) == 1048576 >= DEEP_CTX_QT11_C2_MIN_KV_LEN


def test_vocabulary_channels_stays_trimmed_without_unwired_index_exchange():
    pol = DeepSeek41TP3Policy.resolve(
        world_size=3,
        prefill_chunk_size=18432,
        row_shard_prefill=True,
        row_shard_attention=True,
        packed_prefill=True,
        vocabulary_parallel_sampling=True,
    )
    cfg_rsa = SimpleNamespace(
        policy=pol,
        vocabulary_parallel_sampling=True,
        batch_capacities=(1, 8, 64),
        prefill_capacities=(64, 6144, 18432),
        prefill_chunk_size=18432,
        row_shard_attention=True,
        row_shard_prefill=True,
        devices=(0, 1, 2),
        dspark=True,
        is_dfly2=False,
    )
    rows_rsa, gather_draft = ds41_bootstrap.vocabulary_channels(cfg_rsa, 64)
    assert rows_rsa == 1
    assert gather_draft is False

    # Even with row_shard_attention OFF, vocabulary_channels must not reserve PeerStorage
    # for an unwired index exchange.
    cfg_no_rsa = SimpleNamespace(**{**cfg_rsa.__dict__, "row_shard_attention": False})
    rows_no_rsa, _ = ds41_bootstrap.vocabulary_channels(cfg_no_rsa, 64)
    assert rows_no_rsa == 1


def test_mxfp4_indexer_max_kv_len_guard_and_compressor_strided_vg_capability():
    assert isinstance(mxfp4_indexer._dsa_caps_supports_max_kv_len(), bool)
    assert isinstance(ds41_attention._ratio2_supports_strided_vg(), bool)
    assert dense_epilogues.FUSED_SWIGLU_UP_QUANT_COMPONENT == "hyperflare.dense_epilogues.fused_swiglu_up_quant"
    assert dense_epilogues.FUSED_SWIGLU_DOWN_DP_COMPONENT == "hyperflare.dense_epilogues.fused_swiglu_down_dp"


def test_staged_signatures_reflect_prefill_overlap_knobs():
    wg_off = SimpleNamespace(
        _direct_dst_wg_enabled=False,
        policy=SimpleNamespace(direct_dst_wg=False, precompact_wob_mode="off", unpack_evict_first=False),
        _precompact_wob_layers=(),
        _wob_hiprio_compact=False,
        _unpack_evict_first=False,
    )
    wg_on = SimpleNamespace(
        _direct_dst_wg_enabled=True,
        policy=SimpleNamespace(direct_dst_wg=True, precompact_wob_mode="l0", unpack_evict_first=True),
        _precompact_wob_layers=(0,),
        _wob_hiprio_compact=True,
        _unpack_evict_first=True,
    )
    assert ds41_staged._wg_sig(None) == ("none",)
    assert ds41_staged._wg_sig(wg_off) != ds41_staged._wg_sig(wg_on)

    attn_base = SimpleNamespace(
        global_kv=SimpleNamespace(compressor=SimpleNamespace(ratio=2, deferred=False, skip_deferred_commit=False, fuse_vg=False, strided_vg=False))
    )
    attn_strided = SimpleNamespace(
        global_kv=SimpleNamespace(compressor=SimpleNamespace(ratio=2, deferred=False, skip_deferred_commit=False, fuse_vg=True, strided_vg=True))
    )
    assert ds41_staged._attention_sig(attn_base) != ds41_staged._attention_sig(attn_strided)

    shared_stream = object()
    base_layer = SimpleNamespace(
        shared=SimpleNamespace(
            supports_residual=True,
            up_projection=SimpleNamespace(is_fused_swiglu_up_quant=False),
            down_projection=SimpleNamespace(is_fused_swiglu_down=False, use_dp_contract=False),
        ),
        concurrent_shared=SimpleNamespace(stream=shared_stream, down_stream=shared_stream),
        ffn_direct_dst_ag=False,
        decollide_wob_unpack=False,
        deep_ctx_dsa_variant=False,
        dsa_max_kv_len=0,
    )
    sig_base = ds41_staged._layer_structural_signature(base_layer, in_mode="rs_two", out_mode="rs_two")
    sig_deferred_qb = ds41_staged._layer_structural_signature(
        base_layer, in_mode="rs_two", out_mode="rs_two", wg_cur_qb_deferred=True
    )
    assert sig_base != sig_deferred_qb

    distinct_down_layer = SimpleNamespace(
        **{
            **base_layer.__dict__,
            "concurrent_shared": SimpleNamespace(stream=shared_stream, down_stream=object()),
        }
    )
    assert ds41_staged._layer_structural_signature(distinct_down_layer, in_mode="rs_two", out_mode="rs_two") != sig_base

    tuned_layer = SimpleNamespace(
        shared=SimpleNamespace(
            supports_residual=True,
            up_projection=SimpleNamespace(is_fused_swiglu_up_quant=True),
            down_projection=SimpleNamespace(is_fused_swiglu_down=True, use_dp_contract=True),
        ),
        concurrent_shared=SimpleNamespace(stream=shared_stream, down_stream=object()),
        ffn_direct_dst_ag=True,
        decollide_wob_unpack=True,
        deep_ctx_dsa_variant=True,
        dsa_max_kv_len=276479,
    )
    assert ds41_staged._layer_structural_signature(tuned_layer, in_mode="rs_two", out_mode="rs_two") != sig_base

    # _rs_early_woa_mode suppresses early wo_a when defer_engram_qb_woa and next_is_engram are set.
    fake_wg = SimpleNamespace(
        replicated_wob=(),
        policy=SimpleNamespace(phased_wg_l1_19=True),
        start_qb=object(),
        start_wo=object(),
        start_wo_a_only=object(),
    )
    layer_defer = SimpleNamespace(
        phased_wg_l1_19=True,
        early_woa_ffnb=True,
        defer_engram_qb_woa=True,
        next_is_engram=True,
    )
    dec_defer = SimpleNamespace(
        weight_gather=fake_wg,
        layers=[layer_defer, SimpleNamespace()],
        ffn_engram_overlaps={},
        ffn_proj_weight_overlaps={},
        ffn_engram_blk0_prefetches={},
    )
    assert ds41_staged._rs_early_woa_mode(dec_defer, 0, 1) == "none"

    # Non-TP3 world sizes (both TP4 and TP8) preserve existing defaults without TP3-specific prefill flips.
    for world in (4, 8):
        pol_non_tp3 = DeepSeek41TP3Policy.resolve(
            world_size=world,
            prefill_chunk_size=4096,
            row_shard_prefill=True,
            row_shard_attention=True,
        )
        assert pol_non_tp3.prefill.prefill_skip_suffix is None
        assert pol_non_tp3.prefill.defer_engram_qb_woa is False
        assert pol_non_tp3.prefill.decollide_wob_unpack is False
        assert pol_non_tp3.prefill.strided_compressor_gemm is False
        assert pol_non_tp3.prefill.fused_swiglu_up_quant is False
        assert pol_non_tp3.prefill.shdn_dp_tactics is False
    pol_tp8 = DeepSeek41TP3Policy.resolve(world_size=8, prefill_chunk_size=4096)
    assert replace(pol_tp8, prefill=replace(pol_tp8.prefill, strided_compressor_gemm=True)).has_non_legacy_target_weight_layout() is True


def _storage_byte_range(t: torch.Tensor) -> tuple[int, int, int]:
    storage_id = t.untyped_storage().data_ptr()
    start = t.storage_offset() * t.element_size()
    return storage_id, start, start + t.numel() * t.element_size()


def _assert_disjoint_from_bases(ws: torch.Tensor, bases: tuple[torch.Tensor, ...]) -> None:
    ws_sid, ws_lo, ws_hi = _storage_byte_range(ws)
    assert ws_hi - ws_lo >= 16
    for base in bases:
        b_sid, b_lo, b_hi = _storage_byte_range(base)
        if b_sid == ws_sid:
            assert ws_hi <= b_lo or b_hi <= ws_lo, (
                f"workspace [{ws_lo}, {ws_hi}) aliases base [{b_lo}, {b_hi}) on same storage"
            )


@pytest.mark.parametrize("ws_mode", ["none", "small_tensor", "shared_tensor"])
def test_fused_swiglu_up_quant_non_arena_workspace_disjointness(monkeypatch, ws_mode):
    """Non-ScratchArena PreparedFusedMXFP8SwiGLUUpQuant must persist a disjoint workspace and never alias out_scale_rows."""
    import torch
    from b12x.quantization import mxfp8

    finalizers = []
    recorded_ws = []

    class _FakePlan:
        handle = 777
        selection = None

        def request(self, **kwargs):
            return SimpleNamespace(**kwargs)

    monkeypatch.setattr(dense_epilogues, "_device_sm_count", lambda dev, sess: 128)
    monkeypatch.setattr(dense_epilogues, "_swiglu_up_quant_streamk_bytes", lambda *a, **kw: 256)
    monkeypatch.setattr(dense_epilogues, "record_numeric_tensor", lambda t: None)
    monkeypatch.setattr(dense_epilogues, "native_plan", lambda **kwargs: _FakePlan())
    monkeypatch.setattr(dense_epilogues, "declare", lambda sess, reqs: None)
    monkeypatch.setattr(dense_epilogues, "register_finalizer", lambda sess, fn, workspace=None: finalizers.append(fn))
    monkeypatch.setattr(mxfp8, "plan", lambda q: _FakePlan())
    monkeypatch.setattr(mxfp8, "query_from_call", lambda *a, **kw: SimpleNamespace())
    monkeypatch.setattr(mxfp8, "quantize_dense_rows", lambda *a, **kw: None)
    monkeypatch.setattr(
        mxfp8,
        "dense_rows_from_bases",
        lambda v, sr, sm: SimpleNamespace(values=v, scale_rows=sr, scale_mma=sm),
    )
    monkeypatch.setattr(
        dense_epilogues,
        "_mxfp8_swiglu_up_quant_op",
        lambda in_v, in_m, w_v, w_m, out_v, out_m, ws, handle: recorded_ws.append((ws, out_v, out_m)),
    )

    rows, in_features, width = 128, 256, 128
    source = torch.empty((rows, in_features), dtype=torch.bfloat16)
    out_ph = torch.empty((rows, width), dtype=torch.bfloat16)
    w_vals = torch.empty((2 * width, in_features), dtype=torch.float8_e4m3fn)
    w_smma = torch.empty((32, 4, 2 * width // 128, 4, in_features // 128, 1), dtype=torch.float8_e8m0fnu)
    weight = SimpleNamespace(weight=SimpleNamespace(values=w_vals, scale_rows=None, scale_mma=w_smma))

    if ws_mode == "none":
        ws_arg = None
    elif ws_mode == "small_tensor":
        ws_arg = torch.empty((64,), dtype=torch.uint8)
    else:
        ws_arg = torch.empty((4 << 20,), dtype=torch.uint8)

    proj = dense_epilogues.PreparedFusedMXFP8SwiGLUUpQuant(
        source,
        weight,
        out_ph,
        width,
        session=SimpleNamespace(),
        name="test_swiglu_up_quant",
        workspace=ws_arg,
    )

    # Pre-finalization: dedicated workspace already persisted and strictly disjoint from all bases.
    all_bases = (*proj.input_encoded_bases, *proj.output_encoded_bases)
    assert proj.workspace is not None
    _assert_disjoint_from_bases(proj.workspace, all_bases)
    out_v, out_srows, out_smma = proj(source)
    assert recorded_ws[-1][0] is proj.workspace
    assert recorded_ws[-1][0] is not out_srows
    _assert_disjoint_from_bases(recorded_ws[-1][0], (*all_bases, out_v, out_srows, out_smma))

    # Post-finalization: dedicated workspace remains persisted and strictly disjoint.
    for fn in finalizers:
        fn()
    all_bases_post = (*proj.input_encoded_bases, *proj.output_encoded_bases)
    assert proj.workspace is not None
    _assert_disjoint_from_bases(proj.workspace, all_bases_post)
    out_v2, out_srows2, out_smma2 = proj(source)
    assert recorded_ws[-1][0] is proj.workspace
    assert recorded_ws[-1][0] is not out_srows2
    _assert_disjoint_from_bases(recorded_ws[-1][0], (*all_bases_post, out_v2, out_srows2, out_smma2))


@pytest.mark.parametrize(
    ("selected_tactic", "sk_bytes", "expect_ws_none"),
    [
        ("cutedsl_128x256_swiglu_421_dp", 0, True),
        ("cutedsl_128x256_swiglu_241_sk2w", 512, False),
    ],
)
def test_fused_swiglu_up_quant_scratch_arena_frozen_finalize(
    monkeypatch, selected_tactic: str, sk_bytes: int, expect_ws_none: bool
):
    """Frozen ScratchArena must not overshoot by 256B on DP tactics (streamk_nbytes=0) and must carve float32 on Stream-K."""
    from b12x.quantization import mxfp8
    from ignition.preparation.scratch import ScratchArena

    finalizers = []
    declared_requests = []
    recorded_ws = []

    class _FakePlan:
        handle = 778

        def __init__(self):
            self.selection = SimpleNamespace(config=SimpleNamespace(tactic=selected_tactic))

        def request(self, **kwargs):
            return SimpleNamespace(**kwargs)

    fake_plan = _FakePlan()
    monkeypatch.setattr(dense_epilogues, "_device_sm_count", lambda dev, sess: 128)
    monkeypatch.setattr(
        dense_epilogues,
        "_swiglu_up_quant_streamk_bytes",
        lambda *a, tactic=None, **kw: 0 if (tactic and tactic.endswith("_dp")) else sk_bytes,
    )
    monkeypatch.setattr(dense_epilogues, "record_numeric_tensor", lambda t: None)
    monkeypatch.setattr(dense_epilogues, "native_plan", lambda **kwargs: fake_plan)
    monkeypatch.setattr(dense_epilogues, "declare", lambda sess, reqs: declared_requests.extend(reqs))
    monkeypatch.setattr(dense_epilogues, "register_finalizer", lambda sess, fn, workspace=None: finalizers.append(fn))
    monkeypatch.setattr(mxfp8, "plan", lambda q: _FakePlan())
    monkeypatch.setattr(mxfp8, "query_from_call", lambda *a, **kw: SimpleNamespace())
    monkeypatch.setattr(mxfp8, "quantize_dense_rows", lambda *a, **kw: None)
    monkeypatch.setattr(
        mxfp8,
        "dense_rows_from_bases",
        lambda v, sr, sm: SimpleNamespace(values=v, scale_rows=sr, scale_mma=sm),
    )
    monkeypatch.setattr(
        dense_epilogues,
        "_mxfp8_swiglu_up_quant_op",
        lambda in_v, in_m, w_v, w_m, out_v, out_m, ws, handle: recorded_ws.append(ws),
    )

    arena = ScratchArena(torch.device("cpu"))
    rows, in_features, width = 128, 256, 128
    source = torch.empty((rows, in_features), dtype=torch.bfloat16)
    out_ph = torch.empty((rows, width), dtype=torch.bfloat16)
    w_vals = torch.empty((2 * width, in_features), dtype=torch.float8_e4m3fn)
    w_smma = torch.empty((32, 4, 2 * width // 128, 4, in_features // 128, 1), dtype=torch.float8_e8m0fnu)
    weight = SimpleNamespace(weight=SimpleNamespace(values=w_vals, scale_rows=None, scale_mma=w_smma))

    proj = dense_epilogues.PreparedFusedMXFP8SwiGLUUpQuant(
        source,
        weight,
        out_ph,
        width,
        session=SimpleNamespace(),
        name="test_swiglu_up_quant_arena",
        workspace=arena,
    )
    # Simulate tuning prepare_call on the selected tactic, then freeze ScratchArena at exact tuned capacity.
    main_req = next(r for r in declared_requests if r.name == "test_swiglu_up_quant_arena")
    main_req.prepare_call(SimpleNamespace(tactic=selected_tactic))
    arena.freeze()

    # Finalize against the frozen ScratchArena must never demand an extra 256-byte slice on DP tactics.
    for fn in finalizers:
        fn()
    assert proj.streamk_nbytes == sk_bytes
    if expect_ws_none:
        assert proj.workspace is None
    else:
        assert proj.workspace is not None
        assert proj.workspace.dtype == torch.float32
        assert proj.workspace.nbytes == sk_bytes
        _assert_disjoint_from_bases(proj.workspace, (*proj.input_encoded_bases, *proj.output_encoded_bases))

    out_v, out_srows, out_smma = proj(source)
    assert recorded_ws[-1] is not out_srows
    _assert_disjoint_from_bases(recorded_ws[-1], (*proj.input_encoded_bases, out_v, out_srows, out_smma))


def test_deferred_engram_mla_wo_path_joins_deferred_cur_wo_pending():
    """Both mla_wo and non-p2p_kv_gather deferred_engram / pipelined_attn_hc paths must join deferred_cur_wo_pending."""
    from hyperflare_recipes.recipes.deepseek41 import decoder as ds41_decoder

    # Verify runtime execution on BOTH p2p_kv_gather=True (mla_wo) AND p2p_kv_gather=False
    # (row_shard_attention=True) for:
    #   (a) deferred_engram=True (via engram_projected) with defer_engram_qb_woa=True, AND
    #   (b) overlap_engram_mlp1 (actually populating deferred_cur_wo_pending[0] = ("nonrep", p_woa))
    #       confirming wait_wo_a + start_wo_b_only executes with ZERO duplicate start_wo!
    import torch

    class _StopAfterWeightJoin(Exception):
        pass

    def _make_layer(*, pipelined_attn, p2p_kv_gather, engram_obj, events):
        class _FakeAttention:
            mode = "prefill"
            ratio = 0
            global_kv = None
            index_side = None
            use_attn_micro_tiling = False
            token_offsets = torch.zeros((4,), dtype=torch.int32)

            def supports_split_wo_wait(self):
                return False

            def run_shard_mla_wo_local(self, x, *, on_kv_ready=None, **kw):
                kv = torch.zeros((x.shape[0], 512))
                if on_kv_ready is not None:
                    on_kv_ready(x, kv)
                return x, kv, None, None, None

            def run_shard_qkv_q(self, x, *, on_kv_ready=None, **kw):
                wv = torch.zeros((x.shape[0], 512))
                if on_kv_ready is not None:
                    on_kv_ready(x, wv)
                return x, wv, None

            def init_window_cache(self, metadata, dev):
                return torch.zeros((1,))

            def run_shard_mla_wo_source(self, *args, **kw):
                events.append("reached_mla_wo_source")
                raise _StopAfterWeightJoin()

            def run_shard_mla_wo(self, *args, **kw):
                events.append("reached_mla_only")
                raise _StopAfterWeightJoin()

            def run_shard_mla_only(self, *args, **kw):
                events.append("reached_mla_only")
                raise _StopAfterWeightJoin()

            def commit(self, *args, **kw):
                pass

        class _FakeCR:
            def start(self, x, **kw):
                return SimpleNamespace(output=x)

            def finish(self, p, dep):
                return p.output if hasattr(p, "output") else p

        layer = object.__new__(ds41_decoder.PreparedLayer)
        layer.index = 14
        layer.row_shard_dma = True
        layer.row_shard_attention = True
        layer.is_asym_row_shard = False
        layer.row_shard_roce = False
        layer.pipelined_attn = pipelined_attn
        layer.p2p_kv_gather = p2p_kv_gather
        layer.pipelined_attn_hc = True
        layer.pipelined_ffn = False
        layer.incoming_post = lambda m, r, p, c: m
        layer.engram = engram_obj
        layer.attention = _FakeAttention()
        layer.attention_hc = lambda src, *a, **kw: (src, src, src, src)
        layer.ffn_hc = lambda att, res, post, comb, **kw: (res, post, comb, att)
        layer.cr_mlp_1 = _FakeCR()
        layer.cr_kv_gather_0 = _FakeCR()
        layer.cr_kv_gather_1 = _FakeCR()
        layer.kv_gather_0 = lambda x, **kw: torch.cat((x, x), dim=-1)
        layer.kv_gather_1 = lambda x, **kw: torch.cat((x, x), dim=-1)
        layer.cr_ffn_gather_0 = _FakeCR()
        layer.cr_ffn_gather_1 = _FakeCR()
        layer.defer_engram_qb_woa = True
        layer.phased_wg_l1_19 = True
        layer.engram_overlap_cr_mlp1 = True
        layer.defer_qb_half_b = False
        layer.hoist_kv_engram_dma = False
        layer.dsa_r2_hoist_kva = False
        layer.pace_comp_crmlp1 = False
        layer.pace_engram_cr_mlp1 = 0
        layer.decouple_engram_dma = False
        layer.half_tokens = 4
        layer.shard_tokens = 2
        layer.world_size = 2
        layer.shard_rows_a = torch.tensor([0, 1])
        layer.shard_rows_b = torch.tensor([2, 3])
        layer.shard_offset_a = 0
        layer.shard_offset_b = 2
        layer.has_image_mask = False
        layer.has_valid_tokens = False
        layer.attn_hc_emit_mxfp8 = False
        layer.attn_quantizer_plan = None
        layer.has_dsa_indexer = False
        layer.decollide_wob_unpack = False
        layer.wg_decouple_wob = False
        layer.split_wo_wait = False
        layer.carry = False
        layer.post = None
        layer.experts = None
        layer.shared = None
        layer.steering = None
        layer.defer_mlp_b = False
        layer.pace_mlp_b = False
        layer.defer_mlp_reduce = False
        layer.defer_cr_mlp1_include_compressors = False
        layer.defer_cr_mlp1_enabled = False
        layer.hide_wob_8k_opt = False
        layer.hide_wob_8k = False
        layer.ffn_packed_gather = False
        layer.ffn_direct_dst_ag = False
        layer.ffn_quantizer_plan = None
        layer.routing = lambda x: (torch.zeros((x.shape[0], 1), dtype=torch.int32), torch.ones((x.shape[0], 1)))
        return layer

    def _make_wg(events):
        class _FakeWG:
            replicated_wob = ()

            def start_qb(self, layer_idx, deps, **kw):
                events.append("start_qb")
                return ("p_qb", layer_idx)

            def finish_qb(self, pending, deps):
                events.append("finish_qb")
                return SimpleNamespace(weight=SimpleNamespace(values=torch.zeros((4, 4))))

            def start_wo_a(self, layer_idx, deps, **kw):
                events.append("start_wo_a")
                return ("p_woa", layer_idx)

            def wait_wo_a(self, pending, deps):
                events.append("wait_wo_a")
                return [torch.zeros((1,))]

            def assemble_wo_a_from_pending(self, pending):
                events.append("assemble_wo_a")
                return SimpleNamespace()

            def start_wo_b_only(self, layer_idx, deps, **kw):
                events.append("start_wo_b")
                return ("p_wob", layer_idx)

            def finish_wo_b_only(self, pending, deps):
                events.append("finish_wo_b")
                return SimpleNamespace()

            def assemble_wo_weights(self, wo_a, wo_b):
                events.append("assemble_wo")
                return SimpleNamespace(wo_b=SimpleNamespace(values=torch.zeros((4, 4))))

            def start_wo(self, layer_idx, deps, **kw):
                events.append("start_wo")
                return ("p_wo", layer_idx)

            def finish_wo(self, pending, deps):
                events.append("finish_wo")
                return SimpleNamespace(wo_b=SimpleNamespace(values=torch.zeros((4, 4))))

        return _FakeWG()

    t = torch.zeros((2, 4))
    incoming = (t, t, t, t, t)
    pre_mix = (torch.zeros((2, 4)), torch.zeros((2, 4)))
    meta = SimpleNamespace(
        lengths=torch.zeros((1,), dtype=torch.int32),
        live_counts=torch.tensor([4], dtype=torch.int32),
    )

    # (a) deferred_engram=True (engram_projected) on ALL 4 row_shard_attention paths
    # (mla_wo x {p2p=True, False} AND full x {p2p=True, False}):
    for pipelined_attn, p2p_kv_gather, expected_stop in (
        ("mla_wo", True, "reached_mla_wo_source"),
        ("mla_wo", False, "reached_mla_wo_source"),
        ("full", True, "reached_mla_only"),
        ("full", False, "reached_mla_only"),
    ):
        events: list[str] = []

        class _SimpleEngram:
            use_projection_gather = False
            projection_half = None

            def mix_half(self, out_t, proj, metadata, half_idx):
                events.append(f"mix_half_{half_idx}")
                return out_t

        layer = _make_layer(
            pipelined_attn=pipelined_attn,
            p2p_kv_gather=p2p_kv_gather,
            engram_obj=_SimpleEngram(),
            events=events,
        )
        with pytest.raises(_StopAfterWeightJoin):
            layer._run_row_shard_dma(
                incoming,
                pre_mix,
                meta,
                None,
                None,
                weight_gather=_make_wg(events),
                weight_channel_token=torch.zeros((1,), dtype=torch.int32),
                engram_projected=torch.zeros((4, 4)),
            )
        assert "start_qb" in events and "finish_qb" in events
        assert "mix_half_0" in events
        assert "start_wo" in events
        assert expected_stop in events

    # (b) overlap_engram_mlp1 populating deferred_cur_wo_pending[0] = ("nonrep", p_woa) on ALL 4 paths:
    # must join wait_wo_a and call start_wo_b_only with ZERO duplicate start_wo!
    for pipelined_attn, p2p_kv_gather, expected_stop in (
        ("mla_wo", True, "reached_mla_wo_source"),
        ("mla_wo", False, "reached_mla_wo_source"),
        ("full", True, "reached_mla_only"),
        ("full", False, "reached_mla_only"),
    ):
        events = []

        class _OverlapEngram:
            use_projection_gather = True
            projection_half = object()
            has_stream_dual_block_projection = True
            cr_proj_block_packed = object()
            proj_stream_k = 4
            supports_fused_post_mix_half = False

            def assemble_gathered(self, gathered):
                return gathered

            def stream_project_dual(self, full, *, prefetched_blk0=None, on_after_block_done=None, **kw):
                if on_after_block_done is not None:
                    for k in range(4):
                        on_after_block_done(k, full)
                return full[:2], full[2:]

            def mix_half(self, out_t, proj, metadata, half_idx):
                events.append(f"mix_half_{half_idx}")
                return out_t

        layer = _make_layer(
            pipelined_attn=pipelined_attn,
            p2p_kv_gather=p2p_kv_gather,
            engram_obj=_OverlapEngram(),
            events=events,
        )
        with pytest.raises(_StopAfterWeightJoin):
            layer._run_row_shard_dma(
                incoming,
                pre_mix,
                meta,
                None,
                None,
                weight_gather=_make_wg(events),
                weight_channel_token=torch.zeros((1,), dtype=torch.int32),
                engram_gathered=torch.zeros((4, 4)),
                engram_prefetched_blk0=torch.zeros((2, 4)),
            )
        assert "start_qb" in events and "finish_qb" in events
        assert "start_wo_a" in events and "wait_wo_a" in events
        assert "start_wo_b" in events
        assert "start_wo" not in events, f"unexpected duplicate start_wo on ({pipelined_attn}, {p2p_kv_gather}): {events}"
        assert expected_stop in events


def test_fused_swiglu_up_quant_rejects_strided_a_and_concurrent_shared_stages_external_a(monkeypatch):
    """Non-contiguous FP8 activations must be rejected by run_fused_swiglu_up_quant and staged by ConcurrentSharedExpert."""
    import contextlib
    from hyperflare_recipes.components import expert_overlap

    # 1) Direct rejection of non-contiguous a_values in both run_fused_swiglu_up_quant and state.run.
    packed_buf = torch.arange(4 * 16, dtype=torch.uint8).view(4, 16)
    strided_a = packed_buf[:, :8].view(torch.float8_e4m3fn)
    assert not strided_a.is_contiguous()
    dummy = torch.zeros((4, 8), dtype=torch.uint8)

    with pytest.raises(ValueError, match="requires contiguous a_values"):
        dense_epilogues.run_fused_swiglu_up_quant(
            strided_a, dummy, dummy, dummy, dummy, dummy, None, 0
        )

    state = dense_epilogues._FusedMXFP8SwiGLUUpQuantState(
        query=dense_epilogues.FusedMXFP8SwiGLUUpQuantQuery(
            rows=4, in_features=8, width=8, limit_finite=False, limit=0.0,
            round_silu=False, clamp_after_silu=False, swiglu_alpha=1.0, swiglu_beta=0.0,
        ),
        device=torch.device("cpu"),
        kernel=lambda *a, **kw: None,
        alpha_one=torch.ones(1, dtype=torch.float32),
        tactic="cutedsl_128x256_swiglu_421_dp",
        streamk_nbytes=0,
    )
    with pytest.raises(ValueError, match="requires contiguous a_values"):
        state.run(strided_a, dummy, dummy, dummy, dummy, dummy, None)

    # 2) ConcurrentSharedExpert._finalize_functional allocates a contiguous staging buffer when
    #    is_fused_swiglu_up_quant=True, accept_external_encoded=True, and stage_strided_external_a=True.
    up_proj = SimpleNamespace(
        is_fused_swiglu_up_quant=True,
        quantizer_plan=None,
        input_encoded_layout=(((4, 8), torch.float8_e4m3fn), ((1, 4), torch.uint8), ((1, 8), torch.uint8)),
        parts=(torch.zeros((16, 8), dtype=torch.uint8), torch.zeros((16, 1), dtype=torch.uint8), None),
        streamk_nbytes=0,
    )
    down_proj = SimpleNamespace(
        encoded_layout=(((4, 8), torch.float8_e4m3fn), ((1, 4), torch.uint8), ((1, 8), torch.uint8)),
        parts=(torch.zeros((8, 8), dtype=torch.uint8), torch.zeros((8, 1), dtype=torch.uint8), None),
        plan=SimpleNamespace(memory_requirements=lambda: SimpleNamespace(scratch_nbytes=0)),
    )
    cs = expert_overlap.ConcurrentSharedExpert.__new__(expert_overlap.ConcurrentSharedExpert)
    cs.projections = (up_proj, down_proj)
    cs.accept_external_encoded = True
    cs.stage_strided_external_a = True
    cs._fused_swiglu_up_quant = True
    cs.quantizers = [0, 0]
    cs.weights = [None, None]
    cs.scales = [None, None]
    cs.output_layouts = (
        ((4, 16), (16, 1), torch.bfloat16),
        ((4, 8), (8, 1), torch.bfloat16),
        ((4, 8), (8, 1), torch.bfloat16),
    )
    cs.arena = cs.mlp = cs.parallel_plans = cs.workspace = None
    cs._finalize_functional()
    assert cs.encoding_offsets == [0, 1, 4]
    assert cs.encoded_layouts[0] == ((4, 8), torch.float8_e4m3fn)

    # 3) _run_shared_expert_up copies strided external_encoded[0] into up_bases[0] before launching.
    seen_calls: list[tuple[torch.Tensor, torch.Tensor]] = []
    monkeypatch.setattr(torch.cuda, "stream", lambda _s: contextlib.nullcontext())
    monkeypatch.setattr(expert_overlap, "is_fused_swiglu_up_quant_plan", lambda h: h == 77)
    monkeypatch.setattr(
        expert_overlap,
        "run_fused_swiglu_up_quant",
        lambda a_vals, a_sc, *rest, **kw: seen_calls.append((a_vals, a_sc)),
    )
    staging = torch.empty((4, 8), dtype=torch.float8_e4m3fn)
    down_v = torch.empty((4, 8), dtype=torch.float8_e4m3fn)
    down_sr = torch.empty((1, 1), dtype=torch.uint8)
    down_sm = torch.empty((1, 8), dtype=torch.uint8)
    ext_sm = torch.full((1, 8), 127, dtype=torch.uint8)
    expert_overlap._run_shared_expert_up(
        source=torch.zeros((4, 8), dtype=torch.bfloat16),
        weights=[up_proj.parts[0], down_proj.parts[0]],
        scales=[up_proj.parts[1], down_proj.parts[1]],
        gains=[None, None],
        activation_scales=[None, None],
        scale_kinds=[0, 0],
        outputs=[torch.zeros((1, 1), dtype=torch.bfloat16)],
        workspace=torch.empty((16,), dtype=torch.uint8),
        plans=[77, 78, 0],
        auxiliary=None,
        encoded=[staging, down_v, down_sr, down_sm],
        encoding_offsets=[0, 1, 4],
        quantizers=[0, 0],
        external_encoded=[strided_a, torch.empty((1, 1), dtype=torch.uint8), ext_sm],
    )
    assert len(seen_calls) == 1
    got_a, got_sc = seen_calls[0]
    assert got_a is staging
    assert got_a.is_contiguous()
    assert torch.equal(got_a.view(torch.uint8), strided_a.contiguous().view(torch.uint8))
    assert got_sc is ext_sm

    # Missing staging buffer raises ValueError instead of passing strided_a downstream.
    with pytest.raises(ValueError, match="requires a contiguous staging buffer"):
        expert_overlap._run_shared_expert_up(
            source=torch.zeros((4, 8), dtype=torch.bfloat16),
            weights=[up_proj.parts[0], down_proj.parts[0]],
            scales=[up_proj.parts[1], down_proj.parts[1]],
            gains=[None, None],
            activation_scales=[None, None],
            scale_kinds=[0, 0],
            outputs=[torch.zeros((1, 1), dtype=torch.bfloat16)],
            workspace=torch.empty((16,), dtype=torch.uint8),
            plans=[77, 78, 0],
            auxiliary=None,
            encoded=[down_v, down_sr, down_sm],
            encoding_offsets=[0, 0, 3],
            quantizers=[0, 0],
            external_encoded=[strided_a, torch.empty((1, 1), dtype=torch.uint8), ext_sm],
        )

    # 4) Behavioral verification: PreparedFusedMXFP8SwiGLUUpQuant rejects strided_a kwarg, and
    #    PreparedLayer.release_examples excludes is_fused_swiglu_up_quant from native ffn_strided_a
    #    unless concurrent_shared.stage_strided_external_a is enabled.
    from hyperflare_recipes.recipes.deepseek41 import decoder as ds41_decoder

    with pytest.raises(TypeError, match="strided_a"):
        dense_epilogues.PreparedFusedMXFP8SwiGLUUpQuant(strided_a=True)

    def _run_release(*, is_fused_up: bool, stage_strided: bool, has_cs: bool) -> bool:
        layer = object.__new__(ds41_decoder.PreparedLayer)
        layer._preinit_scatter_requested = False
        layer._strided_ffn_a_requested = True
        layer.ffn_packed_gather = True
        layer.experts = SimpleNamespace(supports_strided_a=True, supports_preinit_scatter=False)
        layer._shared_native_strided_a = True
        layer.shared = SimpleNamespace(
            supports_residual=False,
            up_projection=SimpleNamespace(is_fused_swiglu_up_quant=is_fused_up),
            down_projection=SimpleNamespace(is_fused_swiglu_down=False, use_dp_contract=False),
        )
        layer.concurrent_shared = (
            SimpleNamespace(defer_launch=False, output_layouts=None, stage_strided_external_a=stage_strided)
            if has_cs
            else None
        )
        layer.policy = None
        layer.row_shard_dma = True
        layer.dsa_r2_hoist_kva_opt = False
        layer.ffn_direct_dst_ag = False
        layer._ffn_direct_dst_op_0 = None
        layer._ffn_direct_dst_op_1 = None
        layer.ffn_hc = None
        layer.scratch = layer.metadata = layer.image_mask = None
        layer.release_examples()
        return layer.ffn_strided_a

    assert _run_release(is_fused_up=True, stage_strided=False, has_cs=True) is False
    assert _run_release(is_fused_up=True, stage_strided=True, has_cs=True) is True
    assert _run_release(is_fused_up=False, stage_strided=False, has_cs=False) is True


def test_fused_swiglu_up_quant_workspace_dtype_alignment_and_dp_tactic_none(monkeypatch):
    """Stream-K up+quant aligns & views workspace as float32; DP tactics always pass streamk_workspace_gpu=None."""
    import b12x._lib.dense_gemm._prefill_128x256 as p128_mod
    import b12x._lib.dense_gemm.config as dg_cfg

    monkeypatch.setattr(dg_cfg, "_prefill_128x256_v15_enabled", lambda: True)
    monkeypatch.setattr(dg_cfg, "_prefill_128x256_streamk_enabled", lambda: True)
    monkeypatch.setattr(p128_mod, "streamk_required_bytes", lambda *a, **kw: 100)

    aligned = dense_epilogues._align_streamk_nbytes(100)
    assert aligned >= 100 and aligned % 4 == 0
    assert (
        dense_epilogues._swiglu_up_quant_streamk_bytes(
            1024, 768, 5120, 188, tactic="cutedsl_128x256_swiglu_241_sk2w"
        )
        == aligned
    )
    assert (
        dense_epilogues._swiglu_up_quant_streamk_bytes(
            1024, 768, 5120, 188, tactic="cutedsl_128x256_swiglu_421_dp"
        )
        == 0
    )

    q = dense_epilogues.FusedMXFP8SwiGLUUpQuantQuery(
        rows=4, in_features=8, width=8, limit_finite=False, limit=0.0,
        round_silu=False, clamp_after_silu=False, swiglu_alpha=1.0, swiglu_beta=0.0,
    )
    captured_ws: list[torch.Tensor | None] = []

    def _fake_kernel(*_args, streamk_workspace_gpu=None, **_kwargs):
        captured_ws.append(streamk_workspace_gpu)

    a = torch.zeros((4, 8), dtype=torch.float8_e4m3fn)
    dummy = torch.zeros((4, 8), dtype=torch.uint8)

    # DP tactic (streamk_nbytes=0) must pass None even when caller passes a non-empty uint8 workspace.
    dp_state = dense_epilogues._FusedMXFP8SwiGLUUpQuantState(
        query=q,
        device=torch.device("cpu"),
        kernel=_fake_kernel,
        alpha_one=torch.ones(1, dtype=torch.float32),
        tactic="cutedsl_128x256_swiglu_421_dp",
        streamk_nbytes=0,
    )
    dp_state.run(a, dummy, dummy, dummy, dummy, dummy, torch.empty((1024,), dtype=torch.uint8))
    assert captured_ws[-1] is None

    # Stream-K tactic slices uint8 workspace to aligned_sk bytes and views as float32.
    sk_state = dense_epilogues._FusedMXFP8SwiGLUUpQuantState(
        query=q,
        device=torch.device("cpu"),
        kernel=_fake_kernel,
        alpha_one=torch.ones(1, dtype=torch.float32),
        tactic="cutedsl_128x256_swiglu_241_sk2w",
        streamk_nbytes=aligned,
    )
    big_u8 = torch.empty((aligned + 512,), dtype=torch.uint8)
    sk_state.run(a, dummy, dummy, dummy, dummy, dummy, big_u8)
    got_ws = captured_ws[-1]
    assert got_ws is not None
    assert got_ws.dtype == torch.float32
    assert got_ws.nbytes == aligned
    assert got_ws.data_ptr() == big_u8.data_ptr()

    # Undersized, None, or non-contiguous workspace raises ValueError on Stream-K tactic.
    with pytest.raises(ValueError, match="requires at least"):
        sk_state.run(a, dummy, dummy, dummy, dummy, dummy, None)
    with pytest.raises(ValueError, match="requires at least"):
        sk_state.run(a, dummy, dummy, dummy, dummy, dummy, torch.empty((aligned - 4,), dtype=torch.uint8))
    non_contig = torch.empty((aligned * 2,), dtype=torch.uint8)[::2]
    with pytest.raises(ValueError, match="must be contiguous"):
        sk_state.run(a, dummy, dummy, dummy, dummy, dummy, non_contig)


def test_fused_swiglu_down_dp_cutedsl_tactic_reserves_streamk_and_uses_128x256(monkeypatch):
    """FusedSwiGLUDownDP resolves effective mma_tiler_mn for tactic='cutedsl' in both scratch sizing and materialize."""
    import b12x._lib.dense_gemm._prefill_128x256 as p128_mod
    import b12x._lib.dense_gemm.buffers as dg_bufs
    import b12x._lib.dense_gemm.config as dg_cfg

    monkeypatch.setattr(dg_cfg, "_prefill_128x256_v15_enabled", lambda: True)
    monkeypatch.setattr(dg_cfg, "_prefill_128x256_streamk_enabled", lambda: True)
    monkeypatch.setattr(p128_mod, "streamk_required_bytes", lambda *a, **kw: 512)

    expected_sk = dense_epilogues._align_streamk_nbytes(512)
    monkeypatch.setattr(
        dense_epilogues,
        "_resolve_fused_swiglu_down_dp_policy",
        lambda rows, out_f, padded_k, sm, *, tactic="cutedsl": (
            SimpleNamespace(mma_tiler_mn=(128, 256)),
            64,
            SimpleNamespace(),
        ),
    )
    assert dense_epilogues._swiglu_down_dp_streamk_bytes(2048, 5120, 768, 188, "cutedsl") == expected_sk
    # Explicit DP tactic still reports 0 Stream-K bytes.
    assert (
        dense_epilogues._swiglu_down_dp_streamk_bytes(
            2048, 5120, 768, 188, "cutedsl_128x256_k64_v15_241_dp"
        )
        == 0
    )

    # _materialize_fused_swiglu_down_dp sets uses_128x256=True for tactic='cutedsl' when policy selects (128, 256).
    import contextlib

    q = dense_epilogues.FusedSwiGLUDownDPQuery(
        rows=2048, width=768, padded_k=768, out_features=5120, limit_finite=False, limit=0.0,
        round_silu=False, clamp_after_silu=False, swiglu_alpha=1.0, swiglu_beta=0.0, residual_capable=False,
    )
    monkeypatch.setattr(dense_epilogues, "get_active_sm_count", lambda _d: 188)
    monkeypatch.setattr(
        dense_epilogues,
        "compile_fused_swiglu_down_dp",
        lambda payload, ordinal, sm_count, tactic="cutedsl": {"swiglu_quant": object(), "dense": object()},
    )
    monkeypatch.setattr(dense_epilogues, "load_programs", lambda _p: None)
    monkeypatch.setattr(dense_epilogues, "attach_programs", lambda s, *_c: s)
    monkeypatch.setattr(torch.cuda, "device", lambda _i: contextlib.nullcontext())
    monkeypatch.setattr(dg_bufs, "_cached_alpha_one", lambda _d: torch.ones(1, dtype=torch.float32))

    state_cutedsl = dense_epilogues._materialize_fused_swiglu_down_dp(q, torch.device("cpu"), tactic="cutedsl")
    assert state_cutedsl.uses_128x256 is True

    state_dp = dense_epilogues._materialize_fused_swiglu_down_dp(
        q, torch.device("cpu"), tactic="cutedsl_128x256_k64_v15_241_dp"
    )
    assert state_dp.uses_128x256 is False

    # When policy selects (128, 128) for tactic='cutedsl', Stream-K bytes=0 and uses_128x256=False.
    monkeypatch.setattr(
        dense_epilogues,
        "_resolve_fused_swiglu_down_dp_policy",
        lambda rows, out_f, padded_k, sm, *, tactic="cutedsl": (
            SimpleNamespace(mma_tiler_mn=(128, 128)),
            128,
            SimpleNamespace(),
        ),
    )
    assert dense_epilogues._swiglu_down_dp_streamk_bytes(2048, 5120, 768, 188, "cutedsl") == 0
    state_128 = dense_epilogues._materialize_fused_swiglu_down_dp(q, torch.device("cpu"), tactic="cutedsl")
    assert state_128.uses_128x256 is False


class _AotDownWrapper:
    def __init__(self, cs):
        self.cs = cs
        self.src = torch.zeros((2, 2))
        self.routed = torch.zeros((2, 2))

    def __call__(self):
        pending = self.cs.start_up(self.src)
        self.cs.start_down(pending, use_up_stream=False)
        return self.cs.finish(pending, self.routed)


class _AotCompKvWrapper:
    def __init__(self, op_h: int, stream_h: int, prev_rs_h: int):
        self._kv_views3_op_0 = SimpleNamespace(handle=op_h)
        self._comp_kv_stream_holder = SimpleNamespace(stream_handle=stream_h)
        self._prev_mlp_rs_handle = prev_rs_h
        self.kv = torch.zeros((2, 2))

    def __call__(self):
        from hyperflare_recipes.recipes.deepseek41 import decoder as ds41_decoder

        dma_tok = torch.empty((1,), dtype=torch.int32, device=self.kv.device)
        ds41_decoder._start_kv_gather_views3_dma_on_p2p(
            self.kv,
            dma_tok,
            [self.kv],
            self._kv_views3_op_0.handle,
            self._comp_kv_stream_holder.stream_handle,
            getattr(self, "_prev_mlp_rs_handle", -1),
        )
        return dma_tok


def test_aot_forward_rebinds_down_stream_handle_and_prev_mlp_rs_handle(monkeypatch):
    """ConcurrentSharedExpert.start_down and comp_early_kva_overlap rebind *handle attrs under aot_forward without int() guards."""
    from ignition.preparation import compilation as prep_comp
    from ignition.preparation.aot import aot_forward

    from hyperflare_recipes.components import expert_overlap

    # 1) Verify split_phase=True (start_up -> start_down -> finish) under aot_forward passes
    #    guard_check on a second rank instance and rebinds up_stream_handle and down_stream_handle
    #    dynamically across start_up, start_down, and finish without int() SymInt guards.
    class _FakeStream:
        def __init__(self, handle: int, device=None):
            self.handle = int(handle)
            self.device = device
            self.waited: list[int] = []

        def wait_stream(self, other):
            self.waited.append(int(other.handle))

    main_stream = _FakeStream(0)
    recorded_up: list[int] = []
    recorded_down: list[tuple[list[int], int]] = []

    monkeypatch.setattr(torch.cuda, "current_stream", lambda _dev=None: main_stream)
    monkeypatch.setattr(
        torch.cuda, "ExternalStream", lambda handle, device=None: _FakeStream(handle, device=device)
    )
    monkeypatch.setattr(
        expert_overlap,
        "_run_shared_expert_up",
        lambda *_a, **_kw: recorded_up.append(int(_a[9].handle)),
    )
    monkeypatch.setattr(
        expert_overlap,
        "_run_shared_expert_down",
        lambda *_a, **_kw: recorded_down.append((list(_a[12].waited), _a[12].handle)),
    )

    def _make_cs(up_h: int, down_h: int):
        cs = expert_overlap.ConcurrentSharedExpert.__new__(expert_overlap.ConcurrentSharedExpert)
        cs.outputs = None
        cs._defer_launch = False
        cs.output_layouts = [
            ((2, 2), (2, 1), torch.float32),
            ((2, 2), (2, 1), torch.float32),
            ((2, 2), (2, 1), torch.float32),
        ]
        cs.workspace_nbytes = 16
        cs.encoded_layouts = []
        cs.fused_down_layout = None
        cs.weights = [torch.zeros((2, 2))]
        cs.scales = [None]
        cs.gains = [None]
        cs.activation_scales = [None]
        cs.scale_kinds = [0]
        cs.plans = [1, 2, 0]
        cs.activation = "swiglu"
        cs.limit = float("inf")
        cs.round_silu = False
        cs.launch_order = 0
        cs.stream_handle = up_h
        cs.down_stream_handle = down_h
        cs.encoding_offsets = [0, 0, 0]
        cs.quantizers = [0, 0]
        cs.streamk_offset = 0
        cs.streamk_nbytes = 0
        return cs

    w0 = _AotDownWrapper(_make_cs(1001, 2001))
    w1 = _AotDownWrapper(_make_cs(1002, 2002))
    artifact = aot_forward(w0)
    assert artifact.guard_check(w0)
    assert artifact.guard_check(w1)
    artifact(w0)
    artifact(w1)
    assert recorded_up == [1001, 1002]
    assert recorded_down == [([1001, 0], 2001), ([1002, 0], 2002)]
    assert main_stream.waited == [2001, 2002]

    # 2) Verify comp_early_kva_overlap's _prev_mlp_rs_handle rebinds dynamically via aot_forward.
    recorded_kv: list[tuple[int, int, int]] = []
    orig_inv_run = prep_comp._Invocation.run

    def _spy_inv_run(inv, reads, writes, integers=()):
        if inv.target is torch.ops.flare.start_kv_gather_views3_dma_on_p2p.default:
            leaves = inv.leaves.copy()
            for position, value in zip(inv.integers, integers, strict=True):
                leaves[position] = value
            args, _kwargs = prep_comp.tree_unflatten(leaves, inv.tree)
            assert len(inv.integers) == 3
            recorded_kv.append((int(args[3]), int(args[4]), int(args[5])))
            return
        orig_inv_run(inv, reads, writes, integers)

    monkeypatch.setattr(prep_comp._Invocation, "run", _spy_inv_run)

    k0 = _AotCompKvWrapper(11, 3001, 4001)
    k1 = _AotCompKvWrapper(12, 3002, 4002)
    kv_artifact = aot_forward(k0)
    assert kv_artifact.guard_check(k0)
    assert kv_artifact.guard_check(k1)
    kv_artifact(k0)
    kv_artifact(k1)
    assert recorded_kv == [(11, 3001, 4001), (12, 3002, 4002)]


def test_prepared_compressor_rejects_external_gates_when_fuse_vg_enabled(monkeypatch):
    """PreparedCompressor.__call__ fails cleanly with ValueError when gates= is passed with fuse_vg=True."""
    comp = ds41_attention.PreparedCompressor.__new__(ds41_attention.PreparedCompressor)
    comp.ratio = 2
    comp.fuse_vg = True
    comp.values_gather = None
    comp.project_values = None
    comp.state_ids = torch.zeros((1,), dtype=torch.int64)
    comp._resolve_pending_views = lambda: (
        torch.zeros((1, 512)),
        torch.zeros((1, 512)),
        torch.zeros((1,), dtype=torch.int64),
    )
    monkeypatch.setattr(ds41_attention, "gather_rows_three", lambda *_a, **_kw: None)

    meta = SimpleNamespace(starts=torch.zeros((1,), dtype=torch.int32), state_rows=torch.zeros((1,), dtype=torch.int64))
    with pytest.raises(ValueError, match="does not accept external gates when fuse_vg=True"):
        comp(
            torch.zeros((4, 512), dtype=torch.bfloat16),
            meta,
            torch.zeros((4,), dtype=torch.int64),
            gates=lambda v: v,
        )



def test_staged_signatures_stable_across_release_examples_and_mono_sig_down_stream():
    """Blocker #2 regression: _layer_structural_signature and mono_sig remain identical after release_examples()."""
    from hyperflare_recipes.recipes.deepseek41 import decoder as ds41_decoder

    up_stream = object()
    down_stream_distinct = object()

    class _FakeSharedMLP:
        def __init__(self, *, up_fused: bool, down_fused: bool, down_dp: bool, supports_residual: bool = True):
            self.supports_residual = supports_residual
            self.up_projection = SimpleNamespace(is_fused_swiglu_up_quant=up_fused)
            self.down_projection = SimpleNamespace(is_fused_swiglu_down=down_fused, use_dp_contract=down_dp)

    def _make_layer(*, up_fused: bool, down_fused: bool, down_dp: bool, distinct_down: bool):
        layer = object.__new__(ds41_decoder.PreparedLayer)
        layer._preinit_scatter_requested = False
        layer._strided_ffn_a_requested = False
        layer.ffn_packed_gather = False
        layer.experts = SimpleNamespace(
            supports_strided_a=False,
            supports_preinit_scatter=False,
            async_csf_reuses_across_halves=False,
            has_parked_experts=False,
        )
        layer.shared = _FakeSharedMLP(up_fused=up_fused, down_fused=down_fused, down_dp=down_dp)
        layer.concurrent_shared = SimpleNamespace(
            stream=up_stream,
            down_stream=down_stream_distinct if distinct_down else up_stream,
            defer_launch=False,
            output_layouts=None,
            stage_strided_external_a=False,
            mlp_type_name="_FakeSharedMLP",
            mlp_supports_residual=True,
            has_fused_swiglu_up_quant=up_fused,
            has_fused_swiglu_down=down_fused,
            down_uses_dp_contract=down_dp,
        )
        layer.policy = None
        layer.row_shard_dma = True
        layer.dsa_r2_hoist_kva_opt = False
        layer.ffn_direct_dst_ag = False
        layer._ffn_direct_dst_op_0 = None
        layer._ffn_direct_dst_op_1 = None
        layer.ffn_hc = None
        layer.scratch = layer.metadata = layer.image_mask = None
        layer._snapshot_shared_sig()
        return layer

    layer_fused = _make_layer(up_fused=True, down_fused=True, down_dp=True, distinct_down=True)
    layer_plain = _make_layer(up_fused=False, down_fused=False, down_dp=False, distinct_down=False)

    sig_fused_before = ds41_staged._layer_structural_signature(layer_fused, in_mode="rs_two", out_mode="rs_two")
    sig_plain_before = ds41_staged._layer_structural_signature(layer_plain, in_mode="rs_two", out_mode="rs_two")
    assert sig_fused_before != sig_plain_before

    # Run release_examples(), which clears layer.shared = None on overlapped layers.
    layer_fused.release_examples()
    layer_plain.release_examples()
    assert layer_fused.shared is None
    assert layer_plain.shared is None

    sig_fused_after = ds41_staged._layer_structural_signature(layer_fused, in_mode="rs_two", out_mode="rs_two")
    sig_plain_after = ds41_staged._layer_structural_signature(layer_plain, in_mode="rs_two", out_mode="rs_two")
    assert sig_fused_after == sig_fused_before
    assert sig_plain_after == sig_plain_before
    assert sig_fused_after != sig_plain_after

    # Verify _has_distinct_down_stream and _shared_expert_sig match the mono_sig behavior:
    # same-stream concurrent_shared must report False (not True!), and post-release layers
    # must preserve is_fused_swiglu_up_quant / is_fused_swiglu_down / use_dp_contract.
    assert ds41_staged._has_distinct_down_stream(layer_plain) is False
    assert ds41_staged._has_distinct_down_stream(layer_fused) is True
    assert ds41_staged._shared_expert_sig(layer_fused) == ("_FakeSharedMLP", True, True, True, True)
    assert ds41_staged._shared_expert_sig(layer_plain) == ("_FakeSharedMLP", True, False, False, False)

    # Also verify _shared_expert_sig falls back to ConcurrentSharedExpert snapshot if layer._snapshot_shared_sig wasn't called.
    layer_cs_only = SimpleNamespace(
        shared=None,
        concurrent_shared=SimpleNamespace(
            stream=up_stream,
            down_stream=down_stream_distinct,
            mlp_type_name="PreparedMLP",
            mlp_supports_residual=True,
            has_fused_swiglu_up_quant=True,
            has_fused_swiglu_down=False,
            down_uses_dp_contract=True,
        ),
    )
    assert ds41_staged._shared_expert_sig(layer_cs_only) == ("PreparedMLP", True, True, False, True)


def test_ffn_direct_dst_reuses_prepared_mhc_without_custom_split_mxfp8_ops():
    """Subtract #1 regression: ffn_direct_dst_ag uses PreparedMHC.run_with_mxfp8 with zero split_mxfp8 custom ops."""
    import torch

    from hyperflare_recipes.recipes.deepseek41 import decoder as ds41_decoder

    assert not hasattr(torch.ops.flare, "ds41_mhc_post_pre_lagged_inplace_split_mxfp8")
    assert not hasattr(torch.ops.flare, "ds41_mhc_post_pre_lagged_split_mxfp8")
    assert not hasattr(ds41_decoder, "_run_ffn_hc_direct_dst")

    calls: list[tuple[str, tuple]] = []

    class _FakePreparedMHC:
        emit_mxfp8 = True

        def run_with_mxfp8(self, att, res, post, comb, *, pre_mix, pre_out):
            calls.append(("run_with_mxfp8", (pre_mix, pre_out)))
            norm = torch.zeros((4, 8), dtype=torch.bfloat16)
            vals = torch.zeros((4, 8), dtype=torch.float8_e4m3fn)
            smma = torch.zeros((1, 1, 1, 32, 4, 4), dtype=torch.uint8)
            return res, post, comb, norm, vals, smma

    layer = object.__new__(ds41_decoder.PreparedLayer)
    layer.ffn_direct_dst_ag = True
    layer.ffn_hc = _FakePreparedMHC()
    layer.hot_map = None
    layer.ffn_packed_gather = True
    layer.router_projection = lambda x: torch.zeros((x.shape[0], 2))
    layer.router = lambda logits, **_kw: SimpleNamespace(
        ids=torch.zeros((logits.shape[0], 2), dtype=torch.int32),
        weights=torch.ones((logits.shape[0], 2), dtype=torch.bfloat16),
    )

    att = torch.zeros((4, 8), dtype=torch.bfloat16)
    res = torch.zeros((4, 4, 8), dtype=torch.bfloat16)
    post = torch.zeros((4, 4), dtype=torch.float32)
    comb = torch.zeros((4, 4, 4), dtype=torch.float32)
    pre_mix = torch.zeros((4, 4), dtype=torch.float32)
    pre_out = torch.zeros((4, 4), dtype=torch.float32)
    seen_norm = []
    res_o, post_o, comb_o, ffn_sh = layer._run_ffn_hc_prepare_shard(
        att, res, post, comb, pre_mix=pre_mix, pre_out=pre_out, mask=None, num_valid_tokens=None, on_norm=seen_norm.append
    )
    assert len(calls) == 1 and calls[0][0] == "run_with_mxfp8"
    assert len(seen_norm) == 1
    assert isinstance(ffn_sh, tuple) and len(ffn_sh) == 4
    assert ffn_sh[0].dtype == torch.float8_e4m3fn and ffn_sh[1].dtype == torch.uint8


def test_fused_swiglu_up_quant_external_encoded_respects_owns_input_encoding(monkeypatch):
    """Should Fix #2 regression: external encoded excludes in_bases_nbytes from scratch_bytes, _prepare_call, _benchmark_call."""
    import torch
    from b12x.quantization import mxfp8 as b12x_mxfp8

    rows, in_f, width = 512, 256, 128

    def _fake_dense_rows_from_bases(v, sr, sm):
        return SimpleNamespace(values=v, scale_rows=sr, scale_mma=sm)

    monkeypatch.setattr(b12x_mxfp8, "dense_rows_from_bases", _fake_dense_rows_from_bases)
    monkeypatch.setattr(b12x_mxfp8, "dense_scale_storage", lambda x: x)
    monkeypatch.setattr(dense_epilogues, "_scale_mma_physical_base", lambda x: x)
    monkeypatch.setattr(dense_epilogues, "_device_sm_count", lambda dev, sess: 188)
    monkeypatch.setattr(dense_epilogues, "_swiglu_up_quant_streamk_bytes", lambda *a, **kw: 0)

    captured_requests: list = []
    captured_scratch_fn = []

    def _fake_native_plan(*, contract, query, device, scratch_bytes, materialize, compile_jobs):
        captured_scratch_fn.append(scratch_bytes)
        plan = SimpleNamespace(
            handle=99,
            selection=SimpleNamespace(config=SimpleNamespace(tactic="cutedsl_128x256_swiglu_421_dp")),
        )

        def _request(*, name, prepare_call=None, benchmark_call=None):
            req = SimpleNamespace(name=name, prepare_call=prepare_call, benchmark_call=benchmark_call)
            captured_requests.append(req)
            return req

        plan.request = _request
        return plan

    monkeypatch.setattr(dense_epilogues, "native_plan", _fake_native_plan)
    monkeypatch.setattr(dense_epilogues, "declare", lambda session, reqs: None)
    monkeypatch.setattr(dense_epilogues, "register_finalizer", lambda *a, **kw: None)

    in_shapes = b12x_mxfp8.dense_rows_storage_shapes(rows, in_f)
    out_shapes = b12x_mxfp8.dense_rows_storage_shapes(rows, width)
    out_layout = (
        (out_shapes[0], torch.float8_e4m3fn),
        (out_shapes[1], torch.uint8),
        (out_shapes[2], torch.uint8),
    )
    out_nbytes = dense_epilogues._mxfp8_activation_bases_nbytes(out_layout)

    ext_vals = torch.full(in_shapes[0], 0x55, dtype=torch.uint8).view(torch.float8_e4m3fn)
    ext_srows = torch.full(in_shapes[1], 0x22, dtype=torch.uint8)
    ext_smma = torch.full(in_shapes[2], 0x44, dtype=torch.uint8)
    ext_vals_orig = ext_vals.view(torch.uint8).clone()
    ext_smma_orig = ext_smma.clone()
    ext_encoded = _fake_dense_rows_from_bases(ext_vals, ext_srows, ext_smma)

    weight = SimpleNamespace(
        in_features=in_f,
        padded_in_features=in_f,
        out_features=2 * width,
        weight=SimpleNamespace(
            values=torch.empty((2 * width, in_f), dtype=torch.float8_e4m3fn),
            scale_rows=torch.empty((1, 2 * width, in_f // 32), dtype=torch.uint8),
            scale_mma=torch.empty((1, 2 * width // 128, in_f // 128, 32, 4, 4), dtype=torch.uint8),
        ),
    )
    source = torch.empty((rows, in_f), dtype=torch.bfloat16)
    output = torch.empty((rows, width), dtype=torch.bfloat16)
    # Tight workspace sized strictly to out_nbytes (NOT in_nbytes + out_nbytes).
    tight_ws = torch.empty((out_nbytes,), dtype=torch.uint8)

    proj = dense_epilogues.PreparedFusedMXFP8SwiGLUUpQuant(
        source,
        weight,
        output,
        width,
        session=None,
        name="test.shared.up",
        workspace=tight_ws,
        encoded=ext_encoded,
    )
    assert proj.owns_input_encoding is False
    assert proj.output_encoded_layout[1] == ((1, 1), torch.uint8)
    # scratch_bytes must exclude input bases when owns_input_encoding=False.
    assert captured_scratch_fn[0]("cutedsl_128x256_swiglu_421_dp") == out_nbytes

    # _prepare_call binds caller's ext_vals/ext_smma and slices output from tight_ws;
    # _benchmark_call isolates private trial input bases so bench_call.produce() never
    # mutates caller-owned ext_vals / ext_smma in place while still slicing output from tight_ws.
    req = captured_requests[0]
    seen_runs: list[tuple] = []

    class _FakeState:
        tactic = "cutedsl_128x256_swiglu_421_dp"

        def run(self, a_v, a_sm, w_v, w_sm, o_v, o_sm, ws):
            seen_runs.append((a_v, a_sm, o_v, o_sm, ws))

    prep_call = req.prepare_call(_FakeState())
    prep_call.run()
    bench_call = req.benchmark_call(_FakeState())
    bench_call.produce()
    bench_call.run()
    assert len(seen_runs) == 2

    p_av, p_asm, p_ov, p_osm, p_ws = seen_runs[0]
    assert p_av is ext_vals
    assert p_asm is ext_smma
    assert p_ov.untyped_storage().data_ptr() == tight_ws.untyped_storage().data_ptr()
    assert p_osm.untyped_storage().data_ptr() == tight_ws.untyped_storage().data_ptr()
    assert p_ws is None

    b_av, b_asm, b_ov, b_osm, b_ws = seen_runs[1]
    assert b_av is not ext_vals
    assert b_asm is not ext_smma
    assert torch.equal(ext_vals.view(torch.uint8), ext_vals_orig)
    assert torch.equal(ext_smma, ext_smma_orig)
    assert torch.all(b_av.view(torch.uint8) == 0x30)
    assert torch.all(b_asm == 127)
    assert b_ov.untyped_storage().data_ptr() == tight_ws.untyped_storage().data_ptr()
    assert b_osm.untyped_storage().data_ptr() == tight_ws.untyped_storage().data_ptr()
    assert b_ws is None

    # Non-shared-workspace path (workspace=None) must isolate BOTH trial input AND trial output
    # bases so bench_call.produce() mutates neither ext_* nor proj_no_ws.output_encoded_bases.
    captured_requests.clear()
    seen_runs.clear()
    proj_no_ws = dense_epilogues.PreparedFusedMXFP8SwiGLUUpQuant(
        source,
        weight,
        output,
        width,
        session=None,
        name="test.shared.up.nows",
        workspace=None,
        encoded=ext_encoded,
    )
    proj_no_ws.output_encoded_bases[0].view(torch.uint8).fill_(0x66)
    proj_no_ws.output_encoded_bases[2].fill_(0x77)
    out_v_orig = proj_no_ws.output_encoded_bases[0].view(torch.uint8).clone()
    out_sm_orig = proj_no_ws.output_encoded_bases[2].clone()
    bench_no_ws = captured_requests[0].benchmark_call(_FakeState())
    bench_no_ws.produce()
    bench_no_ws.run()
    assert len(seen_runs) == 1
    nw_av, nw_asm, nw_ov, nw_osm, _ = seen_runs[0]
    assert nw_av is not ext_vals and nw_asm is not ext_smma
    assert nw_ov is not proj_no_ws.output_encoded_bases[0]
    assert nw_osm is not proj_no_ws.output_encoded_bases[2]
    assert torch.equal(ext_vals.view(torch.uint8), ext_vals_orig)
    assert torch.equal(ext_smma, ext_smma_orig)
    assert torch.equal(proj_no_ws.output_encoded_bases[0].view(torch.uint8), out_v_orig)
    assert torch.equal(proj_no_ws.output_encoded_bases[2], out_sm_orig)


def test_streamk_override_missing_fallback_and_concurrent_shared_finish_guard(monkeypatch):
    """#511 Should Fix #5 regression: missing Stream-K override kwargs and ConcurrentSharedExpert.finish stream guard."""
    import torch
    import b12x._lib.dense_gemm._prefill_128x256 as p128_mod
    import b12x._lib.dense_gemm.config as dg_cfg

    from hyperflare_recipes.components import expert_overlap

    monkeypatch.setattr(dg_cfg, "_prefill_128x256_v15_enabled", lambda: True)
    monkeypatch.setattr(dg_cfg, "_prefill_128x256_streamk_enabled", lambda: True)
    monkeypatch.setattr(p128_mod, "streamk_required_bytes", lambda *a, **kw: 256)

    # Simulate an older b12x lacking prefill_streamk / use_streamk overrides.
    monkeypatch.setattr(dense_epilogues, "_dense_gemm_supports_prefill_streamk_override", lambda: False)
    monkeypatch.setattr(dense_epilogues, "_swiglu_up_quant_supports_streamk_override", lambda: False)

    # DP tactics must NOT claim 0 Stream-K bytes when override param is absent and streamk is enabled.
    assert (
        dense_epilogues._swiglu_down_dp_streamk_bytes(
            1024, 5120, 768, 188, "cutedsl_128x256_k64_v15_241_dp"
        )
        == 256
    )
    assert (
        dense_epilogues._swiglu_up_quant_streamk_bytes(
            1024, 768, 5120, 188, tactic="cutedsl_128x256_swiglu_421_dp"
        )
        == 256
    )
    q_down = dense_epilogues.FusedSwiGLUDownDPQuery(
        rows=1024, width=768, padded_k=768, out_features=5120,
        limit_finite=False, limit=0.0, round_silu=False, clamp_after_silu=False,
        swiglu_alpha=1.0, swiglu_beta=0.0, residual_capable=False,
    )
    assert "cutedsl_128x256_k64_v15_241_dp" not in dense_epilogues._fused_swiglu_down_dp_tactics(q_down)
    q_up = dense_epilogues.FusedMXFP8SwiGLUUpQuantQuery(
        rows=1024, in_features=5120, width=768,
        limit_finite=False, limit=0.0, round_silu=False, clamp_after_silu=False,
        swiglu_alpha=1.0, swiglu_beta=0.0,
    )
    assert "cutedsl_128x256_swiglu_421_dp" not in dense_epilogues._fused_swiglu_up_quant_tactics(q_up)

    # ConcurrentSharedExpert.finish must reject split_phase handles before start_down() and wait on
    # down_stream_handle after start_down().
    cs = object.__new__(expert_overlap.ConcurrentSharedExpert)
    cs.outputs = None
    cs.weights = [torch.zeros((2, 2))]
    cs.scales = [None]
    cs.gains = [None]
    cs.activation_scales = [None]
    cs.scale_kinds = [0]
    cs.plans = [1, 2, 0]
    cs.activation = "swiglu"
    cs.limit = float("inf")
    cs.round_silu = False
    cs.stream_handle = 111
    cs.down_stream_handle = 222
    cs.launch_order = 0
    cs.encoding_offsets = [0, 0, 0]
    cs.quantizers = [0, 0]
    cs.streamk_offset = 0
    cs.streamk_nbytes = 0

    src = torch.zeros((2, 2))
    out2 = torch.zeros((2, 2))
    pending = expert_overlap.PendingSharedExpert(
        source=src,
        outputs=[torch.zeros((1, 1)), torch.zeros((1, 1)), out2],
        workspace=torch.zeros((16,), dtype=torch.uint8),
        encoded=[],
        external_encoded=[],
        split_phase=True,
    )
    with pytest.raises(ValueError, match="before start_down"):
        cs.finish(pending, torch.zeros((2, 2)))

    recorded_wait: list[int] = []
    monkeypatch.setattr(
        expert_overlap,
        "_start_shared_expert_down",
        lambda *args, **kw: None,
    )
    monkeypatch.setattr(
        expert_overlap,
        "_join_shared_expert",
        lambda *args, **kw: recorded_wait.append(int(args[13])),
    )
    cs.start_down(pending)
    res = cs.finish(pending, torch.zeros((2, 2)))
    assert res is out2
    assert recorded_wait == [222]


def test_collective_reserve_sms_clamps_for_small_sm_devices(monkeypatch):
    """Nit #1 regression: moe_reserve_sms clamps cleanly against device SM count on MIG/small GPUs."""
    import torch

    from hyperflare_recipes.recipes.deepseek41 import decoder as ds41_decoder

    fake_cuda_dev = SimpleNamespace(type="cuda", index=0)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _dev: SimpleNamespace(multi_processor_count=4),
    )
    assert ds41_decoder._collective_reserve_sms(None, moe_reserve_sms=6, device=fake_cuda_dev) == 3

    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _dev: SimpleNamespace(multi_processor_count=188),
    )
    assert ds41_decoder._collective_reserve_sms(None, moe_reserve_sms=6, device=fake_cuda_dev) == 6


def test_prepared_layer_row_shard_roce_declares_ffn_hc_mhc_exactly_once(monkeypatch):
    """Round-3 Blocker #1: row_shard_roce PreparedLayer declares PreparedMHC exactly once for .ffn_hc."""
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.deepseek41 import decoder as ds41_decoder

    mhc_calls: list[tuple[str, object]] = []

    class _StubMHC:
        def __init__(self, *args, name="", **kw):
            self.name = name
            self.emit_mxfp8 = bool(kw.get("emit_mxfp8", False))
            self.write_bf16 = bool(kw.get("write_bf16", True))
            mhc_calls.append((name, self))

        def functional(self, *args, **kw):
            return self

    def _stub_comp(*_a, **kw):
        return SimpleNamespace(
            name=kw.get("name"),
            plan=None,
            single=True,
            functional=lambda *_fa, **_fkw: None,
        )

    monkeypatch.setattr(ds41_decoder, "PreparedMHC", _StubMHC)
    monkeypatch.setattr(ds41_decoder, "PreparedMHCPost", _stub_comp)
    monkeypatch.setattr(ds41_decoder, "PreparedAttention", lambda *a, **kw: SimpleNamespace(kv_ready_before_pdl=False))
    monkeypatch.setattr(ds41_decoder, "PreparedReduceScatter", _stub_comp)
    monkeypatch.setattr(ds41_decoder, "PreparedGatherShards", _stub_comp)
    monkeypatch.setattr(ds41_decoder, "UnquantizedProjection", _stub_comp)
    monkeypatch.setattr(ds41_decoder, "PreparedRouter", _stub_comp)
    monkeypatch.setattr(ds41_decoder, "PreparedRoutedExperts", _stub_comp)
    monkeypatch.setattr(
        ds41_decoder,
        "PreparedMLP",
        lambda *a, **kw: SimpleNamespace(
            supports_residual=False,
            activation_plan=None,
            up_projection=SimpleNamespace(plan=None, is_fused_swiglu_up_quant=False),
            down_projection=SimpleNamespace(plan=None, is_fused_swiglu_down=False, use_dp_contract=False),
            functional=lambda *_fa, **_fkw: None,
        ),
    )
    monkeypatch.setattr(ds41_decoder, "PreparedAllReduce", _stub_comp)
    monkeypatch.setattr(ds41_decoder, "register_finalizer", lambda *a, **kw: None)
    monkeypatch.setattr(ds41_decoder, "_roce_reserve_sms", lambda _rt: 0)
    monkeypatch.setattr(ds41_decoder.collectives, "_roce", lambda _rt: True)
    import b12x.norm.mhc as b12x_mhc

    monkeypatch.setattr(b12x_mhc, "supports_split_lagged", lambda *a, **kw: False)

    tokens, hidden, top_k = 12, 64, 2
    dev = torch.device("cpu")

    class _FakeMHCScratch:
        def __init__(self, n: int):
            self.normalized = torch.zeros((n, hidden), dtype=torch.bfloat16, device=dev)
            self.residual = torch.zeros((n, 4, hidden), dtype=torch.bfloat16, device=dev)
            self.post = torch.zeros((n, 4), dtype=torch.float32, device=dev)
            self.comb = torch.zeros((n, 4, 4), dtype=torch.float32, device=dev)

        def rows(self, n: int):
            return _FakeMHCScratch(n)

    class _FakeRouterScratch:
        def __init__(self, n: int):
            self.ids = torch.zeros((n, top_k), dtype=torch.int32, device=dev)
            self.weights = torch.zeros((n, top_k), dtype=torch.float32, device=dev)

        def rows(self, n: int):
            return _FakeRouterScratch(n)

    scratch = SimpleNamespace(
        residual=torch.zeros((tokens, 4, hidden), dtype=torch.bfloat16, device=dev),
        engram_residual=torch.zeros((tokens, 4, hidden), dtype=torch.bfloat16, device=dev),
        attention_hc=_FakeMHCScratch(tokens),
        ffn_hc=_FakeMHCScratch(tokens),
        attention=SimpleNamespace(output=torch.zeros((tokens, hidden), dtype=torch.bfloat16, device=dev)),
        attention_output=torch.zeros((tokens, hidden), dtype=torch.bfloat16, device=dev),
        mlp_partial=torch.zeros((tokens, hidden), dtype=torch.bfloat16, device=dev),
        mlp_output=torch.zeros((tokens, hidden), dtype=torch.bfloat16, device=dev),
        router_logits=torch.zeros((tokens, 8), dtype=torch.float32, device=dev),
        router=_FakeRouterScratch(tokens),
        shared=SimpleNamespace(
            gate_up=torch.zeros((tokens, 2 * hidden), dtype=torch.bfloat16, device=dev),
            intermediate=torch.zeros((tokens, hidden), dtype=torch.bfloat16, device=dev),
            output=torch.zeros((tokens, hidden), dtype=torch.bfloat16, device=dev),
        ),
        routed=torch.zeros((tokens, hidden), dtype=torch.bfloat16, device=dev),
        pre_mix=torch.zeros((tokens, 4), dtype=torch.float32, device=dev),
        attn_mix=torch.zeros((tokens, 4), dtype=torch.float32, device=dev),
    )
    weights = SimpleNamespace(
        config=SimpleNamespace(
            text={
                "rms_norm_eps": 1e-6,
                "hc_eps": 1e-6,
                "hc_sinkhorn_iters": 1,
                "scoring_func": "sqrtsoftplus",
                "norm_topk_prob": True,
                "routed_scaling_factor": 1.0,
                "swiglu_limit": 7.0,
            }
        ),
        engram=None,
        attention={},
        residual={
            "attn_norm.weight": torch.ones((hidden,), dtype=torch.bfloat16, device=dev),
            "ffn_norm.weight": torch.ones((hidden,), dtype=torch.bfloat16, device=dev),
            "hc_attn_fn": torch.zeros((24, 4 * hidden), dtype=torch.float32, device=dev),
            "hc_attn_scale": torch.ones((3,), dtype=torch.float32, device=dev),
            "hc_attn_base": torch.zeros((24,), dtype=torch.float32, device=dev),
            "hc_ffn_fn": torch.zeros((24, 4 * hidden), dtype=torch.float32, device=dev),
            "hc_ffn_scale": torch.ones((3,), dtype=torch.float32, device=dev),
            "hc_ffn_base": torch.zeros((24,), dtype=torch.float32, device=dev),
        },
        experts=SimpleNamespace(
            router=torch.zeros((8, hidden), dtype=torch.bfloat16, device=dev),
            correction=torch.zeros((8,), dtype=torch.float32, device=dev),
            vision_correction=None,
            experts=SimpleNamespace(plan=None),
            shared=SimpleNamespace(gate_up=object(), down=object()),
        ),
    )
    metadata = SimpleNamespace(
        positions=torch.arange(tokens, dtype=torch.int32, device=dev),
        token_ids=torch.zeros((tokens,), dtype=torch.int32, device=dev),
        live_counts=torch.tensor([tokens], dtype=torch.int32, device=dev),
    )
    workspace = SimpleNamespace(overlap=False)
    pol = DeepSeek41TP3Policy.resolve(world_size=3, is_roce=True, row_shard_prefill=True)

    layer = ds41_decoder.PreparedLayer(
        index=1,
        weights=weights,
        tables=None,
        scratch=scratch,
        metadata=metadata,
        pool=SimpleNamespace(config=weights.config),
        rotary=None,
        shard=TensorParallelShard(0, 3),
        mode="prefill",
        runtime=SimpleNamespace(),
        coordinator=None,
        session=None,
        name="prefill.layer1",
        workspace=workspace,
        carry=False,
        defer_post=False,
        row_shard_roce=True,
        policy=pol,
    )
    ffn_hc_decls = [inst for nm, inst in mhc_calls if nm == "prefill.layer1.ffn_hc"]
    assert len(ffn_hc_decls) == 1
    assert layer.ffn_hc is ffn_hc_decls[0]


def test_unified_export_entries_strips_row_shard_weights_for_offload_child(tmp_path):
    """Round-3 Blocker #2: unified --enable-offload strips --row-shard-weights on offloaded child entries so validate() succeeds."""
    from ignition.cli import export_option_arities, parse_args, preparation
    from ignition.cli.serve import _rewrite_export_argv
    from ignition.parameters import ParameterContext, explicit_flags_from_args
    from hyperflare_recipes.recipes import recipes as all_recipes, resolve as resolve_model

    model = resolve_model("deepseek-v4.1-flash")
    raw_argv = [
        "export",
        "deepseek-v4.1-flash",
        "--enable-offload",
        "--row-shard-prefill",
        "--row-shard-attention",
        "--row-shard-weights",
        "tp3_thermal_mild",
    ]
    args = parse_args(raw_argv, recipes=all_recipes())
    resolved = preparation.resolve_parameters(model, args, None, world_size=3, command="export")
    ctx = ParameterContext(
        recipe=model.recipe,
        checkpoint=model.checkpoint,
        root=resolved,
        defaults=model.recipe.parameters,
        gpus=(SimpleNamespace(capability=(12, 0), total_bytes=96 << 30),) * 3,
        world_size=3,
        explicit_flags=explicit_flags_from_args(args),
        command="export",
    )
    entries = resolved.unified_export_entries(ctx, kernel_cache=tmp_path / "k")
    assert entries is not None and [e.label for e in entries] == ["resident", "offload"]
    res_entry, off_entry = entries

    # Offloaded child clears row_shard_weights and strips --row-shard-weights; resident retains it.
    assert off_entry.parameters.row_shard_prefill is False
    assert off_entry.parameters.row_shard_attention is False
    assert off_entry.parameters.row_shard_weights is None
    assert "--row-shard-weights" in off_entry.strip_flags
    assert res_entry.parameters.row_shard_prefill is True
    assert res_entry.parameters.row_shard_attention is True
    assert res_entry.parameters.row_shard_weights == "tp3_thermal_mild"

    # Rewritten child argvs parse, resolve, and pass validate() on both TP1 offload and TP3 resident.
    arities = {**export_option_arities(), **getattr(args, "_option_arities", {})}
    for entry, world in ((off_entry, 1), (res_entry, 3)):
        child_argv = _rewrite_export_argv(
            raw_argv,
            arities=arities,
            strip_flags=entry.strip_flags,
            extra_args=entry.extra_args,
            destination=tmp_path / f"out-{entry.label}",
        )
        if entry.label == "offload":
            assert "--row-shard-weights" not in child_argv
            assert "tp3_thermal_mild" not in child_argv
        child_args = parse_args(child_argv, recipes=all_recipes())
        child_resolved = preparation.resolve_parameters(
            model, child_args, None, world_size=world, command="export",
        )
        child_ctx = ParameterContext(
            recipe=model.recipe,
            checkpoint=model.checkpoint,
            root=child_resolved,
            defaults=model.recipe.parameters,
            gpus=(SimpleNamespace(capability=(12, 0), total_bytes=96 << 30),) * world,
            world_size=world,
            explicit_flags=explicit_flags_from_args(child_args),
            command="export",
        )
        child_resolved.validate(child_ctx)
        assert child_resolved.row_shard_weights == entry.parameters.row_shard_weights


def test_functional_fused_swiglu_up_quant_and_concurrent_shared_fill_mtail_127(monkeypatch):
    """Round-3 Should Fix #1: functional PreparedFusedMXFP8SwiGLUUpQuant & ConcurrentSharedExpert initialize M-tail scale_mma to UE8M0 127 when rows % 128 != 0."""
    from hyperflare_recipes.components import dense_epilogues, expert_overlap

    rows, hidden, inter = 600, 128, 128  # 600 % 128 != 0 -> padded M-tail rows exist
    m_tiles = (rows + 127) // 128
    k_tiles = inter // 128
    out_mma_shape = (1, m_tiles, k_tiles, 32, 4, 4)

    # 1) PreparedFusedMXFP8SwiGLUUpQuant functional mode (__call__).
    recorded_mma: list[torch.Tensor] = []
    monkeypatch.setattr(
        dense_epilogues,
        "_mxfp8_swiglu_up_quant_op",
        lambda a_v, a_s, b_v, b_s, out_v, out_s, ws, handle: recorded_mma.append(out_s.clone()),
    )
    monkeypatch.setattr(dense_epilogues, "supports_swiglu_quant_mtail_127", lambda: False)

    op = object.__new__(dense_epilogues.PreparedFusedMXFP8SwiGLUUpQuant)
    op._is_functional = True
    op.quantizer_plan = None
    op.input_encoded_bases = None
    op.output_encoded_layout = (
        ((rows, inter), torch.float8_e4m3fn),
        ((1, 1), torch.uint8),
        (out_mma_shape, torch.uint8),
    )
    op.workspace_nbytes = 64
    op.parts = (torch.empty((1,), dtype=torch.uint8), torch.empty((1,), dtype=torch.uint8))
    op.plan = SimpleNamespace(handle=1)

    src = torch.zeros((rows, hidden), dtype=torch.bfloat16)
    in_bases = (
        torch.zeros((rows, hidden), dtype=torch.float8_e4m3fn),
        torch.zeros((1, 1), dtype=torch.uint8),
        torch.zeros((1, m_tiles, hidden // 128, 32, 4, 4), dtype=torch.uint8),
    )
    out_v, out_srows, out_smma = op(src, encoded_bases=in_bases)
    assert out_v.shape == (rows, inter)
    assert out_srows.shape == (1, 1)
    assert len(recorded_mma) == 1
    assert torch.all(recorded_mma[0] == 127)
    assert torch.all(out_smma == 127)

    # When hardware kernel fills M-tail internally, allocate_mxfp8_activation_bases receives fill_mtail=False.
    fill_flags: list[bool] = []
    orig_alloc = dense_epilogues.allocate_mxfp8_activation_bases

    def _spy_alloc(layout, r, dev, *, fill_mtail=True):
        fill_flags.append(bool(fill_mtail))
        return orig_alloc(layout, r, dev, fill_mtail=fill_mtail)

    monkeypatch.setattr(dense_epilogues, "allocate_mxfp8_activation_bases", _spy_alloc)
    monkeypatch.setattr(dense_epilogues, "supports_swiglu_quant_mtail_127", lambda: True)
    op(src, encoded_bases=in_bases)
    assert fill_flags == [False]

    # 2) ConcurrentSharedExpert._finalize_functional sets fused_down_layout for _fused_swiglu_up_quant,
    #    and start_up() initializes M-tail scale_mma to 127 when not supports_swiglu_quant_mtail_127().
    monkeypatch.setattr(expert_overlap, "supports_swiglu_quant_mtail_127", lambda: False)
    down_layout = (
        ((rows, inter), torch.float8_e4m3fn),
        ((1, rows, inter // 32), torch.uint8),
        (out_mma_shape, torch.uint8),
    )
    cs = expert_overlap.ConcurrentSharedExpert.__new__(expert_overlap.ConcurrentSharedExpert)
    cs.outputs = None
    cs._defer_launch = False
    cs._fused_swiglu_up_quant = True
    cs.accept_external_encoded = True
    cs.stage_strided_external_a = False
    cs.fused_down_layout = None
    cs.encoded_layouts = []
    cs.encoding_offsets = [0, 0]
    cs.quantizers = [0, 0]
    cs.weights = [None, None]
    cs.scales = [None, None]
    cs.gains = [None, None]
    cs.activation_scales = [None, None]
    cs.scale_kinds = [0, 0]
    cs.plans = [1, 2, 0]
    cs.output_layouts = [
        ((1, 1), (1, 1), torch.float32),
        ((1, 1), (1, 1), torch.float32),
        ((rows, hidden), (hidden, 1), torch.bfloat16),
    ]
    cs.stream_handle = 0
    cs.streamk_offset = 0
    cs.streamk_nbytes = 0
    up_proj = SimpleNamespace(
        is_fused_swiglu_up_quant=True,
        quantizer_plan=None,
        parts=(torch.zeros((1,)), torch.zeros((1,))),
        streamk_nbytes=0,
        input_encoded_layout=(((rows, hidden), torch.float8_e4m3fn),),
        handle=1,
    )
    down_proj = SimpleNamespace(
        is_fused_swiglu_up_quant=False,
        is_fused_swiglu_down=False,
        encoded_layout=down_layout,
        parts=(torch.zeros((1,)), torch.zeros((1,))),
        plan=SimpleNamespace(memory_requirements=lambda: SimpleNamespace(scratch_nbytes=64), handle=2),
    )
    cs.mlp = SimpleNamespace(
        up_projection=up_proj,
        down_projection=down_proj,
        gate=None,
        up=None,
        down=None,
    )
    cs.source = src
    cs.projections = [up_proj, down_proj]
    cs.up_projection = up_proj
    cs.down_projection = down_proj
    cs.arena = None
    cs.parallel_plans = ()
    cs.scratch = SimpleNamespace(gate=torch.zeros((1, 1)), up=torch.zeros((1, 1)), output=torch.zeros((rows, hidden), dtype=torch.bfloat16))
    cs._finalize_functional()
    assert cs.fused_up_layout is None
    assert cs.fused_down_layout is not None
    off, saved_layout = cs.fused_down_layout
    assert off == 0
    assert saved_layout == (down_layout[0], ((1, 1), torch.uint8), down_layout[2])

    captured_enc: list[list[torch.Tensor]] = []
    monkeypatch.setattr(
        expert_overlap,
        "_start_shared_expert_up_preencoded",
        lambda *args: captured_enc.append(list(args[13])),
    )
    monkeypatch.setattr(expert_overlap, "order_barrier", lambda *a, **kw: None)
    pending = cs.start_up(src, encoded_bases=in_bases)
    assert len(captured_enc) == 1
    assert torch.all(captured_enc[0][off + 2] == 127)
    assert torch.all(pending.encoded[off + 2] == 127)

    # 3) ConcurrentSharedExpert with projection-owned input quantization
    #    (quantizer_plan is not None, accept_external_encoded=False) at rows=520:
    #    both start() and start_up() fill BOTH encoded[2] (input scale_mma M-tail)
    #    and encoded[5] (output scale_mma M-tail) with UE8M0 127.
    rows_own = 520  # 520 % 128 == 8 != 0 -> padded M-tail rows exist
    m_tiles_own = (rows_own + 127) // 128
    in_mma_shape_own = (1, m_tiles_own, hidden // 128, 32, 4, 4)
    out_mma_shape_own = (1, m_tiles_own, inter // 128, 32, 4, 4)
    in_layout_own = (
        ((rows_own, hidden), torch.float8_e4m3fn),
        ((1, rows_own, hidden // 32), torch.uint8),
        (in_mma_shape_own, torch.uint8),
    )
    down_layout_own = (
        ((rows_own, inter), torch.float8_e4m3fn),
        ((1, rows_own, inter // 32), torch.uint8),
        (out_mma_shape_own, torch.uint8),
    )
    src_own = torch.zeros((rows_own, hidden), dtype=torch.bfloat16)

    cs_own = expert_overlap.ConcurrentSharedExpert.__new__(expert_overlap.ConcurrentSharedExpert)
    cs_own.outputs = None
    cs_own._defer_launch = False
    cs_own.launch_order = 0
    cs_own._fused_swiglu_up_quant = True
    cs_own.accept_external_encoded = False
    cs_own.stage_strided_external_a = False
    cs_own.fused_up_layout = None
    cs_own.fused_down_layout = None
    cs_own.encoded_layouts = []
    cs_own.encoding_offsets = [0, 0]
    cs_own.quantizers = [0, 0]
    cs_own.weights = [None, None]
    cs_own.scales = [None, None]
    cs_own.gains = [None, None]
    cs_own.activation_scales = [None, None]
    cs_own.scale_kinds = [0, 0]
    cs_own.plans = [1, 2, 0]
    cs_own.activation = "swiglu"
    cs_own.limit = None
    cs_own.round_silu = True
    cs_own.swiglu_alpha = 1.0
    cs_own.swiglu_beta = 0.0
    cs_own.output_layouts = [
        ((1, 1), (1, 1), torch.float32),
        ((1, 1), (1, 1), torch.float32),
        ((rows_own, hidden), (hidden, 1), torch.bfloat16),
    ]
    cs_own.stream_handle = 0
    cs_own.streamk_offset = 0
    cs_own.streamk_nbytes = 0
    up_proj_own = SimpleNamespace(
        is_fused_swiglu_up_quant=True,
        quantizer_plan=SimpleNamespace(handle=77),
        parts=(torch.zeros((1,)), torch.zeros((1,))),
        streamk_nbytes=0,
        input_encoded_layout=in_layout_own,
        handle=1,
    )
    down_proj_own = SimpleNamespace(
        is_fused_swiglu_up_quant=False,
        is_fused_swiglu_down=False,
        encoded_layout=down_layout_own,
        parts=(torch.zeros((1,)), torch.zeros((1,))),
        plan=SimpleNamespace(memory_requirements=lambda: SimpleNamespace(scratch_nbytes=64), handle=2),
    )
    cs_own.mlp = SimpleNamespace(
        up_projection=up_proj_own,
        down_projection=down_proj_own,
        gate=None,
        up=None,
        down=None,
    )
    cs_own.source = src_own
    cs_own.projections = [up_proj_own, down_proj_own]
    cs_own.up_projection = up_proj_own
    cs_own.down_projection = down_proj_own
    cs_own.arena = None
    cs_own.parallel_plans = ()
    cs_own._finalize_functional()

    assert cs_own.fused_up_layout == (0, in_layout_own)
    assert cs_own.fused_down_layout == (3, (down_layout_own[0], ((1, 1), torch.uint8), down_layout_own[2]))
    assert cs_own.quantizers[0] == 77
    assert cs_own.encoding_offsets == [0, 3, 6]

    captured_up_own: list[list[torch.Tensor]] = []
    captured_start_own: list[list[torch.Tensor]] = []
    monkeypatch.setattr(
        expert_overlap,
        "_start_shared_expert_up",
        lambda *args: captured_up_own.append(list(args[12])),
    )
    monkeypatch.setattr(
        expert_overlap,
        "_start_shared_expert",
        lambda *args: captured_start_own.append(list(args[14])),
    )

    pending_up_own = cs_own.start_up(src_own)
    assert len(captured_up_own) == 1
    assert len(captured_up_own[0]) == 6
    assert torch.all(captured_up_own[0][2] == 127)
    assert torch.all(captured_up_own[0][5] == 127)
    assert torch.all(pending_up_own.encoded[2] == 127)
    assert torch.all(pending_up_own.encoded[5] == 127)

    pending_start_own = cs_own.start(src_own)
    assert len(captured_start_own) == 1
    assert len(captured_start_own[0]) == 6
    assert torch.all(captured_start_own[0][2] == 127)
    assert torch.all(captured_start_own[0][5] == 127)
    assert torch.all(pending_start_own.encoded[2] == 127)
    assert torch.all(pending_start_own.encoded[5] == 127)

    # When rows % 128 == 0 or supports_swiglu_quant_mtail_127() is True, skip mtail fills.
    alloc_calls: list[int] = []
    monkeypatch.setattr(
        expert_overlap,
        "allocate_mxfp8_activation_bases",
        lambda layout, r, dev, *, fill_mtail=True: (
            alloc_calls.append(r) or orig_alloc(layout, r, dev, fill_mtail=fill_mtail)
        ),
    )
    cs_own.start_up(torch.zeros((512, hidden), dtype=torch.bfloat16))
    cs_own.start(torch.zeros((512, hidden), dtype=torch.bfloat16))
    assert alloc_calls == []
    monkeypatch.setattr(expert_overlap, "supports_swiglu_quant_mtail_127", lambda: True)
    cs_own.start_up(src_own)
    cs_own.start(src_own)
    assert alloc_calls == []


def test_unswizzle_smma_to_srows_roundtrip_cpu():
    """Round-4 Should Fix #2: CPU round-trip and Triton-index reference parity for _unswizzle_smma_to_srows."""
    from hyperflare_recipes.components.mhc_overlap import pack_mxfp8_scale_mma
    from hyperflare_recipes.recipes.deepseek41.decoder import _unswizzle_smma_to_srows

    gen = torch.Generator(device="cpu").manual_seed(2026)
    for hidden in (256, 640, 5120):
        k_tiles = hidden // 128
        for rows in (128, 256, 512):
            m_tiles = rows // 128
            srows = torch.randint(0, 256, (rows, hidden // 32), dtype=torch.uint8, generator=gen)
            smma = pack_mxfp8_scale_mma(srows, hidden)

            # 1) Default allocated destination matches original row-major scales bit-for-bit.
            recovered = _unswizzle_smma_to_srows(smma)
            assert recovered.shape == (1, rows, hidden // 32)
            assert torch.equal(recovered.squeeze(0), srows)

            # 2) Pre-allocated destination buffer also matches bit-for-bit.
            dst = torch.zeros_like(recovered)
            out = _unswizzle_smma_to_srows(smma, dst)
            assert out is dst
            assert torch.equal(dst.squeeze(0), srows)

            # 3) Explicit int32 index-mapping reference matching _unswizzle_smma_to_srows_kernel exactly.
            smma_i32 = smma.contiguous().view(-1).view(torch.int32)
            ref_i32 = torch.empty((rows, k_tiles), dtype=torch.int32)
            lg = torch.arange(128, dtype=torch.int64)
            lane = lg // 4
            g = lg - lane * 4
            kt = torch.arange(k_tiles, dtype=torch.int64)
            for mt in range(m_tiles):
                src_off = (mt * k_tiles + kt[:, None]) * 128 + lg[None, :]
                v_t = smma_i32[src_off].transpose(0, 1)
                row = mt * 128 + g * 32 + lane
                ref_i32[row[:, None], kt[None, :]] = v_t
            assert torch.equal(ref_i32.view(torch.uint8), srows)


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires FLARE_RUN_CUDA_TESTS=1 and a CUDA device",
)
def test_unswizzle_smma_to_srows_roundtrip_cuda():
    """Round-4 Should Fix #2: GPU Triton kernel round-trip and CPU-vs-GPU parity for _unswizzle_smma_to_srows."""
    from hyperflare_recipes.components.mhc_overlap import pack_mxfp8_scale_mma
    from hyperflare_recipes.recipes.deepseek41.decoder import _unswizzle_smma_to_srows

    gen = torch.Generator(device="cpu").manual_seed(4048)
    for hidden in (256, 640, 5120):
        for rows in (128, 256, 512):
            srows_cpu = torch.randint(0, 256, (rows, hidden // 32), dtype=torch.uint8, generator=gen)
            srows_gpu = srows_cpu.cuda()
            smma_gpu = pack_mxfp8_scale_mma(srows_gpu, hidden)

            out_gpu = _unswizzle_smma_to_srows(smma_gpu)
            assert torch.equal(out_gpu.squeeze(0), srows_gpu)
            assert torch.equal(out_gpu.cpu(), _unswizzle_smma_to_srows(smma_gpu.cpu()))

            dst_gpu = torch.zeros_like(out_gpu)
            assert _unswizzle_smma_to_srows(smma_gpu, dst_gpu) is dst_gpu
            assert torch.equal(dst_gpu.squeeze(0), srows_gpu)


def test_prepared_compressor_fuse_vg_requires_loader_prefused_vg(monkeypatch):
    """Round-4 Subtract #2: PreparedCompressor(fuse_vg=True) fails fast without weights['vg'] and never mutates weights."""
    from types import MappingProxyType

    monkeypatch.setattr(ds41_attention, "_ratio2_supports_strided_vg", lambda: True)
    monkeypatch.setattr(
        ds41_attention,
        "UnquantizedProjection",
        lambda src, w, dst, **_kw: SimpleNamespace(
            weight=w,
            functional=lambda **_fkw: SimpleNamespace(weight=w),
        ),
    )
    monkeypatch.setattr(ds41_attention, "record_numeric_tensor", lambda _t: None)
    monkeypatch.setattr(ds41_attention, "register_finalizer", lambda *a, **kw: None)
    monkeypatch.setattr(ds41_attention, "declare", lambda *a, **kw: None)
    monkeypatch.setattr(
        ds41_attention,
        "mla_compress",
        SimpleNamespace(
            Caps=lambda **kw: SimpleNamespace(**kw),
            plan=lambda _caps: SimpleNamespace(request=lambda **kw: SimpleNamespace(**kw)),
        ),
    )

    hidden = 64
    tokens = 64
    src = torch.zeros((tokens, hidden), dtype=torch.bfloat16)
    slots = torch.zeros((tokens,), dtype=torch.int64)
    meta = SimpleNamespace(
        query_start_loc=torch.tensor([0, tokens], dtype=torch.int32),
        starts=torch.zeros((1,), dtype=torch.int32),
        live_counts=torch.tensor([tokens], dtype=torch.int32),
    )
    pool = SimpleNamespace(
        config=SimpleNamespace(
            text={
                "compress_ratios": {0: 2},
                "rms_norm_eps": 1e-6,
            }
        ),
        region=lambda _key: torch.zeros((1, 512), dtype=torch.bfloat16),
    )
    values_w = torch.zeros((512, hidden), dtype=torch.bfloat16)
    gates_w = torch.zeros((512, hidden), dtype=torch.bfloat16)
    norm_w = torch.ones((512,), dtype=torch.float32)

    # Missing pre-fused "vg" fails fast instead of lazily allocating/mutating weights.
    weights_missing_vg = {"values": values_w, "gates": gates_w, "norm": norm_w}
    with pytest.raises(ValueError, match="requires pre-fused weights\\['vg'\\]"):
        ds41_attention.PreparedCompressor(
            0,
            weights_missing_vg,
            src,
            meta,
            pool,
            slots,
            session=None,
            name="test.comp",
            strided_compressor_gemm=True,
        )
    assert "vg" not in weights_missing_vg

    # Immutable Mapping with pre-fused "vg" succeeds without mutating or duplicating weights.
    vg_w = torch.cat((values_w, gates_w), dim=0).contiguous()
    ro_weights = MappingProxyType({"vg": vg_w, "values": vg_w[:512], "gates": vg_w[512:], "norm": norm_w})
    comp = ds41_attention.PreparedCompressor(
        0,
        ro_weights,
        src,
        meta,
        pool,
        slots,
        session=None,
        name="test.comp",
        strided_compressor_gemm=True,
    )
    assert comp.fuse_vg is True
    assert comp.project_vg.weight is vg_w
    assert comp.project_values is None
    assert comp.project_gates is None


def test_row_shard_encoder_tail_stage_sig_includes_boundary_and_dsa_max_kv_len():
    """Round-4 Should Fix #1: enc_tail_sig differentiates boundary_fifo_pack, l19_epilogue_overlap, mhc_b_half, and dsa_max_kv_len."""

    def _tail_key(
        *,
        boundary_fifo_pack: bool = False,
        l19_epilogue_overlap: bool = False,
        mhc_b_half: object | None = None,
        dsa_max_kv_len: int = 0,
    ) -> str:
        layer_proto = SimpleNamespace(
            row_shard_dma=True,
            pipelined_ffn=True,
            pipelined_attn="full",
            pipelined_attn_hc=True,
            defer_mlp_b=False,
            pace_mlp_b=False,
            pace_mlp_b_zero_copy=False,
            cr_mlp_1a=None,
            cr_mlp_1b=None,
            engram=None,
            next_is_engram=False,
            policy=None,
            ffn_direct_dst_ag=False,
            ffn_packed_gather=False,
            ffn_hc=None,
            attention_hc=None,
            attention=None,
            shared=None,
            concurrent_shared=None,
            experts=None,
            post=None,
            dsa_r2_hoist_kva_opt=False,
            _preinit_scatter_requested=False,
            _strided_ffn_a_requested=False,
        )
        boundary = SimpleNamespace(
            shard_csa1=False,
            val_uses_separate_dma=False,
            boundary_fifo_pack=boundary_fifo_pack,
            l19_epilogue_overlap=l19_epilogue_overlap,
            mhc_b_half=mhc_b_half,
        )
        decoder = SimpleNamespace(
            encoder_only=True,
            row_shard_dma=True,
            row_shard_attention=True,
            shard_tokens=1024,
            half_tokens=3072,
            world_size=3,
            layers=(layer_proto, layer_proto),
            encoder_boundary=boundary,
            dsa_max_kv_len=dsa_max_kv_len,
            weight_gather=None,
            engram_consumers={},
            ffn_engram_overlaps={},
            ffn_proj_weight_overlaps={},
            ffn_engram_blk0_prefetches={},
            engram_projects={},
            vision=None,
            table_requests=SimpleNamespace(lookahead_inputs=None),
            weights=SimpleNamespace(config=SimpleNamespace(decoder_start=20, hidden_size=5120)),
        )
        gen = SimpleNamespace(
            decoder=decoder,
            validation=None,
            completion=None,
            _rows=1,
            sequence=None,
            sample=False,
            batch=SimpleNamespace(requests=SimpleNamespace(grammar_delivery=None)),
        )
        fwd = object.__new__(ds41_staged.StagedRowShardPrefillForward)
        fwd.forward = gen
        fwd._name = "terminal_prefill6144"
        fwd._policy = SimpleNamespace(prefill=SimpleNamespace(staged_row_shard_max_tokens=6144))
        fwd._meta_layout = SimpleNamespace(
            device=torch.device("cpu"),
            tokens=6144,
            rows=1,
            tensor_count=1,
            has_steering_scale=False,
            specs=lambda: (ds41_staged.StageTensorSpec((1,), torch.int32, torch.device("cpu")),),
        )
        fwd._geom_layout = SimpleNamespace(
            tensor_count=1,
            has_image_mask=False,
            specs=lambda: (ds41_staged.StageTensorSpec((1,), torch.int32, torch.device("cpu")),),
        )
        fwd._shard_layout = None
        fwd._has_packing = False
        fwd._suffix_meta_layout = None
        fwd._suffix_geom_layout = None

        stages = fwd._build_stages()
        assert stages is not None and len(stages) == 3
        tail = stages[-1]
        assert tail.key.startswith("ds41_rs_enc_tail_c6144_")
        return tail.key

    base = _tail_key()
    assert _tail_key() == base
    k_fifo = _tail_key(boundary_fifo_pack=True)
    k_l19 = _tail_key(l19_epilogue_overlap=True)
    k_mhc = _tail_key(mhc_b_half=object())
    k_kv = _tail_key(dsa_max_kv_len=276479)
    assert len({base, k_fifo, k_l19, k_mhc, k_kv}) == 5


def test_row_shard_packed_boundary_stage_sig_includes_mhc_b_half_and_dsa_max_kv_len(monkeypatch):
    """Round-5 Should Fix #2: bndry_sig differentiates mhc_b_half and dsa_max_kv_len on _RowShardBoundaryStage."""

    def _bndry_key(
        *,
        mhc_b_half: object | None = None,
        dsa_max_kv_len: int = 0,
    ) -> str:
        layer_proto = SimpleNamespace(
            row_shard_dma=True,
            pipelined_ffn=True,
            pipelined_attn="full",
            pipelined_attn_hc=True,
            defer_mlp_b=False,
            pace_mlp_b=False,
            pace_mlp_b_zero_copy=False,
            cr_mlp_1a=None,
            cr_mlp_1b=None,
            engram=None,
            next_is_engram=False,
            policy=None,
            ffn_direct_dst_ag=False,
            ffn_packed_gather=False,
            ffn_hc=None,
            attention_hc=None,
            attention=None,
            shared=None,
            concurrent_shared=None,
            experts=None,
            post=None,
            dsa_r2_hoist_kva_opt=False,
            _preinit_scatter_requested=False,
            _strided_ffn_a_requested=False,
        )
        boundary = SimpleNamespace(
            shard_csa1=False,
            val_uses_separate_dma=False,
            boundary_fifo_pack=False,
            l19_epilogue_overlap=False,
            mhc_b_half=mhc_b_half,
        )
        dec_layer = SimpleNamespace(
            boundary=boundary,
            attention=SimpleNamespace(selectors=(None,)),
            engram=None,
        )
        decoder = SimpleNamespace(
            encoder_only=False,
            row_shard_dma=True,
            row_shard_attention=True,
            shard_tokens=1024,
            half_tokens=3072,
            world_size=3,
            layers=(layer_proto, layer_proto, dec_layer),
            encoder_boundary=None,
            dsa_max_kv_len=dsa_max_kv_len,
            weight_gather=None,
            engram_consumers={},
            ffn_engram_overlaps={},
            ffn_proj_weight_overlaps={},
            ffn_engram_blk0_prefetches={},
            engram_projects={},
            vision=None,
            table_requests=SimpleNamespace(lookahead_inputs=None),
            weights=SimpleNamespace(config=SimpleNamespace(decoder_start=2, hidden_size=5120)),
        )
        gen = SimpleNamespace(
            decoder=decoder,
            validation=None,
            completion=None,
            _rows=1,
            sequence=None,
            sample=False,
            batch=SimpleNamespace(requests=SimpleNamespace(grammar_delivery=None)),
        )
        monkeypatch.setattr(
            ds41_staged,
            "_suffix128_boundary_writes_and_stages",
            lambda *_a, **_kw: (
                (("carry", 1),),
                (),
                SimpleNamespace(tensor_count=1),
                False,
                False,
                0,
                False,
            ),
        )
        fwd = object.__new__(ds41_staged.StagedRowShardPrefillForward)
        fwd.forward = gen
        fwd._name = "prefill6144"
        fwd._policy = SimpleNamespace(prefill=SimpleNamespace(staged_row_shard_max_tokens=6144))
        fwd._meta_layout = SimpleNamespace(
            device=torch.device("cpu"),
            tokens=6144,
            rows=1,
            tensor_count=1,
            has_steering_scale=False,
            specs=lambda: (ds41_staged.StageTensorSpec((1,), torch.int32, torch.device("cpu")),),
        )
        fwd._geom_layout = SimpleNamespace(
            tensor_count=1,
            has_image_mask=False,
            specs=lambda: (ds41_staged.StageTensorSpec((1,), torch.int32, torch.device("cpu")),),
        )
        fwd._shard_layout = None
        fwd._has_packing = True
        fwd._suffix_meta_layout = SimpleNamespace(tokens=128, has_steering_scale=False)
        fwd._suffix_geom_layout = SimpleNamespace(has_image_mask=False)

        stages = fwd._build_stages()
        assert stages is not None and len(stages) == 3
        bndry = stages[-1]
        assert bndry.key.startswith("ds41_rs_boundary_c6144_")
        return bndry.key

    base = _bndry_key()
    assert _bndry_key() == base
    k_mhc = _bndry_key(mhc_b_half=object())
    k_kv = _bndry_key(dsa_max_kv_len=276479)
    assert len({base, k_mhc, k_kv}) == 3


def test_tp3_policy_conservative_fallback_preserves_row_shard_weights():
    """Round-6 Should Fix: DeepSeek41TP3Policy.resolve() preserves explicit row_shard_weights in conservative fallback (e.g. shared_extents=True, TP=2, RoCE)."""
    # 1) Unified --enable-offload TP=3 resident child (shared_extents=True -> conservative fallback).
    pol_shared = DeepSeek41TP3Policy.resolve(
        world_size=3,
        prefill_chunk_size=18432,
        row_shard_prefill=True,
        row_shard_attention=True,
        shared_extents=True,
        row_shard_weights=(34, 34, 32),
    )
    assert pol_shared.prefill.row_shard_weights == (34, 34, 32)

    pol_shared_preset = DeepSeek41TP3Policy.resolve(
        world_size=3,
        prefill_chunk_size=18432,
        row_shard_prefill=True,
        row_shard_attention=True,
        shared_extents=True,
        row_shard_weights="tp3_thermal_mild",
    )
    assert pol_shared_preset.prefill.row_shard_weights == (34, 34, 32)

    # 2) Non-TP3/TP4 and RoCE conservative fallback paths also preserve explicit weights when use_rsa=True.
    pol_tp2 = DeepSeek41TP3Policy.resolve(
        world_size=2,
        prefill_chunk_size=4096,
        row_shard_prefill=True,
        row_shard_attention=True,
        row_shard_weights=(55, 45),
    )
    assert pol_tp2.prefill.row_shard_weights == (55, 45)

    pol_roce = DeepSeek41TP3Policy.resolve(
        world_size=3,
        prefill_chunk_size=4096,
        row_shard_prefill=True,
        row_shard_attention=True,
        is_roce=True,
        row_shard_weights="35,34,31",
    )
    assert pol_roce.prefill.row_shard_weights == (35, 34, 31)

    # 3) Without row_shard_prefill + row_shard_attention, row_shard_weights remains None consistently.
    pol_no_rsa = DeepSeek41TP3Policy.resolve(
        world_size=3,
        prefill_chunk_size=4096,
        row_shard_prefill=True,
        row_shard_attention=False,
        shared_extents=True,
        row_shard_weights=(34, 34, 32),
    )
    assert pol_no_rsa.prefill.row_shard_weights is None


def test_bound_concurrent_shared_expert_fused_swiglu_up_quant_wiring_and_mtail(monkeypatch):
    """Bound-mode ConcurrentSharedExpert with PreparedFusedMXFP8SwiGLUUpQuant sets quantizers, refreshes disjoint M-tail=127 bases, and runs cleanly."""
    from b12x.quantization import mxfp8
    from b12x.preparation import types as prep_types
    from b12x import gemm as b12x_gemm
    from hyperflare_recipes.components import expert_overlap
    from ignition.preparation.scratch import ScratchArena

    rows, hidden, width = 32, 128, 128
    in_val_s, in_row_s, in_mma_s = mxfp8.dense_rows_storage_shapes(rows, hidden)
    out_val_s, out_row_s, out_mma_s = mxfp8.dense_rows_storage_shapes(rows, width)
    in_layout = (
        (in_val_s, torch.float8_e4m3fn),
        (in_row_s, torch.uint8),
        (in_mma_s, torch.uint8),
    )
    out_layout = (
        (out_val_s, torch.float8_e4m3fn),
        ((1, 1), torch.uint8),
        (out_mma_s, torch.uint8),
    )

    arena = ScratchArena(torch.device("cpu"), overlap=True)
    arena._auxiliary_stream = SimpleNamespace(cuda_stream=77)
    init_in = tuple(torch.zeros(s, dtype=dt) for s, dt in in_layout)
    init_out = tuple(torch.zeros(s, dtype=dt) for s, dt in out_layout)

    q_plan = SimpleNamespace(handle=301)
    up_plan = SimpleNamespace(
        handle=302,
        memory_requirements=lambda: SimpleNamespace(scratch_nbytes=512),
    )
    down_plan = SimpleNamespace(
        handle=303,
        memory_requirements=lambda: SimpleNamespace(scratch_nbytes=256),
    )
    main_plan = SimpleNamespace(
        handle=304,
        memory_requirements=lambda: SimpleNamespace(scratch_nbytes=512),
    )
    up_proj = SimpleNamespace(
        is_fused_swiglu_up_quant=True,
        bias=None,
        parts=(torch.zeros((2 * width, hidden), dtype=torch.float8_e4m3fn), torch.zeros((16,), dtype=torch.uint8), None),
        quantizer_plan=q_plan,
        input_encoded_bases=init_in,
        input_encoded_layout=in_layout,
        output_encoded_layout=out_layout,
        rows=rows,
        plan=up_plan,
        output=torch.zeros((rows, 2 * width), dtype=torch.bfloat16),
    )
    down_proj = SimpleNamespace(
        bias=None,
        parts=(torch.zeros((hidden, width), dtype=torch.float8_e4m3fn), torch.zeros((16,), dtype=torch.uint8), None),
        encoded_bases=init_out,
        encoded_layout=out_layout,
        plan=down_plan,
        output=torch.zeros((rows, hidden), dtype=torch.bfloat16),
    )
    mlp = SimpleNamespace(
        activation="swiglu",
        swiglu_limit=float("inf"),
        round_silu=True,
        up_projection=up_proj,
        down_projection=down_proj,
        intermediate=torch.zeros((rows, width), dtype=torch.bfloat16),
        activation_plan=None,
    )

    # 1) __init__ records quantizers[0] = quantizer_plan.handle and encoding_offsets = [0, 3, 6].
    cs = expert_overlap.ConcurrentSharedExpert(
        mlp, parallel_plans=(main_plan,), session=None, workspace=arena
    )
    assert cs.quantizers == [301, 0]
    assert cs.encoding_offsets == [0, 3, 6]
    assert len(cs.bound_encoded) == 6

    # 2) refresh() allocates private bases disjoint from arena.tensor / cs.workspace and initializes M-tail=127 when needed.
    monkeypatch.setattr(expert_overlap, "supports_swiglu_quant_mtail_127", lambda: False)
    cs.refresh((main_plan,), arena)
    assert cs.quantizers == [301, 0]
    assert cs.encoding_offsets == [0, 3, 6]
    assert len(cs.bound_encoded) == 6
    arena_ptr = arena.tensor.data_ptr()
    ws_ptr = cs.workspace.data_ptr()
    for base in cs.bound_encoded:
        assert base.data_ptr() != arena_ptr
        assert base.data_ptr() != ws_ptr
    assert torch.all(cs.bound_encoded[2] == 127)
    assert torch.all(cs.bound_encoded[5] == 127)

    # 3) Executing _run_shared_expert_up + _run_shared_expert_down uses bound_encoded + quantizers cleanly.
    calls: list[tuple[str, tuple]] = []

    class _DummyStreamCtx:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(torch.cuda, "stream", lambda _s: _DummyStreamCtx())
    monkeypatch.setattr(expert_overlap, "is_fused_swiglu_up_quant_plan", lambda h: h == 302)
    # Trigger lazy b12x preparation submodules before patching prep_types.plan_from_handle
    # so b12x.gemm._preparation and b12x.quantization.mxfp8._preparation never bind the stub.
    monkeypatch.setattr(
        mxfp8,
        "quantize_dense_rows",
        lambda src, *bases, plan=None: calls.append(("quant", (plan.handle, bases[0].data_ptr(), bases[2].data_ptr()))),
    )
    monkeypatch.setattr(
        expert_overlap,
        "run_fused_swiglu_up_quant",
        lambda a_v, a_s, w, ws, ov, os_, work, ph, stream=None: calls.append(
            ("up", (ph, a_v.data_ptr(), a_s.data_ptr(), ov.data_ptr(), os_.data_ptr(), work.data_ptr()))
        ),
    )
    monkeypatch.setattr(
        b12x_gemm,
        "mxfp8_mm_bases",
        lambda dv, ds, w, ws, out, work, plan=None: calls.append(
            ("down", (plan.handle, dv.data_ptr(), ds.data_ptr(), out.data_ptr(), work.data_ptr()))
        ),
    )
    monkeypatch.setattr(prep_types, "plan_from_handle", lambda h: SimpleNamespace(handle=h))
    src = torch.zeros((rows, hidden), dtype=torch.bfloat16)
    expert_overlap._run_shared_expert_up(
        src,
        cs.weights,
        cs.scales,
        cs.gains,
        cs.activation_scales,
        cs.scale_kinds,
        cs.outputs,
        cs.workspace,
        cs.plans,
        None,
        cs.bound_encoded,
        cs.encoding_offsets,
        cs.quantizers,
    )
    expert_overlap._run_shared_expert_down(
        src,
        cs.weights,
        cs.scales,
        cs.gains,
        cs.activation_scales,
        cs.scale_kinds,
        cs.outputs,
        cs.workspace,
        cs.plans,
        cs.activation,
        cs.limit,
        cs.round_silu,
        None,
        cs.bound_encoded,
        cs.encoding_offsets,
        cs.quantizers,
    )
    assert calls == [
        ("quant", (301, cs.bound_encoded[0].data_ptr(), cs.bound_encoded[2].data_ptr())),
        (
            "up",
            (
                302,
                cs.bound_encoded[0].data_ptr(),
                cs.bound_encoded[2].data_ptr(),
                cs.bound_encoded[3].data_ptr(),
                cs.bound_encoded[5].data_ptr(),
                cs.workspace.data_ptr(),
            ),
        ),
        (
            "down",
            (
                303,
                cs.bound_encoded[3].data_ptr(),
                cs.bound_encoded[5].data_ptr(),
                cs.outputs[2].data_ptr(),
                cs.workspace.data_ptr(),
            ),
        ),
    ]

    # 4) When M-tail fill is in-kernel, refresh() skips torch.full(..., 127).
    full_calls: list[tuple] = []
    orig_full = torch.full
    monkeypatch.setattr(expert_overlap, "supports_swiglu_quant_mtail_127", lambda: True)
    monkeypatch.setattr(torch, "full", lambda *a, **kw: (full_calls.append(a), orig_full(*a, **kw))[1])
    cs.refresh((main_plan,), arena)
    assert full_calls == []

    # 5) Bound mode with quantizer_plan=None fails fast in refresh().
    up_proj.quantizer_plan = None
    with pytest.raises(ValueError, match="projection-owned activation encoding"):
        cs.refresh((main_plan,), arena)


@pytest.mark.parametrize("ws_mode", ["scratch_arena", "shared_tensor"])
def test_bound_prepared_mlp_fused_swiglu_up_quant_output_bases_disjoint_from_down_workspace(
    monkeypatch, ws_mode: str
):
    """Bound PreparedMLP(..., workspace=ScratchArena|tensor, fused_swiglu_up_quant=True) keeps output_encoded_bases disjoint from down_projection.workspace during priming and bound execution."""
    from b12x import gemm as b12x_gemm
    from b12x.gemm import blockscaled
    from b12x.gemm.blockscaled import MXFP8LinearWeight
    from b12x.quantization import mxfp8
    from hyperflare_recipes.components import linear as linear_mod
    from hyperflare_recipes.components import mlp as mlp_mod
    from ignition.preparation.scratch import ScratchArena

    rows, in_features, width = 160, 256, 128  # rows % 128 != 0 exercises M-tail=127 too
    sk_bytes = 512
    down_ws_bytes = 1024
    declared_requests = []
    finalizers = []

    class _FakeUpPlan:
        handle = 801
        selection = SimpleNamespace(
            config=SimpleNamespace(tactic="cutedsl_128x256_swiglu_241_sk2w")
        )

        def request(self, **kwargs):
            return SimpleNamespace(**kwargs)

    class _FakeDownPlan:
        handle = 802

        def request(self, **kwargs):
            return SimpleNamespace(**kwargs)

        def memory_requirements(self):
            return SimpleNamespace(scratch_nbytes=down_ws_bytes)

    class _FakeQuantPlan:
        handle = 803

        def request(self, **kwargs):
            return SimpleNamespace(**kwargs)

    def _cpu_dense_rows_from_bases(v, sr, sm):
        return mxfp8.MXFP8Rows(
            values=v,
            scale_rows=sr.view(torch.float8_e8m0fnu),
            scale_mma=sm.view(torch.float8_e8m0fnu),
        )

    def _make_mxfp8_weight(out_f: int, in_f: int) -> MXFP8LinearWeight:
        val_s, row_s, mma_s = mxfp8.dense_rows_storage_shapes(out_f, in_f)
        rows_obj = _cpu_dense_rows_from_bases(
            torch.empty(val_s, dtype=torch.float8_e4m3fn),
            torch.empty(row_s, dtype=torch.uint8),
            torch.empty(mma_s, dtype=torch.uint8),
        )
        return MXFP8LinearWeight(
            weight=rows_obj,
            in_features=in_f,
            padded_in_features=in_f,
            out_features=out_f,
        )

    up_runs: list[tuple] = []
    down_runs: list[tuple] = []
    priming_down_calls: list[tuple] = []

    monkeypatch.setattr(mxfp8, "dense_rows_from_bases", _cpu_dense_rows_from_bases)
    monkeypatch.setattr(mxfp8, "dense_scale_storage", lambda t: t.view(torch.uint8))
    monkeypatch.setattr(dense_epilogues, "_scale_mma_physical_base", lambda t: t.view(torch.uint8))
    monkeypatch.setattr(mlp_mod, "supports_fused_mxfp8_swiglu_up_down", lambda *a, **kw: True)
    monkeypatch.setattr(dense_epilogues, "_device_sm_count", lambda dev, sess: 128)
    monkeypatch.setattr(dense_epilogues, "_swiglu_up_quant_streamk_bytes", lambda *a, **kw: sk_bytes)
    monkeypatch.setattr(dense_epilogues, "record_numeric_tensor", lambda t: None)
    monkeypatch.setattr(dense_epilogues, "native_plan", lambda **kwargs: _FakeUpPlan())
    monkeypatch.setattr(dense_epilogues, "declare", lambda sess, reqs: declared_requests.extend(reqs))
    monkeypatch.setattr(
        dense_epilogues,
        "register_finalizer",
        lambda sess, fn, workspace=None: finalizers.append(fn),
    )
    monkeypatch.setattr(
        dense_epilogues,
        "_mxfp8_swiglu_up_quant_op",
        lambda in_v, in_m, w_v, w_m, out_v, out_m, ws, handle: up_runs.append(
            (in_v, in_m, out_v, out_m, ws)
        ),
    )
    monkeypatch.setattr(linear_mod.sm103_projection, "is_sm103", lambda dev: False)
    monkeypatch.setattr(linear_mod, "record_numeric_tensor", lambda t: None)
    monkeypatch.setattr(linear_mod, "declare", lambda sess, reqs: declared_requests.extend(reqs))
    monkeypatch.setattr(
        linear_mod,
        "register_finalizer",
        lambda sess, fn, workspace=None: finalizers.append(fn),
    )
    from dataclasses import dataclass as _dataclass

    @_dataclass
    class _FakeDownQuery:
        workspace_form: str = "provided"
        workspace_nbytes: int | None = None

    monkeypatch.setattr(
        blockscaled,
        "query_from_call",
        lambda *a, **kw: _FakeDownQuery(),
    )
    monkeypatch.setattr(blockscaled, "plan", lambda q: _FakeDownPlan())
    monkeypatch.setattr(mxfp8, "plan", lambda q: _FakeQuantPlan())
    monkeypatch.setattr(mxfp8, "query_from_call", lambda *a, **kw: SimpleNamespace())
    monkeypatch.setattr(mxfp8, "quantize_dense_rows", lambda *a, **kw: None)
    monkeypatch.setattr(
        b12x_gemm,
        "mxfp8_mm_bases",
        lambda a_v, a_sm, w_v, w_sm, out, ws, plan=None: down_runs.append((a_v, a_sm, ws)),
    )

    source = torch.empty((rows, in_features), dtype=torch.bfloat16)
    gate_up_buf = torch.empty((rows, 2 * width), dtype=torch.bfloat16)
    intermediate_buf = torch.empty((rows, width), dtype=torch.bfloat16)
    output_buf = torch.empty((rows, in_features), dtype=torch.bfloat16)
    weights = SimpleNamespace(
        gate_up=_make_mxfp8_weight(2 * width, in_features),
        down=_make_mxfp8_weight(in_features, width),
    )
    ws_arg = (
        ScratchArena(torch.device("cpu"))
        if ws_mode == "scratch_arena"
        else torch.empty((4 << 20,), dtype=torch.uint8)
    )

    mlp = mlp_mod.PreparedMLP(
        source,
        weights,
        gate_up_buf,
        intermediate_buf,
        output_buf,
        session=SimpleNamespace(),
        name="test.bound_mlp",
        workspace=ws_arg,
        activation_mode="quantized",
        fused_swiglu_up_quant=True,
    )
    assert mlp.fused_swiglu_up_quant is not None
    assert isinstance(mlp.down_projection, linear_mod.QuantizedProjection)

    # 1) Priming: QuantizedProjection.prepare_projection uses initial output_encoded_bases
    #    alongside candidate_workspace() — byte ranges must be strictly disjoint.
    up_req = next(r for r in declared_requests if r.name == "test.bound_mlp.gate_up")
    up_req.prepare_call(SimpleNamespace(tactic="cutedsl_128x256_swiglu_241_sk2w"))
    down_req = next(r for r in declared_requests if r.name == "test.bound_mlp.down")

    class _FakeDownState:
        def run(self, a_v, a_sm, w_v, w_sm, alpha, out, ws_f32, out_dtype, bias):
            priming_down_calls.append((a_v, a_sm, ws_f32))

    down_req.prepare_call(_FakeDownState()).run()
    assert len(priming_down_calls) == 1
    p_av, p_asm, p_ws = priming_down_calls[0]
    _assert_disjoint_from_bases(p_ws, (p_av, p_asm, *mlp.fused_swiglu_up_quant.output_encoded_bases))

    # 2) Finalize (freeze ScratchArena first so frozen-capacity bounds are enforced too).
    if isinstance(ws_arg, ScratchArena):
        ws_arg.freeze()
    for fn in finalizers:
        fn()

    assert mlp.down_projection.workspace is not None
    assert mlp.fused_swiglu_up_quant.workspace is not None
    _assert_disjoint_from_bases(
        mlp.down_projection.workspace,
        mlp.fused_swiglu_up_quant.output_encoded_bases,
    )
    _assert_disjoint_from_bases(
        mlp.fused_swiglu_up_quant.workspace,
        (
            *mlp.fused_swiglu_up_quant.input_encoded_bases,
            *mlp.fused_swiglu_up_quant.output_encoded_bases,
        ),
    )
    assert torch.all(mlp.fused_swiglu_up_quant.output_encoded_bases[2] == 127)

    # 3) Bound execution: mid_bases handed from up_quant to down_projection must never alias down_projection.workspace.
    out = mlp(source)
    assert out is output_buf
    assert len(up_runs) == 1 and len(down_runs) == 1
    u_iv, u_im, u_ov, u_om, u_ws = up_runs[0]
    d_av, d_asm, d_ws = down_runs[0]
    assert d_ws is mlp.down_projection.workspace
    _assert_disjoint_from_bases(u_ws, (u_iv, u_im, u_ov, u_om))
    _assert_disjoint_from_bases(d_ws, (d_av, d_asm, *mlp.fused_swiglu_up_quant.output_encoded_bases))


def test_strided_compressor_gemm_preserves_dual_proj_for_decode_and_verify(monkeypatch):
    """PreparedCompressor preserves _dual_proj for 1 <= p_tokens <= 32 and PreparedAttention gates strided_compressor_gemm to prefill."""
    import importlib
    import sys
    from types import MappingProxyType

    from hyperflare_recipes.components.paged_batch import Metadata
    from hyperflare_recipes.recipes.deepseek41.tp3_policy import DeepSeek41TP3Policy

    # Part 1: PreparedCompressor preserves _dual_proj (bf16_dual_gemv_out) for 1 <= p_tokens <= 32
    # even when strided_compressor_gemm=True, and uses fuse_vg only when p_tokens > 32.
    fake_cuda_dev = SimpleNamespace(type="cuda", index=0)
    orig_arange = torch.arange

    class _FakeCudaSource:
        def __init__(self, tensor: torch.Tensor):
            self._t = tensor
            self.shape = tensor.shape
            self.dtype = tensor.dtype
            self.device = fake_cuda_dev

        def __getitem__(self, sl):
            return _FakeCudaSource(self._t[sl])

    dual_compile_calls: list[tuple] = []
    fake_bf16_gemv = SimpleNamespace(
        DUAL_TC_SUPPORTS_FP32_OUT_A=True,
        bf16_dual_gemv_out=lambda *a, **kw: None,
        compile_dual_tc_projection=lambda dev_idx, m, sk, na, nb, h, out_a_fp32=True: (
            dual_compile_calls.append((dev_idx, m, sk, na, nb, h, out_a_fp32)) or SimpleNamespace(tag="dual_prog")
        ),
        dual_tc_flags_numel=lambda na, nb: 16,
        dual_tc_scratch_numel=lambda na, nb, m, sk: 64,
        dual_tc_split_k=lambda na, nb, h, m, sm_count=188: 2,
    )
    orig_import_module = importlib.import_module
    monkeypatch.setattr(
        ds41_attention.importlib,
        "import_module",
        lambda mod_name, *a, **kw: fake_bf16_gemv if mod_name == "b12x.gemm.bf16_gemv" else orig_import_module(mod_name, *a, **kw),
    )
    monkeypatch.setitem(sys.modules, "b12x.gemm.bf16_gemv", fake_bf16_gemv)
    monkeypatch.setattr(ds41_attention.sm103_projection, "is_sm103", lambda _dev: False)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _dev: SimpleNamespace(multi_processor_count=188))
    monkeypatch.setattr(ds41_attention, "_ratio2_supports_strided_vg", lambda: True)
    monkeypatch.setattr(
        ds41_attention,
        "declaration_tensor",
        lambda _ex, _role, shape, dtype, _dev: torch.zeros(shape, dtype=dtype),
    )
    monkeypatch.setattr(
        ds41_attention,
        "persistent_zeros",
        lambda shape, dtype, _dev: torch.zeros(shape, dtype=dtype),
    )
    monkeypatch.setattr(ds41_attention, "persistent_copy", lambda t: t)
    monkeypatch.setattr(
        ds41_attention.torch,
        "arange",
        lambda *a, **kw: orig_arange(*a, **{**kw, "device": "cpu"}),
    )
    monkeypatch.setattr(
        ds41_attention,
        "UnquantizedProjection",
        lambda src, w, dst, **_kw: SimpleNamespace(
            weight=w,
            functional=lambda **_fkw: SimpleNamespace(weight=w),
        ),
    )
    monkeypatch.setattr(ds41_attention, "record_numeric_tensor", lambda _t: None)
    monkeypatch.setattr(ds41_attention, "register_finalizer", lambda *a, **kw: None)
    monkeypatch.setattr(ds41_attention, "declare", lambda *a, **kw: None)
    monkeypatch.setattr(
        ds41_attention,
        "mla_compress",
        SimpleNamespace(
            Caps=lambda **kw: SimpleNamespace(**kw),
            plan=lambda _caps: SimpleNamespace(request=lambda **kw: SimpleNamespace(**kw)),
        ),
    )

    hidden = 64
    vg_w = torch.zeros((1024, hidden), dtype=torch.bfloat16).contiguous()
    assert vg_w[:512].is_contiguous() and vg_w[:512].data_ptr() % 16 == 0
    assert vg_w[512:].is_contiguous() and vg_w[512:].data_ptr() % 16 == 0
    norm_w = torch.ones((512,), dtype=torch.float32)
    ro_weights = MappingProxyType({"vg": vg_w, "values": vg_w[:512], "gates": vg_w[512:], "norm": norm_w})
    pool = SimpleNamespace(
        config=SimpleNamespace(text={"compress_ratios": {0: 2}, "rms_norm_eps": 1e-6}),
        region=lambda _key: torch.zeros((1, 512), dtype=torch.bfloat16),
    )

    for tokens in (1, 8, 32):
        dual_compile_calls.clear()
        src = _FakeCudaSource(torch.zeros((tokens, hidden), dtype=torch.bfloat16))
        slots = torch.zeros((tokens,), dtype=torch.int64)
        meta = SimpleNamespace(
            query_start_loc=torch.tensor([0, tokens], dtype=torch.int32),
            starts=torch.zeros((1,), dtype=torch.int32),
            live_counts=torch.tensor([tokens], dtype=torch.int32),
        )
        comp = ds41_attention.PreparedCompressor(
            0,
            ro_weights,
            src,
            meta,
            pool,
            slots,
            session=None,
            name=f"test.comp.m{tokens}",
            strided_compressor_gemm=True,
        )
        assert comp.fuse_vg is False
        assert comp.project_vg is None
        assert comp._dual_proj is not None
        assert comp._dual_program is not None
        assert comp.project_values is None
        assert comp.project_gates is None
        assert len(dual_compile_calls) == 1
        assert dual_compile_calls[0][1] == tokens

    # With p_tokens=64 (> 32), strided_compressor_gemm=True enables fuse_vg instead of _dual_proj.
    dual_compile_calls.clear()
    src64 = _FakeCudaSource(torch.zeros((64, hidden), dtype=torch.bfloat16))
    slots64 = torch.zeros((64,), dtype=torch.int64)
    meta64 = SimpleNamespace(
        query_start_loc=torch.tensor([0, 64], dtype=torch.int32),
        starts=torch.zeros((1,), dtype=torch.int32),
        live_counts=torch.tensor([64], dtype=torch.int32),
    )
    comp64 = ds41_attention.PreparedCompressor(
        0,
        ro_weights,
        src64,
        meta64,
        pool,
        slots64,
        session=None,
        name="test.comp.m64",
        strided_compressor_gemm=True,
    )
    assert comp64.fuse_vg is True
    assert comp64._dual_proj is None
    assert comp64.project_vg is not None
    assert comp64.project_vg.weight is vg_w
    assert dual_compile_calls == []

    # Part 2: PreparedAttention forwards strided_compressor_gemm=True ONLY for mode == "prefill".
    class _Component(SimpleNamespace):
        def functional(self, **kwargs):
            return self

    seen_global_kv_strided: dict[str, bool] = {}

    def _capture_global_kv(*args, **kwargs):
        seen_global_kv_strided[kwargs["name"]] = bool(kwargs.get("strided_compressor_gemm", False))
        return _Component(plan=object(), compressor=SimpleNamespace(ratio=2, fuse_vg=False))

    monkeypatch.setattr(ds41_attention, "PreparedGlobalKV", _capture_global_kv)
    monkeypatch.setattr(ds41_attention.sm103_projection, "is_sm103", lambda _dev: True)
    monkeypatch.setattr(ds41_attention.mla_norm_mxfp8, "is_supported", lambda _dev: False)
    monkeypatch.setattr(
        ds41_attention,
        "QuantizedProjection",
        lambda source, weight, output, **kwargs: _Component(plan=object(), output=output),
    )
    for attr_name in (
        "PreparedRMSNorm",
        "PreparedGroupedOutputProjection",
        "PreparedCompressedCacheWriter",
        "PreparedCompressedMLA",
    ):
        monkeypatch.setattr(
            ds41_attention,
            attr_name,
            lambda *args, **kwargs: _Component(plan=object()),
        )
    monkeypatch.setattr(ds41_attention.torch, "arange", orig_arange)

    pol_base = DeepSeek41TP3Policy.resolve(
        world_size=3,
        prefill_chunk_size=18432,
        row_shard_prefill=False,
        row_shard_attention=False,
    )
    pol_strided = replace(
        pol_base,
        prefill=replace(pol_base.prefill, strided_compressor_gemm=True),
    )
    attn_config = SimpleNamespace(
        text={"compress_ratios": [2], "rms_norm_eps": 1e-20, "candidate_source_layer_id": 1},
        source=lambda _layer: SimpleNamespace(layer=0),
    )
    attn_pool = SimpleNamespace(
        config=attn_config,
        pages={"layer0.latent_page": torch.zeros((2, 64 * 528), dtype=torch.uint8)},
        window=lambda *args, **kwargs: torch.zeros((2, (128 + 32) * 528), dtype=torch.uint8),
    )
    attn_weights = {
        "qkv_a": SimpleNamespace(weight=object()),
        "q_b": SimpleNamespace(weight=object()),
        "q_norm": torch.ones(1280, dtype=torch.bfloat16),
        "kv_norm": torch.ones(512, dtype=torch.bfloat16),
        "output": object(),
        "sink": object(),
        "compressor": ro_weights,
    }
    for mode, tokens in (("prefill", 64), ("decode", 8), ("verify", 16)):
        meta_m = Metadata.allocate(tokens, 1, 1, "cpu", max_query_tokens=tokens)
        scratch_m = ds41_attention.AttentionScratch.allocate(tokens, 4, "cpu")
        ds41_attention.PreparedAttention(
            0,
            attn_weights,
            torch.zeros((tokens, 5120), dtype=torch.bfloat16),
            scratch_m,
            meta_m,
            attn_pool,
            None,
            mode=mode,
            world=3,
            session=None,
            name=f"attn.{mode}",
            workspace=None,
            policy=pol_strided,
        )

    assert seen_global_kv_strided == {
        "attn.prefill": True,
        "attn.decode": False,
        "attn.verify": False,
    }


def test_fused_swiglu_up_quant_shares_declaration_output_bases_and_finalizes_privately_when_bound(
    monkeypatch,
):
    """Multi-layer PreparedFusedMXFP8SwiGLUUpQuant + QuantizedProjection shares declaration output storage per session and allocates private bases only for bound callers."""
    from dataclasses import dataclass as _dataclass

    from b12x import gemm as b12x_gemm
    from b12x.gemm import blockscaled
    from b12x.gemm.blockscaled import MXFP8LinearWeight
    from b12x.quantization import mxfp8
    from hyperflare_recipes.components import linear as linear_mod
    from hyperflare_recipes.components import mlp as mlp_mod
    from ignition.preparation.scratch import ScratchArena

    in_features, width = 256, 128
    sk_bytes = 512
    down_ws_bytes = 1024

    class _FakeUpPlan:
        handle = 901
        selection = SimpleNamespace(
            config=SimpleNamespace(tactic="cutedsl_128x256_swiglu_241_sk2w")
        )

        def request(self, **kwargs):
            return SimpleNamespace(**kwargs)

    class _FakeDownPlan:
        handle = 902

        def request(self, **kwargs):
            return SimpleNamespace(**kwargs)

        def memory_requirements(self):
            return SimpleNamespace(scratch_nbytes=down_ws_bytes)

    class _FakeQuantPlan:
        handle = 903

        def request(self, **kwargs):
            return SimpleNamespace(**kwargs)

    @_dataclass
    class _FakeDownQuery:
        workspace_form: str = "provided"
        workspace_nbytes: int | None = None

    def _cpu_dense_rows_from_bases(v, sr, sm):
        return mxfp8.MXFP8Rows(
            values=v,
            scale_rows=sr.view(torch.float8_e8m0fnu),
            scale_mma=sm.view(torch.float8_e8m0fnu),
        )

    def _make_mxfp8_weight(out_f: int, in_f: int) -> MXFP8LinearWeight:
        val_s, row_s, mma_s = mxfp8.dense_rows_storage_shapes(out_f, in_f)
        rows_obj = _cpu_dense_rows_from_bases(
            torch.empty(val_s, dtype=torch.float8_e4m3fn),
            torch.empty(row_s, dtype=torch.uint8),
            torch.empty(mma_s, dtype=torch.uint8),
        )
        return MXFP8LinearWeight(
            weight=rows_obj,
            in_features=in_f,
            padded_in_features=in_f,
            out_features=out_f,
        )

    declared_requests: list[object] = []
    finalizers: list[object] = []
    monkeypatch.setattr(mxfp8, "dense_rows_from_bases", _cpu_dense_rows_from_bases)
    monkeypatch.setattr(mxfp8, "dense_scale_storage", lambda t: t.view(torch.uint8))
    monkeypatch.setattr(dense_epilogues, "_scale_mma_physical_base", lambda t: t.view(torch.uint8))
    monkeypatch.setattr(mlp_mod, "supports_fused_mxfp8_swiglu_up_down", lambda *a, **kw: True)
    monkeypatch.setattr(dense_epilogues, "_device_sm_count", lambda dev, sess: 128)
    monkeypatch.setattr(dense_epilogues, "_swiglu_up_quant_streamk_bytes", lambda *a, **kw: sk_bytes)
    monkeypatch.setattr(dense_epilogues, "record_numeric_tensor", lambda t: None)
    monkeypatch.setattr(dense_epilogues, "native_plan", lambda **kwargs: _FakeUpPlan())
    monkeypatch.setattr(dense_epilogues, "declare", lambda sess, reqs: declared_requests.extend(reqs))
    monkeypatch.setattr(
        dense_epilogues,
        "register_finalizer",
        lambda sess, fn, workspace=None: finalizers.append(fn),
    )
    monkeypatch.setattr(linear_mod.sm103_projection, "is_sm103", lambda dev: False)
    monkeypatch.setattr(linear_mod, "record_numeric_tensor", lambda t: None)
    monkeypatch.setattr(linear_mod, "declare", lambda sess, reqs: declared_requests.extend(reqs))
    monkeypatch.setattr(
        linear_mod,
        "register_finalizer",
        lambda sess, fn, workspace=None: finalizers.append(fn),
    )
    monkeypatch.setattr(blockscaled, "query_from_call", lambda *a, **kw: _FakeDownQuery())
    monkeypatch.setattr(blockscaled, "plan", lambda q: _FakeDownPlan())
    monkeypatch.setattr(mxfp8, "plan", lambda q: _FakeQuantPlan())
    monkeypatch.setattr(mxfp8, "query_from_call", lambda *a, **kw: SimpleNamespace())
    monkeypatch.setattr(mxfp8, "quantize_dense_rows", lambda *a, **kw: None)
    monkeypatch.setattr(b12x_gemm, "mxfp8_mm_bases", lambda *a, **kw: None)

    weights = SimpleNamespace(
        gate_up=_make_mxfp8_weight(2 * width, in_features),
        down=_make_mxfp8_weight(in_features, width),
    )

    def _build_mlp(rows: int, *, session, arena, name: str):
        return mlp_mod.PreparedMLP(
            torch.empty((rows, in_features), dtype=torch.bfloat16),
            weights,
            torch.empty((rows, 2 * width), dtype=torch.bfloat16),
            torch.empty((rows, width), dtype=torch.bfloat16),
            torch.empty((rows, in_features), dtype=torch.bfloat16),
            session=session,
            name=name,
            workspace=arena,
            activation_mode="quantized",
            fused_swiglu_up_quant=True,
        )

    class _FakeSession:
        def __init__(self, tag: str):
            self.tag = tag

    # 1) Functional path across 5 layers and 3 row sizes (including non-128-aligned 160 slicing 256):
    #    all down_projection.prepare_projection closures share the single max-size backing storage
    #    instead of allocating O(layers x buckets) distinct storages, and finalization releases the pool.
    func_sess = _FakeSession("func_sess")
    func_arena = ScratchArena(torch.device("cpu"))
    func_mlps = []
    for idx, r in enumerate((256, 256, 160, 128, 160)):
        mlp = _build_mlp(r, session=func_sess, arena=func_arena, name=f"func.l{idx}")
        assert torch.all(mlp.fused_swiglu_up_quant.output_encoded_bases[2] == 127)
        mlp.functional(session=func_sess)
        func_mlps.append(mlp)

    assert func_sess in dense_epilogues._SWIGLU_UP_QUANT_DECL_OUTPUT_POOL
    down_reqs = [r for r in declared_requests if r.name.endswith(".down")]
    assert len(down_reqs) == 5

    # Prime every down_projection and collect the underlying storage ptrs captured by prepare_projection.
    primed_val_ptrs: set[int] = set()
    primed_mma_ptrs: set[int] = set()
    func_arena.reserve(down_ws_bytes)

    class _PrimeState:
        def run(self, a_v, a_sm, w_v, w_sm, alpha, out, ws_f32, out_dtype, bias):
            _assert_disjoint_from_bases(ws_f32, (a_v, a_sm))
            primed_val_ptrs.add(a_v.untyped_storage().data_ptr())
            primed_mma_ptrs.add(a_sm.untyped_storage().data_ptr())

    for req in down_reqs:
        req.prepare_call(_PrimeState()).run()
    # All 5 layers across 3 buckets share ONE values backing and ONE scale_mma backing.
    assert len(primed_val_ptrs) == 1
    assert len(primed_mma_ptrs) == 1

    func_arena.freeze()
    for fn in finalizers:
        fn()
    assert func_sess not in dense_epilogues._SWIGLU_UP_QUANT_DECL_OUTPUT_POOL
    for mlp in func_mlps:
        assert mlp.fused_swiglu_up_quant.output_encoded_bases is None
        assert mlp.fused_swiglu_up_quant.output_encoded is None

    # 2) Bound (non-functional) path: two layers share declaration storage pre-finalization,
    #    then receive distinct private disjoint output_encoded_bases on finalization (with bound
    #    down_projection.encoded_bases synced to each layer's private bases and pool released).
    declared_requests.clear()
    finalizers.clear()
    bound_sess = _FakeSession("bound_sess")
    bound_arena = ScratchArena(torch.device("cpu"))
    bound_mlp0 = _build_mlp(160, session=bound_sess, arena=bound_arena, name="bound.l0")
    bound_mlp1 = _build_mlp(160, session=bound_sess, arena=bound_arena, name="bound.l1")

    pre_ptr0 = bound_mlp0.fused_swiglu_up_quant.output_encoded_bases[0].untyped_storage().data_ptr()
    pre_ptr1 = bound_mlp1.fused_swiglu_up_quant.output_encoded_bases[0].untyped_storage().data_ptr()
    assert pre_ptr0 == pre_ptr1

    for req in declared_requests:
        if req.name.endswith(".gate_up"):
            req.prepare_call(SimpleNamespace(tactic="cutedsl_128x256_swiglu_241_sk2w"))
    bound_arena.reserve(max(sk_bytes, down_ws_bytes))
    bound_arena.freeze()
    for fn in finalizers:
        fn()

    assert bound_sess not in dense_epilogues._SWIGLU_UP_QUANT_DECL_OUTPUT_POOL
    b0 = bound_mlp0.fused_swiglu_up_quant.output_encoded_bases
    b1 = bound_mlp1.fused_swiglu_up_quant.output_encoded_bases
    assert b0 is not None and b1 is not None
    assert b0[0].untyped_storage().data_ptr() != b1[0].untyped_storage().data_ptr()
    assert b0[2].untyped_storage().data_ptr() != b1[2].untyped_storage().data_ptr()
    assert bound_mlp0.down_projection.encoded_bases is b0
    assert bound_mlp1.down_projection.encoded_bases is b1
    assert torch.all(b0[2] == 127) and torch.all(b1[2] == 127)
    _assert_disjoint_from_bases(bound_mlp0.down_projection.workspace, b0)
    _assert_disjoint_from_bases(bound_mlp1.down_projection.workspace, b1)

    # 3) Growing bucket order (128 -> 128 -> 256 -> 256 -> 160): once grown to 256,
    #    subsequent 256 and smaller 160 layers reuse the grown backing with zero extra allocations.
    declared_requests.clear()
    finalizers.clear()
    grow_sess = _FakeSession("grow_sess")
    grow_arena = ScratchArena(torch.device("cpu"))
    grow_ptrs: list[int] = []
    for idx, r in enumerate((128, 128, 256, 256, 160)):
        mlp = _build_mlp(r, session=grow_sess, arena=grow_arena, name=f"grow.l{idx}")
        grow_ptrs.append(mlp.fused_swiglu_up_quant.output_encoded_bases[0].untyped_storage().data_ptr())
        assert torch.all(mlp.fused_swiglu_up_quant.output_encoded_bases[2] == 127)
        mlp.functional(session=grow_sess)
    assert grow_ptrs[0] == grow_ptrs[1]
    assert grow_ptrs[2] == grow_ptrs[3] == grow_ptrs[4]
    assert len(set(grow_ptrs)) == 2
    grow_arena.freeze()
    for fn in finalizers:
        fn()
    assert grow_sess not in dense_epilogues._SWIGLU_UP_QUANT_DECL_OUTPUT_POOL


def test_concurrent_shared_expert_split_phase_forwards_persistent_flags_and_guards_launch_order(
    monkeypatch,
):
    """start_up/start_down forward #491 persistent split-K flags, declare mutates_args, and reject launch_order != 0."""
    from ignition.preparation.aot import aot_forward

    from hyperflare_recipes.components import expert_overlap

    # 1) All three split-phase custom ops declare `flags` as a mutated operand in their Torch schema.
    for op_name in (
        "start_shared_expert_up",
        "start_shared_expert_up_preencoded",
        "start_shared_expert_down",
    ):
        overload = getattr(torch.ops.flare, op_name).default
        matching = [arg for arg in overload._schema.arguments if arg.name == "flags"]
        assert len(matching) == 1, f"{op_name} missing flags argument"
        assert matching[0].alias_info is not None and matching[0].alias_info.is_write, (
            f"{op_name}.flags must be declared in mutates_args"
        )

    class _FakeStream:
        def __init__(self, handle: int, device=None):
            self.handle = int(handle)
            self.device = device
            self.waited: list[int] = []

        def wait_stream(self, other):
            self.waited.append(int(other.handle))

    main_stream = _FakeStream(0)
    up_calls: list[tuple[list[torch.Tensor], list[int] | None, list[torch.Tensor]]] = []
    down_calls: list[tuple[list[torch.Tensor], list[int] | None]] = []

    monkeypatch.setattr(torch.cuda, "current_stream", lambda _dev=None: main_stream)
    monkeypatch.setattr(
        torch.cuda, "ExternalStream", lambda handle, device=None: _FakeStream(handle, device=device)
    )
    monkeypatch.setattr(
        expert_overlap,
        "_run_shared_expert_up",
        lambda *_a, **kw: up_calls.append(
            (list(kw.get("flags", ())), kw.get("flag_indices"), list(kw.get("external_encoded", ())))
        ),
    )
    monkeypatch.setattr(
        expert_overlap,
        "_run_shared_expert_down",
        lambda *_a, **kw: down_calls.append((list(kw.get("flags", ())), kw.get("flag_indices"))),
    )

    def _make_cs(
        *,
        flag_tensors: list[torch.Tensor] | None,
        flag_indices: list[int] | None,
        up_h: int = 101,
        down_h: int = 202,
        launch_order: int = 0,
    ):
        cs = expert_overlap.ConcurrentSharedExpert.__new__(expert_overlap.ConcurrentSharedExpert)
        cs.outputs = None
        cs._defer_launch = False
        cs._split_down = False
        cs.launch_order = launch_order
        cs.output_layouts = (
            ((2, 4), (4, 1), torch.float32),
            ((2, 2), (2, 1), torch.float32),
            ((2, 2), (2, 1), torch.float32),
        )
        cs.workspace_nbytes = 16
        cs.encoded_layouts = []
        cs.fused_up_layout = None
        cs.fused_down_layout = None
        cs.weights = [torch.zeros((4, 2)), torch.zeros((2, 2))]
        cs.scales = [None, None]
        cs.gains = [None, None]
        cs.activation_scales = [None, None]
        cs.scale_kinds = [0, 0]
        cs.plans = [10, 11, 12]
        cs.activation = "swiglu"
        cs.limit = float("inf")
        cs.round_silu = True
        cs.stream_handle = up_h
        cs.down_stream_handle = down_h
        cs.encoding_offsets = [0, 0, 0]
        cs.quantizers = [0, 0]
        cs.streamk_offset = 0
        cs.streamk_nbytes = 0
        if flag_tensors is not None:
            cs.flag_tensors = flag_tensors
        if flag_indices is not None:
            cs.flag_indices = flag_indices
        return cs

    src = torch.zeros((2, 2))
    routed = torch.zeros((2, 2))
    ext_bases = (
        torch.zeros((2, 2), dtype=torch.uint8),
        torch.zeros((2, 1), dtype=torch.uint8),
        torch.zeros((2, 1), dtype=torch.uint8),
    )

    # 2) Non-empty flag_tensors: forwarded through start_up (plain & preencoded) and start_down.
    f0 = torch.zeros(32, dtype=torch.uint32)
    f1 = torch.zeros(48, dtype=torch.uint32)
    cs_flagged = _make_cs(flag_tensors=[f0, f1], flag_indices=[0, 1])

    p_plain = cs_flagged.start_up(src)
    cs_flagged.start_down(p_plain)
    cs_flagged.finish(p_plain, routed)

    p_pre = cs_flagged.start_up(src, encoded_bases=ext_bases)
    cs_flagged.start_down(p_pre)
    cs_flagged.finish(p_pre, routed)

    assert len(up_calls) == 2
    assert up_calls[0][0] == [f0, f1] and up_calls[0][1] == [0, 1] and up_calls[0][2] == []
    assert up_calls[1][0] == [f0, f1] and up_calls[1][1] == [0, 1] and len(up_calls[1][2]) == 3
    assert len(down_calls) == 2
    assert down_calls[0] == ([f0, f1], [0, 1])
    assert down_calls[1] == ([f0, f1], [0, 1])

    # 3) Empty / unset flag_tensors: forwarded as empty lists without error.
    up_calls.clear()
    down_calls.clear()
    for cs_empty in (
        _make_cs(flag_tensors=[], flag_indices=[-1, -1]),
        _make_cs(flag_tensors=None, flag_indices=None),
    ):
        p0 = cs_empty.start_up(src)
        cs_empty.start_down(p0)
        cs_empty.finish(p0, routed)

        p1 = cs_empty.start_up(src, encoded_bases=ext_bases)
        cs_empty.start_down(p1)
        cs_empty.finish(p1, routed)

    assert len(up_calls) == 4
    assert all(flags == [] and indices == [] for flags, indices, _ in up_calls)
    assert len(down_calls) == 4
    assert all(flags == [] and indices == [] for flags, indices in down_calls)

    # 4) Nit 1: start_up() rejects launch_order != 0 even if _defer_launch and _split_down are False.
    for bad_order in (1, 2):
        cs_bad = _make_cs(flag_tensors=[f0], flag_indices=[0, -1], launch_order=bad_order)
        with pytest.raises(ValueError, match="defer_launch=True or split_down=True"):
            cs_bad.start_up(src)

    # 5) aot_forward traces and rebinds distinct per-rank persistent flag tensors cleanly.
    up_calls.clear()
    down_calls.clear()
    f_r0 = torch.zeros(32, dtype=torch.uint32)
    f_r1 = torch.zeros(32, dtype=torch.uint32)
    w0 = _AotDownWrapper(_make_cs(flag_tensors=[f_r0], flag_indices=[0, 0], up_h=301, down_h=401))
    w1 = _AotDownWrapper(_make_cs(flag_tensors=[f_r1], flag_indices=[0, 0], up_h=302, down_h=402))
    artifact = aot_forward(w0)
    assert artifact.guard_check(w0)
    assert artifact.guard_check(w1)
    artifact(w0)
    artifact(w1)
    assert len(up_calls) == 2 and len(down_calls) == 2
    assert f_r0.data_ptr() != f_r1.data_ptr()
    assert up_calls[0][0][0].data_ptr() == f_r0.data_ptr()
    assert up_calls[1][0][0].data_ptr() == f_r1.data_ptr()
    assert down_calls[0][0][0].data_ptr() == f_r0.data_ptr()
    assert down_calls[1][0][0].data_ptr() == f_r1.data_ptr()
