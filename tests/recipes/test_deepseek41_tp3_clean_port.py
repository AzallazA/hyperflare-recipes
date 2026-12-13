# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-CPU verification suite for the clean DeepSeek-V4.1 TP=3/TP=4 architectural port.

Covers all six clean architectural modules on CPU (``CUDA_VISIBLE_DEVICES=""``):
1. Typed policy & planner accounting (``tp3_policy.py``, ``config.py``, ``recipe.py``)
2. Zero-replication attention weight gather roundtrip (``components/weight_gather.py``)
3. Host offload, packed prefill 1024 cap & bootstrap helpers
4. Native ``b12x`` CuTe megakernel geometry & CSF validation (``ds41_mxfp4_megakernel.py``)
5. Collectives deltas, indexer bench cap, vocabulary sampling & decoder helpers
6. Clean-architecture invariants (zero ``FLARE_DS41_*`` env vars, zero ``brrr/``).
"""

from __future__ import annotations

from dataclasses import replace
import inspect
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components.collectives import (
    ConcurrentAllReduce,
    ConcurrentGatherShards,
    PreparedAllReduce,
)
from hyperflare_recipes.components.ds41_mxfp4_megakernel import (
    PreparedDS41FullLayerMegakernel,
    PreparedDS41Mxfp4Megakernel,
    _allowed_shared_down_strides,
    _fallback_oa_for_intermediate,
    _resolve_ffn_regime,
    _validate_csf_inline_planes,
)
from hyperflare_recipes.components import ds41_trellismx_megakernel as tmx_mega
from hyperflare_recipes.components import moe as moe_component
from hyperflare_recipes.components.host_embedding import HostRowGather
from hyperflare_recipes.components.packed_prefill import (
    NON_AR_PACKED_PREFILL_MAX_TOKENS,
    packed_prefill_shapes,
)
from hyperflare_recipes.components.vocabulary_sampling import verification_summary_words
from hyperflare_recipes.components.weight_gather import (
    BOUND_CUR_LAYER,
    BOUND_NEXT_LAYER,
    WeightGatherPolicy,
    reconstruct_ds41_attention_asymmetric_packed,
    reconstruct_ds41_attention_from_rank_shards,
    reconstruct_ds41_attention_scratch_views,
)
from hyperflare_recipes.fixtures import mxfp4_indexer as mxfp4_indexer_fixture
from hyperflare_recipes.recipes.deepseek41.bootstrap import (
    FORWARD_NAMESPACE_KEYS,
    build_forward_namespace,
    forward_namespace_exclude_for,
    packed_shapes,
)
from hyperflare_recipes.recipes.deepseek41.decoder import (
    _mean_four_streams_bf16,
    allocate_mma_pads,
    initial_mix,
)
from hyperflare_recipes.recipes.deepseek41.tp3_policy import (
    DeepSeek41TP3Policy,
    EMBED_TOKENS_BYTES,
    MARKOV_EMBED_BYTES,
    MemoryPlacementPolicy,
    PrefillSchedulePolicy,
    VISION_ARENA_BYTES,
    VISION_TOWER_BYTES,
    compute_row_shard_splits,
    default_tp3_prefill_ladder,
    default_tp3_skip_suffix,
)


# ---------------------------------------------------------------------------
# 1. Typed Policy & Planner Accounting
# ---------------------------------------------------------------------------


def test_tp3_resident_18k_policy_defaults():
    pol = DeepSeek41TP3Policy.resolve(
        world_size=3,
        prefill_chunk_size=18432,
        row_shard_prefill=True,
        row_shard_attention=True,
        packed_prefill=True,
        vocabulary_parallel_sampling=True,
    )
    # Memory placement & VRAM reclaim (HOT=384 all-resident, >= 2.1M KV, full Vision).
    m = pol.memory
    assert m.embed_host is True
    assert m.embed_rows is True
    assert m.host_embed_max_ctas == 256
    assert m.host_embed_overlap_max_ctas == 64
    assert m.shard_host_embed is True
    assert m.vision_host is True
    assert m.vision_stage is True
    assert m.vision_stage_copy == "kernel"
    assert m.vision_arena_host is True
    assert m.markov_embed_host is True
    assert m.markov_stage_rows is True
    assert m.engram_staging_host is True
    assert m.admission_histogram_host is True
    assert m.share_engram_token_map is True
    assert m.trim_vocab_gather is True
    assert m.skip_draft_vocab_gather is True
    assert m.share_vocab_columns is True
    assert m.share_engram_residual is True
    assert m.zero_rep_attention is True
    assert m.engram_projection_gather is True
    assert m.peer_slab is True
    assert m.compact_oneshot is True
    assert m.scratch_pool_split == 8
    assert m.host_offload_bytes == (
        EMBED_TOKENS_BYTES + MARKOV_EMBED_BYTES + VISION_TOWER_BYTES + VISION_ARENA_BYTES
    )

    # Prefill schedule & peak-pool0 invariants (PREFILL=18432 <= 962 MiB).
    p = pol.prefill
    assert p.prefill_dma is True
    assert p.rs_only_dma is True
    assert p.non_ar_packed_prefill_max_tokens == 1024
    assert p.prefill_graphs == default_tp3_prefill_ladder(18432)
    assert p.prefill_graphs == (
        16, 32, 128, 256, 512, 768, 1536, 2304, 3072, 4608,
        6144, 8448, 10752, 12288, 14592, 18432,
    )
    assert 10752 in p.prefill_graphs
    assert 14592 in p.prefill_graphs
    for chunk in (7680, 9216, 12288, 15360, 18432):
        ladder = default_tp3_prefill_ladder(chunk)
        assert ladder is not None
        assert all(bucket in (16, 32) or (bucket >= 64 and bucket % 64 == 0) for bucket in ladder)
    assert p.prefill_skip_suffix == (6144, 8448, 10752, 12288, 14592, 18432)
    assert p.index_row_split == (18432,)
    assert p.index_row_split_min_context == 276480
    assert p.index_row_split_variants == ("prefill",)
    assert p.sym_ag_fast_mode == 1
    assert p.weight_prepack is True
    assert p.phased_wg_l1_19 is True
    assert p.wg_decouple_wob is True
    assert p.wob_double_buf is True
    assert p.hide_wob_max_h == 7680
    assert p.boundary_pace_mlp1 is True
    assert p.boundary_fifo_pack is True
    assert p.l19_epilogue_overlap is True
    assert p.direct_dst_ffn_ag is True
    assert p.comp_early_kva_overlap is True
    assert p.fix_l13_engram0_hide is True
    assert p.l0_early_woa is False
    assert p.decollide_wob_unpack is True
    assert p.precompact_wob_mode == "l0"
    assert p.defer_engram_qb_woa is True
    assert p.row_shard_attn_min_tokens == 6144
    assert p.comp_views3 is True
    assert p.ffn_packed_views3 is True
    assert p.indexer_query_rows == 3072
    assert p.engram_prefill_chunk_rows == 6144
    assert p.engram_prefetch_blk0 == 3
    assert p.engram_cute_blocks4 is True
    assert p.fused_post_engram_halfa is True
    assert p.staged_compile is True
    assert p.staged_row_shard_max_tokens == 0

    # Decode fusion & native CuTe megakernel.
    d = pol.decode
    assert d.spec_graph_budget == 64
    assert d.prune_wide_p64 is True
    assert d.fuse_decode_prologue is True
    assert d.rotary_once is True
    assert d.glue_pass2 is True
    assert d.mma_pad_once is True
    assert d.pin_small_qproj is True
    assert d.pin_mid_qkv_norm is True
    assert d.use_cute_megakernel is True
    assert d.cute_megakernel_max_rows == 96
    assert d.engram_side_layers == frozenset({1, 14})
    assert d.engram_side_split is True
    assert d.overlap_host_embed is True


def test_tp4_resident_16k_c64_policy_defaults():
    pol_tp4 = DeepSeek41TP3Policy.resolve(
        world_size=4,
        prefill_chunk_size=16384,
        row_shard_prefill=True,
        row_shard_attention=True,
        packed_prefill=True,
        vocabulary_parallel_sampling=True,
        speculative_graph_budget=80,
    )
    # Full weights resident in VRAM (no host embed/vision/markov, no zero-rep attention or engram proj gather).
    m = pol_tp4.memory
    assert m.embed_host is False
    assert m.embed_rows is False
    assert m.shard_host_embed is False
    assert m.vision_host is False
    assert m.markov_embed_host is False
    assert m.zero_rep_attention is False
    assert m.engram_projection_gather is False
    assert m.engram_full_projection is True
    assert m.share_engram_token_map is True
    assert m.trim_vocab_gather is True
    assert m.skip_draft_vocab_gather is True
    assert m.share_vocab_columns is True
    assert m.share_engram_residual is True
    assert m.peer_slab is True
    assert m.scratch_pool_split == 8
    assert m.examples_pool_flush_bytes == (16 << 20)

    # Verified TP=4 prefill schedule (16384 / (2 * 4) = 2048; stage cap = 2 * 4 * 1024 = 8192).
    p = pol_tp4.prefill
    assert p.prefill_dma is True
    assert p.half_slot_prefill_ar is True
    assert p.chunked_live_rows_ar is True
    assert p.prefill_strided_ffn_a is True
    assert p.index_side_prefill is True
    assert p.row_shard_index_overlap is True
    assert p.prefill_shared_overlap is True
    assert p.prefill_shared_preinit_scatter is True
    assert p.async_csf_decode is True
    assert p.defer_cr_mlp1_mode == "512"
    assert p.pace_cr_mlp1 is True
    assert p.defer_cr_mlp1_zero_copy is True
    assert p.pace_comp_crmlp1 is True
    assert p.boundary_pace_mlp1 is True
    assert p.boundary_unblock_val_gather is True
    assert p.boundary_overlap_cr_mlp1b is True
    assert p.wo_micro_chunk is True
    assert p.moe_reserve_sms == 2
    assert p.engram_dma_opt is True
    assert p.overlap_engram_lookup is True
    assert p.decouple_engram_dma is True
    assert p.decollide_engram1_mlp0 is True
    assert p.fix_l14_engram_overlap is True
    assert p.engram_split_mb_pool is True
    assert p.overlap_l1_engram_w4a8 is True
    assert p.hoist_kv_engram_dma is True
    assert p.engram_no_readiness_barrier is True
    assert p.engram_prefill_chunk_rows == 8192
    assert p.engram_chunk_rows == 0
    assert p.staged_compile is True
    assert p.staged_row_shard_max_tokens == 8192
    assert p.share_kv_on_prefill is False
    # Strictly TP=3 or engram_projection_gather-only flags stay False on TP=4 resident.
    assert p.engram_proj_stream_dual is False
    assert p.engram_cute_blocks4 is False
    assert p.fused_post_engram_halfa is False
    assert p.engram_overlap_cr_mlp1 is False
    assert p.comp_views3 is False
    assert p.defer_engram_qb_woa is False
    assert p.ffn_packed_views3 is False

    # Verified TP=4 decode / mHC / Engram / DSA / J_PN gains for C=64.
    d = pol_tp4.decode
    assert d.spec_graph_budget == 80
    assert d.prune_wide_p64 is False
    assert d.fuse_decode_prologue is True
    assert d.rotary_once is True
    assert d.glue_pass2 is True
    assert d.mma_pad_once is True
    assert d.pin_small_qproj is True
    assert d.pin_mid_qkv_norm is True
    assert d.a16_qkv is False
    assert d.qkva_tile_m == 32
    assert d.qkva_split_k == 5
    assert d.qkv_sk5_max_m == 64
    assert d.qb_tile_n == 128
    assert d.fuse_window_writer is True
    assert d.hoist_decode_l1_engram is True
    assert d.engram_side_layers == frozenset({1, 14})
    assert d.engram_side_split is True
    assert d.overlap_host_embed is False
    assert d.engram2_dsa_overlap is True
    assert d.engram2_stage1_layer == 10
    assert d.engram2_stage2_layer == 13
    assert d.l0_engram_post_megakernel is True
    assert d.engram_low_prio_mode == "after_q_b"
    assert d.index_side_stream is True
    assert d.dsa_r2_hoist_kva is True
    assert d.context_side_stream is True
    assert d.defer_aux_mhc is True
    assert d.vocab_fused_summary is True
    assert d.markov_batched_opt == 3
    assert d.draft_head_auto_act is True
    assert d.verify_score_block == 2048
    assert d.verify_correction_block == 256
    assert d.logprob_single_exchange is True
    assert d.single_row_commit is True
    assert d.use_cute_megakernel is True
    assert d.cute_megakernel_max_rows == 96
    assert d.cute_megakernel_draft is True

    # C=64, mtp=7 (width=8), cap=256, budget=80 catalog stays aligned & preserves wide shapes.
    tp4_shapes = packed_shapes(64, 8, 256, 80, pol_tp4)
    assert len(tp4_shapes) <= 80
    assert (64, 256) in tp4_shapes

    # Without row_shard_attention, defer/pace cr_mlp1 stays off cleanly.
    pol_tp4_no_rsa = DeepSeek41TP3Policy.resolve(
        world_size=4,
        prefill_chunk_size=16384,
        row_shard_prefill=True,
        row_shard_attention=False,
    )
    assert pol_tp4_no_rsa.prefill.defer_cr_mlp1_mode == "off"
    assert pol_tp4_no_rsa.prefill.pace_cr_mlp1 is False
    assert pol_tp4_no_rsa.prefill.boundary_pace_mlp1 is False


def test_sm103_roce_non_trellismx_offload_policy_isolation():
    for kw in (
        {"is_sm103": True},
        {"is_roce": True},
        {"tiered_offload": True},
        {"is_sm103": True, "trellismx": True},
        {"is_roce": True, "trellismx": True},
    ):
        pol = DeepSeek41TP3Policy.resolve(world_size=4, prefill_chunk_size=4096, **kw)
        assert pol.memory.zero_rep_attention is False
        assert pol.memory.vision_host is False
        assert pol.decode.use_cute_megakernel is False
        if kw.get("is_sm103"):
            assert pol.prefill.staged_compile is False


def test_trellismx_resident_and_offload_policies_tp123():
    # 3.00 bpw resident on 3x96 GB (TP=3).
    pol_tp3 = DeepSeek41TP3Policy.resolve(
        world_size=3,
        prefill_chunk_size=12288,
        row_shard_prefill=True,
        row_shard_attention=True,
        vocabulary_parallel_sampling=True,
        trellismx=True,
        tiered_offload=False,
    )
    assert pol_tp3.memory.embed_host is False
    assert pol_tp3.memory.zero_rep_attention is False
    assert pol_tp3.memory.share_engram_token_map is True
    assert pol_tp3.memory.trim_vocab_gather is True
    assert pol_tp3.memory.skip_draft_vocab_gather is True
    assert pol_tp3.memory.share_vocab_columns is True
    assert pol_tp3.memory.share_engram_residual is True
    assert pol_tp3.memory.peer_slab is True
    assert pol_tp3.memory.scratch_pool_split == 8
    assert pol_tp3.memory.examples_pool_flush_bytes == (16 << 20)
    assert pol_tp3.prefill.prefill_dma is True
    assert pol_tp3.prefill.half_slot_prefill_ar is True
    assert pol_tp3.prefill.chunked_live_rows_ar is True
    assert pol_tp3.prefill.index_side_prefill is True
    assert pol_tp3.prefill.prefill_shared_overlap is True
    assert pol_tp3.prefill.prefill_shared_preinit_scatter is True
    assert pol_tp3.prefill.wo_micro_chunk is True
    assert pol_tp3.prefill.engram_no_readiness_barrier is True
    assert pol_tp3.prefill.engram_lookup_mode == "vec4"
    assert pol_tp3.prefill.staged_compile is True
    assert pol_tp3.prefill.staged_row_shard_max_tokens == 6144
    assert pol_tp3.prefill.moe_reserve_sms == 2
    assert pol_tp3.decode.fuse_decode_prologue is True
    assert pol_tp3.decode.rotary_once is True
    assert pol_tp3.decode.glue_pass2 is True
    assert pol_tp3.decode.mma_pad_once is True
    assert pol_tp3.decode.pin_small_qproj is True
    assert pol_tp3.decode.pin_mid_qkv_norm is True
    assert pol_tp3.decode.a16_qkv is False
    assert pol_tp3.decode.fuse_window_writer is True
    assert pol_tp3.decode.hoist_decode_l1_engram is True
    assert pol_tp3.decode.engram_side_layers == frozenset({1, 14})
    assert pol_tp3.decode.engram_side_split is True
    assert pol_tp3.decode.engram2_dsa_overlap is True
    assert pol_tp3.decode.engram2_stage1_layer == 10
    assert pol_tp3.decode.engram2_stage2_layer == 13
    assert pol_tp3.decode.l0_engram_post_megakernel is True
    assert pol_tp3.decode.engram_low_prio_mode == "after_q_b"
    assert pol_tp3.decode.index_side_stream is True
    assert pol_tp3.decode.dsa_r2_hoist_kva is True
    assert pol_tp3.decode.context_side_stream is True
    assert pol_tp3.decode.defer_aux_mhc is True
    assert pol_tp3.decode.vocab_fused_summary is True
    assert pol_tp3.decode.markov_batched_opt == 3
    assert pol_tp3.decode.draft_head_auto_act is True
    assert pol_tp3.decode.logprob_single_exchange is True
    assert pol_tp3.decode.single_row_commit is True
    assert pol_tp3.decode.use_cute_megakernel is True
    assert pol_tp3.decode.cute_megakernel_draft is True

    # 2.35 bpw resident on 2x96 GB: standalone enables zero-rep attention when row_shard_attention=True,
    # whereas unified/shared_extents disables zero_rep_attention to preserve LCM weight compatibility.
    pol_tp2_standalone = DeepSeek41TP3Policy.resolve(
        world_size=2,
        prefill_chunk_size=8192,
        row_shard_prefill=True,
        row_shard_attention=True,
        vocabulary_parallel_sampling=True,
        trellismx=True,
        tiered_offload=False,
    )
    assert pol_tp2_standalone.memory.zero_rep_attention is True
    assert pol_tp2_standalone.prefill.weight_prepack is True
    assert pol_tp2_standalone.prefill.staged_row_shard_max_tokens == 4096
    assert pol_tp2_standalone.decode.use_cute_megakernel is True
    assert pol_tp2_standalone.decode.cute_megakernel_draft is True

    for unified_kw in ({"shared_extents": True}, {"multi_tp": True}):
        pol_tp2_unified = DeepSeek41TP3Policy.resolve(
            world_size=2,
            prefill_chunk_size=8192,
            row_shard_prefill=True,
            row_shard_attention=True,
            vocabulary_parallel_sampling=True,
            trellismx=True,
            tiered_offload=False,
            **unified_kw,
        )
        assert pol_tp2_unified.memory.zero_rep_attention is False
        assert pol_tp2_unified.prefill.weight_prepack is False
        assert pol_tp2_unified.decode.use_cute_megakernel is True
        assert pol_tp2_unified.decode.cute_megakernel_draft is True

    # TrellisMX offload (TP=1/2/3): offload non-regression intact + offload-safe decode/prefill wins.
    pol_tp1_off = DeepSeek41TP3Policy.resolve(
        world_size=1,
        prefill_chunk_size=4096,
        vocabulary_parallel_sampling=False,
        trellismx=True,
        tiered_offload=True,
    )
    assert pol_tp1_off.memory.zero_rep_attention is False
    assert pol_tp1_off.memory.peer_slab is False
    assert pol_tp1_off.prefill.prefill_dma is False
    assert pol_tp1_off.prefill.index_side_prefill is True
    assert pol_tp1_off.decode.fuse_decode_prologue is True
    assert pol_tp1_off.decode.pin_small_qproj is True
    assert pol_tp1_off.decode.pin_mid_qkv_norm is True
    assert pol_tp1_off.decode.index_side_stream is True
    assert pol_tp1_off.decode.context_side_stream is True
    assert pol_tp1_off.decode.single_row_commit is True
    assert pol_tp1_off.decode.use_cute_megakernel is True
    assert pol_tp1_off.decode.cute_megakernel_draft is True
    # TP=1 is non-sharded, so Engram side-stream AllReduce flags MUST remain disabled.
    assert pol_tp1_off.decode.engram_side_layers == frozenset()
    assert pol_tp1_off.decode.hoist_decode_l1_engram is False
    assert pol_tp1_off.decode.engram_side_split is False
    assert pol_tp1_off.decode.engram2_dsa_overlap is False

    pol_tp2_off = DeepSeek41TP3Policy.resolve(
        world_size=2,
        prefill_chunk_size=4096,
        vocabulary_parallel_sampling=True,
        trellismx=True,
        tiered_offload=True,
    )
    assert pol_tp2_off.memory.peer_slab is True
    assert pol_tp2_off.prefill.prefill_dma is False
    assert pol_tp2_off.decode.engram_side_layers == frozenset({1, 14})
    assert pol_tp2_off.decode.vocab_fused_summary is True
    assert pol_tp2_off.decode.cute_megakernel_draft is True


def test_trellismx_unified_lcm_fail_on_divergence_compatibility(tmp_path):
    from dataclasses import fields as dc_fields
    import math
    from ignition.declaration import Checkpoint
    from ignition.parameters import ParameterContext, ParameterScope
    from hyperflare_recipes.recipes.deepseek41.recipe import DeepSeek41Checkpoint, RECIPE

    # Target/draft weight fingerprint fields must NOT include deployment-only knobs that vary across TP.
    base_pol = DeepSeek41TP3Policy.resolve(world_size=2, trellismx=True, shared_extents=True)
    target_fp_keys = set(base_pol.target_weight_fingerprint_fields())
    draft_fp_keys = set(base_pol.draft_weight_fingerprint_fields())
    assert not (target_fp_keys & {"world_size", "row_shard_attention", "prefill_dma"})
    assert not (draft_fp_keys & {"world_size", "cute_megakernel_draft"})

    def _make_tmx_ckpt(sidecar_bytes: int) -> DeepSeek41Checkpoint:
        base = RECIPE.checkpoints[0]
        base_fields = {item.name: getattr(base, item.name) for item in dc_fields(Checkpoint)}
        non_moe = max(0, base.device_bytes - RECIPE.parameters.tiered_moe_offload.offloaded_expert_bytes)
        dev_bytes = sidecar_bytes + non_moe
        base_fields.update(device_bytes=dev_bytes, scale_compressed_device_bytes={"csf": dev_bytes})
        return DeepSeek41Checkpoint(**base_fields, trellismx_sidecar_bytes=sidecar_bytes)

    gpu = SimpleNamespace(capability=(12, 0), total_bytes=96 << 30, integrated=False)

    # Check both unified TrellisMX matrices:
    # - 2.35 bpw: --tp 1,2 --enable-offload (TP=1 offload + TP=2 resident, lcm=2)
    # - 3.00 bpw: --tp 1,2,3 --enable-offload (TP=1 offload + TP=2 offload + TP=3 resident, lcm=6)
    for tps, sidecar_gib in (((1, 2), 135), ((1, 2, 3), 165)):
        ckpt = _make_tmx_ckpt(sidecar_gib << 30)
        lcm = math.lcm(*tps)
        base_params = replace(
            RECIPE.parameters,
            row_shard_prefill=True,
            row_shard_attention=True,
            vocabulary_parallel_sampling=True,
            tiered_moe_offload=replace(
                RECIPE.parameters.tiered_moe_offload,
                enabled=True,
                extents_dir=str(tmp_path / f"extents_{lcm}"),
            ),
        )
        target_fps = set()
        draft_fps = set()
        non_deploy_manifests = set()
        saw_resident_max_tp = False
        saw_offload_tp1 = False
        for tp in tps:
            ctx = ParameterContext(
                recipe=RECIPE,
                checkpoint=ckpt,
                gpus=(gpu,) * tp,
                world_size=tp,
                lcm_shards=lcm,
            )
            entries = base_params.unified_export_entries(ctx, kernel_cache=tmp_path, staging_dir=tmp_path)
            assert entries is not None and len(entries) >= 1
            for entry in entries:
                entry_ctx = replace(ctx, root=entry.parameters)
                pol = entry.parameters.resolve_policy(entry_ctx)
                assert pol.memory.zero_rep_attention is False
                assert pol.prefill.weight_prepack is False
                if tp == max(tps) and not entry.parameters.tiered_moe_offload.enabled:
                    saw_resident_max_tp = True
                    assert pol.prefill.prefill_dma is True
                    assert pol.decode.use_cute_megakernel is True
                    assert pol.decode.cute_megakernel_draft is True
                if tp == 1 and entry.parameters.tiered_moe_offload.enabled:
                    saw_offload_tp1 = True
                    assert pol.prefill.prefill_dma is False
                    assert pol.decode.engram_side_layers == frozenset()
                    assert pol.decode.cute_megakernel_draft is True
                target_fps.add(pol.target_weight_layout_fingerprint())
                draft_fps.add(pol.draft_weight_layout_fingerprint())
                # Verify every non-DEPLOYMENT manifest parameter emitted by policy/params stays identical
                # (matching helios::runtime_core::preparation::compatible_for_combine).
                non_deploy_manifests.add(
                    tuple(
                        sorted(
                            (k, scope.name, repr(v))
                            for k, scope, v in entry.parameters.manifest_parameters(entry_ctx)
                            if scope != ParameterScope.DEPLOYMENT
                        )
                    )
                )
        assert saw_resident_max_tp and saw_offload_tp1
        assert len(target_fps) == 1, f"target weight layout diverged across TP={tps}: {target_fps}"
        assert len(draft_fps) == 1, f"draft weight layout diverged across TP={tps}: {draft_fps}"
        assert len(non_deploy_manifests) == 1, f"weight-scope manifest diverged across TP={tps}: {non_deploy_manifests}"


def test_row_shard_splits_and_pinned_qproj_plans():
    splits, offsets = compute_row_shard_splits(9216, 3)
    assert splits == (3072, 3072, 3072)
    assert offsets == (0, 3072, 6144)

    asym_splits, asym_offsets = compute_row_shard_splits(9216, 3, (2, 1, 1))
    assert sum(asym_splits) == 9216
    assert all(s % 128 == 0 and s > 0 for s in asym_splits)
    assert asym_offsets == (0, asym_splits[0], asym_splits[0] + asym_splits[1])

    pol = DeepSeek41TP3Policy.resolve(world_size=3, prefill_chunk_size=18432, row_shard_prefill=True, row_shard_attention=True)
    small = pol.decode.pin_small_qproj_plans()
    assert small["qkv_a"]["split_k_slices"] == 5 and small["qkv_a"]["evict_first"] is False
    assert small["q_b"]["tile_m"] == 16 and small["norm"]["programmatic_serialization"] is True

    mid32 = pol.decode.pin_mid_qkv_norm_plans(32)
    mid96 = pol.decode.pin_mid_qkv_norm_plans(96)
    assert mid32["qkv_a"]["split_k_slices"] == 5 and mid32["q_b"]["tile_m"] == 32
    assert mid96["qkv_a"]["split_k_slices"] == 4 and mid96["q_b"]["tile_m"] == 128

    assert default_tp3_skip_suffix(7680) == (3072, 4608, 6144, 7680)
    assert default_tp3_skip_suffix(18432) == (6144, 8448, 10752, 12288, 14592, 18432)


def test_weight_layout_fingerprints_reflect_memory_placement():
    base = DeepSeek41TP3Policy.resolve(world_size=3, prefill_chunk_size=18432, row_shard_prefill=True, row_shard_attention=True)
    no_zra = replace(base, memory=replace(base.memory, zero_rep_attention=False))
    no_vis = replace(base, memory=replace(base.memory, vision_host=False, vision_stage=False))
    no_emb = replace(
        base,
        memory=replace(base.memory, embed_host=False, embed_rows=False, shard_host_embed=False),
    )
    assert base.target_weight_layout_fingerprint() != no_zra.target_weight_layout_fingerprint()
    assert base.target_weight_layout_fingerprint() != no_vis.target_weight_layout_fingerprint()
    assert base.target_weight_layout_fingerprint() != no_emb.target_weight_layout_fingerprint()
    # strided_compressor_gemm alters packed compressor weights (fused vg vs separate wkv/wgate).
    assert "strided_compressor_gemm" in base.target_weight_fingerprint_fields()
    toggled_scg = replace(
        base,
        prefill=replace(base.prefill, strided_compressor_gemm=not base.prefill.strided_compressor_gemm),
    )
    assert base.target_weight_layout_fingerprint() != toggled_scg.target_weight_layout_fingerprint()
    no_markov = replace(base, memory=replace(base.memory, markov_embed_host=False, markov_stage_rows=False))
    assert base.draft_weight_layout_fingerprint() != no_markov.draft_weight_layout_fingerprint()


# ---------------------------------------------------------------------------
# 2. Zero-Replication Attention Weight Gather (TP=3 bit-exact roundtrip)
# ---------------------------------------------------------------------------


def test_weight_gather_tp3_sharded_pack_and_reconstruct_bit_exact():
    from b12x.gemm._shared.wo_mxfp8 import MXFP8Rows, WOProjectionMXFP8Weights
    from b12x.gemm.blockscaled import MXFP8LinearWeight

    assert BOUND_CUR_LAYER == 0
    assert BOUND_NEXT_LAYER == 1
    pol = DeepSeek41TP3Policy.resolve(world_size=3, prefill_chunk_size=18432, row_shard_prefill=True, row_shard_attention=True)
    wg_pol = WeightGatherPolicy.from_policy(pol)
    assert wg_pol.phased_wg_l1_19 is True
    assert wg_pol.weight_prepack is True
    assert wg_pol.wg_decouple_wob is True

    # Real DS41-proportional TP=3 geometry (o_groups=8 -> padded to 9 = 3*3, so rank 2 has asymmetric tail!).
    world = 3
    config_text = {
        "num_attention_heads": 8,
        "head_dim": 128,
        "q_lora_rank": 256,
        "o_groups": 8,
        "o_lora_rank": 128,
        "hidden_size": 512,
    }
    full_q_rows = 8 * 128  # 1024 -> 3 ranks x 384 (128-aligned) -> rank 2 live 256 + 128 pad
    local_q_rows = 384
    q_k = 256
    o_groups = 8
    local_groups = 3  # 3 * 3 = 9 -> rank 2 live 2 + 1 pad
    o_lora = 128
    group_w = full_q_rows // o_groups  # 128
    hidden = 512

    gen = torch.Generator().manual_seed(17)
    full_qb_vals = torch.randint(0, 120, (full_q_rows, q_k), generator=gen, dtype=torch.uint8).view(torch.float8_e4m3fn)
    full_qb_sc_phys = torch.randint(1, 200, (1, full_q_rows // 128, q_k // 128, 32, 4, 4), generator=gen, dtype=torch.uint8)
    full_woa_vals = torch.randint(0, 120, (o_groups, o_lora, group_w), generator=gen, dtype=torch.uint8).view(torch.float8_e4m3fn)
    full_woa_sc_phys = torch.randint(1, 200, (o_groups, o_lora // 128, group_w // 128, 32, 4, 4), generator=gen, dtype=torch.uint8)
    full_wob_vals = torch.randint(0, 120, (hidden, o_groups * o_lora), generator=gen, dtype=torch.uint8).view(torch.float8_e4m3fn)
    full_wob_sc_phys = torch.randint(1, 200, (1, hidden // 128, (o_groups * o_lora) // 128, 32, 4, 4), generator=gen, dtype=torch.uint8)

    def _to_logical_mma(phys: torch.Tensor) -> torch.Tensor:
        return phys.permute(3, 4, 1, 5, 2, 0)

    rank_attns = []
    for r in range(world):
        # q_b shard (padded to local_q_rows)
        qb_v = torch.zeros((local_q_rows, q_k), dtype=torch.uint8)
        qb_s = torch.zeros((1, local_q_rows // 128, q_k // 128, 32, 4, 4), dtype=torch.uint8)
        q0 = r * local_q_rows
        q_live = max(0, min(local_q_rows, full_q_rows - q0))
        if q_live > 0:
            qb_v[:q_live].copy_(full_qb_vals.view(torch.uint8)[q0 : q0 + q_live])
            qb_s[:, : q_live // 128].copy_(full_qb_sc_phys[:, q0 // 128 : (q0 + q_live) // 128])
        qb_weight = MXFP8LinearWeight(
            weight=MXFP8Rows(
                values=qb_v.view(torch.float8_e4m3fn),
                scale_rows=None,
                scale_mma=_to_logical_mma(qb_s).view(torch.float8_e8m0fnu),
            ),
            in_features=q_k,
            padded_in_features=q_k,
            out_features=local_q_rows,
        )

        # wo_a / wo_b shard (padded to local_groups)
        woa_v = torch.zeros((local_groups, o_lora, group_w), dtype=torch.uint8)
        woa_s = torch.zeros((local_groups, o_lora // 128, group_w // 128, 32, 4, 4), dtype=torch.uint8)
        wob_v = torch.zeros((hidden, local_groups * o_lora), dtype=torch.uint8)
        wob_s = torch.zeros((1, hidden // 128, (local_groups * o_lora) // 128, 32, 4, 4), dtype=torch.uint8)
        g0 = r * local_groups
        g_live = max(0, min(local_groups, o_groups - g0))
        if g_live > 0:
            woa_v[:g_live].copy_(full_woa_vals.view(torch.uint8)[g0 : g0 + g_live])
            woa_s[:g_live].copy_(full_woa_sc_phys[g0 : g0 + g_live])
            k0, k_live = g0 * o_lora, g_live * o_lora
            wob_v[:, :k_live].copy_(full_wob_vals.view(torch.uint8)[:, k0 : k0 + k_live])
            wob_s[:, :, : k_live // 128].copy_(full_wob_sc_phys[:, :, k0 // 128 : (k0 + k_live) // 128])
        out_weight = WOProjectionMXFP8Weights(
            wo_a=MXFP8Rows(
                values=woa_v.view(torch.float8_e4m3fn).permute(1, 2, 0),
                scale_rows=None,
                scale_mma=_to_logical_mma(woa_s).view(torch.float8_e8m0fnu),
            ),
            wo_b=MXFP8Rows(
                values=wob_v.view(torch.float8_e4m3fn),
                scale_rows=None,
                scale_mma=_to_logical_mma(wob_s).view(torch.float8_e8m0fnu),
            ),
            groups=local_groups,
            group_width=group_w,
            rank=o_lora,
            hidden=hidden,
        )
        rank_attns.append({"q_b": qb_weight, "output": out_weight})

    def _assert_bit_exact(rec):
        torch.testing.assert_close(rec.q_b.weight.values.view(torch.uint8), full_qb_vals.view(torch.uint8), atol=0, rtol=0)
        torch.testing.assert_close(
            rec.q_b.weight.scale_mma.permute(5, 2, 4, 0, 1, 3).contiguous().view(torch.uint8), full_qb_sc_phys, atol=0, rtol=0
        )
        torch.testing.assert_close(
            rec.output.wo_a.values.permute(2, 0, 1).contiguous().view(torch.uint8),
            full_woa_vals.view(torch.uint8),
            atol=0,
            rtol=0,
        )
        torch.testing.assert_close(
            rec.output.wo_a.scale_mma.permute(5, 2, 4, 0, 1, 3).contiguous().view(torch.uint8), full_woa_sc_phys, atol=0, rtol=0
        )
        torch.testing.assert_close(rec.output.wo_b.values.view(torch.uint8), full_wob_vals.view(torch.uint8), atol=0, rtol=0)
        torch.testing.assert_close(
            rec.output.wo_b.scale_mma.permute(5, 2, 4, 0, 1, 3).contiguous().view(torch.uint8), full_wob_sc_phys, atol=0, rtol=0
        )

    rec_std, _ = reconstruct_ds41_attention_from_rank_shards(rank_attns, config_text)
    _assert_bit_exact(rec_std)

    rec_asym, _ = reconstruct_ds41_attention_asymmetric_packed(rank_attns, config_text, poison_byte=0xA5)
    _assert_bit_exact(rec_asym)

    rec_views = reconstruct_ds41_attention_scratch_views(rank_attns, config_text, poison_byte=0xA5)
    _assert_bit_exact(rec_views)


# ---------------------------------------------------------------------------
# 3. Host Offload, Packed Prefill Cap & Bootstrap Catalog Helpers
# ---------------------------------------------------------------------------


def test_host_row_gather_and_memory_placement_policy_cpu():
    pol_host = MemoryPlacementPolicy(embed_host=True, embed_rows=True, shard_host_embed=True)
    assert pol_host.host_offload_bytes == EMBED_TOKENS_BYTES
    assert pol_host.vision_stage_copy == "kernel"

    table = torch.arange(32 * 8, dtype=torch.float32).view(32, 8).to(torch.bfloat16)
    gatherer = HostRowGather(table, rows=12)
    token_ids = torch.tensor([0, 3, 5, 7, 9, 11, 2, 4, 6, 8, 10, 12], dtype=torch.int64)
    live = torch.tensor([8], dtype=torch.int32)
    out = gatherer(token_ids, live)
    assert out.shape == (12, 8)
    torch.testing.assert_close(out[:8], table[token_ids[:8]], atol=0, rtol=0)
    torch.testing.assert_close(out[8:], torch.zeros((4, 8), dtype=torch.bfloat16), atol=0, rtol=0)

    res_a, res_b = gatherer.gather_sharded(
        token_ids, live, torch.tensor([0], dtype=torch.int32), torch.tensor([6], dtype=torch.int32), 4, streams=4
    )
    assert res_a.shape == (4, 4, 8) and res_b.shape == (4, 4, 8)
    torch.testing.assert_close(res_a[:, 0, :], table[token_ids[0:4]], atol=0, rtol=0)
    torch.testing.assert_close(res_b[:2, 0, :], table[token_ids[6:8]], atol=0, rtol=0)
    torch.testing.assert_close(res_b[2:, 0, :], torch.zeros((2, 8), dtype=torch.bfloat16), atol=0, rtol=0)


def test_packed_prefill_1024_cap_and_packed_speculative_pruning():
    assert NON_AR_PACKED_PREFILL_MAX_TOKENS == 1024
    shapes_cap = packed_prefill_shapes(
        enabled=True,
        max_active=64,
        request_capacity=64,
        prefill_chunk_size=18432,
        max_tokens=NON_AR_PACKED_PREFILL_MAX_TOKENS,
    )
    assert shapes_cap == ((4, 128, 512), (8, 128, 1024), (16, 128, 1024))

    pol = DeepSeek41TP3Policy.resolve(world_size=3, prefill_chunk_size=18432, row_shard_prefill=True, row_shard_attention=True)
    pruned_shapes = packed_shapes(64, 6, 96, 64, pol)
    assert 0 < len(pruned_shapes) <= 64
    assert all(tokens <= 64 for _, tokens in pruned_shapes)
    assert not any(batch > 16 and tokens > 64 for batch, tokens in pruned_shapes)

    # Forward namespace & exclusion keys cleanly use cute_megakernel + steering (zero brrr!).
    assert FORWARD_NAMESPACE_KEYS == ("cute_megakernel", "steering")
    stub_weights = SimpleNamespace(steering=None, config=SimpleNamespace(decoder_start=20))
    ns = build_forward_namespace(stub_weights, pol)
    assert "cute_megakernel" in ns and "brrr" not in ns
    assert forward_namespace_exclude_for("vision", weights=stub_weights) == ("cute_megakernel", "steering")
    assert forward_namespace_exclude_for("prefill", encoder_only=True, weights=stub_weights) == (
        "cute_megakernel",
        "steering",
    )
    assert forward_namespace_exclude_for("decode", weights=stub_weights, uses_cute_megakernel=True) == ()


# ---------------------------------------------------------------------------
# 4. Native b12x CuTe Megakernel Geometry & CSF Validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "world,inter,experts",
    [
        (2, 1152, 384),  # TP=2 Target
        (2, 1152, 128),  # TP=2 Draft
        (3, 768, 384),  # TP=3 Target
        (3, 768, 128),  # TP=3 Draft
        (4, 576, 384),  # TP=4 Target
        (4, 576, 128),  # TP=4 Draft
    ],
)
def test_cute_megakernel_regimes_and_csf_geometry(world: int, inter: int, experts: int):
    del world
    assert _resolve_ffn_regime(1) == 8
    assert _resolve_ffn_regime(8) == 8
    assert _resolve_ffn_regime(9) == 16
    assert _resolve_ffn_regime(16) == 16
    assert _resolve_ffn_regime(17) == 96
    assert _resolve_ffn_regime(96) == 96
    assert _allowed_shared_down_strides(1152) == (1152, 1280)
    assert _fallback_oa_for_intermediate(1152) == 4096

    dev = torch.device("cpu")
    expected_dest = 3 if (inter % 128) == 64 else 2
    first = SimpleNamespace(
        geometry=(2 * inter, 5120 // 32, 1, 9, inter, 5120 // 32, experts, 8, 1, expected_dest, 2),
        scales=SimpleNamespace(storage=torch.zeros(64, dtype=torch.uint8, device=dev)),
    )
    second = SimpleNamespace(
        geometry=(5120, inter // 32, 1, 9, 5120, inter // 32, experts, 8, 1, expected_dest, 1),
        scales=SimpleNamespace(storage=torch.zeros(64, dtype=torch.uint8, device=dev)),
    )
    csf_dec = SimpleNamespace(first=first, second=second)
    ok, msg = _validate_csf_inline_planes(csf_dec, num_experts=experts, hidden=5120, intermediate=inter, device=dev)
    assert ok is True, msg

    bad_first = SimpleNamespace(
        geometry=(2 * inter + 1, 5120 // 32, 1, 9, inter, 5120 // 32, experts, 8, 1, expected_dest, 2),
        scales=first.scales,
    )
    ok_bad, _ = _validate_csf_inline_planes(
        SimpleNamespace(first=bad_first, second=second), num_experts=experts, hidden=5120, intermediate=inter, device=dev
    )
    assert ok_bad is False

    # CPU tensors cleanly return fits() == False without raising.
    x = torch.zeros((4, 5120), dtype=torch.bfloat16)
    assert PreparedDS41Mxfp4Megakernel.fits(x, SimpleNamespace(), top_k=6, score_func="sqrtsoftplus", renormalize=True, swiglu_limit=7.0) is False
    assert PreparedDS41FullLayerMegakernel.fits(x, SimpleNamespace(experts=SimpleNamespace()), top_k=6, score_func="sqrtsoftplus", renormalize=True, swiglu_limit=7.0) is False


def test_moe_trellismx_p8_and_trellismx_megakernel_feature_gating(monkeypatch):
    # TrellisMX P8 expert detection and skip_zero_scatter / reserve_sms feature-gating.
    p8_stub = SimpleNamespace(_is_trellis_p8=True)
    mxfp4_stub = SimpleNamespace(_is_trellis_p8=False)
    assert moe_component._is_trellismx_p8_experts(p8_stub) is True
    assert moe_component._is_trellismx_p8_experts(SimpleNamespace(_trellismx_p8_runtime=object())) is True
    assert moe_component._is_trellismx_p8_experts(mxfp4_stub) is False
    monkeypatch.setattr(moe_component, "_b12x_p8_supports_skip_zero_scatter", lambda: False)
    assert moe_component._p8_state_supports_skip_zero_scatter(SimpleNamespace(), SimpleNamespace()) is False
    assert moe_component._p8_state_supports_skip_zero_scatter(SimpleNamespace(), SimpleNamespace(skip_zero_scatter=True)) is True
    assert moe_component._p8_state_supports_skip_zero_scatter(
        SimpleNamespace(supports_skip_zero_scatter=True), SimpleNamespace()
    ) is True
    monkeypatch.undo()
    # Current b12x P8 state cleanly returns a boolean for skip_zero_scatter / reserve_sms probes.
    assert isinstance(moe_component._b12x_p8_supports_skip_zero_scatter(), bool)
    assert isinstance(moe_component._b12x_p8_supports_reserve_sms(), bool)

    # TrellisMX persistent layer megakernel rejects CPU tensors cleanly.
    x = torch.zeros((4, 5120), dtype=torch.bfloat16)
    assert (
        tmx_mega.PreparedDS41TrellisMXLayerMegakernel.fits(
            x,
            SimpleNamespace(experts=SimpleNamespace(experts=p8_stub)),
            top_k=6,
            score_func="sqrtsoftplus",
            renormalize=True,
            swiglu_limit=7.0,
            world_size=3,
        )
        is False
    )

    # TrellisMX persistent layer kernels expose supported world sizes and register custom ops cleanly.
    assert tmx_mega.has_trellismx_persistent_layer() is True
    assert set(tmx_mega.supported_trellismx_layer_world_sizes()) >= {1, 2, 3, 4}
    assert hasattr(torch.ops.flare, "ds41_trellismx_layer_megakernel")
    assert hasattr(torch.ops.flare, "ds41_trellismx_layer_post_norm")
    assert hasattr(torch.ops.flare, "ds41_trellismx_layer_post_norm_mxfp8")


def test_staged_cute_megakernel_sig_distinguishes_p8_scratch_nbytes():
    from hyperflare_recipes.recipes.deepseek41.staged import _cute_megakernel_sig

    layer_a = SimpleNamespace(
        cute_megakernel=SimpleNamespace(tokens=8, max_rows=8, p8_scratch_nbytes=1024, _p8_supports_prepacked=True),
        cute_megakernel_full_layer=True,
        mega_post_norm_fused=False,
        mega_post_norm_hc=None,
    )
    layer_b = SimpleNamespace(
        cute_megakernel=SimpleNamespace(tokens=8, max_rows=8, p8_scratch_nbytes=2048, _p8_supports_prepacked=True),
        cute_megakernel_full_layer=True,
        mega_post_norm_fused=False,
        mega_post_norm_hc=None,
    )
    assert _cute_megakernel_sig(layer_a) != _cute_megakernel_sig(layer_b)


def test_resident_max_concurrency_unified_export_scaling(monkeypatch):
    from dataclasses import replace
    from ignition.parameters import SpeculationParameters, UnifiedExportPlanEntry
    from hyperflare_recipes.recipes.deepseek41.recipe import DeepSeek41Parameters

    base = DeepSeek41Parameters(
        max_concurrency=16,
        row_shard_prefill=True,
        row_shard_attention=True,
        resident_max_concurrency=32,
        speculation=SpeculationParameters(draft_tokens=7, token_capacity=64, graph_budget=32),
        tiered_moe_offload=replace(DeepSeek41Parameters().tiered_moe_offload, enabled=True),
    )
    offload_child = replace(base, tiered_moe_offload=replace(base.tiered_moe_offload, enabled=True))
    resident_child = replace(base, tiered_moe_offload=replace(base.tiered_moe_offload, enabled=False))

    fake_entries = (
        UnifiedExportPlanEntry(label="offload", parameters=offload_child),
        UnifiedExportPlanEntry(label="resident", parameters=resident_child),
    )
    monkeypatch.setattr(
        DeepSeek41Parameters.__mro__[1],
        "unified_export_entries",
        lambda self, ctx, *, kernel_cache, staging_dir=None: fake_entries,
    )
    out = base.unified_export_entries(SimpleNamespace(world_size=3), kernel_cache=None)
    assert out is not None and len(out) == 2
    assert out[0].parameters.max_concurrency == 16
    assert out[0].parameters.row_shard_prefill is False
    assert "--resident-max-concurrency" in out[0].strip_flags
    assert out[1].parameters.max_concurrency == 32
    assert out[1].parameters.speculation.token_capacity == 128
    assert out[1].parameters.speculation.graph_budget == 64
    assert "--max-concurrency" in out[1].strip_flags
    assert ("--max-concurrency", "32") == tuple(out[1].extra_args[:2])
    assert "--speculative-token-capacity" in out[1].extra_args and "128" in out[1].extra_args
    assert "--speculative-graph-budget" in out[1].extra_args and "64" in out[1].extra_args


def test_quantized_projection_strided_a_propagates_to_blockscaled_query():
    from b12x import gemm as _b12x_gemm
    from b12x.gemm import blockscaled

    if not getattr(_b12x_gemm, "MXFP8_MM_BASES_SUPPORTS_STRIDED_A", False):
        pytest.skip("b12x without MXFP8_MM_BASES_SUPPORTS_STRIDED_A")
    # blockscaled.query_from_call accepts strided_a via **options; ensure strided_a=True reaches DenseGemmQuery.
    a_vals = torch.empty_strided((128, 5120, 1), (5328, 1, 1), dtype=torch.float8_e4m3fn, device="meta")
    a_sf = torch.empty_strided((32, 4, 1, 4, 40, 1), (16, 4, 40 * 512, 1, 512, 40 * 512), dtype=torch.float8_e8m0fnu, device="meta")
    b_vals = torch.empty((1152, 5120, 1), dtype=torch.float8_e4m3fn, device="meta")
    b_sf = torch.empty_strided((32, 4, 9, 4, 40, 1), (16, 4, 40 * 512, 1, 512, 9 * 40 * 512), dtype=torch.float8_e8m0fnu, device="meta")
    out = torch.empty((128, 1152, 1), dtype=torch.bfloat16, device="meta")
    q = blockscaled.query_from_call(
        (a_vals, a_sf),
        (b_vals, b_sf),
        out=out,
        ab_dtype="float8_e4m3fn",
        sf_dtype="float8_e8m0fnu",
        sf_vec_size=32,
        strided_a=True,
    )
    assert q.strided_a is True


def test_staged_infer_engram_l1_layout_uses_mix_tokens_for_projected():
    from hyperflare_recipes.recipes.deepseek41.staged import _infer_engram_l1_layout

    # On TP=4 / TrellisMX row-sharded prefill (engram_projection_gather=False), layer 0 projects
    # Engram for layer 1 with row count == engram.mix_tokens == 2 * shard_tokens (4096), NOT full 16384.
    stub_decoder = SimpleNamespace(
        engram_consumers={1: (2, False)},
        engram_projects={0: (1, SimpleNamespace(mix_tokens=4096))},
        layers=[SimpleNamespace(tokens=16384)],
        shard_tokens=2048,
        half_tokens=8192,
        ffn_engram_overlaps={},
        ffn_proj_weight_overlaps={},
        ffn_engram_blk0_prefetches={},
    )
    layout, specs = _infer_engram_l1_layout(stub_decoder, torch.device("cpu"))
    assert layout.has_projected is True
    assert len(specs) == 1
    assert specs[0].shape == (4096, 25600)
    assert specs[0].dtype == torch.bfloat16


# ---------------------------------------------------------------------------
# 5. Collectives Deltas, Indexer Bench Cap, Vocab Summary & Decoder Helpers
# ---------------------------------------------------------------------------


def test_collectives_signatures_indexer_cap_and_misc_helpers():
    assert "own_source" in inspect.signature(ConcurrentAllReduce.start).parameters
    assert "has_live_rows" in inspect.signature(PreparedAllReduce.__init__).parameters
    assert "anchors" in inspect.signature(ConcurrentGatherShards.start).parameters
    assert hasattr(torch.ops.flare, "order_barrier")

    # Session-scoped indexer benchmark cap (no mutable process-global state).
    assert mxfp4_indexer_fixture.resolve_benchmark_cache_bytes(None) == (96 << 20)
    sess_a = SimpleNamespace(indexer_bench_cap_bytes=48 << 20)
    sess_b = SimpleNamespace(indexer_bench_cap_bytes=32 << 20)
    assert mxfp4_indexer_fixture.resolve_benchmark_cache_bytes(sess_a) == (48 << 20)
    assert mxfp4_indexer_fixture.resolve_benchmark_cache_bytes(sess_b) == (32 << 20)
    assert mxfp4_indexer_fixture.resolve_benchmark_cache_bytes(SimpleNamespace()) == (96 << 20)
    class _WeakSession:
        pass
    ws = _WeakSession()
    mxfp4_indexer_fixture.set_benchmark_cache_bytes(ws, 24 << 20)
    assert mxfp4_indexer_fixture.resolve_benchmark_cache_bytes(ws) == (24 << 20)
    mxfp4_indexer_fixture.set_benchmark_cache_bytes(ws, None)
    assert mxfp4_indexer_fixture.resolve_benchmark_cache_bytes(ws) == (96 << 20)
    with pytest.raises(ValueError, match="positive integer"):
        mxfp4_indexer_fixture.set_benchmark_cache_bytes(ws, 0)
    with pytest.raises(ValueError, match="indexer_bench_cap_bytes"):
        mxfp4_indexer_fixture.resolve_benchmark_cache_bytes(SimpleNamespace(indexer_bench_cap_bytes=0))

    assert verification_summary_words(1) == 32
    assert verification_summary_words(6) == 32
    assert verification_summary_words(16) == 64

    res = torch.arange(2 * 4 * 8, dtype=torch.float32).view(2, 4, 8).to(torch.bfloat16)
    torch.testing.assert_close(_mean_four_streams_bf16(res), res.float().mean(dim=1).to(torch.bfloat16))
    mix = initial_mix(4, torch.device("cpu"), functional=True)
    assert mix.shape == (4, 4) and torch.allclose(mix, torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 4))
    pads = allocate_mma_pads((((4, 8), torch.uint8),), torch.device("cpu"))
    assert pads is not None and len(pads) == 1 and pads[0].shape == (4, 8)


# ---------------------------------------------------------------------------
# 6. Clean-Architecture Audit Invariants
# ---------------------------------------------------------------------------


def test_clean_port_has_no_brrr_or_flare_ds41_env_sprawl():
    ds41_dir = Path(__file__).resolve().parents[2] / "hyperflare_recipes" / "recipes" / "deepseek41"
    assert not (ds41_dir / "brrr").exists()
    assert not (ds41_dir / "brrr.py").exists()
    for py_file in sorted(ds41_dir.glob("*.py")):
        text = py_file.read_text(encoding="utf-8")
        assert "os.environ" not in text or py_file.name == "attention.py", f"unexpected os.environ in {py_file.name}"
        assert "os.getenv" not in text, f"unexpected os.getenv in {py_file.name}"
        assert "ignition.components.collectives" not in text, f"legacy collectives import in {py_file.name}"
        for line in text.splitlines():
            stripped = line.strip()
            if stripped.startswith("#") or "Replaces ad-hoc" in stripped:
                continue
            assert "FLARE_DS41_" not in stripped, f"found FLARE_DS41_ in {py_file.name}: {stripped}"


# ---------------------------------------------------------------------------
# 7. Typed Policy, Collectives, Engram & Regression Unit Tests (MXFP4 + TrellisMX)
# ---------------------------------------------------------------------------


def test_policy_defaults_and_validation_all_regimes():
    # MXFP4 TP3 resident
    pol_tp3 = DeepSeek41TP3Policy.resolve(
        world_size=3,
        prefill_chunk_size=12288,
        row_shard_prefill=True,
        row_shard_attention=True,
        packed_prefill=True,
        vocabulary_parallel_sampling=True,
    )
    assert pol_tp3.memory.examples_pool_flush_bytes == (16 << 20)
    assert pol_tp3.prefill.half_slot_prefill_ar is True
    assert pol_tp3.prefill.chunked_live_rows_ar is True
    assert pol_tp3.prefill.boundary_unblock_val_gather is True
    assert pol_tp3.prefill.boundary_overlap_cr_mlp1b is True
    assert pol_tp3.prefill.hide_wob_before_qb is True
    assert pol_tp3.prefill.defer_l0_engram_blk0 is True
    assert pol_tp3.prefill.engram_quad_quant is True
    assert pol_tp3.prefill.packed_stream_engram_wg is True
    assert pol_tp3.prefill.overlap_engram_lookup is True
    assert pol_tp3.prefill.decouple_engram_dma is True
    assert pol_tp3.prefill.decollide_engram1_mlp0 is True
    assert pol_tp3.prefill.pace_engram_cr_mlp1 == 2
    assert pol_tp3.prefill.fix_l14_engram_overlap is True
    assert pol_tp3.decode.engram2_stage1_layer == 10
    assert pol_tp3.decode.engram2_stage2_layer == 13
    assert pol_tp3.decode.l0_engram_post_megakernel is True
    assert pol_tp3.decode.markov_batched_opt == 3
    assert pol_tp3.decode.draft_head_auto_act is True
    assert pol_tp3.decode.draft_head_act_scale == 1.0

    # TrellisMX offload TP=1 vs TP=2
    pol_tmx_off_tp1 = DeepSeek41TP3Policy.resolve(
        world_size=1, prefill_chunk_size=4096, trellismx=True, tiered_offload=True
    )
    assert pol_tmx_off_tp1.memory.examples_pool_flush_bytes == (16 << 20)
    assert pol_tmx_off_tp1.prefill.chunked_live_rows_ar is True
    assert pol_tmx_off_tp1.decode.markov_batched_opt == 3
    assert pol_tmx_off_tp1.decode.draft_head_auto_act is True
    assert pol_tmx_off_tp1.decode.engram2_stage1_layer is None
    assert pol_tmx_off_tp1.decode.engram2_stage2_layer is None
    assert pol_tmx_off_tp1.decode.l0_engram_post_megakernel is False

    pol_tmx_off_tp2 = DeepSeek41TP3Policy.resolve(
        world_size=2, prefill_chunk_size=4096, trellismx=True, tiered_offload=True
    )
    assert pol_tmx_off_tp2.decode.engram2_stage1_layer == 10
    assert pol_tmx_off_tp2.decode.engram2_stage2_layer == 13
    assert pol_tmx_off_tp2.decode.l0_engram_post_megakernel is True
    assert pol_tmx_off_tp2.decode.markov_batched_opt == 3
    assert pol_tmx_off_tp2.decode.draft_head_auto_act is True

    # Typed validation guards
    from hyperflare_recipes.recipes.deepseek41.tp3_policy import DecodeFusionPolicy

    with pytest.raises(ValueError, match="pace_engram_cr_mlp1"):
        PrefillSchedulePolicy(pace_engram_cr_mlp1=3)
    with pytest.raises(ValueError, match="draft_head_act_scale"):
        DecodeFusionPolicy(draft_head_act_scale=0.0)
    with pytest.raises(ValueError, match="engram2_stage1_layer"):
        DecodeFusionPolicy(engram2_stage1_layer=13, engram2_stage2_layer=10)


def test_unquantized_projection_persistent_flags_wiring(monkeypatch):
    from hyperflare_recipes.components import linear as linear_mod

    recorded_calls = []

    def _fake_mm(source, weight, *, out=None, plan=None, bias=None, alpha=1.0, flags=None):
        recorded_calls.append({"flags": flags, "alpha": alpha, "bias": bias, "plan": plan})
        return out

    monkeypatch.setattr(linear_mod.bf16_gemv, "mm", _fake_mm)

    proj = linear_mod.UnquantizedProjection.__new__(linear_mod.UnquantizedProjection)
    proj.dense = False
    proj.alpha = 1.0
    proj.bias = None
    proj.plan = SimpleNamespace(handle=7)
    proj.weight = torch.zeros((4, 8), dtype=torch.bfloat16)
    proj._device = torch.device("cpu")
    proj._gemv_supports_alpha = False
    proj._gemv_supports_flags = True
    proj.persistent_flags = torch.zeros((16,), dtype=torch.uint32)

    src = torch.zeros((2, 8), dtype=torch.bfloat16)
    out = torch.zeros((2, 4), dtype=torch.bfloat16)
    res = proj.run_into(src, out)
    assert res is out
    assert len(recorded_calls) == 1
    assert recorded_calls[0]["flags"] is proj.persistent_flags


def test_prepared_chunked_allreduce_live_rows_and_half_slot():
    from hyperflare_recipes.components.collectives import PreparedChunkedAllReduce

    seen_calls = []

    class _FakePart:
        def __init__(self):
            self.fused_addend = False
            self.dynamic_live_rows = True

        def __call__(self, src, out, *, dependencies=(), addend=None, live_rows=None):
            seen_calls.append((src.shape[0], int(live_rows.item()), len(dependencies), addend is not None))
            out.copy_(src)
            return out

    chunked = PreparedChunkedAllReduce.__new__(PreparedChunkedAllReduce)
    chunked.bounds = [(0, 4), (4, 8), (8, 12)]
    chunked.parts = [_FakePart(), _FakePart(), _FakePart()]
    chunked.fused_addend = False
    chunked.dynamic_live_rows = True
    chunked.output = None
    chunked.output_layout = ((12, 16), (16, 1), torch.bfloat16)

    src = torch.arange(12 * 16, dtype=torch.bfloat16).view(12, 16)
    live = torch.tensor([6], dtype=torch.int32)
    out = chunked(src, live_rows=live)
    assert torch.equal(out, src)
    assert [c[0] for c in seen_calls] == [4, 4, 4]
    assert [c[1] for c in seen_calls] == [4, 2, 0]
    assert [c[2] for c in seen_calls] == [0, 1, 1]

    with pytest.raises(ValueError, match="requires live_rows"):
        chunked(src)

    assert "has_live_rows" in inspect.signature(PreparedChunkedAllReduce.__init__).parameters
    assert "live_rows" in inspect.signature(PreparedChunkedAllReduce.__call__).parameters


def test_configure_engram_side_l10_l13_and_l0_post_megakernel():
    from hyperflare_recipes.recipes.deepseek41.decoder import PreparedLayer, configure_engram_side
    from hyperflare_recipes.recipes.deepseek41.staged import _engram_side_maps

    class _FakeEngram:
        def __init__(self, *, wait_handle=0, use_all_gather=False):
            self.use_all_gather = use_all_gather
            self.lookup = SimpleNamespace(wait=SimpleNamespace(handle=wait_handle))
            self.enable_calls = []
            self.events = []

        def enable_side(self, *, split=False, stage1_only=False):
            self.enable_calls.append((split, stage1_only))
            return self

        def start_stage1(self, anchor, metadata, tokens=None):
            self.events.append(("start_stage1", tokens))
            return "s1_token"

        def finish_stage1(self, side, dep):
            self.events.append(("finish_stage1", side, tuple(dep.shape)))
            return "partial"

        def reduce_partial(self, partial):
            self.events.append(("reduce_partial", partial))
            return "projected_engram"

    def _make_stub_layer(*, engram=None, full_mega=False):
        return SimpleNamespace(
            boundary=None,
            engram=engram,
            engram_side=None,
            engram_side_consumer=None,
            engram_side_post_megakernel=None,
            engram_side_post_megakernel_consumer=None,
            engram_side_stage1=None,
            engram_side_stage1_consumer=None,
            engram_side_stage2=None,
            engram_side_stage2_consumer=None,
            cute_megakernel=object() if full_mega else None,
            cute_megakernel_full_layer=full_mega,
            attention=None,
            tokens=16,
        )

    # Full 16-layer layout (Engram at L1 and L14) with explicit stage1=10, stage2=13, l0_post_megakernel=True
    eng1 = _FakeEngram()
    eng14 = _FakeEngram()
    layers = [_make_stub_layer(full_mega=(i == 0)) for i in range(16)]
    layers[1].engram = eng1
    layers[14].engram = eng14

    configure_engram_side(
        layers,
        frozenset({1, 14}),
        "decode",
        split=True,
        dsa_overlap=True,
        tokens=16,
        stage1_layer=10,
        stage2_layer=13,
        l0_post_megakernel=True,
    )
    assert layers[0].engram_side_post_megakernel is eng1
    assert layers[0].engram_side_post_megakernel_consumer == 1
    assert layers[0].engram_side is None
    assert eng1.enable_calls == [(False, True)]
    assert layers[10].engram_side_stage1 is eng14
    assert layers[10].engram_side_stage1_consumer == 14
    assert layers[13].engram_side_stage2 is eng14
    assert layers[13].engram_side_stage2_consumer == 14
    assert eng14.enable_calls == [(True, False)]

    # Verify staged.py _engram_side_maps tracks engram_side_post_megakernel cleanly
    s1_map, s2_map, proj_map, cons_map = _engram_side_maps(SimpleNamespace(layers=layers))
    assert s1_map == {10: 14}
    assert s2_map == {13: 14}
    assert proj_map == {0: 1, 13: 14}
    assert cons_map[1] is eng1 and cons_map[14] is eng14

    # Readiness barrier present (wait_handle != 0) must fall back to regular engram_side
    eng1_wait = _FakeEngram(wait_handle=99)
    layers_wait = [_make_stub_layer(full_mega=True), _make_stub_layer(engram=eng1_wait)]
    configure_engram_side(layers_wait, frozenset({1}), "decode", l0_post_megakernel=True)
    assert layers_wait[0].engram_side is eng1_wait
    assert layers_wait[0].engram_side_post_megakernel is None

    # Verify PreparedLayer._run runs start_stage1 -> attention -> cute_megakernel -> finish_stage1 -> reduce_partial
    call_order = []
    mega_out = torch.ones((4, 8), dtype=torch.bfloat16)

    class _FakeMega:
        def run_full_layer(self, attended, residual, post, comb, attn_mix, pos, **kw):
            call_order.append("cute_megakernel")
            return mega_out, (residual, post, comb), attn_mix

    class _FakeAttn:
        ratio = 0

        def __call__(self, normalized, metadata, selection, **kw):
            call_order.append("attention")
            return torch.zeros_like(normalized), None, selection

    eng_rt = _FakeEngram()
    orig_start = eng_rt.start_stage1
    orig_finish = eng_rt.finish_stage1
    orig_reduce = eng_rt.reduce_partial
    eng_rt.start_stage1 = lambda a, m, tokens=None: (call_order.append("start_stage1"), orig_start(a, m, tokens))[1]
    eng_rt.finish_stage1 = lambda s, d: (call_order.append("finish_stage1"), orig_finish(s, d))[1]
    eng_rt.reduce_partial = lambda p: (call_order.append("reduce_partial"), orig_reduce(p))[1]

    layer0 = PreparedLayer.__new__(PreparedLayer)
    layer0.engram = None
    layer0.engram_side = None
    layer0.engram_side_post_megakernel = eng_rt
    layer0.engram_side_stage1 = None
    layer0.engram_side_stage2 = None
    layer0.engram_low_prio_mode = "off"
    layer0.cute_megakernel = _FakeMega()
    layer0.cute_megakernel_full_layer = True
    layer0.has_image_mask = False
    layer0.has_valid_tokens = False
    layer0.steering = None
    layer0.post = None
    layer0.attention = _FakeAttn()
    layer0.attention_hc = lambda src, pre_mix, pre_out: (src, pre_mix, pre_mix, src[:, 0, :])
    layer0.split_mhc = False

    handoff = []
    res_in = torch.zeros((4, 4, 8), dtype=torch.bfloat16)
    pm_in = torch.zeros((4, 4), dtype=torch.bfloat16)
    meta = SimpleNamespace(token_ids=torch.zeros((4,), dtype=torch.int64), live_counts=torch.tensor([4]))
    idxs = SimpleNamespace(angles=None, position=None)
    layer0._run((res_in,), pm_in, meta, idxs, (None, None, None), engram_handoff=handoff)
    assert call_order == ["start_stage1", "attention", "cute_megakernel", "finish_stage1", "reduce_partial"]
    assert handoff == ["projected_engram"]


def test_engram_quad_quant_cpu_bit_exact():
    from hyperflare_recipes.recipes.deepseek41.engram import (
        _engram_permute3_quad_quant_mxfp8,
        _engram_permute3_quant_mxfp8,
    )

    torch.manual_seed(42)
    local_cols = 256
    quad_rows = 32
    chunks = [torch.randn((3, quad_rows, local_cols), dtype=torch.bfloat16) for _ in range(4)]
    q_vals, q_smma = _engram_permute3_quad_quant_mxfp8(*chunks, local_cols)
    ref_vals, ref_smma = _engram_permute3_quant_mxfp8(torch.cat(chunks, dim=1), local_cols)
    assert torch.equal(q_vals.view(torch.uint8), ref_vals.view(torch.uint8))
    assert torch.equal(q_smma, ref_smma)

    # Also test 2D [quad_rows, 3 * local_cols] input layout
    chunks_2d = [c.permute(1, 0, 2).reshape(quad_rows, 3 * local_cols).contiguous() for c in chunks]
    q2_vals, q2_smma = _engram_permute3_quad_quant_mxfp8(*chunks_2d, local_cols)
    assert torch.equal(q2_vals.view(torch.uint8), ref_vals.view(torch.uint8))
    assert torch.equal(q2_smma, ref_smma)


def test_draft_head_auto_act_scale_and_markov_opts():
    from hyperflare_recipes.components import vocabulary_sampling
    from hyperflare_recipes.recipes.deepseek41.dspark import _persistent_draft_head_act_scale

    s1 = _persistent_draft_head_act_scale(torch.device("cpu"), 1.0)
    s2 = _persistent_draft_head_act_scale(torch.device("cpu"), 2.5)
    assert s1.dtype == torch.float32 and s1.shape == (1,) and float(s1.item()) == 1.0
    assert s2.dtype == torch.float32 and s2.shape == (1,) and float(s2.item()) == 2.5

    assert vocabulary_sampling.ALLOWED_MARKOV_BATCHED_OPTS == (0, 1, 2, 3)
    assert vocabulary_sampling.DEFAULT_MARKOV_BATCHED_OPT == 3


def test_block_fp8_weights_untiled_and_wo_allocate_non_persistent_5d_shapes(monkeypatch):
    """5D float8_e4m3fn tiled WO buffers stay transient for all topologies (rep_wob, TP3, TP4, full)."""
    from hyperflare_recipes.components import block_fp8_weights

    persistent_calls: list[tuple[tuple[int, ...], torch.dtype]] = []

    def _fake_persistent_empty(shape, dtype, device, **kwargs):
        shape_t = tuple(shape)
        persistent_calls.append((shape_t, dtype))
        return torch.empty(shape_t, dtype=dtype, device=device)

    monkeypatch.setattr(block_fp8_weights, "persistent_empty", _fake_persistent_empty)
    assert not hasattr(block_fp8_weights, "WO_TILED_SHAPES")

    tiled_shapes = (
        (1, 40, 64, 128, 128),  # wo_b rep_wob=True (m=5120, k=8192)
        (3, 16, 32, 64, 128),   # TP3 wo_a
        (2, 16, 32, 64, 128),   # TP4 wo_a
        (8, 16, 32, 64, 128),   # full replicated wo_a
    )
    for alloc in (
        block_fp8_weights._untiled_allocate,
        block_fp8_weights._wo_allocate(tiled=False, retain_scale_rows=True),
        block_fp8_weights._wo_allocate(tiled=False, retain_scale_rows=False),
    ):
        persistent_calls.clear()
        for shp in tiled_shapes:
            buf = alloc(shp, torch.float8_e4m3fn, torch.device("meta"))
            assert tuple(buf.shape) == shp
        assert persistent_calls == [], f"5D FP8 tiled buffer leaked into persistent pool: {persistent_calls}"

        # 2D/3D values and 6D scale_mma MUST still go to persistent_empty.
        alloc((5120, 8192), torch.float8_e4m3fn, torch.device("meta"))
        alloc((3, 1024, 4096), torch.float8_e4m3fn, torch.device("meta"))
        alloc((32, 40, 32, 4, 4, 1), torch.float8_e8m0fnu, torch.device("meta"))
        assert len(persistent_calls) == 3

    # When retain_scale_rows=False, 3D float8_e8m0fnu scale_rows is also transient.
    persistent_calls.clear()
    alloc_drop = block_fp8_weights._wo_allocate(tiled=False, retain_scale_rows=False)
    alloc_drop((1, 5120, 256), torch.float8_e8m0fnu, torch.device("meta"))
    assert persistent_calls == []

    # When tiled=True, 5D float8_e4m3fn goes to persistent_empty.
    alloc_tiled = block_fp8_weights._wo_allocate(tiled=True, retain_scale_rows=False)
    alloc_tiled((1, 40, 64, 128, 128), torch.float8_e4m3fn, torch.device("meta"))
    assert persistent_calls == [((1, 40, 64, 128, 128), torch.float8_e4m3fn)]

    # Explicit retain_linear_scale_rows constructor parameter on BlockFP8WeightLoader.
    sig = inspect.signature(block_fp8_weights.BlockFP8WeightLoader.__init__)
    assert "retain_linear_scale_rows" in sig.parameters
    assert sig.parameters["retain_linear_scale_rows"].default is True
    loader_drop = block_fp8_weights.BlockFP8WeightLoader(
        SimpleNamespace(metadata_path=Path(".")),
        torch.device("cpu"),
        retain_linear_scale_rows=False,
    )
    assert loader_drop.retain_linear_scale_rows is False


def test_decoder_propagates_fuse_decode_prologue_to_attention_indices(monkeypatch):
    """PreparedDecoder explicitly propagates DecodeFusionPolicy.fuse_decode_prologue to AttentionIndices."""
    from hyperflare_recipes.recipes.deepseek41 import decoder as ds41_decoder
    from hyperflare_recipes.recipes.deepseek41.tp3_policy import DecodeFusionPolicy

    recorded_kwargs: list[dict] = []

    class _StopInit(Exception):
        pass

    class _SpyAttentionIndices:
        def __init__(self, metadata, **kwargs):
            recorded_kwargs.append(kwargs)
            if len(recorded_kwargs) >= 2:
                raise _StopInit()

    monkeypatch.setattr(ds41_decoder, "AttentionIndices", _SpyAttentionIndices)
    monkeypatch.setattr(
        ds41_decoder,
        "PreparedTableRequests",
        lambda *a, **kw: SimpleNamespace(supports_split_publish=False),
    )

    for want_fuse in (False, True):
        recorded_kwargs.clear()
        pol = DeepSeek41TP3Policy(
            world_size=1,
            prefill_chunk_size=128,
            row_shard_prefill=False,
            row_shard_attention=False,
            decode=DecodeFusionPolicy(fuse_decode_prologue=want_fuse),
        )
        fake_meta = SimpleNamespace(
            positions=torch.zeros((256,), dtype=torch.int32),
            token_ids=torch.zeros((256,), dtype=torch.int64),
            starts=torch.zeros((1,), dtype=torch.int32),
            max_query_tokens=256,
            page_table=torch.zeros((1, 1), dtype=torch.int32),
            requests=torch.zeros((256,), dtype=torch.int32),
        )
        fake_suffix_meta = SimpleNamespace(
            positions=torch.zeros((128,), dtype=torch.int32),
            token_ids=torch.zeros((128,), dtype=torch.int64),
            starts=torch.zeros((1,), dtype=torch.int32),
            max_query_tokens=128,
            page_table=torch.zeros((1, 1), dtype=torch.int32),
            requests=torch.zeros((128,), dtype=torch.int32),
        )
        fake_scratch = SimpleNamespace(
            hidden=torch.zeros((256, 16), dtype=torch.bfloat16),
            embedding=torch.zeros((256, 16), dtype=torch.bfloat16),
            local_logits=torch.zeros((256, 16), dtype=torch.float32),
            logits=torch.zeros((256, 16), dtype=torch.float32),
            attention=SimpleNamespace(output=torch.zeros((256, 16), dtype=torch.bfloat16)),
        )
        fake_weights = SimpleNamespace(
            config=SimpleNamespace(
                text={
                    "compress_ratios": [0, 1, 2],
                    "num_hidden_layers": 3,
                    "hidden_size": 16,
                    "rope_theta": 10000.0,
                    "qk_rope_head_dim": 64,
                },
                decoder_start=2,
                sources=(),
                draft=None,
            ),
            shard=SimpleNamespace(rank=0, world_size=1),
            layers=[SimpleNamespace(engram=None, experts=SimpleNamespace(experts=None)) for _ in range(3)],
            embedding=torch.zeros((32, 16), dtype=torch.bfloat16),
            replicated_attention=None,
            draft=None,
        )
        fake_pool = SimpleNamespace(
            config=fake_weights.config,
            pages={},
        )
        fake_packing = SimpleNamespace(
            replay_start=torch.zeros((1,), dtype=torch.int32),
            metadata=fake_suffix_meta,
        )
        monkeypatch.setattr(ds41_decoder, "PreparedDecoderSuffix", lambda *a, **kw: fake_packing)
        monkeypatch.setattr(ds41_decoder, "Rotary", lambda *a, **kw: SimpleNamespace())
        examples = {
            ("decoder.suffix_scratch", fake_scratch.hidden.shape[0], 1, fake_scratch.embedding.device): fake_scratch,
        }
        with pytest.raises(_StopInit):
            ds41_decoder.PreparedDecoder(
                fake_weights,
                SimpleNamespace(),
                fake_scratch,
                fake_meta,
                fake_pool,
                mode="prefill",
                runtime=None,
                vocabulary_runtime=None,
                coordinator=None,
                session=SimpleNamespace(),
                name="dec",
                workspace=None,
                examples=examples,
                policy=pol,
            )
        assert len(recorded_kwargs) == 2
        assert recorded_kwargs[0]["fuse_decode_prologue"] is want_fuse
        assert recorded_kwargs[1]["fuse_decode_prologue"] is want_fuse


def test_manifest_parameters_omits_legacy_default_weight_fingerprints():
    """Legacy default layouts omit target/draft weight fingerprints for --reuse-weights compatibility."""
    from ignition.parameters import ParameterContext, ParameterScope, SpeculationParameters
    from hyperflare_recipes.recipes.deepseek41.recipe import DeepSeek41Parameters

    sm120 = SimpleNamespace(capability=(12, 0), total_bytes=96 << 30, integrated=False)

    # Legacy default (e.g. TP8 / shared-extents baseline, no steering_sidecar): omits both fingerprints.
    tp8_params = DeepSeek41Parameters(
        prefill_chunk=4096,
        row_shard_prefill=True,
        row_shard_attention=True,
        speculation=SpeculationParameters(method="dspark", draft_tokens=7),
    )
    tp8_ctx = ParameterContext(world_size=8, gpus=(sm120,) * 8)
    tp8_keys = {k for k, _, _ in tp8_params.manifest_parameters(tp8_ctx)}
    assert "deepseek41.target_weight_layout_fingerprint" not in tp8_keys
    assert "deepseek41.draft_weight_layout_fingerprint" not in tp8_keys

    # TP4 resident emits target fingerprint iff strided_compressor_gemm (fused vg) diverges from legacy,
    # and always omits draft fingerprint.
    tp4_ctx = ParameterContext(world_size=4, gpus=(sm120,) * 4)
    tp4_pol = tp8_params.resolve_policy(tp4_ctx)
    tp4_keys = {k for k, _, _ in tp8_params.manifest_parameters(tp4_ctx)}
    assert ("deepseek41.target_weight_layout_fingerprint" in tp4_keys) is tp4_pol.prefill.strided_compressor_gemm
    assert "deepseek41.draft_weight_layout_fingerprint" not in tp4_keys

    # SM120 TP3 all-resident: emits BOTH target and draft fingerprints.
    tp3_ctx = ParameterContext(world_size=3, gpus=(sm120,) * 3)
    tp3_entries = {k: (s, v) for k, s, v in tp8_params.manifest_parameters(tp3_ctx)}
    assert tp3_entries["deepseek41.target_weight_layout_fingerprint"][0] == ParameterScope.TARGET_WEIGHT
    assert tp3_entries["deepseek41.draft_weight_layout_fingerprint"][0] == ParameterScope.DRAFT_WEIGHT

    # Policy rep_wob=True and strided_compressor_gemm=True diverge from legacy default target layout.
    legacy_pol = DeepSeek41TP3Policy.resolve(world_size=4, prefill_chunk_size=4096, shared_extents=True)
    assert legacy_pol.has_non_legacy_target_weight_layout() is False
    assert legacy_pol.has_non_legacy_draft_weight_layout() is False
    rep_wob_pol = replace(legacy_pol, memory=replace(legacy_pol.memory, rep_wob=True))
    assert rep_wob_pol.has_non_legacy_target_weight_layout() is True
    scg_pol = replace(legacy_pol, prefill=replace(legacy_pol.prefill, strided_compressor_gemm=True))
    assert scg_pol.has_non_legacy_target_weight_layout() is True
    assert scg_pol.target_weight_layout_fingerprint() != legacy_pol.target_weight_layout_fingerprint()


def test_split_draft_pre_sliced_skips_unused_embedding_when_staged(monkeypatch):
    """PreparedDraftConfidence skips unused PreparedEmbedding when pre-sliced + staged + logit_offset != 0."""
    from hyperflare_recipes.components import embedding as emb_mod
    from hyperflare_recipes.components import split_draft

    embed_called = []

    def _fail_embed(*args, **kwargs):
        embed_called.append(args)
        raise AssertionError("PreparedEmbedding should not be allocated when staged and offset == 0")

    class _FakeLinear:
        def __init__(self, features, weight, logits, *, session, name, bias=None):
            self.weight = weight

        def functional(self, *, session):
            return lambda x: x @ self.weight.T

    monkeypatch.setattr(emb_mod, "PreparedEmbedding", _fail_embed)
    monkeypatch.setattr(split_draft, "UnquantizedProjection", _FakeLinear)

    batch, width, hidden, rank, vocab = 2, 4, 8, 4, 16
    depth = width - 1
    owner = SimpleNamespace(logit_offset=2, session=SimpleNamespace())
    source = SimpleNamespace(
        owner=owner,
        batch=batch,
        width=width,
        full_proposal=SimpleNamespace(stage_rows=True, batched_finish=True),
        draft=SimpleNamespace(
            head_hidden_shape=(batch * 7, hidden),
            head_hidden_pre_sliced=True,
            logit_slice=(2, 2 + depth),
        ),
        markov=SimpleNamespace(embed=SimpleNamespace(weight=torch.zeros((vocab, rank), dtype=torch.bfloat16))),
    )
    weight = torch.zeros((1, hidden + rank), dtype=torch.bfloat16)
    conf = split_draft.PreparedDraftConfidence(source, weight, torch.empty((batch, depth)), name="c.pre_sliced")
    assert conf.use_staged is True
    assert conf.offset == 0
    assert conf.embedding is None
    assert embed_called == []


def test_megakernels_reject_non_none_token_scale():
    """Full-layer MXFP4 and TrellisMX megakernels reject non-None token_scale explicitly."""
    mxfp4_layer = object.__new__(PreparedDS41FullLayerMegakernel)
    tmx_layer = object.__new__(tmx_mega.PreparedDS41TrellisMXLayerMegakernel)
    dummy = torch.zeros((4, 8), dtype=torch.bfloat16)
    for obj in (mxfp4_layer, tmx_layer):
        with pytest.raises(ValueError, match="token_scale"):
            obj.run_full_layer(dummy, dummy, dummy, dummy, dummy, None, angles=dummy, token_scale=torch.ones(4))
        with pytest.raises(ValueError, match="token_scale"):
            obj.run_post_norm(dummy, dummy, dummy, dummy, dummy, None, dummy, angles=dummy, token_scale=torch.ones(4))


def test_release_preparation_session_owners_tight_tp3_and_default():
    """tight_tp3_resident releases tuning, example, and program owners; default releases example and program owners."""
    from hyperflare_recipes.recipes.deepseek41.bootstrap import _release_preparation_session_owners

    calls: list[str] = []

    class _SessionWithExampleRelease:
        def clear_tuning_owners(self):
            calls.append("clear_tuning_owners")

        def release_example_owners(self):
            calls.append("release_example_owners")

        def reclaim_programs(self):
            calls.append("reclaim_programs")

    class _SessionWithoutExampleRelease:
        def clear_tuning_owners(self):
            calls.append("clear_tuning_owners")

    _release_preparation_session_owners(_SessionWithExampleRelease(), tight_tp3_resident=True)
    assert calls == ["clear_tuning_owners", "release_example_owners", "reclaim_programs"]

    calls.clear()
    _release_preparation_session_owners(_SessionWithExampleRelease(), tight_tp3_resident=False)
    assert calls == ["release_example_owners", "reclaim_programs"]

    calls.clear()
    _release_preparation_session_owners(_SessionWithoutExampleRelease(), tight_tp3_resident=True)
    assert calls == ["clear_tuning_owners"]

    calls.clear()
    _release_preparation_session_owners(_SessionWithoutExampleRelease(), tight_tp3_resident=False)
    assert calls == []


def test_release_core_storage_preparation_caches_rotates_pool_on_tight_tp3(monkeypatch):
    """_release_core_storage_preparation_caches clears idle retained pool and rotates MemPool on tight TP=3."""
    from hyperflare_recipes.recipes.deepseek41.bootstrap import _release_core_storage_preparation_caches

    events: list[str] = []

    class _FakeScope:
        def __init__(self, label: str):
            self.label = label

        def __enter__(self):
            events.append(f"enter:{self.label}")
            return self

        def __exit__(self, exc_type, exc, tb):
            events.append(f"exit:{self.label}")

    class _FakePool:
        def __init__(self, alloc):
            self.alloc = alloc
            self.id = ("new_pool", id(self))

    class _FakeAllocator:
        def allocator(self):
            return "raw_alloc"

    monkeypatch.setattr(torch.cuda, "synchronize", lambda dev=None: events.append("sync"))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: events.append("empty_cache"))
    monkeypatch.setattr(torch.cuda, "MemPool", _FakePool)
    monkeypatch.setattr(
        torch.cuda,
        "use_mem_pool",
        lambda pool, device=None: _FakeScope(f"pool:{pool.id[0]}"),
    )

    old_pool = SimpleNamespace(id=("old_pool", 1))
    cs = SimpleNamespace(
        device=torch.device("cpu"),
        _retained_storage_depth=0,
        _retained_pool=object(),
        _scope=_FakeScope("old"),
        _allocator=_FakeAllocator(),
        _preparation_pools=set(),
        pool=old_pool,
    )

    # Non-tight mode drops idle _retained_pool but does NOT rotate core_storage.pool.
    _release_core_storage_preparation_caches(cs, torch.device("cpu"), tight_tp3_resident=False)
    assert cs._retained_pool is None
    assert cs.pool is old_pool
    assert events == []

    # Tight TP=3 mode rotates the MemPool and registers the new pool id.
    cs._retained_pool = object()
    _release_core_storage_preparation_caches(cs, torch.device("cpu"), tight_tp3_resident=True)
    assert cs._retained_pool is None
    assert cs.pool is not old_pool
    assert cs.pool.id in cs._preparation_pools
    assert events == ["sync", "exit:old", "enter:pool:new_pool", "empty_cache"]


def test_register_cublas_auxiliary_streams_trims_non_cublas_streams(monkeypatch):
    """Only cuBLAS-using DS41 side streams are seeded and arena aux seeding is skipped when index_side_stream is active."""
    from hyperflare_recipes.components import side_streams
    from hyperflare_recipes.recipes.deepseek41.bootstrap import (
        _CUBLAS_AUX_SIDE_STREAM_PURPOSES,
        _register_cublas_auxiliary_streams,
    )
    from hyperflare_recipes.recipes.deepseek41.tp3_policy import DeepSeek41TP3Policy

    assert _CUBLAS_AUX_SIDE_STREAM_PURPOSES == ("ds41-index", "dspark-context")

    fake_streams = {
        (0, "ds41-index", False, False): SimpleNamespace(name="ds41-index"),
        (0, "dspark-context", False, False): SimpleNamespace(name="dspark-context"),
        (0, "ds41-engram", True, False): SimpleNamespace(name="ds41-engram"),
        (0, "ds41-prefill-shared", False, False): SimpleNamespace(name="ds41-prefill-shared"),
        (0, "mhc", False, False): SimpleNamespace(name="mhc"),
        (0, "ds41-logprobs", False, False): SimpleNamespace(name="ds41-logprobs"),
    }
    monkeypatch.setattr(side_streams, "_STREAMS", fake_streams)

    class _SessionAttr:
        def __init__(self):
            self.added = []

        def add_auxiliary_streams(self, streams):
            self.added.extend(streams)

    class _SessionMethod(_SessionAttr):
        def __init__(self):
            super().__init__()
            self.skip_calls = []

        def set_skip_arena_aux_cublas_seed(self, value: bool):
            self.skip_calls.append(value)

    tp3_pol = DeepSeek41TP3Policy.resolve(
        world_size=3,
        prefill_chunk_size=18432,
        row_shard_prefill=True,
        row_shard_attention=True,
        vocabulary_parallel_sampling=True,
    )
    assert tp3_pol.decode.index_side_stream is True

    s_attr = _SessionAttr()
    _register_cublas_auxiliary_streams(s_attr, torch.device("cuda", 0), policy=tp3_pol)
    assert [s.name for s in s_attr.added] == ["ds41-index", "dspark-context"]
    assert getattr(s_attr, "_skip_arena_aux_cublas_seed", False) is True

    s_method = _SessionMethod()
    _register_cublas_auxiliary_streams(s_method, torch.device("cuda", 0), policy=tp3_pol)
    assert [s.name for s in s_method.added] == ["ds41-index", "dspark-context"]
    assert s_method.skip_calls == [True]

    # Conservative baseline (index_side_stream=False) keeps arena aux cuBLAS seeding enabled.
    baseline_pol = DeepSeek41TP3Policy.resolve(world_size=1, is_sm103=True)
    assert baseline_pol.decode.index_side_stream is False
    s_base = _SessionAttr()
    _register_cublas_auxiliary_streams(s_base, torch.device("cuda", 0), policy=baseline_pol)
    assert [s.name for s in s_base.added] == ["ds41-index", "dspark-context"]
    assert getattr(s_base, "_skip_arena_aux_cublas_seed", False) is False


def test_prefill_use_memop_sync_policy_and_dma_all_reduce_plumbing(monkeypatch):
    """Typed use_memop_sync is True on SM120 TP3/TP4 DMA profiles, False on baseline/non-DMA, and plumbed cleanly."""
    from dataclasses import replace

    from hyperflare_recipes.components.collectives import create_dma_all_reduce_runtime
    from hyperflare_recipes.recipes.deepseek41 import bootstrap as ds_bootstrap
    from hyperflare_recipes.recipes.deepseek41 import recipe as ds_recipe
    from hyperflare_recipes.recipes.deepseek41.tp3_policy import (
        DeepSeek41TP3Policy,
        PrefillSchedulePolicy,
    )

    assert PrefillSchedulePolicy().use_memop_sync is False

    pol_tp3 = DeepSeek41TP3Policy.resolve(
        world_size=3,
        prefill_chunk_size=18432,
        row_shard_prefill=True,
        row_shard_attention=True,
        vocabulary_parallel_sampling=True,
    )
    assert pol_tp3.prefill.prefill_dma is True
    assert pol_tp3.prefill.use_memop_sync is True

    pol_tp4 = DeepSeek41TP3Policy.resolve(
        world_size=4,
        prefill_chunk_size=8192,
        row_shard_prefill=True,
        row_shard_attention=True,
    )
    assert pol_tp4.prefill.prefill_dma is True
    assert pol_tp4.prefill.use_memop_sync is True

    pol_trellis_tp3 = DeepSeek41TP3Policy.resolve(world_size=3, trellismx=True)
    assert pol_trellis_tp3.prefill.prefill_dma is True
    assert pol_trellis_tp3.prefill.use_memop_sync is True

    pol_trellis_tp2 = DeepSeek41TP3Policy.resolve(world_size=2, trellismx=True)
    assert pol_trellis_tp2.prefill.prefill_dma is True
    assert pol_trellis_tp2.prefill.use_memop_sync is False

    for non_dma in (
        DeepSeek41TP3Policy.resolve(world_size=3, is_sm103=True),
        DeepSeek41TP3Policy.resolve(world_size=3, is_roce=True),
        DeepSeek41TP3Policy.resolve(world_size=3, tiered_offload=True),
        DeepSeek41TP3Policy.resolve(world_size=3, trellismx=True, tiered_offload=True),
        DeepSeek41TP3Policy.resolve(world_size=3, shared_extents=True),
        DeepSeek41TP3Policy.resolve(world_size=1),
    ):
        assert non_dma.prefill.prefill_dma is False
        assert non_dma.prefill.use_memop_sync is False

    # 1. create_dma_all_reduce_runtime forwards use_memop_sync to DmaAllReduce.
    assert "use_memop_sync" in inspect.signature(create_dma_all_reduce_runtime).parameters
    dma_init_calls: list[dict] = []

    class _FakeDmaAllReduce:
        def __init__(self, *, exchange_group, device, max_bytes, ipc=None, all_reduce_capable=True, use_memop_sync=False):
            dma_init_calls.append(
                {
                    "max_bytes": max_bytes,
                    "all_reduce_capable": all_reduce_capable,
                    "use_memop_sync": use_memop_sync,
                }
            )

    import b12x.comm.pcie as pcie_mod

    monkeypatch.setattr(pcie_mod, "DmaAllReduce", _FakeDmaAllReduce)
    create_dma_all_reduce_runtime(None, torch.device("cpu"), max_tokens=256, hidden_size=5120, use_memop_sync=True)
    create_dma_all_reduce_runtime(None, torch.device("cpu"), max_tokens=256, hidden_size=5120, use_memop_sync=False)
    assert [c["use_memop_sync"] for c in dma_init_calls] == [True, False]

    # 2. _collective_runtimes & _kv_gather_runtime plumb policy.prefill.use_memop_sync through DmaAllReduce.
    dma_init_calls.clear()
    monkeypatch.setattr(ds_bootstrap, "create_all_reduce_runtime", lambda *a, **kw: "ar_rt")
    monkeypatch.setattr(ds_bootstrap, "create_all_gather_runtime", lambda *a, **kw: "ag_rt")
    monkeypatch.setattr(ds_bootstrap, "create_result_broadcast_runtime", lambda *a, **kw: "rb_rt")

    coord = SimpleNamespace(spans_hosts=False)
    storage = SimpleNamespace(peer_storage="peer")
    tp3_cfg = ds_bootstrap.PreparationConfig(
        parameters=replace(
            ds_recipe.RECIPE.parameters,
            prefill_chunk=9216,
            row_shard_prefill=True,
            row_shard_attention=True,
        ),
        devices=(0, 1, 2),
    )
    assert tp3_cfg.policy.prefill.use_memop_sync is True
    _, prefill_rt, _, _, _ = ds_bootstrap._collective_runtimes(
        tp3_cfg, None, torch.device("cpu"),
        coordinator=coord, core_storage=storage, verification_samples=64,
    )
    assert isinstance(prefill_rt, _FakeDmaAllReduce)
    assert dma_init_calls[-1]["use_memop_sync"] is True
    assert dma_init_calls[-1]["all_reduce_capable"] is False

    kv_rt = ds_bootstrap._kv_gather_runtime(
        tp3_cfg, None, torch.device("cpu"),
        coordinator=coord, core_storage=storage, prefill_collective=prefill_rt,
    )
    assert isinstance(kv_rt, _FakeDmaAllReduce)
    assert dma_init_calls[-1]["use_memop_sync"] is True
    assert dma_init_calls[-1]["all_reduce_capable"] is False

    # Baseline SM120 TP4 non-rs_only_dma goes through create_dma_all_reduce_runtime with use_memop_sync=True;
    # overriding policy.prefill.use_memop_sync=False passes False.
    tp4_cfg = ds_bootstrap.PreparationConfig(
        parameters=replace(ds_recipe.RECIPE.parameters, prefill_chunk=4096),
        devices=(0, 1, 2, 3),
    )
    assert tp4_cfg.policy.prefill.use_memop_sync is True
    ds_bootstrap._collective_runtimes(
        tp4_cfg, None, torch.device("cpu"),
        coordinator=coord, core_storage=storage, verification_samples=64,
    )
    assert dma_init_calls[-1]["use_memop_sync"] is True

    tp4_no_memop_cfg = replace(
        tp4_cfg,
        policy=replace(tp4_cfg.policy, prefill=replace(tp4_cfg.policy.prefill, use_memop_sync=False)),
    )
    ds_bootstrap._collective_runtimes(
        tp4_no_memop_cfg, None, torch.device("cpu"),
        coordinator=coord, core_storage=storage, verification_samples=64,
    )
    assert dma_init_calls[-1]["use_memop_sync"] is False


def test_megakernel_pool_workspace_owner_zeroing_and_weight_pack() -> None:
    """Verify pool0 workspace owner selection, full workspace zeroing, and weight_pack validation/signatures."""
    from hyperflare_recipes.components.ds41_mxfp4_megakernel import (
        _resolve_w4a8_weight_pack,
        _zero_layer_ws,
        select_pool_workspace_owner,
    )
    from hyperflare_recipes.recipes.deepseek41 import staged as ds_staged

    assert _resolve_w4a8_weight_pack(SimpleNamespace()) == "standard"
    assert _resolve_w4a8_weight_pack(SimpleNamespace(weight_pack="standard")) == "standard"
    assert _resolve_w4a8_weight_pack(SimpleNamespace(weight_pack="canonical_presplit")) == "canonical_presplit"
    assert _resolve_w4a8_weight_pack(SimpleNamespace(weight_pack="  CANONICAL_PRESPLIT ")) == "canonical_presplit"
    assert _resolve_w4a8_weight_pack(SimpleNamespace(weight_pack="unsupported")) is None
    assert _resolve_w4a8_weight_pack(SimpleNamespace(weight_pack=123)) is None

    small_mega = SimpleNamespace(uses_pool_workspace=True, workspace_nbytes=1024, weight_pack="standard")
    large_mega = SimpleNamespace(uses_pool_workspace=True, workspace_nbytes=4096, weight_pack="canonical_presplit")
    non_pool_mega = SimpleNamespace(uses_pool_workspace=False, workspace_nbytes=8192)
    layers = [
        SimpleNamespace(cute_megakernel_full_layer=True, cute_megakernel=non_pool_mega),
        SimpleNamespace(cute_megakernel_full_layer=True, cute_megakernel=small_mega),
        SimpleNamespace(cute_megakernel_full_layer=False, cute_megakernel=large_mega),
        SimpleNamespace(cute_megakernel_full_layer=True, cute_megakernel=large_mega),
    ]
    assert select_pool_workspace_owner(layers) is large_mega
    assert select_pool_workspace_owner(layers[:1]) is None

    ws = torch.full((256,), 0x5A, dtype=torch.uint8)
    _zero_layer_ws(ws)
    assert int(ws.sum().item()) == 0

    sig_std = ds_staged._cute_megakernel_sig(SimpleNamespace(cute_megakernel=small_mega, cute_megakernel_full_layer=True))
    sig_pre = ds_staged._cute_megakernel_sig(SimpleNamespace(cute_megakernel=large_mega, cute_megakernel_full_layer=True))
    assert sig_std != sig_pre
    assert "standard" in sig_std
    assert "canonical_presplit" in sig_pre


def test_tp3_deep_ctx_index_row_split_and_terminal_prefill_ladder():
    from hyperflare_recipes.components import index_row_split as irs
    from hyperflare_recipes.recipes.deepseek41 import bootstrap as ds_bootstrap
    from hyperflare_recipes.recipes.deepseek41 import recipe as ds_recipe

    pol = DeepSeek41TP3Policy.resolve(
        world_size=3,
        prefill_chunk_size=18432,
        row_shard_prefill=True,
        row_shard_attention=True,
    )
    assert pol.prefill.prefill_graphs == (
        16, 32, 128, 256, 512, 768, 1536, 2304, 3072, 4608,
        6144, 8448, 10752, 12288, 14592, 18432,
    )
    assert pol.prefill.prefill_skip_suffix == (6144, 8448, 10752, 12288, 14592, 18432)
    assert pol.prefill.index_row_split == (18432,)
    assert pol.prefill.index_row_split_min_context == 276480
    assert pol.prefill.index_row_split_variants == ("prefill",)
    assert pol.prefill.sym_ag_fast_mode == 1

    # Context variant catalog emission for prefill18432 only (not terminal_prefill or smaller buckets).
    assert irs.split_variants(pol, mode="prefill", capacity=18432, scoring=None, world=3, graph="prefill") == (False, True)
    assert irs.split_variants(pol, mode="prefill", capacity=18432, scoring=None, world=3, graph="terminal_prefill") == (False,)
    assert irs.split_variants(pol, mode="prefill", capacity=14592, scoring=None, world=3, graph="prefill") == (None,)
    assert irs.context_variant_name("prefill18432", 276480) == "prefill18432-split-ctx276480"
    assert irs.parse_context_variant("prefill18432-split-ctx276480") == ("prefill18432", 276480)

    # PreparationConfig accepts 32 in prefill_capacities and keeps vocabulary_channels trimmed to 1 row
    # even when mtp_only=False and index_row_split is active under row_shard_attention + row_shard_prefill.
    cfg = ds_bootstrap.PreparationConfig(
        parameters=replace(
            ds_recipe.RECIPE.parameters,
            prefill_chunk=18432,
            row_shard_prefill=True,
            row_shard_attention=True,
            vocabulary_parallel_sampling=True,
            speculation=replace(ds_recipe.RECIPE.parameters.speculation, mtp_only=False),
        ),
        devices=(0, 1, 2),
    )
    assert cfg.prefill_capacities == pol.prefill.prefill_graphs
    assert cfg.mtp_only is False
    assert ds_bootstrap.vocabulary_channels(cfg, 16) == (1, False)
    assert cfg.policy.memory.engram_single_chunk_decode is False

    # Small peer slab packs push_v2_inbox alongside compact oneshot/vocab/logprob channels
    # without allocating a separate 16 MiB VMM segment.
    slab_bytes = ds_bootstrap._small_peer_slab_bytes(cfg, 128, 3)
    push_bytes = ds_bootstrap._push_v2_inbox_aligned_bytes(cfg.policy, 3)
    assert 15 * 1024 * 1024 <= push_bytes < 16 * 1024 * 1024
    assert push_bytes % 256 == 0
    assert slab_bytes > push_bytes
    assert slab_bytes <= 26 * 1024 * 1024


def test_sym_ag_fast_mode_plumbing_through_dma_runtime(monkeypatch):
    from b12x.comm import pcie
    from hyperflare_recipes.components import collectives as ds_collectives
    from hyperflare_recipes.recipes.deepseek41 import bootstrap as ds_bootstrap
    from hyperflare_recipes.recipes.deepseek41 import recipe as ds_recipe

    dma_init_calls = []

    class _FakeDmaAllReduce:
        def __init__(self, *args, **kwargs):
            dma_init_calls.append(dict(kwargs))
            self.all_reduce_capable = kwargs.get("all_reduce_capable", True)

    monkeypatch.setattr(pcie, "DmaAllReduce", _FakeDmaAllReduce)
    monkeypatch.setattr(ds_bootstrap, "create_all_reduce_runtime", lambda *a, **kw: "ar_rt")
    monkeypatch.setattr(ds_bootstrap, "create_all_gather_runtime", lambda *a, **kw: "ag_rt")
    monkeypatch.setattr(ds_bootstrap, "create_result_broadcast_runtime", lambda *a, **kw: "rb_rt")

    ds_collectives.create_dma_all_reduce_runtime(
        None, torch.device("cpu"), max_tokens=256, hidden_size=5120, sym_ag_fast_mode=1,
    )
    assert dma_init_calls[-1]["sym_ag_fast_mode"] == 1

    coord = SimpleNamespace(spans_hosts=False)
    storage = SimpleNamespace(peer_storage="peer")
    tp3_cfg = ds_bootstrap.PreparationConfig(
        parameters=replace(
            ds_recipe.RECIPE.parameters,
            prefill_chunk=18432,
            row_shard_prefill=True,
            row_shard_attention=True,
        ),
        devices=(0, 1, 2),
    )
    ds_bootstrap._collective_runtimes(
        tp3_cfg, None, torch.device("cpu"),
        coordinator=coord, core_storage=storage, verification_samples=64,
    )
    assert dma_init_calls[-1]["sym_ag_fast_mode"] == 1


def test_direct_dst_wg_precompact_wob_and_evict_first_policy():
    from hyperflare_recipes.components import weight_gather as wg

    pol = DeepSeek41TP3Policy.resolve(
        world_size=3,
        prefill_chunk_size=18432,
        row_shard_prefill=True,
        row_shard_attention=True,
    )
    assert pol.prefill.direct_dst_wg is True
    assert pol.prefill.precompact_wob_mode == "l0"
    assert pol.prefill.unpack_evict_first is True
    assert pol.prefill.strided_compressor_gemm is True
    assert pol.prefill.fused_swiglu_up_quant is True
    assert pol.prefill.shdn_dp_tactics is True

    wg_pol = WeightGatherPolicy.from_policy(pol)
    assert wg_pol.direct_dst_wg is True
    assert wg_pol.precompact_wob_mode == "l0"
    assert wg_pol.unpack_evict_first is True

    assert wg._precompact_wob_config("off", 20) == (frozenset(), False)
    assert wg._precompact_wob_config("l0", 20) == (frozenset({0}), True)
    assert wg._precompact_wob_config("hiprio", 20) == (frozenset(), True)
    assert wg._precompact_wob_config("all", 4) == (frozenset({0, 1, 2, 3}), False)

    # Bit-exact verification of _qb_direct_dst_targets & _woa_direct_dst_targets byte offsets (asymmetric TP=3).
    qb_vals = torch.empty((1024, 256), dtype=torch.float8_e4m3fn)
    qb_sc = torch.empty((1, 8, 2, 32, 4, 4), dtype=torch.uint8)
    vt, st = wg._qb_direct_dst_targets(
        qb_vals, qb_sc,
        world=3, full_q_rows=1024, local_q_rows=384, q_lora_rank=256,
        full_q_m_tiles=8, local_q_m_tiles=3, q_k_tiles=2, asym_last_rank=True,
    )
    assert vt[0] is qb_vals and vt[1] == (0, 0, 0)
    assert vt[2] == (0, 384 * 256, 768 * 256)
    assert vt[3] == (384 * 256, 384 * 256, 256 * 256)
    assert st[0] is qb_sc and st[1] == (384 * 256, 384 * 256, 256 * 256)
    assert st[2] == (0, 3 * 2 * 512, 6 * 2 * 512)
    assert st[3] == (3 * 2 * 512, 3 * 2 * 512, 2 * 2 * 512)

    woa_vals = torch.empty((8, 64, 128), dtype=torch.float8_e4m3fn)
    woa_sc = torch.empty((8, 1, 1, 32, 4, 4), dtype=torch.uint8)
    wvt, wst = wg._woa_direct_dst_targets(
        woa_vals, woa_sc,
        world=3, o_groups=8, local_groups=3, o_lora_rank=64, group_width=128,
        wo_a_m_tiles=1, wo_a_k_tiles=1, asym_last_rank=True,
    )
    assert wvt[3] == (3 * 64 * 128, 3 * 64 * 128, 2 * 64 * 128)
    assert wst[3] == (3 * 512, 3 * 512, 2 * 512)

    # Bit-exact verification of _precompact_wob_last_rank vs _compact_last_rank_source.
    hidden, local_cols, last_cols = 128, 192, 128
    m_tiles, local_kt, last_kt = 1, 6, 4
    full_v = hidden * local_cols
    full_s = m_tiles * local_kt * 512
    src = torch.arange((full_v + full_s), dtype=torch.int64).remainder(251).to(torch.uint8)
    spec = ("wob", hidden, local_cols, last_cols, m_tiles, local_kt, last_kt)
    pre = wg._precompact_wob_last_rank(src, spec)
    ref_buf = torch.empty_like(src)
    ref = wg._compact_last_rank_source(src, ref_buf, spec)
    assert torch.equal(pre, ref[: pre.numel()])


def test_dense_epilogues_swiglu_up_quant_and_shdn_dp_tactics():
    from hyperflare_recipes.components import dense_epilogues as de

    q_up = de.FusedMXFP8SwiGLUUpQuantQuery(
        rows=3072, in_features=5120, width=1024,
        limit_finite=False, limit=0.0, round_silu=False,
        clamp_after_silu=False, swiglu_alpha=1.0, swiglu_beta=0.0,
    )
    assert de._fused_swiglu_up_quant_tactics(q_up) == (
        "cutedsl_128x256_swiglu_421_dp",
        "cutedsl_128x256_swiglu_241_dp",
        "cutedsl_128x256_swiglu_241_sk2w",
    )
    assert de._swiglu_up_quant_tactic_flags("cutedsl_128x256_swiglu_421_dp") == (False, False)
    assert de._swiglu_up_quant_tactic_flags("cutedsl_128x256_swiglu_241_dp") == (True, False)
    assert de._swiglu_up_quant_tactic_flags("cutedsl_128x256_swiglu_241_sk2w") == (True, True)
    assert de._swiglu_up_quant_streamk_bytes(3072, 1024, 5120, 188, tactic="cutedsl_128x256_swiglu_421_dp") == 0
    assert de._swiglu_up_quant_streamk_bytes(3072, 1024, 5120, 188, tactic="cutedsl_128x256_swiglu_241_dp") == 0

    q_dn = de.FusedSwiGLUDownDPQuery(
        rows=3072, width=1024, padded_k=1024, out_features=5120,
        limit_finite=False, limit=0.0, round_silu=False,
        clamp_after_silu=False, swiglu_alpha=1.0, swiglu_beta=0.0,
        residual_capable=True,
    )
    dn_tactics = de._fused_swiglu_down_dp_tactics(q_dn)
    assert dn_tactics[:2] == (
        "cutedsl_128x256_k64_v15_241_dp",
        "cutedsl_128x256_k64_v15_421_dp",
    )
    assert de._swiglu_down_dp_prefill_flags("cutedsl_128x256_k64_v15_241_dp") == (True, True, False)
    assert de._swiglu_down_dp_prefill_flags("cutedsl_128x256_k64_v15_421_dp") == (True, False, False)
    assert de._swiglu_down_dp_streamk_bytes(3072, 5120, 1024, 188, "cutedsl_128x256_k64_v15_241_dp") == 0
    assert de._swiglu_down_dp_streamk_bytes(3072, 5120, 1024, 188, "cutedsl_128x256_k64_v15_421_dp") == 0


def test_prefill_overlaps_ffn_direct_dst_and_staged_signatures():
    from hyperflare_recipes.recipes.deepseek41 import decoder as ds_decoder
    from hyperflare_recipes.recipes.deepseek41 import staged as ds_staged

    # Policy validation: row_shard_attn_min_tokens must be >= 0.
    with pytest.raises(ValueError, match="row_shard_attn_min_tokens"):
        PrefillSchedulePolicy(row_shard_attn_min_tokens=-1)

    # Non-RSA TP=3 disables RSA-only overlaps cleanly.
    pol_no_rsa = DeepSeek41TP3Policy.resolve(
        world_size=3,
        prefill_chunk_size=18432,
        row_shard_prefill=True,
        row_shard_attention=False,
    )
    assert pol_no_rsa.prefill.direct_dst_ffn_ag is False
    assert pol_no_rsa.prefill.comp_early_kva_overlap is False
    assert pol_no_rsa.prefill.l0_early_woa is False

    # _unswizzle_smma_to_srows CPU bit-exact inverse of pack_mxfp8_scale_mma.
    h, hidden = 256, 512
    srows_ref = torch.arange(h * (hidden // 32), dtype=torch.int64).remainder(251).to(torch.uint8).view(h, hidden // 32)
    smma = ds_decoder.pack_mxfp8_scale_mma(srows_ref, hidden)
    srows_out = ds_decoder._unswizzle_smma_to_srows(smma)
    assert srows_out.shape == (1, h, hidden // 32)
    assert torch.equal(srows_out[0], srows_ref)

    # _FFNDirectDstOp 4-target offset/byte math & custom_op start/join roundtrip via stub DMA runtime.
    recorded = []

    class _StubDmaRuntime:
        def all_gather_to_dst_targets(self, src, dst_targets, *, plan, segments, shard_shape, dtype):
            recorded.append((src, dst_targets, plan, segments, shard_shape, dtype))
            # Simulate 3-rank gather of local_smma into full_smma so join unswizzle verifies end-to-end.
            full_smma_dst = dst_targets[1][0]
            local_smma_src = segments[1]
            for r in range(3):
                full_smma_dst[:, r : r + 1].copy_(local_smma_src)

    stub_plan = object()
    stub_gather = SimpleNamespace(runtime=_StubDmaRuntime(), plan=stub_plan, dma=True, world_size=3, rank=0)
    op = ds_decoder._FFNDirectDstOp(stub_gather, world=3, shard_tokens=128, hidden=512, top_k=8)
    try:
        v_bytes = 128 * 512
        s_bytes = 128 * (512 // 32)
        id_bytes = 128 * 8 * 4
        w_bytes = 128 * 8 * 4
        assert op.packed_cols == 512 // 2 + 512 // 64 + 4 * 8

        lv = torch.arange(v_bytes, dtype=torch.uint8).view(128, 512).view(torch.float8_e4m3fn)
        ls_ref = torch.arange(128 * (512 // 32), dtype=torch.int64).remainder(251).to(torch.uint8).view(128, 512 // 32)
        ls = ds_decoder.pack_mxfp8_scale_mma(ls_ref, 512)
        li = torch.arange(128 * 8, dtype=torch.int32).view(128, 8)
        lw = torch.arange(128 * 8, dtype=torch.float32).view(128, 8)
        fv = torch.empty((384, 512), dtype=torch.float8_e4m3fn)
        fs_rows = torch.empty((1, 384, 512 // 32), dtype=torch.uint8)
        fs = torch.empty((1, 3, 4, 32, 4, 4), dtype=torch.uint8)
        fi = torch.empty((384, 8), dtype=torch.int32)
        fw = torch.empty((384, 8), dtype=torch.float32)

        ds_decoder._start_ffn_direct_dst_gather(lv, ls, li, lw, fv, fs_rows, fs, fi, fw, [lw], op.handle, 0)
        ds_decoder._join_ffn_direct_dst_gather(lv, ls, li, lw, fv, fs_rows, fs, fi, fw, [lw], lw, 0)
        assert len(recorded) == 1
        src_arg, targets, plan_arg, segs, shard_shape, dt = recorded[0]
        assert src_arg is None and plan_arg is stub_plan and dt is torch.bfloat16
        assert shard_shape == (128, op.packed_cols)
        assert segs == (lv, ls, li, lw)
        assert len(targets) == 4
        assert targets[0][0] is fv and targets[0][1] == (0, 0, 0)
        assert targets[0][2] == (0, v_bytes, 2 * v_bytes)
        assert targets[0][3] == (v_bytes, v_bytes, v_bytes)
        assert targets[1][0] is fs and targets[1][1] == (v_bytes,) * 3
        assert targets[2][0] is fi and targets[2][1] == (v_bytes + s_bytes,) * 3
        assert targets[3][0] is fw and targets[3][1] == (v_bytes + s_bytes + id_bytes,) * 3
        assert targets[3][3] == (w_bytes,) * 3
        # Verify join unswizzled all 3 ranks' SMMA scales into fs_rows bit-for-bit.
        assert torch.equal(fs_rows[0], ls_ref.repeat(3, 1))
    finally:
        ds_decoder._FFN_DIRECT_DST_OPS.pop(op.handle, None)

    # Staged structural signatures distinguish all new Commit 3 attributes.
    base_layer = SimpleNamespace(
        dsa_r2_hoist_kva=True,
        ffn_direct_dst_ag=False,
        comp_early_kva_overlap=False,
        fix_l13_engram0_hide=False,
        l0_early_woa=False,
    )
    sig_base = ds_staged._layer_structural_signature(base_layer, in_mode="raw", out_mode="raw")
    for attr in ("ffn_direct_dst_ag", "comp_early_kva_overlap", "fix_l13_engram0_hide", "l0_early_woa"):
        mutated = SimpleNamespace(**{**base_layer.__dict__, attr: True})
        assert ds_staged._layer_structural_signature(mutated, in_mode="raw", out_mode="raw") != sig_base


def test_small_peer_slab_bytes_avoids_push_v2_inbox_spill() -> None:
    """TP3 small_peer_slab must size to 26 MiB using exact DCP staging layouts so push_v2_inbox never spills."""
    from b12x.comm.pcie import pcie_dcp_a2a
    from b12x.moe.persistent import persistent_layer_inbox_nbytes
    from hyperflare_recipes.recipes.deepseek41.bootstrap import _small_peer_slab_bytes

    pol = DeepSeek41TP3Policy.resolve(
        world_size=3,
        prefill_chunk_size=18432,
        row_shard_prefill=True,
        row_shard_attention=True,
        vocabulary_parallel_sampling=True,
    )
    cfg = SimpleNamespace(
        request_capacity=16,
        draft_block_size=5,
        decode_tokens=16,
        packed_prefill_max_tokens=1024,
        dspark=True,
        is_dfly2=False,
        vocabulary_parallel_sampling=True,
        row_shard_prefill=True,
        row_shard_attention=True,
        prefill_chunk_size=18432,
        policy=pol,
        trim_vocab_gather=True,
        share_vocab_columns=True,
        skip_draft_vocab_gather=True,
        prompt_logprobs=False,
    )
    slab_bytes = _small_peer_slab_bytes(cfg, verification_samples=96, world=3)
    assert slab_bytes == (26 << 20)

    # Confirm exact sum of packed DCP channels + result + kv_512 + push_v2_inbox fits inside slab_bytes.
    sig_bytes = int(getattr(pcie_dcp_a2a, "_SIGNAL_BYTES", 262144))
    align256 = lambda n: ((int(n) + 255) // 256) * 256
    vocab = align256(
        pcie_dcp_a2a._staging_layout(
            signal_bytes=sig_bytes, world_size=3, max_batch_size=1, total_heads=(43136 * 3 * 2) // 64, head_dim=64
        ).slab_bytes
    )
    sampling = align256(
        pcie_dcp_a2a._staging_layout(
            signal_bytes=sig_bytes, world_size=3, max_batch_size=96, total_heads=3, head_dim=64
        ).slab_bytes
    )
    logprob = align256(
        pcie_dcp_a2a._staging_layout(
            signal_bytes=sig_bytes, world_size=3, max_batch_size=96, total_heads=24, head_dim=64
        ).slab_bytes
    )
    result = align256(320 << 10)
    kv_512 = align256(2 * align256(3072 * 512 * 2) + 272 * 128 + 4096)
    push_v2 = align256(persistent_layer_inbox_nbytes(96, 3, hidden=5120))
    exact_sum = vocab + result + kv_512 + sampling + logprob + push_v2
    assert exact_sum > (24 << 20), "previous 24 MiB estimate spilled push_v2_inbox into a 16 MiB VMM chunk"
    assert exact_sum <= slab_bytes


def test_defer_engram_qb_woa_policy_and_staged_wiring():
    from hyperflare_recipes.recipes.deepseek41 import staged as ds_staged

    pol_rsa = DeepSeek41TP3Policy.resolve(
        world_size=3,
        prefill_chunk_size=18432,
        row_shard_prefill=True,
        row_shard_attention=True,
        packed_prefill=True,
        vocabulary_parallel_sampling=True,
    )
    pol_no_rsa = DeepSeek41TP3Policy.resolve(
        world_size=3,
        prefill_chunk_size=18432,
        row_shard_prefill=True,
        row_shard_attention=False,
        packed_prefill=True,
        vocabulary_parallel_sampling=True,
    )
    assert pol_rsa.prefill.defer_engram_qb_woa is True
    assert pol_no_rsa.prefill.defer_engram_qb_woa is False

    layer_stub = SimpleNamespace(
        defer_engram_qb_woa=True,
        next_is_engram=True,
        early_woa_ffnb=True,
        early_woa_ffnb_nonrep=True,
        phased_wg_l1_19=True,
    )
    wg_stub = SimpleNamespace(
        start_qb=lambda *a, **kw: None,
        start_wo=lambda *a, **kw: None,
        wait_wob=lambda *a, **kw: None,
        replicated_wob={1},
    )
    dec_stub = SimpleNamespace(
        weight_gather=wg_stub,
        layers=[layer_stub],
        ffn_engram_overlaps={},
        ffn_proj_weight_overlaps={},
        ffn_engram_blk0_prefetches={},
    )
    assert ds_staged._rs_early_woa_mode(dec_stub, 0, 1, policy=pol_rsa) == "none"

    sig_def = ds_staged._layer_structural_signature(
        layer_stub, in_mode="deferred", out_mode="deferred", wg_cur_qb_deferred=True
    )
    sig_imm = ds_staged._layer_structural_signature(
        layer_stub, in_mode="deferred", out_mode="deferred", wg_cur_qb_deferred=False
    )
    assert sig_def != sig_imm

    layer_stub_off = SimpleNamespace(defer_engram_qb_woa=False, next_is_engram=True)
    sig_off = ds_staged._layer_structural_signature(
        layer_stub_off, in_mode="deferred", out_mode="deferred", wg_cur_qb_deferred=False
    )
    assert sig_off != sig_imm


def test_supports_inplace_finalize_mxfp8_active_environment(monkeypatch):
    from hyperflare_recipes.components import mhc as mhc_comp

    assert mhc_comp.supports_inplace_post_pre() is True
    assert mhc_comp.supports_inplace_finalize_mxfp8() is True

    # Non-in-place emit_mxfp8 still requires bound_mxfp8_op (supports_finalize_mxfp8).
    tokens, hidden = 128, 4096
    x = torch.zeros((tokens, hidden), dtype=torch.bfloat16)
    res = torch.zeros((tokens, 4, hidden), dtype=torch.bfloat16)
    post = torch.zeros((tokens, 4), dtype=torch.float32)
    comb = torch.zeros((tokens, 4, 4), dtype=torch.float32)
    pre_mix = torch.zeros((tokens, 4), dtype=torch.float32)
    pre_out = torch.zeros((tokens, 4), dtype=torch.float32)
    weights = mhc_comp.MHCWeights(
        fn=torch.zeros((24, 4 * hidden), dtype=torch.float32),
        scale=torch.ones((3,), dtype=torch.float32),
        base=torch.zeros((24,), dtype=torch.float32),
        norm=torch.ones((hidden,), dtype=torch.bfloat16),
    )
    scratch = mhc_comp.MHCScratch.allocate(tokens, hidden, torch.device("cpu"))

    monkeypatch.setattr(mhc_comp, "supports_finalize_mxfp8", lambda: False)
    with pytest.raises(ValueError, match="does not support emit_mxfp8"):
        mhc_comp.PreparedMHC(
            (res,),
            weights,
            scratch,
            session=None,
            name="test.non_inplace",
            workspace=None,
            rms_eps=1e-6,
            hc_eps=1e-6,
            sinkhorn_iters=1,
            norm_eps=1e-6,
            emit_mxfp8=True,
        )

    # In-place lagged post_pre passes capability gating without bound_mxfp8_op.
    declared = []
    monkeypatch.setattr(mhc_comp, "declare", lambda session, reqs: declared.extend(reqs))
    monkeypatch.setattr(mhc_comp, "register_finalizer", lambda session, fn: None)
    monkeypatch.setattr(
        mhc_comp.mhc,
        "plan",
        lambda caps, invocation: SimpleNamespace(request=lambda **kw: kw, handle=0),
    )
    op = mhc_comp.PreparedMHC(
        (x, res, post, comb),
        weights,
        scratch,
        session=None,
        name="test.inplace_mxfp8",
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
    assert op.emit_mxfp8 is True
    assert op.in_place_post_pre is True
    assert len(declared) == 1


def test_async_csf_uncapped_and_prefill_wob_schedule():
    assert moe_component._ASYNC_CSF_PERSISTENT_CTAS == 0

    class _FakeDecoder:
        def decode_all(self, out13, out2, *, plane_select=0, active=None, cta_cap=None):
            pass

    assert moe_component._probe_csf_decode_cta_cap(_FakeDecoder()) == ("cta_cap", 0)

    pol = DeepSeek41TP3Policy.resolve(
        world_size=3,
        prefill_chunk_size=18432,
        row_shard_prefill=True,
        row_shard_attention=True,
        packed_prefill=True,
        vocabulary_parallel_sampling=True,
    )
    assert pol.prefill.l0_early_woa is False
    assert pol.prefill.decollide_wob_unpack is True
    assert pol.prefill.precompact_wob_mode == "l0"


def test_split_lagged_mhc_fused_m18_arrive_counter(monkeypatch):
    from b12x.norm import mhc as b12x_mhc
    from hyperflare_recipes.components import mhc_overlap
    from hyperflare_recipes.components.mhc import MHCWeights
    from ignition.preparation.scratch import ScratchArena

    assert mhc_overlap.supports_readonly_fn_fused_m18() is True

    recorded_tensors: list[torch.Tensor] = []
    monkeypatch.setattr(mhc_overlap, "record_numeric_tensor", lambda t: recorded_tensors.append(t))
    monkeypatch.setattr(mhc_overlap, "register_finalizer", lambda session, fn: None)
    monkeypatch.setattr(b12x_mhc, "supports_split_lagged", lambda *a, **kw: True)
    monkeypatch.setattr(b12x_mhc, "split_lagged_partials_shape", lambda tok, hid: (tok, hid // 32, 32))

    hidden = 5120
    weights = MHCWeights(
        fn=torch.zeros((24, 4 * hidden), dtype=torch.float32),
        scale=torch.ones((3,), dtype=torch.float32),
        base=torch.zeros((24,), dtype=torch.float32),
        norm=torch.ones((hidden,), dtype=torch.bfloat16),
    )
    class _FakeArena(ScratchArena):
        def __init__(self):
            self.overlap = True

        @property
        def auxiliary_stream(self):
            return SimpleNamespace(cuda_stream=0)

    arena = _FakeArena()

    seen_counters: list[torch.Tensor | None] = []
    monkeypatch.setattr(
        mhc_overlap,
        "_start_mhc_fn_sinkhorn",
        lambda *args: seen_counters.append(args[-1]),
    )

    # tokens <= 8 allocates a persistent self-resetting 4-byte int32 arrive_counter.
    res_small = torch.zeros((5, 4, hidden), dtype=torch.bfloat16)
    sl_small = mhc_overlap.SplitLaggedMHC(
        (res_small,),
        weights,
        session=None,
        workspace=arena,
        rms_eps=1e-6,
        hc_eps=1e-6,
        sinkhorn_iters=1,
        norm_eps=1e-6,
    )
    assert sl_small.arrive_counter is not None
    assert sl_small.arrive_counter.shape == (1,)
    assert sl_small.arrive_counter.dtype == torch.int32
    assert int(sl_small.arrive_counter.item()) == 0
    assert any(t is sl_small.arrive_counter for t in recorded_tensors)
    sl_small.start_sinkhorn(res_small, torch.zeros((5, hidden), dtype=torch.bfloat16))
    assert seen_counters[-1] is sl_small.arrive_counter

    # tokens > 8 keeps arrive_counter=None (uses wide partial + finalize).
    res_wide = torch.zeros((16, 4, hidden), dtype=torch.bfloat16)
    sl_wide = mhc_overlap.SplitLaggedMHC(
        (res_wide,),
        weights,
        session=None,
        workspace=arena,
        rms_eps=1e-6,
        hc_eps=1e-6,
        sinkhorn_iters=1,
        norm_eps=1e-6,
    )
    assert sl_wide.arrive_counter is None
    sl_wide.start_sinkhorn(res_wide, torch.zeros((16, hidden), dtype=torch.bfloat16))
    assert seen_counters[-1] is None


def test_deferred_attn_hc_start_inside_after_q_b():
    from hyperflare_recipes.recipes.deepseek41 import decoder as ds_decoder

    def _run_case(tokens: int) -> list[str]:
        hidden = 16
        events: list[str] = []

        class _FakeSplitHC:
            def post_y_norm(self, *incoming, pre_mix, **kw):
                events.append("post_y_norm")
                res = torch.zeros((tokens, 4, hidden), dtype=torch.bfloat16)
                norm = torch.zeros((tokens, hidden), dtype=torch.bfloat16)
                return res, norm, None, None

            def start_sinkhorn(self, res, dep, *, wait_pdl: bool = True):
                events.append(("start_sinkhorn", wait_pdl))
                return SimpleNamespace(res=res, dep=dep)

            def finish_sinkhorn(self, pending, dep):
                events.append("finish_sinkhorn")
                return (
                    torch.zeros((tokens, 4), dtype=torch.float32),
                    torch.zeros((tokens, 4, 4), dtype=torch.float32),
                    torch.zeros((tokens, 4), dtype=torch.float32),
                )

        class _FakeAttention:
            ratio = False

            def _run(self, norm, meta, sel, *, after_q_b=None, **kw):
                events.append("q_b")
                if after_q_b is not None:
                    after_q_b(norm)
                events.append("h24_decode")
                return norm, (), sel, {}

        class _FakeFullMega:
            def run_full_layer(self, attended, residual, post, comb, attn_mix, positions, **kw):
                events.append("full_mega")
                return attended, (residual, post, comb), attn_mix

        stub = SimpleNamespace(
            steering=None,
            row_shard_dma=False,
            row_shard_roce=False,
            engram=None,
            engram_side=None,
            engram_side_post_megakernel=None,
            engram_side_stage1=None,
            engram_side_stage2=None,
            engram_low_prio_mode="after_q_b",
            incoming_post=None,
            pipelined_ffn=False,
            pipelined_attn_hc=False,
            pipelined_attn=None,
            defer_mlp_b=False,
            split_mhc=True,
            defer_mhc_join_max_m=18,
            mega_post_norm_fused=False,
            attn_fused_mhc=None,
            ffn_fused_mhc=None,
            cute_megakernel=_FakeFullMega(),
            cute_megakernel_full_layer=True,
            has_image_mask=False,
            has_valid_tokens=False,
            mega_post_norm_hc=None,
            post=None,
            attention_hc=_FakeSplitHC(),
            attention=_FakeAttention(),
        )
        meta = SimpleNamespace(
            steering_scale=None,
            token_ids=torch.zeros((tokens,), dtype=torch.int64),
            live_counts=torch.tensor([tokens], dtype=torch.int32),
        )
        indices = SimpleNamespace(angles={(False, 0): torch.zeros((tokens, 64), dtype=torch.float32)}, position=None)
        x = torch.zeros((tokens, 4, hidden), dtype=torch.bfloat16)
        pm = torch.zeros((tokens, 4), dtype=torch.float32)
        ds_decoder.PreparedLayer.__call__(stub, (x,), pm, meta, indices, None)
        return events

    # M=5 (<= 18): start_sinkhorn deferred inside after_q_b with wait_pdl=False (overlapped with h24_decode), joined before full_mega!
    assert _run_case(5) == [
        "post_y_norm",
        "q_b",
        ("start_sinkhorn", False),
        "h24_decode",
        "finish_sinkhorn",
        "full_mega",
    ]
    # M=24 (> 18): start_sinkhorn overlaps q_b with wait_pdl=True, joined inside after_q_b before h24_decode!
    assert _run_case(24) == [
        "post_y_norm",
        ("start_sinkhorn", True),
        "q_b",
        "finish_sinkhorn",
        "h24_decode",
        "full_mega",
    ]


def test_split_lagged_mhc_wait_pdl_false_plumbing(monkeypatch):
    from hyperflare_recipes.components import mhc_overlap
    from b12x.norm import mhc as b12x_mhc

    # Live b12x compile_readonly_fn_sinkhorn exposes wait_pdl: bool = True.
    assert mhc_overlap._compile_readonly_fn_supports_wait_pdl()

    seen_compile_calls: list[dict] = []

    def _fake_compile(ordinal, hidden, rms_eps, hc_eps, sinkhorn_iters, *, max_tokens=None, wait_pdl=True):
        seen_compile_calls.append({"max_tokens": max_tokens, "wait_pdl": wait_pdl})
        return f"runner_{wait_pdl}"

    monkeypatch.setattr(b12x_mhc, "compile_readonly_fn_sinkhorn", _fake_compile)
    r_true, _ = mhc_overlap._compile_fn_sinkhorn(0, 5120, 1e-6, 1e-6, 20, 5)
    r_false, _ = mhc_overlap._compile_fn_sinkhorn(0, 5120, 1e-6, 1e-6, 20, 5, wait_pdl=False)
    assert r_true == "runner_True"
    assert r_false == "runner_False"
    assert [c["wait_pdl"] for c in seen_compile_calls] == [True, False]

    # Verify SplitLaggedMHC.start_sinkhorn forwards wait_pdl=False explicitly and defaults to True.
    seen_op_calls: list[tuple] = []
    monkeypatch.setattr(mhc_overlap, "_start_mhc_fn_sinkhorn", lambda *args: seen_op_calls.append(args))
    sl = object.__new__(mhc_overlap.SplitLaggedMHC)
    sl.partials_shape = (5, 4, 24)
    sl.arrive_counter = torch.zeros((1,), dtype=torch.int32)
    sl.weights = SimpleNamespace(
        fn=torch.zeros((5120, 24), dtype=torch.bfloat16),
        scale=torch.ones((3,), dtype=torch.float32),
        base=torch.zeros((24,), dtype=torch.float32),
    )
    sl.rms_eps = 1e-6
    sl.hc_eps = 1e-6
    sl.sinkhorn_iters = 20
    sl.stream_handle = 77
    res = torch.zeros((5, 4, 5120), dtype=torch.bfloat16)
    dep = torch.zeros((5, 5120), dtype=torch.bfloat16)

    sl.start_sinkhorn(res, dep)
    sl.start_sinkhorn(res, dep, wait_pdl=False)
    assert len(seen_op_calls[0]) == 15
    assert seen_op_calls[0][-1] is sl.arrive_counter
    assert len(seen_op_calls[1]) == 16
    assert seen_op_calls[1][-2] is sl.arrive_counter
    assert seen_op_calls[1][-1] is False

    # Verify start_sinkhorn honors _fused_m18_max_tokens instead of a hardcoded 8-token limit.
    sl._fused_m18_max_tokens = 16
    seen_op_calls.clear()
    sl.partials_shape = (12, 4, 24)
    sl.start_sinkhorn(torch.zeros((12, 4, 5120), dtype=torch.bfloat16), torch.zeros((12, 5120), dtype=torch.bfloat16))
    assert seen_op_calls[0][-1] is sl.arrive_counter
    sl.partials_shape = (17, 4, 24)
    sl.start_sinkhorn(torch.zeros((17, 4, 5120), dtype=torch.bfloat16), torch.zeros((17, 5120), dtype=torch.bfloat16))
    assert seen_op_calls[1][-1] is None


def test_vocabulary_channels_respects_row_shard_attn_min_tokens():
    """vocabulary_channels expands for index_row_split capacities below row_shard_attn_min_tokens."""
    from hyperflare_recipes.components.index_row_split import exchange_rows
    from hyperflare_recipes.recipes.deepseek41 import bootstrap as ds_bootstrap

    base_pol = DeepSeek41TP3Policy.resolve(
        world_size=3,
        prefill_chunk_size=18432,
        row_shard_prefill=True,
        row_shard_attention=True,
        vocabulary_parallel_sampling=True,
    )
    assert base_pol.prefill.row_shard_attn_min_tokens == 6144
    assert base_pol.prefill.index_row_split == (18432,)

    cfg_above = SimpleNamespace(
        policy=base_pol,
        vocabulary_parallel_sampling=True,
        row_shard_prefill=True,
        row_shard_attention=True,
        prefill_chunk_size=18432,
        prefill_capacities=(3072, 6144, 18432),
        batch_capacities=(16,),
        devices=(torch.device("cpu"),) * 3,
        dspark=True,
        is_dfly2=False,
    )
    # 18432 >= 6144 uses row-sharded attention, so vocabulary_channels stays trimmed to 1 row.
    assert ds_bootstrap.vocabulary_channels(cfg_above, 96) == (1, False)

    # A split capacity below row_shard_attn_min_tokens (3072 < 6144) runs non-RSA attention
    # and must size vocabulary_collective for its index row-split exchange.
    pol_with_small_split = replace(
        base_pol,
        prefill=replace(base_pol.prefill, index_row_split=(3072, 18432)),
    )
    cfg_below = SimpleNamespace(**{**cfg_above.__dict__, "policy": pol_with_small_split})
    expected_rows = exchange_rows((3072,), 3)
    assert expected_rows > 1
    assert ds_bootstrap.vocabulary_channels(cfg_below, 96) == (expected_rows, False)
