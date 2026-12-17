# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU unit tests for TP=2 Lossless MXFP4 Adaptive Residency + Architecture B DCP=2."""

from __future__ import annotations

from dataclasses import dataclass, replace
from types import SimpleNamespace

import pytest
import torch

from b12x.comm.pcie.pcie_sm_allgather import PCIeSmP2PAllGather
from hyperflare_recipes.components.tiered_moe.packer import (
    DEFAULT_PREDICTOR_REPOSITORY,
    DEFAULT_PREDICTOR_REVISION,
)
from hyperflare_recipes.components.tiered_moe_offload import TieredMoeAttachment
from hyperflare_recipes.parameters import TieredMoeOffloadParameters
from hyperflare_recipes.recipes.deepseek41 import bootstrap as ds41_bootstrap
from hyperflare_recipes.recipes.deepseek41 import recipe as ds41_recipe
from hyperflare_recipes.recipes.deepseek41.dcp import (
    DCP_RECON_MAX_CHUNK_BYTES,
    NVFP4_LATENT_RECORD_BYTES,
    PreparedDCPKVReconstruct,
    _ReconAllGatherOp,
    dcp_local_slots,
    dcp_reconstruct_reference,
)
from hyperflare_recipes.recipes.deepseek41.tp3_policy import (
    EMBED_TOKENS_BYTES,
    MARKOV_EMBED_BYTES,
    VISION_ARENA_BYTES,
    VISION_TOWER_BYTES,
    DeepSeek41TP3Policy,
)
from ignition.parameters import ParameterContext


def test_tp2_mxfp4_offload_policy_fields_and_host_offload_bytes():
    pol = DeepSeek41TP3Policy.resolve(
        world_size=2,
        prefill_chunk_size=4096,
        vocabulary_parallel_sampling=True,
        dspark=True,
        tiered_offload=True,
        dcp=True,
        dcp_degree=2,
    )
    assert pol.world_size == 2
    assert pol.dcp_degree == 2

    # Tier-1 fixed non-MoE VRAM reclaims.
    mem = pol.memory
    assert mem.embed_host is True
    assert mem.embed_rows is True
    assert mem.vision_host is True
    assert mem.vision_stage is True
    assert mem.vision_stage_copy == "kernel"
    assert mem.vision_arena_host is True
    assert mem.shared_vision_slab is True
    assert mem.markov_embed_host is True
    assert mem.markov_stage_rows is True
    assert mem.engram_staging_host is True
    assert mem.admission_histogram_host is True
    assert mem.share_engram_token_map is True
    assert mem.share_engram_residual is True
    assert mem.trim_vocab_gather is True
    assert mem.skip_draft_vocab_gather is True
    assert mem.share_vocab_columns is True
    assert mem.zero_rep_attention is False
    assert mem.rep_wob is False
    assert mem.engram_projection_gather is False
    assert mem.engram_full_projection is True
    assert mem.peer_slab is True
    assert mem.skip_unused_bf16_twoshot is True
    assert mem.share_bf16_gemv_flags is True
    assert mem.engram_single_chunk_decode is True
    assert mem.scratch_pool_split == 8
    assert mem.examples_pool_flush_bytes == (16 << 20)

    expected_host_bytes = (
        EMBED_TOKENS_BYTES + MARKOV_EMBED_BYTES + VISION_TOWER_BYTES + VISION_ARENA_BYTES
    )
    assert mem.host_offload_bytes == expected_host_bytes

    # tiered_moe-safe PrefillSchedulePolicy.
    pre = pol.prefill
    assert pre.prefill_dma is False
    assert pre.rs_only_dma is False
    assert pre.chunked_live_rows_ar is True
    assert pre.index_side_prefill is True
    assert pre.wo_micro_chunk is True
    assert pre.engram_lookup_mode == "vec4"
    assert pre.engram_no_readiness_barrier is True
    assert pre.staged_compile is True
    assert pre.staged_row_shard_max_tokens == 0

    # Non-DCP TP=2 offload keeps staged_row_shard_max_tokens=6144.
    pol_nodcp = DeepSeek41TP3Policy.resolve(
        world_size=2,
        prefill_chunk_size=4096,
        vocabulary_parallel_sampling=False,
        dspark=False,
        tiered_offload=True,
        dcp=False,
    )
    assert pol_nodcp.prefill.staged_row_shard_max_tokens == 6144
    assert pol_nodcp.memory.markov_embed_host is False
    assert pol_nodcp.memory.markov_stage_rows is False
    assert pol_nodcp.memory.trim_vocab_gather is False
    assert pol_nodcp.memory.skip_draft_vocab_gather is False
    assert pol_nodcp.memory.share_vocab_columns is False
    assert pol_nodcp.memory.host_offload_bytes == (
        EMBED_TOKENS_BYTES + VISION_TOWER_BYTES + VISION_ARENA_BYTES
    )
    assert pol_nodcp.decode.context_side_stream is False
    assert pol_nodcp.decode.vocab_fused_summary is False
    assert pol_nodcp.decode.deferred_vocab_norm is False
    assert pol_nodcp.decode.logprob_single_exchange is False

    # tiered_moe-safe DecodeFusionPolicy (with use_cute_megakernel=False!).
    dec = pol.decode
    assert dec.fuse_decode_prologue is True
    assert dec.rotary_once is True
    assert dec.glue_pass2 is True
    assert dec.mma_pad_once is True
    assert dec.pin_small_qproj is True
    assert dec.pin_mid_qkv_norm is True
    assert dec.a16_qkv is False
    assert dec.qkva_tile_m == 32
    assert dec.qkva_split_k == 5
    assert dec.qkv_sk5_max_m == 64
    assert dec.qb_tile_n == 128
    assert dec.fuse_window_writer is True
    assert dec.hoist_decode_l1_engram is True
    assert dec.engram_side_layers == frozenset({1, 14})
    assert dec.engram_side_split is True
    assert dec.engram2_dsa_overlap is True
    assert dec.engram2_stage1_layer == 10
    assert dec.engram2_stage2_layer == 13
    assert dec.engram_low_prio_mode == "after_q_b"
    assert dec.index_side_stream is True
    assert dec.dsa_r2_hoist_kva is True
    assert dec.context_side_stream is True
    assert dec.defer_aux_mhc is True
    assert dec.vocab_fused_summary is True
    assert dec.deferred_vocab_norm is True
    assert dec.markov_batched_opt == 3
    assert dec.draft_head_auto_act is True
    assert dec.verify_score_block == 2048
    assert dec.verify_correction_block == 256
    assert dec.logprob_single_exchange is True
    assert dec.single_row_commit is True
    assert dec.use_cute_megakernel is False

    # Guard rails: SM103, RoCE, TP=1 offload must NOT enter is_tp2_mxfp4_offload.
    for kwargs in (
        dict(world_size=2, tiered_offload=True, is_sm103=True),
        dict(world_size=2, tiered_offload=True, is_roce=True),
        dict(world_size=1, tiered_offload=True),
    ):
        other = DeepSeek41TP3Policy.resolve(**kwargs)
        assert other.memory.embed_host is False
        assert other.memory.vision_host is False


def test_tp2_mxfp4_offload_planner_weights_bytes_subtracts_host_offload():
    ckpt = ds41_recipe.RECIPE.checkpoints[0]
    offload_params = replace(
        ds41_recipe.RECIPE.parameters,
        tiered_moe_offload=replace(
            ds41_recipe.RECIPE.parameters.tiered_moe_offload, enabled=True, offload_only=True
        ),
    )
    gpus = tuple(SimpleNamespace(capability=(12, 0), total_bytes=96 << 30, free_bytes=94 << 30) for _ in range(2))
    ctx = ParameterContext(
        recipe=ds41_recipe.RECIPE,
        checkpoint=ckpt,
        root=offload_params,
        defaults=ds41_recipe.RECIPE.parameters,
        gpus=gpus,
        world_size=2,
        command="export",
    )
    policy = offload_params.resolve_policy(ctx, world_size=2, trellismx=False)
    assert policy.memory.host_offload_bytes == (
        EMBED_TOKENS_BYTES + MARKOV_EMBED_BYTES + VISION_TOWER_BYTES + VISION_ARENA_BYTES
    )
    est = ds41_recipe.RECIPE.weights_bytes(ckpt, 2, offload_params)
    base_non_moe = (
        ds41_recipe.RECIPE.base_weights_bytes(ckpt, 2, offload_params.speculation)
        - offload_params.tiered_moe_offload.offloaded_expert_bytes // 2
    )
    assert est == max(0, base_non_moe - policy.memory.host_offload_bytes)


def test_mxfp4_tp2_auto_predictor_uses_1214_knapsack(tmp_path, monkeypatch):
    import huggingface_hub
    import ignition.preparation.rank_group as rank_group_mod

    downloads: list[dict] = []

    def _fake_download(*, repo_id, filename, revision=None, cache_dir=None):
        downloads.append(
            {
                "repo_id": repo_id,
                "filename": filename,
                "revision": revision,
                "cache_dir": cache_dir,
            }
        )
        out = tmp_path / filename.replace("/", "_")
        out.write_bytes(b"knapsack")
        return str(out)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _fake_download)

    offload_params = replace(
        ds41_recipe.RECIPE.parameters.tiered_moe_offload, enabled=True
    )
    assert offload_params.default_predictor_model == "deepseek41"
    assert offload_params.default_multi_gpu_predictor == "none"

    # TP=1 keeps learned; TP>=2 uses demand-only + pinned 1214 knapsack.
    assert offload_params.resolved_predictor_mode(world_size=1) == "learned"
    assert offload_params.uses_default_knapsack(world_size=1) is False
    assert offload_params.resolved_predictor_mode(world_size=2) == "none"
    assert offload_params.uses_default_knapsack(world_size=2) is True

    # Status parts reflect the multi-GPU default.
    assert offload_params.status_parts(
        ParameterContext(world_size=2, gpus=(), checkpoint=ds41_recipe.RECIPE.checkpoints[0])
    ) == ["tiered MoE offload (none)"]
    assert offload_params.status_parts(
        ParameterContext(world_size=1, gpus=(), checkpoint=ds41_recipe.RECIPE.checkpoints[0])
    ) == ["tiered MoE offload (learned)"]

    # End-to-end TieredMoeAttachment.resolve_parameters downloads deepseek41/model.safetensors.
    resolved = TieredMoeAttachment.resolve_parameters(
        offload_params,
        model_tag="deepseek41",
        hub_cache=tmp_path,
        world_size=2,
    )
    assert resolved.predictor_mode == "none"
    assert resolved.predictor_weights == str(tmp_path / "deepseek41_model.safetensors")
    assert downloads == [
        {
            "repo_id": DEFAULT_PREDICTOR_REPOSITORY,
            "filename": "deepseek41/model.safetensors",
            "revision": DEFAULT_PREDICTOR_REVISION,
            "cache_dir": str(tmp_path),
        }
    ]

    # Even if a caller passes TieredMoeOffloadParameters(enabled=True) with default_multi_gpu_predictor=None,
    # deepseek41.recipe.prepare sets default_multi_gpu_predictor="none" for MXFP4 TP>=2.
    @dataclass(frozen=True)
    class _StubConfig:
        parameters: object
        kernel_cache: object
        devices: tuple[int, ...] = (0, 1)
        hosts: object = None
        minimum_pages: int = 0
        draft_checkpoint: object = None
        draft_is_embedded: bool = False
        sm103: object = None
        lcm_shards: object = None
        policy: object = None

    downloads.clear()
    seen = {}
    bare_offload = replace(
        ds41_recipe.RECIPE.parameters,
        tiered_moe_offload=TieredMoeOffloadParameters(enabled=True, default_predictor_model="deepseek41"),
    )
    plan = SimpleNamespace(
        parameters=bare_offload,
        speculation=None,
        world_size=2,
        gpus=(0, 1),
        hub_cache=tmp_path,
        checkpoint=ds41_recipe.RECIPE.checkpoints[0],
        minimum_pages=0,
    )
    monkeypatch.setattr(
        ds41_recipe,
        "common_preparation_kwargs",
        lambda p, **kw: {"parameters": p.parameters, "kernel_cache": kw["kernel_cache"]},
    )
    monkeypatch.setattr(ds41_bootstrap, "PreparationConfig", _StubConfig)
    monkeypatch.setattr(
        rank_group_mod,
        "prepare_group",
        lambda snap, cfg, fn, **kw: seen.setdefault("config", cfg),
    )
    ds41_recipe.prepare(tmp_path, plan, compile_forwards=False, kernel_cache=tmp_path, progress=None)
    assert seen["config"].parameters.tiered_moe_offload.predictor_mode == "none"
    assert seen["config"].parameters.tiered_moe_offload.predictor_weights == str(
        tmp_path / "deepseek41_model.safetensors"
    )
    assert len(downloads) == 1


def test_dcp_bootstrap_prefers_dynamic_pcie_dcp_kv_reconstruct_never_dma(monkeypatch):
    from b12x.comm.pcie.pcie_dcp_kv_reconstruct import PCIeDCPKVReconstruct

    recon_calls: list[dict] = []
    fake_recon_rt = SimpleNamespace(
        DYNAMIC_DCP_KV_RECONSTRUCT=True,
        USES_DMA_COPY=False,
        shard_capacity=DCP_RECON_MAX_CHUNK_BYTES,
        reconstruct=lambda *a, **kw: None,
    )

    def _fake_recon_from_group(**kwargs):
        recon_calls.append(kwargs)
        return fake_recon_rt

    def _forbid_dma():
        raise AssertionError("DMA all-reduce target must NEVER be called when PCIeDCPKVReconstruct is available")

    monkeypatch.setattr(
        PCIeDCPKVReconstruct,
        "from_exchange_group",
        classmethod(lambda cls, **kw: _fake_recon_from_group(**kw)),
    )
    monkeypatch.setattr(ds41_bootstrap, "_dma_all_reduce_capable_target", _forbid_dma)

    fake_dma_prefill = SimpleNamespace(all_gather_to_dst=lambda *a, **kw: None)
    for tiered_moe_enabled, dcp_subgroup, dcp_deg in (
        (True, False, 2),
        (False, False, 3),
        (False, False, 4),
        (False, True, 2),
    ):
        fake_group = object()
        fake_ipc = object()
        rt, owned = ds41_bootstrap._allocate_dcp_recon_runtime(
            tiered_moe_enabled=tiered_moe_enabled,
            dcp_subgroup=dcp_subgroup,
            prefill_collective=fake_dma_prefill,
            dcp_group=fake_group,
            dcp_deg=dcp_deg,
            device=torch.device("cpu"),
            dcp_ipc=fake_ipc,
        )
        assert rt is fake_recon_rt
        assert owned is True
        assert recon_calls[-1] == {
            "exchange_group": fake_group,
            "device": torch.device("cpu"),
            "max_shard_bytes": DCP_RECON_MAX_CHUNK_BYTES,
            "ipc": fake_ipc,
            "stream_affine": False,
        }


def test_prepared_dcp_kv_reconstruct_dynamic_p2p_full_and_half_b():
    """Verify PreparedDCPKVReconstruct dispatches 1 dynamic op with zero _ag_ops / transient send/recv."""
    from b12x.comm.pcie.pcie_dcp_kv_reconstruct import dcp_kv_reconstruct_reference

    world = 3
    max_sp = 10
    ratio = 2
    local_recs = 64
    num_phys = 16
    torch.manual_seed(474)
    page_table = torch.randperm(num_phys, dtype=torch.int32)[:max_sp].unsqueeze(0).contiguous()
    rank_caches = [
        torch.randint(0, 256, (num_phys, local_recs * NVFP4_LATENT_RECORD_BYTES), dtype=torch.uint8)
        for _ in range(world)
    ]

    recorded_bounds: list[tuple[int, int]] = []

    class _FakeDynamicReconRuntime:
        DYNAMIC_DCP_KV_RECONSTRUCT = True
        USES_DMA_COPY = False
        shard_capacity = DCP_RECON_MAX_CHUNK_BYTES

        def prepare_kernel(self):
            pass

        def reconstruct(
            self,
            cache,
            pt,
            dst,
            start_sp,
            end_sp,
            *,
            max_superpages,
            local_page_bytes,
            group_bytes,
            planar_index=False,
        ):
            assert planar_index is False
            s0 = int(start_sp.item())
            e0 = int(end_sp.item())
            recorded_bounds.append((s0, e0))
            ref = dcp_kv_reconstruct_reference(
                rank_caches,
                [pt] * world,
                start_sp=s0,
                end_sp=e0,
                max_superpages=max_superpages,
                local_page_bytes=local_page_bytes,
                group_bytes=group_bytes,
                initial_dst=dst,
            )
            dst.view(torch.uint8).reshape(-1).copy_(ref.reshape(-1))
            return dst

    recon = PreparedDCPKVReconstruct(
        max_superpages=max_sp,
        ratio=ratio,
        record_bytes=NVFP4_LATENT_RECORD_BYTES,
        world_size=world,
        runtime=_FakeDynamicReconRuntime(),
        session=None,
        coordinator=None,
        name="dcp3_dynamic_recon",
        device=torch.device("cpu"),
        half_tokens=2048,
    )
    assert recon.is_dynamic_p2p is True
    assert recon._ag_ops == {}
    assert recon._dynamic_op is not None

    # 1. reconstruct_full with only 3 active superpages (positions < 3*384) passes end_sp=3.
    dst = torch.full(recon.dst_shape, 0x5A, dtype=torch.uint8)
    positions_3sp = torch.arange(2 * 384 + 17, dtype=torch.int32)
    recon.reconstruct_full(rank_caches[0], page_table, positions_3sp, dst)
    assert recorded_bounds[-1] == (0, 3)
    expected_full = dcp_kv_reconstruct_reference(
        rank_caches,
        [page_table] * world,
        start_sp=0,
        end_sp=3,
        max_superpages=max_sp,
        local_page_bytes=recon.local_page_bytes,
        group_bytes=recon.group_bytes,
        initial_dst=torch.full(recon.dst_shape, 0x5A, dtype=torch.uint8),
    ).reshape(recon.dst_shape)
    assert torch.equal(dst, expected_full)

    # 2. reconstruct_full with all-inactive positions passes end_sp=0 (0 iterations).
    positions_empty = torch.full((64,), -1, dtype=torch.int32)
    recon.reconstruct_full(rank_caches[0], page_table, positions_empty, dst)
    assert recorded_bounds[-1] == (0, 0)

    # 3. reconstruct_half_b reconstructs only Half B's dynamic [start_sp, end_sp) window.
    positions_b = torch.arange(4 * 384 + 5, 7 * 384 + 10, dtype=torch.int32)
    recon.reconstruct_half_b(rank_caches[0], page_table, positions_b, dst)
    assert recorded_bounds[-1] == (4, 8)


def test_recon_all_gather_op_and_reconstruct_with_sm_p2p_runtime():
    """Verify _ReconAllGatherOp & PreparedDCPKVReconstruct work cleanly with SM-P2P runtime (zero DMA plan)."""
    world = 2
    max_sp = 4
    ratio = 2
    local_recs = 64
    num_phys = 8

    # Construct rank-local caches and verify end-to-end DCP=2 reconstruct via SM-P2P runtime mock.
    torch.manual_seed(123)
    page_table = torch.tensor([[3, 1, 6, 0]], dtype=torch.int32)
    rank_caches = [
        torch.randint(0, 256, (num_phys, local_recs * NVFP4_LATENT_RECORD_BYTES), dtype=torch.uint8)
        for _ in range(world)
    ]

    # Build a rank-0 / rank-1 pair of SM-P2P runtimes backed by a shared exchange hook.
    pending_sends: list[torch.Tensor] = []

    class _FakeSmP2PRuntime:
        SM_P2P_ALL_GATHER = True
        USES_DMA_COPY = False

        def __init__(self, r: int):
            self.rank = r
            self.group = object()  # Present, yet _ReconAllGatherOp must NOT call pcie.dma_query_from_metadata!
            self.shard_capacity = DCP_RECON_MAX_CHUNK_BYTES
            self.prepared = False

        def prepare_kernel(self):
            self.prepared = True

        def all_gather_to_dst(self, inp: torch.Tensor, *, plan=None, out: torch.Tensor | None = None):
            assert plan is None
            assert out is not None
            # Simulate rank-r supplying rank_caches[0..world-1] packed identically.
            out[self.rank].copy_(inp)
            peer = 1 - self.rank
            peer_send = torch.empty_like(inp.view(torch.uint8))
            pt = page_table[0]
            for sp in range(int(peer_send.shape[0])):
                phys = int(pt[sp].item())
                if phys >= 0:
                    peer_send[sp].copy_(rank_caches[peer][phys])
            out[peer].copy_(peer_send.view(inp.dtype))
            pending_sends.append(inp)
            return out

    rt0 = _FakeSmP2PRuntime(0)
    recon = PreparedDCPKVReconstruct(
        max_superpages=max_sp,
        ratio=ratio,
        record_bytes=NVFP4_LATENT_RECORD_BYTES,
        world_size=world,
        runtime=rt0,
        session=None,
        coordinator=None,
        name="dcp2_sm_p2p_recon",
        device=torch.device("cpu"),
    )
    for op in recon._ag_ops.values():
        assert isinstance(op, _ReconAllGatherOp)
        assert op.plan is None

    positions = torch.arange(max_sp * 256, dtype=torch.int32)
    dst = torch.zeros(recon.dst_shape, dtype=torch.uint8)
    recon.reconstruct_full(rank_caches[0], page_table, positions, dst)
    assert len(pending_sends) >= 1

    expected = dcp_reconstruct_reference(
        rank_caches,
        page_table,
        ratio=ratio,
        record_bytes=NVFP4_LATENT_RECORD_BYTES,
        max_superpages=max_sp,
    )
    assert torch.equal(dst, expected)


def test_tp2_mxfp4_omits_wo_values_tiled_for_resident_and_offload(monkeypatch):
    """TP=2 MXFP4 passes tiled=False (and include_tiled=False to pack_weights) for resident & offload."""
    from hyperflare_recipes.components.block_fp8_weights import BlockFP8WeightLoader
    from hyperflare_recipes.recipes.deepseek41.weights import DeepSeekWeightLoader

    # Verify source-level contract in DeepSeekWeightLoader.load_layer & BlockFP8WeightLoader.load_attention_output.
    import inspect

    wl_src = inspect.getsource(DeepSeekWeightLoader.load_layer)
    assert 'wo_kw["tiled"] = False' in wl_src
    assert "shard.world_size == 2" in wl_src
    assert "not is_offload" not in wl_src

    bfp8_src = inspect.getsource(BlockFP8WeightLoader.load_attention_output)
    assert 'pack_kwargs["include_tiled"] = False' in bfp8_src
