# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU-only verification for Wave 46 Track 1C: layer % 3 unpadded (3, 3, 2) attention group rotation."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.weight_gather import (
    BOUND_CUR_LAYER,
    BOUND_NEXT_LAYER,
    DS41AttentionWeightGatherer,
    WeightGatherPolicy,
    _qb_direct_dst_targets,
    _woa_direct_dst_targets,
    reconstruct_ds41_attention_asymmetric_packed,
    reconstruct_ds41_attention_from_rank_shards,
    reconstruct_ds41_attention_scratch_views,
)
from hyperflare_recipes.recipes.deepseek41.attention import (
    AttentionScratch,
    layer_attention_heads,
    should_use_split_swa_h24,
)
from hyperflare_recipes.recipes.deepseek41.staged import (
    StagedNonDmaGenerationForward,
    StagedRowShardPrefillForward,
    _decoder_has_rotated_heads,
    _layer_attn_heads,
    _rotated_layer_variant,
)
from hyperflare_recipes.recipes.deepseek41.tp3_policy import (
    DeepSeek41TP3Policy,
    MemoryPlacementPolicy,
    rotated_attention_group_bytes,
    rotated_attention_group_range,
    rotated_attention_rank_groups,
)


def _to_logical_mma(phys: torch.Tensor) -> torch.Tensor:
    return phys.permute(3, 4, 1, 5, 2, 0)


def _make_full_and_rotated_rank_shards(
    *,
    world: int = 3,
    rank_groups: tuple[int, ...] = (3, 3, 2),
    num_heads: int = 64,
    head_dim: int = 64,
    q_lora_rank: int = 256,
    o_groups: int = 8,
    o_lora_rank: int = 128,
    hidden_size: int = 256,
    seed: int = 17,
):
    """Build synthetic full-head DS41 MXFP8 attention weights and unpadded per-rank slices."""
    from b12x.gemm._shared.wo_mxfp8 import MXFP8Rows, WOProjectionMXFP8Weights
    from b12x.gemm.blockscaled._linear import MXFP8LinearWeight

    gen = torch.Generator().manual_seed(seed)
    full_q_rows = num_heads * head_dim
    group_w = full_q_rows // o_groups
    full_o_cols = o_groups * o_lora_rank

    config_text = {
        "num_attention_heads": num_heads,
        "head_dim": head_dim,
        "q_lora_rank": q_lora_rank,
        "o_groups": o_groups,
        "o_lora_rank": o_lora_rank,
        "hidden_size": hidden_size,
    }

    full_qb_vals = torch.randint(1, 250, (full_q_rows, q_lora_rank), dtype=torch.uint8, generator=gen)
    full_qb_sc_phys = torch.randint(
        1, 250, (1, full_q_rows // 128, q_lora_rank // 128, 32, 4, 4), dtype=torch.uint8, generator=gen
    )
    full_woa_vals = torch.randint(1, 250, (o_groups, o_lora_rank, group_w), dtype=torch.uint8, generator=gen)
    full_woa_sc_phys = torch.randint(
        1, 250, (o_groups, o_lora_rank // 128, group_w // 128, 32, 4, 4), dtype=torch.uint8, generator=gen
    )
    full_wob_vals = torch.randint(1, 250, (hidden_size, full_o_cols), dtype=torch.uint8, generator=gen)
    full_wob_sc_phys = torch.randint(
        1, 250, (1, hidden_size // 128, full_o_cols // 128, 32, 4, 4), dtype=torch.uint8, generator=gen
    )

    rank_attns = []
    g0 = 0
    for r in range(world):
        lg = rank_groups[r]
        g1 = g0 + lg
        q0, q1 = g0 * group_w, g1 * group_w
        k0, k1 = g0 * o_lora_rank, g1 * o_lora_rank

        qb_v = full_qb_vals[q0:q1].contiguous()
        qb_s = full_qb_sc_phys[:, q0 // 128 : q1 // 128].contiguous()
        qb_weight = MXFP8LinearWeight(
            weight=MXFP8Rows(
                values=qb_v.view(torch.float8_e4m3fn),
                scale_rows=None,
                scale_mma=_to_logical_mma(qb_s).view(torch.float8_e8m0fnu),
            ),
            in_features=q_lora_rank,
            padded_in_features=q_lora_rank,
            out_features=q1 - q0,
        )

        woa_v = full_woa_vals[g0:g1].contiguous()
        woa_s = full_woa_sc_phys[g0:g1].contiguous()
        wob_v = full_wob_vals[:, k0:k1].contiguous()
        wob_s = full_wob_sc_phys[:, :, k0 // 128 : k1 // 128].contiguous()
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
            groups=lg,
            group_width=group_w,
            rank=o_lora_rank,
            hidden=hidden_size,
        )
        rank_attns.append({"q_b": qb_weight, "output": out_weight})
        g0 = g1

    full_ref = (
        full_qb_vals,
        full_qb_sc_phys,
        full_woa_vals,
        full_woa_sc_phys,
        full_wob_vals,
        full_wob_sc_phys,
    )
    return config_text, rank_attns, full_ref


def _assert_bit_exact(rec, full_ref):
    (
        full_qb_vals,
        full_qb_sc_phys,
        full_woa_vals,
        full_woa_sc_phys,
        full_wob_vals,
        full_wob_sc_phys,
    ) = full_ref
    torch.testing.assert_close(rec.q_b.weight.values.view(torch.uint8), full_qb_vals, atol=0, rtol=0)
    torch.testing.assert_close(
        rec.q_b.weight.scale_mma.permute(5, 2, 4, 0, 1, 3).contiguous().view(torch.uint8),
        full_qb_sc_phys,
        atol=0,
        rtol=0,
    )
    torch.testing.assert_close(
        rec.output.wo_a.values.permute(2, 0, 1).contiguous().view(torch.uint8),
        full_woa_vals,
        atol=0,
        rtol=0,
    )
    torch.testing.assert_close(
        rec.output.wo_a.scale_mma.permute(5, 2, 4, 0, 1, 3).contiguous().view(torch.uint8),
        full_woa_sc_phys,
        atol=0,
        rtol=0,
    )
    torch.testing.assert_close(rec.output.wo_b.values.view(torch.uint8), full_wob_vals, atol=0, rtol=0)
    torch.testing.assert_close(
        rec.output.wo_b.scale_mma.permute(5, 2, 4, 0, 1, 3).contiguous().view(torch.uint8),
        full_wob_sc_phys,
        atol=0,
        rtol=0,
    )


# ---------------------------------------------------------------------------
# 1. Group Partition Bijection, Balance & Exact VRAM Savings
# ---------------------------------------------------------------------------


def test_rotated_attention_partition_bijection_and_balance_43_layers():
    world = 3
    o_groups = 8
    expected_patterns = {
        0: (3, 3, 2),
        1: (3, 2, 3),
        2: (2, 3, 3),
    }

    main_totals = [0, 0, 0]
    draft_totals = [0, 0, 0]
    total_counts = [0, 0, 0]

    for global_layer in range(43):  # 40 main (0..39) + 3 draft (40..42)
        rg = rotated_attention_rank_groups(o_groups, world, global_layer)
        assert rg == expected_patterns[global_layer % 3]
        assert sum(rg) == o_groups

        # Verify disjoint, contiguous, strictly monotonically increasing partition of [0, 8)
        covered: list[int] = []
        prev_end = 0
        for r in range(world):
            g0, g1 = rotated_attention_group_range(o_groups, r, world, global_layer)
            assert g0 == prev_end
            assert g1 - g0 == rg[r]
            assert g1 - g0 in (2, 3)
            covered.extend(range(g0, g1))
            prev_end = g1
            total_counts[r] += g1 - g0
            if global_layer < 40:
                main_totals[r] += g1 - g0
            else:
                draft_totals[r] += g1 - g0
        assert covered == list(range(o_groups))

    assert tuple(main_totals) == (107, 107, 106)
    assert sum(main_totals) == 40 * o_groups
    assert tuple(draft_totals) == (8, 8, 8)
    assert sum(draft_totals) == 3 * o_groups
    assert tuple(total_counts) == (115, 115, 114)
    assert sum(total_counts) == 43 * o_groups

    # Exact byte savings vs uniform padded 3 groups/layer (129 groups/rank across 43 layers)
    group_bytes = rotated_attention_group_bytes(
        num_attention_heads=64,
        head_dim=512,
        q_lora_rank=1280,
        o_groups=8,
        o_lora_rank=1024,
        hidden_size=5120,
        include_scale_rows=False,
    )
    # 1 group = q_b (4096*1280 + 32*10*512) + wo_a (1024*4096 + 8*32*512) + wo_b (5120*1024 + 40*8*512) + sink (32)
    assert group_bytes == 5_406_720 + 4_325_376 + 5_406_720 + 32
    assert group_bytes == 15_138_848
    mib = 1024 * 1024
    assert group_bytes / mib == pytest.approx(14.4375305, abs=1e-6)

    padded_groups_per_rank = 43 * 3  # 129
    saved_groups_per_rank = tuple(padded_groups_per_rank - c for c in total_counts)
    assert saved_groups_per_rank == (14, 14, 15)
    saved_mib_per_rank = tuple(g * group_bytes / mib for g in saved_groups_per_rank)
    assert saved_mib_per_rank[0] == pytest.approx(202.1254, abs=1e-3)
    assert saved_mib_per_rank[1] == pytest.approx(202.1254, abs=1e-3)
    assert saved_mib_per_rank[2] == pytest.approx(216.5630, abs=1e-3)
    avg_saved_mib = sum(saved_mib_per_rank) / 3.0
    assert 206.9 < avg_saved_mib < 207.0
    total_saved_mib = sum(saved_mib_per_rank)
    assert 620.8 < total_saved_mib < 620.9


def test_rotated_attention_uniform_when_divisible():
    for world in (1, 2, 4, 8):
        for layer in range(8):
            rg = rotated_attention_rank_groups(8, world, layer)
            assert rg == (8 // world,) * world


# ---------------------------------------------------------------------------
# 2. Policy Gating & Weight Fingerprints
# ---------------------------------------------------------------------------


def test_policy_gating_rotate_attention_groups():
    # Standalone TP=3 MXFP4 PCIe resident -> enabled!
    pol_tp3 = DeepSeek41TP3Policy.resolve(
        world_size=3,
        is_roce=False,
        is_sm103=False,
        tiered_offload=False,
        trellismx=False,
        shared_extents=False,
        multi_tp=False,
    )
    assert pol_tp3.memory.rotate_attention_groups is True
    assert pol_tp3.target_weight_fingerprint_fields()["rotate_attention_groups"] is True
    assert pol_tp3.draft_weight_fingerprint_fields()["rotate_attention_groups"] is True

    # Every non-standalone-TP3-MXFP4 configuration MUST leave rotate_attention_groups=False!
    disabled_cases = [
        dict(world_size=1),
        dict(world_size=2),
        dict(world_size=4),
        dict(world_size=8),
        dict(world_size=3, multi_tp=True),
        dict(world_size=3, shared_extents=True),
        dict(world_size=3, trellismx=True),
        dict(world_size=3, is_sm103=True),
        dict(world_size=3, is_roce=True),
        dict(world_size=3, tiered_offload=True),
    ]
    for kwargs in disabled_cases:
        pol = DeepSeek41TP3Policy.resolve(**kwargs)
        assert pol.memory.rotate_attention_groups is False, f"expected False for {kwargs}"
        assert pol.target_weight_fingerprint_fields()["rotate_attention_groups"] is False
        assert pol.draft_weight_fingerprint_fields()["rotate_attention_groups"] is False

    # Default MemoryPlacementPolicy has rotate_attention_groups=False
    assert MemoryPlacementPolicy().rotate_attention_groups is False


# ---------------------------------------------------------------------------
# 3. Weight Loader Unpadded Rotated Ranges (40 Main + 3 Draft)
# ---------------------------------------------------------------------------


def test_weight_loader_rotated_and_non_rotated_ranges():
    from hyperflare_recipes.recipes.deepseek41 import weights as weights_mod

    for rotate in (True, False):
        for rank in range(3):
            calls: list[tuple[str, tuple[int, int], bool]] = []

            class _StubLoader(weights_mod.DeepSeekWeightLoader):
                def load_linear_group(self, names, *, row_ranges=None, pad=False, **kwargs):
                    if any("wq_b" in n for n in names):
                        calls.append(("q_b", row_ranges[0], pad))
                    return SimpleNamespace()

                def load_attention_output(self, prefix, groups, *, pad=False, **kwargs):
                    calls.append(("output", groups, pad))
                    return SimpleNamespace()

                def load_padded_tensor(self, name, *, rows, **kwargs):
                    if "attn_sink" in name:
                        calls.append(("sink", rows, False))
                    return torch.zeros((rows[1] - rows[0],))

                def load_tensor(self, *args, **kwargs):
                    return torch.zeros((4,))

                def load_linear(self, *args, **kwargs):
                    return SimpleNamespace()

                def load_experts(self, *args, **kwargs):
                    return SimpleNamespace()

            loader = object.__new__(_StubLoader)
            loader.config = SimpleNamespace(
                layers=40,
                text={
                    "num_attention_heads": 64,
                    "head_dim": 512,
                    "o_groups": 8,
                    "o_lora_rank": 1024,
                    "n_routed_experts": 4,
                    "moe_intermediate_size": 288,
                    "hidden_size": 5120,
                    "engram_layer_ids": (),
                    "kv_source_layer_ids": (),
                    "index_source_layer_ids": (),
                },
                draft=SimpleNamespace(experts=4),
                vision=None,
            )
            loader.shard = TensorParallelShard(rank, 3)
            loader.device = torch.device("cpu")
            loader.tiered_packer = None
            loader.share_expert_slabs = False
            loader.lcm_shards = None
            loader.trellismx_source = None
            loader.policy = None
            loader.rotate_attention_groups = rotate

            # Check main layers 0..2 and draft layers 0..2 (global 40..42)
            for layer_idx, draft in ((0, False), (1, False), (2, False), (0, True), (1, True), (2, True)):
                calls.clear()
                loader.load_layer(layer_idx, draft=draft)
                by_kind = {k: (rng, pad) for k, rng, pad in calls}
                if rotate:
                    gl = (40 + layer_idx) if draft else layer_idx
                    g0, g1 = rotated_attention_group_range(8, rank, 3, gl)
                    assert by_kind["q_b"] == ((g0 * 4096, g1 * 4096), False)
                    assert by_kind["output"] == ((g0 * 1024, g1 * 1024), False)
                    assert by_kind["sink"] == ((g0 * 8, g1 * 8), False)
                else:
                    g0, g1 = loader.shard.padded_partition(8)
                    assert by_kind["q_b"] == ((g0 * 4096, g1 * 4096), True)
                    assert by_kind["output"] == ((g0 * 1024, g1 * 1024), True)
                    assert by_kind["sink"] == ((g0 * 8, g1 * 8), False)


# ---------------------------------------------------------------------------
# 4. Attention Head Detection, Contiguous Flat-Slice Scratch & split_swa_h24
# ---------------------------------------------------------------------------


def test_layer_attention_heads_and_contiguous_scratch_flat_slice():
    _, rank_attns, _ = _make_full_and_rotated_rank_shards(rank_groups=(3, 2, 3), head_dim=64)
    assert layer_attention_heads(rank_attns[0], head_dim=64, heads_per_group=8) == 24
    assert layer_attention_heads(rank_attns[1], head_dim=64, heads_per_group=8) == 16
    assert layer_attention_heads(rank_attns[2], head_dim=64, heads_per_group=8) == 24
    assert layer_attention_heads({}, default_heads=24) == 24

    # Contiguous flat-slice view of AttentionScratch for 16 heads out of 24-head scratch
    tokens = 7
    scratch = AttentionScratch.allocate(tokens, world=3, device=torch.device("cpu"))
    assert scratch.query.shape == (tokens, 24, 512)
    assert scratch.attended.shape == (tokens, 24, 512)

    q_16 = scratch.query.reshape(-1)[: tokens * 16 * 512].view(tokens, 16, 512)
    a_16 = scratch.attended.reshape(-1)[: tokens * 16 * 512].view(tokens, 16, 512)
    assert q_16.is_contiguous()
    assert a_16.is_contiguous()
    assert q_16.data_ptr() == scratch.query.data_ptr()
    assert a_16.data_ptr() == scratch.attended.data_ptr()
    # Flat 2D GEMM view must succeed without copy (standard [:, :16, :] would raise RuntimeError!)
    assert q_16.view(tokens, 16 * 512).shape == (tokens, 8192)
    assert a_16.view(tokens, 16 * 512).shape == (tokens, 8192)

    # b12x split-SWA H24 constraint: disabled for 16-head layers
    assert should_use_split_swa_h24(
        8,
        mode="verify",
        max_query_tokens=8,
        num_q_heads=16,
        mla_compute_mode="b12x",
        device=torch.device("cpu"),
    ) is False


# ---------------------------------------------------------------------------
# 5. Decode / AllReduce Mathematical Equivalence Across All 3 Permutations
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("rank_groups", [(3, 3, 2), (3, 2, 3), (2, 3, 3)])
def test_decode_allreduce_wo_projection_equivalence(rank_groups):
    gen = torch.Generator().manual_seed(123)
    o_groups = 8
    heads_per_group = 8
    head_dim = 16
    group_w = heads_per_group * head_dim
    o_lora = 32
    hidden = 64
    tokens = 5

    # Full-head activations & weights
    attended_full = torch.randn((tokens, o_groups, group_w), dtype=torch.float64, generator=gen)
    wo_a_full = torch.randn((o_groups, o_lora, group_w), dtype=torch.float64, generator=gen)
    wo_b_full = torch.randn((hidden, o_groups * o_lora), dtype=torch.float64, generator=gen)

    # Reference full projection: Y = sum_{g=0..7} (attended[g] @ wo_a[g].T) @ wo_b[:, g*R:(g+1)*R].T
    mid_full = torch.einsum("tgd,grd->tgr", attended_full, wo_a_full).reshape(tokens, o_groups * o_lora)
    ref_out = mid_full @ wo_b_full.T

    # Sharded rotated rank partials + AllReduce sum
    partials = []
    g0 = 0
    for r, lg in enumerate(rank_groups):
        g1 = g0 + lg
        mid_r = torch.einsum("tgd,grd->tgr", attended_full[:, g0:g1], wo_a_full[g0:g1]).reshape(tokens, lg * o_lora)
        wob_r = wo_b_full[:, g0 * o_lora : g1 * o_lora]
        partials.append(mid_r @ wob_r.T)
        g0 = g1

    reduced = sum(partials)
    torch.testing.assert_close(reduced, ref_out, atol=1e-12, rtol=1e-12)


# ---------------------------------------------------------------------------
# 6. Row-Sharded Prefill weight_gather Bit-Exact Reconstruction (All 3 Permutations)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("rank_groups", [(3, 3, 2), (3, 2, 3), (2, 3, 3)])
def test_weight_gather_rotated_bit_exact_all_paths(rank_groups):
    config_text, rank_attns, full_ref = _make_full_and_rotated_rank_shards(
        world=3, rank_groups=rank_groups, seed=100 + sum(r * i for i, r in enumerate(rank_groups))
    )

    # 1. Scratch views (zero-copy DMA views path) with tail poisoning
    rec_views = reconstruct_ds41_attention_scratch_views(
        rank_attns, config_text, asym=True, poison_byte=0x5A, rank_groups=rank_groups
    )
    _assert_bit_exact(rec_views, full_ref)

    # 2. Asymmetric packed (split_woa=True and split_woa=False) with tail poisoning
    rec_asym_split, sb_split = reconstruct_ds41_attention_asymmetric_packed(
        rank_attns, config_text, split_woa=True, poison_byte=0xA5, rank_groups=rank_groups
    )
    _assert_bit_exact(rec_asym_split, full_ref)

    rec_asym_unified, sb_unified = reconstruct_ds41_attention_asymmetric_packed(
        rank_attns, config_text, split_woa=False, poison_byte=0xA5, rank_groups=rank_groups
    )
    _assert_bit_exact(rec_asym_unified, full_ref)

    # Verify exact shard_bytes_per_rank ordering tracks rank_groups
    group_w = (config_text["num_attention_heads"] * config_text["head_dim"]) // config_text["o_groups"]
    q_k = config_text["q_lora_rank"]
    o_lora = config_text["o_lora_rank"]
    hidden = config_text["hidden_size"]
    qb_per_g = group_w * q_k + (group_w // 128) * (q_k // 128) * 512
    woa_v_per_g = o_lora * group_w
    woa_s_per_g = (o_lora // 128) * (group_w // 128) * 512
    wob_per_g = hidden * o_lora + (hidden // 128) * (o_lora // 128) * 512

    assert sb_split["qb"] == tuple(g * qb_per_g for g in rank_groups)
    assert sb_unified["woa"] == tuple(g * (woa_v_per_g + woa_s_per_g) for g in rank_groups)
    assert sb_split["woa_w2_all_sc"] == tuple(
        max(0, g - 2) * woa_v_per_g + g * woa_s_per_g for g in rank_groups
    )
    assert sb_split["wob"] == tuple(g * wob_per_g for g in rank_groups)

    # 3. Unpacked unchunked AND chunked reconstruction
    rec_unchunked, chunks_u = reconstruct_ds41_attention_from_rank_shards(
        rank_attns, config_text, rank_groups=rank_groups
    )
    _assert_bit_exact(rec_unchunked, full_ref)
    assert all(c == 1 for c in chunks_u.values())

    rec_chunked, chunks_c = reconstruct_ds41_attention_from_rank_shards(
        rank_attns, config_text, max_shard_bytes=256 * 1024, rank_groups=rank_groups
    )
    _assert_bit_exact(rec_chunked, full_ref)
    assert any(c > 1 for c in chunks_c.values())


@pytest.mark.parametrize("rank_groups", [(3, 3, 2), (3, 2, 3), (2, 3, 3)])
def test_direct_dst_targets_exact_byte_bijection(rank_groups):
    world = 3
    o_groups = 8
    local_groups = 3
    group_w = 4096
    full_q_rows = o_groups * group_w
    local_q_rows = local_groups * group_w
    q_lora = 1280
    o_lora = 1024

    qb_v = torch.empty((full_q_rows, q_lora), dtype=torch.float8_e4m3fn)
    qb_s = torch.empty((1, full_q_rows // 128, q_lora // 128, 32, 4, 4), dtype=torch.uint8)
    (_, v_so, v_do, v_nb), (_, s_so, s_do, s_nb) = _qb_direct_dst_targets(
        qb_v, qb_s,
        world=world,
        full_q_rows=full_q_rows,
        local_q_rows=local_q_rows,
        q_lora_rank=q_lora,
        full_q_m_tiles=full_q_rows // 128,
        local_q_m_tiles=local_q_rows // 128,
        q_k_tiles=q_lora // 128,
        asym_last_rank=True,
        rank_groups=rank_groups,
    )
    assert v_so == (0, 0, 0)
    assert s_so == v_nb
    assert sum(v_nb) == qb_v.nbytes
    assert sum(s_nb) == qb_s.nbytes
    # Contiguous disjoint destination coverage
    assert v_do == (0, v_nb[0], v_nb[0] + v_nb[1])
    assert s_do == (0, s_nb[0], s_nb[0] + s_nb[1])

    woa_v = torch.empty((o_groups, o_lora, group_w), dtype=torch.float8_e4m3fn)
    woa_s = torch.empty((o_groups, o_lora // 128, group_w // 128, 32, 4, 4), dtype=torch.uint8)
    (_, wv_so, wv_do, wv_nb), (_, ws_so, ws_do, ws_nb) = _woa_direct_dst_targets(
        woa_v, woa_s,
        world=world,
        o_groups=o_groups,
        local_groups=local_groups,
        o_lora_rank=o_lora,
        group_width=group_w,
        wo_a_m_tiles=o_lora // 128,
        wo_a_k_tiles=group_w // 128,
        asym_last_rank=True,
        rank_groups=rank_groups,
    )
    assert wv_so == (0, 0, 0)
    assert ws_so == wv_nb
    assert sum(wv_nb) == woa_v.nbytes
    assert sum(ws_nb) == woa_s.nbytes
    assert wv_do == (0, wv_nb[0], wv_nb[0] + wv_nb[1])
    assert ws_do == (0, ws_nb[0], ws_nb[0] + ws_nb[1])


@pytest.mark.parametrize("rank", [0, 1, 2])
def test_ds41_weight_gatherer_construction_and_bind_layer_rotated(rank, monkeypatch):
    """Verify DS41AttentionWeightGatherer handles mixed 2/3-group layers on every rank (especially Rank 2 L0=2!)."""
    from hyperflare_recipes.components import weight_gather as wg_mod

    class _StubGather:
        def __init__(self, src_ex, dst_ex, *, runtime, coordinator, session, name):
            self.src_shape = tuple(src_ex.shape)
            self.dst_shape = tuple(dst_ex.shape)
            self.runtime = runtime
            self.name = name
            self.single = False
            self.plan = SimpleNamespace()

    monkeypatch.setattr(wg_mod, "PreparedGatherShards", _StubGather)

    n_layers = 6
    rank_groups_per_layer = tuple(rotated_attention_rank_groups(8, 3, i) for i in range(n_layers))
    per_layer_attns = []
    config_text = None
    for i, rg in enumerate(rank_groups_per_layer):
        cfg, rank_attns, _ = _make_full_and_rotated_rank_shards(
            world=3, rank_groups=rg, seed=500 + i
        )
        config_text = cfg
        per_layer_attns.append(rank_attns[rank])

    wg = DS41AttentionWeightGatherer(
        per_layer_attns,
        config_text,
        world_size=3,
        rank=rank,
        rank_groups_per_layer=rank_groups_per_layer,
        runtime=None,
        coordinator=None,
        session=None,
        name=f"test_rot_r{rank}",
        workspace=None,
        device=torch.device("cpu"),
        policy=WeightGatherPolicy(weight_prepack=True),
    )

    assert wg.has_rotated_groups is True
    assert wg.rank == rank
    assert wg.geom.local_groups == 3  # max across layers even when Rank 2 Layer 0 has 2 groups!
    assert wg.woa_w1_groups == 2
    assert wg.woa_w2_groups == 1
    assert all(b == 0 for b in wg._asym_compact_bytes.values())
    assert wg._precompact_wob_layers == frozenset()

    # Verify per-layer ops, rank_groups, use_direct_segment, and shared PreparedGatherShards plans
    for i, rg in enumerate(rank_groups_per_layer):
        assert wg.layer_rank_groups(i) == rg
        assert wg.layer_local_groups(i) == rg[rank]
        qb_op = wg._qb_op_for_layer(i)
        woa_op = wg._woa_op_for_layer(i)
        wob_op = wg._wob_op_for_layer(i, phased=True)
        for op in (qb_op, woa_op, wob_op):
            assert op.use_direct_segment is True
            assert op.compact_spec is None
            assert op.rank_groups == rg
            assert op.shard_bytes_per_rank is not None
            assert len(op.shard_bytes_per_rank) == 3

    # Layers with same residue L % 3 share the exact same op object
    assert wg._qb_op_for_layer(0) is wg._qb_op_for_layer(3)
    assert wg._qb_op_for_layer(1) is wg._qb_op_for_layer(4)
    assert wg._qb_op_for_layer(2) is wg._qb_op_for_layer(5)
    assert wg._qb_op_for_layer(0) is not wg._qb_op_for_layer(1)
    # Yet all 3 patterns share the EXACT SAME underlying PreparedGatherShards plan!
    assert wg._qb_op_for_layer(0).gather is wg._qb_op_for_layer(1).gather
    assert wg._qb_op_for_layer(0).gather is wg._qb_op_for_layer(2).gather

    # _BoundLayerWeightGather preserves slot ops and rank_groups
    bound = wg.bind_layer(1, 2)
    assert bound.has_rotated_groups is True
    assert bound.rank == rank
    assert bound.layer_rank_groups(BOUND_CUR_LAYER) == rank_groups_per_layer[1]
    assert bound.layer_rank_groups(BOUND_NEXT_LAYER) == rank_groups_per_layer[2]
    assert bound.layer_local_groups(BOUND_CUR_LAYER) == rank_groups_per_layer[1][rank]
    assert bound.layer_local_groups(BOUND_NEXT_LAYER) == rank_groups_per_layer[2][rank]
    assert bound._qb_op_for_layer(BOUND_CUR_LAYER) is wg._qb_op_for_layer(1)
    assert bound._qb_op_for_layer(BOUND_NEXT_LAYER) is wg._qb_op_for_layer(2)


# ---------------------------------------------------------------------------
# 7. Staged Compilation Cross-Rank AOT Catalog Invariant
# ---------------------------------------------------------------------------


def test_staged_body_cross_rank_aot_catalog_invariant():
    """All 3 ranks MUST emit identical stage key sets and zero intra-rank variant collisions on real 40-layer DS41 topology."""
    from tests.recipes.test_deepseek41_staged import (
        _FakeBatch,
        _FakePreparedGeneration,
        _build_ds41_40layer_standard_decoder,
    )

    pol_tp3 = DeepSeek41TP3Policy.resolve(world_size=3)
    assert pol_tp3.memory.rotate_attention_groups is True

    rank_stages: dict[int, tuple] = {}
    key_variant_heads: dict[tuple[str, str], set[int]] = {}
    tokens = 16

    for rank in range(3):
        dec = _build_ds41_40layer_standard_decoder(
            mode="decode",
            tokens=tokens,
            rows=tokens,
            hidden=128,
            policy=pol_tp3,
        )
        dec.weights.shard = TensorParallelShard(rank, 3)
        for i, layer in enumerate(dec.layers):
            g0, g1 = rotated_attention_group_range(8, rank, 3, i)
            layer.attention.query_shape = (tokens, (g1 - g0) * 8, 512)

        assert _decoder_has_rotated_heads(dec) is True
        gen = _FakePreparedGeneration(dec, _FakeBatch(tokens=tokens, rows=tokens))
        staged = StagedNonDmaGenerationForward(gen, name="decode16", policy=pol_tp3)
        stages = staged.compiled_stages()
        rank_stages[rank] = stages

        # Intra-rank check: every stage.key maps to at most ONE stage.variant on a single rank
        seen_key_to_variant: dict[str, str] = {}
        for st in stages:
            prev_var = seen_key_to_variant.get(st.key)
            if prev_var is not None:
                assert prev_var == st.variant, (
                    f"rank {rank}: intra-rank collision on key={st.key!r}: {prev_var!r} vs {st.variant!r}"
                )
            seen_key_to_variant[st.key] = st.variant
            # If this stage wraps a single decoder layer, verify every callsite sharing (key, variant)
            # has identical local head count!
            fwd_layer = getattr(st.forward, "layer", None)
            if fwd_layer is not None:
                h = _layer_attn_heads(fwd_layer)
                if h > 0:
                    key_variant_heads.setdefault((st.key, st.variant), set()).add(h)

    # Cross-rank AOT catalog invariant: identical key sets across all 3 ranks!
    keys_r0 = {st.key for st in rank_stages[0]}
    keys_r1 = {st.key for st in rank_stages[1]}
    keys_r2 = {st.key for st in rank_stages[2]}
    assert keys_r0 == keys_r1 == keys_r2

    # Every (key, variant) compiles for ONE unique head count across all 3 ranks!
    assert key_variant_heads, "expected per-layer head counts recorded from staged body"
    for (k, v), heads_set in key_variant_heads.items():
        assert len(heads_set) == 1, f"({k!r}, {v!r}) compiled for mixed heads {heads_set}"

    # Verify repeated full-residue body groups keep base variant ('sample') with head count in key (max cross-rank sharing!)
    assert any(st.variant == "sample" and st.key.endswith("_h24") for st in rank_stages[0])
    assert any(st.variant == "sample" and st.key.endswith("_h16") for st in rank_stages[0])

    # Verify rotated stem/tail variant helper tags rotated layers cleanly
    dec0 = _build_ds41_40layer_standard_decoder(
        mode="decode", tokens=tokens, rows=tokens, hidden=128, policy=pol_tp3
    )
    dec0.weights.shard = TensorParallelShard(0, 3)
    for i, layer in enumerate(dec0.layers):
        g0, g1 = rotated_attention_group_range(8, 0, 3, i)
        layer.attention.query_shape = (tokens, (g1 - g0) * 8, 512)
    assert _rotated_layer_variant("shared", dec0, dec0.layers[0]) == "shared_h24"
    assert _rotated_layer_variant("shared", dec0, dec0.layers[2]) == "shared_h16"
    assert _rotated_layer_variant("rank0", dec0, dec0.layers[2]) == "rank0_h16"


@pytest.mark.parametrize("rs_max_tokens", [6144, 512])
def test_staged_row_shard_prefill_cross_rank_aot_catalog_invariant(rs_max_tokens):
    """Family 3 (row-sharded DMA prefill, both per-layer and monolithic-encoder+suffix) emits identical stage key sets and zero intra-rank variant collisions across ranks 0/1/2."""
    from dataclasses import replace

    from tests.recipes.test_deepseek41_staged import (
        _FakeBatch,
        _FakePreparedGeneration,
        _build_ds41_row_shard_decoder,
    )

    base_pol = DeepSeek41TP3Policy.resolve(world_size=3)
    pol_tp3 = replace(
        base_pol,
        prefill=replace(base_pol.prefill, staged_row_shard_max_tokens=rs_max_tokens),
    )
    assert pol_tp3.memory.rotate_attention_groups is True

    rank_stages: dict[int, tuple] = {}
    tokens = 768

    for rank in range(3):
        dec = _build_ds41_row_shard_decoder(
            tokens=tokens,
            encoder_only=False,
            with_suffix128=True,
            hidden=128,
            policy=pol_tp3,
        )
        dec.weights.shard = TensorParallelShard(rank, 3)
        # Attach rotated rank_groups to the fake weight gatherer slots & rotated heads to suffix layers
        dec.weight_gather.rank = rank
        dec.weight_gather.has_rotated_groups = True
        dec.weight_gather.layer_rank_groups = lambda idx: rotated_attention_rank_groups(8, 3, idx)
        dec.weight_gather.layer_local_groups = lambda idx, r=rank: rotated_attention_rank_groups(8, 3, idx)[r]
        for i, slot in enumerate(dec.weight_gather._layer_slots):
            slot.rank_groups = rotated_attention_rank_groups(8, 3, i)
        for i in range(20, 40):
            g0, g1 = rotated_attention_group_range(8, rank, 3, i)
            dec.layers[i].attention.query_shape = (128, (g1 - g0) * 8, 512)

        gen = _FakePreparedGeneration(dec, _FakeBatch(tokens=tokens, rows=1))
        staged = StagedRowShardPrefillForward(gen, name=f"terminal_prefill{tokens}", policy=pol_tp3)
        stages = staged.compiled_stages()
        assert stages is not None and len(stages) >= 20
        rank_stages[rank] = stages

        # Intra-rank invariant: no single rank may emit two variants for the same stage key!
        seen_key_to_variant: dict[str, str] = {}
        for st in stages:
            prev_var = seen_key_to_variant.get(st.key)
            if prev_var is not None:
                assert prev_var == st.variant, (
                    f"rank {rank}: intra-rank collision on key={st.key!r}: {prev_var!r} vs {st.variant!r}"
                )
            seen_key_to_variant[st.key] = st.variant

    keys_r0 = {st.key for st in rank_stages[0]}
    keys_r1 = {st.key for st in rank_stages[1]}
    keys_r2 = {st.key for st in rank_stages[2]}
    assert keys_r0 == keys_r1 == keys_r2
    if rs_max_tokens >= tokens:
        assert any("_g" in st.variant for st in rank_stages[0])
    else:
        assert any("_r0" in st.variant for st in rank_stages[0])
        assert any("_r1" in st.variant for st in rank_stages[1])
        assert any("_r2" in st.variant for st in rank_stages[2])


def _apply_rotated_head_dependent_attrs(
    decoder,
    *,
    rank: int,
    world: int = 3,
    layer_offset: int = 0,
    start_idx: int = 0,
) -> None:
    """Populate realistic rank-divergent head-dependent attrs (oa=2048/3072, MLA flags, scratch) on rotated layers."""
    for i in range(start_idx, len(decoder.layers)):
        layer = decoder.layers[i]
        g0, g1 = rotated_attention_group_range(8, rank, world, layer_offset + i)
        local_g = g1 - g0
        heads = local_g * 8
        tokens = int(getattr(layer, "tokens", 16))
        attn = layer.attention
        attn.query_shape = (tokens, heads, 512)
        # Deliberately flip every head-dependent MLA/WO flag between 24h and 16h!
        is_full = heads == 24
        attn.mla_fused_q_rope = is_full
        attn.mla_fuses_mxfp8_wo = not is_full
        attn.supports_split_wo_wait = (lambda _v=not is_full: _v)
        attn.output_projection = SimpleNamespace(scratch=None if is_full else torch.empty(1))
        mega = getattr(layer, "cute_megakernel", None)
        if mega is not None and getattr(layer, "cute_megakernel_full_layer", False):
            mega.oa = heads * 128  # 3072 on 3-group ranks, 2048 on 2-group rank!


def _collect_aot_local_catalog(
    named_forwards: list[tuple[str, object]],
    *,
    rank: int,
    bucket_head_sigs: dict[tuple[object, str], set[tuple]],
) -> dict[object, str]:
    """Replicate ignition/preparation/aot.py:_prepare_ranks local_catalog construction & collision checks."""
    from hyperflare_recipes.recipes.deepseek41.staged import _layer_rotated_head_sig

    local_catalog: dict[object, str] = {}
    for name, fwd in named_forwards:
        stages = fwd.compiled_stages() if hasattr(fwd, "compiled_stages") else None
        if stages is None:
            variant = str(getattr(fwd, "compilation_variant", "shared"))
            prev = local_catalog.get(name)
            if prev is not None:
                assert prev == variant, f"rank {rank}: unstaged collision on {name!r}: {prev!r} vs {variant!r}"
            local_catalog[name] = variant
            continue
        for st in stages:
            item_key = st.item_key
            prev = local_catalog.get(item_key)
            if prev is not None:
                assert prev == st.variant, (
                    f"rank {rank}: intra-rank AOT catalog collision on item_key={item_key!r}: "
                    f"{prev!r} vs {st.variant!r} (from forward {name!r})"
                )
            local_catalog[item_key] = st.variant
            fwd_layer = getattr(st.forward, "layer", None)
            if fwd_layer is not None and getattr(fwd_layer, "attention", None) is not None:
                h = _layer_attn_heads(fwd_layer)
                if h in (16, 24):
                    bucket_head_sigs.setdefault((item_key, st.variant), set()).add(
                        _layer_rotated_head_sig(fwd_layer)
                    )
    return local_catalog


@pytest.mark.parametrize("rs_max_tokens", [6144, 512])
def test_full_catalog_cross_rank_aot_keys_with_oa2048_and_mla_flags(rs_max_tokens):
    """Regression test for aot.py:2078 ('ranks prepared different forward catalogs') across ALL staged families.

    With rotated (3, 3, 2) attention groups, 24-head and 16-head layers have different:
      - full-layer megakernel ``oa`` (3072 vs 2048)
      - ``mla_fused_q_rope`` (True vs False)
      - ``mla_fuses_mxfp8_wo`` (False vs True)
      - ``supports_split_wo_wait()`` & ``output_projection.scratch``
    Every rank MUST still emit the EXACT same ``local_catalog.keys()`` (``CompiledStage.item_key`` set)
    with zero intra-rank variant collisions and zero mixed head-sig buckets!
    """
    from dataclasses import replace

    from hyperflare_recipes.recipes.deepseek41.staged import (
        StagedPackedSpeculativeForward,
        StagedParallelDraftForward,
    )
    from tests.recipes.test_deepseek41_staged import (
        _FakeBatch,
        _FakeCuteMegakernel,
        _FakePackedProposalSource,
        _FakePackedRound,
        _FakePackedTarget,
        _FakePreparedGeneration,
        _build_ds41_40layer_standard_decoder,
        _build_ds41_row_shard_decoder,
        _make_fake_spec_owner,
    )

    base_pol = DeepSeek41TP3Policy.resolve(world_size=3)
    pol_tp3 = replace(
        base_pol,
        prefill=replace(base_pol.prefill, staged_row_shard_max_tokens=rs_max_tokens),
    )

    catalogs: dict[int, dict[object, str]] = {}
    bucket_head_sigs: dict[tuple[object, str], set[tuple]] = {}

    for rank in range(3):
        named_forwards: list[tuple[str, object]] = []

        # 1. Plain decode16 with full-layer CuTe megakernel (oa=3072 vs oa=2048!)
        dec_decode = _build_ds41_40layer_standard_decoder(
            mode="decode",
            tokens=16,
            rows=16,
            use_cute_megakernel=True,
            cute_full_layer=True,
            hidden=128,
            policy=pol_tp3,
        )
        dec_decode.weights.shard = TensorParallelShard(rank, 3)
        _apply_rotated_head_dependent_attrs(dec_decode, rank=rank)
        gen_decode = _FakePreparedGeneration(dec_decode, _FakeBatch(tokens=16, rows=16))
        named_forwards.append(
            ("decode16", StagedNonDmaGenerationForward(gen_decode, name="decode16", policy=pol_tp3))
        )

        # 2. Unpacked prefill128
        dec_pf128 = _build_ds41_40layer_standard_decoder(
            mode="prefill",
            tokens=128,
            rows=1,
            hidden=128,
            policy=pol_tp3,
        )
        dec_pf128.weights.shard = TensorParallelShard(rank, 3)
        _apply_rotated_head_dependent_attrs(dec_pf128, rank=rank)
        gen_pf128 = _FakePreparedGeneration(dec_pf128, _FakeBatch(tokens=128, rows=1))
        named_forwards.append(
            ("prefill128", StagedNonDmaGenerationForward(gen_pf128, name="prefill128", policy=pol_tp3))
        )

        # 3. Packed non-DMA prefill256 + shared suffix128
        dec_pf256 = _build_ds41_40layer_standard_decoder(
            mode="prefill",
            tokens=256,
            rows=1,
            packing_window=128,
            hidden=128,
            policy=pol_tp3,
        )
        dec_pf256.weights.shard = TensorParallelShard(rank, 3)
        _apply_rotated_head_dependent_attrs(dec_pf256, rank=rank)
        gen_pf256 = _FakePreparedGeneration(dec_pf256, _FakeBatch(tokens=256, rows=1))
        named_forwards.append(
            ("prefill256", StagedNonDmaGenerationForward(gen_pf256, name="prefill256", policy=pol_tp3))
        )

        # 4. Parallel draft speculative1x1 with full-layer megakernel (oa=3072 vs oa=2048!)
        owner = _make_fake_spec_owner(max_batch=16, hidden=64)
        target_1x1 = _FakePackedTarget(
            owner, 1, 2, 2, use_cute_megakernel=True, cute_full_layer=True, generate_proposals=True
        )
        target_1x1.decoder.weights.shard = TensorParallelShard(rank, 3)
        _apply_rotated_head_dependent_attrs(target_1x1.decoder, rank=rank)
        named_forwards.append(
            (
                "speculative1x1",
                StagedParallelDraftForward(target_1x1, name="speculative1x1", policy=pol_tp3),
            )
        )

        # 5. Packed speculative4x6 with 3-layer rotated draft (global layers 40..42) + 40-layer full-layer target
        prop_src = _FakePackedProposalSource(owner, 4, 6, draft_uses_cute=True)
        draft_layers = []
        for d_idx in range(3):
            dg0, dg1 = rotated_attention_group_range(8, rank, 3, 40 + d_idx)
            d_heads = (dg1 - dg0) * 8
            d_mega = _FakeCuteMegakernel(9100 + d_idx, tokens=4, full_layer=True)
            d_mega.oa = d_heads * 128
            draft_layers.append(
                SimpleNamespace(
                    cute_megakernel=d_mega,
                    attention=SimpleNamespace(query_shape=(4, d_heads, 512)),
                )
            )
        prop_src.draft = SimpleNamespace(layers=tuple(draft_layers))
        target_4x6 = _FakePackedTarget(
            owner, 4, 6, 16, use_cute_megakernel=True, cute_full_layer=True, generate_proposals=False
        )
        target_4x6.decoder.weights.shard = TensorParallelShard(rank, 3)
        _apply_rotated_head_dependent_attrs(target_4x6.decoder, rank=rank)
        packed_round = _FakePackedRound(prop_src, target_4x6)
        named_forwards.append(
            (
                "packed-speculative4x6-drafts5-tokens16",
                StagedPackedSpeculativeForward(
                    packed_round, name="packed-speculative4x6-drafts5-tokens16", policy=pol_tp3
                ),
            )
        )

        # 6. Row-sharded DMA prefill768 (encoder-only) & terminal_prefill768 (+ shared suffix128)
        for fwd_name, enc_only in (("prefill768", True), ("terminal_prefill768", False)):
            dec_rs = _build_ds41_row_shard_decoder(
                tokens=768,
                encoder_only=enc_only,
                with_suffix128=(not enc_only),
                hidden=128,
                policy=pol_tp3,
            )
            dec_rs.weights.shard = TensorParallelShard(rank, 3)
            dec_rs.weight_gather.rank = rank
            dec_rs.weight_gather.has_rotated_groups = True
            dec_rs.weight_gather.layer_rank_groups = lambda idx: rotated_attention_rank_groups(8, 3, idx)
            dec_rs.weight_gather.layer_local_groups = (
                lambda idx, r=rank: rotated_attention_rank_groups(8, 3, idx)[r]
            )
            for i, slot in enumerate(dec_rs.weight_gather._layer_slots):
                slot.rank_groups = rotated_attention_rank_groups(8, 3, i)
            if not enc_only:
                _apply_rotated_head_dependent_attrs(dec_rs, rank=rank, start_idx=20)
            gen_rs = _FakePreparedGeneration(dec_rs, _FakeBatch(tokens=768, rows=1))
            named_forwards.append(
                (fwd_name, StagedRowShardPrefillForward(gen_rs, name=fwd_name, policy=pol_tp3))
            )

        catalogs[rank] = _collect_aot_local_catalog(
            named_forwards, rank=rank, bucket_head_sigs=bucket_head_sigs
        )

    # Exact ignition/preparation/aot.py:2077 check: chosen.keys() == selections[0].keys() for all ranks!
    for rank in (1, 2):
        only_r0 = sorted(repr(k) for k in (catalogs[0].keys() - catalogs[rank].keys()))
        only_rr = sorted(repr(k) for k in (catalogs[rank].keys() - catalogs[0].keys()))
        assert catalogs[rank].keys() == catalogs[0].keys(), (
            f"rank {rank} catalog key mismatch vs rank 0!\n"
            f"  only in rank 0 ({len(only_r0)}): {only_r0[:5]}\n"
            f"  only in rank {rank} ({len(only_rr)}): {only_rr[:5]}"
        )

    # Every (item_key, variant) bucket across all 3 ranks must contain ONE unique _layer_rotated_head_sig!
    assert bucket_head_sigs, "expected rotated layer buckets to be recorded"
    for (ikey, var), sigs in bucket_head_sigs.items():
        assert len(sigs) == 1, (
            f"bucket ({ikey!r}, {var!r}) mixed distinct rotated head signatures: {sigs}"
        )


def test_non_rotated_sigs_preserve_oa_and_mla_flags():
    """With exclude_head_dependent=False (non-rotated TP4/TP3), oa and MLA flags remain in structural sigs."""
    from hyperflare_recipes.recipes.deepseek41.staged import (
        _attention_sig,
        _cute_megakernel_sig,
    )

    mega_2048 = SimpleNamespace(
        cute_megakernel=SimpleNamespace(oa=2048),
        cute_megakernel_full_layer=True,
    )
    mega_3072 = SimpleNamespace(
        cute_megakernel=SimpleNamespace(oa=3072),
        cute_megakernel_full_layer=True,
    )
    assert _cute_megakernel_sig(mega_2048, exclude_head_dependent=False) != _cute_megakernel_sig(
        mega_3072, exclude_head_dependent=False
    )
    assert _cute_megakernel_sig(mega_2048, exclude_head_dependent=True) == _cute_megakernel_sig(
        mega_3072, exclude_head_dependent=True
    )

    attn_a = SimpleNamespace(
        mla_fused_q_rope=True,
        mla_fuses_mxfp8_wo=False,
        split_swa_h24=False,
        concurrent_query=None,
        supports_split_wo_wait=lambda: False,
        output_projection=SimpleNamespace(scratch=None),
    )
    attn_b = SimpleNamespace(
        mla_fused_q_rope=False,
        mla_fuses_mxfp8_wo=True,
        split_swa_h24=True,
        concurrent_query=object(),
        supports_split_wo_wait=lambda: True,
        output_projection=SimpleNamespace(scratch=object()),
    )
    assert _attention_sig(attn_a, exclude_head_dependent=False) != _attention_sig(
        attn_b, exclude_head_dependent=False
    )
    assert _attention_sig(attn_a, exclude_head_dependent=True) == _attention_sig(
        attn_b, exclude_head_dependent=True
    )


def test_multilayer_and_whole_graph_fallback_variants_distinct_across_ranks():
    """Every multi-layer compiled unit or whole-graph fallback touching rotated layers MUST get distinct variants per rank.

    Regression test for:
      - ``terminal_prefill18432`` / ``prefill18432`` whole-graph fallbacks (``compiled_stages() is None``)
        where ``PreparedGeneration.compilation_variant == 'sample'/'record'`` previously bypassed
        ``bootstrap.py``'s ``== 'shared'`` check, causing cross-rank ``BindingMismatch`` on
        ``layers[20].attention.attention.sink`` (expected 24, actual 16).
      - ``speculative1x1`` ``_ParallelDraftStemStage`` running rotated 3-layer draft + target L0, where
        Ranks 0 and 1 share target L0=24h but have distinct draft head tuples ``(16,24,24)`` vs ``(24,16,24)``.
      - ``terminal_prefill12288`` monolithic encoder stage (``tokens > staged_row_shard_max_tokens``).
    """
    from dataclasses import replace

    from hyperflare_recipes.recipes.deepseek41.staged import (
        StagedPackedSpeculativeForward,
        StagedParallelDraftForward,
    )
    from tests.recipes.test_deepseek41_staged import (
        _FakeBatch,
        _FakeCuteMegakernel,
        _FakePackedProposalSource,
        _FakePackedRound,
        _FakePackedTarget,
        _FakePreparedGeneration,
        _build_ds41_40layer_standard_decoder,
        _build_ds41_row_shard_decoder,
        _make_fake_spec_owner,
    )

    pol_tp3 = DeepSeek41TP3Policy.resolve(world_size=3)
    assert pol_tp3.memory.rotate_attention_groups is True
    pol_tp3_rs6k = replace(
        pol_tp3, prefill=replace(pol_tp3.prefill, staged_row_shard_max_tokens=6144)
    )
    term18k_variants = []
    pf18k_variants = []
    term12k_mono_keys = []
    term12k_mono_variants = []
    spec1x1_stem_keys = []
    spec1x1_stem_variants = []
    prop4x6_keys = []
    prop4x6_variants = []
    unstaged_decode_variants = []

    pol_unstaged = replace(pol_tp3, prefill=replace(pol_tp3.prefill, staged_compile=False))

    def _make_rotated_draft(rank: int, batch: int):
        draft_layers = []
        for d_idx in range(3):
            dg0, dg1 = rotated_attention_group_range(8, rank, 3, 40 + d_idx)
            d_heads = (dg1 - dg0) * 8
            d_mega = _FakeCuteMegakernel(9200 + d_idx, tokens=batch, full_layer=True)
            d_mega.oa = d_heads * 128
            draft_layers.append(
                SimpleNamespace(
                    cute_megakernel=d_mega,
                    cute_megakernel_full_layer=True,
                    attention=SimpleNamespace(
                        query_shape=(batch, d_heads, 512),
                        mla_fused_q_rope=(d_heads == 24),
                        mla_fuses_mxfp8_wo=(d_heads == 16),
                    ),
                )
            )
        return SimpleNamespace(layers=tuple(draft_layers))

    for rank in range(3):
        # 1a. terminal_prefill18432 (is_asym_row_shard=False, gen.compilation_variant='sample')
        dec_t18 = _build_ds41_row_shard_decoder(
            tokens=768, encoder_only=False, with_suffix128=True, hidden=64, policy=pol_tp3
        )
        dec_t18.weights.shard = TensorParallelShard(rank, 3)
        dec_t18.is_asym_row_shard = False
        dec_t18.weight_gather.rank = rank
        dec_t18.weight_gather.has_rotated_groups = True
        _apply_rotated_head_dependent_attrs(dec_t18, rank=rank, start_idx=20)
        batch_t18 = _FakeBatch(tokens=768, rows=1)
        gen_t18 = _FakePreparedGeneration(dec_t18, batch_t18, sample=True)
        assert gen_t18.compilation_variant == "sample"
        staged_t18 = StagedRowShardPrefillForward(gen_t18, name="terminal_prefill18432", policy=pol_tp3)
        staged_t18._meta_layout = replace(staged_t18._meta_layout, tokens=18432)
        assert staged_t18.compiled_stages() is None
        term18k_variants.append(staged_t18.compilation_variant)
        # Inner forward variant remains untouched for any staged consumer
        assert gen_t18.compilation_variant == "sample"

        # 1b. prefill18432 (encoder_only=True, is_asym_row_shard=False, gen.compilation_variant='record')
        dec_p18 = _build_ds41_row_shard_decoder(
            tokens=768, encoder_only=True, with_suffix128=False, hidden=64, policy=pol_tp3
        )
        dec_p18.weights.shard = TensorParallelShard(rank, 3)
        dec_p18.is_asym_row_shard = False
        dec_p18.weight_gather.rank = rank
        dec_p18.weight_gather.has_rotated_groups = True
        gen_p18 = _FakePreparedGeneration(dec_p18, _FakeBatch(tokens=768, rows=1), sample=False, with_context=False)
        assert gen_p18.compilation_variant == "record"
        staged_p18 = StagedRowShardPrefillForward(gen_p18, name="prefill18432", policy=pol_tp3)
        staged_p18._meta_layout = replace(staged_p18._meta_layout, tokens=18432)
        assert staged_p18.compiled_stages() is None
        pf18k_variants.append(staged_p18.compilation_variant)

        # 2. terminal_prefill12288 (monolithic encoder + staged suffix128 when staged_row_shard_max_tokens=6144)
        dec_t12 = _build_ds41_row_shard_decoder(
            tokens=768, encoder_only=False, with_suffix128=True, hidden=64, policy=pol_tp3_rs6k
        )
        dec_t12.weights.shard = TensorParallelShard(rank, 3)
        dec_t12.is_asym_row_shard = False
        dec_t12.weight_gather.rank = rank
        dec_t12.weight_gather.has_rotated_groups = True
        dec_t12.weight_gather.layer_rank_groups = lambda idx: rotated_attention_rank_groups(8, 3, idx)
        dec_t12.weight_gather.layer_local_groups = (
            lambda idx, r=rank: rotated_attention_rank_groups(8, 3, idx)[r]
        )
        _apply_rotated_head_dependent_attrs(dec_t12, rank=rank, start_idx=20)
        gen_t12 = _FakePreparedGeneration(dec_t12, _FakeBatch(tokens=768, rows=1), sample=True)
        staged_t12 = StagedRowShardPrefillForward(gen_t12, name="terminal_prefill12288", policy=pol_tp3_rs6k)
        staged_t12._meta_layout = replace(staged_t12._meta_layout, tokens=12288)
        t12_stages = staged_t12.compiled_stages()
        assert t12_stages is not None
        term12k_mono_keys.append(t12_stages[0].item_key)
        term12k_mono_variants.append(t12_stages[0].variant)

        # 3. speculative1x1 (_ParallelDraftStemStage runs BOTH rotated 3-layer draft AND target L0!)
        owner = _make_fake_spec_owner(max_batch=8, hidden=64)
        tgt_1x1 = _FakePackedTarget(
            owner, 1, 2, 2, use_cute_megakernel=True, cute_full_layer=True, generate_proposals=True
        )
        tgt_1x1.draft = _make_rotated_draft(rank, batch=1)
        tgt_1x1.decoder.weights.shard = TensorParallelShard(rank, 3)
        _apply_rotated_head_dependent_attrs(tgt_1x1.decoder, rank=rank)
        st_1x1 = StagedParallelDraftForward(tgt_1x1, name="speculative1x1", policy=pol_tp3).compiled_stages()
        assert st_1x1 is not None
        spec1x1_stem_keys.append(st_1x1[0].item_key)
        spec1x1_stem_variants.append(st_1x1[0].variant)

        # 4. packed-speculative4x6 (_PackedProposalStage runs rotated 3-layer draft)
        prop_src = _FakePackedProposalSource(owner, 4, 6, draft_uses_cute=True)
        prop_src.draft = _make_rotated_draft(rank, batch=4)
        tgt_4x6 = _FakePackedTarget(
            owner, 4, 6, 16, use_cute_megakernel=True, cute_full_layer=True, generate_proposals=False
        )
        tgt_4x6.decoder.weights.shard = TensorParallelShard(rank, 3)
        _apply_rotated_head_dependent_attrs(tgt_4x6.decoder, rank=rank)
        st_4x6 = StagedPackedSpeculativeForward(
            _FakePackedRound(prop_src, tgt_4x6), name="packed-speculative4x6", policy=pol_tp3
        ).compiled_stages()
        assert st_4x6 is not None
        prop4x6_keys.append(st_4x6[0].item_key)
        prop4x6_variants.append(st_4x6[0].variant)

        # 5. StagedNonDmaGenerationForward whole-graph fallback (staged_compile=False)
        dec_d16 = _build_ds41_40layer_standard_decoder(
            mode="decode", tokens=16, rows=16, hidden=64, policy=pol_unstaged
        )
        dec_d16.weights.shard = TensorParallelShard(rank, 3)
        _apply_rotated_head_dependent_attrs(dec_d16, rank=rank)
        gen_d16 = _FakePreparedGeneration(dec_d16, _FakeBatch(tokens=16, rows=16), sample=True)
        staged_d16 = StagedNonDmaGenerationForward(gen_d16, name="decode16", policy=pol_unstaged)
        assert staged_d16.compiled_stages() is None
        unstaged_decode_variants.append(staged_d16.compilation_variant)

    # All whole-graph fallbacks MUST have 3 distinct variants across Ranks 0/1/2!
    assert term18k_variants == ["sample_rank0", "sample_rank1", "sample_rank2"]
    assert pf18k_variants == ["record_rank0", "record_rank1", "record_rank2"]
    assert unstaged_decode_variants == ["sample_rank0", "sample_rank1", "sample_rank2"]

    # All multi-layer stages MUST have IDENTICAL item_keys across ranks AND 3 DISTINCT variants!
    assert term12k_mono_keys[0] == term12k_mono_keys[1] == term12k_mono_keys[2]
    assert len(set(term12k_mono_variants)) == 3, f"expected 3 distinct mono variants, got {term12k_mono_variants}"

    assert spec1x1_stem_keys[0] == spec1x1_stem_keys[1] == spec1x1_stem_keys[2]
    assert len(set(spec1x1_stem_variants)) == 3, (
        f"speculative1x1 stem must distinguish all 3 ranks (R0 & R1 share L0=24h but differ in draft!): "
        f"{spec1x1_stem_variants}"
    )

    assert prop4x6_keys[0] == prop4x6_keys[1] == prop4x6_keys[2]
    assert len(set(prop4x6_variants)) == 3, f"expected 3 distinct proposal variants, got {prop4x6_variants}"

    # Non-rotated decoder leaves compilation_variant untouched ('sample' across all ranks)
    non_rot_variants = []
    for rank in range(3):
        dec_nr = _build_ds41_40layer_standard_decoder(
            mode="decode", tokens=16, rows=16, hidden=64, policy=pol_unstaged
        )
        dec_nr.weights.shard = TensorParallelShard(rank, 3)
        for layer in dec_nr.layers:
            layer.attention.query_shape = (16, 24, 512)
        gen_nr = _FakePreparedGeneration(dec_nr, _FakeBatch(tokens=16, rows=16), sample=True)
        staged_nr = StagedNonDmaGenerationForward(gen_nr, name="decode16", policy=pol_unstaged)
        assert staged_nr.compiled_stages() is None
        non_rot_variants.append(staged_nr.compilation_variant)
    assert non_rot_variants == ["sample", "sample", "sample"]
