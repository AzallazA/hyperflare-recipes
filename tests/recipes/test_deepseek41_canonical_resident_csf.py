# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit and SM120 CUDA tests for canonical LCM resident MXFP4 CSF weight sharing in DeepSeek V4.1."""

from __future__ import annotations

from dataclasses import replace
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.recipes.deepseek41.recipe import (
    RECIPE,
    DeepSeek41Checkpoint,
    DeepSeek41Parameters,
)


def _gpu(capability=(12, 0), total_bytes=96 << 30, *, integrated=False):
    return SimpleNamespace(
        capability=capability,
        total_bytes=total_bytes,
        integrated=integrated,
    )


def test_weights_preserves_csf_for_canonical_resident_shared_extents():
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.deepseek41 import weights as weights_mod

    for share_slabs, lcm, expected_kept in (
        (False, None, True),   # plain resident -> keep CSF
        (True, 12, True),      # canonical multi-TP resident shared extents -> keep CSF
        (True, None, False),   # single-slab shared extents -> disable CSF
        (True, 1, False),      # lcm=1 non-canonical -> disable CSF
    ):
        recorded: list[object] = []

        class _StubLoader(weights_mod.DeepSeekWeightLoader):
            def load_experts(self, prefixes, interval, *, scale_compression=..., **kwargs):
                recorded.append(scale_compression)
                raise RuntimeError("_stop_after_load_experts")

        loader = object.__new__(_StubLoader)
        loader.config = SimpleNamespace(
            text={
                "n_routed_experts": 4,
                "moe_intermediate_size": 256,
                "hidden_size": 256,
                "o_groups": 8,
                "engram_layer_ids": (),
                "kv_source_layer_ids": (),
                "index_source_layer_ids": (),
            },
            draft=None,
            vision=None,
        )
        loader.shard = TensorParallelShard(0, 4)
        loader.device = torch.device("cpu")
        loader.tiered_packer = None
        loader.share_expert_slabs = share_slabs
        loader.lcm_shards = lcm
        loader.trellismx_source = None
        loader.load_attention_output = lambda *a, **kw: SimpleNamespace()
        loader.load_padded_tensor = lambda *a, **kw: torch.zeros((4,))
        loader.load_linear = lambda *a, **kw: SimpleNamespace()
        loader.load_linear_group = lambda *a, **kw: SimpleNamespace()
        loader.load_tensor = lambda *a, **kw: torch.zeros((4,))
        with pytest.raises(RuntimeError, match="_stop_after_load_experts"):
            loader.load_layer(0)
        assert len(recorded) == 1
        if expected_kept:
            assert recorded[0] is Ellipsis
        else:
            assert recorded[0] is None


def test_bootstrap_w4a8_repack_chunk_experts_tp3_vs_tp4():
    from hyperflare_recipes.recipes.deepseek41 import bootstrap

    assert bootstrap._w4a8_resident_repack_chunk_experts(3) == 2
    assert bootstrap._w4a8_resident_repack_chunk_experts(4) == 16
    assert bootstrap._w4a8_resident_repack_chunk_experts(6) == 16
    # TP=3 chunk_experts=2 reduces temporary repack scratch from 60 MiB to 7.5 MiB (-52.5 MiB/GPU).
    hidden_size = 5120
    w13_bytes_per_expert_tp3 = 2 * 768 * (hidden_size // 2)
    assert 16 * w13_bytes_per_expert_tp3 == 60 << 20
    assert 2 * w13_bytes_per_expert_tp3 == (15 << 19)


def test_unified_export_entries_canonical_resident_mxfp4_and_guards(tmp_path: Path, monkeypatch):
    from ignition.cli import preparation as cli_prep
    from ignition.errors import UsageError
    from ignition.parameters import ParameterContext

    params = RECIPE.parameters
    ckpt = RECIPE.checkpoints[0]
    kcache = tmp_path / "kcache"
    staging = tmp_path / ".unified-export-test123" / "shared"

    # Planning must NEVER invoke live NVML Host.discover().
    def _forbid_discover(cls):
        raise AssertionError("unified_export_entries must not call Host.discover()")

    monkeypatch.setattr(cli_prep.Host, "discover", classmethod(_forbid_discover))

    # 1. Multi-TP resident MXFP4 (TP=3 and TP=4 with LCM=12) share one canonical extents dir
    #    without leaking the auto-staged --offload-extents-dir into reproduction_args/status_parts.
    for world in (3, 4):
        ctx = ParameterContext(
            recipe=RECIPE,
            checkpoint=ckpt,
            world_size=world,
            lcm_shards=12,
            gpus=tuple(_gpu((12, 0)) for _ in range(world)),
            command="export",
        )
        entries = params.unified_export_entries(ctx, kernel_cache=kcache, staging_dir=staging)
        assert entries is not None and len(entries) == 1
        entry = entries[0]
        assert entry.label == f"tp{world}"
        assert entry.parameters.tiered_moe_offload.extents_dir == str(staging / "tiered-moe-extents")
        assert entry.parameters.tiered_moe_offload.uses_shared_extents is True
        assert entry.parameters.tiered_moe_offload.auto_extents_dir is True
        assert entry.parameters.tiered_moe_offload.enabled is False
        assert entry.strip_flags == ("--offload-extents-dir",)
        assert entry.extra_args == ("--offload-extents-dir", str(staging / "tiered-moe-extents"))
        assert entry.optional_on_capacity_error is False
        # Ephemeral auto-staged extents_dir must NOT leak into reproduction_args or status_parts.
        assert "--offload-extents-dir" not in entry.parameters.reproduction_args(ctx)
        assert "shared slab extents" not in entry.parameters.status_parts(ctx)
        # Child subprocess parsing the ephemeral .unified-export-.../shared/tiered-moe-extents path
        # must also keep uses_shared_extents=True without leaking into reproduction_args/status_parts.
        child_parsed = replace(
            params,
            tiered_moe_offload=replace(
                params.tiered_moe_offload,
                extents_dir=str(staging / "tiered-moe-extents"),
            ),
        )
        assert child_parsed.tiered_moe_offload.uses_shared_extents is True
        assert "--offload-extents-dir" not in child_parsed.reproduction_args(ctx)
        assert "shared slab extents" not in child_parsed.status_parts(ctx)
        # Must not silently mutate unrelated user parameters.
        assert entry.parameters.max_concurrency == params.max_concurrency
        assert entry.parameters.prefill_chunk == params.prefill_chunk

    # 2. Explicit --offload-extents-dir is preserved verbatim in extra_args, reproduction_args, and status_parts.
    explicit_dir = str(tmp_path / "custom-extents")
    explicit_params = replace(
        params,
        tiered_moe_offload=replace(params.tiered_moe_offload, extents_dir=explicit_dir),
    )
    ctx_explicit = ParameterContext(
        recipe=RECIPE,
        checkpoint=ckpt,
        world_size=3,
        lcm_shards=12,
        gpus=tuple(_gpu((12, 1)) for _ in range(3)),
        command="export",
    )
    entries_explicit = explicit_params.unified_export_entries(
        ctx_explicit, kernel_cache=kcache, staging_dir=staging,
    )
    assert entries_explicit is not None and len(entries_explicit) == 1
    assert entries_explicit[0].extra_args == ("--offload-extents-dir", explicit_dir)
    assert entries_explicit[0].parameters.tiered_moe_offload.auto_extents_dir is False
    assert entries_explicit[0].parameters.tiered_moe_offload.reproduction_args(ctx_explicit) == [
        "--offload-extents-dir",
        explicit_dir,
    ]
    assert entries_explicit[0].parameters.tiered_moe_offload.status_parts(ctx_explicit) == [
        "shared slab extents",
    ]
    # Explicit user --offload-extents-dir still fails closed on SM103 during validate().
    with pytest.raises(UsageError, match="SM120/SM121"):
        explicit_params.validate(
            ParameterContext(
                recipe=RECIPE,
                checkpoint=ckpt,
                world_size=4,
                lcm_shards=12,
                gpus=tuple(_gpu((10, 3)) for _ in range(4)),
                command="export",
            )
        )

    # 3. Divisible multi-TP chains (e.g. --tp 3,6 with lcm_shards=6) share one extents dir
    #    even on the widest deployment where lcm_shards == world_size; single-TP (None or 1) returns None.
    for world in (3, 6):
        ctx_36 = ParameterContext(
            recipe=RECIPE,
            checkpoint=ckpt,
            world_size=world,
            lcm_shards=6,
            gpus=tuple(_gpu((12, 0)) for _ in range(world)),
            command="export",
        )
        entries_36 = params.unified_export_entries(ctx_36, kernel_cache=kcache, staging_dir=staging)
        assert entries_36 is not None and len(entries_36) == 1
        assert entries_36[0].extra_args == ("--offload-extents-dir", str(staging / "tiered-moe-extents"))

    for lcm in (None, 1):
        ctx_single = ParameterContext(
            recipe=RECIPE,
            checkpoint=ckpt,
            world_size=4,
            lcm_shards=lcm,
            gpus=tuple(_gpu((12, 0)) for _ in range(4)),
            command="export",
        )
        assert params.unified_export_entries(ctx_single, kernel_cache=kcache, staging_dir=staging) is None

    # 4. Non-SM120/SM121 (e.g. SM103) returns None when context.gpus is provided.
    ctx_sm103 = ParameterContext(
        recipe=RECIPE,
        checkpoint=ckpt,
        world_size=4,
        lcm_shards=12,
        gpus=tuple(_gpu((10, 3)) for _ in range(4)),
        command="export",
    )
    assert params.unified_export_entries(ctx_sm103, kernel_cache=kcache, staging_dir=staging) is None

    # 5. TrellisMX sidecar checkpoints bypass MXFP4 canonical extent injection.
    tmx_ckpt = DeepSeek41Checkpoint(
        alias=ckpt.alias,
        repository=ckpt.repository,
        revision=ckpt.revision,
        architecture=ckpt.architecture,
        stored_bytes=ckpt.stored_bytes,
        device_bytes=ckpt.device_bytes,
        draft_bytes=ckpt.draft_bytes,
        scale_compressed_device_bytes=ckpt.scale_compressed_device_bytes,
        trellismx_sidecar_bytes=123_456,
    )
    ctx_tmx = ParameterContext(
        recipe=RECIPE,
        checkpoint=tmx_ckpt,
        world_size=3,
        lcm_shards=12,
        gpus=tuple(_gpu((12, 0)) for _ in range(3)),
        command="export",
    )
    assert params.unified_export_entries(ctx_tmx, kernel_cache=kcache, staging_dir=staging) is None

    # 6. Empty context.gpus (as passed by ignition's unified export loop) never calls Host.discover(),
    #    returns an auto-staged entry that validates cleanly on both SM120 and SM103 without leaking
    #    reproduction_args or distorting SM103 weight planning.
    ctx_empty = ParameterContext(
        recipe=RECIPE,
        checkpoint=ckpt,
        world_size=4,
        lcm_shards=12,
        gpus=(),
        command="export",
    )
    entries_empty = params.unified_export_entries(ctx_empty, kernel_cache=kcache, staging_dir=staging)
    assert entries_empty is not None and len(entries_empty) == 1
    auto_params = entries_empty[0].parameters
    assert auto_params.tiered_moe_offload.auto_extents_dir is True
    assert "--offload-extents-dir" not in auto_params.reproduction_args(ctx_empty)
    assert "shared slab extents" not in auto_params.status_parts(ctx_empty)
    auto_params.validate(ctx_sm103)
    auto_params.validate(replace(ctx_empty, gpus=tuple(_gpu((12, 0)) for _ in range(4))))
    base_tp4 = RECIPE.base_weights_bytes(ckpt, 4, auto_params.speculation)
    assert auto_params.adjust_weights_bytes(base_tp4, ctx_sm103) == params.adjust_weights_bytes(base_tp4, ctx_sm103)

    # 7. --enable-offload unified_export_variants() also suppresses auto-staged extents_dir in reproduction_args/status_parts.
    offload_params = replace(
        params,
        tiered_moe_offload=replace(params.tiered_moe_offload, enabled=True),
    )
    ctx_off = ParameterContext(
        recipe=RECIPE,
        checkpoint=ckpt,
        world_size=4,
        lcm_shards=4,
        gpus=tuple(_gpu((12, 0)) for _ in range(4)),
        command="export",
    )
    off_entries = offload_params.unified_export_entries(ctx_off, kernel_cache=kcache, staging_dir=staging)
    assert off_entries is not None and len(off_entries) == 2
    for off_entry in off_entries:
        assert off_entry.parameters.tiered_moe_offload.auto_extents_dir is True
        assert "--offload-extents-dir" not in off_entry.parameters.reproduction_args(ctx_off)
    assert "shared slab extents" not in off_entries[0].parameters.status_parts(ctx_off)


def test_adjust_weights_bytes_preserves_csf_for_canonical_resident_shared_extents(tmp_path: Path):
    from ignition.parameters import ParameterContext

    ckpt = RECIPE.checkpoints[0]
    shared_params = replace(
        RECIPE.parameters,
        tiered_moe_offload=replace(
            RECIPE.parameters.tiered_moe_offload,
            extents_dir=str(tmp_path / "extents"),
        ),
    )
    assert isinstance(shared_params, DeepSeek41Parameters)

    base_weights_tp4 = RECIPE.base_weights_bytes(ckpt, 4, shared_params.speculation)
    plain_csf_ctx = ParameterContext(
        recipe=RECIPE,
        checkpoint=ckpt,
        world_size=4,
        gpus=tuple(_gpu((12, 0)) for _ in range(4)),
    )
    expected_csf_tp4 = RECIPE.parameters.adjust_weights_bytes(base_weights_tp4, plain_csf_ctx)
    assert expected_csf_tp4 < base_weights_tp4

    # Canonical multi-TP resident shared-extents preserves CSF scale savings.
    ctx_lcm12 = ParameterContext(
        recipe=RECIPE,
        checkpoint=ckpt,
        world_size=4,
        lcm_shards=12,
        gpus=tuple(_gpu((12, 0)) for _ in range(4)),
    )
    assert shared_params._uses_canonical_resident_csf(ctx_lcm12) is True
    assert shared_params.adjust_weights_bytes(base_weights_tp4, ctx_lcm12) == expected_csf_tp4
    # Canonical resident CSF TP=4 keeps full base planning headroom (no non-CSF shared-slab discount).
    from ignition import planning

    base_headroom = 2 * planning.HEADROOM_BYTES
    assert shared_params.adjust_headroom_bytes(base_headroom, ctx_lcm12) == base_headroom

    # Single-slab shared-extents (lcm_shards=None or 1) still resets to uncompressed base bytes
    # and applies the non-CSF 96 GiB SM120 TP=4 base headroom subtraction.
    for lcm in (None, 1):
        ctx_non_canonical = ParameterContext(
            recipe=RECIPE,
            checkpoint=ckpt,
            world_size=4,
            lcm_shards=lcm,
            gpus=tuple(_gpu((12, 0)) for _ in range(4)),
        )
        assert shared_params._uses_canonical_resident_csf(ctx_non_canonical) is False
        assert shared_params.adjust_weights_bytes(base_weights_tp4, ctx_non_canonical) == base_weights_tp4
        assert (
            shared_params.adjust_headroom_bytes(base_headroom, ctx_non_canonical)
            == base_headroom - planning.HEADROOM_BYTES
        )


def test_bind_weights_falls_back_cleanly_for_preencoded_w31_mxfp4_csf(tmp_path: Path):
    """Pre-encoded mxfp4_csf checkpoints (w13_layout='w31') must fall back to unshared resident weights across all layers."""
    from b12x.moe import fused_moe
    from hyperflare_recipes.components.tiered_moe.runtime import TieredMoeAttachment
    from hyperflare_recipes.parameters import TieredMoeOffloadParameters

    params = TieredMoeOffloadParameters(enabled=False, extents_dir=str(tmp_path / "extents"))
    attachment = TieredMoeAttachment.configure(
        params,
        model_tag="deepseek41",
        num_layers=2,
        num_experts=4,
        hidden_size=256,
        intermediate_size=128,
        top_k=2,
        kernel_cache=tmp_path / "kcache",
        checkpoint_key="sha256:" + "d" * 64,
        rank=0,
        world_size=4,
        lcm_shards=12,
    )
    assert attachment.shares_resident_slabs is True
    assert attachment.slab_packer is not None
    assert attachment.slab_packer.lcm_shards == 12

    def _make_mxfp4_csf_layer(w13_layout: str):
        experts = object.__new__(fused_moe.PreparedExperts)
        object.__setattr__(
            experts,
            "_impl",
            SimpleNamespace(
                plan=SimpleNamespace(quant_mode="w4a8_mx", source_format="fp4_e8m0_k32", w13_layout=w13_layout),
                representation=SimpleNamespace(
                    quant_mode="w4a8_mx",
                    value=SimpleNamespace(
                        source_format="fp4_e8m0_k32",
                        w13_rp=torch.zeros((4, 256, 128), dtype=torch.uint8),
                        w2_rp=torch.zeros((4, 256, 64), dtype=torch.uint8),
                    ),
                ),
                nvfp4_csf=SimpleNamespace(first="csf_w1", second="csf_w2"),
            ),
        )
        return experts

    # Layer 0 is w13 while layer 1 is pre-encoded w31: bind_weights must inspect ALL layers, not just resident[0].
    fake_weights = SimpleNamespace(
        layers=(
            SimpleNamespace(experts=SimpleNamespace(experts=_make_mxfp4_csf_layer("w13"))),
            SimpleNamespace(experts=SimpleNamespace(experts=_make_mxfp4_csf_layer("w31"))),
        )
    )

    result = attachment.bind_weights(fake_weights, device=torch.device("cpu"), core_storage=None)
    assert result is None
    assert attachment.slab_packer is None
    assert attachment.shares_resident_slabs is False
    assert attachment.uses_canonical_w4a8_atoms is False
    assert attachment.zero_ranges() == ()


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires FLARE_RUN_CUDA_TESTS=1 and SM120 CUDA device",
)
def test_cuda_lcm12_canonical_csf_resident_repack_bit_exact_tp3_and_tp4(tmp_path: Path):
    """End-to-end REAL b12x MXFP4 CSF -> LCM=12 canonical atoms -> strided load -> CUDAGraph repack bit-exact."""
    from b12x.moe import fused_moe as moe
    from hyperflare_recipes.components.tiered_moe.packer import TieredExpertExtentPacker, TieredMoeConfig
    from hyperflare_recipes.recipes.deepseek41.bootstrap import _capture_w4a8_resident_repack

    def _apply_strided_to_gpu(specs, target_buffers):
        for spec in specs:
            seg_bytes = Path(spec.source_path).read_bytes()
            for field in spec.fields:
                matched = next(
                    (
                        (base, buf)
                        for base, (buf, nbytes) in target_buffers.items()
                        if base <= field.address < base + nbytes
                    ),
                    None,
                )
                assert matched is not None
                base_addr, buf = matched
                flat_cpu = buf.detach().cpu().view(torch.uint8).reshape(-1).clone()
                rel_dst_base = field.address - base_addr
                inner_count = int(getattr(field, "inner_count", 1))
                inner_src_stride = int(getattr(field, "inner_source_stride", 0))
                inner_dst_stride = int(getattr(field, "inner_destination_stride", 0))
                for r in range(spec.record_count):
                    rec_src = spec.source_offset + r * spec.record_stride + field.source_offset
                    rec_dst = rel_dst_base + r * field.destination_stride
                    for i in range(inner_count):
                        src_off = rec_src + i * inner_src_stride
                        dst_off = rec_dst + i * inner_dst_stride
                        chunk = seg_bytes[src_off : src_off + field.nbytes]
                        assert len(chunk) == field.nbytes
                        flat_cpu[dst_off : dst_off + field.nbytes] = torch.frombuffer(
                            bytearray(chunk), dtype=torch.uint8,
                        )
                buf.view(torch.uint8).reshape(-1).copy_(flat_cpu.to(buf.device))

    device = torch.device("cuda", 0)
    H = 5120
    I_full = 2304  # Exact DS41 geometry: LCM=12 -> I_atom=192; TP=4 -> 576 (n64), TP=3 -> 768 (rp).
    M = 12
    E = 5  # Exercises full chunk_experts=2 chunks + 1-expert tail on TP=3.
    gen = torch.Generator().manual_seed(410034)
    w3_full = torch.randint(0, 256, (E, I_full, H // 2), generator=gen, dtype=torch.uint8)
    w1_full = torch.randint(0, 256, (E, I_full, H // 2), generator=gen, dtype=torch.uint8)
    w2_full = torch.randint(0, 256, (E, H, I_full // 2), generator=gen, dtype=torch.uint8)
    w3_sf_full = torch.randint(120, 122, (E, I_full, H // 32), generator=gen, dtype=torch.uint8)
    w1_sf_full = torch.randint(120, 122, (E, I_full, H // 32), generator=gen, dtype=torch.uint8)
    w2_sf_full = torch.randint(120, 122, (E, H, I_full // 32), generator=gen, dtype=torch.uint8)
    ones = torch.ones(E, dtype=torch.float32, device=device)

    extents_dir = tmp_path / "cuda_lcm12_csf"
    ckpt_key = "sha256:" + "c" * 64
    kcache = tmp_path / "kernels"

    def _prepare_real_b12x_csf(rank: int, world: int):
        I_local = I_full // world
        row0, row1 = rank * I_local, (rank + 1) * I_local
        col0, col1 = rank * (I_local // 2), (rank + 1) * (I_local // 2)
        scol0, scol1 = rank * (I_local // 32), (rank + 1) * (I_local // 32)
        w13_log = torch.cat((w3_full[:, row0:row1, :], w1_full[:, row0:row1, :]), dim=1).contiguous().to(device)
        w2_log = w2_full[:, :, col0:col1].contiguous().to(device)
        w13_sf = torch.cat((w3_sf_full[:, row0:row1, :], w1_sf_full[:, row0:row1, :]), dim=1).contiguous().to(device)
        w2_sf = w2_sf_full[:, :, scol0:scol1].contiguous().to(device)
        plan = moe.plan_weights(
            source=moe.PackedSource(format="fp4_e8m0_k32", w13_layout="w13"),
            activation=moe.ActivationSpec(mode="a8", nonlinearity="silu", io_dtype=torch.bfloat16),
            geometry=moe.MoEGeometry(num_experts=E, hidden_size=H, intermediate_size=I_local),
            constraints=moe.WeightPlanConstraints(scale_compression="csf"),
        )
        packed = moe.PackedWeights(
            w13=w13_log,
            w2=w2_log,
            w13_block_scales=w13_sf,
            w2_block_scales=w2_sf,
            w13_global_scales=ones.clone(),
            w2_global_scales=ones.clone(),
        )
        scale_scratch = (
            torch.empty(w13_sf.numel() * 2, dtype=torch.uint8, device=device),
            torch.empty(w2_sf.numel() * 2, dtype=torch.uint8, device=device),
        )
        return moe.prepare_weights(plan=plan, weights=packed, scale_scratch=scale_scratch)

    # 1. Pack all 12 canonical atoms via TP=4 rank 0..3 (C=3, n64_repack=True, REAL b12x MXFP4 CSF).
    for rank in range(4):
        prepared = _prepare_real_b12x_csf(rank, 4)
        assert prepared._impl.nvfp4_csf is not None
        assert bool(prepared._impl.representation.value.n64_repack) is True
        cfg = TieredMoeConfig(
            num_layers=1, num_experts=E, hidden_size=H, intermediate_size=I_full // 4,
            top_k=6, extents_dir=extents_dir, rank=rank, world_size=4, checkpoint_key=ckpt_key,
        )
        packer = TieredExpertExtentPacker(cfg, lcm_shards=M)
        packer.attach_resident_layer(0, prepared)
        packer.finalize()
        assert packer.layout.csf_resident_scales is True
        assert packer.layout.b_w1s == 0 and packer.layout.b_w2s == 0
        assert not packer.sfb_dir.exists()
        packer.close()

    # 2. Verify BOTH TP=4 (I_local=576, n64_repack=True, chunk_experts=16)
    #    AND TP=3 (I_local=768, n64_repack=False, chunk_experts=2) on rank 0 against real b12x.
    for world, I_local, expect_n64, chunk_experts in (
        (4, 576, True, 16),
        (3, 768, False, 2),
    ):
        prepared = _prepare_real_b12x_csf(0, world)
        impl = prepared._impl
        assert impl.nvfp4_csf is not None
        assert bool(impl.representation.value.n64_repack) is expect_n64
        ref_w1 = impl.w1_fp4.clone()
        ref_w2 = impl.w2_fp4.clone()
        ref_csf_w1 = impl.nvfp4_csf.first.scales.storage.clone()
        ref_csf_w2 = impl.nvfp4_csf.second.scales.storage.clone()

        cfg = TieredMoeConfig(
            num_layers=1, num_experts=E, hidden_size=H, intermediate_size=I_local,
            top_k=6, extents_dir=extents_dir, rank=0, world_size=world, checkpoint_key=ckpt_key,
        )
        packer = TieredExpertExtentPacker(cfg, lcm_shards=M)
        packer.attach_resident_layer(0, prepared)
        assert packer.layout.csf_resident_scales is True
        assert all(packer._atom_reuse[c] is True for c in range(M // world))
        assert not packer.sfb_dir.exists()

        zero_ptrs = {ptr for ptr, _ in packer.resident_zero_ranges()}
        assert zero_ptrs == {int(impl.w1_fp4.data_ptr()), int(impl.w2_fp4.data_ptr())}
        assert int(impl.nvfp4_csf.first.scales.storage.data_ptr()) not in zero_ptrs
        assert int(impl.nvfp4_csf.second.scales.storage.data_ptr()) not in zero_ptrs

        fake_layer = SimpleNamespace(experts=SimpleNamespace(experts=prepared))
        stream = torch.cuda.Stream(device=device)
        pool = torch.cuda.graph_pool_handle()
        tuning_graphs, _bindings, buffers, scratch = _capture_w4a8_resident_repack(
            (fake_layer,),
            hidden_size=H,
            intermediate_size=I_local,
            device=device,
            stream=stream,
            graph_pool=pool,
            core_storage=None,
            serving_graph_names=("decode1",),
            chunk_experts=chunk_experts,
            kernel_cache=kcache,
        )
        try:
            expected_scratch_words = min(chunk_experts, E) * (2 * I_local * (H // 8))
            assert scratch.numel() == expected_scratch_words

            specs = packer.build_strided_initializers(repack_flag=buffers["w4a8_repack_needed"])
            assert not any("sfb" in (s.payload_name or "") for s in specs)
            assert any(s.payload_name == "shared/w4a8-repack-flag" for s in specs)

            impl.w1_fp4.zero_()
            impl.w2_fp4.zero_()
            buffers["w4a8_repack_needed"].zero_()
            buffers["w4a8_repack_ready"].zero_()
            buffers["w4a8_repack_status"].fill_(-1)

            _apply_strided_to_gpu(
                specs,
                {
                    int(impl.w1_fp4.data_ptr()): (impl.w1_fp4, impl.w1_fp4.numel() * impl.w1_fp4.element_size()),
                    int(impl.w2_fp4.data_ptr()): (impl.w2_fp4, impl.w2_fp4.numel() * impl.w2_fp4.element_size()),
                    int(buffers["w4a8_repack_needed"].data_ptr()): (buffers["w4a8_repack_needed"], 4),
                },
            )
            assert int(buffers["w4a8_repack_needed"].item()) == 1
            assert not torch.equal(impl.w1_fp4, ref_w1)
            assert not torch.equal(impl.w2_fp4, ref_w2)

            with torch.cuda.stream(stream):
                tuning_graphs["w4a8_resident_repack"].graph.replay()
            stream.synchronize()

            assert torch.equal(impl.w1_fp4, ref_w1)
            assert torch.equal(impl.w2_fp4, ref_w2)
            assert torch.equal(impl.nvfp4_csf.first.scales.storage, ref_csf_w1)
            assert torch.equal(impl.nvfp4_csf.second.scales.storage, ref_csf_w2)
            assert int(buffers["w4a8_repack_needed"].item()) == 0
            assert int(buffers["w4a8_repack_ready"].item()) == 1
            assert int(buffers["w4a8_repack_status"].item()) == 0

            # Second replay must be an idempotent no-op (repack_needed == 0).
            with torch.cuda.stream(stream):
                tuning_graphs["w4a8_resident_repack"].graph.replay()
            stream.synchronize()
            assert torch.equal(impl.w1_fp4, ref_w1)
            assert torch.equal(impl.w2_fp4, ref_w2)
        finally:
            tuning_graphs["w4a8_resident_repack"].graph.reset()
            packer.close()
