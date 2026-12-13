# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Host-side admission, CLI, and validation tests for persistent MoE decode."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components.persistent_moe import (
    PersistentMoeWorkspace,
    PreparedPersistentMoeLayer,
)
from hyperflare_recipes.components.weights import MLPWeights
from hyperflare_recipes.recipes.deepseek41 import recipe as ds41_recipe
from hyperflare_recipes.recipes.deepseek41.bootstrap import PreparationConfig
from ignition.errors import UsageError
from ignition.parameters import ParameterContext
from ignition.planning import Gpu


def _gpu(capability: tuple[int, int], *, index: int = 0) -> Gpu:
    return Gpu(
        index=index,
        uuid=f"GPU-{index}",
        name="NVIDIA RTX PRO 6000" if capability == (12, 0) else "NVIDIA B300",
        capability=capability,
        total_bytes=96 << 30,
        free_bytes=94 << 30,
        integrated=False,
    )


def _context(
    *,
    capability: tuple[int, int] = (12, 0),
    world_size: int = 4,
    command: str = "export",
) -> ParameterContext:
    gpus = tuple(_gpu(capability, index=i) for i in range(world_size))
    return ParameterContext(
        recipe=ds41_recipe.RECIPE,
        checkpoint=ds41_recipe.RECIPE.checkpoints[0],
        gpus=gpus,
        world_size=world_size,
        command=command,
    )


def test_deepseek41_persistent_moe_decode_defaults_and_type_check():
    params = ds41_recipe.RECIPE.parameters
    assert params.persistent_moe_decode is False
    assert PreparationConfig().persistent_moe_decode is False

    enabled = replace(params, persistent_moe_decode=True)
    cfg = PreparationConfig(parameters=enabled)
    assert cfg.persistent_moe_decode is True

    with pytest.raises(TypeError, match="persistent_moe_decode"):
        replace(params, persistent_moe_decode=1)  # type: ignore[arg-type]


def test_deepseek41_persistent_moe_decode_cli_flags():
    from ignition.cli import parse_args
    from hyperflare_recipes.recipes import recipes

    all_recipes = recipes()
    default_ns = parse_args(["export", "deepseek-v4.1-flash"], recipes=all_recipes)
    assert getattr(default_ns, "persistent_moe_decode", None) is None

    on_ns = parse_args(
        ["export", "deepseek-v4.1-flash", "--persistent-moe-decode"],
        recipes=all_recipes,
    )
    assert on_ns.persistent_moe_decode is True

    off_ns = parse_args(
        ["export", "deepseek-v4.1-flash", "--no-persistent-moe-decode"],
        recipes=all_recipes,
    )
    assert off_ns.persistent_moe_decode is False


def test_deepseek41_persistent_moe_decode_validation(tmp_path):
    params = replace(ds41_recipe.RECIPE.parameters, persistent_moe_decode=True)
    # Valid on SM120 and SM121 resident TP4.
    params.validate(_context(capability=(12, 0), world_size=4))
    params.validate(_context(capability=(12, 1), world_size=4))

    # Rejected on non-SM120/SM121 GPUs (SM90, SM100, SM103).
    for cap in ((9, 0), (10, 0), (10, 3)):
        with pytest.raises(UsageError, match="SM120 or SM121"):
            params.validate(_context(capability=cap, world_size=1))

    # Rejected with steering sidecar.
    sidecar = tmp_path / "steer.safetensors"
    sidecar.write_bytes(b"")
    with pytest.raises(UsageError, match="steering-sidecar"):
        replace(params, steering_sidecar=str(sidecar)).validate(
            _context(capability=(12, 0), world_size=4)
        )

    # Rejected on standalone offload-only export.
    offload_only = replace(
        params,
        tiered_moe_offload=replace(
            params.tiered_moe_offload, enabled=True, offload_only=True
        ),
    )
    with pytest.raises(UsageError, match="enable-offload"):
        offload_only.validate(_context(capability=(12, 0), world_size=2))


def test_preparation_config_rejects_incompatible_persistent_moe_decode(tmp_path):
    from hyperflare_recipes.recipes.deepseek41.bootstrap import SM103Config

    base = replace(ds41_recipe.RECIPE.parameters, persistent_moe_decode=True)
    with pytest.raises(ValueError, match="SM103"):
        PreparationConfig(
            parameters=replace(base, expert_scale_compression=replace(base.expert_scale_compression, encoding=None)),
            devices=(0,),
            kernel_cache=str(tmp_path),
            sm103=SM103Config(placements=()),
        )

    sidecar = tmp_path / "steer.safetensors"
    sidecar.write_bytes(b"")
    with pytest.raises(ValueError, match="steering_sidecar"):
        PreparationConfig(parameters=replace(base, steering_sidecar=str(sidecar)))

    with pytest.raises(ValueError, match="tiered_moe_offload"):
        PreparationConfig(
            parameters=replace(
                base,
                tiered_moe_offload=replace(base.tiered_moe_offload, enabled=True),
            )
        )


def test_deepseek41_unified_offload_strips_persistent_moe_decode_on_offloaded_entries(
    monkeypatch,
):
    from ignition.parameters import RecipeParameters

    params = replace(
        ds41_recipe.RECIPE.parameters,
        persistent_moe_decode=True,
        tiered_moe_offload=replace(
            ds41_recipe.RECIPE.parameters.tiered_moe_offload,
            enabled=True,
            offload_only=False,
        ),
    )
    ctx = _context(capability=(12, 0), world_size=4, command="export")
    # Unified export validation admits --persistent-moe-decode.
    params.validate(ctx)

    from dataclasses import dataclass

    @dataclass(frozen=True)
    class _Entry:
        parameters: ds41_recipe.DeepSeek41Parameters
        strip_flags: tuple[str, ...]

    resident_entry = _Entry(
        parameters=replace(
            params,
            tiered_moe_offload=replace(params.tiered_moe_offload, enabled=False),
        ),
        strip_flags=(),
    )
    offloaded_entry = _Entry(parameters=params, strip_flags=("--existing",))
    monkeypatch.setattr(
        RecipeParameters,
        "unified_export_entries",
        lambda self, context, *, kernel_cache, staging_dir=None: (
            resident_entry,
            offloaded_entry,
        ),
    )

    entries = params.unified_export_entries(ctx, kernel_cache=None)
    assert entries is not None and len(entries) == 2
    assert entries[0].parameters.persistent_moe_decode is True
    assert "--persistent-moe-decode" not in entries[0].strip_flags
    assert entries[1].parameters.persistent_moe_decode is False
    assert "--persistent-moe-decode" in entries[1].strip_flags


def test_prepared_persistent_moe_supports_rejects_cpu_and_invalid_geometry(monkeypatch):
    from hyperflare_recipes.components import persistent_moe as pm

    dummy_shared = MLPWeights(
        gate_up=torch.empty((1152, 5120), dtype=torch.bfloat16),
        down=torch.empty((5120, 576), dtype=torch.bfloat16),
    )

    class _FakeExperts(pm.fused_moe.PreparedExperts):
        def __init__(self, *, num_experts=384, hidden_size=5120, intermediate_size=576, w13_layout="w13"):
            object.__setattr__(self, "_num_experts", num_experts)
            object.__setattr__(self, "_hidden_size", hidden_size)
            object.__setattr__(self, "_intermediate_size", intermediate_size)
            object.__setattr__(self, "_is_offloaded_layer_scales", False)
            object.__setattr__(
                self,
                "plan",
                SimpleNamespace(source=SimpleNamespace(format="fp4_e8m0_k32", w13_layout=w13_layout)),
            )
            object.__setattr__(
                self,
                "_representation",
                SimpleNamespace(
                    value=SimpleNamespace(
                        w13_rp=torch.empty(1, dtype=torch.uint8),
                        w2_rp=torch.empty(1, dtype=torch.uint8),
                        w13_sfb=torch.empty(1, dtype=torch.uint8),
                        w2_sfb=torch.empty(1, dtype=torch.uint8),
                        n64_repack=(intermediate_size % 128) != 0,
                    )
                ),
            )

        @property
        def representation(self):
            return self._representation

        @property
        def num_experts(self) -> int:
            return self._num_experts

        @property
        def hidden_size(self) -> int:
            return self._hidden_size

        @property
        def intermediate_size(self) -> int:
            return self._intermediate_size

        @property
        def has_csf_blocks(self) -> bool:
            return False

    valid_experts = _FakeExperts()
    assert not PreparedPersistentMoeLayer.supports(
        torch.device("cpu"),
        tokens=4,
        hidden=5120,
        intermediate=576,
        num_experts=384,
        top_k=6,
        score_func="sqrtsoftplus",
        experts=valid_experts,
        shared=dummy_shared,
    )

    cuda0 = torch.device("cuda", 0)
    monkeypatch.setattr(pm, "_shared_mxfp8_planes", lambda *args, **kwargs: (None, None, None, None))
    monkeypatch.setattr(pm, "trellismx_p8_attachment", lambda _experts: None)

    # Non-SM120/SM121 capabilities rejected via persistent.is_supported.
    monkeypatch.setattr(pm.persistent, "is_supported", lambda _dev: False)
    assert not PreparedPersistentMoeLayer.supports(
        cuda0,
        tokens=4,
        hidden=5120,
        intermediate=576,
        num_experts=384,
        top_k=6,
        score_func="sqrtsoftplus",
        experts=valid_experts,
        shared=dummy_shared,
    )

    monkeypatch.setattr(pm.persistent, "is_supported", lambda _dev: True)
    # Valid baseline passes on mocked SM120 device.
    assert PreparedPersistentMoeLayer.supports(
        cuda0,
        tokens=4,
        hidden=5120,
        intermediate=576,
        num_experts=384,
        top_k=6,
        score_func="sqrtsoftplus",
        experts=valid_experts,
        shared=dummy_shared,
    )

    # Invalid tokens, hidden, (E, K), score_func, renormalize, intermediate, and w13_layout.
    invalid_cases = [
        {"tokens": 0},
        {"tokens": 97},
        {"hidden": 4096},
        {"num_experts": 256, "top_k": 8, "experts": _FakeExperts(num_experts=256)},
        {"score_func": "softmax"},
        {"renormalize": False},
        {"intermediate": 2048, "experts": _FakeExperts(intermediate_size=2048)},
        {"experts": _FakeExperts(w13_layout="w31")},
    ]
    for overrides in invalid_cases:
        kwargs = {
            "tokens": 4,
            "hidden": 5120,
            "intermediate": 576,
            "num_experts": 384,
            "top_k": 6,
            "score_func": "sqrtsoftplus",
            "renormalize": True,
            "experts": valid_experts,
            "shared": dummy_shared,
            **overrides,
        }
        assert not PreparedPersistentMoeLayer.supports(cuda0, **kwargs), f"expected rejection for {overrides}"


def test_persistent_moe_workspace_reserves_max_bytes_and_resets():
    ws = PersistentMoeWorkspace(device=torch.device("cpu"))
    ws.reserve_workspace(1024)
    ws.reserve_workspace(512)
    assert ws.workspace_nbytes == 1024
    ws.reserve_workspace(4096)
    assert ws.workspace_nbytes == 4096
    buf = ws.ensure_workspace()
    assert buf.dtype == torch.uint8 and buf.numel() == 4096
    assert int(buf.sum().item()) == 0

    # Two registered P8 plans with increasing sizes share one allocation sized to the maximum.
    plan_small = SimpleNamespace(scratch_specs=lambda: (SimpleNamespace(dtype=torch.uint8, nbytes=2048),))
    plan_large = SimpleNamespace(scratch_specs=lambda: (SimpleNamespace(dtype=torch.uint8, nbytes=8192),))
    ws.register_p8_plan(plan_small)
    ws.register_p8_plan(plan_large)
    p8_a = ws.ensure_p8_scratch()
    p8_b = ws.ensure_p8_scratch()
    assert p8_a is p8_b
    assert p8_a.dtype == torch.uint8 and p8_a.numel() == 8192
    assert ws.buffers() == (buf, p8_a)

    # Dirty warmup bytes are cleared by reset().
    buf.fill_(7)
    p8_a.fill_(9)
    ws.reset()
    assert int(buf.sum().item()) == 0
    assert int(p8_a.sum().item()) == 0

    # Growing after allocation fails closed instead of silently orphaning finalized buffers.
    with pytest.raises(RuntimeError, match="already allocated"):
        ws.ensure_workspace(8192)
    with pytest.raises(RuntimeError, match="already allocated"):
        ws.ensure_p8_scratch(16384)


def test_prepare_rank_rejects_non_sm120_when_persistent_moe_decode_enabled(monkeypatch):
    from hyperflare_recipes.recipes.deepseek41 import bootstrap as ds_bootstrap

    assert ds_bootstrap.PersistentMoeWorkspace is PersistentMoeWorkspace

    monkeypatch.setattr(torch.cuda, "set_device", lambda _dev: None)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (9, 0))
    params = replace(ds41_recipe.RECIPE.parameters, persistent_moe_decode=True)
    cfg = PreparationConfig(devices=(0, 1, 2, 3), parameters=params)
    with pytest.raises(ValueError, match="requires SM120 or SM121"):
        ds_bootstrap.prepare_rank(
            "/nonexistent-snapshot",
            cfg,
            rank=0,
            group=None,
            core_storage=SimpleNamespace(),
        )


def test_shared_mxfp8_planes_validation_on_cpu(monkeypatch):
    from b12x.gemm.blockscaled import MXFP8LinearWeight
    from b12x.quantization import mxfp8
    import hyperflare_recipes.components.persistent_moe as pm

    monkeypatch.setattr(mxfp8, "dense_scale_storage", lambda t: t.view(torch.uint8))
    cpu = torch.device("cpu")
    hidden, inter = 5120, 576
    gu_scale_rows = torch.empty((2 * inter, hidden // 32), dtype=torch.float8_e8m0fnu, device=cpu)
    gu_scale_mma = torch.empty((1, 1, 1, 1, 2 * inter, hidden // 32), dtype=torch.float8_e8m0fnu, device=cpu)
    gu_rows = mxfp8.MXFP8Rows(
        values=torch.empty((2 * inter, hidden), dtype=torch.float8_e4m3fn, device=cpu),
        scale_rows=gu_scale_rows,
        scale_mma=gu_scale_mma,
    )
    dn_scale_rows = torch.empty((hidden, 640 // 32), dtype=torch.float8_e8m0fnu, device=cpu)
    dn_scale_mma = torch.empty((1, 1, 1, 1, hidden, 640 // 32), dtype=torch.float8_e8m0fnu, device=cpu)
    dn_rows = mxfp8.MXFP8Rows(
        values=torch.empty((hidden, 640), dtype=torch.float8_e4m3fn, device=cpu),
        scale_rows=dn_scale_rows,
        scale_mma=dn_scale_mma,
    )
    shared = MLPWeights(
        gate_up=MXFP8LinearWeight(gu_rows, in_features=hidden, out_features=2 * inter, padded_in_features=hidden),
        down=MXFP8LinearWeight(dn_rows, in_features=inter, out_features=hidden, padded_in_features=640),
    )
    planes = pm._shared_mxfp8_planes(shared, hidden=hidden, intermediate=inter, device=cpu)
    assert planes is not None
    gu_v, gu_s, dn_v, dn_s = planes
    assert gu_v.shape == (2 * inter, hidden)
    assert dn_v.shape == (hidden, 640)
    assert gu_s.dtype == torch.uint8 and dn_s.dtype == torch.uint8

    # Unsupported padded down K-stride is rejected.
    bad_dn_scale_rows = torch.empty((hidden, 704 // 32), dtype=torch.float8_e8m0fnu, device=cpu)
    bad_dn_scale_mma = torch.empty((1, 1, 1, 1, hidden, 704 // 32), dtype=torch.float8_e8m0fnu, device=cpu)
    bad_dn_rows = mxfp8.MXFP8Rows(
        values=torch.empty((hidden, 704), dtype=torch.float8_e4m3fn, device=cpu),
        scale_rows=bad_dn_scale_rows,
        scale_mma=bad_dn_scale_mma,
    )
    bad_shared = MLPWeights(
        gate_up=MXFP8LinearWeight(gu_rows, in_features=hidden, out_features=2 * inter, padded_in_features=hidden),
        down=MXFP8LinearWeight(bad_dn_rows, in_features=inter, out_features=hidden, padded_in_features=704),
    )
    assert pm._shared_mxfp8_planes(bad_shared, hidden=hidden, intermediate=inter, device=cpu) is None
