# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Kimi K3 and K3.1 preparation preserve explicit vision capacity."""

import importlib
from dataclasses import replace

import pytest


@pytest.fixture(params=("kimi3",))
def recipe_modules(request, monkeypatch):
    import torch

    def no_cuda(*args, **kwargs):
        pytest.fail("preparation configuration tests must not initialize CUDA")

    monkeypatch.setattr(torch.cuda, "_lazy_init", no_cuda)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    bootstrap = importlib.import_module(f"hyperflare_recipes.recipes.{request.param}.bootstrap")
    recipe = importlib.import_module(f"hyperflare_recipes.recipes.{request.param}.recipe").RECIPE
    return bootstrap, recipe


def _make_parameters(bootstrap, *, max_active=4, vision=True, image_concurrency=None):
    defaults = bootstrap._default_parameters()
    vision_params = replace(
        defaults.vision,
        language_model_only=not vision,
        image_concurrency=image_concurrency,
    )
    return replace(defaults, max_concurrency=max_active, vision=vision_params)


def test_text_only_has_no_image_slots(recipe_modules):
    from ignition.parameters import ParameterContext

    bootstrap, recipe = recipe_modules
    params = _make_parameters(bootstrap, vision=False, image_concurrency=None)
    params.validate(ParameterContext(recipe=recipe, root=params))
    config = bootstrap.PreparationConfig(parameters=params)
    assert config.image_concurrency == 0 and not config.vision


@pytest.mark.parametrize("capacity", [0, 1, -1, False, 0.0])
def test_text_only_rejects_image_capacity(recipe_modules, capacity):
    from ignition.parameters import ParameterContext, UsageError

    bootstrap, recipe = recipe_modules
    params = _make_parameters(bootstrap, vision=False, image_concurrency=capacity)
    with pytest.raises(UsageError, match="image-concurrency"):
        params.validate(ParameterContext(recipe=recipe, root=params))


@pytest.mark.parametrize("active,capacity,expected", [(1, None, 1), (4, None, 4), (4, 1, 1)])
def test_vision_keeps_its_default_and_explicit_capacity(recipe_modules, active, capacity, expected):
    from ignition.parameters import ParameterContext

    bootstrap, recipe = recipe_modules
    params = _make_parameters(bootstrap, max_active=active, image_concurrency=capacity)
    params.validate(ParameterContext(recipe=recipe, root=params))
    config = bootstrap.PreparationConfig(parameters=params)
    assert config.vision and config.image_concurrency == expected


@pytest.mark.parametrize("capacity", [0, 5, -1, False, 0.0])
def test_vision_rejects_capacity_outside_active_requests(recipe_modules, capacity):
    from ignition.parameters import ParameterContext, UsageError

    bootstrap, recipe = recipe_modules
    params = _make_parameters(bootstrap, max_active=4, image_concurrency=capacity)
    with pytest.raises(UsageError, match="image-concurrency"):
        params.validate(ParameterContext(recipe=recipe, root=params))


@pytest.mark.parametrize("layout", ["partial_config_only", "missing_shard", "single_file", "sharded"])
def test_kimi_recipe_validates_embedded_draft_files_before_selecting(monkeypatch, tmp_path, layout):
    import json
    from ignition import planning
    from hyperflare_recipes.recipes import resolve
    from hyperflare_recipes.recipes.kimi3.config import DSPARK_REPOSITORY, DSPARK_REVISION

    model = resolve("kimi-k3")
    gpus = tuple(planning.Gpu(i, "Blackwell", f"GPU-{i}", 128 << 30, 120 << 30, (12, 0)) for i in range(16))
    params = replace(model.recipe.parameters, max_concurrency=4)
    plan = planning.fit(model.recipe, model.checkpoint, gpus, parameters=params, reserve_bytes=0)

    embedded = tmp_path / "dspark"
    embedded.mkdir()
    (embedded / "config.json").write_text("{}")
    if layout == "single_file":
        (embedded / "model.safetensors").write_text("")
    elif layout in ("missing_shard", "sharded"):
        (embedded / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"w": "model-00001-of-00002.safetensors"}})
        )
        if layout == "sharded":
            (embedded / "model-00001-of-00002.safetensors").write_text("")

    downloads = []
    monkeypatch.setattr(
        "huggingface_hub.snapshot_download",
        lambda repo, **kw: downloads.append((repo, kw)) or str(tmp_path / "hub_dspark"),
    )
    monkeypatch.setattr(
        "ignition.preparation.rank_group.prepare_group",
        lambda snapshot, config, prepare, **kwargs: config,
    )
    config = model.recipe.prepare(tmp_path, plan, compile_forwards=True, kernel_cache=None, progress=None)
    expect_embedded = layout in ("single_file", "sharded")
    if expect_embedded:
        assert config.draft_checkpoint == str(embedded)
        assert downloads == []
    else:
        assert config.draft_checkpoint == str(tmp_path / "hub_dspark")
        assert len(downloads) == 1 and downloads[0][0] == DSPARK_REPOSITORY


def test_kimi_preparation_config_keeps_single_host_device_uniqueness_and_resolves_symlink(tmp_path, monkeypatch):
    import contextlib
    from types import SimpleNamespace

    import torch
    from ignition.parameters import SpeculationParameters
    from hyperflare_recipes.components import model as model_mod
    from hyperflare_recipes.components import tiered_moe_offload
    from hyperflare_recipes.recipes.kimi3 import bootstrap

    with pytest.raises(ValueError, match="eight or sixteen distinct GPUs"):
        bootstrap.PreparationConfig(devices=(0, 1, 2, 3, 0, 1, 2, 3))

    class _StopAfterLoad(RuntimeError):
        pass

    model_snapshot = tmp_path / "kimi_model"
    model_snapshot.mkdir()
    draft_real = tmp_path / "draft_real"
    draft_real.mkdir()
    draft_link = tmp_path / "draft_link"
    draft_link.symlink_to(draft_real)

    monkeypatch.setattr(
        "huggingface_hub.snapshot_download",
        lambda *a, **kw: pytest.fail("single-host Kimi preparation must not download from Hub in prepare_rank"),
    )
    monkeypatch.setattr(torch.cuda, "set_device", lambda _d: None)
    monkeypatch.setattr(model_mod, "validate_max_position_embeddings", lambda *a, **kw: None)
    monkeypatch.setattr(
        bootstrap.ModelConfig,
        "load",
        staticmethod(
            lambda _p: SimpleNamespace(
                dsa=None,
                text={
                    "num_hidden_layers": 93,
                    "first_k_dense_replace": 1,
                    "num_experts": 384,
                    "hidden_size": 7168,
                    "moe_intermediate_size": 2048,
                    "num_experts_per_token": 8,
                },
            )
        ),
    )
    monkeypatch.setattr(
        bootstrap,
        "inspect_indexed_checkpoint",
        lambda _p: SimpleNamespace(shards=()),
    )
    monkeypatch.setattr(
        tiered_moe_offload.TieredMoeAttachment,
        "configure",
        classmethod(
            lambda cls, *a, **kw: SimpleNamespace(
                enabled=False,
                config=None,
                packer=None,
                shares_resident_slabs=False,
            )
        ),
    )

    seen_draft = []

    def fake_load(*a, draft_checkpoint=None, **kw):
        seen_draft.append(draft_checkpoint)
        raise _StopAfterLoad()

    monkeypatch.setattr(bootstrap.ModelWeights, "load", staticmethod(fake_load))

    spec = SpeculationParameters(
        draft_tokens=7,
        max_draft_tokens=7,
        token_capacity=128,
        packed_verification=True,
        graph_budget=64,
    )
    params = replace(bootstrap._default_parameters(), speculation=spec)
    config = bootstrap.PreparationConfig(
        parameters=params,
        devices=tuple(range(8)),
        draft_checkpoint=str(draft_link),
        sampling_defaults={"temperature": 1.0},
        frontend_template="chat_template.jinja",
    )
    storage = SimpleNamespace(transient=lambda: contextlib.nullcontext(), peer_storage=None)

    with pytest.raises(_StopAfterLoad):
        bootstrap.prepare_rank(model_snapshot, config, rank=0, group=object(), core_storage=storage)

    assert seen_draft == [draft_real.resolve()]
