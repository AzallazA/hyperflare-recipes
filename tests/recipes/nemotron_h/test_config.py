# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Checkpoint structure and concrete continuation storage declarations."""

from copy import deepcopy
from dataclasses import replace
import json
import os
from pathlib import Path

import pytest


@pytest.fixture
def checkpoint():
    path = Path(os.environ.get("FLARE_NEMOTRON_CHECKPOINT", "/data/models/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB"))
    if not path.is_dir():
        pytest.skip("requires Nemotron Bolt checkpoint metadata")
    return path


def test_checkpoint_storage_matches_recipe(checkpoint):
    from hyperflare_recipes.recipes.nemotron_h.config import ModelConfig
    from hyperflare_recipes.recipes.nemotron_h.pool import continuation_layout, page_bytes
    from hyperflare_recipes.recipes.nemotron_h.recipe import RECIPE

    config = ModelConfig.load(checkpoint)
    layout = continuation_layout(config)
    assert config.layers.count("mamba") == 40
    assert config.layers.count("attention") == 8
    assert config.layers.count("moe") == 40
    assert layout.row_bytes == RECIPE.costs(1, None).state_row_bytes
    assert page_bytes(config) == RECIPE.costs(1, None).page_bytes
    for index, kind in enumerate(config.layers):
        if kind == "mamba":
            assert layout.region(f"layer{index}.recurrent").shape == (128, 64, 128)
            assert layout.region(f"layer{index}.convolution").shape == (10240, 3)
    assert RECIPE.sampling_defaults.temperature == 1
    assert RECIPE.sampling_defaults.top_p == .95


@pytest.mark.parametrize("field,value", [("use_qk_norm", True), ("time_step_limit", [.001, 1.]),
                                         ("residual_in_fp32", True), ("conv_kernel", 5)])
def test_rejects_different_recurrent_or_attention_semantics(checkpoint, field, value):
    from hyperflare_recipes.recipes.nemotron_h.config import ModelConfig

    config = json.loads((checkpoint / "config.json").read_text())
    config["llm_config"][field] = value
    with pytest.raises(ValueError):
        ModelConfig.from_dict(config)


def test_draft_taps_and_quantization_exclusions(checkpoint):
    from ignition.preparation.checkpoint import inspect_indexed_checkpoint
    from hyperflare_recipes.recipes.nemotron_h.config import ModelConfig
    from hyperflare_recipes.recipes.nemotron_h.draft_config import DraftConfig
    from hyperflare_recipes.recipes.nemotron_h.draft_weights import DraftWeightLoader

    path = Path(str(checkpoint) + "-LiLiCorr")
    if not path.is_dir():
        pytest.skip("requires LiLiCorr checkpoint metadata")
    target = ModelConfig.load(checkpoint)
    draft = DraftConfig.load(path, target)
    from hyperflare_recipes.recipes.nemotron_h.pool import continuation_layout
    from hyperflare_recipes.recipes.nemotron_h.recipe import RECIPE
    layout = continuation_layout(replace(target, draft=draft))
    assert layout.row_bytes == RECIPE.costs(1, RECIPE.speculation).state_row_bytes
    assert layout.region("layer0.convolution").shape == (10240, 10)
    quant = DraftWeightLoader(inspect_indexed_checkpoint(path), "cuda:0").quantization
    assert draft.target_layers == (1, 18, 35, 51, 68, 85)
    assert quant["fc"] == dict(quant_algo="W4A16_NVFP4", group_size=16)
    assert "layers.0.mlp.gate_proj" in quant and "layers.0.mlp.up_proj" in quant
    assert "layers.0.self_attn.q_proj" not in quant
    assert "lilicorr.factor_input_proj" not in quant
    assert "lilicorr.feature_mlp.up_proj" not in quant
    invalid = deepcopy(draft.text)
    invalid["dflash_config"]["target_layer_ids"] = [len(target.layers)]
    with pytest.raises(ValueError, match="feature taps"):
        DraftConfig.from_dict(invalid, target)


def test_image_frontend_matches_checkpoint(checkpoint):
    from hyperflare_recipes.components.image_specs import NEMOTRON_RADIO_IMAGE_SPEC
    from ignition.preparation.frontend import prepare_frontend
    from hyperflare_recipes.recipes.nemotron_h.vision import VisionConfig
    from hyperflare_recipes.recipes.nemotron_h.contract import FRONTEND, VISION
    from ignition.preparation import runtime_core_pb2 as p

    raw = json.loads((checkpoint / "config.json").read_text())
    vision = VisionConfig.from_dict(raw)
    assert vision.hidden == 4096
    frontend = prepare_frontend(checkpoint, eos_token_ids=[2], image_spec=NEMOTRON_RADIO_IMAGE_SPEC)
    assert frontend["image"] == {"radio": {}}
    assert FRONTEND["image_layout"] == p.RADIO_IMAGE_LAYOUT
    assert FRONTEND["image_tokens"]["feature_token"] == 18
    assert VISION["features_per_request"] == 4 * 13312 // 4
    raw["ps_version"] = "v1"
    with pytest.raises(ValueError, match="ps_version"):
        VisionConfig.from_dict(raw)


def test_host_ragged_rounds_separate_target_rows_from_sample_rows():
    from hyperflare_recipes.recipes.nemotron_h.bootstrap import PreparationConfig
    from hyperflare_recipes.recipes.nemotron_h.recipe import RECIPE

    params = replace(
        RECIPE.parameters,
        max_concurrency=4,
        speculation=replace(RECIPE.speculation, draft_tokens=7, token_capacity=8),
    )
    config = PreparationConfig(parameters=params, draft_checkpoint=Path("lilicorr"))
    assert (4, 8, 6) in config.speculative_round_shapes
    assert config.decode_tokens == 8
    assert config.decode_samples == 32
    assert RECIPE.speculation.packed_verification
    fixed_params = replace(
        params,
        speculation=replace(params.speculation, draft_tokens=3, adaptive=False),
    )
    fixed = replace(config, parameters=fixed_params)
    assert {width for _, width, _ in fixed.speculative_round_shapes} == {1, 4}
    assert fixed.decode_tokens == 8 and fixed.decode_samples == 16
    plain = replace(config, parameters=replace(config.parameters, speculation=None), draft_checkpoint=None)
    assert plain.speculative_round_shapes == ()
    assert plain.decode_tokens == plain.decode_samples == 4


def test_nrv2_mock_mode_validation_and_catalog_isolation():
    from hyperflare_recipes.recipes import aliases, resolve
    from hyperflare_recipes.recipes.nemotron_h.bootstrap import PreparationConfig
    from hyperflare_recipes.recipes.nemotron_h.recipe import RECIPE

    assert resolve("nemotron-bolt-24gb").recipe == RECIPE
    assert "nemotron-bolt-24gb-nrv2-mock" not in aliases()
    for mode in ("hybrid", "a16", "a4"):
        assert PreparationConfig(nrv2_mock_mode=mode).nrv2_mock_mode == mode
    with pytest.raises(ValueError, match="NRV2 mock mode"):
        PreparationConfig(nrv2_mock_mode="invalid")


def test_download_draft_checkpoint_uses_snapshot_download_and_subdir(monkeypatch, tmp_path):
    import huggingface_hub
    from hyperflare_recipes.recipes.nemotron_h import draft_config

    calls = []

    def fake_download(repo, *, revision, cache_dir, allow_patterns):
        calls.append((repo, revision, cache_dir, allow_patterns))
        root = tmp_path / "snap"
        (root / "sub").mkdir(parents=True, exist_ok=True)
        return str(root)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_download)
    monkeypatch.setitem(draft_config.DRAFT_SOURCES, "org/model", ("org/draft", "a" * 40, "sub"))
    resolved = draft_config.download_draft_checkpoint("org/model", cache_dir=tmp_path / "cache")
    assert resolved == tmp_path / "snap" / "sub"
    assert calls == [(
        "org/draft",
        "a" * 40,
        tmp_path / "cache",
        ("sub/config.json", "sub/model.safetensors"),
    )]


def test_inspect_nemotron_checkpoint_tolerates_missing_total_size(tmp_path):
    from safetensors.torch import save_file
    import torch
    from hyperflare_recipes.recipes.nemotron_h.weights import inspect_nemotron_checkpoint

    save_file({"w": torch.zeros((2, 2), dtype=torch.bfloat16)}, tmp_path / "model-00001-of-00001.safetensors")
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({
        "metadata": {},
        "weight_map": {"w": "model-00001-of-00001.safetensors"},
    }))
    manifest = inspect_nemotron_checkpoint(tmp_path)
    assert set(manifest.tensors) == {"w"}
    assert len(manifest.shards) == 1


def test_draft_quantization_parameters_and_full_attention_config():
    from types import SimpleNamespace

    from hyperflare_recipes.recipes.nemotron_h.bootstrap import PreparationConfig
    from hyperflare_recipes.recipes.nemotron_h.draft_config import DraftConfig
    from hyperflare_recipes.recipes.nemotron_h.recipe import RECIPE
    from ignition.errors import UsageError
    from ignition.parameters import ParameterContext

    default_params = RECIPE.parameters
    assert default_params.effective_draft_body_quantization() is None
    ctx = ParameterContext(recipe=RECIPE, checkpoint=RECIPE.checkpoints[0], root=default_params,
                           defaults=default_params, gpus=(), world_size=1)
    default_params.validate(ctx)

    nvfp4_params = replace(
        default_params,
        draft_quantization=replace(default_params.draft_quantization, draft_body_quantization="nvfp4"),
    )
    nvfp4_params.validate(replace(ctx, root=nvfp4_params))
    assert nvfp4_params.effective_draft_body_quantization() == "nvfp4"

    mxfp8_params = replace(
        default_params,
        online_mxfp8=replace(default_params.online_mxfp8, enabled=True),
    )
    mxfp8_params.validate(replace(ctx, root=mxfp8_params))
    assert mxfp8_params.effective_draft_body_quantization() == "mxfp8"

    conflict_params = replace(
        nvfp4_params,
        online_mxfp8=replace(default_params.online_mxfp8, enabled=True),
    )
    with pytest.raises(UsageError, match="conflicts"):
        conflict_params.validate(replace(ctx, root=conflict_params))
    with pytest.raises(ValueError, match="requires an enabled draft checkpoint"):
        PreparationConfig(
            parameters=replace(nvfp4_params, speculation=None),
            draft_checkpoint=None,
        )
    assert PreparationConfig(parameters=nvfp4_params, draft_checkpoint=Path("lilicorr")).draft_body_quantization == "nvfp4"

    target = SimpleNamespace(hidden=4096, vocabulary=131072, layers=("mamba",) * 88)
    raw = {
        "architectures": ["LiLiCorrDraftModel"],
        "model_type": "qwen3",
        "block_size": 8,
        "hidden_size": 4096,
        "vocab_size": 131072,
        "hidden_act": "silu",
        "attention_bias": False,
        "tie_word_embeddings": False,
        "rope_scaling": None,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "num_hidden_layers": 5,
        "intermediate_size": 12288,
        "use_sliding_window": True,
        "sliding_window": 128,
        "layer_types": ["full_attention"] * 5,
        "attention_sink_bias": True,
        "has_own_lm_head": False,
        "rope_theta": 1000000.0,
        "rms_norm_eps": 1e-5,
        "dflash_config": {
            "use_swa": True,
            "swa_window_size": 128,
            "causal": False,
            "projector_type": "lilicorr",
            "lilicorr_enabled": True,
            "lilicorr_candidate_topk": 8,
            "lilicorr_hidden_size": 1024,
            "lilicorr_num_layers": 2,
            "lilicorr_num_heads": 8,
            "lilicorr_mlp_ratio": 2.0,
            "lilicorr_factor_dim": 1024,
            "conv_kernel_size": 2,
            "conv_group_size": 16,
            "attention_sink_bias": True,
            "target_layer_ids": [1, 18, 35, 51, 68, 85],
            "mask_token_id": 10,
            "lilicorr_vector_eps": 1e-6,
            "lilicorr_logit_scale": 1.0,
        },
    }
    draft = DraftConfig.from_dict(raw, target)
    assert draft.target_layers == (1, 18, 35, 51, 68, 85)
    assert draft.has_sink_bias is True
    assert draft.has_own_lm_head is False


def test_expert_scale_compression_parameter_and_config_contracts(tmp_path):
    from types import SimpleNamespace

    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.nemotron_h.bootstrap import (
        PreparationConfig,
        _preparation_identity,
        _preparation_identity_payload,
    )
    from hyperflare_recipes.recipes.nemotron_h.recipe import RECIPE
    from hyperflare_recipes.recipes.nemotron_h.weights import NemotronWeightLoader
    from ignition.errors import UsageError
    from ignition.parameters import ParameterContext

    bolt_ckpt, super_ckpt = RECIPE.checkpoints
    assert bolt_ckpt.alias == "nemotron-bolt-24gb"
    assert super_ckpt.alias == "nemotron-3.5-super-vl-nvfp4"
    assert bolt_ckpt.scale_compressed_device_bytes == {}
    assert super_ckpt.scale_compressed_device_bytes == {"csf": super_ckpt.device_bytes}

    default_params = RECIPE.parameters
    assert default_params.expert_scale_compression.encoding is None
    csf_params = replace(
        default_params,
        expert_scale_compression=replace(default_params.expert_scale_compression, encoding="csf"),
    )
    super_ctx = ParameterContext(
        recipe=RECIPE, checkpoint=super_ckpt, root=csf_params,
        defaults=default_params, gpus=(), world_size=1,
    )
    csf_params.validate(super_ctx)
    assert csf_params.expert_scale_compression.reproduction_args(super_ctx) == ["--expert-scale-compression", "csf"]

    bolt_ctx = ParameterContext(
        recipe=RECIPE, checkpoint=bolt_ckpt, root=csf_params,
        defaults=default_params, gpus=(), world_size=1,
    )
    with pytest.raises(UsageError, match="does not prepare this scale encoding"):
        csf_params.validate(bolt_ctx)

    cfg = PreparationConfig(parameters=replace(csf_params, speculation=None))
    assert cfg.expert_scale_compression == "csf"
    with pytest.raises(ValueError, match="does not support NRV2 mock mode"):
        PreparationConfig(parameters=replace(csf_params, speculation=None), nrv2_mock_mode="hybrid")
    bad_params = replace(
        default_params,
        speculation=None,
        expert_scale_compression=replace(default_params.expert_scale_compression, encoding="bogus"),
    )
    with pytest.raises(ValueError, match="must be None or 'csf'"):
        PreparationConfig(parameters=bad_params)

    # Preparation identity distinguishes CSF from native scale preparation without mutating native identity.
    native_cfg = PreparationConfig(parameters=replace(default_params, speculation=None))
    fake_weights_cfg = SimpleNamespace(text={"hidden_size": 256}, draft=None)
    fake_manifest = SimpleNamespace(shards=(SimpleNamespace(header_sha256="aa" * 32),))
    native_payload = _preparation_identity_payload(
        fake_weights_cfg, fake_manifest, world_size=1, drafting=False, config=native_cfg,
    )
    csf_payload = _preparation_identity_payload(
        fake_weights_cfg, fake_manifest, world_size=1, drafting=False, config=cfg,
    )
    assert "expert_scale_compression" not in native_payload
    assert csf_payload["expert_scale_compression"] == "csf"
    assert _preparation_identity(
        fake_weights_cfg, fake_manifest, world_size=1, drafting=False, config=native_cfg,
    ) != _preparation_identity(
        fake_weights_cfg, fake_manifest, world_size=1, drafting=False, config=cfg,
    )

    # NemotronWeightLoader validates expert_scale_compression constructor guards on CPU
    # (non-NVFP4-A4 layer rejection is covered on CUDA in test_moe_cuda.py).
    stub_manifest = SimpleNamespace(snapshot=tmp_path, metadata_path=tmp_path)
    with pytest.raises(ValueError, match="must be None or 'csf'"):
        NemotronWeightLoader(
            stub_manifest, "cuda:0", shard=TensorParallelShard(0, 1),
            expert_scale_compression="bogus",
        )
    with pytest.raises(ValueError, match="does not support NRV2 mock mode"):
        NemotronWeightLoader(
            stub_manifest, "cuda:0", shard=TensorParallelShard(0, 1),
            nrv2_mock_mode="hybrid", expert_scale_compression="csf",
        )


@pytest.mark.parametrize(
    "case",
    [
        "peer_download",
        "peer_download_repo_subdir",
        "peer_config_only_downloads",
        "peer_inferred_fallback",
        "rank0_no_download",
    ],
)
def test_nemotron_h_prepare_rank_resolves_peer_draft_checkpoint(tmp_path, monkeypatch, case):
    import contextlib
    from types import SimpleNamespace
    import torch

    from hyperflare_recipes.components.draft_snapshot import SINGLE_FILE_DRAFT_ALLOW_PATTERNS
    from hyperflare_recipes.recipes.nemotron_h import bootstrap
    from hyperflare_recipes.recipes.nemotron_h.draft_config import SUPER_REPOSITORY, SUPER_REVISION
    from hyperflare_recipes.recipes.nemotron_h.recipe import RECIPE

    class _StopAfterLoad(RuntimeError):
        pass

    model_snapshot = tmp_path / "nemotron_model"
    model_snapshot.mkdir()
    if case == "peer_inferred_fallback":
        (model_snapshot / "config.json").write_text(json.dumps({"llm_config": {"model_type": "nemotron_h"}}))

    rank0_real = tmp_path / "rank0_mount" / "lilicorr_cache"
    if case == "peer_config_only_downloads":
        rank0_real.mkdir(parents=True)
        (rank0_real / "config.json").write_text("{}")
    rank0_link = tmp_path / "rank0_lilicorr_link"
    rank0_link.symlink_to(rank0_real)

    peer_hub_root = tmp_path / "peer_hub_lilicorr"
    (peer_hub_root / "sub").mkdir(parents=True)
    peer_hub_link = tmp_path / "peer_hub_lilicorr_link"
    peer_hub_link.symlink_to(peer_hub_root)
    peer_hub_cache = str(tmp_path / "peer_hf_cache")
    monkeypatch.setenv("HF_HUB_CACHE", peer_hub_cache)

    downloads = []
    monkeypatch.setattr(
        "huggingface_hub.snapshot_download",
        lambda repo, **kw: downloads.append((repo, kw)) or str(peer_hub_link),
    )
    monkeypatch.setattr(torch.cuda, "set_device", lambda _d: None)
    monkeypatch.setattr(
        bootstrap,
        "inspect_nemotron_checkpoint",
        lambda _p: SimpleNamespace(shards=(), shard_paths=()),
    )

    seen_draft = []

    def fake_load(*a, draft_checkpoint=None, **kw):
        seen_draft.append(draft_checkpoint)
        raise _StopAfterLoad()

    monkeypatch.setattr(bootstrap.ModelWeights, "load", staticmethod(fake_load))

    if case == "peer_download_repo_subdir":
        source = ("custom/lilicorr-draft", "1" * 40, "sub")
    elif case == "peer_inferred_fallback":
        source = None
    else:
        source = (SUPER_REPOSITORY, SUPER_REVISION, None)

    config = bootstrap.PreparationConfig(
        parameters=RECIPE.parameters,
        devices=(0, 0),
        hosts=("spark-0", "spark-1"),
        draft_checkpoint=str(rank0_link),
        draft_source=source,
    )
    storage = SimpleNamespace(transient=lambda: contextlib.nullcontext())

    with pytest.raises(_StopAfterLoad):
        bootstrap.prepare_rank(
            model_snapshot,
            config,
            rank=0 if case == "rank0_no_download" else 1,
            group=object(),
            core_storage=storage,
        )

    assert len(seen_draft) == 1
    if case == "rank0_no_download":
        assert seen_draft[0] == rank0_real.resolve()
        assert downloads == []
    elif case == "peer_download_repo_subdir":
        assert seen_draft[0] == (peer_hub_root / "sub").resolve()
        assert downloads == [
            (
                "custom/lilicorr-draft",
                {
                    "revision": "1" * 40,
                    "cache_dir": peer_hub_cache,
                    "allow_patterns": ("sub/config.json", "sub/model.safetensors"),
                },
            )
        ]
    else:
        assert seen_draft[0] == peer_hub_root.resolve()
        assert downloads == [
            (
                SUPER_REPOSITORY,
                {
                    "revision": SUPER_REVISION,
                    "cache_dir": peer_hub_cache,
                    "allow_patterns": SINGLE_FILE_DRAFT_ALLOW_PATTERNS,
                },
            )
        ]


def test_nemotron_h_recipe_resolves_draft_source_once_and_propagates(monkeypatch, tmp_path):
    from ignition import planning
    from hyperflare_recipes.recipes.nemotron_h import draft_config
    from hyperflare_recipes.recipes.nemotron_h.recipe import RECIPE

    checkpoint = RECIPE.checkpoints[1]
    gpus = tuple(planning.Gpu(i, "Blackwell", f"GPU-{i}", 96 << 30, 90 << 30, (12, 0)) for i in range(2))
    plan = planning.fit(RECIPE, checkpoint, gpus, parameters=RECIPE.parameters, reserve_bytes=0)

    source_calls = []
    real_draft_source = draft_config.draft_source

    def counting_draft_source(repository, snapshot=None):
        source_calls.append((repository, snapshot))
        return real_draft_source(repository, snapshot)

    monkeypatch.setattr(draft_config, "draft_source", counting_draft_source)
    downloads = []
    monkeypatch.setattr(
        "huggingface_hub.snapshot_download",
        lambda repo, **kw: downloads.append((repo, kw)) or str(tmp_path / "hub_lilicorr"),
    )
    monkeypatch.setattr(
        "ignition.preparation.rank_group.prepare_group",
        lambda snapshot, config, prepare, **kwargs: config,
    )

    config = RECIPE.prepare(tmp_path, plan, compile_forwards=True, kernel_cache=None, progress=None)
    assert len(source_calls) == 1
    assert config.draft_source == (draft_config.SUPER_REPOSITORY, draft_config.SUPER_REVISION, None)
    assert config.draft_checkpoint == str(tmp_path / "hub_lilicorr")
    assert len(downloads) == 1 and downloads[0][0] == draft_config.SUPER_REPOSITORY
