# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bolt latent MoE blocks against decoded GGML weights and explicit routing."""

import gc
import os
from functools import partial
from types import SimpleNamespace
from importlib import import_module
from pathlib import Path

import pytest
import torch

pytestmark = pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
                                reason="requires an explicitly assigned CUDA device")


def _forward_with_reuse(block, source, staged, arena, output, metadata):
    staged.copy_(source)
    output.copy_(block(staged, metadata))
    arena.tensor.fill_(255)
    staged.fill_(float("nan"))


class RouterReadback:
    def __init__(self, operation, ids, weights):
        self.operation, self.ids, self.weights = operation, ids, weights

    def __call__(self, logits, **kwargs):
        routes = self.operation(logits, **kwargs)
        self.ids.copy_(routes.ids)
        self.weights.copy_(routes.weights)
        return routes


@pytest.mark.parametrize("tokens", [1, 17, 64])
@pytest.mark.parametrize("schedule", ["serial", "shared_first", "routed_first"])
@torch.no_grad()
def test_checkpoint_latent_moe(tokens, schedule, tmp_path):
    from b12x.preparation import PreparationSession
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from ignition.preparation.checkpoint import inspect_indexed_checkpoint
    from ignition.preparation.compile_pool import CompilePool
    from ignition.preparation.scratch import ScratchArena
    from hyperflare_recipes.recipes.nemotron_h.moe import PreparedLatentMoE
    from hyperflare_recipes.recipes.nemotron_h.weights import NemotronWeightLoader
    from hyperflare_recipes.reference.qwen38_quant import CheckpointTensors

    path = Path(os.environ.get("FLARE_NEMOTRON_CHECKPOINT",
        "/data/models/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB"))
    if not path.is_dir():
        pytest.skip("set FLARE_NEMOTRON_CHECKPOINT to the Bolt checkpoint")
    manifest = inspect_indexed_checkpoint(path)
    prefix = "language_model.backbone.layers.1.mixer"
    with NemotronWeightLoader(manifest, "cuda:0", shard=TensorParallelShard(0, 1),
                              prefixes=("language_model.backbone.layers.1.",)) as loader:
        weights, config = loader.load_layer(1), loader.config
    torch.manual_seed(81)
    source = torch.randn((tokens, config.hidden), device="cuda", dtype=torch.bfloat16) * .2
    staged = torch.empty_like(source)
    count = torch.tensor([tokens], device="cuda", dtype=torch.int32)
    with PreparationSession(device="cuda:0", autotune=False) as session:
        arena = ScratchArena("cuda:0", overlap=schedule != "serial")
        block = PreparedLatentMoE(weights, staged, config, 1, session=session, name="moe",
                                 workspace=arena, num_valid_tokens=count)
        if schedule != "serial":
            block.concurrent_shared.defer_launch = schedule == "routed_first"
        block.functional(session=session)
        arena.finalize()
        metadata = SimpleNamespace(live_counts=count)
        ids_readback = torch.empty((tokens, 9), device="cuda", dtype=torch.int32)
        weights_readback = torch.empty((tokens, 9), device="cuda", dtype=torch.float32)
        block.router = RouterReadback(block.router, ids_readback, weights_readback)
        actual = torch.empty_like(source)
        operation = partial(_forward_with_reuse, block, source, staged, arena, actual, metadata)
        artifact_path = tmp_path / "moe.bin"
        with CompilePool(source.device) as compiler:
            compiler.submit(operation, artifact_path).result()
        with artifact_path.open("rb") as file:
            artifact = torch.compiler.load_compiled_function(file)
        forward = lambda: artifact(operation)
        forward()
        session.freeze()
        graph = torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(graph):
            forward()
        gc.collect()
        torch.cuda.synchronize()
        allocated = torch.cuda.memory_stats()["allocation.all.allocated"]
        for _ in range(3):
            graph.replay()
        torch.cuda.synchronize()
        assert torch.cuda.memory_stats()["allocation.all.allocated"] == allocated
        with CheckpointTensors(manifest, byte_budget=512 << 20) as reader:
            def linear(value, name, codec):
                raw = reader.read(prefix + "." + name + ".weight")
                decoded = import_module(f"b12x.testing.{codec}_reference").dequantize_blocks(raw).bfloat16().cuda().float()
                return (value.float() @ decoded.T).bfloat16()

            scores = (source.float() @ weights["router"].float().T).sigmoid()
            ids = (scores + weights["correction"].float()).topk(9, dim=-1).indices
            route_weights = scores.gather(1, ids)
            route_weights = route_weights / route_weights.sum(-1, keepdim=True) * config.text["routed_scaling_factor"]
            latent = linear(source, "fc1_latent_proj", "q8_0")
            total = torch.zeros_like(latent, dtype=torch.float32)
            for expert in ids.unique().tolist():
                rows, columns = torch.where(ids == expert)
                hidden = linear(latent[rows], f"experts.{expert}.up_proj", "iq2_xxs").relu().square()
                down = linear(hidden, f"experts.{expert}.down_proj", "iq2_xxs")
                total.index_add_(0, rows, down.float() * route_weights[rows, columns, None])
            routed = linear(total.bfloat16(), "fc2_latent_proj", "q8_0")
            shared = linear(source, "shared_experts.up_proj", "iq2_xxs").relu().square()
            shared = linear(shared, "shared_experts.down_proj", "iq2_xxs")
            expected = routed + shared
        error = (actual.float() - expected.float()).norm() / expected.float().norm()
        assert error < .015, error.item()
        assert (actual.float() - expected.float()).abs().max() < .05 * expected.float().abs().max()
        complete = actual.clone()
        for live in (tokens // 2, 0, tokens - 1, tokens):
            count.fill_(live)
            graph.replay()
            torch.cuda.synchronize()
            torch.testing.assert_close(actual[:live], complete[:live], rtol=.01, atol=.001)
            assert torch.all(ids_readback[live:] == -1)
            assert torch.count_nonzero(weights_readback[live:]) == 0


@pytest.mark.parametrize("tokens", [1, 8, 128])
@torch.no_grad()
def test_mock_nrv2_latent_moe_capture_and_inactive_rows(tokens, tmp_path):
    from b12x.preparation import PreparationSession
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from ignition.preparation.checkpoint import inspect_indexed_checkpoint
    from ignition.preparation.compile_pool import CompilePool
    from ignition.preparation.scratch import ScratchArena
    from hyperflare_recipes.recipes.nemotron_h.moe import PreparedLatentMoE
    from hyperflare_recipes.recipes.nemotron_h.weights import NemotronWeightLoader

    path = Path(os.environ.get("FLARE_NEMOTRON_CHECKPOINT",
        "/data/models/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB"))
    if not path.is_dir():
        pytest.skip("set FLARE_NEMOTRON_CHECKPOINT to the Bolt checkpoint")
    manifest = inspect_indexed_checkpoint(path)
    with NemotronWeightLoader(manifest, "cuda:0", shard=TensorParallelShard(0, 1),
                              prefixes=("language_model.backbone.layers.1.",),
                              nrv2_mock_mode="hybrid") as loader:
        weights, config = loader.load_layer(1), loader.config
    assert weights["shared_up"].codec == "nrv2"
    assert weights["shared_down"].codec == "nrv2"
    assert weights["experts"].plan.source.format.value == "nrv2"
    assert weights["experts"].plan.activation.a16_max_tokens == 64
    torch.manual_seed(97)
    source = torch.randn((tokens, config.hidden), device="cuda", dtype=torch.bfloat16) * .2
    staged = torch.empty_like(source)
    count = torch.tensor([tokens], device="cuda", dtype=torch.int32)
    with PreparationSession(device="cuda:0", autotune=False) as session:
        arena = ScratchArena("cuda:0", overlap=tokens <= 64)
        block = PreparedLatentMoE(weights, staged, config, 1, session=session, name="moe_nrv2",
                                 workspace=arena, num_valid_tokens=count)
        expected_expert_mode = "w4a16" if tokens <= 64 else "nvfp4"
        assert block.experts.plan.query.quant_mode == expected_expert_mode
        assert block.experts.plan.query.deterministic_output is (tokens >= 128)
        assert block.shared.up_projection.activation_mode == ("quantized" if tokens >= 128 else "auto")
        block.functional(session=session)
        arena.finalize()
        metadata = SimpleNamespace(live_counts=count)
        ids_readback = torch.empty((tokens, 9), device="cuda", dtype=torch.int32)
        weights_readback = torch.empty((tokens, 9), device="cuda", dtype=torch.float32)
        block.router = RouterReadback(block.router, ids_readback, weights_readback)
        actual = torch.empty_like(source)
        operation = partial(_forward_with_reuse, block, source, staged, arena, actual, metadata)
        artifact_path = tmp_path / f"moe_nrv2_{tokens}.bin"
        with CompilePool(source.device) as compiler:
            compiler.submit(operation, artifact_path).result()
        with artifact_path.open("rb") as file:
            artifact = torch.compiler.load_compiled_function(file)
        forward = lambda: artifact(operation)
        forward()
        session.freeze()
        graph = torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(graph):
            forward()
        gc.collect()
        torch.cuda.synchronize()
        allocated = torch.cuda.memory_stats()["allocation.all.allocated"]
        for _ in range(3):
            graph.replay()
        torch.cuda.synchronize()
        assert torch.cuda.memory_stats()["allocation.all.allocated"] == allocated
        assert torch.isfinite(actual).all()
        complete = actual.clone()
        for live in (tokens // 2, 0, tokens):
            count.fill_(live)
            graph.replay()
            torch.cuda.synchronize()
            if live:
                torch.testing.assert_close(actual[:live], complete[:live], rtol=.01, atol=.001)
            assert torch.all(ids_readback[live:] == -1)
            assert torch.count_nonzero(weights_readback[live:]) == 0


@pytest.mark.parametrize(
    ("compression", "inline_csf"),
    [(None, False), ("csf", False), ("csf", True)],
)
@torch.no_grad()
def test_synthetic_nvfp4_relu2_latent_moe_csf_and_decode_tc(compression, inline_csf, tmp_path, monkeypatch):
    """Verify Nemotron-H NVFP4 A4 ReLU^2 online CSF loading, nvfp4_decode_tc execution, and CUDA-graph parity."""
    if torch.cuda.get_device_capability(0)[0] < 12:
        pytest.skip("SM120+ required for NVFP4 decode TC ReLU^2 and online CSF")
    import json
    import torch.nn.functional as F
    from safetensors.torch import save_file
    from b12x.moe import fused_moe
    from b12x.preparation import PreparationSession
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.nemotron_h.moe import PreparedLatentMoE
    from hyperflare_recipes.recipes.nemotron_h.weights import NemotronWeightLoader, inspect_nemotron_checkpoint
    from hyperflare_recipes.reference.qwen38_quant import decode_nvfp4
    from ignition.preparation.compile_pool import CompilePool
    from ignition.preparation.scratch import ScratchArena

    hidden, latent, inter, shared_inter = 512, 512, 256, 256
    num_experts, top_k, tokens = 8, 2, 4
    ckpt_dir = tmp_path / f"ckpt_{compression}_{int(inline_csf)}"
    ckpt_dir.mkdir()

    raw_cfg = {
        "model_type": "nemotron_h_omni",
        "architectures": ["NemotronH_Omni_Reasoning_V3"],
        "img_context_token_id": 18,
        "eos_token_id": 2,
        "vision_config": {},
        "llm_config": {
            "model_type": "nemotron_h",
            "mamba_hidden_act": "silu",
            "mlp_hidden_act": "relu2",
            "use_bias": False,
            "mlp_bias": False,
            "attention_bias": False,
            "use_conv_bias": True,
            "conv_kernel": 4,
            "n_group": 1,
            "topk_group": 1,
            "norm_topk_prob": True,
            "residual_in_fp32": False,
            "tie_word_embeddings": False,
            "sliding_window": None,
            "scoring_func": "sigmoid",
            "routed_scaling_factor": 1.0,
            "hidden_size": hidden,
            "vocab_size": 256,
            "mamba_num_heads": 4,
            "mamba_head_dim": 64,
            "ssm_state_size": 64,
            "n_groups": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 128,
            "moe_latent_size": latent,
            "moe_shared_expert_intermediate_size": shared_inter,
            "max_position_embeddings": 1024,
            "layers_block_type": ["moe"],
            "n_routed_experts": num_experts,
            "num_experts_per_tok": top_k,
            "moe_intermediate_size": inter,
        },
    }
    (ckpt_dir / "config.json").write_text(json.dumps(raw_cfg))

    prefix = "language_model.backbone.layers.0.mixer"
    quant_layers = {
        f"{prefix}.experts.{e}.{proj}": {"quant_algo": "NVFP4", "group_size": 16}
        for e in range(num_experts)
        for proj in ("up_proj", "down_proj")
    }
    (ckpt_dir / "hf_quant_config.json").write_text(json.dumps({
        "producer": {"name": "modelopt"},
        "quantization": {
            "quant_algo": "MIXED_PRECISION",
            "kv_cache_quant_algo": None,
            "quantized_layers": quant_layers,
        },
    }))

    gen = torch.Generator(device="cpu").manual_seed(77)
    tensors = {
        "language_model.backbone.layers.0.norm.weight": torch.ones((hidden,), dtype=torch.bfloat16),
        f"{prefix}.gate.weight": (torch.randn((num_experts, hidden), dtype=torch.float32, generator=gen) * 0.2).bfloat16(),
        f"{prefix}.gate.e_score_correction_bias": torch.zeros((num_experts,), dtype=torch.float32),
        f"{prefix}.fc1_latent_proj.weight": (torch.randn((latent, hidden), dtype=torch.float32, generator=gen) * 0.05).bfloat16(),
        f"{prefix}.fc2_latent_proj.weight": (torch.randn((hidden, latent), dtype=torch.float32, generator=gen) * 0.05).bfloat16(),
        f"{prefix}.shared_experts.up_proj.weight": (torch.randn((shared_inter, hidden), dtype=torch.float32, generator=gen) * 0.05).bfloat16(),
        f"{prefix}.shared_experts.down_proj.weight": (torch.randn((hidden, shared_inter), dtype=torch.float32, generator=gen) * 0.05).bfloat16(),
    }
    torch.manual_seed(91)
    source = torch.randn((tokens, hidden), device="cuda", dtype=torch.bfloat16) * 0.25
    latent_calib = F.linear(source.cpu(), tensors[f"{prefix}.fc1_latent_proj.weight"])
    up_input_scale = max(float(latent_calib.float().abs().max().item()) / (448.0 * 6.0), 1e-6)
    for e in range(num_experts):
        w_up_q = torch.randint(0, 256, (inter, latent // 2), dtype=torch.uint8, generator=gen)
        w_up_s = torch.randint(48, 72, (inter, latent // 16), dtype=torch.uint8, generator=gen).view(torch.float8_e4m3fn)
        w_up_g = torch.tensor([0.02], dtype=torch.float32)
        w_up_deq = decode_nvfp4(w_up_q.cuda(), w_up_s.cuda(), w_up_g.cuda().reshape(())).bfloat16().cpu()
        act_calib = F.linear(latent_calib, w_up_deq).relu().square()
        down_input_scale = max(float(act_calib.float().abs().max().item()) / (448.0 * 6.0), 1e-6)
        tensors[f"{prefix}.experts.{e}.up_proj.weight"] = w_up_q
        tensors[f"{prefix}.experts.{e}.up_proj.weight_scale"] = w_up_s
        tensors[f"{prefix}.experts.{e}.up_proj.weight_scale_2"] = w_up_g
        tensors[f"{prefix}.experts.{e}.up_proj.input_scale"] = torch.tensor([up_input_scale], dtype=torch.float32)
        tensors[f"{prefix}.experts.{e}.down_proj.weight"] = torch.randint(
            0, 256, (latent, inter // 2), dtype=torch.uint8, generator=gen,
        )
        tensors[f"{prefix}.experts.{e}.down_proj.weight_scale"] = torch.randint(
            48, 72, (latent, inter // 16), dtype=torch.uint8, generator=gen,
        ).view(torch.float8_e4m3fn)
        tensors[f"{prefix}.experts.{e}.down_proj.weight_scale_2"] = torch.tensor([0.02], dtype=torch.float32)
        tensors[f"{prefix}.experts.{e}.down_proj.input_scale"] = torch.tensor([down_input_scale], dtype=torch.float32)
    save_file(tensors, ckpt_dir / "model.safetensors")

    manifest = inspect_nemotron_checkpoint(ckpt_dir)
    with NemotronWeightLoader(
        manifest, "cuda:0", shard=TensorParallelShard(0, 1),
        expert_scale_compression=compression,
    ) as loader:
        weights, config = loader.load_layer(0), loader.config
        scale_scratch = loader.scale_scratch

    assert weights["experts"].has_csf_blocks is (compression == "csf")
    assert len(scale_scratch) == (2 if compression == "csf" else 0)

    staged = torch.empty_like(source)
    count = torch.tensor([tokens], device="cuda", dtype=torch.int32)
    # Baseline non-TC NVFP4 execution on native scales for tight cross-kernel parity.
    baseline_cfg = fused_moe.MoeDecodeConfig(
        backend="micro",
        route_planner="internal",
        max_active_clusters=None,
        dynamic_tile_m=None,
        dynamic_route_mode=None,
        nvfp4_decode_tc=False,
        csf_inline_scales=False,
    )
    orig_plan_execution = fused_moe.plan_execution
    monkeypatch.setattr(
        fused_moe,
        "plan_execution",
        lambda *args, **kwargs: orig_plan_execution(*args, **{**kwargs, "override": baseline_cfg}),
    )
    with NemotronWeightLoader(
        manifest, "cuda:0", shard=TensorParallelShard(0, 1),
        expert_scale_compression=None,
    ) as loader:
        baseline_weights = loader.load_layer(0)
    with PreparationSession(device="cuda:0", autotune=False) as base_session:
        base_arena = ScratchArena("cuda:0", overlap=False)
        base_block = PreparedLatentMoE(
            baseline_weights, source.clone(), config, 0, session=base_session, name="moe_nvfp4_base",
            workspace=base_arena, num_valid_tokens=count,
        )
        base_block.functional(session=base_session)
        base_arena.finalize()
        baseline_out = base_block(source, SimpleNamespace(live_counts=count)).clone()
    del baseline_weights

    decode_tc_cfg = fused_moe.MoeDecodeConfig(
        backend="micro",
        route_planner="internal",
        max_active_clusters=None,
        dynamic_tile_m=None,
        dynamic_route_mode=None,
        nvfp4_decode_tc=True,
        csf_inline_scales=inline_csf,
    )
    monkeypatch.setattr(
        fused_moe,
        "plan_execution",
        lambda *args, **kwargs: orig_plan_execution(*args, **{**kwargs, "override": decode_tc_cfg}),
    )
    with PreparationSession(device="cuda:0", autotune=False) as session:
        arena = ScratchArena("cuda:0", overlap=False)
        block = PreparedLatentMoE(
            weights, staged, config, 0, session=session, name="moe_nvfp4_relu2",
            workspace=arena, num_valid_tokens=count,
        )
        assert block.experts.plan.query.activation == "relu2"
        assert block.experts.plan.query.quant_mode == "nvfp4"
        block.functional(session=session)
        arena.finalize()
        assert block.experts.plan.override.nvfp4_decode_tc is True
        assert block.experts.plan.override.csf_inline_scales is inline_csf

        metadata = SimpleNamespace(live_counts=count)
        ids_readback = torch.empty((tokens, top_k), device="cuda", dtype=torch.int32)
        weights_readback = torch.empty((tokens, top_k), device="cuda", dtype=torch.float32)
        block.router = RouterReadback(block.router, ids_readback, weights_readback)
        actual = torch.empty_like(source)
        operation = partial(_forward_with_reuse, block, source, staged, arena, actual, metadata)
        artifact_path = tmp_path / f"moe_nvfp4_{compression}_{int(inline_csf)}.bin"
        with CompilePool(source.device) as compiler:
            compiler.submit(operation, artifact_path).result()
        with artifact_path.open("rb") as file:
            artifact = torch.compiler.load_compiled_function(file)
        forward = lambda: artifact(operation)
        forward()
        session.freeze()
        graph = torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(graph):
            forward()
        gc.collect()
        torch.cuda.synchronize()
        allocated = torch.cuda.memory_stats()["allocation.all.allocated"]
        for _ in range(3):
            graph.replay()
        torch.cuda.synchronize()
        assert torch.cuda.memory_stats()["allocation.all.allocated"] == allocated
        assert torch.isfinite(actual).all()

        # Pure PyTorch dequantized NVFP4 ReLU^2 reference.
        scores = (source.float() @ weights["router"].float().T).sigmoid()
        ids = (scores + weights["correction"].float()).topk(top_k, dim=-1).indices
        route_weights = scores.gather(1, ids)
        route_weights = route_weights / route_weights.sum(-1, keepdim=True)
        latent_ref = F.linear(source, tensors[f"{prefix}.fc1_latent_proj.weight"].cuda())
        total = torch.zeros_like(latent_ref, dtype=torch.float32)
        for expert in ids.unique().tolist():
            rows, cols = torch.where(ids == expert)
            w_up = decode_nvfp4(
                tensors[f"{prefix}.experts.{expert}.up_proj.weight"].cuda(),
                tensors[f"{prefix}.experts.{expert}.up_proj.weight_scale"].cuda(),
                tensors[f"{prefix}.experts.{expert}.up_proj.weight_scale_2"].cuda().reshape(()),
            ).bfloat16()
            w_down = decode_nvfp4(
                tensors[f"{prefix}.experts.{expert}.down_proj.weight"].cuda(),
                tensors[f"{prefix}.experts.{expert}.down_proj.weight_scale"].cuda(),
                tensors[f"{prefix}.experts.{expert}.down_proj.weight_scale_2"].cuda().reshape(()),
            ).bfloat16()
            act_h = F.linear(latent_ref[rows], w_up).relu().square()
            down = F.linear(act_h, w_down)
            total.index_add_(0, rows, down.float() * route_weights[rows, cols, None])
        routed_ref = F.linear(total.bfloat16(), tensors[f"{prefix}.fc2_latent_proj.weight"].cuda())
        shared_ref = F.linear(
            F.linear(source, tensors[f"{prefix}.shared_experts.up_proj.weight"].cuda()).relu().square(),
            tensors[f"{prefix}.shared_experts.down_proj.weight"].cuda(),
        )
        expected = routed_ref + shared_ref
        cos_base = F.cosine_similarity(actual.float().flatten(), baseline_out.float().flatten(), dim=0).item()
        rel_base = ((actual.float() - baseline_out.float()).norm() / baseline_out.float().norm()).item()
        assert cos_base > 0.9999, f"NVFP4 ReLU^2 decode_tc vs baseline micro cos={cos_base:.6f}"
        assert rel_base < 0.01, f"NVFP4 ReLU^2 decode_tc vs baseline micro rel={rel_base:.5f}"
        err = (actual.float() - expected.float()).norm() / expected.float().norm()
        cos_ref = F.cosine_similarity(actual.float().flatten(), expected.float().flatten(), dim=0).item()
        assert cos_ref > 0.985 and err < 0.18, (
            f"NVFP4 ReLU^2 decode_tc (csf={compression}, inline={inline_csf}) "
            f"cos={cos_ref:.4f}, err={err.item():.4f}"
        )

        complete = actual.clone()
        for live in (tokens // 2, 0, tokens):
            count.fill_(live)
            graph.replay()
            torch.cuda.synchronize()
            if live:
                torch.testing.assert_close(actual[:live], complete[:live], rtol=0.01, atol=0.002)
            assert torch.all(ids_readback[live:] == -1)
            assert torch.count_nonzero(weights_readback[live:]) == 0

    # Verify loader rejects CSF when a MoE layer uses non-NVFP4-A4 (W4A16_NVFP4) experts on CUDA.
    a16_dir = tmp_path / "ckpt_a16"
    a16_dir.mkdir()
    (a16_dir / "config.json").write_text(json.dumps(raw_cfg))
    (a16_dir / "hf_quant_config.json").write_text(json.dumps({
        "producer": {"name": "modelopt"},
        "quantization": {
            "quant_algo": "MIXED_PRECISION",
            "kv_cache_quant_algo": None,
            "quantized_layers": {
                f"{prefix}.experts.0.up_proj": {"quant_algo": "W4A16_NVFP4", "group_size": 16},
            },
        },
    }))
    save_file(tensors, a16_dir / "model.safetensors")
    a16_manifest = inspect_nemotron_checkpoint(a16_dir)
    with pytest.raises(ValueError, match="requires NVFP4 A4 routed experts"):
        with NemotronWeightLoader(
            a16_manifest, "cuda:0", shard=TensorParallelShard(0, 1),
            expert_scale_compression="csf",
        ) as loader:
            loader.load_layer(0)
