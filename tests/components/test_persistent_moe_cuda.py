# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM120/SM121 GPU parity, torch.compile, and CUDA-graph replay tests for PreparedPersistentMoeLayer."""

from __future__ import annotations

import os

import numpy as np
import pytest
import torch
from b12x._lib.runtime_control import kernel_resolution_guard
from b12x.gemm.blockscaled import pack_weight
from b12x.loader._csf_blocks import export_csf_blocks
from b12x.moe import fused_moe, persistent

from hyperflare_recipes.components.linear import UnquantizedProjection
from hyperflare_recipes.components.mlp import MLPScratch, PreparedMLP
from hyperflare_recipes.components.moe import PreparedRouter, PreparedRoutedExperts, RouterScratch
from hyperflare_recipes.components.persistent_moe import (
    PersistentMoeWorkspace,
    PreparedPersistentMoeLayer,
)
from hyperflare_recipes.components.weights import MLPWeights
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession

pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires FLARE_RUN_CUDA_TESTS=1 and an assigned CUDA GPU",
)

HIDDEN = 5120
ROUTED_SCALE = 2.5
SWIGLU_LIMIT = 7.0


def _require_sm120() -> torch.device:
    device = torch.device("cuda:0")
    if not persistent.is_supported(device):
        pytest.skip("requires SM120/SM121 GPU supported by b12x.moe.persistent")
    return device


def _make_shared_weights(
    *, intermediate: int, device: torch.device, seed: int, down_k_alignment: int | None = None
) -> MLPWeights:
    gen = torch.Generator(device=device).manual_seed(seed)
    sh_gu_q = (
        torch.randn((2 * intermediate, HIDDEN), generator=gen, dtype=torch.bfloat16, device=device)
        * 0.05
    ).to(torch.float8_e4m3fn)
    sh_gu_s = torch.randint(
        124, 128, (2 * intermediate, HIDDEN // 32), generator=gen, dtype=torch.uint8, device=device
    )
    sh_dn_q = (
        torch.randn((HIDDEN, intermediate), generator=gen, dtype=torch.bfloat16, device=device)
        * 0.05
    ).to(torch.float8_e4m3fn)
    sh_dn_s = torch.randint(
        124, 128, (HIDDEN, intermediate // 32), generator=gen, dtype=torch.uint8, device=device
    )
    k_align = (64 if (intermediate % 128) != 0 else 128) if down_k_alignment is None else down_k_alignment
    return MLPWeights(
        gate_up=pack_weight(sh_gu_q, sh_gu_s, recipe="mxfp8"),
        down=pack_weight(sh_dn_q, sh_dn_s, recipe="mxfp8", k_alignment=k_align),
    )


def _make_csf_scales(
    num_experts: int, rows: int, cols: int, *, seed: int, device: torch.device
) -> tuple[fused_moe.CsfBlockPlanes, torch.Tensor]:
    rng = np.random.default_rng(seed)
    fixed, exceptions, grids = [], [], []
    for e in range(num_experts):
        bases = rng.integers(123, 127, rows, dtype=np.uint8)
        bits = rng.integers(0, 2, (rows, cols), dtype=np.uint8)
        logical = bases[:, None] + bits
        pos_list = [np.arange(0, rows * cols, 211, dtype=np.uint32)]
        if e < 8:
            ov_rows = np.arange(0, 40, dtype=np.uint32)
            ov_cols = (ov_rows % 4).astype(np.uint32)
            pos_list.append(ov_rows * cols + ov_cols)
        positions = np.unique(np.concatenate(pos_list)).astype(np.uint32)
        values = rng.integers(121, 128, len(positions), dtype=np.uint32)
        logical.ravel()[positions] = values
        selectors = np.packbits(bits, axis=1, bitorder="little")
        fixed.append(
            torch.from_numpy(
                np.concatenate((bases.reshape(-1, 16), selectors.reshape(rows // 16, -1)), axis=1)
            )
        )
        exceptions.append(torch.from_numpy(positions | (values << 24)))
        grids.append(logical)
    planes = fused_moe.CsfBlockPlanes(
        tuple(
            export_csf_blocks(f, exc, rows=rows, columns=cols, quantization="mxfp4")
            for f, exc in zip(fixed, exceptions, strict=True)
        )
    )
    return planes, torch.from_numpy(np.stack(grids)).to(device)


def _make_w4a8_layer_weights(
    *,
    num_experts: int,
    intermediate: int,
    device: torch.device,
    seed: int,
    csf_inline: bool = False,
    w13_layout: str = "w13",
    down_k_alignment: int | None = None,
) -> dict[str, object]:
    gen = torch.Generator(device=device).manual_seed(seed)
    w13_raw = torch.randint(
        0, 256, (num_experts, 2 * intermediate, HIDDEN // 2), generator=gen, dtype=torch.uint8, device=device
    )
    w2_raw = torch.randint(
        0, 256, (num_experts, HIDDEN, intermediate // 2), generator=gen, dtype=torch.uint8, device=device
    )
    if csf_inline:
        w13_planes, w13_sf = _make_csf_scales(
            num_experts, 2 * intermediate, HIDDEN // 32, seed=seed + 100, device=device
        )
        w2_planes, w2_sf = _make_csf_scales(
            num_experts, HIDDEN, intermediate // 32, seed=seed + 200, device=device
        )
    else:
        w13_planes = w2_planes = None
        w13_sf = torch.randint(
            124, 128, (num_experts, 2 * intermediate, HIDDEN // 32), generator=gen, dtype=torch.uint8, device=device
        )
        w2_sf = torch.randint(
            124, 128, (num_experts, HIDDEN, intermediate // 32), generator=gen, dtype=torch.uint8, device=device
        )

    plan = fused_moe.plan_weights(
        source=fused_moe.PackedSource(format="fp4_e8m0_k32", w13_layout=w13_layout),
        activation=fused_moe.ActivationSpec(
            mode="a8",
            nonlinearity="silu",
            io_dtype=torch.bfloat16,
            swiglu_limit=SWIGLU_LIMIT,
        ),
        geometry=fused_moe.MoEGeometry(
            num_experts=num_experts, hidden_size=HIDDEN, intermediate_size=intermediate
        ),
    )
    dense_experts = fused_moe.prepare_weights(
        plan=plan,
        weights=fused_moe.PackedWeights(
            w13=w13_raw.clone(),
            w2=w2_raw.clone(),
            w13_block_scales=w13_sf.view(torch.float8_e8m0fnu).clone(),
            w2_block_scales=w2_sf.view(torch.float8_e8m0fnu).clone(),
            w13_global_scales=torch.ones(num_experts, dtype=torch.float32, device=device),
            w2_global_scales=torch.ones(num_experts, dtype=torch.float32, device=device),
        ),
    )
    if csf_inline:
        assert w13_planes is not None and w2_planes is not None
        experts = fused_moe.prepare_weights(
            plan=plan,
            weights=fused_moe.Mxfp4CsfWeights(
                w13=w13_raw.clone(),
                w2=w2_raw.clone(),
                w13_scales=w13_planes,
                w2_scales=w2_planes,
                w13_scale_scratch=torch.empty_like(dense_experts.w1_blockscale).view(torch.uint8),
                w2_scale_scratch=torch.empty_like(dense_experts.w2_blockscale).view(torch.uint8),
            ),
        )
    else:
        experts = dense_experts

    shared = _make_shared_weights(
        intermediate=intermediate, device=device, seed=seed + 1, down_k_alignment=down_k_alignment
    )
    router = (
        torch.randn((num_experts, HIDDEN), generator=gen, dtype=torch.bfloat16, device=device) * 0.05
    ).contiguous()
    cb = (torch.randn((num_experts,), generator=gen, dtype=torch.float32, device=device) * 0.1).contiguous()
    return {
        "experts": experts,
        "dense_experts": dense_experts,
        "shared": shared,
        "router": router,
        "cb": cb,
    }


def _make_trellismx_p8_layer_weights(
    *,
    num_experts: int,
    intermediate: int,
    device: torch.device,
    seed: int,
) -> dict[str, object]:
    from b12x.moe._shared.p8.options import P8RuntimeOptions
    from b12x.moe._shared.p8.p8_coupled_scales import tensor_sha256
    from b12x.moe._shared.p8.p8_native_kernel import P8NativeTPMoE, P8TensorSource
    from b12x.moe._shared.p8.rates import (
        PAIR_MIX_INCREMENT,
        PAIR_MIX_MULTIPLIER,
        PER_EXPERT_SCHEMA_V2,
        RATE_CODE,
        RATE_TILE_U32,
    )
    from b12x.moe.fused_moe import trellismx, trellismx_p8
    from b12x.moe.fused_moe.trellismx_p8_runtime import in_tree_p8_backend

    gen = torch.Generator(device="cpu").manual_seed(seed)
    rates_order = ("k2", "k4")
    counts = {r: 0 for r in ("k2", "p25", "k3", "k4")}
    expert_rate = torch.empty(num_experts, dtype=torch.uint8)
    expert_slot = torch.empty(num_experts, dtype=torch.uint16)
    for e in range(num_experts):
        r = rates_order[e % len(rates_order)]
        expert_rate[e] = RATE_CODE[r]
        expert_slot[e] = counts[r]
        counts[r] += 1
    w13_scale = torch.randint(
        120, 124, (num_experts, 2 * intermediate, HIDDEN // 32), generator=gen, dtype=torch.int32
    ).to(torch.uint8)
    w2_scale = torch.randint(
        120, 124, (num_experts, HIDDEN, intermediate // 32), generator=gen, dtype=torch.int32
    ).to(torch.uint8)
    suh = (
        (torch.randint(0, 2, (HIDDEN,), generator=gen, dtype=torch.int32) * 2 - 1).float()
        * (0.75 + 0.5 * torch.rand((HIDDEN,), generator=gen))
    ).to(torch.float16)
    svh = (
        (torch.randint(0, 2, (HIDDEN,), generator=gen, dtype=torch.int32) * 2 - 1).float()
        * (0.75 + 0.5 * torch.rand((HIDDEN,), generator=gen))
    ).to(torch.float16)
    tensors: dict[str, torch.Tensor] = {
        "expert_rate_u8": expert_rate,
        "expert_slot_u16": expert_slot,
        "w13_scale_ue8m0": w13_scale,
        "w2_scale_ue8m0": w2_scale,
        "gate_up_suh_fp16": suh,
        "intermediate_scales_fp16": torch.ones((num_experts, 3 * intermediate), dtype=torch.float16),
        "down_svh_fp16": svh,
        "coupled_sign_draw_u8": torch.zeros(num_experts, dtype=torch.uint8),
    }
    for rate in rates_order:
        cnt = counts[rate]
        words = 2 * RATE_TILE_U32[rate]
        tensors[f"w13_trellis_{rate}"] = torch.randint(
            -32768, 32767, (2, cnt, HIDDEN // 16, intermediate // 16, words), generator=gen, dtype=torch.int16
        )
        tensors[f"w2_trellis_{rate}"] = torch.randint(
            -32768, 32767, (cnt, intermediate // 16, HIDDEN // 16, words), generator=gen, dtype=torch.int16
        )
    metadata: dict[str, str] = {
        "schema": PER_EXPERT_SCHEMA_V2,
        "layer": "0",
        "rank": "0",
        "tp_size": "2",
        "world_size": "2",
        "law": "procedural-npk",
        "alphabet": "e4m3",
        "compander_scale": "2.0",
        "scale": "ue8m0-k32",
        "pair_mix_multiplier": str(PAIR_MIX_MULTIPLIER),
        "pair_mix_increment": str(PAIR_MIX_INCREMENT),
        "rate_set": ",".join(rates_order),
        "rate_assignment_sha256": "b" * 64,
        "sha256_w13_scale_ue8m0": tensor_sha256(w13_scale),
        "sha256_w2_scale_ue8m0": tensor_sha256(w2_scale),
        "sha256_gate_up_suh_fp16": tensor_sha256(suh),
        "sha256_intermediate_scales_fp16": tensor_sha256(tensors["intermediate_scales_fp16"]),
        "sha256_down_svh_fp16": tensor_sha256(svh),
        **{f"experts_{r}": str(c) for r, c in counts.items()},
    }
    opts = P8RuntimeOptions(
        compact_scale_storage=True,
        compact_input_storage=True,
        rp2_direct_max_tokens=16,
    )
    rt = P8NativeTPMoE(
        P8TensorSource(tensors, metadata),
        device=device,
        tp_rank=0,
        world_size=2,
        layer=0,
        topk=6,
        hidden=HIDDEN,
        intermediate=intermediate,
        options=opts,
    )
    dev_payload = {k: v.to(device=device) for k, v in tensors.items()}
    base_prepared = trellismx.prepare_trellismx_experts(
        dev_payload,
        metadata,
        num_experts=num_experts,
        hidden_size=HIDDEN,
        intermediate_size=intermediate,
        top_k=6,
        device=device,
        global_intermediate_size=intermediate * 2,
        verify_sha256=False,
    )
    experts = trellismx_p8.attach_trellismx_p8_runtime(
        base_prepared, rt, backend=in_tree_p8_backend()
    )
    dev_gen = torch.Generator(device=device).manual_seed(seed + 10)
    router = (
        torch.randn((num_experts, HIDDEN), generator=dev_gen, dtype=torch.bfloat16, device=device) * 0.05
    ).contiguous()
    cb = (torch.randn((num_experts,), generator=dev_gen, dtype=torch.float32, device=device) * 0.1).contiguous()
    shared = _make_shared_weights(intermediate=intermediate, device=device, seed=seed + 20)
    return {"experts": experts, "shared": shared, "router": router, "cb": cb}


def _run_unfused_reference(
    x: torch.Tensor,
    *,
    router: torch.Tensor,
    cb: torch.Tensor,
    experts,
    shared: MLPWeights,
    top_k: int,
    num_valid_tokens: torch.Tensor | None = None,
) -> torch.Tensor:
    device = x.device
    tokens, hidden = int(x.shape[0]), int(x.shape[1])
    num_experts = int(experts.num_experts)
    intermediate = int(experts.intermediate_size)
    arena = ScratchArena(device)
    logits = torch.empty((tokens, num_experts), dtype=torch.float32, device=device)
    r_scratch = RouterScratch.allocate(tokens, device, experts=num_experts, top_k=top_k)
    routed_out = torch.empty((tokens, hidden), dtype=torch.bfloat16, device=device)
    sh_scratch = MLPScratch.allocate(tokens, hidden, intermediate, device)

    with RecordedPreparationSession(
        device=device,
        checkpoint="persistent-moe-ref",
        workload_schema="persistent-moe-ref-v1",
        numerical_policy="default",
        autotune_effort="off",
    ) as session:
        session.register_scratch(arena)
        r_proj = UnquantizedProjection(x, router, logits, session=session, name="ref.router").functional(
            session=session
        )
        r_topk = PreparedRouter(
            logits,
            r_scratch,
            session=session,
            name="ref.topk",
            score_func="sqrtsoftplus",
            renormalize=True,
            routed_scaling_factor=ROUTED_SCALE,
            correction_bias=cb,
            num_valid_tokens=num_valid_tokens,
        ).functional(session=session)
        r_exp = PreparedRoutedExperts(
            x,
            experts,
            r_scratch.ids,
            r_scratch.weights,
            routed_out,
            session=session,
            name="ref.experts",
            workspace=arena,
            router_plan=r_topk.plan,
        ).functional(session=session)
        r_sh = PreparedMLP(
            x,
            shared,
            sh_scratch.gate_up,
            sh_scratch.intermediate,
            sh_scratch.output,
            session=session,
            name="ref.shared",
            workspace=arena,
            swiglu_limit=SWIGLU_LIMIT,
            round_silu=False,
            activation_mode="auto",
        ).functional(session=session)
        session.tune(show_progress=False)

        rk = {"num_valid_tokens": num_valid_tokens} if num_valid_tokens is not None else {}
        l_out = r_proj(x)
        routes = r_topk(l_out, **rk)
        routed = r_exp(x, routes.ids, routes.weights, **rk)
        shared_out = r_sh(x)
        combined = routed + shared_out
        if num_valid_tokens is not None:
            valid_n = int(num_valid_tokens.item())
            if valid_n < tokens:
                combined = combined.clone()
                combined[valid_n:].zero_()
        torch.cuda.synchronize(device)
        return combined.clone()


def test_w4a8_w31_layout_rejected_by_persistent_moe_supports():
    device = _require_sm120()
    layer = _make_w4a8_layer_weights(
        num_experts=128,
        intermediate=576,
        device=device,
        seed=5,
        csf_inline=False,
        w13_layout="w31",
    )
    assert not PreparedPersistentMoeLayer.supports(
        device,
        tokens=4,
        hidden=HIDDEN,
        intermediate=576,
        num_experts=128,
        top_k=3,
        score_func="sqrtsoftplus",
        experts=layer["experts"],
        shared=layer["shared"],
        router=layer["router"],
        correction_bias=layer["cb"],
    )


@pytest.mark.parametrize(
    "num_experts,top_k,intermediate,tokens,csf_inline,down_k_alignment",
    [
        (384, 6, 576, 4, False, None),
        (384, 6, 576, 4, False, 128),  # padded sh_dn_k_stride=640
        (384, 6, 576, 4, True, None),
        (384, 6, 768, 8, False, None),
        (384, 6, 768, 8, True, None),
        (128, 3, 576, 4, False, None),
    ],
)
def test_w4a8_persistent_moe_parity_compile_and_graph_replay(
    num_experts: int,
    top_k: int,
    intermediate: int,
    tokens: int,
    csf_inline: bool,
    down_k_alignment: int | None,
):
    device = _require_sm120()
    layer = _make_w4a8_layer_weights(
        num_experts=num_experts,
        intermediate=intermediate,
        device=device,
        seed=100 + num_experts + intermediate + int(csf_inline) + (down_k_alignment or 0),
        csf_inline=csf_inline,
        down_k_alignment=down_k_alignment,
    )
    gen = torch.Generator(device=device).manual_seed(42 + tokens)
    x = (torch.randn((tokens, HIDDEN), generator=gen, dtype=torch.bfloat16, device=device) * 0.25).contiguous()
    num_valid = torch.tensor([tokens], dtype=torch.int32, device=device)
    ref_full = _run_unfused_reference(
        x,
        router=layer["router"],
        cb=layer["cb"],
        experts=layer["dense_experts"],
        shared=layer["shared"],
        top_k=top_k,
        num_valid_tokens=num_valid,
    )

    arena = ScratchArena(device)
    pws = PersistentMoeWorkspace(device=device)
    out_tpl = torch.empty_like(x)
    with RecordedPreparationSession(
        device=device,
        checkpoint="persistent-w4a8",
        workload_schema="persistent-w4a8-v1",
        numerical_policy="default",
        autotune_effort="off",
    ) as session:
        session.register_scratch(arena)
        layer0 = PreparedPersistentMoeLayer(
            x,
            router=layer["router"],
            correction_bias=layer["cb"],
            experts=layer["experts"],
            shared=layer["shared"],
            output=out_tpl,
            top_k=top_k,
            score_func="sqrtsoftplus",
            routed_scaling_factor=ROUTED_SCALE,
            swiglu_limit=SWIGLU_LIMIT,
            num_valid_tokens=num_valid,
            session=session,
            name="test.w4a8.l0",
            workspace=arena,
            persistent_workspace=pws,
        ).functional(session=session)
        # Second serialized layer sharing the exact same PersistentMoeWorkspace.
        layer1 = PreparedPersistentMoeLayer(
            x,
            router=layer["router"],
            correction_bias=layer["cb"],
            experts=layer["experts"],
            shared=layer["shared"],
            output=out_tpl,
            top_k=top_k,
            score_func="sqrtsoftplus",
            routed_scaling_factor=ROUTED_SCALE,
            swiglu_limit=SWIGLU_LIMIT,
            num_valid_tokens=num_valid,
            session=session,
            name="test.w4a8.l1",
            workspace=arena,
            persistent_workspace=pws,
        ).functional(session=session)
        session.tune(show_progress=False)

        assert layer0.ws is layer1.ws

        def _forward(inp: torch.Tensor, valid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            y0 = layer0(inp, num_valid_tokens=valid)
            y1 = layer1(inp, num_valid_tokens=valid)
            return y0, y1

        compiled = torch.compile(_forward, fullgraph=True)

        with kernel_resolution_guard("test_w4a8_persistent_moe"):
            y0_eager, y1_eager = _forward(x, num_valid)
            torch.cuda.synchronize(device)
            assert torch.equal(y0_eager, y1_eager)

            y0_comp, y1_comp = compiled(x, num_valid)
            torch.cuda.synchronize(device)
            assert torch.equal(y0_comp, y0_eager)
            assert torch.equal(y1_comp, y1_eager)

            # Capture CUDA graph over both serialized layers and replay with zero allocation.
            g_in = x.clone()
            g_valid = num_valid.clone()
            g_out0 = torch.empty_like(x)
            g_out1 = torch.empty_like(x)
            graph = torch.cuda.CUDAGraph()
            with session.capture(), torch.cuda.graph(graph):
                r0, r1 = _forward(g_in, g_valid)
                g_out0.copy_(r0)
                g_out1.copy_(r1)
            g_out0.zero_()
            g_out1.zero_()
            alloc_before = torch.cuda.memory_allocated(device)
            graph.replay()
            torch.cuda.synchronize(device)
            assert torch.cuda.memory_allocated(device) == alloc_before
            assert torch.equal(g_out0, y0_eager)
            assert torch.equal(g_out1, y1_eager)

            # Mutate num_valid_tokens in place without recapture; padded suffix must be zero.
            if tokens > 2:
                g_valid.fill_(tokens - 2)
                graph.replay()
                torch.cuda.synchronize(device)
                assert float(g_out0[tokens - 2 :].abs().max().item()) == 0.0
                assert torch.equal(g_out0[: tokens - 2], y0_eager[: tokens - 2])

    cos = torch.nn.functional.cosine_similarity(
        y0_eager.float().reshape(-1), ref_full.float().reshape(-1), dim=0
    ).item()
    assert cos > 0.998, f"W4A8 persistent MoE parity too low: {cos}"


@pytest.mark.parametrize("intermediate,tokens", [(1152, 4), (1152, 24), (2304, 4)])
def test_trellismx_p8_persistent_moe_parity_compile_and_graph_replay(intermediate: int, tokens: int):
    device = _require_sm120()
    layer = _make_trellismx_p8_layer_weights(
        num_experts=384,
        intermediate=intermediate,
        device=device,
        seed=700 + intermediate + tokens,
    )
    gen = torch.Generator(device=device).manual_seed(900 + tokens)
    x = (torch.randn((tokens, HIDDEN), generator=gen, dtype=torch.bfloat16, device=device) * 0.25).contiguous()
    ref = _run_unfused_reference(
        x,
        router=layer["router"],
        cb=layer["cb"],
        experts=layer["experts"],
        shared=layer["shared"],
        top_k=6,
    )

    arena = ScratchArena(device)
    pws = PersistentMoeWorkspace(device=device)
    out_tpl = torch.empty_like(x)
    with RecordedPreparationSession(
        device=device,
        checkpoint="persistent-trellismx",
        workload_schema="persistent-trellismx-v1",
        numerical_policy="default",
        autotune_effort="off",
    ) as session:
        session.register_scratch(arena)
        mod = PreparedPersistentMoeLayer(
            x,
            router=layer["router"],
            correction_bias=layer["cb"],
            experts=layer["experts"],
            shared=layer["shared"],
            output=out_tpl,
            top_k=6,
            score_func="sqrtsoftplus",
            routed_scaling_factor=ROUTED_SCALE,
            swiglu_limit=SWIGLU_LIMIT,
            session=session,
            name="test.trellismx.l0",
            workspace=arena,
            persistent_workspace=pws,
        ).functional(session=session)
        session.tune(show_progress=False)

        assert mod.backend == "trellismx_p8"

        def _forward(inp: torch.Tensor) -> torch.Tensor:
            return mod(inp)

        compiled = torch.compile(_forward, fullgraph=True)

        with kernel_resolution_guard("test_trellismx_persistent_moe"):
            eager_out = _forward(x)
            torch.cuda.synchronize(device)

            comp_out = compiled(x)
            torch.cuda.synchronize(device)
            comp_cos = torch.nn.functional.cosine_similarity(
                comp_out.float().reshape(-1), eager_out.float().reshape(-1), dim=0
            ).item()
            assert comp_cos > 0.99999

            # Capture CUDA graph and replay with original and mutated inputs.
            g_in = x.clone()
            g_out = torch.empty_like(x)
            graph = torch.cuda.CUDAGraph()
            with session.capture(), torch.cuda.graph(graph):
                g_out.copy_(_forward(g_in))
            g_out.zero_()
            alloc_before = torch.cuda.memory_allocated(device)
            graph.replay()
            torch.cuda.synchronize(device)
            assert torch.cuda.memory_allocated(device) == alloc_before
            graph_cos = torch.nn.functional.cosine_similarity(
                g_out.float().reshape(-1), eager_out.float().reshape(-1), dim=0
            ).item()
            assert graph_cos > 0.99999
            torch.testing.assert_close(g_out.float(), eager_out.float(), rtol=2e-2, atol=2e-2)

            g_in.copy_(
                (torch.randn((tokens, HIDDEN), generator=gen, dtype=torch.bfloat16, device=device) * 0.25).contiguous()
            )
            graph.replay()
            torch.cuda.synchronize(device)
            assert not torch.equal(g_out, eager_out)

    cos = torch.nn.functional.cosine_similarity(
        eager_out.float().reshape(-1), ref.float().reshape(-1), dim=0
    ).item()
    assert cos > 0.999, f"TrellisMX P8 persistent MoE parity too low: {cos}"


def test_persistent_moe_autotune_benchmarks_w4a8_and_trellismx(tmp_path):
    device = _require_sm120()
    tokens = 4
    gen = torch.Generator(device=device).manual_seed(1234)
    x = (torch.randn((tokens, HIDDEN), generator=gen, dtype=torch.bfloat16, device=device) * 0.25).contiguous()

    # Exercise _benchmark_w4a8 with autotune_effort="default".
    w4a8_layer = _make_w4a8_layer_weights(
        num_experts=128, intermediate=576, device=device, seed=31, csf_inline=False
    )
    arena = ScratchArena(device)
    pws = PersistentMoeWorkspace(device=device)
    with RecordedPreparationSession(
        device=device,
        checkpoint=f"persistent-autotune-w4a8-{tmp_path.name}",
        workload_schema="persistent-autotune-v1",
        numerical_policy="default",
        autotune_effort="default",
    ) as session:
        session.register_scratch(arena)
        mod = PreparedPersistentMoeLayer(
            x,
            router=w4a8_layer["router"],
            correction_bias=w4a8_layer["cb"],
            experts=w4a8_layer["experts"],
            shared=w4a8_layer["shared"],
            output=torch.empty_like(x),
            top_k=3,
            score_func="sqrtsoftplus",
            routed_scaling_factor=ROUTED_SCALE,
            swiglu_limit=SWIGLU_LIMIT,
            session=session,
            name="autotune.w4a8",
            workspace=arena,
            persistent_workspace=pws,
        ).functional(session=session)
        report = session.tune(show_progress=False)
        assert report["benchmarked_candidates"] > 0
        out_w4a8 = mod(x)
        torch.cuda.synchronize(device)
        assert torch.isfinite(out_w4a8).all()
        pws.reset()
        assert int(pws.workspace.sum().item()) == 0

    # Exercise _benchmark_pre and _benchmark_post with dependencies=(f"{name}.p8",).
    tmx_layer = _make_trellismx_p8_layer_weights(
        num_experts=384, intermediate=1152, device=device, seed=37
    )
    arena2 = ScratchArena(device)
    pws2 = PersistentMoeWorkspace(device=device)
    with RecordedPreparationSession(
        device=device,
        checkpoint=f"persistent-autotune-tmx-{tmp_path.name}",
        workload_schema="persistent-autotune-tmx-v1",
        numerical_policy="default",
        autotune_effort="default",
    ) as session2:
        session2.register_scratch(arena2)
        mod2 = PreparedPersistentMoeLayer(
            x,
            router=tmx_layer["router"],
            correction_bias=tmx_layer["cb"],
            experts=tmx_layer["experts"],
            shared=tmx_layer["shared"],
            output=torch.empty_like(x),
            top_k=6,
            score_func="sqrtsoftplus",
            routed_scaling_factor=ROUTED_SCALE,
            swiglu_limit=SWIGLU_LIMIT,
            session=session2,
            name="autotune.tmx",
            workspace=arena2,
            persistent_workspace=pws2,
        ).functional(session=session2)
        session2.tune(show_progress=False)
        out_tmx = mod2(x)
        torch.cuda.synchronize(device)
        assert torch.isfinite(out_tmx).all()
        pws2.reset()
        assert int(pws2.workspace.sum().item()) == 0
        assert int(pws2.p8_scratch.sum().item()) == 0
