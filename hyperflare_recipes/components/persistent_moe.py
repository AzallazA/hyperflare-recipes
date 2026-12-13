# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared persistent SM120/SM121 MoE FFN execution (W4A8 and TrellisMX P8)."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import partial

import torch
from b12x.gemm.blockscaled import MXFP8LinearWeight
from b12x.moe import fused_moe, persistent
from b12x.moe.fused_moe.trellismx_p8 import trellismx_p8_attachment
from b12x.preparation import PreparationSession, PreparedCall
from b12x.preparation.types import require_prepared
from b12x.quantization import mxfp8

from hyperflare_recipes.components.moe import RouterScratch
from hyperflare_recipes.components.weights import MLPWeights
from hyperflare_recipes.fixtures import fused_moe as moe_fixtures
from ignition.preparation.persistent import persistent_zeros
from ignition.preparation.scratch import ScratchArena, prime_owners
from ignition.preparation.tensor_metadata import record_numeric_tensor
from ignition.preparation.tuning import benchmark_resource, declare, register_finalizer

_ALLOWED_SH_DN_K_STRIDES: dict[int, tuple[int, ...]] = {
    576: (576, 640),
    768: (768, 896),
    1152: (1152, 1280),
    2304: (2304, 2432),
}


def _w4a8_planes(experts) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, bool] | None:
    """Return ``(w13_rp, w13_sfb, w2_rp, w2_sfb, csf_inline)`` for compatible W4A8 MXFP4 experts."""
    if not isinstance(experts, fused_moe.PreparedExperts):
        return None
    if getattr(experts, "_is_offloaded_layer_scales", False):
        return None
    if trellismx_p8_attachment(experts) is not None:
        return None
    source_spec = getattr(getattr(experts, "plan", None), "source", None)
    if source_spec is None:
        return None
    if getattr(source_spec, "format", None) != "fp4_e8m0_k32":
        return None
    # Persistent W4A8 kernels assume [up, gate] ("w13") routed FC1 order.
    if getattr(source_spec, "w13_layout", None) != "w13":
        return None
    representation = getattr(experts, "representation", None)
    rep = None if representation is None else getattr(representation, "value", None)
    if rep is None:
        return None
    w13_rp = getattr(rep, "w13_rp", None)
    w2_rp = getattr(rep, "w2_rp", None)
    if not isinstance(w13_rp, torch.Tensor) or not isinstance(w2_rp, torch.Tensor):
        return None
    expected_n64 = (int(experts.intermediate_size) % 128) != 0
    if bool(getattr(rep, "n64_repack", False)) != expected_n64:
        return None
    if experts.has_csf_blocks:
        csf_dec = getattr(experts, "nvfp4_csf", None)
        first_scales = None if csf_dec is None else getattr(csf_dec.first, "scales", None)
        second_scales = None if csf_dec is None else getattr(csf_dec.second, "scales", None)
        w13_sfb = None if first_scales is None else getattr(first_scales, "storage", None)
        w2_sfb = None if second_scales is None else getattr(second_scales, "storage", None)
        if not isinstance(w13_sfb, torch.Tensor) or not isinstance(w2_sfb, torch.Tensor):
            return None
        return (w13_rp, w13_sfb, w2_rp, w2_sfb, True)
    w13_sfb = getattr(rep, "w13_sfb", None)
    w2_sfb = getattr(rep, "w2_sfb", None)
    if not isinstance(w13_sfb, torch.Tensor) or not isinstance(w2_sfb, torch.Tensor):
        return None
    return (w13_rp, w13_sfb, w2_rp, w2_sfb, False)


def _shared_mxfp8_planes(
    shared: MLPWeights,
    *,
    hidden: int,
    intermediate: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Return ``(sh_gu_vals, sh_gu_scale_u8, sh_dn_vals, sh_dn_scale_u8)`` when compatible."""
    if not isinstance(shared, MLPWeights):
        return None
    gate_up = shared.gate_up
    down = shared.down
    if not isinstance(gate_up, MXFP8LinearWeight) or not isinstance(down, MXFP8LinearWeight):
        return None
    gu_w = getattr(gate_up, "weight", None)
    dn_w = getattr(down, "weight", None)
    if not isinstance(gu_w, mxfp8.MXFP8Rows) or not isinstance(dn_w, mxfp8.MXFP8Rows):
        return None
    if (
        gate_up.in_features != hidden
        or gate_up.out_features != 2 * intermediate
        or down.in_features != intermediate
        or down.out_features != hidden
    ):
        return None
    allowed_k = _ALLOWED_SH_DN_K_STRIDES.get(int(intermediate))
    if allowed_k is None:
        return None
    if (
        gu_w.values.device != device
        or dn_w.values.device != device
        or tuple(gu_w.values.shape) != (2 * intermediate, hidden)
        or not gu_w.values.is_contiguous()
        or dn_w.values.ndim != 2
        or dn_w.values.shape[0] != hidden
        or int(dn_w.values.shape[1]) not in allowed_k
        or not dn_w.values.is_contiguous()
    ):
        return None
    # Contiguous uint8 scale storage shares the exact scale_mma address while staying Dynamo-safe.
    sh_gu_scale = mxfp8.dense_scale_storage(gu_w.scale_mma)
    sh_dn_scale = mxfp8.dense_scale_storage(dn_w.scale_mma)
    return (gu_w.values, sh_gu_scale, dn_w.values, sh_dn_scale)


def _record_persistent_weights(
    *,
    router: torch.Tensor,
    correction_bias: torch.Tensor,
    vision_correction_bias: torch.Tensor | None,
    shared: MLPWeights,
    sh_gu_scale: torch.Tensor,
    sh_dn_scale: torch.Tensor,
    experts,
    w4a8_planes: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, bool] | None,
    workspace: torch.Tensor,
    p8_scratch: torch.Tensor | None,
) -> None:
    """Register every persistent weight, scale, and barrier buffer for core export."""
    for tensor in (
        router,
        correction_bias,
        vision_correction_bias,
        shared.gate_up.weight.values,
        shared.gate_up.weight.scale_mma,
        sh_gu_scale,
        shared.down.weight.values,
        shared.down.weight.scale_mma,
        sh_dn_scale,
        workspace,
        p8_scratch,
    ):
        if tensor is not None:
            record_numeric_tensor(tensor)

    if w4a8_planes is not None:
        w13_rp, w13_sfb, w2_rp, w2_sfb, _ = w4a8_planes
        for tensor in (w13_rp, w13_sfb, w2_rp, w2_sfb):
            record_numeric_tensor(tensor)
        return

    for field in (
        "w1_fp4",
        "w2_fp4",
        "w1_blockscale",
        "w2_blockscale",
        "w1_alphas",
        "w2_alphas",
        "a1_gscale",
        "a2_gscale",
    ):
        tensor = getattr(experts, field, None)
        if tensor is not None:
            record_numeric_tensor(tensor)
    representation = getattr(experts, "representation", None)
    if representation is not None:
        payload = representation.value
        for field in (
            "w13_scale",
            "w2_scale",
            "w13_sfb",
            "w2_sfb",
            "gate_suh",
            "up_suh",
            "intermediate_rotations",
            "intermediate_sign_table",
            "intermediate_sign_patterns",
            "down_svh",
            "fc1_trellis_pair_modes",
            "fc2_trellis_pair_modes",
        ):
            tensor = getattr(payload, field, None)
            if tensor is not None:
                record_numeric_tensor(tensor)
        if getattr(payload, "trellis", None) is not None:
            from b12x.quantization import (
                lut_e4m3_direct_table_resident,
                lut_e4m3_value_table_resident,
            )

            for lut in (
                lut_e4m3_direct_table_resident(experts.device),
                lut_e4m3_value_table_resident(experts.device),
            ):
                if lut is not None:
                    record_numeric_tensor(lut)


@dataclass
class PersistentMoeWorkspace:
    """Zero-initialized persistent barrier and scratch buffers shared across serialized layers.

    Persistent megakernels track monotonic epoch counters and self-resetting barrier
    words inside ``workspace`` (and P8 ``p8_scratch`` when running TrellisMX P8).
    Serialized layers on a single CUDA stream reserve their required byte sizes during
    declaration and share one zero-initialized allocation finalized once per capacity.
    """

    device: torch.device
    workspace_nbytes: int = 0
    p8_scratch_nbytes: int = 0
    workspace: torch.Tensor | None = None
    p8_scratch: torch.Tensor | None = None
    _p8_plans: list[object] = field(default_factory=list, repr=False)

    def reserve_workspace(self, nbytes: int) -> None:
        self.workspace_nbytes = max(self.workspace_nbytes, int(nbytes))

    def reserve_p8_scratch(self, nbytes: int) -> None:
        self.p8_scratch_nbytes = max(self.p8_scratch_nbytes, int(nbytes))

    def register_p8_plan(self, plan: object) -> None:
        if plan not in self._p8_plans:
            self._p8_plans.append(plan)

    def ensure_workspace(self, nbytes: int | None = None) -> torch.Tensor:
        if nbytes is not None:
            self.reserve_workspace(nbytes)
        required = max(1, self.workspace_nbytes)
        if self.workspace is None:
            self.workspace = persistent_zeros((required,), torch.uint8, self.device)
            record_numeric_tensor(self.workspace)
        elif self.workspace.numel() < required:
            raise RuntimeError(
                f"PersistentMoeWorkspace.workspace already allocated with {self.workspace.numel()} bytes, "
                f"cannot grow to {required} bytes after finalization"
            )
        return self.workspace

    def ensure_p8_scratch(self, nbytes: int | None = None) -> torch.Tensor:
        for plan in self._p8_plans:
            specs = plan.scratch_specs()
            if len(specs) != 1 or specs[0].dtype != torch.uint8:
                raise ValueError("persistent TrellisMX P8 requires one uint8 scratch specification")
            self.reserve_p8_scratch(int(specs[0].nbytes))
        if nbytes is not None:
            self.reserve_p8_scratch(nbytes)
        required = max(1, self.p8_scratch_nbytes)
        if self.p8_scratch is None:
            self.p8_scratch = persistent_zeros((required,), torch.uint8, self.device)
            record_numeric_tensor(self.p8_scratch)
        elif self.p8_scratch.numel() < required:
            raise RuntimeError(
                f"PersistentMoeWorkspace.p8_scratch already allocated with {self.p8_scratch.numel()} bytes, "
                f"cannot grow to {required} bytes after finalization"
            )
        return self.p8_scratch

    def reset(self) -> None:
        """Zero allocated persistent barrier and scratch buffers after warmup/capture."""
        if self.workspace is not None:
            self.workspace.zero_()
        if self.p8_scratch is not None:
            self.p8_scratch.zero_()

    def buffers(self) -> tuple[torch.Tensor, ...]:
        """Return allocated persistent buffers for export zero-range registration."""
        return tuple(buf for buf in (self.workspace, self.p8_scratch) if buf is not None)


def _trellismx_queries(
    *,
    num_experts: int,
    top_k: int,
    intermediate: int,
    max_rows: int,
    score_func: str,
    contract: dict[str, object],
) -> tuple[persistent.PersistentQuery, persistent.PersistentQuery]:
    """Construct matching Pre-FFN and Post-FFN queries for a TrellisMX P8 layer."""
    oa = persistent.default_trellismx_oa_for_intermediate(intermediate)
    pre_query = persistent.PersistentQuery(
        kind="trellismx_pre_ffn",
        mode="ffn_only",
        num_experts=num_experts,
        top_k=top_k,
        intermediate=intermediate,
        oa=oa,
        max_rows=max_rows,
        score_func=score_func,
        world_size=1,
        p8_input_mode=str(contract["p8_input_mode"]),
    )
    post_query = persistent.PersistentQuery(
        kind="trellismx_post_ffn",
        mode="ffn_only",
        num_experts=num_experts,
        top_k=top_k,
        intermediate=intermediate,
        oa=oa,
        max_rows=max_rows,
        score_func=score_func,
        world_size=1,
        fp16_route_output=bool(contract["fp16_route_output"]),
        has_shared_out=True,
    )
    return pre_query, post_query


class PreparedPersistentMoeLayer:
    """Prepared SM120/SM121 persistent MoE FFN executing routing, routed experts, and shared expert.

    Supports both MXFP4 W4A8 persistent FFN (dense and inline CSF scales) and the
    three-stage TrellisMX P8 persistent pipeline (Pre-FFN -> P8 FC1/FC2 -> Post-FFN).
    Produces one combined BF16 partial sum ``routed + shared`` per rank.
    """

    @classmethod
    def supports(
        cls,
        device,
        *,
        tokens: int,
        hidden: int,
        intermediate: int,
        num_experts: int,
        top_k: int,
        score_func: str,
        renormalize: bool = True,
        experts,
        shared: MLPWeights,
        router: torch.Tensor | None = None,
        correction_bias: torch.Tensor | None = None,
    ) -> bool:
        """Return whether the given layer geometry, weights, and device admit persistent FFN."""
        dev = torch.device(device)
        if dev.type != "cuda" or not persistent.is_supported(dev):
            return False
        if not renormalize:
            return False
        if not (isinstance(tokens, int) and not isinstance(tokens, bool) and 1 <= tokens <= 96):
            return False
        if hidden != persistent.LAYER_HIDDEN:
            return False
        if (num_experts, top_k) not in ((384, 6), (128, 3)):
            return False
        if score_func not in ("sqrtsoftplus", "sigmoid"):
            return False
        if router is not None and (
            router.device != dev
            or router.dtype != torch.bfloat16
            or tuple(router.shape) != (num_experts, hidden)
            or not router.is_contiguous()
        ):
            return False
        if correction_bias is not None and (
            correction_bias.device != dev
            or correction_bias.dtype != torch.float32
            or tuple(correction_bias.shape) != (num_experts,)
            or not correction_bias.is_contiguous()
        ):
            return False
        if _shared_mxfp8_planes(shared, hidden=hidden, intermediate=intermediate, device=dev) is None:
            return False
        if getattr(experts, "_is_offloaded_layer_scales", False):
            return False
        if not isinstance(experts, fused_moe.PreparedExperts):
            return False
        if (
            experts.num_experts != num_experts
            or experts.hidden_size != hidden
            or experts.intermediate_size != intermediate
        ):
            return False

        max_rows = persistent.resolve_layer_max_rows(tokens)
        if trellismx_p8_attachment(experts) is not None:
            if intermediate not in persistent.TRELLISMX_SUPPORTED_INTERS:
                return False
            contract = persistent.describe_p8_persistent_contract(experts, tokens)
            if contract is None or not contract["supports_prepacked_input"]:
                return False
            pre_query, post_query = _trellismx_queries(
                num_experts=num_experts,
                top_k=top_k,
                intermediate=intermediate,
                max_rows=max_rows,
                score_func=score_func,
                contract=contract,
            )
            return persistent.supports(pre_query) and persistent.supports(post_query)

        if intermediate not in persistent.LAYER_SUPPORTED_INTERS:
            return False
        planes = _w4a8_planes(experts)
        if planes is None:
            return False
        _, _, _, _, csf_inline = planes
        query = persistent.PersistentQuery(
            kind="w4a8_ffn",
            num_experts=num_experts,
            top_k=top_k,
            intermediate=intermediate,
            max_rows=max_rows,
            score_func=score_func,
            csf_inline=csf_inline,
            world_size=1,
        )
        return persistent.supports(query)

    def __init__(
        self,
        source: torch.Tensor,
        *,
        router: torch.Tensor,
        correction_bias: torch.Tensor,
        experts,
        shared: MLPWeights,
        output: torch.Tensor,
        top_k: int,
        score_func: str,
        renormalize: bool = True,
        routed_scaling_factor: float = 1.0,
        swiglu_limit: float = float("inf"),
        vision_correction_bias: torch.Tensor | None = None,
        image_mask: torch.Tensor | None = None,
        num_valid_tokens: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
        session: PreparationSession,
        name: str,
        workspace: ScratchArena | torch.Tensor | None = None,
        persistent_workspace: PersistentMoeWorkspace | None = None,
    ):
        if source.ndim != 2 or source.dtype != torch.bfloat16 or not source.is_contiguous():
            raise ValueError("persistent MoE source must be contiguous BF16 [tokens, hidden]")
        if (
            output.shape != source.shape
            or output.dtype != torch.bfloat16
            or output.device != source.device
            or not output.is_contiguous()
        ):
            raise ValueError("persistent MoE output must match source shape, device, and contiguous BF16 layout")

        tokens, hidden = int(source.shape[0]), int(source.shape[1])
        device = source.device
        num_experts = int(experts.num_experts)
        intermediate = int(experts.intermediate_size)
        if not self.supports(
            device,
            tokens=tokens,
            hidden=hidden,
            intermediate=intermediate,
            num_experts=num_experts,
            top_k=top_k,
            score_func=score_func,
            renormalize=renormalize,
            experts=experts,
            shared=shared,
            router=router,
            correction_bias=correction_bias,
        ):
            raise ValueError(
                f"persistent MoE does not support geometry tokens={tokens}, hidden={hidden}, "
                f"intermediate={intermediate}, experts={num_experts}, top_k={top_k}, "
                f"score_func={score_func!r} on {device}"
            )
        if vision_correction_bias is not None and (
            vision_correction_bias.device != device
            or vision_correction_bias.dtype != torch.float32
            or tuple(vision_correction_bias.shape) != (num_experts,)
            or not vision_correction_bias.is_contiguous()
        ):
            raise ValueError("vision_correction_bias must be contiguous FP32 [num_experts] on device")

        sh_planes = _shared_mxfp8_planes(
            shared, hidden=hidden, intermediate=intermediate, device=device
        )
        assert sh_planes is not None
        self.sh_gu_vals, self.sh_gu_scale, self.sh_dn_vals, self.sh_dn_scale = sh_planes

        self.device = device
        self.tokens = tokens
        self.hidden = hidden
        self.intermediate = intermediate
        self.num_experts = num_experts
        self.top_k = int(top_k)
        self.routed_scaling_factor = float(routed_scaling_factor)
        self.swiglu_limit = float(swiglu_limit)
        self.router = router
        self.correction_bias = correction_bias
        self.vision_correction_bias = vision_correction_bias
        self.experts = experts
        self.shared = shared
        self.source = source
        self.output = output
        self.has_image_mask = image_mask is not None
        self.has_valid_tokens = num_valid_tokens is not None
        self.has_positions = positions is not None
        self._functional = False
        self._output_layout: tuple[tuple[int, ...], tuple[int, ...], torch.dtype] | None = None

        self.persistent_workspace = (
            PersistentMoeWorkspace(device=device)
            if persistent_workspace is None
            else persistent_workspace
        )
        max_rows = persistent.resolve_layer_max_rows(tokens)
        self.is_trellismx = trellismx_p8_attachment(experts) is not None

        if self.is_trellismx:
            self.backend = "trellismx_p8"
            self._w4a8_planes = None
            contract = persistent.describe_p8_persistent_contract(experts, tokens)
            assert contract is not None and contract["supports_prepacked_input"]
            self.pre_query, self.post_query = _trellismx_queries(
                num_experts=num_experts,
                top_k=top_k,
                intermediate=intermediate,
                max_rows=max_rows,
                score_func=score_func,
                contract=contract,
            )
            self.plan = None
            self.pre_plan = persistent.plan(self.pre_query, device=device)
            self.post_plan = persistent.plan(self.post_query, device=device)
            self.p8_plan = fused_moe.plan_execution(
                experts=experts,
                capacity=fused_moe.ExecutionCapacity(max_tokens=tokens, top_k=top_k),
            )
            self.ws_nbytes = max(
                persistent.workspace_nbytes_for_query(self.pre_query),
                persistent.workspace_nbytes_for_query(self.post_query),
            )
            self.persistent_workspace.reserve_workspace(self.ws_nbytes)
            self.persistent_workspace.register_p8_plan(self.p8_plan)
            self.ws: torch.Tensor | None = None
            self.p8_scratch: torch.Tensor | None = None
            self._topk_ids: torch.Tensor | None = None
            self._topk_weights: torch.Tensor | None = None
            self._shared_out: torch.Tensor | None = None

            def _prepare_p8(state):
                scratch = torch.zeros(
                    state.scratch.scratch_specs()[0].nbytes, dtype=torch.uint8, device=device
                )
                binding = state.bind(
                    a=source,
                    topk_ids=torch.zeros((tokens, top_k), dtype=torch.int32, device=device),
                    topk_weights=torch.full(
                        (tokens, top_k), 1.0 / top_k, dtype=torch.float32, device=device
                    ),
                    output=output,
                    scratch=scratch,
                )
                return PreparedCall(
                    run=lambda: state.run(binding),
                    owners=prime_owners(workspace, scratch, binding),
                )

            # pre_plan and post_plan materialize kernels on plan setup;
            # dependencies=(f"{name}.p8",) orders P8 benchmarking before post-plan sizing.
            def _prepare_pre(state):
                del state
                return PreparedCall(run=lambda: None, owners=prime_owners(workspace))

            def _prepare_post(state):
                del state
                return PreparedCall(run=lambda: None, owners=prime_owners(workspace))

            opt_tmx_kwargs: dict[str, object] = {}
            if vision_correction_bias is not None:
                opt_tmx_kwargs["vision_correction_bias"] = vision_correction_bias
            if image_mask is not None:
                opt_tmx_kwargs["image_mask"] = image_mask
            if num_valid_tokens is not None:
                opt_tmx_kwargs["num_valid_tokens"] = torch.full_like(num_valid_tokens, tokens)
            if positions is not None:
                opt_tmx_kwargs["positions"] = positions

            def _make_tmx_bench_inputs():
                gen = torch.Generator(device=device).manual_seed(0x51A7)
                x_bench = (
                    torch.randn((tokens, hidden), generator=gen, dtype=torch.bfloat16, device=device)
                    * 0.25
                ).contiguous()
                attachment = trellismx_p8_attachment(experts)
                assert attachment is not None
                p8_state = require_prepared(self.p8_plan, "moe.decode", device)
                p8_specs = self.p8_plan.scratch_specs()
                p8_scratch_bench = torch.zeros(
                    int(p8_specs[0].nbytes), dtype=torch.uint8, device=device
                )
                views = attachment.runtime.scratch_views(
                    tokens, p8_scratch_bench, config=getattr(p8_state, "config", None)
                )
                topk_ids_bench = torch.zeros((tokens, top_k), dtype=torch.int32, device=device)
                topk_w_bench = torch.full(
                    (tokens, top_k), 1.0 / top_k, dtype=torch.float32, device=device
                )
                shared_out_bench = torch.empty((tokens, hidden), dtype=torch.bfloat16, device=device)
                out_bench = torch.empty((tokens, hidden), dtype=torch.bfloat16, device=device)
                route_dtype = torch.float16 if views["fp16_route_output"] else torch.bfloat16
                routes_bench = torch.zeros(
                    (tokens * top_k, hidden), dtype=route_dtype, device=device
                )
                return (
                    x_bench,
                    p8_scratch_bench,
                    views,
                    topk_ids_bench,
                    topk_w_bench,
                    shared_out_bench,
                    out_bench,
                    routes_bench,
                )

            def _benchmark_pre(state):
                (
                    x_bench,
                    p8_scratch_bench,
                    views,
                    topk_ids_bench,
                    topk_w_bench,
                    shared_out_bench,
                    _,
                    _,
                ) = benchmark_resource(session, ("persistent_tmx", name), _make_tmx_bench_inputs)
                ws_tmp = torch.zeros(state.workspace_nbytes, dtype=torch.uint8, device=device)
                binding = state.bind(
                    plan=self.pre_plan,
                    workspace=ws_tmp,
                    y_norm=x_bench,
                    w_router=router,
                    correction_bias=correction_bias,
                    sh_gu_vals=self.sh_gu_vals,
                    sh_gu_scale_mma=self.sh_gu_scale,
                    sh_dn_vals=self.sh_dn_vals,
                    sh_dn_scale_mma=self.sh_dn_scale,
                    gate_up_suh=views["gate_up_suh"],
                    p8_packed_a=views["packed_a"],
                    p8_scale_flat=views["scale_flat"],
                    topk_ids_out=topk_ids_bench,
                    topk_weights_out=topk_w_bench,
                    shared_out=shared_out_bench,
                    p8_rp2_stride=int(views["rp2_stride"]),
                    routed_scaling_factor=self.routed_scaling_factor,
                    swiglu_limit=self.swiglu_limit,
                    **opt_tmx_kwargs,
                )
                return PreparedCall(
                    run=lambda: state.run(binding),
                    output=shared_out_bench,
                    produce=lambda: x_bench.copy_(x_bench),
                    owners=prime_owners(workspace, ws_tmp, p8_scratch_bench, binding),
                )

            def _benchmark_post(state):
                (
                    _,
                    p8_scratch_bench,
                    views,
                    topk_ids_bench,
                    topk_w_bench,
                    shared_out_bench,
                    out_bench,
                    routes_bench,
                ) = benchmark_resource(session, ("persistent_tmx", name), _make_tmx_bench_inputs)
                ws_tmp = torch.zeros(state.workspace_nbytes, dtype=torch.uint8, device=device)
                post_opt = {
                    k: v
                    for k, v in opt_tmx_kwargs.items()
                    if k in ("num_valid_tokens", "positions")
                }
                binding = state.bind(
                    plan=self.post_plan,
                    workspace=ws_tmp,
                    routes=routes_bench,
                    topk_weights=topk_w_bench,
                    topk_ids=topk_ids_bench,
                    combined_out=out_bench,
                    down_svh=views["down_svh"] if bool(self.post_query.fp16_route_output) else None,
                    shared_out=shared_out_bench,
                    **post_opt,
                )
                return PreparedCall(
                    run=lambda: state.run(binding),
                    output=out_bench,
                    produce=lambda: routes_bench.copy_(routes_bench),
                    owners=prime_owners(workspace, ws_tmp, p8_scratch_bench, binding),
                )

            declare(
                session,
                (
                    self.p8_plan.request(
                        name=f"{name}.p8",
                        prepare_call=_prepare_p8,
                        benchmark_call=partial(
                            moe_fixtures.benchmark_call,
                            source=source,
                            experts=experts,
                            top_k=top_k,
                            session=session,
                            name=f"{name}.p8",
                            workspace=workspace,
                            allocate_router=RouterScratch.allocate,
                            router_plan=None,
                            precision={},
                            integrated_query=None,
                            output_template=output,
                            a_scales=None,
                        ),
                    ),
                    self.pre_plan.request(
                        name=f"{name}.pre",
                        prepare_call=_prepare_pre,
                        benchmark_call=_benchmark_pre,
                        dependencies=(f"{name}.p8",),
                    ),
                    self.post_plan.request(
                        name=f"{name}.post",
                        prepare_call=_prepare_post,
                        benchmark_call=_benchmark_post,
                        dependencies=(f"{name}.p8",),
                    ),
                ),
            )

            def _finalize_trellismx():
                specs = self.p8_plan.scratch_specs()
                if len(specs) != 1 or specs[0].dtype != torch.uint8:
                    raise ValueError("persistent TrellisMX P8 requires one uint8 scratch specification")
                self.ws = self.persistent_workspace.ensure_workspace(self.ws_nbytes)
                self.p8_scratch = self.persistent_workspace.ensure_p8_scratch()
                # Validate that the finalized P8 arm still satisfies the compiled Pre/Post contract.
                attachment = trellismx_p8_attachment(self.experts)
                assert attachment is not None
                p8_state = require_prepared(self.p8_plan, "moe.decode", self.device)
                views = attachment.runtime.scratch_views(
                    self.tokens, self.p8_scratch, config=getattr(p8_state, "config", None)
                )
                if not views["supports_prepacked_input"]:
                    raise RuntimeError(
                        "finalized TrellisMX P8 plan selected an arm without prepacked persistent input support"
                    )
                if views["p8_input_mode"] != self.pre_query.p8_input_mode:
                    raise RuntimeError(
                        f"finalized P8 input mode {views['p8_input_mode']!r} conflicts with "
                        f"prepared pre-FFN plan {self.pre_query.p8_input_mode!r}"
                    )
                if bool(views["fp16_route_output"]) != bool(self.post_query.fp16_route_output):
                    raise RuntimeError(
                        f"finalized P8 fp16_route_output={views['fp16_route_output']!r} conflicts with "
                        f"prepared post-FFN plan {self.post_query.fp16_route_output!r}"
                    )
                _record_persistent_weights(
                    router=self.router,
                    correction_bias=self.correction_bias,
                    vision_correction_bias=self.vision_correction_bias,
                    shared=self.shared,
                    sh_gu_scale=self.sh_gu_scale,
                    sh_dn_scale=self.sh_dn_scale,
                    experts=self.experts,
                    w4a8_planes=None,
                    workspace=self.ws,
                    p8_scratch=self.p8_scratch,
                )

            register_finalizer(session, _finalize_trellismx, workspace=workspace)
        else:
            self.backend = "w4a8_ffn"
            planes = _w4a8_planes(experts)
            assert planes is not None
            self._w4a8_planes = planes
            w13_rp, w13_sfb, w2_rp, w2_sfb, csf_inline = planes
            self.w13_rp = w13_rp
            self.w13_sfb = w13_sfb
            self.w2_rp = w2_rp
            self.w2_sfb = w2_sfb
            self.csf_inline = csf_inline
            self.query = persistent.PersistentQuery(
                kind="w4a8_ffn",
                num_experts=num_experts,
                top_k=top_k,
                intermediate=intermediate,
                max_rows=max_rows,
                score_func=score_func,
                csf_inline=csf_inline,
                world_size=1,
            )
            self.plan = persistent.plan(self.query, device=device)
            self.pre_plan = self.post_plan = self.p8_plan = None
            self.ws_nbytes = persistent.workspace_nbytes_for_query(self.query)
            self.persistent_workspace.reserve_workspace(self.ws_nbytes)
            self.ws = None
            self.p8_scratch = None
            self._topk_ids = self._topk_weights = self._shared_out = None

            opt_prepare_kwargs: dict[str, object] = {}
            if vision_correction_bias is not None:
                opt_prepare_kwargs["vision_correction_bias"] = vision_correction_bias
            if image_mask is not None:
                opt_prepare_kwargs["image_mask"] = image_mask
            if num_valid_tokens is not None:
                opt_prepare_kwargs["num_valid_tokens"] = torch.full_like(num_valid_tokens, tokens)
            if positions is not None:
                opt_prepare_kwargs["positions"] = positions

            def _prepare_w4a8(state):
                ws_tmp = torch.zeros(state.workspace_nbytes, dtype=torch.uint8, device=device)
                out_tmp = torch.empty_like(output)
                binding = state.bind(
                    plan=self.plan,
                    workspace=ws_tmp,
                    y_norm=source,
                    w_router=router,
                    correction_bias=correction_bias,
                    w13_rp=w13_rp,
                    w13_sfb=w13_sfb,
                    w2_rp=w2_rp,
                    w2_sfb=w2_sfb,
                    sh_gu_vals=self.sh_gu_vals,
                    sh_gu_scale_mma=self.sh_gu_scale,
                    sh_dn_vals=self.sh_dn_vals,
                    sh_dn_scale_mma=self.sh_dn_scale,
                    out=out_tmp,
                    routed_scaling_factor=self.routed_scaling_factor,
                    swiglu_limit=self.swiglu_limit,
                    **opt_prepare_kwargs,
                )
                return PreparedCall(
                    run=lambda: state.run(binding),
                    owners=prime_owners(workspace, ws_tmp, out_tmp, binding),
                )

            def _make_w4a8_bench_inputs():
                gen = torch.Generator(device=device).manual_seed(0x51A7)
                x_bench = (
                    torch.randn((tokens, hidden), generator=gen, dtype=torch.bfloat16, device=device)
                    * 0.25
                ).contiguous()
                out_bench = torch.empty((tokens, hidden), dtype=torch.bfloat16, device=device)
                return x_bench, out_bench

            def _benchmark_w4a8(state):
                x_bench, out_bench = benchmark_resource(
                    session, ("persistent_w4a8", name), _make_w4a8_bench_inputs
                )
                ws_tmp = torch.zeros(state.workspace_nbytes, dtype=torch.uint8, device=device)
                binding = state.bind(
                    plan=self.plan,
                    workspace=ws_tmp,
                    y_norm=x_bench,
                    w_router=router,
                    correction_bias=correction_bias,
                    w13_rp=w13_rp,
                    w13_sfb=w13_sfb,
                    w2_rp=w2_rp,
                    w2_sfb=w2_sfb,
                    sh_gu_vals=self.sh_gu_vals,
                    sh_gu_scale_mma=self.sh_gu_scale,
                    sh_dn_vals=self.sh_dn_vals,
                    sh_dn_scale_mma=self.sh_dn_scale,
                    out=out_bench,
                    routed_scaling_factor=self.routed_scaling_factor,
                    swiglu_limit=self.swiglu_limit,
                    **opt_prepare_kwargs,
                )
                return PreparedCall(
                    run=lambda: state.run(binding),
                    output=out_bench,
                    produce=lambda: x_bench.copy_(x_bench),
                    owners=prime_owners(workspace, ws_tmp, x_bench, out_bench, binding),
                )

            declare(
                session,
                (
                    self.plan.request(
                        name=name,
                        prepare_call=_prepare_w4a8,
                        benchmark_call=_benchmark_w4a8,
                    ),
                ),
            )

            def _finalize_w4a8():
                self.ws = self.persistent_workspace.ensure_workspace(self.ws_nbytes)
                _record_persistent_weights(
                    router=self.router,
                    correction_bias=self.correction_bias,
                    vision_correction_bias=self.vision_correction_bias,
                    shared=self.shared,
                    sh_gu_scale=self.sh_gu_scale,
                    sh_dn_scale=self.sh_dn_scale,
                    experts=self.experts,
                    w4a8_planes=self._w4a8_planes,
                    workspace=self.ws,
                    p8_scratch=None,
                )

            register_finalizer(session, _finalize_w4a8, workspace=workspace)

    def functional(self, *, session: PreparationSession) -> PreparedPersistentMoeLayer:
        """Allocate per-call output tensors within the traced forward while keeping persistent barriers."""
        del session
        if not self._functional:
            assert self.output is not None
            self._output_layout = (
                tuple(self.output.shape),
                self.output.stride(),
                self.output.dtype,
            )
            self.source = self.output = None
            self._topk_ids = self._topk_weights = self._shared_out = None
            self._functional = True
        return self

    def __call__(
        self,
        source: torch.Tensor,
        *,
        image_mask: torch.Tensor | None = None,
        num_valid_tokens: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if (
            source.ndim != 2
            or source.shape != (self.tokens, self.hidden)
            or source.dtype != torch.bfloat16
            or source.device != self.device
            or not source.is_contiguous()
        ):
            raise ValueError(
                f"persistent MoE expects contiguous BF16 ({self.tokens}, {self.hidden}) on {self.device}"
            )
        if image_mask is not None and not self.has_image_mask:
            raise ValueError("persistent MoE was prepared without image_mask")
        if image_mask is None and self.has_image_mask:
            raise ValueError("persistent MoE requires image_mask")
        if num_valid_tokens is not None and not self.has_valid_tokens:
            raise ValueError("persistent MoE was prepared without num_valid_tokens")
        if num_valid_tokens is None and self.has_valid_tokens:
            raise ValueError("persistent MoE requires num_valid_tokens")
        if positions is not None and not self.has_positions:
            raise ValueError("persistent MoE was prepared without positions")
        if positions is None and self.has_positions:
            raise ValueError("persistent MoE requires positions")

        if self.ws is None:
            raise RuntimeError("persistent MoE layer has not been finalized by PreparationSession")

        if self._functional:
            assert self._output_layout is not None
            shape, stride, dtype = self._output_layout
            out = torch.empty_strided(shape, stride, dtype=dtype, device=self.device)
        else:
            assert self.output is not None
            out = self.output

        if self.is_trellismx:
            assert self.pre_plan is not None and self.p8_plan is not None and self.post_plan is not None
            if self.p8_scratch is None:
                raise RuntimeError("persistent TrellisMX P8 layer has not been finalized by PreparationSession")
            if self._functional:
                topk_ids = torch.empty((self.tokens, self.top_k), dtype=torch.int32, device=self.device)
                topk_weights = torch.empty((self.tokens, self.top_k), dtype=torch.float32, device=self.device)
                shared_out = torch.empty((self.tokens, self.hidden), dtype=torch.bfloat16, device=self.device)
            else:
                if self._topk_ids is None:
                    self._topk_ids = torch.zeros((self.tokens, self.top_k), dtype=torch.int32, device=self.device)
                    self._topk_weights = torch.full(
                        (self.tokens, self.top_k), 1.0 / self.top_k, dtype=torch.float32, device=self.device
                    )
                    self._shared_out = torch.empty((self.tokens, self.hidden), dtype=torch.bfloat16, device=self.device)
                assert self._topk_weights is not None and self._shared_out is not None
                topk_ids = self._topk_ids
                topk_weights = self._topk_weights
                shared_out = self._shared_out
            persistent.prepared_trellismx_ffn_out(
                source,
                self.router,
                self.correction_bias,
                self.sh_gu_vals,
                self.sh_gu_scale,
                self.sh_dn_vals,
                self.sh_dn_scale,
                self.ws,
                self.p8_scratch,
                topk_ids,
                topk_weights,
                shared_out,
                out,
                self.pre_plan.handle,
                self.p8_plan.handle,
                self.post_plan.handle,
                self.routed_scaling_factor,
                self.swiglu_limit,
                self.vision_correction_bias,
                image_mask,
                num_valid_tokens,
                positions,
                None,
                0,
            )
            return out

        assert self.plan is not None
        persistent.prepared_w4a8_ffn_out(
            source,
            self.router,
            self.correction_bias,
            self.w13_rp,
            self.w13_sfb,
            self.w2_rp,
            self.w2_sfb,
            self.sh_gu_vals,
            self.sh_gu_scale,
            self.sh_dn_vals,
            self.sh_dn_scale,
            self.ws,
            out,
            self.plan.handle,
            self.routed_scaling_factor,
            self.swiglu_limit,
            self.vision_correction_bias,
            image_mask,
            num_valid_tokens,
            positions,
            None,
            0,
        )
        return out


__all__ = [
    "PersistentMoeWorkspace",
    "PreparedPersistentMoeLayer",
]
