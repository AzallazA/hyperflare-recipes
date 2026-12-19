# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Capture shared-expert MLPs beside routing and routed-expert execution."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import partial

import torch

from hyperflare_recipes.components.collectives import order_barrier
from hyperflare_recipes.components.dense_epilogues import (
    PreparedFusedSwiGLUDown,
    _align_streamk_nbytes,
    allocate_mxfp8_activation_bases,
    is_fused_swiglu_down_plan,
    is_fused_swiglu_up_quant_plan,
    mxfp8_bases_from_byte_buffer,
    run_fused_swiglu_down,
    run_fused_swiglu_up_quant,
    supports_swiglu_quant_mtail_127,
)
from hyperflare_recipes.components.linear import QuantizedProjection
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import register_finalizer


def _fused_swiglu_down_scratch_layout(projection) -> tuple[int, int]:
    """Return ``(bases_nbytes, streamk_nbytes)`` for a prepared fused SwiGLU-down projection."""
    return PreparedFusedSwiGLUDown.scratch_layout_of(projection)


def _carve_streamk_workspace(
    workspace: torch.Tensor, offset: int, nbytes: int
) -> torch.Tensor | None:
    """Slice disjoint float32 Stream-K scratch at ``[offset, offset + aligned_nbytes)``."""
    aligned_nbytes = _align_streamk_nbytes(nbytes)
    if aligned_nbytes <= 0:
        return None
    if offset < 0 or offset % 4 != 0:
        raise ValueError(f"Stream-K workspace offset must be a non-negative multiple of 4, got {offset}")
    if workspace.nbytes < offset + aligned_nbytes:
        raise ValueError(
            f"shared-expert workspace ({workspace.nbytes} B) is smaller than "
            f"bases ({offset} B) + Stream-K scratch ({aligned_nbytes} B)"
        )
    return workspace.narrow(0, offset, aligned_nbytes).view(torch.float32)


def _project_shared_expert(
    value,
    index,
    output,
    *,
    weights,
    scales,
    gains,
    activation_scales,
    scale_kinds,
    workspace,
    plans,
    encoded,
    encoding_offsets,
    quantizers,
    external_encoded=(),
):
    from hyperflare_recipes.components.sm103_projection import bf16_out, packed_out_workspace

    bases = encoded[encoding_offsets[index] : encoding_offsets[index + 1]]
    if index == 0 and external_encoded and not quantizers[0]:
        from b12x import gemm
        from b12x.preparation.types import plan_from_handle

        if len(external_encoded) < 3:
            raise ValueError(
                "shared-expert external_encoded must provide (values, scale_rows, scale_mma) "
                f"tensors, got {len(external_encoded)}"
            )
        a_values = external_encoded[0]
        if not a_values.is_contiguous() and not getattr(gemm, "MXFP8_MM_BASES_SUPPORTS_STRIDED_A", False):
            if not bases:
                raise ValueError(
                    "strided external MXFP8 activation requires a contiguous staging buffer in encoded"
                )
            bases[0].view(torch.uint8).copy_(a_values.view(torch.uint8))
            a_values = bases[0]
        gemm.mxfp8_mm_bases(
            a_values,
            external_encoded[2],
            weights[index],
            scales[index],
            output,
            workspace,
            plan=plan_from_handle(plans[index]),
        )
        return
    if quantizers[index]:
        from b12x import gemm
        from b12x.preparation.types import plan_from_handle
        from b12x.quantization import mxfp8

        mxfp8.quantize_dense_rows(value, *bases, plan=plan_from_handle(quantizers[index]))
        gemm.mxfp8_mm_bases(
            bases[0],
            bases[2],
            weights[index],
            scales[index],
            output,
            workspace,
            plan=plan_from_handle(plans[index]),
        )
        return
    if scales[index] is None:
        from b12x.preparation.types import plan_from_handle
        from flashinfer.gemm.gemm_base import DEFAULT_WORKSPACE_SIZE
        from hyperflare_recipes.components.sm103_projection import DENSE_COMPONENT, _dense_out_workspace

        if (
            plan_from_handle(plans[index]).component_id == DENSE_COMPONENT
            and workspace.numel() >= DEFAULT_WORKSPACE_SIZE
        ):
            _dense_out_workspace(value, weights[index], output, workspace, plans[index])
        else:
            bf16_out(value, weights[index], output, plans[index])
    elif scale_kinds[index] == 3 and bases:
        from hyperflare_recipes.components.block_fp8 import _project_out, _quantize_out

        _quantize_out(value, bases[0], bases[1])
        activation_scales_local = bases[1]
        weight_scales = scales[index]
        if len(bases) == 4:
            bases[2].copy_(activation_scales_local.T)
            bases[3].copy_(weight_scales.T)
            activation_scales_local = bases[2]
            weight_scales = bases[3]
        _project_out(
            bases[0], activation_scales_local, weights[index], weight_scales, output, workspace, plans[index]
        )
    elif scale_kinds[index] == 3:
        from b12x.preparation.types import plan_from_handle
        from hyperflare_recipes.components.block_fp8 import _project

        output.copy_(_project(value, weights[index], scales[index], plan_from_handle(plans[index])))
    else:
        packed_out_workspace(
            value,
            weights[index],
            scales[index],
            gains[index],
            activation_scales[index],
            output,
            workspace,
            ("none", "multiplier", "reciprocal")[scale_kinds[index]],
            None,
            plans[index],
            "any",
        )


def _run_shared_expert_up(
    source,
    weights,
    scales,
    gains,
    activation_scales,
    scale_kinds,
    outputs,
    workspace,
    plans,
    auxiliary,
    encoded,
    encoding_offsets,
    quantizers,
    external_encoded=(),
):
    gate_up = outputs[0]
    with torch.cuda.stream(auxiliary):
        if is_fused_swiglu_up_quant_plan(plans[0]):
            from b12x.preparation.types import plan_from_handle
            from b12x.quantization import mxfp8

            up_bases = encoded[encoding_offsets[0] : encoding_offsets[1]]
            down_bases = encoded[encoding_offsets[1] : encoding_offsets[2]]
            if quantizers[0] <= 0:
                if len(external_encoded) < 3:
                    raise ValueError(
                        "shared-expert external_encoded must provide (values, scale_rows, scale_mma) "
                        f"tensors, got {len(external_encoded)}"
                    )
                a_values, a_scale_mma = external_encoded[0], external_encoded[2]
                if not a_values.is_contiguous():
                    if not up_bases:
                        raise ValueError(
                            "strided external MXFP8 activation requires a contiguous staging buffer in encoded"
                        )
                    up_bases[0].view(torch.uint8).copy_(a_values.view(torch.uint8))
                    a_values = up_bases[0]
            else:
                mxfp8.quantize_dense_rows(
                    source, *up_bases, plan=plan_from_handle(quantizers[0])
                )
                a_values, a_scale_mma = up_bases[0], up_bases[2]
            run_fused_swiglu_up_quant(
                a_values,
                a_scale_mma,
                weights[0],
                scales[0],
                down_bases[0],
                down_bases[2],
                workspace,
                plans[0],
                stream=auxiliary,
            )
        else:
            _project_shared_expert(
                source,
                0,
                gate_up,
                weights=weights,
                scales=scales,
                gains=gains,
                activation_scales=activation_scales,
                scale_kinds=scale_kinds,
                workspace=workspace,
                plans=plans,
                encoded=encoded,
                encoding_offsets=encoding_offsets,
                quantizers=quantizers,
                external_encoded=external_encoded,
            )


def _run_shared_expert_down(
    source,
    weights,
    scales,
    gains,
    activation_scales,
    scale_kinds,
    outputs,
    workspace,
    plans,
    activation,
    limit,
    round_silu,
    auxiliary,
    encoded,
    encoding_offsets,
    quantizers,
    streamk_offset: int = 0,
    streamk_nbytes: int = 0,
    swiglu_alpha: float = 1.0,
    swiglu_beta: float = 0.0,
):
    gate_up, intermediate, projected = outputs[:3]
    use_fused_up_quant = is_fused_swiglu_up_quant_plan(plans[0])
    use_fused_down = (not use_fused_up_quant) and is_fused_swiglu_down_plan(plans[1])
    fused_act_down = (not use_fused_up_quant) and (not use_fused_down) and scale_kinds[1] in (4, 5)
    if not use_fused_up_quant and not use_fused_down and not fused_act_down and plans[-1] == 0:
        raise ValueError("missing shared-expert activation plan")
    with torch.cuda.stream(auxiliary):
        if use_fused_up_quant:
            from b12x import gemm
            from b12x.preparation.types import plan_from_handle

            down_bases = encoded[encoding_offsets[1] : encoding_offsets[2]]
            gemm.mxfp8_mm_bases(
                down_bases[0],
                down_bases[2],
                weights[1],
                scales[1],
                projected,
                workspace,
                plan=plan_from_handle(plans[1]),
            )
        elif use_fused_down:
            bases = encoded[encoding_offsets[1] : encoding_offsets[2]]
            sk_ws = _carve_streamk_workspace(workspace, streamk_offset, streamk_nbytes)
            run_fused_swiglu_down(
                gate_up,
                bases[0],
                bases[1],
                bases[2],
                weights[1],
                scales[1],
                projected,
                plans[1],
                stream=auxiliary,
                streamk_workspace=sk_ws,
            )
        elif fused_act_down:
            from b12x import gemm
            from b12x.preparation.types import plan_from_handle

            bases = encoded[encoding_offsets[1]:encoding_offsets[2]]
            oai_kwargs = (
                {
                    "swiglu_limit": limit,
                    "swiglu_alpha": swiglu_alpha,
                    "swiglu_beta": swiglu_beta,
                }
                if (activation != "relu2" and limit != float("inf"))
                else {}
            )
            if scale_kinds[1] == 4:
                from b12x.quantization import nvfp4

                nvfp4.run_fused_act(
                    plan=plan_from_handle(quantizers[1]),
                    x=gate_up,
                    fp4_out=bases[0],
                    scale_out=bases[1],
                    global_scale=activation_scales[1],
                    **oai_kwargs,
                )
                gemm.nvfp4_mm_bases(
                    bases[0], bases[1], weights[1], scales[1], gains[1],
                    projected, workspace, plan=plan_from_handle(plans[1]),
                )
            else:
                from b12x.quantization import mxfp8

                mxfp8.run_fused_act(
                    plan=plan_from_handle(quantizers[1]),
                    x=gate_up,
                    q_out=bases[0],
                    scale_out=bases[1],
                    **oai_kwargs,
                )
                gemm.mxfp8_mm_bases(
                    bases[0], bases[1], weights[1], scales[1],
                    projected, workspace, plan=plan_from_handle(plans[1]),
                )
        else:
            if activation == "relu2":
                torch.ops.b12x.hyperconnection_relu2(gate_up, intermediate, plans[-1])
            else:
                torch.ops.b12x.hyperconnection_swiglu(gate_up, intermediate, limit, round_silu, plans[-1])
            _project_shared_expert(
                intermediate,
                1,
                projected,
                weights=weights,
                scales=scales,
                gains=gains,
                activation_scales=activation_scales,
                scale_kinds=scale_kinds,
                workspace=workspace,
                plans=plans,
                encoded=encoded,
                encoding_offsets=encoding_offsets,
                quantizers=quantizers,
            )
        if len(weights) == 3:
            _project_shared_expert(
                source,
                2,
                outputs[3],
                weights=weights,
                scales=scales,
                gains=gains,
                activation_scales=activation_scales,
                scale_kinds=scale_kinds,
                workspace=workspace,
                plans=plans,
                encoded=encoded,
                encoding_offsets=encoding_offsets,
                quantizers=quantizers,
            )


def _run_shared_expert(
    source,
    weights,
    scales,
    gains,
    activation_scales,
    scale_kinds,
    outputs,
    workspace,
    plans,
    activation,
    limit,
    round_silu,
    auxiliary,
    encoded,
    encoding_offsets,
    quantizers,
    external_encoded=(),
    streamk_offset: int = 0,
    streamk_nbytes: int = 0,
    swiglu_alpha: float = 1.0,
    swiglu_beta: float = 0.0,
):
    if (
        not is_fused_swiglu_up_quant_plan(plans[0])
        and not is_fused_swiglu_down_plan(plans[1])
        and scale_kinds[1] not in (4, 5)
        and plans[-1] == 0
    ):
        raise ValueError("missing shared-expert activation plan")
    _run_shared_expert_up(
        source,
        weights,
        scales,
        gains,
        activation_scales,
        scale_kinds,
        outputs,
        workspace,
        plans,
        auxiliary,
        encoded,
        encoding_offsets,
        quantizers,
        external_encoded=external_encoded,
    )
    _run_shared_expert_down(
        source,
        weights,
        scales,
        gains,
        activation_scales,
        scale_kinds,
        outputs,
        workspace,
        plans,
        activation,
        limit,
        round_silu,
        auxiliary,
        encoded,
        encoding_offsets,
        quantizers,
        streamk_offset=streamk_offset,
        streamk_nbytes=streamk_nbytes,
        swiglu_alpha=swiglu_alpha,
        swiglu_beta=swiglu_beta,
    )


def _resolve_shared_stream(device: torch.device, auxiliary_stream: int):
    main = torch.cuda.current_stream(device)
    if not auxiliary_stream:
        return main
    auxiliary = torch.cuda.ExternalStream(auxiliary_stream, device=device)
    auxiliary.wait_stream(main)
    return auxiliary


@torch.library.custom_op("flare::start_shared_expert", mutates_args=("outputs", "workspace", "encoded"))
def _start_shared_expert(
    source: torch.Tensor,
    weights: list[torch.Tensor],
    scales: list[torch.Tensor | None],
    gains: list[torch.Tensor | None],
    activation_scales: list[torch.Tensor | None],
    scale_kinds: list[int],
    outputs: list[torch.Tensor],
    workspace: torch.Tensor,
    plans: list[int],
    activation: str,
    limit: float,
    round_silu: bool,
    auxiliary_stream: int,
    launch_order: int,
    encoded: list[torch.Tensor],
    encoding_offsets: list[int],
    quantizers: list[int],
    dependencies: list[torch.Tensor],
    streamk_offset: int = 0,
    streamk_nbytes: int = 0,
    swiglu_alpha: float = 1.0,
    swiglu_beta: float = 0.0,
) -> None:
    del dependencies
    auxiliary = _resolve_shared_stream(source.device, auxiliary_stream)
    if not launch_order:
        _run_shared_expert(
            source,
            weights,
            scales,
            gains,
            activation_scales,
            scale_kinds,
            outputs,
            workspace,
            plans,
            activation,
            limit,
            round_silu,
            auxiliary,
            encoded,
            encoding_offsets,
            quantizers,
            streamk_offset=streamk_offset,
            streamk_nbytes=streamk_nbytes,
            swiglu_alpha=swiglu_alpha,
            swiglu_beta=swiglu_beta,
        )


@_start_shared_expert.register_fake
def _fake_start_shared_expert(
    source,
    weights,
    scales,
    gains,
    activation_scales,
    scale_kinds,
    outputs,
    workspace,
    plans,
    activation,
    limit,
    round_silu,
    auxiliary_stream,
    launch_order,
    encoded,
    encoding_offsets,
    quantizers,
    dependencies,
    streamk_offset=0,
    streamk_nbytes=0,
    swiglu_alpha=1.0,
    swiglu_beta=0.0,
):
    pass


@torch.library.custom_op("flare::join_shared_expert", mutates_args=("outputs", "workspace", "encoded"))
def _join_shared_expert(
    source: torch.Tensor,
    routed: torch.Tensor,
    weights: list[torch.Tensor],
    scales: list[torch.Tensor | None],
    gains: list[torch.Tensor | None],
    activation_scales: list[torch.Tensor | None],
    scale_kinds: list[int],
    outputs: list[torch.Tensor],
    workspace: torch.Tensor,
    plans: list[int],
    activation: str,
    limit: float,
    round_silu: bool,
    auxiliary_stream: int,
    launch_order: int,
    encoded: list[torch.Tensor],
    encoding_offsets: list[int],
    quantizers: list[int],
    streamk_offset: int = 0,
    streamk_nbytes: int = 0,
    swiglu_alpha: float = 1.0,
    swiglu_beta: float = 0.0,
) -> None:
    main = torch.cuda.current_stream(source.device)
    auxiliary = torch.cuda.ExternalStream(auxiliary_stream, device=source.device)
    if launch_order:
        _run_shared_expert(
            source,
            weights,
            scales,
            gains,
            activation_scales,
            scale_kinds,
            outputs,
            workspace,
            plans,
            activation,
            limit,
            round_silu,
            auxiliary,
            encoded,
            encoding_offsets,
            quantizers,
            streamk_offset=streamk_offset,
            streamk_nbytes=streamk_nbytes,
            swiglu_alpha=swiglu_alpha,
            swiglu_beta=swiglu_beta,
        )
    main.wait_stream(auxiliary)


@_join_shared_expert.register_fake
def _fake_join_shared_expert(
    source,
    routed,
    weights,
    scales,
    gains,
    activation_scales,
    scale_kinds,
    outputs,
    workspace,
    plans,
    activation,
    limit,
    round_silu,
    auxiliary_stream,
    launch_order,
    encoded,
    encoding_offsets,
    quantizers,
    streamk_offset=0,
    streamk_nbytes=0,
    swiglu_alpha=1.0,
    swiglu_beta=0.0,
):
    pass


@torch.library.custom_op("flare::start_shared_expert_preencoded", mutates_args=("outputs", "workspace", "encoded"))
def _start_shared_expert_preencoded(
    source: torch.Tensor,
    external_encoded: list[torch.Tensor],
    weights: list[torch.Tensor],
    scales: list[torch.Tensor | None],
    gains: list[torch.Tensor | None],
    activation_scales: list[torch.Tensor | None],
    scale_kinds: list[int],
    outputs: list[torch.Tensor],
    workspace: torch.Tensor,
    plans: list[int],
    activation: str,
    limit: float,
    round_silu: bool,
    auxiliary_stream: int,
    launch_order: int,
    encoded: list[torch.Tensor],
    encoding_offsets: list[int],
    quantizers: list[int],
    dependencies: list[torch.Tensor],
    streamk_offset: int = 0,
    streamk_nbytes: int = 0,
    swiglu_alpha: float = 1.0,
    swiglu_beta: float = 0.0,
) -> None:
    del dependencies
    auxiliary = _resolve_shared_stream(source.device, auxiliary_stream)
    if not launch_order:
        _run_shared_expert(
            source,
            weights,
            scales,
            gains,
            activation_scales,
            scale_kinds,
            outputs,
            workspace,
            plans,
            activation,
            limit,
            round_silu,
            auxiliary,
            encoded,
            encoding_offsets,
            quantizers,
            external_encoded=external_encoded,
            streamk_offset=streamk_offset,
            streamk_nbytes=streamk_nbytes,
            swiglu_alpha=swiglu_alpha,
            swiglu_beta=swiglu_beta,
        )


@_start_shared_expert_preencoded.register_fake
def _fake_start_shared_expert_preencoded(
    source,
    external_encoded,
    weights,
    scales,
    gains,
    activation_scales,
    scale_kinds,
    outputs,
    workspace,
    plans,
    activation,
    limit,
    round_silu,
    auxiliary_stream,
    launch_order,
    encoded,
    encoding_offsets,
    quantizers,
    dependencies,
    streamk_offset=0,
    streamk_nbytes=0,
    swiglu_alpha=1.0,
    swiglu_beta=0.0,
):
    pass


@torch.library.custom_op("flare::join_shared_expert_preencoded", mutates_args=("outputs", "workspace", "encoded"))
def _join_shared_expert_preencoded(
    source: torch.Tensor,
    external_encoded: list[torch.Tensor],
    routed: torch.Tensor,
    weights: list[torch.Tensor],
    scales: list[torch.Tensor | None],
    gains: list[torch.Tensor | None],
    activation_scales: list[torch.Tensor | None],
    scale_kinds: list[int],
    outputs: list[torch.Tensor],
    workspace: torch.Tensor,
    plans: list[int],
    activation: str,
    limit: float,
    round_silu: bool,
    auxiliary_stream: int,
    launch_order: int,
    encoded: list[torch.Tensor],
    encoding_offsets: list[int],
    quantizers: list[int],
    streamk_offset: int = 0,
    streamk_nbytes: int = 0,
    swiglu_alpha: float = 1.0,
    swiglu_beta: float = 0.0,
) -> None:
    main = torch.cuda.current_stream(source.device)
    auxiliary = torch.cuda.ExternalStream(auxiliary_stream, device=source.device)
    if launch_order:
        _run_shared_expert(
            source,
            weights,
            scales,
            gains,
            activation_scales,
            scale_kinds,
            outputs,
            workspace,
            plans,
            activation,
            limit,
            round_silu,
            auxiliary,
            encoded,
            encoding_offsets,
            quantizers,
            external_encoded=external_encoded,
            streamk_offset=streamk_offset,
            streamk_nbytes=streamk_nbytes,
            swiglu_alpha=swiglu_alpha,
            swiglu_beta=swiglu_beta,
        )
    main.wait_stream(auxiliary)


@_join_shared_expert_preencoded.register_fake
def _fake_join_shared_expert_preencoded(
    source,
    external_encoded,
    routed,
    weights,
    scales,
    gains,
    activation_scales,
    scale_kinds,
    outputs,
    workspace,
    plans,
    activation,
    limit,
    round_silu,
    auxiliary_stream,
    launch_order,
    encoded,
    encoding_offsets,
    quantizers,
    streamk_offset=0,
    streamk_nbytes=0,
    swiglu_alpha=1.0,
    swiglu_beta=0.0,
):
    pass


@torch.library.custom_op(
    "flare::start_shared_expert_up", mutates_args=("outputs", "workspace", "encoded")
)
def _start_shared_expert_up(
    source: torch.Tensor,
    weights: list[torch.Tensor],
    scales: list[torch.Tensor | None],
    gains: list[torch.Tensor | None],
    activation_scales: list[torch.Tensor | None],
    scale_kinds: list[int],
    outputs: list[torch.Tensor],
    workspace: torch.Tensor,
    plans: list[int],
    auxiliary_stream: int,
    encoded: list[torch.Tensor],
    encoding_offsets: list[int],
    quantizers: list[int],
    dependencies: list[torch.Tensor],
) -> None:
    del dependencies
    auxiliary = _resolve_shared_stream(source.device, auxiliary_stream)
    _run_shared_expert_up(
        source,
        weights,
        scales,
        gains,
        activation_scales,
        scale_kinds,
        outputs,
        workspace,
        plans,
        auxiliary,
        encoded,
        encoding_offsets,
        quantizers,
    )


@_start_shared_expert_up.register_fake
def _fake_start_shared_expert_up(
    source,
    weights,
    scales,
    gains,
    activation_scales,
    scale_kinds,
    outputs,
    workspace,
    plans,
    auxiliary_stream,
    encoded,
    encoding_offsets,
    quantizers,
    dependencies,
):
    pass


@torch.library.custom_op(
    "flare::start_shared_expert_up_preencoded", mutates_args=("outputs", "workspace", "encoded")
)
def _start_shared_expert_up_preencoded(
    source: torch.Tensor,
    external_encoded: list[torch.Tensor],
    weights: list[torch.Tensor],
    scales: list[torch.Tensor | None],
    gains: list[torch.Tensor | None],
    activation_scales: list[torch.Tensor | None],
    scale_kinds: list[int],
    outputs: list[torch.Tensor],
    workspace: torch.Tensor,
    plans: list[int],
    auxiliary_stream: int,
    encoded: list[torch.Tensor],
    encoding_offsets: list[int],
    quantizers: list[int],
    dependencies: list[torch.Tensor],
) -> None:
    del dependencies
    auxiliary = _resolve_shared_stream(source.device, auxiliary_stream)
    _run_shared_expert_up(
        source,
        weights,
        scales,
        gains,
        activation_scales,
        scale_kinds,
        outputs,
        workspace,
        plans,
        auxiliary,
        encoded,
        encoding_offsets,
        quantizers,
        external_encoded=external_encoded,
    )


@_start_shared_expert_up_preencoded.register_fake
def _fake_start_shared_expert_up_preencoded(
    source,
    external_encoded,
    weights,
    scales,
    gains,
    activation_scales,
    scale_kinds,
    outputs,
    workspace,
    plans,
    auxiliary_stream,
    encoded,
    encoding_offsets,
    quantizers,
    dependencies,
):
    pass


@torch.library.custom_op(
    "flare::start_shared_expert_down", mutates_args=("outputs", "workspace", "encoded")
)
def _start_shared_expert_down(
    source: torch.Tensor,
    anchor: torch.Tensor,
    weights: list[torch.Tensor],
    scales: list[torch.Tensor | None],
    gains: list[torch.Tensor | None],
    activation_scales: list[torch.Tensor | None],
    scale_kinds: list[int],
    outputs: list[torch.Tensor],
    workspace: torch.Tensor,
    plans: list[int],
    activation: str,
    limit: float,
    round_silu: bool,
    up_stream: int,
    down_stream: int,
    encoded: list[torch.Tensor],
    encoding_offsets: list[int],
    quantizers: list[int],
    streamk_offset: int = 0,
    streamk_nbytes: int = 0,
    swiglu_alpha: float = 1.0,
    swiglu_beta: float = 0.0,
) -> None:
    del anchor
    main = torch.cuda.current_stream(source.device)
    down = (
        torch.cuda.ExternalStream(down_stream, device=source.device)
        if down_stream
        else main
    )
    if up_stream and up_stream != down_stream:
        up = torch.cuda.ExternalStream(up_stream, device=source.device)
        down.wait_stream(up)
    if down_stream:
        down.wait_stream(main)
    _run_shared_expert_down(
        source,
        weights,
        scales,
        gains,
        activation_scales,
        scale_kinds,
        outputs,
        workspace,
        plans,
        activation,
        limit,
        round_silu,
        down,
        encoded,
        encoding_offsets,
        quantizers,
        streamk_offset=streamk_offset,
        streamk_nbytes=streamk_nbytes,
        swiglu_alpha=swiglu_alpha,
        swiglu_beta=swiglu_beta,
    )


@_start_shared_expert_down.register_fake
def _fake_start_shared_expert_down(
    source,
    anchor,
    weights,
    scales,
    gains,
    activation_scales,
    scale_kinds,
    outputs,
    workspace,
    plans,
    activation,
    limit,
    round_silu,
    up_stream,
    down_stream,
    encoded,
    encoding_offsets,
    quantizers,
    streamk_offset=0,
    streamk_nbytes=0,
    swiglu_alpha=1.0,
    swiglu_beta=0.0,
):
    pass


@torch.library.custom_op(
    "flare::release_shared_expert_preinit",
    mutates_args=("routed", "scratch_outputs", "workspace", "encoded"),
)
def _release_shared_expert_preinit(
    source: torch.Tensor,
    external_encoded: list[torch.Tensor],
    routed: torch.Tensor,
    scratch_outputs: list[torch.Tensor],
    workspace: torch.Tensor,
    encoded: list[torch.Tensor],
) -> None:
    return


@_release_shared_expert_preinit.register_fake
def _fake_release_shared_expert_preinit(
    source, external_encoded, routed, scratch_outputs, workspace, encoded
):
    pass


@dataclass(frozen=True)
class PendingSharedExpert:
    source: torch.Tensor
    outputs: list[torch.Tensor]
    workspace: torch.Tensor
    encoded: list[torch.Tensor]
    external_encoded: list[torch.Tensor] = ()
    split_phase: bool = False
    _down_stream: list[int] = field(default_factory=list)

    @property
    def gate(self):
        return self.outputs[3] if len(self.outputs) > 3 else None


class ConcurrentSharedExpert:
    """Fork a prepared SwiGLU or ReLU-squared MLP and join before consumption."""

    streamk_offset: int = 0
    streamk_nbytes: int = 0
    swiglu_alpha: float = 1.0
    swiglu_beta: float = 0.0

    def __init__(
        self,
        mlp,
        *,
        parallel_plans,
        session,
        workspace: ScratchArena,
        gate_projection=None,
        defer_launch=False,
        stream=None,
        down_stream=None,
        accept_external_encoded: bool = False,
        stage_strided_external_a: bool = False,
    ):
        from b12x.gemm.blockscaled import weight_parts as _weight_parts
        from hyperflare_recipes.components.block_fp8 import BlockFP8Projection

        if not isinstance(workspace, ScratchArena) or not parallel_plans:
            raise ValueError("shared-expert overlap requires an arena and concurrent main-stream plans")
        self.activation = getattr(mlp, "activation", "swiglu")
        if self.activation not in ("swiglu", "relu2"):
            raise ValueError("shared-expert overlap requires SwiGLU or ReLU-squared activation")
        self.limit = getattr(mlp, "swiglu_limit", float("inf"))
        self.round_silu = getattr(mlp, "round_silu", True)
        self.swiglu_alpha = 1.0
        self.swiglu_beta = 0.0
        self.mlp, self.parallel_plans, self.arena = mlp, tuple(parallel_plans), workspace
        self.defer_launch = bool(defer_launch)
        self.accept_external_encoded = bool(accept_external_encoded)
        self.stage_strided_external_a = bool(stage_strided_external_a and accept_external_encoded)
        self._fused_swiglu_up_quant = bool(
            getattr(mlp.up_projection, "is_fused_swiglu_up_quant", False)
        )
        self.projections = (mlp.up_projection, mlp.down_projection)
        self.outputs = [mlp.up_projection.output, mlp.intermediate, mlp.down_projection.output]
        if gate_projection is not None:
            self.projections += (gate_projection,)
            self.outputs.append(gate_projection.output)
        self.weights, self.scales, self.gains, self.activation_scales, self.scale_kinds = [], [], [], [], []
        self.bound_encoded = []
        self.encoding_offsets = [0]
        self.quantizers = [0] * len(self.projections)
        for index, projection in enumerate(self.projections):
            if projection.bias is not None:
                raise ValueError("shared-expert overlap requires unbiased projections")
            if getattr(projection, "is_fused_swiglu_up_quant", False):
                values, scales = projection.parts[:2]
                gain, activation_scale, kind = None, None, "none"
                if projection.quantizer_plan is not None:
                    self.bound_encoded.extend(projection.input_encoded_bases)
                    self.quantizers[index] = projection.quantizer_plan.handle
            elif getattr(projection, "is_fused_swiglu_down", False):
                values, scales = projection.parts[:2]
                gain, activation_scale, kind = None, None, "none"
                self.bound_encoded.extend(projection.encoded_bases)
            elif index == 1 and self._fused_swiglu_up_quant:
                values, scales = projection.parts[:2]
                gain, activation_scale, kind = None, None, "none"
                self.bound_encoded.extend(projection.encoded_bases)
            elif getattr(projection, "is_fused_act_down", False):
                if projection.activation == "swigluoai":
                    if not self.round_silu:
                        raise ValueError(
                            "shared-expert overlap fused swigluoai requires round_silu=True"
                        )
                    self.swiglu_alpha = (
                        1.702
                        if projection.swiglu_alpha is None
                        else float(projection.swiglu_alpha)
                    )
                    self.swiglu_beta = (
                        1.0
                        if projection.swiglu_beta is None
                        else float(projection.swiglu_beta)
                    )
                    if projection.swiglu_limit is not None:
                        self.limit = float(projection.swiglu_limit)
                values, scales = projection.parts[:2]
                gain = projection.alpha
                activation_scale = projection.activation_scale
                kind = "fused_act_nvfp4" if projection.recipe == "nvfp4" else "fused_act_mxfp8"
                self.bound_encoded.extend(projection.encoded_bases)
                self.quantizers[index] = projection.act_plan.handle
            elif isinstance(projection, QuantizedProjection):
                values, scales, gain, fp4 = _weight_parts(projection.weight)
                if scales.dtype == torch.float8_e8m0fnu:
                    scales = scales.view(torch.uint8)
                kind = projection.weight.global_scale_kind if fp4 else (
                    getattr(projection.weight, "global_scale_kind", "multiplier")
                    if gain is not None else "none"
                )
                activation_scale = projection.activation_scale
            elif isinstance(projection, BlockFP8Projection):
                values, scales = projection.weight.values, projection.weight.scales
                gain, activation_scale, kind = None, None, "block_fp8"
            else:
                values, scales, gain, activation_scale, kind = projection.weight, None, None, None, "none"
            self.weights.append(values)
            self.scales.append(scales)
            self.gains.append(gain)
            self.activation_scales.append(activation_scale)
            self.scale_kinds.append(
                ("none", "multiplier", "reciprocal", "block_fp8", "fused_act_nvfp4", "fused_act_mxfp8").index(kind)
            )
            self.encoding_offsets.append(len(self.bound_encoded))
            for main_plan in self.parallel_plans:
                workspace.register_parallel(main_plan, projection.plan)
        activation_handle = 0 if mlp.activation_plan is None else mlp.activation_plan.handle
        self.plans = [projection.plan.handle for projection in self.projections] + [activation_handle]
        self.stream = workspace.auxiliary_stream if stream is None else stream
        self.stream_handle = self.stream.cuda_stream
        self.down_stream = self.stream if down_stream is None else down_stream
        self.down_stream_handle = self.down_stream.cuda_stream
        self.has_distinct_down_stream = self.down_stream is not self.stream
        self.mlp_type_name = type(mlp).__name__
        self.mlp_supports_residual = bool(getattr(mlp, "supports_residual", False))
        self.has_fused_swiglu_up_quant = bool(
            getattr(getattr(mlp, "up_projection", None), "is_fused_swiglu_up_quant", False)
        )
        self.has_fused_swiglu_down = bool(
            getattr(getattr(mlp, "down_projection", None), "is_fused_swiglu_down", False)
        )
        self.down_uses_dp_contract = bool(
            getattr(getattr(mlp, "down_projection", None), "use_dp_contract", False)
        )
        self.fused_up_layout = None
        self.fused_down_layout = None
        self.streamk_offset = 0
        self.streamk_nbytes = 0
        register_finalizer(session, partial(self.refresh, self.parallel_plans, workspace), workspace=workspace)

    def functional(self, *, session):
        """Carry the private branch's local storage explicitly through its join."""
        if self.outputs is not None:
            self.output_layouts = tuple((tuple(t.shape), t.stride(), t.dtype) for t in self.outputs)
            self.outputs = None
            self.bound_encoded = []
            self.mlp.functional(session=session)
            for projection in self.projections:
                projection.functional(session=session)
            register_finalizer(session, self._finalize_functional, workspace=self.arena)
        return self

    def _finalize_functional(self):
        from hyperflare_recipes.components.block_fp8 import BlockFP8Projection, _workspace_bytes

        self.encoded_layouts = []
        self.encoding_offsets = [0]
        self.fused_up_layout = None
        self.fused_down_layout = None
        self.streamk_offset = 0
        self.streamk_nbytes = 0
        sizes = []
        for index, projection in enumerate(self.projections):
            if isinstance(projection, BlockFP8Projection):
                shape = self.output_layouts[1 if index == 1 else 0][0]
                rows = shape[0]
                columns = projection.weight.in_features
                self.encoded_layouts.extend(
                    (((rows, columns), torch.float8_e4m3fn), ((rows, columns // 128), torch.float32))
                )
                if projection.sm103 and rows <= 32:
                    self.encoded_layouts.append(((columns // 128, rows), torch.float32))
                    self.encoded_layouts.append((tuple(projection.weight.scales.T.shape), torch.float32))
                sizes.append(_workspace_bytes(projection.plan))
            elif getattr(projection, "is_fused_swiglu_up_quant", False):
                if projection.quantizer_plan is None:
                    if index == 0 and getattr(self, "accept_external_encoded", False):
                        self.quantizers[index] = 0
                        if getattr(self, "stage_strided_external_a", False):
                            self.encoded_layouts.append(projection.input_encoded_layout[0])
                    else:
                        raise ValueError("shared expert overlap requires projection-owned activation encoding")
                else:
                    self.fused_up_layout = (len(self.encoded_layouts), projection.input_encoded_layout)
                    self.encoded_layouts.extend(projection.input_encoded_layout)
                    self.quantizers[index] = projection.quantizer_plan.handle
                self.weights[index], self.scales[index] = projection.parts[:2]
                sizes.append(int(getattr(projection, "streamk_nbytes", 0)))
            elif getattr(projection, "is_fused_swiglu_down", False):
                self.fused_down_layout = (len(self.encoded_layouts), projection.encoded_layout)
                self.encoded_layouts.extend(projection.encoded_layout)
                self.weights[index], self.scales[index] = projection.parts[:2]
                _, sk_nbytes = _fused_swiglu_down_scratch_layout(projection)
                self.streamk_offset = 0
                self.streamk_nbytes = sk_nbytes
                sizes.append(sk_nbytes)
            elif getattr(projection, "is_fused_act_down", False):
                self.encoded_layouts.extend(projection.encoded_layout)
                self.quantizers[index] = projection.act_plan.handle
                self.weights[index], self.scales[index] = projection.parts[:2]
                self.gains[index] = projection.alpha
                self.activation_scales[index] = projection.activation_scale
                sizes.append(projection.plan.memory_requirements().scratch_nbytes)
            elif index == 1 and getattr(self, "_fused_swiglu_up_quant", False):
                layout = projection.encoded_layout
                down_layout = (layout[0], ((1, 1), torch.uint8), layout[2])
                self.fused_down_layout = (len(self.encoded_layouts), down_layout)
                self.encoded_layouts.extend(down_layout)
                self.quantizers[index] = 0
                self.weights[index], self.scales[index] = projection.parts[:2]
                sizes.append(projection.plan.memory_requirements().scratch_nbytes)
            else:
                layout = getattr(projection, "encoded_layout", None)
                if layout is not None:
                    if projection.quantizer_plan is None:
                        if index == 0 and getattr(self, "accept_external_encoded", False):
                            self.quantizers[index] = 0
                            self.weights[index], self.scales[index] = projection.parts[:2]
                            if getattr(self, "stage_strided_external_a", False):
                                self.encoded_layouts.append(layout[0])
                        else:
                            raise ValueError("shared expert overlap requires projection-owned activation encoding")
                    else:
                        self.encoded_layouts.extend(layout)
                        self.quantizers[index] = projection.quantizer_plan.handle
                        self.weights[index], self.scales[index] = projection.parts[:2]
                if getattr(projection, "dense", False):
                    from flashinfer.gemm.gemm_base import DEFAULT_WORKSPACE_SIZE

                    sizes.append(DEFAULT_WORKSPACE_SIZE)
                else:
                    sizes.append(projection.plan.memory_requirements().scratch_nbytes)
            self.encoding_offsets.append(len(self.encoded_layouts))
        self.workspace_nbytes = max(sizes, default=0)
        if getattr(self, "_fused_swiglu_up_quant", False) and len(self.output_layouts) >= 3:
            self.output_layouts = tuple(
                ((1, 1), (1, 1), dtype) if idx in (0, 1) else (shape, stride, dtype)
                for idx, (shape, stride, dtype) in enumerate(self.output_layouts)
            )
        self.bound_encoded = []
        self.workspace = self.arena = self.mlp = self.parallel_plans = None

    @property
    def defer_launch(self):
        return bool(getattr(self, "_defer_launch", bool(self.launch_order)))

    @defer_launch.setter
    def defer_launch(self, value):
        self._defer_launch = bool(value)
        self.launch_order = int(self._defer_launch)

    def refresh(self, parallel_plans, arena):
        main_bytes = max(plan.memory_requirements().scratch_nbytes for plan in parallel_plans)
        shared_bytes = max(projection.plan.memory_requirements().scratch_nbytes for projection in self.projections)
        bases_nbytes = 0
        sk_nbytes = 0
        for projection in self.projections:
            if getattr(projection, "is_fused_swiglu_down", False):
                proj_bases, proj_sk = _fused_swiglu_down_scratch_layout(projection)
                bases_nbytes = proj_bases
                sk_nbytes = proj_sk
                shared_bytes = max(shared_bytes, proj_bases + proj_sk)
        _, self.workspace = arena.views(((main_bytes,), torch.uint8), ((shared_bytes,), torch.uint8))
        if self.outputs is not None:
            self.streamk_offset = bases_nbytes if sk_nbytes > 0 else 0
            self.streamk_nbytes = sk_nbytes
            if sk_nbytes > 0 and self.workspace.nbytes < bases_nbytes + sk_nbytes:
                raise ValueError(
                    f"shared-expert workspace ({self.workspace.nbytes} B) is smaller than "
                    f"bases ({bases_nbytes} B) + Stream-K scratch ({sk_nbytes} B)"
                )
            refreshed = []
            refreshed_offsets = [0]
            has_refreshed = False
            for index, projection in enumerate(self.projections):
                if getattr(projection, "is_fused_swiglu_up_quant", False):
                    has_refreshed = True
                    if projection.quantizer_plan is None:
                        raise ValueError(
                            "shared expert overlap requires projection-owned activation encoding"
                        )
                    if hasattr(self, "quantizers") and index < len(self.quantizers):
                        self.quantizers[index] = projection.quantizer_plan.handle
                    refreshed.extend(
                        allocate_mxfp8_activation_bases(
                            projection.input_encoded_layout,
                            int(projection.rows),
                            self.workspace.device,
                            fill_mtail=not supports_swiglu_quant_mtail_127(),
                        )
                    )
                elif index == 1 and getattr(self, "_fused_swiglu_up_quant", False):
                    has_refreshed = True
                    up_proj = self.projections[0]
                    out_layout = getattr(up_proj, "output_encoded_layout", None)
                    if out_layout is None:
                        out_layout = getattr(projection, "encoded_layout", None)
                    if out_layout is None:
                        out_layout = tuple(
                            (tuple(base.shape), base.dtype)
                            for base in projection.encoded_bases
                        )
                    refreshed.extend(
                        allocate_mxfp8_activation_bases(
                            out_layout,
                            int(up_proj.rows),
                            self.workspace.device,
                            fill_mtail=not supports_swiglu_quant_mtail_127(),
                        )
                    )
                    if hasattr(self, "quantizers") and index < len(self.quantizers):
                        self.quantizers[index] = 0
                elif getattr(projection, "is_fused_swiglu_down", False):
                    has_refreshed = True
                    refreshed.extend(
                        mxfp8_bases_from_byte_buffer(
                            self.workspace,
                            projection.encoded_layout,
                            projection.rows,
                            fill_mtail=not supports_swiglu_quant_mtail_127(),
                        )
                    )
                elif getattr(projection, "is_fused_act_down", False):
                    has_refreshed = True
                    refreshed.extend(projection.encoded_bases)
                refreshed_offsets.append(len(refreshed))
            if has_refreshed:
                self.bound_encoded = refreshed
                self.encoding_offsets = refreshed_offsets

    def _allocate_functional_encoded(self, source: torch.Tensor) -> list[torch.Tensor]:
        fused_up_layout = getattr(self, "fused_up_layout", None)
        fused_down_layout = getattr(self, "fused_down_layout", None)
        fill_layouts: dict[int, tuple] = {}
        if (
            (fused_up_layout is not None or fused_down_layout is not None)
            and int(source.shape[0]) % 128 != 0
            and not supports_swiglu_quant_mtail_127()
        ):
            for layout_entry in (fused_up_layout, fused_down_layout):
                if layout_entry is not None:
                    offset, layout = layout_entry
                    fill_layouts[offset] = layout
        if not fill_layouts:
            return [
                torch.empty(shape, dtype=dtype, device=source.device)
                for shape, dtype in self.encoded_layouts
            ]
        rows = int(source.shape[0])
        encoded: list[torch.Tensor] = []
        idx = 0
        while idx < len(self.encoded_layouts):
            layout = fill_layouts.get(idx)
            if layout is not None:
                encoded.extend(
                    allocate_mxfp8_activation_bases(
                        layout, rows, source.device, fill_mtail=True
                    )
                )
                idx += len(layout)
            else:
                shape, dtype = self.encoded_layouts[idx]
                encoded.append(torch.empty(shape, dtype=dtype, device=source.device))
                idx += 1
        return encoded

    def start(
        self,
        source,
        *,
        encoded_bases=None,
        anchors=(),
        dependencies=(),
        out_projected=None,
    ):
        seen: set[int] = set()
        dep_list = [
            tensor for tensor in (*dependencies, *anchors)
            if id(tensor) not in seen and not seen.add(id(tensor))
        ]
        if self.outputs is None:
            if encoded_bases is not None:
                ext_enc = list(encoded_bases)
                if len(ext_enc) < 3:
                    raise ValueError(
                        "shared-expert encoded_bases must provide (values, scale_rows, scale_mma) "
                        f"tensors, got {len(ext_enc)}"
                    )
            else:
                ext_enc = []
            outputs = [
                out_projected
                if (idx == 2 and out_projected is not None)
                else torch.empty_strided(shape, stride, dtype=dtype, device=source.device)
                for idx, (shape, stride, dtype) in enumerate(self.output_layouts)
            ]
            workspace = torch.empty(self.workspace_nbytes, dtype=torch.uint8, device=source.device)
            encoded = self._allocate_functional_encoded(source)
            pending = PendingSharedExpert(source, outputs, workspace, encoded, ext_enc)
            sk_offset = int(getattr(self, "streamk_offset", 0))
            sk_nbytes = int(getattr(self, "streamk_nbytes", 0))
            swiglu_alpha = float(getattr(self, "swiglu_alpha", 1.0))
            swiglu_beta = float(getattr(self, "swiglu_beta", 0.0))
            if ext_enc:
                _start_shared_expert_preencoded(
                    source,
                    ext_enc,
                    self.weights,
                    self.scales,
                    self.gains,
                    self.activation_scales,
                    self.scale_kinds,
                    outputs,
                    workspace,
                    self.plans,
                    self.activation,
                    self.limit,
                    self.round_silu,
                    self.stream_handle,
                    self.launch_order,
                    encoded,
                    self.encoding_offsets,
                    self.quantizers,
                    dep_list,
                    sk_offset,
                    sk_nbytes,
                    swiglu_alpha,
                    swiglu_beta,
                )
            else:
                _start_shared_expert(
                    source,
                    self.weights,
                    self.scales,
                    self.gains,
                    self.activation_scales,
                    self.scale_kinds,
                    outputs,
                    workspace,
                    self.plans,
                    self.activation,
                    self.limit,
                    self.round_silu,
                    self.stream_handle,
                    self.launch_order,
                    encoded,
                    self.encoding_offsets,
                    self.quantizers,
                    dep_list,
                    sk_offset,
                    sk_nbytes,
                    swiglu_alpha,
                    swiglu_beta,
                )
            order_barrier(source, [outputs[2]])
            for anchor in anchors:
                order_barrier(anchor, [outputs[2]])
            return pending
        if encoded_bases is not None:
            raise ValueError("shared-expert encoded_bases is only supported in functional mode")
        sk_offset = int(getattr(self, "streamk_offset", 0))
        sk_nbytes = int(getattr(self, "streamk_nbytes", 0))
        swiglu_alpha = float(getattr(self, "swiglu_alpha", 1.0))
        swiglu_beta = float(getattr(self, "swiglu_beta", 0.0))
        _start_shared_expert(
            source,
            self.weights,
            self.scales,
            self.gains,
            self.activation_scales,
            self.scale_kinds,
            self.outputs,
            self.workspace,
            self.plans,
            self.activation,
            self.limit,
            self.round_silu,
            self.stream_handle,
            self.launch_order,
            self.bound_encoded,
            self.encoding_offsets,
            self.quantizers,
            dep_list,
            sk_offset,
            sk_nbytes,
            swiglu_alpha,
            swiglu_beta,
        )
        order_barrier(source, [self.outputs[2]])
        for anchor in anchors:
            order_barrier(anchor, [self.outputs[2]])

    def finish(self, source, routed):
        from hyperflare_recipes.components.collectives import WeightedGroupSource

        if isinstance(routed, WeightedGroupSource):
            routed = routed.values
        sk_offset = int(getattr(self, "streamk_offset", 0))
        sk_nbytes = int(getattr(self, "streamk_nbytes", 0))
        swiglu_alpha = float(getattr(self, "swiglu_alpha", 1.0))
        swiglu_beta = float(getattr(self, "swiglu_beta", 0.0))
        if self.outputs is None:
            pending = source
            wait_stream_handle = self.stream_handle
            if getattr(pending, "split_phase", False):
                down_streams = getattr(pending, "_down_stream", ())
                if not down_streams:
                    raise ValueError(
                        "ConcurrentSharedExpert.finish() cannot join a start_up() handle before start_down()"
                    )
                wait_stream_handle = down_streams[-1]
            if pending.external_encoded:
                _join_shared_expert_preencoded(
                    pending.source,
                    pending.external_encoded,
                    routed,
                    self.weights,
                    self.scales,
                    self.gains,
                    self.activation_scales,
                    self.scale_kinds,
                    pending.outputs,
                    pending.workspace,
                    self.plans,
                    self.activation,
                    self.limit,
                    self.round_silu,
                    wait_stream_handle,
                    self.launch_order,
                    pending.encoded,
                    self.encoding_offsets,
                    self.quantizers,
                    sk_offset,
                    sk_nbytes,
                    swiglu_alpha,
                    swiglu_beta,
                )
            else:
                _join_shared_expert(
                    pending.source,
                    routed,
                    self.weights,
                    self.scales,
                    self.gains,
                    self.activation_scales,
                    self.scale_kinds,
                    pending.outputs,
                    pending.workspace,
                    self.plans,
                    self.activation,
                    self.limit,
                    self.round_silu,
                    wait_stream_handle,
                    self.launch_order,
                    pending.encoded,
                    self.encoding_offsets,
                    self.quantizers,
                    sk_offset,
                    sk_nbytes,
                    swiglu_alpha,
                    swiglu_beta,
                )
            return pending.outputs[2]
        _join_shared_expert(
            source,
            routed,
            self.weights,
            self.scales,
            self.gains,
            self.activation_scales,
            self.scale_kinds,
            self.outputs,
            self.workspace,
            self.plans,
            self.activation,
            self.limit,
            self.round_silu,
            self.stream_handle,
            self.launch_order,
            self.bound_encoded,
            self.encoding_offsets,
            self.quantizers,
            sk_offset,
            sk_nbytes,
            swiglu_alpha,
            swiglu_beta,
        )
        return self.mlp.down_projection.output

    def start_up(
        self,
        source,
        *,
        encoded_bases=None,
        anchors=(),
        dependencies=(),
        out_projected=None,
    ) -> PendingSharedExpert:
        """Launch only the shared-expert up/SwiGLU stage on ``self.stream`` (functional mode)."""
        if self.outputs is not None:
            raise ValueError("start_up requires functional ConcurrentSharedExpert")
        if getattr(self, "defer_launch", False):
            raise ValueError("start_up cannot be used with defer_launch=True")
        seen: set[int] = set()
        dep_list = [
            tensor for tensor in (*dependencies, *anchors)
            if id(tensor) not in seen and not seen.add(id(tensor))
        ]
        if encoded_bases is not None:
            ext_enc = list(encoded_bases)
            if len(ext_enc) < 3:
                raise ValueError(
                    "shared-expert encoded_bases must provide (values, scale_rows, scale_mma) "
                    f"tensors, got {len(ext_enc)}"
                )
        else:
            ext_enc = []
        outputs = [
            out_projected
            if (idx == 2 and out_projected is not None)
            else torch.empty_strided(shape, stride, dtype=dtype, device=source.device)
            for idx, (shape, stride, dtype) in enumerate(self.output_layouts)
        ]
        workspace = torch.empty(self.workspace_nbytes, dtype=torch.uint8, device=source.device)
        encoded = self._allocate_functional_encoded(source)
        pending = PendingSharedExpert(source, outputs, workspace, encoded, ext_enc, split_phase=True)
        if ext_enc:
            _start_shared_expert_up_preencoded(
                source,
                ext_enc,
                self.weights,
                self.scales,
                self.gains,
                self.activation_scales,
                self.scale_kinds,
                outputs,
                workspace,
                self.plans,
                self.stream_handle,
                encoded,
                self.encoding_offsets,
                self.quantizers,
                dep_list,
            )
        else:
            _start_shared_expert_up(
                source,
                self.weights,
                self.scales,
                self.gains,
                self.activation_scales,
                self.scale_kinds,
                outputs,
                workspace,
                self.plans,
                self.stream_handle,
                encoded,
                self.encoding_offsets,
                self.quantizers,
                dep_list,
            )
        order_barrier(source, [outputs[2]])
        for anchor in anchors:
            order_barrier(anchor, [outputs[2]])
        return pending

    def start_down(
        self,
        pending: PendingSharedExpert,
        *,
        anchor: torch.Tensor | None = None,
        use_up_stream: bool = False,
    ) -> torch.Tensor:
        """Launch the shared-expert down projection on ``self.down_stream`` (or ``self.stream`` when ``use_up_stream``)."""
        if self.outputs is not None:
            raise ValueError("start_down requires functional ConcurrentSharedExpert")
        sk_offset = int(getattr(self, "streamk_offset", 0))
        sk_nbytes = int(getattr(self, "streamk_nbytes", 0))
        swiglu_alpha = float(getattr(self, "swiglu_alpha", 1.0))
        swiglu_beta = float(getattr(self, "swiglu_beta", 0.0))
        down_handle = (
            self.stream_handle
            if use_up_stream
            else getattr(self, "down_stream_handle", self.stream_handle)
        )
        if getattr(pending, "split_phase", False):
            pending._down_stream[:] = [down_handle]
        _start_shared_expert_down(
            pending.source,
            pending.outputs[2] if anchor is None else anchor,
            self.weights,
            self.scales,
            self.gains,
            self.activation_scales,
            self.scale_kinds,
            pending.outputs,
            pending.workspace,
            self.plans,
            self.activation,
            self.limit,
            self.round_silu,
            self.stream_handle,
            down_handle,
            pending.encoded,
            self.encoding_offsets,
            self.quantizers,
            sk_offset,
            sk_nbytes,
            swiglu_alpha,
            swiglu_beta,
        )
        return pending.outputs[2]

    def release_preinit(self, pending: PendingSharedExpert, routed: torch.Tensor) -> torch.Tensor:
        """Pin shared-expert scratch lifetimes after MoE pre-initialized scatter completes."""
        if self.outputs is not None:
            raise ValueError("release_preinit requires functional ConcurrentSharedExpert")
        if getattr(self, "_defer_launch", False):
            raise ValueError("release_preinit cannot be used with defer_launch=True")
        if routed is not pending.outputs[2]:
            raise ValueError("release_preinit expects routed to be the pre-initialized shared output tensor")
        scratch_outputs = [tensor for idx, tensor in enumerate(pending.outputs) if idx != 2]
        _release_shared_expert_preinit(
            pending.source,
            list(pending.external_encoded),
            routed,
            scratch_outputs,
            pending.workspace,
            pending.encoded,
        )
        return routed
