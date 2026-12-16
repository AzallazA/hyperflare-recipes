# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Selective dense MXFP8 epilogue helpers (SwiGLU+quant, K=64 packing, residual, Q-RoPE).

Uses the public ``b12x.gemm.blockscaled``, ``b12x.gemm.wo_projection``, and
``b12x.quantization.mxfp8`` epilogue contracts. Each fusion is gated to the
row-count regimes where it improves latency on SM120/SM121 while preserving
bit-exact BF16 output parity.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass, replace as _dc_replace
import inspect
import math
import weakref

import torch
from b12x.gemm import blockscaled, wo_projection
from b12x.preparation import (
    CompileJob,
    PreparedCall,
    attach_programs,
    get_num_sm,
    load_programs,
    plan_from_handle,
    require_prepared,
)
from b12x.quantization import mxfp8
from ignition.preparation.scratch import ScratchArena, prime_owners
from ignition.preparation.tensor_metadata import record_numeric_tensor
from ignition.preparation.tuning import benchmark_resource, declare, register_finalizer

from hyperflare_recipes.components import sm103_projection
from hyperflare_recipes.components.native_operator import native_contract, native_plan
from hyperflare_recipes.components.rotary import _rotate_grouped

# Measured SM120 row-count cutoffs for DenseGemmKernel tail-64 Q-RoPE.
# Beyond these thresholds the epilogue proxy-fence and shared-memory read-modify-write
# cost more than a standalone Triton grouped rotary kernel.
# 1280 covers TP3 PREFILL=7680 row-sharded attention shards (st = 7680 / (2 * 3) = 1280).
DENSE_ROPE_MAX_ROWS_QB = 1280
DENSE_ROPE_MAX_ROWS_INDEX_Q = 128

# In auto activation mode, M <= 28 uses MXFP8 A16 TC-GEMV without quantizing activations.
# From M >= 29, dense MXFP8 execution quantizes activations and benefits from fused SwiGLU+quant.
SWIGLU_QUANT_MIN_AUTO_ROWS = 29

FUSED_SWIGLU_DOWN_COMPONENT = blockscaled.SWIGLU_DOWN_COMPONENT
FUSED_SWIGLU_DOWN_DP_COMPONENT = "hyperflare.dense_epilogues.fused_swiglu_down_dp"
FUSED_SWIGLU_UP_QUANT_COMPONENT = "hyperflare.dense_epilogues.fused_swiglu_up_quant"
FusedSwiGLUDownQuery = blockscaled.SwiGLUDownQuery
_FusedSwiGLUDownState = blockscaled.SwiGLUDownState


def _has_parameters(fn, names: tuple[str, ...]) -> bool:
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return all(name in params for name in names)


def _stream_to_int(stream) -> int:
    if stream is None:
        return 0
    if isinstance(stream, int):
        return stream
    cuda_stream = getattr(stream, "cuda_stream", None)
    if cuda_stream is not None:
        return int(cuda_stream)
    return int(stream)


@contextlib.contextmanager
def _cuda_stream_context(stream, device: torch.device):
    if stream is None or device.type != "cuda":
        yield
        return
    if isinstance(stream, int):
        stream = torch.cuda.ExternalStream(stream, device=device)
    with torch.cuda.stream(stream):
        yield

# Keyed by (plan_handle, head_dim, rope_dim, rope_split, rope_inverse).
_DENSE_ROPE_RUNNERS: dict[
    tuple[int, int, int, bool, bool], blockscaled.DenseRopeRunner
] = {}


def supports_swiglu_quantize_rows() -> bool:
    """True when b12x exposes the fused SwiGLU -> BF16 round -> MXFP8 row quantizer."""
    return bool(getattr(blockscaled, "SUPPORTS_SWIGLU_QUANTIZE_ROWS", False))


def supports_k_alignment_64() -> bool:
    """True when b12x supports K-alignment 64 for MXFP8 weights and dense rows."""
    return bool(getattr(blockscaled, "SUPPORTS_K_ALIGNMENT_64", False))


def supports_dense_residual_epilogue() -> bool:
    """True when b12x DenseGemmKernel supports an opt-in BF16 residual addend."""
    return bool(getattr(blockscaled, "SUPPORTS_DENSE_RESIDUAL_EPILOGUE", False))


def supports_dense_rope_epilogue() -> bool:
    """True when b12x DenseGemmKernel supports opt-in tail-64 Q-RoPE."""
    return bool(getattr(blockscaled, "SUPPORTS_DENSE_ROPE_EPILOGUE", False))


def supports_wo_quantize_c_multirow() -> bool:
    """True when b12x wo_projection generalizes fused wo_a quantize_c beyond M <= 8."""
    return bool(getattr(wo_projection, "SUPPORTS_QUANTIZE_C_MULTIROW", False))


def should_fuse_dense_rope(rows: int, *, head_dim: int, rope_dim: int = 64) -> bool:
    """Gate DenseGemmKernel tail-64 Q-RoPE strictly to measured winning regimes."""
    if type(rows) is not int or rows <= 0 or int(rope_dim) != 64:
        return False
    if int(head_dim) == 512:
        return rows <= DENSE_ROPE_MAX_ROWS_QB
    if int(head_dim) == 128:
        return rows <= DENSE_ROPE_MAX_ROWS_INDEX_Q
    return False


def should_pack_unpadded_k64(in_features: int, device) -> bool:
    """True when a 64-aligned non-128-aligned MXFP8 weight should pack with k_alignment=64."""
    return (
        in_features > 0
        and in_features % 64 == 0
        and in_features % 128 != 0
        and supports_k_alignment_64()
        and supports_swiglu_quantize_rows()
        and not sm103_projection.is_sm103(device)
    )


def dense_rows_storage_shapes_aligned(
    rows: int, columns: int, *, k_alignment: int = 128
) -> tuple[tuple[int, ...], ...]:
    """Return MXFP8 dense-row physical base shapes for 64- or 128-aligned K."""
    if k_alignment == 128:
        return mxfp8.dense_rows_storage_shapes(rows, columns)
    return mxfp8.dense_rows_storage_shapes(rows, columns, k_alignment=k_alignment)


def _scale_mma_physical_base(scale_mma: torch.Tensor) -> torch.Tensor:
    """Return contiguous uint8 physical storage backing a canonical 6D MMA scale view."""
    if scale_mma.device.type == "cuda":
        return mxfp8.dense_scale_storage(scale_mma)
    row_tiles, k_tiles = int(scale_mma.shape[2]), int(scale_mma.shape[4])
    physical_shape = (1, row_tiles, k_tiles, 32, 4, 4)
    physical_stride = (row_tiles * k_tiles * 512, k_tiles * 512, 512, 16, 4, 1)
    return scale_mma.view(torch.uint8).as_strided(physical_shape, physical_stride)


def _scale_mma_view_from_physical(scale_mma_base: torch.Tensor) -> torch.Tensor:
    """Build the canonical 6D UE8M0 MMA view over physical [1, row_tiles, k_tiles, 32, 4, 4] storage."""
    return scale_mma_base.view(torch.float8_e8m0fnu).permute(3, 4, 1, 5, 2, 0)


def _evict_dense_rope_runner(
    key: tuple[int, int, int, bool, bool], expected_entry: object
) -> None:
    if _DENSE_ROPE_RUNNERS.get(key) is expected_entry:
        _DENSE_ROPE_RUNNERS.pop(key, None)


def _resolve_dense_rope_runner(
    plan_handle: int,
    *,
    head_dim: int,
    rope_dim: int,
    rope_split: bool,
    rope_inverse: bool = False,
) -> blockscaled.DenseRopeRunner | None:
    key = (
        int(plan_handle),
        int(head_dim),
        int(rope_dim),
        bool(rope_split),
        bool(rope_inverse),
    )
    entry = _DENSE_ROPE_RUNNERS.get(key)
    try:
        plan = plan_from_handle(plan_handle)
    except (KeyError, ValueError, RuntimeError):
        plan = None
    if plan is not None:
        current_lowering = blockscaled.dense_rope_lowering(plan)
        if current_lowering is None:
            _DENSE_ROPE_RUNNERS.pop(key, None)
            return None
        if entry is None or entry.lowering != current_lowering:
            if register_dense_gemm_rope(
                plan,
                head_dim=head_dim,
                rope_dim=rope_dim,
                rope_split=rope_split,
                rope_inverse=rope_inverse,
            ):
                entry = _DENSE_ROPE_RUNNERS.get(key)
            else:
                _DENSE_ROPE_RUNNERS.pop(key, None)
                return None
    return entry


def register_dense_gemm_rope(
    plan,
    *,
    head_dim: int,
    rope_dim: int = 64,
    rope_split: bool = True,
    rope_inverse: bool = False,
) -> bool:
    """Precompile a fused tail-64 Q-RoPE DenseGemm runner when ``plan`` is in a winning regime."""
    head_dim, rope_dim = int(head_dim), int(rope_dim)
    handle = getattr(plan, "handle", None)
    key = (
        None
        if handle is None
        else (int(handle), head_dim, rope_dim, bool(rope_split), bool(rope_inverse))
    )
    if not supports_dense_rope_epilogue():
        if key is not None:
            _DENSE_ROPE_RUNNERS.pop(key, None)
        return False
    lowering = blockscaled.dense_rope_lowering(plan)
    if (
        lowering is None
        or tuple(getattr(lowering, "mma_tiler_mn", ()) or ()) == (128, 256)
        or not should_fuse_dense_rope(int(lowering.m), head_dim=head_dim, rope_dim=rope_dim)
    ):
        if key is not None:
            _DENSE_ROPE_RUNNERS.pop(key, None)
        return False
    assert key is not None
    existing = _DENSE_ROPE_RUNNERS.get(key)
    if existing is not None and existing.lowering == lowering:
        return True
    rope_runner = blockscaled.prepare_dense_rope(
        plan,
        head_dim=head_dim,
        rope_dim=rope_dim,
        rope_split=rope_split,
        rope_inverse=rope_inverse,
    )
    if rope_runner is None:
        _DENSE_ROPE_RUNNERS.pop(key, None)
        return False
    _DENSE_ROPE_RUNNERS[key] = rope_runner
    try:
        weakref.finalize(plan, _evict_dense_rope_runner, key, rope_runner)
    except TypeError:
        pass
    return True


def has_dense_gemm_rope(
    plan_handle: int,
    *,
    head_dim: int,
    rope_dim: int = 64,
    rope_split: bool = True,
    rope_inverse: bool = False,
) -> bool:
    return (
        int(plan_handle),
        int(head_dim),
        int(rope_dim),
        bool(rope_split),
        bool(rope_inverse),
    ) in _DENSE_ROPE_RUNNERS


def run_encoded_dense_rope(
    values_base: torch.Tensor,
    mma_base: torch.Tensor,
    weight_values: torch.Tensor,
    weight_mma_base: torch.Tensor,
    output: torch.Tensor,
    plan_handle: int,
    angles: torch.Tensor,
    head_dim: int,
    rope_dim: int = 64,
    *,
    rope_split: bool = True,
    stream=None,
) -> bool:
    """Launch precompiled DenseGemm with fused Q-RoPE over preencoded MXFP8 bases."""
    rope_runner = _resolve_dense_rope_runner(
        plan_handle, head_dim=head_dim, rope_dim=rope_dim, rope_split=rope_split
    )
    if rope_runner is None:
        return False
    return blockscaled.run_encoded_dense_rope(
        rope_runner,
        values_base,
        mma_base,
        weight_values,
        weight_mma_base,
        output,
        angles,
        stream=stream,
    )


def run_quantized_dense_rope(
    source: torch.Tensor,
    weight_values: torch.Tensor,
    weight_scales: torch.Tensor,
    output: torch.Tensor,
    workspace: torch.Tensor,
    plan_handle: int,
    angles: torch.Tensor,
    head_dim: int,
    rope_dim: int = 64,
    *,
    rope_split: bool = True,
    stream=None,
) -> bool:
    """Quantize BF16 rows using the prepared blockscaled quantizer and launch fused Q-RoPE DenseGemm."""
    rope_runner = _resolve_dense_rope_runner(
        plan_handle, head_dim=head_dim, rope_dim=rope_dim, rope_split=rope_split
    )
    if rope_runner is None:
        return False
    plan = plan_from_handle(plan_handle)
    return blockscaled.run_quantized_dense_rope(
        rope_runner,
        plan,
        source,
        weight_values,
        weight_scales,
        output,
        workspace,
        angles,
        stream=stream,
    )


@torch.library.custom_op(
    "flare::mxfp8_encoded_projection_rope",
    mutates_args=("output", "workspace"),
)
def _mxfp8_encoded_projection_rope(
    values_base: torch.Tensor,
    mma_base: torch.Tensor,
    weight_values: torch.Tensor,
    weight_mma_base: torch.Tensor,
    output: torch.Tensor,
    workspace: torch.Tensor,
    plan_handle: int,
    angles: torch.Tensor,
    head_dim: int,
    rope_dim: int,
    rope_split: bool,
) -> None:
    stream = (
        torch.cuda.current_stream(values_base.device)
        if values_base.device.type == "cuda"
        else None
    )
    if run_encoded_dense_rope(
        values_base,
        mma_base,
        weight_values,
        weight_mma_base,
        output,
        plan_handle,
        angles,
        head_dim,
        rope_dim,
        rope_split=rope_split,
        stream=stream,
    ):
        return
    from b12x import gemm

    gemm.mxfp8_mm_bases(
        values_base,
        mma_base,
        weight_values,
        weight_mma_base,
        output,
        workspace,
        plan=plan_from_handle(plan_handle),
    )
    heads = output.shape[-1] // head_dim
    view = output.view(output.shape[0], heads, head_dim)
    per_cta = 8 if heads % 8 == 0 else 4
    _rotate_grouped[(view.shape[0], (heads + per_cta - 1) // per_cta)](
        view,
        angles,
        view.stride(0),
        view.stride(1),
        head_dim - rope_dim,
        heads,
        1,
        rope_split,
        per_cta,
        num_warps=1,
    )


@_mxfp8_encoded_projection_rope.register_fake
def _fake_mxfp8_encoded_projection_rope(
    values_base,
    mma_base,
    weight_values,
    weight_mma_base,
    output,
    workspace,
    plan_handle,
    angles,
    head_dim,
    rope_dim,
    rope_split,
):
    pass


def run_encoded_projection_rope(
    projection,
    values_base: torch.Tensor,
    mma_base: torch.Tensor,
    angles: torch.Tensor,
    *,
    head_dim: int,
    rope_dim: int = 64,
    rope_split: bool = True,
    weight=None,
) -> torch.Tensor:
    """Run a functional preencoded MXFP8 projection with fused Q-RoPE when registered."""
    shape, stride, dtype = projection.output_layout
    output = torch.empty_strided(shape, stride, dtype=dtype, device=values_base.device)
    workspace = torch.empty(
        projection.workspace_nbytes, dtype=torch.uint8, device=values_base.device
    )
    if weight is None:
        w_values, w_scales = projection.parts[0], projection.parts[1]
    else:
        from hyperflare_recipes.components.linear import mxfp8_scale_mma_storage

        packed = weight.weight
        w_values = packed.values
        w_scales = mxfp8_scale_mma_storage(packed.scale_mma)
        if not w_scales.is_contiguous():
            raise ValueError("dense MXFP8 MMA scales must be contiguous in F8_128x4 layout")
    _mxfp8_encoded_projection_rope(
        values_base,
        mma_base,
        w_values,
        w_scales,
        output,
        workspace,
        projection.plan.handle,
        angles,
        int(head_dim),
        int(rope_dim),
        bool(rope_split),
    )
    return output


def _can_fuse_residual(residual: torch.Tensor, output: torch.Tensor) -> bool:
    return (
        residual.is_contiguous()
        and residual.dtype == output.dtype
        and residual.shape == output.shape
        and residual.device == output.device
    )


def _device_sm_count(device: torch.device, session=None) -> int:
    if device.type == "cuda":
        return int(get_num_sm(device))
    identity = getattr(session, "device_identity", None)
    if identity is not None and getattr(identity, "sm_count", None) is not None:
        return int(identity.sm_count)
    return 170


def supports_fused_swiglu_down(
    intermediate: torch.Tensor,
    down_weight,
    output: torch.Tensor,
    *,
    activation_mode: str,
    down_bias,
    session,
) -> bool:
    """True when PreparedMLP should fuse SwiGLU + MXFP8 quantization with its MXFP8 down projection."""
    if not supports_swiglu_quantize_rows():
        return False
    if down_bias is not None or not isinstance(
        down_weight, blockscaled.MXFP8LinearWeight
    ):
        return False
    if sm103_projection.is_sm103(intermediate.device):
        return False
    if (
        intermediate.ndim != 2
        or output.ndim != 2
        or intermediate.dtype != torch.bfloat16
        or output.dtype != torch.bfloat16
        or not intermediate.is_contiguous()
        or not output.is_contiguous()
    ):
        return False
    rows, width = int(intermediate.shape[0]), int(intermediate.shape[1])
    out_features = int(output.shape[1])
    padded_k = int(down_weight.padded_in_features)
    if (
        rows <= 0
        or width != int(down_weight.in_features)
        or out_features != int(down_weight.out_features)
        or padded_k < width
        or padded_k % 64 != 0
        or out_features % 8 != 0
    ):
        return False
    if padded_k % 128 != 0 and not supports_k_alignment_64():
        return False
    if activation_mode == "a16":
        return False
    native = activation_mode == "auto" and getattr(
        session, "native_dense_activations", False
    )
    quantized_mode = activation_mode == "quantized" or native
    if not quantized_mode and rows < SWIGLU_QUANT_MIN_AUTO_ROWS:
        return False
    return blockscaled.supports_swiglu_down_policy(
        rows,
        out_features,
        padded_k,
        sm_count=_device_sm_count(intermediate.device, session),
    )


def is_fused_swiglu_down_plan(plan_handle: int) -> bool:
    try:
        return plan_from_handle(plan_handle).component_id in (
            FUSED_SWIGLU_DOWN_COMPONENT,
            FUSED_SWIGLU_DOWN_DP_COMPONENT,
        )
    except (KeyError, ValueError, RuntimeError):
        return False


def run_fused_swiglu_down(
    gate_up: torch.Tensor,
    values: torch.Tensor,
    scale_rows: torch.Tensor,
    scale_mma: torch.Tensor,
    weight_values: torch.Tensor,
    weight_mma_base: torch.Tensor,
    output: torch.Tensor,
    plan_handle: int,
    *,
    residual: torch.Tensor | None = None,
    stream=None,
    streamk_workspace: torch.Tensor | None = None,
) -> None:
    """Execute a prepared fused SwiGLU+quant -> MXFP8 DenseGemm (+ optional residual)."""
    plan = plan_from_handle(plan_handle)
    if plan.component_id == FUSED_SWIGLU_DOWN_DP_COMPONENT:
        state = require_prepared(
            plan,
            FUSED_SWIGLU_DOWN_DP_COMPONENT,
            gate_up.device if gate_up.device.type == "cuda" else None,
        )
        if stream is None and gate_up.device.type == "cuda":
            stream = torch.cuda.current_stream(gate_up.device)
        state.run(
            gate_up,
            values,
            scale_rows,
            scale_mma,
            weight_values,
            weight_mma_base,
            output,
            residual=residual,
            stream=stream,
            streamk_workspace=streamk_workspace,
        )
        return
    extra_kwargs = (
        {"streamk_workspace": streamk_workspace}
        if streamk_workspace is not None
        else {}
    )
    blockscaled.run_swiglu_down(
        plan,
        gate_up,
        values,
        scale_rows,
        scale_mma,
        weight_values,
        weight_mma_base,
        output,
        residual=residual,
        stream=stream,
        **extra_kwargs,
    )


@torch.library.custom_op(
    "flare::swiglu_mxfp8_down",
    mutates_args=("values", "scale_rows", "scale_mma", "output"),
)
def _swiglu_mxfp8_down_op(
    gate_up: torch.Tensor,
    values: torch.Tensor,
    scale_rows: torch.Tensor,
    scale_mma: torch.Tensor,
    weight_values: torch.Tensor,
    weight_mma_base: torch.Tensor,
    output: torch.Tensor,
    plan_handle: int,
) -> None:
    run_fused_swiglu_down(
        gate_up,
        values,
        scale_rows,
        scale_mma,
        weight_values,
        weight_mma_base,
        output,
        plan_handle,
    )


@_swiglu_mxfp8_down_op.register_fake
def _fake_swiglu_mxfp8_down_op(
    gate_up,
    values,
    scale_rows,
    scale_mma,
    weight_values,
    weight_mma_base,
    output,
    plan_handle,
):
    pass


@torch.library.custom_op(
    "flare::swiglu_mxfp8_down_sk",
    mutates_args=("values", "scale_rows", "scale_mma", "streamk_workspace", "output"),
)
def _swiglu_mxfp8_down_sk_op(
    gate_up: torch.Tensor,
    values: torch.Tensor,
    scale_rows: torch.Tensor,
    scale_mma: torch.Tensor,
    streamk_workspace: torch.Tensor,
    weight_values: torch.Tensor,
    weight_mma_base: torch.Tensor,
    output: torch.Tensor,
    plan_handle: int,
) -> None:
    run_fused_swiglu_down(
        gate_up,
        values,
        scale_rows,
        scale_mma,
        weight_values,
        weight_mma_base,
        output,
        plan_handle,
        streamk_workspace=streamk_workspace,
    )


@_swiglu_mxfp8_down_sk_op.register_fake
def _fake_swiglu_mxfp8_down_sk_op(
    gate_up,
    values,
    scale_rows,
    scale_mma,
    streamk_workspace,
    weight_values,
    weight_mma_base,
    output,
    plan_handle,
):
    pass


@torch.library.custom_op(
    "flare::swiglu_mxfp8_down_residual",
    mutates_args=("values", "scale_rows", "scale_mma", "output"),
)
def _swiglu_mxfp8_down_residual_op(
    gate_up: torch.Tensor,
    values: torch.Tensor,
    scale_rows: torch.Tensor,
    scale_mma: torch.Tensor,
    weight_values: torch.Tensor,
    weight_mma_base: torch.Tensor,
    residual: torch.Tensor,
    output: torch.Tensor,
    plan_handle: int,
) -> None:
    run_fused_swiglu_down(
        gate_up,
        values,
        scale_rows,
        scale_mma,
        weight_values,
        weight_mma_base,
        output,
        plan_handle,
        residual=residual,
    )


@_swiglu_mxfp8_down_residual_op.register_fake
def _fake_swiglu_mxfp8_down_residual_op(
    gate_up,
    values,
    scale_rows,
    scale_mma,
    weight_values,
    weight_mma_base,
    residual,
    output,
    plan_handle,
):
    pass


def allocate_mxfp8_activation_bases(
    encoded_layout: tuple[tuple[tuple[int, ...], torch.dtype], ...],
    rows: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Allocate contiguous MXFP8 activation bases; fill padded MMA scale rows with UE8M0 1.0."""
    (val_shape, val_dtype), (row_shape, row_dtype), (mma_shape, mma_dtype) = (
        encoded_layout
    )
    values = torch.empty(val_shape, dtype=val_dtype, device=device)
    scale_rows = torch.empty(row_shape, dtype=row_dtype, device=device)
    if rows % 128 == 0:
        scale_mma = torch.empty(mma_shape, dtype=mma_dtype, device=device)
    else:
        scale_mma = torch.full(mma_shape, 127, dtype=mma_dtype, device=device)
    return values, scale_rows, scale_mma


def _mxfp8_activation_bases_nbytes(
    encoded_layout: tuple[tuple[tuple[int, ...], torch.dtype], ...],
) -> int:
    """Return the 256-byte-aligned byte capacity needed for the three MXFP8 activation bases."""
    return sum(
        (math.prod(shape) * dtype.itemsize + 255) // 256 * 256
        for shape, dtype in encoded_layout
    )


def mxfp8_bases_from_byte_buffer(
    storage: torch.Tensor,
    encoded_layout: tuple[tuple[tuple[int, ...], torch.dtype], ...],
    rows: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Slice 256-byte-aligned MXFP8 activation bases from a contiguous uint8 byte buffer."""
    views = []
    offset = 0
    for shape, dtype in encoded_layout:
        size = math.prod(shape) * dtype.itemsize
        views.append(storage.narrow(0, offset, size).view(dtype).reshape(shape))
        offset += (size + 255) // 256 * 256
    values, scale_rows, scale_mma = views
    if rows % 128 != 0 and storage.device.type != "meta":
        scale_mma.fill_(127)
    return values, scale_rows, scale_mma


def _mxfp8_bases_from_workspace(
    workspace,
    encoded_layout: tuple[tuple[tuple[int, ...], torch.dtype], ...],
    rows: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Slice declaration or bound MXFP8 activation bases from preparation workspace when available."""
    if isinstance(workspace, ScratchArena):
        values, scale_rows, scale_mma = workspace.views(*encoded_layout)
        if rows % 128 != 0 and device.type != "meta":
            scale_mma.fill_(127)
        return values, scale_rows, scale_mma
    if (
        isinstance(workspace, torch.Tensor)
        and workspace.dtype == torch.uint8
        and workspace.ndim == 1
        and workspace.is_contiguous()
        and workspace.device == device
        and workspace.nbytes >= _mxfp8_activation_bases_nbytes(encoded_layout)
    ):
        return mxfp8_bases_from_byte_buffer(workspace, encoded_layout, rows)
    return allocate_mxfp8_activation_bases(encoded_layout, rows, device)


def _align_streamk_nbytes(nbytes: int) -> int:
    """Round Stream-K workspace byte requirement up to a 4-byte float32 boundary."""
    raw = int(nbytes)
    return 0 if raw <= 0 else ((raw + 3) // 4) * 4


def _carve_sk_workspace(
    ref_ws,
    bases_nbytes: int,
    sk_bytes: int,
    device: torch.device,
) -> torch.Tensor | None:
    """Slice or allocate a 4-byte-aligned float32 Stream-K workspace disjoint from bases."""
    aligned_sk = _align_streamk_nbytes(sk_bytes)
    if aligned_sk <= 0:
        return None
    if bases_nbytes < 0 or bases_nbytes % 4 != 0:
        raise ValueError(
            f"Stream-K workspace offset must be a non-negative multiple of 4, got {bases_nbytes}"
        )
    if isinstance(ref_ws, ScratchArena):
        _, sk_u8 = ref_ws.views(
            ((bases_nbytes,), torch.uint8), ((aligned_sk,), torch.uint8)
        )
        return sk_u8.view(torch.float32)
    if isinstance(ref_ws, torch.Tensor):
        if (
            ref_ws.dtype != torch.uint8
            or ref_ws.ndim != 1
            or not ref_ws.is_contiguous()
            or ref_ws.device != device
        ):
            raise ValueError(
                "fused SwiGLU down tensor workspace must be a contiguous 1D uint8 tensor on the target device"
            )
        if ref_ws.nbytes < bases_nbytes + aligned_sk:
            raise ValueError(
                f"fused SwiGLU down workspace ({ref_ws.nbytes} B) is smaller than "
                f"bases ({bases_nbytes} B) + Stream-K scratch ({aligned_sk} B)"
            )
        return ref_ws.narrow(0, bases_nbytes, aligned_sk).view(torch.float32)
    if ref_ws is None:
        return torch.empty(aligned_sk // 4, dtype=torch.float32, device=device)
    raise TypeError(
        f"unsupported fused SwiGLU down workspace type: {type(ref_ws).__name__}"
    )


class PreparedFusedSwiGLUDown:
    """Fused SwiGLU -> BF16 round -> MXFP8 quantization -> DenseGemm down projection.

    Replaces separate hyperconnection.run_swiglu + activation quantization + down
    projection when the down weight is MXFP8 and the row count is in the quantized
    regime. Supports unpadded K%64==0 weights (k_alignment=64) and an optional
    BF16 residual addend fused into the non-Stream-K GEMM epilogue. When b12x
    autotuning selects a Stream-K (``uses_128x256``) candidate, residual addends
    are applied via an explicit post-GEMM BF16 ``output + residual`` add
    (introducing a BF16 round-trip instead of FP32 epilogue accumulation);
    autotune benchmarks include the residual path so Stream-K only wins when
    the combined GEMM + unfused residual add beats the fused residual kernel.
    """

    is_fused_swiglu_down = True

    def __init__(
        self,
        gate_up: torch.Tensor,
        weight,
        output: torch.Tensor,
        *,
        session,
        name: str,
        workspace: ScratchArena | torch.Tensor | None = None,
        limit: float = float("inf"),
        round_silu: bool = True,
        clamp_after_silu: bool = False,
        swiglu_alpha: float = 1.0,
        swiglu_beta: float = 0.0,
        shdn_dp_tactics: bool = False,
    ) -> None:
        self.weight = weight
        self.output = output
        self.bias = None
        self.workspace = workspace
        self.preparation_arena = (
            workspace if isinstance(workspace, ScratchArena) else None
        )
        self.quantizer_plan = None
        self.encoded = None
        self.rows = int(gate_up.shape[0])
        self.width = int(gate_up.shape[1]) // 2
        self.padded_k = int(weight.padded_in_features)
        self.out_features = int(weight.out_features)
        self.k_alignment = 64 if self.padded_k % 128 != 0 else 128
        self.supports_residual = supports_dense_residual_epilogue()
        packed = weight.weight
        self.parts = (packed.values, _scale_mma_physical_base(packed.scale_mma), None)
        for tensor in (packed.values, packed.scale_rows, packed.scale_mma):
            if tensor is not None:
                record_numeric_tensor(tensor)

        val_shape, _, mma_shape = dense_rows_storage_shapes_aligned(
            self.rows, self.padded_k, k_alignment=self.k_alignment
        )
        # Downstream DenseGemm consumes scale_mma exclusively, so scale_rows writes are
        # disabled explicitly (flashinfer#342) and only a (1, 1) placeholder is allocated.
        self.encoded_layout = (
            (val_shape, torch.float8_e4m3fn),
            ((1, 1), torch.uint8),
            (mma_shape, torch.uint8),
        )
        device = gate_up.device
        sm_count_decl = _device_sm_count(device, session)
        bases_nbytes = _mxfp8_activation_bases_nbytes(self.encoded_layout)
        self._bases_nbytes = bases_nbytes
        self.streamk_nbytes = 0
        self.streamk_workspace = None
        self.encoded_bases = _mxfp8_bases_from_workspace(
            workspace, self.encoded_layout, self.rows, device
        )
        limit_finite = limit != float("inf")
        query = FusedSwiGLUDownQuery(
            rows=self.rows,
            width=self.width,
            padded_k=self.padded_k,
            out_features=self.out_features,
            limit_finite=limit_finite,
            limit=float(limit) if limit_finite else 0.0,
            round_silu=bool(round_silu),
            clamp_after_silu=bool(clamp_after_silu),
            swiglu_alpha=float(swiglu_alpha),
            swiglu_beta=float(swiglu_beta),
            residual_capable=self.supports_residual,
            write_scale_rows=False,
        )
        self._query = query
        self._sm_count = sm_count_decl
        use_dp_contract = bool(
            shdn_dp_tactics
            and self.rows >= 512
            and self.padded_k % 128 == 0
            and _prefill_128x256_v15_available()
        )
        self.use_dp_contract = use_dp_contract
        if use_dp_contract:
            dp_query = FusedSwiGLUDownDPQuery(
                rows=self.rows,
                width=self.width,
                padded_k=self.padded_k,
                out_features=self.out_features,
                limit_finite=limit_finite,
                limit=float(limit) if limit_finite else 0.0,
                round_silu=bool(round_silu),
                clamp_after_silu=bool(clamp_after_silu),
                swiglu_alpha=float(swiglu_alpha),
                swiglu_beta=float(swiglu_beta),
                residual_capable=self.supports_residual,
            )
            dp_payload = FUSED_SWIGLU_DOWN_DP_CONTRACT.encode_query(dp_query)
            self.plan = native_plan(
                contract=FUSED_SWIGLU_DOWN_DP_CONTRACT,
                query=dp_query,
                device=device,
                scratch_bytes=lambda tactic: (
                    bases_nbytes
                    + _swiglu_down_dp_streamk_bytes(
                        self.rows, self.out_features, self.padded_k, sm_count_decl, tactic
                    )
                ),
                materialize=lambda tactic: _materialize_fused_swiglu_down_dp(
                    dp_query, device, tactic=tactic
                ),
                compile_jobs=lambda tactic, detected: (
                    CompileJob.create(
                        "hyperflare_recipes.components.dense_epilogues:compile_fused_swiglu_down_dp",
                        dp_payload,
                        CompileJob.DEVICE_ORDINAL,
                        detected.identity.sm_count,
                        tactic,
                    ),
                ),
            )
        else:
            self.plan = blockscaled.plan_swiglu_down(
                query, device=device, scratch_bytes=bases_nbytes
            )
        encoded_layout = self.encoded_layout
        rows = self.rows
        self._decl_refs: list[object] = [gate_up, output, workspace, self.parts]
        decl_refs = self._decl_refs

        def _prepare_call(state):
            ref_gate_up, ref_output, ref_workspace, ref_parts = decl_refs
            if ref_gate_up is None:
                raise RuntimeError(
                    "fused SwiGLU down declaration examples were already released"
                )
            active_bases = _mxfp8_bases_from_workspace(
                ref_workspace, encoded_layout, rows, device
            )
            sk_ws = _carve_sk_workspace(
                ref_workspace, bases_nbytes, self.streamk_bytes_for_state(state), device
            )
            sk_kw = {"streamk_workspace": sk_ws} if sk_ws is not None else {}
            return PreparedCall(
                run=lambda: state.run(
                    ref_gate_up,
                    active_bases[0],
                    active_bases[1],
                    active_bases[2],
                    ref_parts[0],
                    ref_parts[1],
                    ref_output,
                    **sk_kw,
                ),
                owners=prime_owners(
                    ref_workspace,
                    ref_gate_up,
                    ref_output,
                    *active_bases,
                    *((sk_ws,) if sk_ws is not None else ()),
                    ref_parts[0],
                    ref_parts[1],
                ),
            )

        def _benchmark_call(state):
            ref_gate_up, ref_output, ref_workspace, ref_parts = decl_refs
            if ref_gate_up is None:
                raise RuntimeError(
                    "fused SwiGLU down declaration examples were already released"
                )
            bench_residual = self.supports_residual and ref_output.is_contiguous()

            def make_inputs():
                gen = torch.Generator(device=device).manual_seed(4123)
                seed = (
                    torch.randn(
                        ref_gate_up.shape,
                        dtype=ref_gate_up.dtype,
                        device=device,
                        generator=gen,
                    )
                    * 0.125
                )
                res_buf = (
                    torch.randn(
                        ref_output.shape,
                        dtype=ref_output.dtype,
                        device=device,
                        generator=gen,
                    )
                    * 0.125
                    if bench_residual
                    else None
                )
                return seed, torch.empty_like(ref_gate_up), torch.empty_like(ref_output), res_buf

            seed, inp, out_buf, res_buf = benchmark_resource(
                session, ("swiglu_down", name), make_inputs
            )
            active_bases = _mxfp8_bases_from_workspace(
                ref_workspace, encoded_layout, rows, device
            )
            sk_ws = _carve_sk_workspace(
                ref_workspace, bases_nbytes, self.streamk_bytes_for_state(state), device
            )
            run_kw = {}
            if sk_ws is not None:
                run_kw["streamk_workspace"] = sk_ws
            if res_buf is not None:
                # Benchmark residual-capable plans with a residual addend so autotune compares
                # non-Stream-K fused FP32 residual against Stream-K + unfused BF16 output.add_.
                run_kw["residual"] = res_buf
            return PreparedCall(
                run=lambda: state.run(
                    inp,
                    active_bases[0],
                    active_bases[1],
                    active_bases[2],
                    ref_parts[0],
                    ref_parts[1],
                    out_buf,
                    **run_kw,
                ),
                output=out_buf,
                produce=lambda: inp.copy_(seed),
                owners=(
                    seed,
                    inp,
                    out_buf,
                    *((res_buf,) if res_buf is not None else ()),
                    *prime_owners(
                        ref_workspace,
                        *active_bases,
                        *((sk_ws,) if sk_ws is not None else ()),
                        ref_parts[0],
                        ref_parts[1],
                    ),
                ),
            )

        declare(
            session,
            (
                self.plan.request(
                    name=name,
                    prepare_call=_prepare_call,
                    benchmark_call=_benchmark_call,
                ),
            ),
        )
        self.output_layout = None

        def _finalize_preparation() -> None:
            decl_refs[:] = [None, None, None, None]
            _, self.streamk_nbytes = self.scratch_layout()
            if self.output is None:
                self.encoded_bases = None
                self.streamk_workspace = None
                self.workspace = None
                self.preparation_arena = None
            elif isinstance(self.workspace, ScratchArena):
                self.encoded_bases = _mxfp8_bases_from_workspace(
                    self.workspace, self.encoded_layout, self.rows, device
                )
                self.streamk_workspace = _carve_sk_workspace(
                    self.workspace, bases_nbytes, self.streamk_nbytes, device
                )
            elif self.streamk_nbytes > 0:
                self.streamk_workspace = _carve_sk_workspace(
                    self.workspace, bases_nbytes, self.streamk_nbytes, device
                )

        register_finalizer(
            session, _finalize_preparation, workspace=self.preparation_arena
        )

    def streamk_bytes_for_state(self, state) -> int:
        """Return 4-byte-aligned Stream-K scratch bytes required by ``state`` (0 when inactive)."""
        if state is None or not getattr(state, "uses_128x256", False):
            return 0
        streamk_bytes_fn = getattr(blockscaled, "swiglu_down_streamk_bytes", None)
        if streamk_bytes_fn is None:
            raise RuntimeError(
                "Stream-K SwiGLU-down state (uses_128x256=True) requires "
                "b12x.gemm.blockscaled.swiglu_down_streamk_bytes (flashinfer#342)"
            )
        return _align_streamk_nbytes(
            streamk_bytes_fn(
                self._query.rows,
                self._query.out_features,
                self._query.padded_k,
                self._sm_count,
                "cutedsl_128x256_k64",
            )
        )

    def scratch_layout(self) -> tuple[int, int]:
        """Return ``(bases_nbytes, aligned_streamk_nbytes)`` for this prepared projection."""
        bases_nbytes = int(self._bases_nbytes)
        prepared_state = getattr(getattr(self.plan, "_prepared", None), "state", None)
        if prepared_state is not None:
            return bases_nbytes, self.streamk_bytes_for_state(prepared_state)
        total_req = int(self.plan.memory_requirements().scratch_nbytes)
        return bases_nbytes, _align_streamk_nbytes(max(total_req - bases_nbytes, 0))

    @classmethod
    def scratch_layout_of(cls, projection) -> tuple[int, int]:
        """Return ``(bases_nbytes, aligned_streamk_nbytes)`` for a prepared fused SwiGLU-down projection."""
        if isinstance(projection, cls):
            return projection.scratch_layout()
        bases_nbytes = int(getattr(projection, "_bases_nbytes", 0))
        if bases_nbytes <= 0:
            bases_nbytes = _mxfp8_activation_bases_nbytes(projection.encoded_layout)
        sk_nbytes = int(getattr(projection, "streamk_nbytes", 0))
        if sk_nbytes <= 0:
            total_req = int(projection.plan.memory_requirements().scratch_nbytes)
            sk_nbytes = max(total_req - bases_nbytes, 0)
        return bases_nbytes, _align_streamk_nbytes(sk_nbytes)

    def functional(self, *, session):
        if self.output is not None:
            self.output_layout = (
                tuple(self.output.shape),
                self.output.stride(),
                self.output.dtype,
            )
            self.output = None
            self.encoded_bases = None
            self.streamk_workspace = None
            self.workspace = None
            register_finalizer(
                session, self._finalize_functional, workspace=self.preparation_arena
            )
        return self

    def _finalize_functional(self) -> None:
        self._decl_refs[:] = [None, None, None, None]
        self.encoded_bases = None
        self.streamk_workspace = None
        self.workspace = None
        self.preparation_arena = None

    def __call__(
        self, gate_up: torch.Tensor, *, residual: torch.Tensor | None = None
    ) -> torch.Tensor:
        output = self.output
        if output is None:
            shape, stride, dtype = self.output_layout
            output = torch.empty_strided(
                shape, stride, dtype=dtype, device=gate_up.device
            )
            values, scale_rows, scale_mma = allocate_mxfp8_activation_bases(
                self.encoded_layout, int(gate_up.shape[0]), gate_up.device
            )
            aligned_sk = _align_streamk_nbytes(self.streamk_nbytes)
            sk_ws = (
                torch.empty(
                    aligned_sk // 4,
                    dtype=torch.float32,
                    device=gate_up.device,
                )
                if aligned_sk > 0
                else None
            )
        else:
            values, scale_rows, scale_mma = self.encoded_bases
            sk_ws = self.streamk_workspace
        # Fused FP32-accumulated residual epilogue is only supported on the non-Stream-K kernel;
        # when Stream-K is active (sk_ws is not None), run the Stream-K op and apply an explicit
        # BF16 ``output + residual`` add (with a BF16 round-trip between GEMM output and add).
        if (
            residual is not None
            and self.supports_residual
            and _can_fuse_residual(residual, output)
            and sk_ws is None
        ):
            _swiglu_mxfp8_down_residual_op(
                gate_up,
                values,
                scale_rows,
                scale_mma,
                self.parts[0],
                self.parts[1],
                residual,
                output,
                self.plan.handle,
            )
            return output
        if sk_ws is not None:
            _swiglu_mxfp8_down_sk_op(
                gate_up,
                values,
                scale_rows,
                scale_mma,
                sk_ws,
                self.parts[0],
                self.parts[1],
                output,
                self.plan.handle,
            )
        else:
            _swiglu_mxfp8_down_op(
                gate_up,
                values,
                scale_rows,
                scale_mma,
                self.parts[0],
                self.parts[1],
                output,
                self.plan.handle,
            )
        if residual is not None:
            return output + residual
        return output


# ---------------------------------------------------------------------------
# Prefill128x256 v15 data-parallel SwiGLU-down tactics (0 B Stream-K scratch)
# ---------------------------------------------------------------------------

_SHDN_V15_DP_TACTICS: tuple[str, ...] = (
    "cutedsl_128x256_k64_v15_241_dp",
    "cutedsl_128x256_k64_v15_421_dp",
)
_SWIGLU_DOWN_DP_TACTIC_SPECS: dict[str, tuple[tuple[int, int], int]] = {
    "cutedsl_128x256_k64_v15_241_dp": ((128, 256), 64),
    "cutedsl_128x256_k64_v15_421_dp": ((128, 256), 64),
    "cutedsl_128x128_k128": ((128, 128), 128),
    "cutedsl_128x128_k64": ((128, 128), 64),
    "cutedsl_128x128_k64_raster": ((128, 128), 64),
    "cutedsl_128x256_k64": ((128, 256), 64),
    "cutedsl_128x256_k64_raster": ((128, 256), 64),
    "cutedsl_128x64_k128": ((128, 64), 128),
    "cutedsl_64x128_k128": ((64, 128), 128),
}
_SWIGLU_DOWN_DP_RASTER_TACTICS: frozenset[str] = frozenset(
    {"cutedsl_128x128_k64_raster", "cutedsl_128x256_k64_raster"}
)


def _prefill_128x256_v15_available() -> bool:
    try:
        from b12x._lib.dense_gemm.config import _prefill_128x256_v15_enabled
    except ImportError:
        return False
    return bool(_prefill_128x256_v15_enabled())


def _swiglu_down_dp_prefill_flags(
    tactic: str,
) -> tuple[bool | None, bool | None, bool | None]:
    """Decode explicit Prefill128x256 v15 DP tactics into ``(prefill_v15, prefill_atom_241, prefill_streamk)``."""
    if tactic == "cutedsl_128x256_k64_v15_241_dp":
        return True, True, False
    if tactic == "cutedsl_128x256_k64_v15_421_dp":
        return True, False, False
    return None, None, None


def _swiglu_down_dp_streamk_bytes(
    rows: int, out_features: int, padded_k: int, sm_count: int, tactic: str
) -> int:
    spec = _SWIGLU_DOWN_DP_TACTIC_SPECS.get(tactic)
    if spec is None or spec[0] != (128, 256):
        return 0
    if _swiglu_down_dp_prefill_flags(tactic)[2] is False:
        return 0
    try:
        from b12x._lib.dense_gemm._prefill_128x256 import streamk_required_bytes
        from b12x._lib.dense_gemm.config import (
            _prefill_128x256_streamk_enabled,
            _prefill_128x256_v15_enabled,
        )
    except ImportError:
        return 0
    if not (_prefill_128x256_v15_enabled() and _prefill_128x256_streamk_enabled()):
        return 0
    return _align_streamk_nbytes(
        int(streamk_required_bytes(rows, out_features, 1, padded_k, sm_count))
    )


@dataclass(frozen=True)
class FusedSwiGLUDownDPQuery:
    rows: int
    width: int
    padded_k: int
    out_features: int
    limit_finite: bool
    limit: float
    round_silu: bool
    clamp_after_silu: bool
    swiglu_alpha: float
    swiglu_beta: float
    residual_capable: bool


def _fused_swiglu_down_dp_tactics(query: FusedSwiGLUDownDPQuery) -> tuple[str, ...]:
    tactics: list[str] = [*_SHDN_V15_DP_TACTICS, "cutedsl"]
    for name, (tiler_mn, tile_k) in _SWIGLU_DOWN_DP_TACTIC_SPECS.items():
        if name in _SHDN_V15_DP_TACTICS:
            continue
        if tile_k == 128 and query.padded_k % 128 != 0:
            continue
        if tile_k == 64 and tiler_mn[0] != 128:
            continue
        tactics.append(name)
    return tuple(tactics)


FUSED_SWIGLU_DOWN_DP_CONTRACT = native_contract(
    component_id=FUSED_SWIGLU_DOWN_DP_COMPONENT,
    query_type=FusedSwiGLUDownDPQuery,
    tactics=_fused_swiglu_down_dp_tactics,
)


def _resolve_fused_swiglu_down_dp_policy(
    rows: int, out_features: int, padded_k: int, sm_count: int, *, tactic: str = "cutedsl"
):
    import cutlass
    from b12x._lib.dense_gemm.config import _dense_gemm_policy_for
    from b12x._lib.dense_gemm.policy import (
        _select_default_dense_gemm_plan,
        _select_mxfp8_tile_k,
        _validate_mxfp8_bk64_plan,
    )

    default_plan = _select_default_dense_gemm_plan(
        rows,
        out_features,
        padded_k,
        sm_count,
        is_mxfp8=True,
        expected_m=rows,
    )
    if tactic in _SWIGLU_DOWN_DP_TACTIC_SPECS:
        tiler_mn, tile_k = _SWIGLU_DOWN_DP_TACTIC_SPECS[tactic]
        default_plan = _dc_replace(default_plan, mma_tiler_mn=tiler_mn, swap_ab=False)
    else:
        tile_k = _select_mxfp8_tile_k(rows, out_features, padded_k, rows, sm_count)
        if default_plan.mma_tiler_mn[0] != 128 and padded_k % 128 == 0:
            tile_k = 128
    if _has_parameters(_validate_mxfp8_bk64_plan, ("allow_short_m",)):
        _validate_mxfp8_bk64_plan(
            tile_k,
            default_plan.mma_tiler_mn,
            default_plan.swap_ab,
            allow_short_m=(padded_k % 128 != 0),
        )
    else:
        _validate_mxfp8_bk64_plan(
            tile_k, default_plan.mma_tiler_mn, default_plan.swap_ab
        )
    prefill_mxfp8 = rows >= 512
    policy = _dense_gemm_policy_for(
        m=rows,
        n=out_features,
        k=padded_k,
        l=1,
        ab_dtype=cutlass.Float8E4M3FN,
        c_dtype=cutlass.BFloat16,
        mma_tiler_mn=default_plan.mma_tiler_mn,
        cluster_shape_mn=(1, 1),
        sm_count=sm_count,
        tile_k=tile_k,
        expected_m=rows,
        generalize_mxfp8_split_k=prefill_mxfp8,
        allow_bf16_atomic_reduction=False,
    )
    if prefill_mxfp8 and policy.split_k_slices != 1:
        policy = _dc_replace(policy, split_k_slices=1)
    if tactic in _SWIGLU_DOWN_DP_RASTER_TACTICS or (
        rows >= 8192 and policy.large_m_unroll
    ):
        policy = _dc_replace(policy, preserve_raster=True)
    return default_plan, tile_k, policy


@dataclass(frozen=True)
class _FusedSwiGLUDownDPState:
    query: FusedSwiGLUDownDPQuery
    device: torch.device
    swiglu_quant: object
    dense: object
    dense_residual: object | None
    alpha_one: torch.Tensor
    writes_scale_rows: bool = False
    uses_128x256: bool = False

    def run(
        self,
        gate_up: torch.Tensor,
        values: torch.Tensor,
        scale_rows: torch.Tensor,
        scale_mma: torch.Tensor,
        weight_values: torch.Tensor,
        weight_mma_base: torch.Tensor,
        output: torch.Tensor,
        *,
        residual: torch.Tensor | None = None,
        stream=None,
        streamk_workspace: torch.Tensor | None = None,
    ) -> None:
        rows = int(gate_up.shape[0])
        k = self.query.padded_k
        n = self.query.out_features
        sfa = _scale_mma_view_from_physical(scale_mma)
        sfb = _scale_mma_view_from_physical(weight_mma_base)
        stream_int = _stream_to_int(stream)
        scale_rows_arg = scale_rows.view(rows, -1) if self.writes_scale_rows else scale_rows
        dense_sk_kwargs = (
            {"streamk_workspace_gpu": streamk_workspace}
            if (self.uses_128x256 and streamk_workspace is not None)
            else {}
        )
        with _cuda_stream_context(stream, gate_up.device):
            self.swiglu_quant(
                gate_up,
                values,
                scale_rows_arg,
                scale_mma.view(-1),
            )
            if residual is not None:
                if self.dense_residual is None or not _can_fuse_residual(
                    residual, output
                ):
                    self.dense(
                        a_tensor_gpu=values.view(rows, k, 1),
                        b_tensor_gpu=weight_values.view(n, k, 1),
                        sfa_tensor_gpu=sfa,
                        sfb_tensor_gpu=sfb,
                        c_tensor_gpu=output.view(rows, n, 1),
                        alpha_tensor_gpu=self.alpha_one,
                        stream_int=stream_int,
                        **dense_sk_kwargs,
                    )
                    output.add_(residual)
                    return
                self.dense_residual(
                    a_tensor_gpu=values.view(rows, k, 1),
                    b_tensor_gpu=weight_values.view(n, k, 1),
                    sfa_tensor_gpu=sfa,
                    sfb_tensor_gpu=sfb,
                    c_tensor_gpu=output.view(rows, n, 1),
                    alpha_tensor_gpu=self.alpha_one,
                    stream_int=stream_int,
                    residual_gpu=residual.view(rows, n, 1),
                )
                return
            self.dense(
                a_tensor_gpu=values.view(rows, k, 1),
                b_tensor_gpu=weight_values.view(n, k, 1),
                sfa_tensor_gpu=sfa,
                sfb_tensor_gpu=sfb,
                c_tensor_gpu=output.view(rows, n, 1),
                alpha_tensor_gpu=self.alpha_one,
                stream_int=stream_int,
                **dense_sk_kwargs,
            )


def compile_fused_swiglu_down_dp(
    query_payload: dict[str, object],
    device_ordinal: int,
    sm_count: int,
    tactic: str = "cutedsl_128x256_k64_v15_241_dp",
) -> dict[str, object]:
    """Compile SwiGLU+MXFP8 quantizer and Prefill128x256 v15 DP DenseGemm programs."""
    query = FusedSwiGLUDownDPQuery(**dict(query_payload))
    ordinal = int(device_ordinal)
    sm_count = int(sm_count)
    default_plan, tile_k, policy = _resolve_fused_swiglu_down_dp_policy(
        query.rows, query.out_features, query.padded_k, sm_count, tactic=tactic
    )
    if policy.split_k_slices != 1:
        raise ValueError(
            f"fused SwiGLU+MXFP8 down projection requires split_k_slices == 1, got {policy.split_k_slices}"
        )
    import cutlass
    import b12x._lib.quant.mxfp8_rows as _mxfp8_rows_mod
    from b12x._lib.dense_gemm.compile import _get_compiled_dense_gemm
    from b12x._lib.quant.mxfp8_rows import (
        _get_compiled_swiglu_mxfp8_rows_quant,
        mxfp8_rows_quant_launch_options,
    )

    _swiglu_launch_opts = getattr(
        _mxfp8_rows_mod, "swiglu_mxfp8_rows_quant_launch_options", None
    )
    if _swiglu_launch_opts is not None:
        subgroup_width, threads = _swiglu_launch_opts(query.rows)
    else:
        subgroup_width, threads = mxfp8_rows_quant_launch_options(query.rows, "linear")
    limit = float(query.limit) if query.limit_finite else float("inf")
    skip_scale_rows = _has_parameters(
        _get_compiled_swiglu_mxfp8_rows_quant, ("write_scale_rows",)
    )
    quant_extra = {"write_scale_rows": False} if skip_scale_rows else {}
    with torch.cuda.device(ordinal):
        swiglu_quant = _get_compiled_swiglu_mxfp8_rows_quant(
            query.width,
            query.padded_k,
            subgroup_width,
            threads,
            limit,
            query.round_silu,
            query.clamp_after_silu,
            query.swiglu_alpha,
            query.swiglu_beta,
            0.0,
            False,
            device_ordinal=ordinal,
            sm_count=sm_count,
            **quant_extra,
        )
        common: dict[str, object] = {
            "n": query.out_features,
            "k": query.padded_k,
            "l": 1,
            "c_l": 1,
            "a_major": "k",
            "b_major": "k",
            "c_major": "n",
            "ab_dtype": cutlass.Float8E4M3FN,
            "sf_dtype": cutlass.Float8E8M0FNU,
            "c_dtype": cutlass.BFloat16,
            "alpha_dtype": cutlass.Float32,
            "sf_vec_size": 32,
            "mma_k": 32,
            "tile_k": tile_k,
            "mma_tiler_mn": default_plan.mma_tiler_mn,
            "cluster_shape_mn": (1, 1),
            "policy": policy,
            "sm_count": sm_count,
            "sm_version": "sm_120",
            "load_path": default_plan.load_path,
            "swap_ab": default_plan.swap_ab,
            "sfb_k_reuse": False,
            "b_tile_major": False,
            "alpha_is_one": True,
            "device_ordinal": ordinal,
        }
        prefill_v15, prefill_atom_241, prefill_streamk = _swiglu_down_dp_prefill_flags(
            tactic
        )
        if prefill_v15 is not None and _has_parameters(
            _get_compiled_dense_gemm, ("prefill_v15",)
        ):
            common["prefill_v15"] = prefill_v15
        if prefill_atom_241 is not None and _has_parameters(
            _get_compiled_dense_gemm, ("prefill_atom_241",)
        ):
            common["prefill_atom_241"] = prefill_atom_241
        if prefill_streamk is not None and _has_parameters(
            _get_compiled_dense_gemm, ("prefill_streamk",)
        ):
            common["prefill_streamk"] = prefill_streamk
        dense = _get_compiled_dense_gemm(**common)
        dense_residual = None
        if (
            query.residual_capable
            and supports_dense_residual_epilogue()
            and not default_plan.swap_ab
            and default_plan.mma_tiler_mn != (128, 256)
            and policy.split_k_slices == 1
        ):
            dense_residual = _get_compiled_dense_gemm(**common, has_residual=True)
    programs: dict[str, object] = {"swiglu_quant": swiglu_quant, "dense": dense}
    if dense_residual is not None:
        programs["dense_residual"] = dense_residual
    return programs


def _materialize_fused_swiglu_down_dp(
    query: FusedSwiGLUDownDPQuery,
    device: torch.device,
    tactic: str = "cutedsl_128x256_k64_v15_241_dp",
) -> _FusedSwiGLUDownDPState:
    from b12x._lib.dense_gemm.buffers import _cached_alpha_one
    from b12x._lib.quant.mxfp8_rows import _get_compiled_swiglu_mxfp8_rows_quant

    ordinal = int(device.index or 0)
    sm_count = get_num_sm(device)
    payload = FUSED_SWIGLU_DOWN_DP_CONTRACT.encode_query(query)
    programs = compile_fused_swiglu_down_dp(payload, ordinal, sm_count, tactic=tactic)
    swiglu_quant = programs["swiglu_quant"]
    dense = programs["dense"]
    dense_residual = programs.get("dense_residual")
    spec = _SWIGLU_DOWN_DP_TACTIC_SPECS.get(tactic)
    _, _, prefill_streamk = _swiglu_down_dp_prefill_flags(tactic)
    uses_128x256 = (
        spec is not None and spec[0] == (128, 256) and prefill_streamk is not False
    )
    with torch.cuda.device(ordinal):
        alpha_one = _cached_alpha_one(device)
    load_programs(swiglu_quant)
    load_programs(dense)
    if dense_residual is not None:
        load_programs(dense_residual)
    state = _FusedSwiGLUDownDPState(
        query=query,
        device=device,
        swiglu_quant=swiglu_quant,
        dense=dense,
        dense_residual=dense_residual,
        alpha_one=alpha_one,
        writes_scale_rows=not _has_parameters(
            _get_compiled_swiglu_mxfp8_rows_quant, ("write_scale_rows",)
        ),
        uses_128x256=uses_128x256,
    )
    carriers = (
        (swiglu_quant, dense)
        if dense_residual is None
        else (swiglu_quant, dense, dense_residual)
    )
    return attach_programs(state, *carriers)


# ---------------------------------------------------------------------------
# Fused Prefill128x256 sh_up + SwiGLU + MXFP8Quant producer
# ---------------------------------------------------------------------------


def supports_fused_mxfp8_swiglu_up_down(
    source: torch.Tensor,
    gate_up_weight,
    down_weight,
    intermediate: torch.Tensor,
    output: torch.Tensor,
    *,
    activation_mode: str,
    gate_up_bias,
    down_bias,
    session,
    enabled: bool = False,
) -> bool:
    """True when prefill MLP should fuse sh_up + SwiGLU + MXFP8Quant in 288-thread Prefill128x256."""
    if not enabled:
        return False
    try:
        from b12x._lib.dense_gemm.compile import (
            _get_compiled_prefill_128x256_swiglu_quant,
        )
        from b12x._lib.dense_gemm.config import (
            _prefill_128x256_v15_enabled,
            _use_low_sm_dense_tactics,
        )
    except ImportError:
        return False

    if not _prefill_128x256_v15_enabled() or not callable(
        _get_compiled_prefill_128x256_swiglu_quant
    ):
        return False
    if (
        gate_up_bias is not None
        or down_bias is not None
        or not isinstance(gate_up_weight, blockscaled.MXFP8LinearWeight)
        or not isinstance(down_weight, blockscaled.MXFP8LinearWeight)
    ):
        return False
    if sm103_projection.is_sm103(source.device):
        return False
    sm_count = _device_sm_count(source.device, session)
    if _use_low_sm_dense_tactics(sm_count):
        return False
    if activation_mode == "a16":
        return False
    if (
        source.ndim != 2
        or intermediate.ndim != 2
        or output.ndim != 2
        or source.dtype != torch.bfloat16
        or intermediate.dtype != torch.bfloat16
        or output.dtype != torch.bfloat16
        or not source.is_contiguous()
        or not intermediate.is_contiguous()
        or not output.is_contiguous()
    ):
        return False
    rows, in_features = int(source.shape[0]), int(source.shape[1])
    width = int(intermediate.shape[1])
    out_features = int(output.shape[1])
    if rows < 512:
        return False
    if width <= 0 or width % 128 != 0 or in_features <= 0 or in_features % 128 != 0:
        return False
    if (
        int(gate_up_weight.in_features) != in_features
        or int(gate_up_weight.padded_in_features) != in_features
        or int(gate_up_weight.out_features) != 2 * width
        or int(down_weight.in_features) != width
        or int(down_weight.padded_in_features) != width
        or int(down_weight.out_features) != out_features
    ):
        return False
    return True


@dataclass(frozen=True)
class FusedMXFP8SwiGLUUpQuantQuery:
    rows: int
    in_features: int
    width: int
    limit_finite: bool
    limit: float
    round_silu: bool
    clamp_after_silu: bool
    swiglu_alpha: float
    swiglu_beta: float


_SWIGLU_UP_QUANT_TACTICS: tuple[str, ...] = (
    "cutedsl_128x256_swiglu_421_dp",
    "cutedsl_128x256_swiglu_241_dp",
    "cutedsl_128x256_swiglu_241_sk2w",
)


def _swiglu_up_quant_tactic_flags(tactic: str) -> tuple[bool, bool | None]:
    """Decode SwiGLUQuant tactic into ``(atom_shape_241, use_streamk)``."""
    if tactic == "cutedsl_128x256_swiglu_421_dp":
        return False, False
    if tactic == "cutedsl_128x256_swiglu_241_dp":
        return True, False
    if tactic == "cutedsl_128x256_swiglu_241_sk2w":
        return True, True
    if tactic == "cutedsl_128x256_swiglu_atom241":
        return True, None
    if tactic == "cutedsl_128x256_swiglu":
        return False, None
    raise ValueError(f"unknown fused SwiGLU+quant tactic: {tactic!r}")


def _fused_swiglu_up_quant_tactics(
    query: FusedMXFP8SwiGLUUpQuantQuery,
) -> tuple[str, ...]:
    del query
    return _SWIGLU_UP_QUANT_TACTICS


FUSED_SWIGLU_UP_QUANT_CONTRACT = native_contract(
    component_id=FUSED_SWIGLU_UP_QUANT_COMPONENT,
    query_type=FusedMXFP8SwiGLUUpQuantQuery,
    tactics=_fused_swiglu_up_quant_tactics,
)


def _swiglu_up_quant_streamk_bytes(
    rows: int,
    width: int,
    in_features: int,
    sm_count: int,
    *,
    tactic: str | None = None,
) -> int:
    try:
        from b12x._lib.dense_gemm._prefill_128x256 import streamk_required_bytes
        from b12x._lib.dense_gemm.config import (
            _prefill_128x256_streamk_enabled,
            _prefill_128x256_v15_enabled,
        )
    except ImportError:
        return 0
    if not _prefill_128x256_v15_enabled():
        return 0
    use_streamk: bool | None = None
    if tactic is not None:
        _, use_streamk = _swiglu_up_quant_tactic_flags(tactic)
        if use_streamk is False:
            return 0
    if use_streamk is None and not _prefill_128x256_streamk_enabled():
        return 0
    return int(
        streamk_required_bytes(rows, width, 1, in_features, sm_count, tile_n=128)
    )


@dataclass(frozen=True)
class _FusedMXFP8SwiGLUUpQuantState:
    query: FusedMXFP8SwiGLUUpQuantQuery
    device: torch.device
    kernel: object
    alpha_one: torch.Tensor
    tactic: str = "cutedsl_128x256_swiglu_421_dp"

    def run(
        self,
        a_values: torch.Tensor,
        a_scale_mma: torch.Tensor,
        weight_values: torch.Tensor,
        weight_mma_base: torch.Tensor,
        out_values: torch.Tensor,
        out_scale_mma: torch.Tensor,
        workspace: torch.Tensor | None = None,
        *,
        stream=None,
    ) -> None:
        stream_int = _stream_to_int(stream)
        sk_ws = workspace if (workspace is not None and workspace.numel() > 0) else None
        self.kernel(
            a_values,
            weight_values,
            a_scale_mma,
            weight_mma_base,
            out_values,
            out_scale_mma,
            alpha_tensor_gpu=self.alpha_one,
            streamk_workspace_gpu=sk_ws,
            stream_int=stream_int,
        )


def compile_fused_swiglu_up_quant(
    query_payload: dict[str, object],
    device_ordinal: int,
    sm_count: int,
    tactic: str = "cutedsl_128x256_swiglu_421_dp",
) -> dict[str, object]:
    """Compile Prefill128x256SwiGLUQuantKernel for fused sh_up + SwiGLU + MXFP8Quant."""
    from b12x._lib.dense_gemm.compile import _get_compiled_prefill_128x256_swiglu_quant

    query = FusedMXFP8SwiGLUUpQuantQuery(**dict(query_payload))
    ordinal = int(device_ordinal)
    sm_count = int(sm_count)
    limit = float(query.limit) if query.limit_finite else None
    atom_241, use_streamk = _swiglu_up_quant_tactic_flags(tactic)
    with torch.cuda.device(ordinal):
        extra: dict[str, object] = {}
        if _has_parameters(
            _get_compiled_prefill_128x256_swiglu_quant, ("atom_shape_241",)
        ):
            extra["atom_shape_241"] = atom_241
        if use_streamk is not None and _has_parameters(
            _get_compiled_prefill_128x256_swiglu_quant, ("use_streamk",)
        ):
            extra["use_streamk"] = use_streamk
        kernel = _get_compiled_prefill_128x256_swiglu_quant(
            n_half=query.width,
            k=query.in_features,
            sm_count=sm_count,
            alpha_is_one=True,
            write_scale_rows=False,
            swiglu_limit=limit,
            swiglu_alpha=query.swiglu_alpha,
            swiglu_beta=query.swiglu_beta,
            clamp_after_silu=query.clamp_after_silu,
            round_silu=query.round_silu,
            device_ordinal=ordinal,
            **extra,
        )
    return {"kernel": kernel}


def _materialize_fused_swiglu_up_quant(
    query: FusedMXFP8SwiGLUUpQuantQuery,
    device: torch.device,
    tactic: str = "cutedsl_128x256_swiglu_421_dp",
) -> _FusedMXFP8SwiGLUUpQuantState:
    from b12x._lib.dense_gemm.buffers import _cached_alpha_one

    ordinal = int(device.index or 0)
    sm_count = get_num_sm(device)
    payload = FUSED_SWIGLU_UP_QUANT_CONTRACT.encode_query(query)
    programs = compile_fused_swiglu_up_quant(payload, ordinal, sm_count, tactic=tactic)
    kernel = programs["kernel"]
    with torch.cuda.device(ordinal):
        alpha_one = _cached_alpha_one(device)
    load_programs(kernel)
    state = _FusedMXFP8SwiGLUUpQuantState(
        query=query,
        device=device,
        kernel=kernel,
        alpha_one=alpha_one,
        tactic=tactic,
    )
    return attach_programs(state, kernel)


def is_fused_swiglu_up_quant_plan(plan_handle: int) -> bool:
    try:
        return (
            plan_from_handle(plan_handle).component_id
            == FUSED_SWIGLU_UP_QUANT_COMPONENT
        )
    except (KeyError, ValueError, RuntimeError):
        return False


def run_fused_swiglu_up_quant(
    a_values: torch.Tensor,
    a_scale_mma: torch.Tensor,
    weight_values: torch.Tensor,
    weight_mma_base: torch.Tensor,
    out_values: torch.Tensor,
    out_scale_mma: torch.Tensor,
    workspace: torch.Tensor | None,
    plan_handle: int,
    *,
    stream=None,
) -> None:
    """Execute fused Prefill128x256 sh_up + SwiGLU + MXFP8Quant."""
    state = require_prepared(
        plan_from_handle(plan_handle),
        FUSED_SWIGLU_UP_QUANT_COMPONENT,
        a_values.device if a_values.device.type == "cuda" else None,
    )
    if stream is None and a_values.device.type == "cuda":
        stream = torch.cuda.current_stream(a_values.device)
    state.run(
        a_values,
        a_scale_mma,
        weight_values,
        weight_mma_base,
        out_values,
        out_scale_mma,
        workspace,
        stream=stream,
    )


@torch.library.custom_op(
    "flare::mxfp8_swiglu_up_quant",
    mutates_args=("out_values", "out_scale_mma", "workspace"),
)
def _mxfp8_swiglu_up_quant_op(
    a_values: torch.Tensor,
    a_scale_mma: torch.Tensor,
    weight_values: torch.Tensor,
    weight_mma_base: torch.Tensor,
    out_values: torch.Tensor,
    out_scale_mma: torch.Tensor,
    workspace: torch.Tensor,
    plan_handle: int,
) -> None:
    run_fused_swiglu_up_quant(
        a_values,
        a_scale_mma,
        weight_values,
        weight_mma_base,
        out_values,
        out_scale_mma,
        workspace,
        plan_handle,
    )


@_mxfp8_swiglu_up_quant_op.register_fake
def _fake_mxfp8_swiglu_up_quant_op(
    a_values,
    a_scale_mma,
    weight_values,
    weight_mma_base,
    out_values,
    out_scale_mma,
    workspace,
    plan_handle,
):
    pass


class PreparedFusedMXFP8SwiGLUUpQuant:
    """Fused sh_up + SwiGLU + MXFP8Quant producer feeding MXFP8 sh_down directly.

    Eliminates both the ``[M, 2*width]`` BF16 ``gate_up`` buffer and the standalone
    ``SwiGLUMXFP8RowsQuantLaunch`` kernel in prefill (``M >= 512``).
    """

    is_fused_swiglu_up_quant = True

    def __init__(
        self,
        source: torch.Tensor,
        weight,
        output_placeholder: torch.Tensor,
        width: int,
        *,
        session,
        name: str,
        workspace: ScratchArena | torch.Tensor | None = None,
        limit: float = float("inf"),
        round_silu: bool = False,
        clamp_after_silu: bool = False,
        swiglu_alpha: float = 1.0,
        swiglu_beta: float = 0.0,
        encoded=None,
        strided_a: bool = False,
    ) -> None:
        self.weight = weight
        self.output = output_placeholder
        self.bias = None
        self.workspace = workspace
        self.preparation_arena = (
            workspace if isinstance(workspace, ScratchArena) else None
        )
        self.strided_a = bool(strided_a)
        self.rows, self.in_features = int(source.shape[0]), int(source.shape[1])
        self.width = int(width)
        device = source.device
        sm_count_decl = _device_sm_count(device, session)

        packed = weight.weight
        self.parts = (packed.values, _scale_mma_physical_base(packed.scale_mma), None)
        for tensor in (packed.values, packed.scale_rows, packed.scale_mma):
            if tensor is not None:
                record_numeric_tensor(tensor)

        in_val_shape, in_row_shape, in_mma_shape = mxfp8.dense_rows_storage_shapes(
            self.rows, self.in_features
        )
        in_layout = (
            (in_val_shape, torch.float8_e4m3fn),
            (in_row_shape, torch.uint8),
            (in_mma_shape, torch.uint8),
        )
        out_val_shape, out_row_shape, out_mma_shape = mxfp8.dense_rows_storage_shapes(
            self.rows, self.width
        )
        self.output_encoded_layout = (
            (out_val_shape, torch.float8_e4m3fn),
            (out_row_shape, torch.uint8),
            (out_mma_shape, torch.uint8),
        )
        in_bases_nbytes = _mxfp8_activation_bases_nbytes(in_layout)
        out_bases_nbytes = _mxfp8_activation_bases_nbytes(self.output_encoded_layout)
        self._sm_count_decl = int(sm_count_decl)
        limit_finite = limit != float("inf")
        query = FusedMXFP8SwiGLUUpQuantQuery(
            rows=self.rows,
            in_features=self.in_features,
            width=self.width,
            limit_finite=limit_finite,
            limit=float(limit) if limit_finite else 0.0,
            round_silu=bool(round_silu),
            clamp_after_silu=bool(clamp_after_silu),
            swiglu_alpha=float(swiglu_alpha),
            swiglu_beta=float(swiglu_beta),
        )
        candidate_tactics = _fused_swiglu_up_quant_tactics(query)
        sk_nbytes = max(
            (
                _swiglu_up_quant_streamk_bytes(
                    self.rows,
                    self.width,
                    self.in_features,
                    sm_count_decl,
                    tactic=cand,
                )
                for cand in candidate_tactics
            ),
            default=0,
        )
        self.streamk_nbytes = sk_nbytes
        total_ws_nbytes = in_bases_nbytes + out_bases_nbytes + sk_nbytes
        out_layout = self.output_encoded_layout
        rows = self.rows
        owns_input_encoding = encoded is None

        def _tactic_sk_nbytes(tactic: str | None) -> int:
            if tactic is None:
                return sk_nbytes
            return _swiglu_up_quant_streamk_bytes(
                self.rows,
                self.width,
                self.in_features,
                sm_count_decl,
                tactic=tactic,
            )

        def _is_shared_ws(ref_ws, required_nbytes: int) -> bool:
            if isinstance(ref_ws, ScratchArena):
                return True
            return (
                isinstance(ref_ws, torch.Tensor)
                and ref_ws.dtype == torch.uint8
                and ref_ws.ndim == 1
                and ref_ws.is_contiguous()
                and ref_ws.device == device
                and ref_ws.nbytes >= required_nbytes
            )

        def _slice_ws_buffers(
            ref_ws,
            *,
            include_in: bool,
            include_sk: bool,
            sk_bytes: int | None = None,
        ):
            eff_sk_nbytes = sk_nbytes if sk_bytes is None else int(sk_bytes)
            req_nbytes = (
                (in_bases_nbytes if include_in else 0)
                + out_bases_nbytes
                + (eff_sk_nbytes if include_sk else 0)
            )
            if isinstance(ref_ws, ScratchArena):
                specs = []
                if include_in:
                    specs.extend(in_layout)
                specs.extend(out_layout)
                if include_sk and eff_sk_nbytes > 0:
                    specs.append(((eff_sk_nbytes,), torch.uint8))
                views = ref_ws.views(*specs)
                pos = 0
                if include_in:
                    in_b = views[pos : pos + 3]
                    pos += 3
                    if rows % 128 != 0 and device.type != "meta":
                        in_b[2].fill_(127)
                else:
                    in_b = None
                out_b = views[pos : pos + 3]
                pos += 3
                if rows % 128 != 0 and device.type != "meta":
                    out_b[2].fill_(127)
                sk_b = (
                    views[pos].view(torch.float32)
                    if (include_sk and eff_sk_nbytes > 0)
                    else None
                )
                return in_b, out_b, sk_b
            if _is_shared_ws(ref_ws, req_nbytes):
                offset = 0
                if include_in:
                    in_b = mxfp8_bases_from_byte_buffer(
                        ref_ws.narrow(0, offset, in_bases_nbytes), in_layout, rows
                    )
                    offset += in_bases_nbytes
                else:
                    in_b = None
                out_b = mxfp8_bases_from_byte_buffer(
                    ref_ws.narrow(0, offset, out_bases_nbytes), out_layout, rows
                )
                offset += out_bases_nbytes
                sk_b = (
                    ref_ws.narrow(0, offset, eff_sk_nbytes).view(torch.float32)
                    if (include_sk and eff_sk_nbytes > 0)
                    else None
                )
                return in_b, out_b, sk_b
            in_b = (
                allocate_mxfp8_activation_bases(in_layout, rows, device)
                if include_in
                else None
            )
            out_b = allocate_mxfp8_activation_bases(out_layout, rows, device)
            sk_b = None
            if include_sk and eff_sk_nbytes > 0:
                if (
                    isinstance(ref_ws, torch.Tensor)
                    and ref_ws.dtype == torch.uint8
                    and ref_ws.ndim == 1
                    and ref_ws.is_contiguous()
                    and ref_ws.device == device
                    and ref_ws.nbytes >= eff_sk_nbytes
                ):
                    sk_b = ref_ws.narrow(0, 0, eff_sk_nbytes).view(torch.float32)
                else:
                    sk_b = torch.empty(
                        (eff_sk_nbytes,), dtype=torch.uint8, device=device
                    ).view(torch.float32)
            return in_b, out_b, sk_b

        uses_shared_ws = _is_shared_ws(workspace, total_ws_nbytes)
        init_in_bases, self.output_encoded_bases, _ = _slice_ws_buffers(
            workspace, include_in=owns_input_encoding, include_sk=False
        )
        if owns_input_encoding:
            self.input_encoded_bases = init_in_bases
            self.input_encoded = mxfp8.dense_rows_from_bases(*self.input_encoded_bases)
            q_extra = (
                {"write_scale_rows": False}
                if _has_parameters(mxfp8.query_from_call, ("write_scale_rows",))
                else {}
            )
            self.quantizer_plan = mxfp8.plan(
                mxfp8.query_from_call(
                    source,
                    self.input_encoded.values,
                    self.input_encoded.scale_rows,
                    self.input_encoded.scale_mma,
                    **q_extra,
                )
            )
        else:
            self.input_encoded_bases = (
                encoded.values,
                (
                    encoded.scale_rows.view(torch.uint8)
                    if encoded.scale_rows is not None
                    else torch.empty((1, 1), dtype=torch.uint8, device=device)
                ),
                mxfp8.dense_scale_storage(encoded.scale_mma),
            )
            self.input_encoded = encoded
            self.quantizer_plan = None
        self.input_encoded_layout = tuple(
            (tuple(base.shape), base.dtype) for base in self.input_encoded_bases
        )
        self.encoded = self.input_encoded
        self.encoded_layout = self.input_encoded_layout
        self.output_encoded = mxfp8.dense_rows_from_bases(*self.output_encoded_bases)

        self.workspace_nbytes = max(sk_nbytes, 16)
        payload = FUSED_SWIGLU_UP_QUANT_CONTRACT.encode_query(query)
        self.plan = native_plan(
            contract=FUSED_SWIGLU_UP_QUANT_CONTRACT,
            query=query,
            device=device,
            scratch_bytes=lambda tactic: (
                in_bases_nbytes + out_bases_nbytes + _tactic_sk_nbytes(tactic)
            ),
            materialize=lambda tactic: _materialize_fused_swiglu_up_quant(
                query, device, tactic=tactic
            ),
            compile_jobs=lambda tactic, detected: (
                CompileJob.create(
                    "hyperflare_recipes.components.dense_epilogues:compile_fused_swiglu_up_quant",
                    payload,
                    CompileJob.DEVICE_ORDINAL,
                    detected.identity.sm_count,
                    tactic,
                ),
            ),
        )

        self._decl_refs: list[object] = [
            source,
            None if uses_shared_ws else self.input_encoded_bases,
            None if uses_shared_ws else self.output_encoded_bases,
            workspace,
            self.parts,
        ]
        decl_refs = self._decl_refs

        def _carve_sk_only(ref_ws, sk_bytes: int | None = None):
            eff_sk_nbytes = sk_nbytes if sk_bytes is None else int(sk_bytes)
            if eff_sk_nbytes <= 0:
                return None
            if isinstance(ref_ws, ScratchArena):
                (ws_u8,) = ref_ws.views(((eff_sk_nbytes,), torch.uint8))
                return ws_u8.view(torch.float32)
            if (
                isinstance(ref_ws, torch.Tensor)
                and ref_ws.dtype == torch.uint8
                and ref_ws.ndim == 1
                and ref_ws.is_contiguous()
                and ref_ws.device == device
                and ref_ws.nbytes >= eff_sk_nbytes
            ):
                return ref_ws.narrow(0, 0, eff_sk_nbytes).view(torch.float32)
            return torch.empty(
                (eff_sk_nbytes,), dtype=torch.uint8, device=device
            ).view(torch.float32)

        def _prepare_quantizer(state):
            ref_src, ref_in_bases, _, ref_ws, _ = decl_refs
            if ref_src is None:
                raise RuntimeError("fused SwiGLU up quant examples already released")
            if ref_in_bases is None:
                active_in, _, _ = _slice_ws_buffers(
                    ref_ws, include_in=True, include_sk=False
                )
            else:
                active_in = ref_in_bases
            return PreparedCall(
                run=lambda: state.run(
                    ref_src,
                    active_in[0],
                    active_in[1].view(torch.float8_e8m0fnu),
                    _scale_mma_view_from_physical(active_in[2]),
                ),
                owners=prime_owners(ref_ws, ref_src, *active_in),
            )

        def _prepare_call(state):
            ref_src, ref_in_bases, ref_out_bases, ref_ws, ref_parts = decl_refs
            if ref_src is None:
                raise RuntimeError("fused SwiGLU up quant examples already released")
            state_sk_nbytes = _tactic_sk_nbytes(getattr(state, "tactic", None))
            if uses_shared_ws:
                active_in, active_out, ws = _slice_ws_buffers(
                    ref_ws,
                    include_in=True,
                    include_sk=True,
                    sk_bytes=state_sk_nbytes,
                )
            else:
                active_in = ref_in_bases
                active_out = ref_out_bases
                ws = _carve_sk_only(ref_ws, sk_bytes=state_sk_nbytes)
            return PreparedCall(
                run=lambda: state.run(
                    active_in[0],
                    active_in[2],
                    ref_parts[0],
                    ref_parts[1],
                    active_out[0],
                    active_out[2],
                    ws,
                ),
                owners=prime_owners(
                    ref_ws,
                    *active_in,
                    *active_out,
                    *((ws,) if ws is not None else ()),
                    ref_parts[0],
                    ref_parts[1],
                ),
            )

        def _benchmark_call(state):
            ref_src, ref_in_bases, ref_out_bases, ref_ws, ref_parts = decl_refs
            if ref_src is None:
                raise RuntimeError("fused SwiGLU up quant examples already released")
            state_sk_nbytes = _tactic_sk_nbytes(getattr(state, "tactic", None))
            if uses_shared_ws:
                active_in, active_out, ws = _slice_ws_buffers(
                    ref_ws,
                    include_in=True,
                    include_sk=True,
                    sk_bytes=state_sk_nbytes,
                )
            else:
                active_in = ref_in_bases
                active_out = ref_out_bases
                ws = _carve_sk_only(ref_ws, sk_bytes=state_sk_nbytes)

            def _produce():
                active_in[0].view(torch.uint8).fill_(0x30)
                active_in[2].fill_(127)
                active_out[0].view(torch.uint8).zero_()
                active_out[2].fill_(127)

            return PreparedCall(
                run=lambda: state.run(
                    active_in[0],
                    active_in[2],
                    ref_parts[0],
                    ref_parts[1],
                    active_out[0],
                    active_out[2],
                    ws,
                ),
                output=active_out[0],
                produce=_produce,
                owners=prime_owners(
                    ref_ws,
                    *active_in,
                    *active_out,
                    *((ws,) if ws is not None else ()),
                    ref_parts[0],
                    ref_parts[1],
                ),
            )

        requests = []
        if self.quantizer_plan is not None:
            requests.append(
                self.quantizer_plan.request(
                    name=name + ".activation", prepare_call=_prepare_quantizer
                )
            )
        requests.append(
            self.plan.request(
                name=name,
                prepare_call=_prepare_call,
                benchmark_call=_benchmark_call,
            )
        )
        declare(session, tuple(requests))
        self._is_functional = False

        def _finalize_preparation() -> None:
            decl_refs[:] = [None, None, None, None, None]
            self.streamk_nbytes = self._resolve_selected_streamk_bytes()
            self.workspace_nbytes = max(int(self.streamk_nbytes), 16)
            if self._is_functional:
                self.input_encoded = self.input_encoded_bases = None
                self.output_encoded = self.output_encoded_bases = None
                self.encoded = None
                self.workspace = None
                self.preparation_arena = None
            elif isinstance(self.workspace, ScratchArena):
                in_b, out_b, sk_b = _slice_ws_buffers(
                    self.workspace,
                    include_in=owns_input_encoding,
                    include_sk=True,
                    sk_bytes=self.streamk_nbytes,
                )
                if in_b is not None:
                    self.input_encoded_bases = in_b
                    self.input_encoded = mxfp8.dense_rows_from_bases(*in_b)
                    self.encoded = self.input_encoded
                self.output_encoded_bases = out_b
                self.output_encoded = mxfp8.dense_rows_from_bases(*out_b)
                self.workspace = sk_b

        register_finalizer(
            session, _finalize_preparation, workspace=self.preparation_arena
        )

    def _resolve_selected_streamk_bytes(self) -> int:
        sel = getattr(self.plan, "selection", None)
        cfg = getattr(sel, "config", None) if sel is not None else None
        tactic = getattr(cfg, "tactic", None) if cfg is not None else None
        if tactic is None:
            return int(self.streamk_nbytes)
        return _swiglu_up_quant_streamk_bytes(
            self.rows,
            self.width,
            self.in_features,
            self._sm_count_decl,
            tactic=tactic,
        )

    def functional(self, *, session):
        if not self._is_functional:
            self._is_functional = True
            self.output = None
            self.input_encoded = self.input_encoded_bases = None
            self.output_encoded = self.output_encoded_bases = None
            self.encoded = None
            self.workspace = None
            register_finalizer(
                session, self._finalize_functional, workspace=self.preparation_arena
            )
        return self

    def _finalize_functional(self) -> None:
        self._decl_refs[:] = [None, None, None, None, None]
        self.streamk_nbytes = self._resolve_selected_streamk_bytes()
        self.workspace_nbytes = max(int(self.streamk_nbytes), 16)
        self.workspace = None
        self.preparation_arena = None

    def __call__(
        self, source: torch.Tensor, *, encoded_bases=None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if encoded_bases is None:
            if not self._is_functional and self.input_encoded_bases is not None:
                in_bases = self.input_encoded_bases
            elif self.quantizer_plan is not None:
                in_bases = allocate_mxfp8_activation_bases(
                    self.input_encoded_layout, int(source.shape[0]), source.device
                )
            else:
                raise ValueError(
                    "functional preencoded fused SwiGLU up quant requires encoded_bases"
                )
        else:
            in_bases = encoded_bases

        if self.quantizer_plan is not None and encoded_bases is None:
            mxfp8.quantize_dense_rows(source, *in_bases, plan=self.quantizer_plan)

        if self._is_functional:
            out_val_shape, _, out_mma_shape = (
                self.output_encoded_layout[0][0],
                self.output_encoded_layout[1][0],
                self.output_encoded_layout[2][0],
            )
            out_values = torch.empty(
                out_val_shape, dtype=torch.float8_e4m3fn, device=source.device
            )
            out_scale_rows = torch.empty(
                (1, 1), dtype=torch.uint8, device=source.device
            )
            out_scale_mma = torch.empty(
                out_mma_shape, dtype=torch.uint8, device=source.device
            )
            ws = torch.empty(
                (self.workspace_nbytes,), dtype=torch.uint8, device=source.device
            )
        else:
            out_values, out_scale_rows, out_scale_mma = self.output_encoded_bases
            ws = (
                self.workspace
                if self.workspace is not None
                else out_scale_rows
            )

        _mxfp8_swiglu_up_quant_op(
            in_bases[0],
            in_bases[2],
            self.parts[0],
            self.parts[1],
            out_values,
            out_scale_mma,
            ws,
            self.plan.handle,
        )
        return out_values, out_scale_rows, out_scale_mma
