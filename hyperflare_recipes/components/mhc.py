# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared manifold hyperconnections with invocation-local outputs."""

from dataclasses import dataclass

import torch
from b12x.norm import mhc
from b12x.preparation import PreparedCall
from b12x.preparation.types import require_prepared

from hyperflare_recipes.components import mhc_sm103, sm103
from hyperflare_recipes.fixtures.resources import candidate_inputs
from ignition.preparation.scratch import planned_scratch, prime_owners
from ignition.preparation.tensor_metadata import record_numeric_tensor
from ignition.preparation.tuning import declare, register_finalizer

POST_PRE_INPLACE_MIN_TOKENS = 128


def supports_inplace_post_pre() -> bool:
    """Return True when the active b12x build exposes in-place post_pre mHC custom ops."""
    return bool(
        callable(getattr(mhc, "supports_inplace_post_pre", None))
        and hasattr(mhc, "post_pre_lagged_inplace")
        and hasattr(mhc, "post_pre_inplace")
    )


def _mhc_bound_mxfp8_op():
    op = getattr(mhc, "bound_mxfp8_op", None)
    if op is not None:
        return op
    # Trigger lazy registration of b12x.norm.mhc._ops when bound_mxfp8_op is accessed via torch.ops.
    getattr(mhc, "bound_op", None)
    return getattr(torch.ops.b12x, "mhc_bound_mxfp8", None)


def supports_inplace_finalize_mxfp8() -> bool:
    """Return True when the active b12x build exposes in-place lagged mHC finalize + MXFP8 quantization."""
    return bool(
        callable(getattr(mhc, "supports_fused_finalize_mxfp8", None))
        and hasattr(mhc, "post_pre_lagged_inplace_mxfp8")
    )


def supports_finalize_mxfp8() -> bool:
    """Return True when the active b12x build exposes bound mHC finalize + MXFP8 quantization."""
    return bool(
        callable(getattr(mhc, "supports_fused_finalize_mxfp8", None))
        and _mhc_bound_mxfp8_op() is not None
    )


def mxfp8_dense_shapes(
    tokens: int,
    hidden: int,
) -> tuple[tuple[int, int], tuple[int, int, int, int, int, int]]:
    """Return canonical ``(fp8_values_shape, fp8_scale_mma_shape)`` matching ``PreparedLinear``."""
    return (
        (int(tokens), int(hidden)),
        (1, (int(tokens) + 127) // 128, (int(hidden) + 127) // 128, 32, 4, 4),
    )


@dataclass(frozen=True)
class MHCWeights:
    fn: torch.Tensor
    scale: torch.Tensor
    base: torch.Tensor
    norm: torch.Tensor


@dataclass(frozen=True)
class MHCScratch:
    residual: torch.Tensor
    post: torch.Tensor
    comb: torch.Tensor
    normalized: torch.Tensor

    @classmethod
    def allocate(cls, tokens, hidden, device):
        if type(tokens) is not int or tokens <= 0 or hidden not in (4096, 5120, 7168):
            raise ValueError("mHC requires positive token capacity and a supported hidden size")
        return cls(
            torch.empty((tokens, 4, hidden), dtype=torch.bfloat16, device=device),
            torch.empty((tokens, 4), dtype=torch.float32, device=device),
            torch.empty((tokens, 4, 4), dtype=torch.float32, device=device),
            torch.empty((tokens, hidden), dtype=torch.bfloat16, device=device),
        )

    def bind_args(self):
        return {"out": self.residual, "post": self.post, "comb": self.comb, "y": self.normalized}

    def rows(self, tokens, *, start=0):
        if (
            type(tokens) is not int
            or type(start) is not int
            or start < 0
            or not 0 < tokens <= self.residual.shape[0] - start
        ):
            raise ValueError("mHC rows exceed scratch capacity")
        return MHCScratch(*(getattr(self, name)[start : start + tokens] for name in self.__dataclass_fields__))


class _BenchmarkInputs:
    def __init__(self, residual, operation, lagged, *, emit_mxfp8: bool = False):
        tokens, _, hidden = residual.shape
        self.tokens = int(tokens)
        generator = torch.Generator(device=residual.device).manual_seed(3187)
        values = torch.randn(residual.shape, dtype=residual.dtype, device=residual.device, generator=generator) * 0.1
        self.inputs = (values,)
        if operation == "post_pre":
            source = (
                torch.randn((tokens, hidden), dtype=residual.dtype, device=residual.device, generator=generator) * 0.1
            )
            post = torch.ones((tokens, 4), dtype=torch.float32, device=residual.device)
            comb = torch.eye(4, device=residual.device).expand(tokens, -1, -1).contiguous()
            self.inputs = (source, values, post, comb)
        self.seeds = self.inputs
        self.inputs = tuple(torch.empty_like(value) for value in self.seeds)
        self.scratch = MHCScratch.allocate(tokens, hidden, residual.device)
        self.pre_mix = self.pre_out = None
        if lagged:
            self.pre_mix = torch.zeros((tokens, 4), dtype=torch.float32, device=residual.device)
            self.pre_mix[:, 0] = 1
            self.pre_out = torch.empty_like(self.pre_mix)
        self.fp8_vals = self.fp8_smma = None
        if emit_mxfp8:
            fp8_val_shape, fp8_smma_shape = mxfp8_dense_shapes(tokens, hidden)
            self.fp8_vals = torch.empty(fp8_val_shape, dtype=torch.float8_e4m3fn, device=residual.device)
            self.fp8_smma = torch.zeros(fp8_smma_shape, dtype=torch.uint8, device=residual.device)
        self.nbytes = sum(t.nbytes for t in (*self.seeds, *self.inputs, *self.scratch.bind_args().values()))
        if lagged:
            self.nbytes += self.pre_mix.nbytes + self.pre_out.nbytes
        if emit_mxfp8:
            self.nbytes += self.fp8_vals.nbytes + self.fp8_smma.nbytes

    def produce(self):
        for target, seed in zip(self.inputs, self.seeds, strict=True):
            target.copy_(seed)
        if self.fp8_smma is not None and self.tokens % 128 != 0:
            self.fp8_smma.zero_()


class PreparedMHC:
    """mHC pre or fused post/pre, including the following weighted RMSNorm.

    Pre consumes a BF16 residual of shape [tokens, 4, hidden]. Post/pre also
    consumes the preceding branch output and its FP32 expansion/mixing weights.
    The output residual and normalized branch input retain BF16 storage; mixing
    coefficients and projection weights use FP32. Runtime calls use fixed shapes.
    ``max_rows_per_call`` bounds the row working set of each sequential call;
    b12x autotunes those shapes, and calls reuse the same temporary workspace.
    ``in_place_post_pre=True`` is best-effort per prepared tactic, contiguous
    residual, and ``>= 128``-row chunk (falling back to out-of-place buffers
    with identical semantics when a tactic or short tail chunk is ineligible).
    """

    _partial_shape: tuple[int, ...] | None = None
    _supports_inplace_post_pre: bool | None = None

    def __init__(
        self,
        inputs,
        weights: MHCWeights,
        scratch: MHCScratch,
        *,
        session,
        name,
        workspace,
        rms_eps,
        hc_eps,
        sinkhorn_iters,
        norm_eps,
        pre_mix=None,
        pre_out=None,
        max_rows_per_call=None,
        in_place_pre=None,
        in_place_post_pre=None,
        emit_mxfp8: bool = False,
        write_bf16: bool = True,
        mxfp8_min_amax: float = 1e-4,
        _allow_short_mxfp8_chunk: bool = False,
    ):
        if max_rows_per_call is not None and (type(max_rows_per_call) is not int or max_rows_per_call <= 0):
            raise ValueError("mHC row capacity per call must be a positive integer")
        self.operation = "pre" if len(inputs) == 1 else "post_pre" if len(inputs) == 4 else None
        if self.operation is None:
            raise ValueError("mHC requires residual or branch/residual/post/comb inputs")
        if in_place_pre is not None and bool(in_place_pre) and self.operation != "pre":
            raise ValueError("in_place_pre is only supported for operation='pre'")
        if in_place_post_pre is not None and bool(in_place_post_pre) and self.operation != "post_pre":
            raise ValueError("in_place_post_pre is only supported for operation='post_pre'")
        self.in_place_pre = bool(self.operation == "pre" and bool(in_place_pre))
        residual = inputs[0 if self.operation == "pre" else 1]
        if residual.ndim != 3 or residual.shape[1] != 4 or residual.dtype != torch.bfloat16:
            raise ValueError("mHC residual requires BF16 [tokens, 4, hidden]")
        tokens, _, hidden = residual.shape
        self.tokens = int(tokens)
        self.hidden = int(hidden)
        can_inplace_post_pre = supports_inplace_post_pre()
        if in_place_post_pre is None:
            self.in_place_post_pre = False
        else:
            if bool(in_place_post_pre) and tokens < POST_PRE_INPLACE_MIN_TOKENS:
                raise ValueError(
                    f"in_place_post_pre requires tokens >= {POST_PRE_INPLACE_MIN_TOKENS}, got {tokens}"
                )
            if bool(in_place_post_pre) and not can_inplace_post_pre:
                raise ValueError(
                    "in_place_post_pre=True requires b12x norm.mhc in-place post_pre support (flashinfer#343)"
                )
            self.in_place_post_pre = bool(in_place_post_pre)
        if emit_mxfp8:
            use_inplace_mxfp8 = bool(self.in_place_post_pre and pre_mix is not None)
            if use_inplace_mxfp8:
                # In-place post_pre is best-effort and falls back out-of-place to bound_mxfp8
                # if the winning tactic does not support in-place, residual is non-contiguous,
                # a tail chunk is < POST_PRE_INPLACE_MIN_TOKENS, or pre_mix is None at call time.
                if not (supports_inplace_finalize_mxfp8() and supports_finalize_mxfp8()):
                    raise ValueError("installed b12x norm.mhc does not support emit_mxfp8")
            elif not supports_finalize_mxfp8():
                raise ValueError("installed b12x norm.mhc does not support emit_mxfp8")
        self.emit_mxfp8 = bool(emit_mxfp8)
        self.write_bf16 = bool(write_bf16)
        self.mxfp8_min_amax = float(mxfp8_min_amax)
        self._mxfp8_device = residual.device
        self._allow_short_mxfp8_chunk = bool(_allow_short_mxfp8_chunk)
        self._max_rows_per_call = max_rows_per_call
        if self.emit_mxfp8:
            if tokens < POST_PRE_INPLACE_MIN_TOKENS and not self._allow_short_mxfp8_chunk:
                raise ValueError(
                    f"emit_mxfp8 is prefill-only (requires tokens >= {POST_PRE_INPLACE_MIN_TOKENS}), got {tokens}"
                )
            if hidden % 128 != 0:
                raise ValueError(f"emit_mxfp8 requires hidden divisible by 128, got {hidden}")
            if self.mxfp8_min_amax not in (0.0, 1e-4):
                raise ValueError(f"mxfp8_min_amax must be 0.0 or 1e-4, got {self.mxfp8_min_amax!r}")
        if (
            weights.fn.shape != (24, 4 * hidden)
            or weights.fn.dtype != torch.float32
            or weights.scale.shape != (3,)
            or weights.scale.dtype != torch.float32
            or weights.base.shape != (24,)
            or weights.base.dtype != torch.float32
            or weights.norm.shape != (hidden,)
            or weights.norm.dtype not in (torch.bfloat16, torch.float32)
        ):
            raise ValueError("mHC weights require FP32 projection/mixes and a BF16 or FP32 RMSNorm vector")
        self.weights, self.scratch = weights, scratch
        self.options = {
            "rms_eps": rms_eps,
            "hc_eps": hc_eps,
            "sinkhorn_iters": sinkhorn_iters,
            "norm_weight": weights.norm,
            "norm_eps": norm_eps,
        }
        if (pre_mix is None) != (pre_out is None):
            raise ValueError("lagged mHC requires incoming and outgoing coefficient buffers")
        if pre_mix is not None:
            self.options.update(pre_mix=pre_mix)
        declaration_options = dict(self.options)
        self.composed = self.row_calls = None
        if pre_mix is None and tokens > mhc_sm103.MIN_ROWS and sm103.is_sm103(residual.device):
            self.composed = mhc_sm103.ComposedMHC(
                self.operation,
                weights,
                scratch,
                rms_eps=rms_eps,
                hc_eps=hc_eps,
                sinkhorn_iters=sinkhorn_iters,
                norm_eps=norm_eps,
            )
            return
        if max_rows_per_call is not None and tokens > max_rows_per_call:
            if self.emit_mxfp8 and max_rows_per_call % 128 != 0:
                raise ValueError(
                    f"emit_mxfp8 requires max_rows_per_call divisible by 128, got {max_rows_per_call}"
                )
            self.row_calls = []
            for start in range(0, tokens, max_rows_per_call):
                end = min(start + max_rows_per_call, tokens)
                sub_tokens = end - start
                sub_inplace_post_pre = (
                    (self.in_place_post_pre if sub_tokens >= POST_PRE_INPLACE_MIN_TOKENS else False)
                    if self.operation == "post_pre"
                    else None
                )
                call = PreparedMHC(
                    tuple(value[start:end] for value in inputs),
                    weights,
                    scratch.rows(sub_tokens, start=start),
                    session=session,
                    name=f"{name}.rows{start}_{end}",
                    workspace=workspace,
                    rms_eps=rms_eps,
                    hc_eps=hc_eps,
                    sinkhorn_iters=sinkhorn_iters,
                    norm_eps=norm_eps,
                    pre_mix=None if pre_mix is None else pre_mix[start:end],
                    pre_out=None if pre_out is None else pre_out[start:end],
                    in_place_pre=self.in_place_pre if self.operation == "pre" else None,
                    in_place_post_pre=sub_inplace_post_pre,
                    emit_mxfp8=self.emit_mxfp8,
                    write_bf16=self.write_bf16,
                    mxfp8_min_amax=self.mxfp8_min_amax,
                    _allow_short_mxfp8_chunk=(
                        max_rows_per_call % 128 == 0 and sub_tokens < POST_PRE_INPLACE_MIN_TOKENS
                    ),
                )
                self.row_calls.append((start, end, call))
            return
        self.plan = mhc.plan(
            mhc.Caps(device=residual.device, max_tokens=tokens, hidden_size=hidden),
            invocation={
                "operation": self.operation,
                "output_mode": "provided",
                "has_norm_weight": True,
                "norm_weight_dtype": str(weights.norm.dtype).removeprefix("torch."),
                "expanded_residual": self.operation == "pre",
                "rms_eps": rms_eps,
                "hc_eps": hc_eps,
                "sinkhorn_iters": sinkhorn_iters,
                "norm_eps": norm_eps,
                "lagged_mix": pre_mix is not None,
            },
        )
        parameters = (weights.fn, weights.scale, weights.base)
        supports_inplace_fn = getattr(mhc, "supports_inplace_post_pre", None)

        def call(state, values, buffers, fixture=None):
            storage = planned_scratch(state.scratch_specs(), workspace)
            target_pre = pre_out if fixture is None else fixture.pre_out
            bind_args = buffers.bind_args()
            if self.in_place_pre and values[0].is_contiguous():
                bind_args["out"] = values[0]
            elif (
                self.in_place_post_pre
                and values[1].is_contiguous()
                and callable(supports_inplace_fn)
                and supports_inplace_fn(state)
            ):
                bind_args["out"] = values[1]
            binding = state.bind(scratch=storage, tokens=tokens, pre_out=target_pre, **bind_args)
            options = dict(declaration_options)
            if fixture is not None and pre_mix is not None:
                options["pre_mix"] = fixture.pre_mix
            mxfp8_owners = ()
            if self.emit_mxfp8:
                if fixture is None:
                    fp8_val_shape, fp8_smma_shape = mxfp8_dense_shapes(tokens, hidden)
                    fp8_vals = torch.empty(fp8_val_shape, dtype=torch.float8_e4m3fn, device=residual.device)
                    fp8_smma = torch.zeros(fp8_smma_shape, dtype=torch.uint8, device=residual.device)
                else:
                    fp8_vals = fixture.fp8_vals
                    fp8_smma = fixture.fp8_smma
                options.update(
                    fp8_values=fp8_vals,
                    fp8_scale_mma=fp8_smma,
                    write_bf16=self.write_bf16,
                    min_amax=self.mxfp8_min_amax,
                )
                mxfp8_owners = (fp8_vals, fp8_smma)
            bench_owners = (*mxfp8_owners, fixture) if fixture is not None else ()
            return PreparedCall(
                run=lambda: mhc.run_prepared(
                    self.operation, *values, *parameters, **options, binding=binding, state=state
                ),
                produce=None if fixture is None else fixture.produce,
                output=(*bind_args.values(), *mxfp8_owners),
                owners=(
                    *prime_owners(
                        workspace,
                        storage,
                        binding,
                        *(mxfp8_owners if fixture is None else ()),
                    ),
                    *bench_owners,
                ),
            )

        benchmark_inputs = candidate_inputs(
            lambda: _BenchmarkInputs(
                residual,
                self.operation,
                pre_mix is not None,
                emit_mxfp8=self.emit_mxfp8,
            ),
            session=session,
        )

        def benchmark(state):
            fixture = benchmark_inputs()
            return call(state, fixture.inputs, fixture.scratch, fixture)

        declare(
            session,
            (
                self.plan.request(
                    name=name,
                    prepare_call=lambda state: call(state, inputs, scratch),
                    benchmark_call=benchmark,
                ),
            ),
        )
        self._partial_shape = None
        self._supports_inplace_post_pre = None
        register_finalizer(session, self._finalize_plan)

    def _finalize_plan(self):
        state = require_prepared(self.plan, "norm.mhc")
        self._partial_shape = tuple(int(dim) for dim in state.partial_shape)
        supports_inplace_fn = getattr(mhc, "supports_inplace_post_pre", None)
        self._supports_inplace_post_pre = bool(callable(supports_inplace_fn) and supports_inplace_fn(state))
        if self.emit_mxfp8 and not self._supports_inplace_post_pre and not supports_finalize_mxfp8():
            raise RuntimeError(
                "PreparedMHC(emit_mxfp8=True) selected an out-of-place tactic, "
                "but installed b12x norm.mhc does not expose bound_mxfp8_op"
            )

    def functional(self):
        self.scratch = None
        self.options.pop("pre_mix", None)
        if self.row_calls is not None:
            for _, _, call in self.row_calls:
                call.functional()
        self.composed = self.composed.functional() if self.composed is not None else None
        return self

    def run_with_mxfp8(
        self,
        *inputs,
        pre_mix=None,
        pre_out=None,
        write_bf16: bool | None = None,
        min_amax: float | None = None,
    ):
        """Run mHC and return ``(res, post, comb, norm_bf16, norm_fp8_vals, norm_fp8_smma)``."""
        return self(
            *inputs,
            pre_mix=pre_mix,
            pre_out=pre_out,
            emit_mxfp8=True,
            write_bf16=write_bf16,
            min_amax=min_amax,
        )

    def __call__(
        self,
        *inputs,
        pre_mix=None,
        pre_out=None,
        emit_mxfp8: bool | None = None,
        write_bf16: bool | None = None,
        min_amax: float | None = None,
    ):
        eff_emit_mxfp8 = self.emit_mxfp8 if emit_mxfp8 is None else bool(emit_mxfp8)
        eff_write_bf16 = self.write_bf16 if write_bf16 is None else bool(write_bf16)
        eff_min_amax = self.mxfp8_min_amax if min_amax is None else float(min_amax)
        if eff_emit_mxfp8:
            use_inplace_mxfp8 = bool(getattr(self, "in_place_post_pre", False) and pre_mix is not None)
            if not (supports_inplace_finalize_mxfp8() if use_inplace_mxfp8 else supports_finalize_mxfp8()):
                raise RuntimeError("installed b12x norm.mhc does not support emit_mxfp8")
            if not self.emit_mxfp8:
                raise ValueError(
                    "emit_mxfp8=True / run_with_mxfp8() requires PreparedMHC(..., emit_mxfp8=True) at preparation time"
                )
            if eff_write_bf16 != self.write_bf16 or eff_min_amax != self.mxfp8_min_amax:
                raise ValueError(
                    "emit_mxfp8 write_bf16 and min_amax must match PreparedMHC preparation options"
                )
        if self.composed is not None:
            if eff_emit_mxfp8:
                raise ValueError("emit_mxfp8 is not supported on ComposedMHC")
            return self.composed(*inputs)
        if self.row_calls is not None:
            res_idx = 0 if self.operation == "pre" else 1
            if eff_emit_mxfp8:
                total_tokens = int(inputs[res_idx].shape[0])
                if total_tokens < POST_PRE_INPLACE_MIN_TOKENS:
                    raise ValueError(
                        f"emit_mxfp8 is prefill-only (requires tokens >= {POST_PRE_INPLACE_MIN_TOKENS}), "
                        f"got {total_tokens}"
                    )
                if self._max_rows_per_call is not None and self._max_rows_per_call % 128 != 0:
                    raise ValueError(
                        f"emit_mxfp8 requires max_rows_per_call divisible by 128, got {self._max_rows_per_call}"
                    )
            output = None
            all_inplace = True
            for start, end, call in self.row_calls:
                sub_inputs = tuple(value[start:end] for value in inputs)
                result = call(
                    *sub_inputs,
                    pre_mix=None if pre_mix is None else pre_mix[start:end],
                    pre_out=None if pre_out is None else pre_out[start:end],
                    emit_mxfp8=eff_emit_mxfp8,
                    write_bf16=eff_write_bf16,
                    min_amax=eff_min_amax,
                )
                if result[0] is not sub_inputs[res_idx]:
                    all_inplace = False
                if output is None:
                    output = tuple([[] for _ in result])
                for bucket, value in zip(output, result, strict=True):
                    bucket.append(value)
            residual_in = inputs[res_idx]
            res_out = residual_in if (all_inplace and residual_in.is_contiguous()) else torch.cat(output[0], dim=0)
            post_cat = torch.cat(output[1], dim=0)
            comb_cat = torch.cat(output[2], dim=0)
            if not eff_emit_mxfp8:
                return res_out, post_cat, comb_cat, torch.cat(output[3], dim=0)
            norm_bf16 = None if not eff_write_bf16 else torch.cat(output[3], dim=0)
            fp8_vals = torch.cat(output[4], dim=0)
            fp8_smma = torch.cat(output[5], dim=1)
            return res_out, post_cat, comb_cat, norm_bf16, fp8_vals, fp8_smma

        residual = inputs[0 if self.operation == "pre" else 1]
        tokens, _, hidden = residual.shape
        partial_shape = self._partial_shape
        supports_inplace = self._supports_inplace_post_pre
        if partial_shape is None or supports_inplace is None:
            state = require_prepared(self.plan, "norm.mhc")
            partial_shape = tuple(int(dim) for dim in state.partial_shape)
            supports_inplace_fn = getattr(mhc, "supports_inplace_post_pre", None)
            supports_inplace = bool(callable(supports_inplace_fn) and supports_inplace_fn(state))
        partials = torch.empty((tokens, *partial_shape), dtype=torch.float32, device=residual.device)
        normalized = torch.empty((tokens, hidden), dtype=residual.dtype, device=residual.device)
        post = torch.empty((tokens, 4), dtype=torch.float32, device=residual.device)
        comb = torch.empty((tokens, 4, 4), dtype=torch.float32, device=residual.device)
        use_inplace_post_pre = (
            self.in_place_post_pre
            and tokens >= POST_PRE_INPLACE_MIN_TOKENS
            and residual.is_contiguous()
            and supports_inplace
        )
        rms_eps = float(self.options["rms_eps"])
        hc_eps = float(self.options["hc_eps"])
        sinkhorn_iters = int(self.options["sinkhorn_iters"])
        norm_eps = float(self.options["norm_eps"])

        if eff_emit_mxfp8:
            if tokens < POST_PRE_INPLACE_MIN_TOKENS and not getattr(self, "_allow_short_mxfp8_chunk", False):
                raise ValueError(
                    f"emit_mxfp8 is prefill-only (requires tokens >= {POST_PRE_INPLACE_MIN_TOKENS}), got {tokens}"
                )
            fp8_val_shape, fp8_smma_shape = mxfp8_dense_shapes(tokens, hidden)
            norm_fp8_vals = torch.empty(fp8_val_shape, dtype=torch.float8_e4m3fn, device=residual.device)
            smma_alloc = torch.empty if tokens % 128 == 0 else torch.zeros
            norm_fp8_smma = smma_alloc(fp8_smma_shape, dtype=torch.uint8, device=residual.device)
            if use_inplace_post_pre and pre_mix is not None:
                if pre_out is None:
                    raise ValueError("lagged mHC requires pre_out")
                x, res, prev_post, prev_comb = inputs
                mhc.post_pre_lagged_inplace_mxfp8(
                    x,
                    res,
                    prev_post,
                    prev_comb,
                    self.weights.fn,
                    self.weights.scale,
                    self.weights.base,
                    None,
                    pre_mix,
                    self.weights.norm,
                    partials,
                    normalized,
                    post,
                    comb,
                    pre_out,
                    norm_fp8_vals,
                    norm_fp8_smma,
                    eff_write_bf16,
                    eff_min_amax,
                    self.plan.handle,
                    None,
                    rms_eps,
                    hc_eps,
                    sinkhorn_iters,
                    norm_eps,
                )
                return (
                    res,
                    post,
                    comb,
                    normalized if eff_write_bf16 else None,
                    norm_fp8_vals,
                    norm_fp8_smma,
                )
            output = (
                residual
                if (self.in_place_pre and residual.is_contiguous())
                else torch.empty((tokens, 4, hidden), dtype=residual.dtype, device=residual.device)
            )
            buffers = [partials, normalized, post, comb, output]
            if pre_out is not None:
                buffers.append(pre_out)
            bound_mxfp8 = _mhc_bound_mxfp8_op()
            if bound_mxfp8 is None:
                raise RuntimeError("installed b12x norm.mhc does not expose bound_mxfp8_op")
            bound_mxfp8(
                [*inputs, self.weights.fn, self.weights.scale, self.weights.base],
                buffers,
                self.weights.norm,
                pre_mix,
                None,
                norm_fp8_vals,
                norm_fp8_smma,
                eff_write_bf16,
                eff_min_amax,
                self.operation,
                self.plan.handle,
                None,
                rms_eps,
                hc_eps,
                sinkhorn_iters,
                norm_eps,
            )
            return (
                output,
                post,
                comb,
                normalized if eff_write_bf16 else None,
                norm_fp8_vals,
                norm_fp8_smma,
            )

        if use_inplace_post_pre:
            x, res, prev_post, prev_comb = inputs
            if pre_mix is not None:
                if pre_out is None:
                    raise ValueError("lagged mHC requires pre_out")
                mhc.post_pre_lagged_inplace(
                    x,
                    res,
                    prev_post,
                    prev_comb,
                    self.weights.fn,
                    self.weights.scale,
                    self.weights.base,
                    None,
                    pre_mix,
                    self.weights.norm,
                    partials,
                    normalized,
                    post,
                    comb,
                    pre_out,
                    self.plan.handle,
                    None,
                    rms_eps,
                    hc_eps,
                    sinkhorn_iters,
                    norm_eps,
                )
            else:
                mhc.post_pre_inplace(
                    x,
                    res,
                    prev_post,
                    prev_comb,
                    self.weights.fn,
                    self.weights.scale,
                    self.weights.base,
                    None,
                    self.weights.norm,
                    partials,
                    normalized,
                    post,
                    comb,
                    self.plan.handle,
                    None,
                    rms_eps,
                    hc_eps,
                    sinkhorn_iters,
                    norm_eps,
                )
            return res, post, comb, normalized

        output = (
            residual
            if (self.in_place_pre and residual.is_contiguous())
            else torch.empty((tokens, 4, hidden), dtype=residual.dtype, device=residual.device)
        )
        buffers = [partials, normalized, post, comb, output]
        if pre_out is not None:
            buffers.append(pre_out)
        mhc.bound_op(
            [*inputs, self.weights.fn, self.weights.scale, self.weights.base],
            buffers,
            self.weights.norm,
            pre_mix,
            None,
            self.operation,
            self.plan.handle,
            None,
            rms_eps,
            hc_eps,
            sinkhorn_iters,
            norm_eps,
        )
        return output, post, comb, normalized


class PreparedMHCPost:
    def __init__(self, source, residual, post, comb, output, *, session, name):
        self.output = output
        self.plan = mhc.plan(
            mhc.Caps(device=residual.device, max_tokens=residual.shape[0], hidden_size=residual.shape[-1]),
            invocation={"operation": "post", "output_mode": "provided"},
        )
        declare(
            session,
            (
                self.plan.request(
                    name=name,
                    prepare_call=lambda state: PreparedCall(
                        run=lambda: mhc.run_prepared("post", source, residual, post, comb, out=output, state=state),
                        output=output,
                    ),
                ),
            ),
        )

    def functional(self):
        self.output = None
        return self

    def __call__(self, source, residual, post, comb, out=None):
        out = torch.empty_like(residual) if out is None else out
        mhc.post_op(source, residual, post, comb, out, self.plan.handle)
        return out


class PreparedMHCHead:
    """Learn a per-token reduction from hyperconnection streams to head features."""

    def __init__(self, residual, weights, output, *, rms_eps, hc_eps, session, name):
        from hyperflare_recipes.components.linear import UnquantizedProjection

        self.weights, self.output = weights, output
        self.rms_eps, self.hc_eps = rms_eps, hc_eps
        self.mixes = torch.zeros(residual.shape[:2], dtype=torch.float32, device=residual.device)
        self.projection = UnquantizedProjection(
            residual.flatten(1), weights["fn"], self.mixes, session=session, name=name + ".projection"
        ).functional(session=session)

    def functional(self):
        self.mixes = None
        self.output = None
        return self

    def __call__(self, residual):
        mixes = self.projection(residual.flatten(1))
        inverse = torch.rsqrt(residual.float().flatten(1).square().mean(-1, keepdim=True) + self.rms_eps)
        mixing = (mixes * inverse * self.weights["scale"] + self.weights["base"]).sigmoid() + self.hc_eps
        return (residual.float() * mixing[:, :, None]).sum(1).to(residual.dtype)


def supports_combine_norm_mxfp8(
    device=None,
    *,
    num_tokens: int | None = None,
    hidden_size: int | None = None,
    scale_layout: str = "swizzled_128x4",
    norm_precision: str = "fp32",
) -> bool:
    """True when b12x exposes SM120 single-launch 4-stream mHC combine + RMSNorm + MXFP8."""
    if not getattr(mhc, "SUPPORTS_FUSED_MHC_COMBINE_NORM_MXFP8", False):
        return False
    if device is not None:
        dev = torch.device(device)
        if dev.type == "cuda" and sm103.is_sm103(dev):
            return False
        if dev.type == "cuda" and not mhc.is_supported(dev):
            return False
    if hidden_size is not None:
        return bool(
            mhc.fused_mhc_combine_norm_mxfp8_supported(
                num_tokens=1 if num_tokens is None else int(num_tokens),
                hidden_size=int(hidden_size),
                norm_precision=norm_precision,
                scale_layout=scale_layout,
            )
        )
    return True


class PreparedMHCCombineNormMXFP8:
    """Single-launch SM120 4-stream mHC collapse + RMSNorm + block-32 MXFP8 quantization.

    Replaces separate ``mhc.run_collapse``, RMSNorm, and ``mxfp8.quantize_rows``
    launches with ``b12x.norm.mhc.plan_combine_norm_mxfp8`` (PDL-enabled),
    writing canonical ``swizzled_128x4`` or ``linear`` MXFP8 outputs directly
    consumable by ``QuantizedProjection`` / ``mxfp8_mm_bases``.
    """

    def __init__(
        self,
        state: torch.Tensor,
        norm_weight: torch.Tensor,
        *,
        session,
        name: str,
        pre_mix: torch.Tensor | None = None,
        eps: float = 1e-6,
        weight_offset: float = 0.0,
        norm_precision: str = "fp32",
        scale_layout: str = "swizzled_128x4",
        round_combined: bool = True,
        eps_outside_sqrt: bool = False,
        emit_norm_bf16: bool = False,
        emit_combined_bf16: bool = False,
        min_amax: float = 0.0,
        use_pdl: bool = True,
    ) -> None:
        if state.ndim != 3 or state.shape[1] != 4 or state.dtype != torch.bfloat16:
            raise ValueError("mHC combine+norm+MXFP8 requires BF16 [tokens, 4, hidden] state")
        tokens, _, hidden = (int(dim) for dim in state.shape)
        record_numeric_tensor(norm_weight)
        self.tokens = tokens
        self.hidden = hidden
        self.norm_weight = norm_weight
        self.eps = float(eps)
        self.weight_offset = float(weight_offset)
        self.scale_layout = str(scale_layout)
        self.emit_norm_bf16 = bool(emit_norm_bf16)
        self.emit_combined_bf16 = bool(emit_combined_bf16)
        self.has_pre_mix = pre_mix is not None
        device = state.device

        if self.scale_layout == "swizzled_128x4":
            self.fp8_shape, self.scale_shape = mxfp8_dense_shapes(tokens, hidden)
        elif self.scale_layout == "linear":
            self.fp8_shape = (tokens, hidden)
            self.scale_shape = (tokens, hidden // 32)
        else:
            raise ValueError(f"unsupported MXFP8 scale_layout: {self.scale_layout!r}")

        self._bound_state = state
        self._bound_pre_mix = pre_mix
        self._is_functional = False
        self._bound_outputs = None

        self.plan = mhc.plan_combine_norm_mxfp8(
            mhc.FusedMhcCombineNormMxfp8Caps(
                device=device,
                max_tokens=tokens,
                hidden_size=hidden,
                has_pre_mix=self.has_pre_mix,
                pre_mix_dtype=pre_mix.dtype if pre_mix is not None else torch.float32,
                weight_dtype=norm_weight.dtype,
                norm_precision=norm_precision,
                scale_layout=self.scale_layout,
                round_combined=bool(round_combined),
                eps_outside_sqrt=bool(eps_outside_sqrt),
                emit_norm_bf16=self.emit_norm_bf16,
                emit_combined_bf16=self.emit_combined_bf16,
                min_amax=float(min_amax),
                use_pdl=bool(use_pdl),
            )
        )

        def _prepare_call(st):
            fp8_prime, scale_prime, norm_prime, comb_prime = self._allocate_outputs(device)
            return PreparedCall(
                run=lambda: st.run(
                    state,
                    norm_weight,
                    fp8_prime,
                    scale_prime,
                    pre_mix=pre_mix,
                    norm_out=norm_prime,
                    combined_out=comb_prime,
                    eps=self.eps,
                    weight_offset=self.weight_offset,
                ),
                priming_owners=(
                    fp8_prime,
                    scale_prime,
                    *((norm_prime,) if norm_prime is not None else ()),
                    *((comb_prime,) if comb_prime is not None else ()),
                ),
            )

        declare(
            session,
            (
                self.plan.request(
                    name=name,
                    prepare_call=_prepare_call,
                ),
            ),
        )

        def _finalize_preparation() -> None:
            if not self._is_functional and self._bound_outputs is None:
                self._bound_outputs = self._allocate_outputs(device)

        register_finalizer(session, _finalize_preparation)

    def _allocate_outputs(
        self, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        fp8_out = torch.empty(self.fp8_shape, dtype=torch.float8_e4m3fn, device=device)
        scale_out = torch.empty(self.scale_shape, dtype=torch.uint8, device=device)
        norm_out = (
            torch.empty((self.tokens, self.hidden), dtype=torch.bfloat16, device=device)
            if self.emit_norm_bf16
            else None
        )
        comb_out = (
            torch.empty((self.tokens, self.hidden), dtype=torch.bfloat16, device=device)
            if self.emit_combined_bf16
            else None
        )
        return fp8_out, scale_out, norm_out, comb_out

    def functional(self):
        """Release declaration buffers and allocate invocation-local outputs per call."""
        self._is_functional = True
        self._bound_state = None
        self._bound_pre_mix = None
        self._bound_outputs = None
        return self

    def __call__(
        self,
        state: torch.Tensor | None = None,
        *,
        pre_mix: torch.Tensor | None = None,
        fp8_out: torch.Tensor | None = None,
        scale_out: torch.Tensor | None = None,
        norm_out: torch.Tensor | None = None,
        combined_out: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        if not self._is_functional:
            if self._bound_outputs is None:
                self._bound_outputs = self._allocate_outputs(self._bound_state.device)
            state = self._bound_state if state is None else state
            pre_mix = self._bound_pre_mix if pre_mix is None else pre_mix
            b_fp8, b_scale, b_norm, b_comb = self._bound_outputs
            fp8_out = b_fp8 if fp8_out is None else fp8_out
            scale_out = b_scale if scale_out is None else scale_out
            norm_out = b_norm if norm_out is None else norm_out
            combined_out = b_comb if combined_out is None else combined_out
        else:
            if state is None:
                raise ValueError("functional PreparedMHCCombineNormMXFP8 requires state")
            device = state.device
            if fp8_out is None:
                fp8_out = torch.empty(self.fp8_shape, dtype=torch.float8_e4m3fn, device=device)
            if scale_out is None:
                scale_out = torch.empty(self.scale_shape, dtype=torch.uint8, device=device)
            if self.emit_norm_bf16 and norm_out is None:
                norm_out = torch.empty((self.tokens, self.hidden), dtype=torch.bfloat16, device=device)
            if self.emit_combined_bf16 and combined_out is None:
                combined_out = torch.empty((self.tokens, self.hidden), dtype=torch.bfloat16, device=device)
        mhc.run_combine_norm_mxfp8(
            plan=self.plan,
            state=state,
            norm_weight=self.norm_weight,
            fp8_out=fp8_out,
            scale_out=scale_out,
            pre_mix=pre_mix,
            norm_out=norm_out,
            combined_out=combined_out,
            eps=self.eps,
            weight_offset=self.weight_offset,
        )
        return fp8_out, scale_out, norm_out, combined_out
