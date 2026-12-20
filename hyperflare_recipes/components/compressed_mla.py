# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared mixed-format sliding-window and indexed latent attention.

Native SM120 H24 MLA kernels, fused Q-RoPE, and fused inv-RoPE MXFP8 output
dispatch live inside ``b12x.attention.compressed_sparse_mla``; this module
provides thin preparation and custom-op bindings without monkey-patching.
"""

from contextlib import nullcontext
import inspect
import math
import weakref
from functools import partial

import torch
from b12x.attention import compressed_sparse_mla as mla
from b12x.gemm import wo_projection
from b12x.preparation import PreparedCall
from b12x.preparation.types import plan_from_handle, require_prepared

from hyperflare_recipes.fixtures.compressed_mla import Inputs, benchmark_call
from hyperflare_recipes.fixtures.resources import candidate_inputs
from ignition.preparation.scratch import ScratchArena, planned_scratch, prime_owners
from ignition.preparation.tuning import declare, register_finalizer


class _TensorShapeStride:
    """Primitive shape/stride descriptor avoiding tensor retention in fallback metadata."""

    __slots__ = ("shape", "_stride")

    def __init__(self, shape: tuple[int, ...], stride: tuple[int, ...]):
        self.shape = shape
        self._stride = stride

    def stride(self) -> tuple[int, ...]:
        return self._stride


def _weak_session_ref(session):
    if session is None:
        return lambda: None
    try:
        return weakref.ref(session)
    except TypeError:
        return lambda s=session: s


def _specs_fit_frozen_arena(specs, workspace) -> bool:
    if not isinstance(workspace, ScratchArena) or not workspace.frozen:
        return True
    needed = sum(
        (math.prod(spec.shape) * spec.dtype.itemsize + 255) // 256 * 256
        for spec in specs
    )
    return needed <= workspace.nbytes


def _transient_storage_context():
    try:
        from ignition.preparation.persistent import active_core_storage
    except ImportError:
        return nullcontext()
    storage = active_core_storage()
    return nullcontext() if storage is None else storage.transient()


def supports_prefill_mg_q_angles() -> bool:
    """Return True when native b12x prefill MLA exposes fused Q-RoPE via q_angles."""
    return bool(getattr(mla, "MLA_PREFILL_MG_SUPPORTS_Q_ANGLES", False))


def supports_prefill_mg_mxfp8_inv_rope_out() -> bool:
    """Return True when native b12x prefill MLA exposes fused inv-RoPE MXFP8 output for WO."""
    if not getattr(mla, "MLA_PREFILL_MG_SUPPORTS_MXFP8_INV_ROPE_OUT", False):
        return False
    return "mxfp8_inv_rope_heads_per_group" in inspect.signature(mla.invocation_from_tensors).parameters


def supports_request_ids() -> bool:
    """Return True when native b12x compressed_sparse_mla supports compact indexed_request_ids."""
    return "indexed_request_ids" in getattr(mla.Binding, "__dataclass_fields__", {})


def _mla_bind_accepts_q_angles() -> bool:
    return "q_angles" in getattr(mla.Binding, "__dataclass_fields__", {})


def _mla_forward_accepts_q_angles() -> bool:
    return (
        _mla_bind_accepts_q_angles()
        and "q_angles_present" in inspect.signature(mla.invocation_from_tensors).parameters
    )


def state_uses_q_rope(state) -> bool:
    """Return True when a prepared native b12x compressed-MLA state executes fused Q-RoPE."""
    return bool(getattr(state, "uses_q_angles", False))


def state_uses_mxfp8_inv_rope_out(state) -> bool:
    """Return True when a prepared native b12x compressed-MLA state writes fused inv-RoPE MXFP8 output."""
    return bool(getattr(state, "uses_mxfp8_inv_rope_out", False))


def supports_split_swa_h24() -> bool:
    """Return True when native b12x compressed_sparse_mla supports split-SWA H24 gather."""
    try:
        return "swa_history_present" in inspect.signature(mla.invocation_from_tensors).parameters
    except (TypeError, ValueError):
        return False


def state_uses_swa_history(state) -> bool:
    """Return True when a prepared native b12x compressed-MLA state gathers split SWA history."""
    return bool(getattr(state, "uses_swa_history", False))


def supports_kv_ready_before_pdl() -> bool:
    """Return True when native b12x compressed_sparse_mla exposes plan-time kv_ready_before_pdl."""
    try:
        return "kv_ready_before_pdl" in inspect.signature(mla.invocation_from_tensors).parameters
    except (TypeError, ValueError):
        return False


def _mla_forward_accepts_kv_ready_before_pdl() -> bool:
    """Return True when native b12x compressed_sparse_mla accepts kv_ready_before_pdl at run time."""
    try:
        if "kv_ready_before_pdl" in inspect.signature(mla.run).parameters:
            return True
    except (TypeError, ValueError):
        pass
    try:
        from b12x.attention._shared.mla.compressed_api import compressed_sparse_mla_decode_forward

        return "kv_ready_before_pdl" in inspect.signature(compressed_sparse_mla_decode_forward).parameters
    except (ImportError, TypeError, ValueError):
        return False


def state_uses_kv_ready_before_pdl(state) -> bool:
    """Return True when a prepared native b12x compressed-MLA state enables early SWA KV prefetch."""
    return bool(getattr(state, "uses_kv_ready_before_pdl", False))


def _split_swa_run_kwargs(
    swa_history: torch.Tensor | None,
    swa_history_rows: torch.Tensor | None,
    *,
    required: bool | None = None,
) -> dict[str, object]:
    """Validate paired split-SWA history operands and return ``mla.run`` keyword arguments."""
    if (swa_history is None) != (swa_history_rows is None):
        raise ValueError("swa_history and swa_history_rows must be supplied together")
    provided = swa_history is not None
    if required is not None and provided != required:
        if required:
            raise ValueError("split-SWA compressed MLA requires swa_history and swa_history_rows")
        raise ValueError("swa_history and swa_history_rows require a split-SWA compressed MLA plan")
    if provided:
        return {"swa_history": swa_history, "swa_history_rows": swa_history_rows}
    return {}


def supports_fused_mxfp8_wo() -> bool:
    """Return True when the installed b12x supports prepared fused MLA->MXFP8 WO output."""
    try:
        caps_params = inspect.signature(mla.Caps).parameters
        inv_params = inspect.signature(mla.invocation_from_tensors).parameters
        return (
            "fused_mxfp8_wo" in caps_params
            and "mxfp8_wo_out" in inv_params
            and hasattr(wo_projection, "input_rows_from_bases")
            and hasattr(wo_projection, "input_storage_shapes")
            and hasattr(wo_projection, "run_prequantized_out")
        )
    except (TypeError, ValueError):
        return False


def validate_mla_compute_mode(mode):
    """Validate an arithmetic request before loading model weights."""
    if mode not in ("auto", "bf16"):
        raise ValueError("MLA compute mode must be 'auto' or 'bf16'")
    if mode != "auto" and "compute_mode" not in inspect.signature(mla.Caps).parameters:
        raise ValueError("BF16 MLA arithmetic requires FlashInfer/b12x with the"
                         " compressed_sparse_mla.Caps.compute_mode preparation API;"
                         " select a preparation environment that provides this API")


@torch.library.custom_op("flare::compressed_cache_write", mutates_args=("cache",))
def _write(kv: torch.Tensor, cache: torch.Tensor, slots: torch.Tensor, handle: int,
           history: torch.Tensor | None = None, history_rows: torch.Tensor | None = None) -> None:
    mla.write_cache(kv, cache, slots, plan=plan_from_handle(handle), history=history, history_rows=history_rows)


@_write.register_fake
def _write_fake(kv, cache, slots, handle, history=None, history_rows=None):
    pass


class PreparedCompressedCacheWriter:
    def __init__(self, values, cache, slots, *, page_size, kind, session, name, cache_format="deepseek_v41",
                 history=None, history_rows=None, snapshot_tokens=0):
        if bool(snapshot_tokens) != (history is not None and history_rows is not None):
            raise ValueError("snapshot cache writers require history, row IDs, and a prefix extent")
        if (history is None) != (history_rows is None):
            raise ValueError("history and history_rows must be supplied together")
        self.plan = mla.plan_cache_writer(mla.CacheWriterQuery(max_rows=values.shape[0],
            page_size=page_size, cache_kind=kind, cache_format=cache_format,
            slot_dtype=str(slots.dtype).removeprefix("torch."), snapshot_tokens=snapshot_tokens,
            max_requests=0 if history_rows is None else history_rows.numel()),
            device=values.device)
        self.cache, self.slots = cache, slots
        self.history, self.history_rows = history, history_rows

        def prepare(state):
            source = torch.zeros_like(values)
            rows = self.plan.query.max_requests or 1
            target = torch.empty_strided((rows, cache.shape[1]), cache.stride(), dtype=cache.dtype, device=cache.device)
            positions = torch.arange(values.shape[0], dtype=slots.dtype, device=slots.device)
            if snapshot_tokens:
                suffix = page_size - snapshot_tokens
                positions = positions // suffix * page_size + snapshot_tokens + positions % suffix
                positions.masked_fill_(positions >= rows * page_size, -1)
                seed = torch.zeros((rows + 1, snapshot_tokens * 528), dtype=torch.uint8, device=cache.device)
                selected = torch.arange(1, rows + 1, dtype=torch.int64, device=cache.device)
            else:
                positions.masked_fill_(positions >= page_size, -1)
                seed = selected = None
            return PreparedCall(run=lambda: state.run(source, target, positions, history=seed, history_rows=selected))

        declare(session, (self.plan.request(name=name, prepare_call=prepare),))

    def functional(self, *, session, cache=...):
        if cache is not ...:
            self.cache = cache
        register_finalizer(session, self._release_examples)
        return self

    def _release_examples(self):
        self.slots = self.history_rows = None

    def __call__(self, values, slots=None, *, history_rows=None, cache=None):
        _write(values, self.cache if cache is None else cache, self.slots if slots is None else slots, self.plan.handle,
               self.history, self.history_rows if history_rows is None else history_rows)


@torch.library.custom_op("flare::compressed_mla", mutates_args=("out", "scratch"))
def _attend(q: torch.Tensor, swa: torch.Tensor, indices: torch.Tensor, lengths: torch.Tensor,
            indexed: torch.Tensor | None, indexed_indices: torch.Tensor | None,
            indexed_lengths: torch.Tensor | None, page_table: torch.Tensor | None,
            sink: torch.Tensor, out: torch.Tensor, scratch: torch.Tensor, scale: float, handle: int,
            swa_history: torch.Tensor | None = None,
            swa_history_rows: torch.Tensor | None = None,
            q_angles: torch.Tensor | None = None,
            request_ids: torch.Tensor | None = None,
            kv_ready_before_pdl: bool = False) -> None:
    plan = plan_from_handle(handle)
    state = require_prepared(plan, "attention.compressed_sparse_mla", q.device)
    run_kw = _split_swa_run_kwargs(
        swa_history, swa_history_rows, required=state_uses_swa_history(state)
    )
    bind_kw = {} if request_ids is None else {"indexed_request_ids": request_ids}
    if q_angles is not None and _mla_bind_accepts_q_angles():
        bind_kw["q_angles"] = q_angles
    binding = mla.bind(plan, scratch=scratch, q=q, swa_indices=indices, swa_lengths=lengths,
        indexed_indices=indexed_indices, indexed_lengths=indexed_lengths, indexed_page_table=page_table,
        **bind_kw)
    if q_angles is not None and _mla_forward_accepts_q_angles():
        run_kw["q_angles"] = q_angles
    if kv_ready_before_pdl and _mla_forward_accepts_kv_ready_before_pdl():
        run_kw["kv_ready_before_pdl"] = True
    mla.run(binding=binding, swa_k_cache=swa, indexed_k_cache=indexed,
            attn_sink=sink, sm_scale=scale, out=out, **run_kw)


@_attend.register_fake
def _attend_fake(q, swa, indices, lengths, indexed, indexed_indices, indexed_lengths,
                 page_table, sink, out, scratch, scale, handle,
                 swa_history=None, swa_history_rows=None, q_angles=None, request_ids=None,
                 kv_ready_before_pdl=False):
    pass


@torch.library.custom_op("flare::compressed_mla_mxfp8", mutates_args=("wo_scratch", "scratch"))
def _attend_mxfp8(q: torch.Tensor, swa: torch.Tensor, indices: torch.Tensor, lengths: torch.Tensor,
                  indexed: torch.Tensor | None, indexed_indices: torch.Tensor | None,
                  indexed_lengths: torch.Tensor | None, page_table: torch.Tensor | None,
                  sink: torch.Tensor, wo_scratch: torch.Tensor, scratch: torch.Tensor,
                  inv_rope_angles: torch.Tensor, scale: float, mla_handle: int, wo_handle: int,
                  q_angles: torch.Tensor | None = None,
                  request_ids: torch.Tensor | None = None) -> None:
    """Run prefill MLA writing fused inv-RoPE MXFP8 (values, scale_mma) into WO scratch."""
    from b12x.gemm import wo_projection

    mla_plan = plan_from_handle(mla_handle)
    wo_plan = plan_from_handle(wo_handle)
    x_q_values, x_q_scale_mma = wo_projection.prequantized_x_q_views(
        wo_plan, scratch=wo_scratch, tokens=int(q.shape[0]),
    )
    bind_kw = {} if request_ids is None else {"indexed_request_ids": request_ids}
    if q_angles is not None and _mla_bind_accepts_q_angles():
        bind_kw["q_angles"] = q_angles
    binding = mla.bind(
        mla_plan, scratch=scratch, q=q, swa_indices=indices, swa_lengths=lengths,
        indexed_indices=indexed_indices, indexed_lengths=indexed_lengths,
        indexed_page_table=page_table, **bind_kw,
    )
    run_kw = {
        "out_mxfp8_values": x_q_values,
        "out_mxfp8_scale_mma": x_q_scale_mma,
        "inv_rope_angles": inv_rope_angles,
    }
    if q_angles is not None and _mla_forward_accepts_q_angles():
        run_kw["q_angles"] = q_angles
    mla.run(
        binding=binding, swa_k_cache=swa, indexed_k_cache=indexed,
        attn_sink=sink, sm_scale=scale, out=None, **run_kw,
    )


@_attend_mxfp8.register_fake
def _attend_mxfp8_fake(q, swa, indices, lengths, indexed, indexed_indices, indexed_lengths,
                       page_table, sink, wo_scratch, scratch, inv_rope_angles, scale,
                       mla_handle, wo_handle, q_angles=None, request_ids=None):
    pass


@torch.library.custom_op(
    "flare::compressed_mla_mxfp8_wo",
    mutates_args=("values", "scale_rows", "scale_mma", "scratch"),
)
def _attend_mxfp8_wo(
    q: torch.Tensor, swa: torch.Tensor, indices: torch.Tensor, lengths: torch.Tensor,
    indexed: torch.Tensor | None, indexed_indices: torch.Tensor | None,
    indexed_lengths: torch.Tensor | None, page_table: torch.Tensor | None,
    sink: torch.Tensor | None, positions: torch.Tensor, cos_sin_cache: torch.Tensor,
    values: torch.Tensor, scale_rows: torch.Tensor, scale_mma: torch.Tensor,
    scratch: torch.Tensor, scale: float, handle: int,
) -> None:
    plan = plan_from_handle(handle)
    hpg = int(plan.query.mxfp8_heads_per_group)
    groups = int(plan.query.num_q_heads) // hpg
    mxfp8_wo_out = wo_projection.input_rows_from_bases(values, scale_rows, scale_mma, groups=groups)
    binding = mla.bind(plan, scratch=scratch, q=q, swa_indices=indices, swa_lengths=lengths,
        indexed_indices=indexed_indices, indexed_lengths=indexed_lengths, indexed_page_table=page_table)
    mla.run(binding=binding, swa_k_cache=swa, indexed_k_cache=indexed,
            attn_sink=sink, sm_scale=scale, mxfp8_wo_out=mxfp8_wo_out,
            positions=positions, cos_sin_cache=cos_sin_cache, mxfp8_heads_per_group=hpg)


@_attend_mxfp8_wo.register_fake
def _attend_mxfp8_wo_fake(q, swa, indices, lengths, indexed, indexed_indices, indexed_lengths,
                          page_table, sink, positions, cos_sin_cache, values, scale_rows, scale_mma,
                          scratch, scale, handle):
    pass


class PreparedCompressedMLA:
    fused_mxfp8_wo = False
    swa_history_present = False
    kv_ready_before_pdl = False

    def __init__(self, query, window, indices, lengths, sink, output, *, indexed=None,
                 indexed_indices=None, indexed_lengths=None, page_table=None, request_ids=None,
                 window_page_size=128, indexed_page_size=64, mode="decode", session, name, workspace,
                 cache_format="deepseek_v41", decode_row_capacity=None, compute_mode="auto",
                 mxfp8_wo_bases=None, positions=None, cos_sin_cache=None, mxfp8_heads_per_group=None,
                 swa_history_present: bool = False,
                 kv_ready_before_pdl: bool = False,
                 q_angles_present=False, mxfp8_inv_rope_heads_per_group=0):
        validate_mla_compute_mode(compute_mode)
        self.device = query.device
        self.fused_mxfp8_wo = mxfp8_wo_bases is not None
        self.swa_history_present = bool(swa_history_present)
        self.kv_ready_before_pdl = bool(kv_ready_before_pdl)
        self.mxfp8_inv_rope_heads_per_group = int(mxfp8_inv_rope_heads_per_group)
        if self.swa_history_present:
            # b12x H24 split-SWA uses Caps.swa_page_size as the physical staging row
            # token count while swa_indices use logical stride (128 + swa_page_size):
            # offsets < 128 gather from swa_history[swa_history_rows[blk], loc], and
            # offsets >= 128 gather from window[blk, loc - 128].
            if cache_format != "deepseek_v41":
                raise ValueError("split-SWA H24 MLA requires cache_format='deepseek_v41'")
            if type(window_page_size) is not int or not 0 < window_page_size < 128:
                raise ValueError("split-SWA H24 MLA requires 0 < window_page_size < 128")
            if (
                window.ndim != 2
                or window.dtype != torch.uint8
                or int(window.shape[1]) != window_page_size * 528
            ):
                raise ValueError(
                    "split-SWA H24 MLA requires uint8 2D compact staging window with width == window_page_size * 528"
                )
        width = 0 if indexed_indices is None else indexed_indices.shape[1]
        caps_kwargs = dict(
            device=query.device, num_q_heads=query.shape[1], max_q_rows=query.shape[0],
            max_width=indices.shape[1] + width, swa_width=indices.shape[1], indexed_width=width,
            max_page_table_width=1 if page_table is None else page_table.shape[1],
            swa_page_size=window_page_size, indexed_page_size=indexed_page_size,
            cache_format=cache_format, mode=mode, decode_row_capacity=decode_row_capacity,
            compute_mode=compute_mode,
        )
        inv_params = inspect.signature(mla.invocation_from_tensors).parameters
        if self.fused_mxfp8_wo:
            if self.swa_history_present:
                raise ValueError("fused_mxfp8_wo cannot be combined with swa_history_present")
            if not supports_fused_mxfp8_wo():
                raise ValueError("installed b12x compressed_sparse_mla does not support fused_mxfp8_wo")
            if output is not None:
                raise ValueError("fused MXFP8 WO compressed MLA requires output=None")
            if positions is None or cos_sin_cache is None or mxfp8_heads_per_group is None:
                raise ValueError("fused MXFP8 WO compressed MLA requires positions, cos_sin_cache, and mxfp8_heads_per_group")
            if not isinstance(mxfp8_wo_bases, (tuple, list)) or len(mxfp8_wo_bases) != 3:
                raise ValueError(
                    "fused MXFP8 WO compressed MLA requires a 3-tuple of (values, scale_rows, scale_mma) bases"
                )
            hpg = int(mxfp8_heads_per_group)
            num_heads = int(query.shape[1])
            if hpg <= 0 or num_heads % hpg != 0:
                raise ValueError(
                    f"mxfp8_heads_per_group ({hpg}) must be positive and evenly divide query heads ({num_heads})"
                )
            groups = num_heads // hpg
            expected_shapes = wo_projection.input_storage_shapes(
                int(query.shape[0]), groups, hpg * int(query.shape[2])
            )
            for base_name, tensor, expected_shape, expected_dtype in zip(
                ("values", "scale_rows", "scale_mma"),
                mxfp8_wo_bases,
                expected_shapes,
                (torch.float8_e4m3fn, torch.uint8, torch.uint8),
                strict=True,
            ):
                if (
                    not isinstance(tensor, torch.Tensor)
                    or tuple(tensor.shape) != expected_shape
                    or tensor.dtype != expected_dtype
                    or tensor.device != query.device
                    or not tensor.is_contiguous()
                ):
                    raise ValueError(
                        f"fused MXFP8 WO {base_name} base must be contiguous {expected_shape} "
                        f"({expected_dtype}) on {query.device}"
                    )
            if positions.dtype not in (torch.int32, torch.int64):
                raise ValueError(f"fused MXFP8 WO positions must be int32 or int64, got {positions.dtype}")
            if positions.device != query.device:
                raise ValueError(f"fused MXFP8 WO positions must be on {query.device}, got {positions.device}")
            if (
                cos_sin_cache.ndim != 2
                or int(cos_sin_cache.shape[1]) < 64
                or cos_sin_cache.stride(1) != 1
                or int(cos_sin_cache.stride(0)) < 64
            ):
                raise ValueError(
                    "fused MXFP8 WO cos_sin_cache must be 2D with width >= 64, row stride >= 64, and unit inner stride"
                )
            if cos_sin_cache.dtype not in (torch.float32, torch.bfloat16):
                raise ValueError(
                    f"fused MXFP8 WO cos_sin_cache must be float32 or bfloat16, got {cos_sin_cache.dtype}"
                )
            if cos_sin_cache.device != query.device:
                raise ValueError(
                    f"fused MXFP8 WO cos_sin_cache must be on {query.device}, got {cos_sin_cache.device}"
                )
            mxfp8_wo_out = wo_projection.input_rows_from_bases(*mxfp8_wo_bases, groups=groups)
            caps_kwargs["fused_mxfp8_wo"] = True
            inv_kw = {"q_angles_present": True} if (q_angles_present and "q_angles_present" in inv_params) else {}
            invocation = mla.invocation_from_tensors(
                q=query, swa_k_cache=window, indexed_k_cache=indexed, attn_sink=sink,
                mxfp8_wo_out=mxfp8_wo_out, positions=positions, cos_sin_cache=cos_sin_cache,
                mxfp8_heads_per_group=hpg, **inv_kw,
            )
            fixture_kwargs = dict(
                fused_mxfp8_wo=True,
                mxfp8_heads_per_group=hpg,
                positions_dtype=positions.dtype,
                cos_sin_dtype=cos_sin_cache.dtype,
                cos_sin_stride=int(cos_sin_cache.stride(0)),
            )
        else:
            if positions is not None or cos_sin_cache is not None or mxfp8_heads_per_group is not None:
                raise ValueError("positions, cos_sin_cache, and mxfp8_heads_per_group require mxfp8_wo_bases")
            inv_kw: dict[str, object] = {}
            if self.swa_history_present:
                if not supports_split_swa_h24():
                    raise ValueError(
                        "split-SWA H24 MLA requires b12x with invocation_from_tensors(swa_history_present)"
                    )
                inv_kw["swa_history_present"] = True
            if self.kv_ready_before_pdl and "kv_ready_before_pdl" in inv_params:
                inv_kw["kv_ready_before_pdl"] = True
            if q_angles_present and "q_angles_present" in inv_params:
                inv_kw["q_angles_present"] = True
            if self.mxfp8_inv_rope_heads_per_group > 0:
                if "mxfp8_inv_rope_heads_per_group" not in inv_params:
                    raise ValueError(
                        "fused MXFP8 inv-RoPE MLA requires b12x with invocation_from_tensors(mxfp8_inv_rope_heads_per_group)"
                    )
                inv_kw["mxfp8_inv_rope_heads_per_group"] = self.mxfp8_inv_rope_heads_per_group
                output = None
            invocation = mla.invocation_from_tensors(
                q=query, swa_k_cache=window, indexed_k_cache=indexed, attn_sink=sink, out=output, **inv_kw,
            )
            fixture_kwargs = {
                "swa_history_present": self.swa_history_present,
                "mxfp8_inv_rope_heads_per_group": self.mxfp8_inv_rope_heads_per_group,
            }
        caps = mla.Caps(**caps_kwargs)
        self.plan = mla.plan(caps, invocation=invocation)
        self.query, self.window, self.indexed, self.output = query, window, indexed, output
        self.mxfp8_wo_bases = None if mxfp8_wo_bases is None else tuple(mxfp8_wo_bases)
        self.positions, self.cos_sin_cache = positions, cos_sin_cache
        self.inputs = dict(q=query, swa_indices=indices, swa_lengths=lengths,
            indexed_indices=indexed_indices, indexed_lengths=indexed_lengths, indexed_page_table=page_table)
        if request_ids is not None:
            self.inputs["indexed_request_ids"] = request_ids
        self.sink, self.scale = sink, query.shape[-1] ** -.5
        self.workspace = workspace
        self.device = query.device

        def prepare(state):
            if not getattr(session, "prime", True):
                scratch = planned_scratch(state.scratch_specs(), workspace)
                binding = state.bind_for_preparation(scratch=scratch, **self.inputs)

                def _unprimed():
                    raise RuntimeError("PreparedCompressedMLA.prepare_call run() invoked when session.prime is False")

                return PreparedCall(run=_unprimed, owners=prime_owners(workspace, scratch, binding))
            inputs = benchmark_inputs()
            scratch = planned_scratch(state.scratch_specs(), workspace)
            uses_swa_history = state_uses_swa_history(state)
            if self.swa_history_present and not uses_swa_history:
                raise RuntimeError(
                    "split-SWA compressed MLA requires a prepared state with uses_swa_history=True"
                )
            uses_rope = state_uses_q_rope(state)
            uses_mxfp8 = state_uses_mxfp8_inv_rope_out(state)
            bind_args = dict(inputs.binding)
            if uses_rope and _mla_bind_accepts_q_angles():
                bind_args["q_angles"] = inputs.q_angles
            binding = state.bind_for_preparation(scratch=scratch, **bind_args)
            run_kw = _split_swa_run_kwargs(
                getattr(inputs, "swa_history", None),
                getattr(inputs, "swa_history_rows", None),
                required=uses_swa_history,
            )
            if uses_rope and _mla_forward_accepts_q_angles():
                run_kw["q_angles"] = inputs.q_angles
            if getattr(state, "uses_kv_ready_before_pdl", False):
                run_kw["kv_ready_before_pdl"] = True
            if self.fused_mxfp8_wo:
                return PreparedCall(
                    run=lambda: state.run(
                        binding, swa_k_cache=inputs.window, indexed_k_cache=inputs.indexed,
                        attn_sink=inputs.sink, sm_scale=self.scale,
                        mxfp8_wo_out=inputs.mxfp8_wo_out, positions=inputs.positions,
                        cos_sin_cache=inputs.cos_sin_cache,
                        mxfp8_heads_per_group=inputs.mxfp8_heads_per_group, **run_kw,
                    ),
                    owners=prime_owners(workspace, inputs, scratch, binding),
                )
            if uses_mxfp8:
                run_kw["out_mxfp8_values"] = inputs.out_mxfp8_values
                run_kw["out_mxfp8_scale_mma"] = inputs.out_mxfp8_scale_mma
                run_kw["inv_rope_angles"] = inputs.q_angles
            out_arg = None if uses_mxfp8 else inputs.out
            return PreparedCall(
                run=lambda: state.run(
                    binding, swa_k_cache=inputs.window, indexed_k_cache=inputs.indexed,
                    attn_sink=inputs.sink, sm_scale=self.scale, out=out_arg, **run_kw,
                ),
                owners=prime_owners(workspace, inputs, scratch, binding),
            )

        benchmark_inputs = candidate_inputs(partial(
            Inputs, query, window, indexed, self.inputs,
            cache_format, window_page_size, indexed_page_size, **fixture_kwargs,
        ), session=session)
        declare(session, (self.plan.request(name=name, prepare_call=prepare,
            benchmark_call=partial(benchmark_call, inputs=benchmark_inputs, workspace=workspace)),))
        register_finalizer(session, self.rebind, workspace=workspace)
        self._is_functional = False
        # Store only primitive descriptors + a weak session reference (zero tensors,
        # workspace, or benchmark closures) so bound mode never leaks preparation objects.
        self._kv_ready_fallback = (
            (
                caps,
                invocation,
                _weak_session_ref(session),
                name,
                cache_format,
                window_page_size,
                indexed_page_size,
                fixture_kwargs,
                tuple(int(d) for d in window.shape),
                tuple(int(s) for s in window.stride()),
                indexed is not None,
            )
            if self.kv_ready_before_pdl
            else None
        )

    def release_kv_ready_fallback(self) -> None:
        """Drop plan-revision metadata once kv_ready_before_pdl can no longer be revised."""
        self._kv_ready_fallback = None

    def disable_kv_ready_before_pdl(self) -> None:
        """Re-plan with kv_ready_before_pdl=False when fused SWA write falls back at finalize time.

        Fails closed without mutating ``self.kv_ready_before_pdl`` or ``self.plan`` if
        preparation fallback metadata, declaration inputs, or an active preparation
        session are unavailable, or if a bound frozen ``ScratchArena`` cannot fit the
        revised plan's scratch requirements.
        """
        if not self.kv_ready_before_pdl:
            return
        fallback = getattr(self, "_kv_ready_fallback", None)
        if fallback is None:
            raise RuntimeError(
                "cannot disable kv_ready_before_pdl after preparation fallback metadata was released"
            )
        (
            caps,
            invocation,
            session_ref,
            name,
            cache_format,
            window_page_size,
            indexed_page_size,
            fixture_kwargs,
            window_shape,
            window_stride,
            has_indexed,
        ) = fallback
        if "kv_ready_before_pdl" not in invocation:
            if getattr(self.plan, "prepared", None) is not None and self.uses_kv_ready_before_pdl():
                raise RuntimeError(
                    "cannot disable kv_ready_before_pdl: prepared plan still uses kv_ready_before_pdl"
                )
            self.kv_ready_before_pdl = False
            self._kv_ready_fallback = None
            return

        session = session_ref()
        if session is None or not hasattr(session, "prepare"):
            raise RuntimeError(
                "cannot disable kv_ready_before_pdl without an active preparation session"
            )
        if self.inputs is None or self.query is None:
            raise RuntimeError(
                "cannot disable kv_ready_before_pdl after functional finalization released declaration inputs"
            )

        old_plan = self.plan
        selection = getattr(old_plan, "selection", None)
        override = None if selection is None else getattr(selection, "config", None)
        disabled_invocation = type(invocation)(
            {k: v for k, v in invocation.items() if k != "kv_ready_before_pdl"}
        )
        new_plan = mla.plan(caps, invocation=disabled_invocation, override=override)

        ws = self.workspace
        is_functional = bool(getattr(self, "_is_functional", False))

        def _prepare_fallback(state):
            specs = tuple(state.scratch_specs())
            fits_ws = _specs_fit_frozen_arena(specs, ws)
            if not fits_ws and not is_functional:
                raise RuntimeError(
                    "frozen scratch arena cannot fit revised kv_ready_before_pdl=False plan in bound mode"
                )
            if fits_ws:
                scratch = planned_scratch(specs, ws)
                scratch_ws = ws
            else:
                with _transient_storage_context():
                    views = tuple(
                        torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)
                        for spec in specs
                    )
                scratch = views[0] if len(views) == 1 else views
                scratch_ws = None

            if not getattr(session, "prime", True):
                binding = state.bind_for_preparation(scratch=scratch, **self.inputs)

                def _unprimed():
                    raise RuntimeError(
                        "PreparedCompressedMLA.prepare_call run() invoked when session.prime is False"
                    )

                owners = (
                    prime_owners(scratch_ws, scratch, binding)
                    if scratch_ws is not None
                    else (scratch, binding)
                )
                return PreparedCall(run=_unprimed, owners=owners)

            window_desc = (
                self.window
                if self.window is not None
                else _TensorShapeStride(window_shape, window_stride)
            )
            indexed_desc = (
                self.indexed
                if self.indexed is not None
                else (object() if has_indexed else None)
            )
            with _transient_storage_context():
                inputs = Inputs(
                    self.query,
                    window_desc,
                    indexed_desc,
                    self.inputs,
                    cache_format,
                    window_page_size,
                    indexed_page_size,
                    **fixture_kwargs,
                )
            uses_swa_history = state_uses_swa_history(state)
            if self.swa_history_present and not uses_swa_history:
                raise RuntimeError(
                    "split-SWA compressed MLA requires a prepared state with uses_swa_history=True"
                )
            uses_rope = state_uses_q_rope(state)
            uses_mxfp8 = state_uses_mxfp8_inv_rope_out(state)
            bind_args = dict(inputs.binding)
            if uses_rope and _mla_bind_accepts_q_angles():
                bind_args["q_angles"] = inputs.q_angles
            binding = state.bind_for_preparation(scratch=scratch, **bind_args)
            run_kw = _split_swa_run_kwargs(
                getattr(inputs, "swa_history", None),
                getattr(inputs, "swa_history_rows", None),
                required=uses_swa_history,
            )
            if uses_rope and _mla_forward_accepts_q_angles():
                run_kw["q_angles"] = inputs.q_angles
            if getattr(state, "uses_kv_ready_before_pdl", False):
                raise RuntimeError(
                    "revised compressed MLA plan unexpectedly enabled kv_ready_before_pdl"
                )
            if uses_mxfp8:
                run_kw["out_mxfp8_values"] = inputs.out_mxfp8_values
                run_kw["out_mxfp8_scale_mma"] = inputs.out_mxfp8_scale_mma
                run_kw["inv_rope_angles"] = inputs.q_angles
            out_arg = None if uses_mxfp8 else inputs.out
            owners = (
                prime_owners(scratch_ws, inputs, scratch, binding)
                if scratch_ws is not None
                else (inputs, scratch, binding)
            )
            return PreparedCall(
                run=lambda: state.run(
                    binding,
                    swa_k_cache=inputs.window,
                    indexed_k_cache=inputs.indexed,
                    attn_sink=inputs.sink,
                    sm_scale=self.scale,
                    out=out_arg,
                    **run_kw,
                ),
                owners=owners,
            )

        result = session.prepare(
            (new_plan.request(name=f"{name}.no_kv_ready_pdl", prepare_call=_prepare_fallback),),
            autotune=False,
        )
        if result is not None and hasattr(result, "close"):
            result.close()
        if getattr(old_plan, "prepared", None) is not None and getattr(new_plan, "prepared", None) is None:
            raise RuntimeError("revised compressed MLA plan was not prepared by session")
        if getattr(new_plan, "prepared", None) is not None and state_uses_kv_ready_before_pdl(
            getattr(new_plan.prepared, "state", None)
        ):
            if hasattr(session, "release"):
                session.release(new_plan)
            raise RuntimeError(
                "revised compressed MLA plan unexpectedly enabled kv_ready_before_pdl"
            )
        new_specs = tuple(new_plan.scratch_specs())
        if not is_functional and not _specs_fit_frozen_arena(new_specs, ws):
            if hasattr(session, "release"):
                session.release(new_plan)
            raise RuntimeError(
                "frozen scratch arena cannot fit revised kv_ready_before_pdl=False plan in bound mode"
            )
        new_scratch = None
        if not is_functional and getattr(self, "scratch", None) is not None and self.workspace is not None:
            try:
                new_scratch = planned_scratch(new_specs, self.workspace)
            except BaseException:
                if hasattr(session, "release"):
                    session.release(new_plan)
                raise
        self.plan = new_plan
        self.kv_ready_before_pdl = False
        self._kv_ready_fallback = None
        if is_functional:
            self.scratch = None
            if getattr(self, "scratch_layout", None) is not None:
                self.scratch_layout = tuple(
                    (tuple(spec.shape), spec.dtype) for spec in new_specs
                )
        elif new_scratch is not None:
            self.scratch = new_scratch
        if old_plan is not None and hasattr(session, "release"):
            session.release(old_plan)

    def uses_split_swa(self) -> bool:
        state = require_prepared(self.plan, "attention.compressed_sparse_mla", self.device)
        return state_uses_swa_history(state)

    def uses_kv_ready_before_pdl(self) -> bool:
        state = require_prepared(self.plan, "attention.compressed_sparse_mla", self.device)
        return state_uses_kv_ready_before_pdl(state)

    def uses_q_rope(self) -> bool:
        state = require_prepared(self.plan, "attention.compressed_sparse_mla", self.device)
        return state_uses_q_rope(state)

    def uses_mxfp8_inv_rope_out(self) -> bool:
        state = require_prepared(self.plan, "attention.compressed_sparse_mla", self.device)
        return state_uses_mxfp8_inv_rope_out(state)

    def rebind(self):
        self.scratch = planned_scratch(self.plan.scratch_specs(), self.workspace)

    def functional(self, *, session, window=..., indexed=...):
        self._is_functional = True
        if window is not ...:
            self.window = window
        if indexed is not ...:
            self.indexed = indexed
        if self.fused_mxfp8_wo:
            self.output_layout = None
            self.mxfp8_bases_layout = tuple((tuple(t.shape), t.dtype) for t in self.mxfp8_wo_bases)
        else:
            self.output_layout = (
                None
                if self.output is None
                else (tuple(self.output.shape), tuple(self.output.stride()), self.output.dtype)
            )
            self.mxfp8_bases_layout = None
        register_finalizer(session, self._finalize_functional)
        return self

    def _finalize_functional(self):
        self.scratch_layout = tuple((tuple(spec.shape), spec.dtype) for spec in self.plan.scratch_specs())
        self.query = self.output = self.inputs = self.workspace = self.scratch = None
        self.mxfp8_wo_bases = self.positions = self.cos_sin_cache = None
        self._kv_ready_fallback = None

    def __call__(self, query=None, indices=None, lengths=None, *, indexed_indices=None,
                 indexed_lengths=None, page_table=None, request_ids=None, window=None, indexed=None, q_angles=None,
                 swa_history=None, swa_history_rows=None, kv_ready_before_pdl=False,
                 positions=None, cos_sin_cache=None,
                 wo_scratch=None, wo_handle=None, inv_rope_angles=None):
        if self.inputs is not None:
            return self._bound_call(
                indexed=indexed,
                swa_history=swa_history,
                swa_history_rows=swa_history_rows,
                kv_ready_before_pdl=kv_ready_before_pdl,
                q_angles=q_angles,
                wo_scratch=wo_scratch,
                wo_handle=wo_handle,
                inv_rope_angles=inv_rope_angles,
            )
        _split_swa_run_kwargs(
            swa_history,
            swa_history_rows,
            required=False if (self.fused_mxfp8_wo or wo_scratch is not None) else self.swa_history_present,
        )
        scratch, = (torch.empty(shape, dtype=dtype, device=query.device) for shape, dtype in self.scratch_layout)
        active_indexed = self.indexed if indexed is None else indexed
        if self.fused_mxfp8_wo:
            if positions is None or cos_sin_cache is None:
                raise ValueError("functional fused MXFP8 WO compressed MLA requires positions and cos_sin_cache")
            values, scale_rows, scale_mma = (
                torch.empty(shape, dtype=dtype, device=query.device)
                for shape, dtype in self.mxfp8_bases_layout
            )
            _attend_mxfp8_wo(query, self.window if window is None else window, indices, lengths, active_indexed,
                indexed_indices, indexed_lengths, page_table, self.sink, positions, cos_sin_cache,
                values, scale_rows, scale_mma, scratch, self.scale, self.plan.handle)
            return values, scale_rows, scale_mma
        if wo_scratch is not None:
            if wo_handle is None or inv_rope_angles is None:
                raise ValueError("fused MXFP8 MLA requires wo_scratch, wo_handle, and inv_rope_angles together")
            _attend_mxfp8(
                query, self.window if window is None else window, indices, lengths, active_indexed,
                indexed_indices, indexed_lengths, page_table, self.sink, wo_scratch, scratch,
                inv_rope_angles, self.scale, self.plan.handle, wo_handle, q_angles, request_ids,
            )
            return wo_scratch
        shape, stride, dtype = self.output_layout
        output = torch.empty_strided(shape, stride, dtype=dtype, device=query.device)
        if q_angles is None and request_ids is None and not kv_ready_before_pdl:
            _attend(query, self.window if window is None else window, indices, lengths, active_indexed,
                    indexed_indices, indexed_lengths, page_table, self.sink, output, scratch, self.scale,
                    self.plan.handle, swa_history, swa_history_rows)
        else:
            _attend(query, self.window if window is None else window, indices, lengths, active_indexed,
                    indexed_indices, indexed_lengths, page_table, self.sink, output, scratch, self.scale,
                    self.plan.handle, swa_history, swa_history_rows, q_angles, request_ids,
                    bool(kv_ready_before_pdl))
        return output

    def _bound_call(self, *, indexed=None, swa_history=None, swa_history_rows=None, kv_ready_before_pdl=False,
                    q_angles=None, wo_scratch=None, wo_handle=None, inv_rope_angles=None):
        _split_swa_run_kwargs(
            swa_history,
            swa_history_rows,
            required=False if (self.fused_mxfp8_wo or wo_scratch is not None) else self.swa_history_present,
        )
        args = self.inputs
        active_indexed = self.indexed if indexed is None else indexed
        if self.fused_mxfp8_wo:
            values, scale_rows, scale_mma = self.mxfp8_wo_bases
            _attend_mxfp8_wo(self.query, self.window, args["swa_indices"], args["swa_lengths"], active_indexed,
                args["indexed_indices"], args["indexed_lengths"], args["indexed_page_table"],
                self.sink, self.positions, self.cos_sin_cache,
                values, scale_rows, scale_mma, self.scratch, self.scale, self.plan.handle)
            return self.mxfp8_wo_bases
        if wo_scratch is not None:
            if wo_handle is None or inv_rope_angles is None:
                raise ValueError("fused MXFP8 MLA requires wo_scratch, wo_handle, and inv_rope_angles together")
            _attend_mxfp8(
                self.query, self.window, args["swa_indices"], args["swa_lengths"], active_indexed,
                args["indexed_indices"], args["indexed_lengths"], args["indexed_page_table"],
                self.sink, wo_scratch, self.scratch, inv_rope_angles, self.scale,
                self.plan.handle, wo_handle, q_angles, args.get("indexed_request_ids"),
            )
            return wo_scratch
        request_ids = args.get("indexed_request_ids")
        if q_angles is None and request_ids is None and not kv_ready_before_pdl:
            _attend(self.query, self.window, args["swa_indices"], args["swa_lengths"], active_indexed,
                    args["indexed_indices"], args["indexed_lengths"], args["indexed_page_table"],
                    self.sink, self.output, self.scratch, self.scale, self.plan.handle,
                    swa_history, swa_history_rows)
        else:
            _attend(self.query, self.window, args["swa_indices"], args["swa_lengths"], active_indexed,
                    args["indexed_indices"], args["indexed_lengths"], args["indexed_page_table"],
                    self.sink, self.output, self.scratch, self.scale, self.plan.handle,
                    swa_history, swa_history_rows, q_angles, request_ids, bool(kv_ready_before_pdl))
        return self.output
