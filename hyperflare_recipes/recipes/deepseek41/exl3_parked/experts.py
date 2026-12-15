# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Split-bank parked EXL3 routed experts for DeepSeek-V4.1-Flash (Zero MixedRegion).

Memory layout (per parked layer ``L`` and matrix ``m in ("w1", "w3", "w2")``):
  - Hot trellis bank in VRAM: ``persistent_empty((H, *mat_shape), torch.int16, device)``
  - Cold trellis bank in pinned host RAM:
    ``host_allocator(f"layers.{L}.exl3.{m}.cold", (E - H, *mat_shape), torch.int16).device_view``
    (loaded through a 16-expert transient VRAM staging chunk, then freed)
  - Scales ``suh``, ``svh`` in VRAM: ``persistent_empty((E, dim), torch.float16, device)``
  - ONE single contiguous pointer slab in VRAM: ``persistent_empty((9, E), torch.int64, device)``
    in exact order ``(w1.tr, w1.suh, w1.svh, w3.tr, w3.suh, w3.svh, w2.tr, w2.suh, w2.svh)``,
    guaranteeing consecutive table spacing of ``E * 8`` bytes (``3072`` bytes for ``E = 384``).
    Slots ``0..H-1`` point into ``hot_bank``; slots ``H..E-1`` point into ``cold_bank``.

Prefill kernel A/B switch (``exl3_prefill_mode`` / ``FLARE_DS41_EXL3_PREFILL``):
  - ``"do_fp16"`` (default): capture-safe FP16 decode-once (``exl3_do.cu``) for hot experts,
    group kernel for cold experts.
  - ``"do_i8"``: capture-safe INT8 S8B decode-once (``exl3_do_i8.cu``; zero dynamic alloc,
    pre-allocated FP32 scale scratch & persistent work counters, cold-row skip) for hot
    experts, group kernel for cold experts.
  - ``"group"``: fused group kernel for both hot and cold experts.
"""

from __future__ import annotations

from dataclasses import dataclass
import os

import torch

from . import xmoe

MATRICES = ("w1", "w3", "w2")
POINTER_ORDER: tuple[tuple[str, str], ...] = (
    ("w1", "trellis"),
    ("w1", "suh"),
    ("w1", "svh"),
    ("w3", "trellis"),
    ("w3", "suh"),
    ("w3", "svh"),
    ("w2", "trellis"),
    ("w2", "suh"),
    ("w2", "svh"),
)

PREFILL_GROUP_WIDTH = 32
PREFILL_MODES = ("do_fp16", "do_i8", "group")
_PREFILL_MODE_ALIASES = {"do": "do_fp16", "fp16": "do_fp16", "i8": "do_i8", "int8": "do_i8"}
DO_MIN_ROWS = 128
DO_JOB_ROWS = 128
DO_I8_MIN_INTER = 640  # dof_gemm requires K/128 >= 5
PREFILL_GROUPS_MAX = 4
COLD_WIDTHS = (0, 8, 16, 24, 32)
STAGING_EXPERTS = 16


def normalize_prefill_mode(mode: str | None) -> str:
    raw = (mode or "").strip().lower()
    if not raw:
        return "do_fp16"
    resolved = _PREFILL_MODE_ALIASES.get(raw, raw)
    if resolved not in PREFILL_MODES:
        raise ValueError(f"invalid EXL3 prefill mode {mode!r}: expected one of {PREFILL_MODES}")
    return resolved


def prefill_mode() -> str:
    return normalize_prefill_mode(os.environ.get("FLARE_DS41_EXL3_PREFILL", "do_fp16"))


def do_job_capacity(routed_rows: int, experts: int) -> int:
    """Fixed job-table capacity: sum(ceil(c_e / 128)) <= ceil(R / 128) + E."""
    return -(-routed_rows // DO_JOB_ROWS) + experts


def do_i8_scale_floats(routed_rows: int, local_intermediate: int, hidden: int = xmoe.HIDDEN) -> int:
    """Exact FP32 scale scratch size for capture-safe S8B ``xmoe_do_i8_moe``."""
    hs = hidden // xmoe.HAD
    is_ = local_intermediate // xmoe.HAD
    return int(routed_rows) * (2 * hs + is_)


def prefill_groups() -> int:
    value = os.environ.get("FLARE_DS41_EXL3_PREFILL_GROUPS", "").strip()
    groups = int(value) if value else 4
    if not 1 <= groups <= PREFILL_GROUPS_MAX:
        raise ValueError(f"FLARE_DS41_EXL3_PREFILL_GROUPS={value!r}: expected 1..{PREFILL_GROUPS_MAX}")
    return groups


def prefill_pass_routes() -> int:
    value = os.environ.get("FLARE_DS41_EXL3_PREFILL_SCRATCH_ROWS", "").strip()
    routes = int(value) if value else 0
    if routes < 0 or routes % DO_JOB_ROWS:
        raise ValueError(f"FLARE_DS41_EXL3_PREFILL_SCRATCH_ROWS={value!r}: expected 0 or multiple of {DO_JOB_ROWS}")
    return routes


def prefill_cold_side() -> bool:
    value = os.environ.get("FLARE_DS41_EXL3_PREFILL_COLD_SIDE", "").strip()
    if value not in ("", "0", "1"):
        raise ValueError(f"FLARE_DS41_EXL3_PREFILL_COLD_SIDE={value!r}: expected 0 or 1")
    return value == "1"


def cold_side_sms() -> int:
    value = os.environ.get("FLARE_DS41_EXL3_COLD_SIDE", "").strip()
    k = int(value) if value else 0
    if k < 0 or k % xmoe.MOE_SMS_PER_EXPERT:
        raise ValueError(f"FLARE_DS41_EXL3_COLD_SIDE={value!r}: expected 0 or multiple of {xmoe.MOE_SMS_PER_EXPERT}")
    return k


def cold_width() -> int:
    value = os.environ.get("FLARE_DS41_EXL3_COLD_WIDTH", "").strip()
    width = int(value) if value else 0
    if width not in COLD_WIDTHS:
        raise ValueError(f"FLARE_DS41_EXL3_COLD_WIDTH={value!r}: expected one of {COLD_WIDTHS}")
    return width


def fused_prep() -> bool:
    value = os.environ.get("FLARE_DS41_EXL3_FUSED_PREP", "").strip()
    if value not in ("", "0", "1"):
        raise ValueError(f"FLARE_DS41_EXL3_FUSED_PREP={value!r}: expected 0 or 1")
    return value == "1"


def fused_prep_max_rows() -> int:
    value = os.environ.get("FLARE_DS41_EXL3_FUSED_PREP_MAX_ROWS", "").strip()
    rows = int(value) if value else 64
    if not 1 <= rows <= 64:
        raise ValueError(f"FLARE_DS41_EXL3_FUSED_PREP_MAX_ROWS={value!r}: expected 1..64")
    return rows


def bulk_min_rows() -> int:
    value = os.environ.get("FLARE_DS41_EXL3_BULK_MIN_ROWS", "").strip()
    rows = int(value) if value.lstrip("-").isdigit() else (0 if not value else -1)
    if not 0 <= rows <= 64:
        raise ValueError(f"FLARE_DS41_EXL3_BULK_MIN_ROWS={value!r}: expected 0 (off) or 1..64")
    return rows


def shared_side() -> bool:
    value = os.environ.get("FLARE_DS41_EXL3_SHARED_SIDE", "").strip()
    if value not in ("", "0", "1"):
        raise ValueError(f"FLARE_DS41_EXL3_SHARED_SIDE={value!r}: expected 0 or 1")
    return value == "1"


def transient_scratch() -> bool:
    value = os.environ.get("FLARE_DS41_EXL3_TRANSIENT_SCRATCH", "").strip().lower()
    if value not in ("", "0", "1", "true", "false", "yes", "no"):
        raise ValueError(f"FLARE_DS41_EXL3_TRANSIENT_SCRATCH={value!r}: expected 0 or 1")
    return value in ("1", "true", "yes")


def use_bulk(rows: int) -> bool:
    return 0 < BULK_MIN_ROWS <= rows <= 64


def do_passes(routed: int, pass_routes: int) -> list[tuple[int, int]]:
    step = pass_routes if 0 < pass_routes < routed else routed
    return [(start, min(routed, start + step)) for start in range(0, routed, step)] if routed else [(0, 0)]


def pass_counts(counts: torch.Tensor, start: int, stop: int) -> torch.Tensor:
    size = counts.abs()
    ends = torch.cumsum(size, 0)
    return (ends.clamp(max=stop) - (ends - size).clamp(min=start)).clamp(min=0)


def scratch_halfs(
    rows: int,
    local: int,
    groups: int,
    *,
    top_k: int = 6,
    decode_once: bool = False,
    pass_routes: int = 0,
    cold_side: bool = False,
) -> int:
    per_row = 2 * xmoe.HIDDEN + 2 * local
    need = groups * rows * per_row
    if not decode_once:
        return need
    routed = rows * top_k
    do = (min(routed, pass_routes) if pass_routes else routed) * per_row
    return need + do if cold_side else max(need, do)


def side_budgets(num_sms: int, k: int) -> tuple[int, int]:
    if not k:
        return num_sms, 0
    if 4 * (num_sms - k) < 3 * num_sms:
        raise ValueError(f"cold side stream: {k} of {num_sms} SMs leaves the hot kernel under 3/4 of the device")
    return num_sms - k, k


def _sanitize_ids(ids: torch.Tensor, num_experts: int) -> torch.Tensor:
    """Map out-of-range / masked router sentinels (e.g. -1 from packed prefill) to bucket ``num_experts``."""
    sentinel = torch.full_like(ids, num_experts)
    return torch.where((ids >= 0) & (ids < num_experts), ids, sentinel)


def torch_prep(ids, weights, hidden, num_experts: int, hot_rows: int):
    rows, top_k = ids.shape
    flat = _sanitize_ids(ids, num_experts).reshape(-1).to(torch.int64)
    order = torch.argsort(flat, stable=True)
    token_sorted = torch.div(order, top_k, rounding_mode="floor")
    weight_sorted = weights.reshape(-1).index_select(0, order).to(torch.float16)
    counts = torch.zeros(num_experts + 1, dtype=torch.int64, device=hidden.device)
    counts.scatter_add_(0, flat, torch.ones_like(flat))
    slots = torch.arange(num_experts + 1, device=hidden.device)
    hot = torch.where(slots < hot_rows, counts, -counts)
    cold = torch.where(slots < hot_rows, -counts, counts)
    acc = torch.zeros((rows, xmoe.HIDDEN), dtype=torch.float32, device=hidden.device)
    return token_sorted, weight_sorted, hot, cold, hidden.to(torch.float16).contiguous(), acc


def fused_prep_outputs(ext, ids, weights, hidden, num_experts: int, hot_rows: int):
    rows, top_k = ids.shape
    dev = hidden.device
    token_sorted = torch.empty(rows * top_k, dtype=torch.int64, device=dev)
    weight_sorted = torch.empty(rows * top_k, dtype=torch.float16, device=dev)
    hot = torch.empty(num_experts + 1, dtype=torch.int64, device=dev)
    cold = torch.empty(num_experts + 1, dtype=torch.int64, device=dev)
    x16 = torch.empty((rows, xmoe.HIDDEN), dtype=torch.float16, device=dev)
    acc = torch.empty((rows, xmoe.HIDDEN), dtype=torch.float32, device=dev)
    ext.xmoe_decode_prep(
        _sanitize_ids(ids, num_experts).contiguous(),
        weights.contiguous(),
        hidden.contiguous(),
        int(hot_rows),
        token_sorted,
        weight_sorted,
        hot,
        cold,
        x16,
        acc,
    )
    return token_sorted, weight_sorted, hot, cold, x16, acc


@dataclass
class Exl3Experts:
    """One layer's split-bank EXL3 routed experts on one rank (Zero MixedRegion).

    ``pointer_slab`` is ONE single contiguous ``persistent_empty((9, E), torch.int64, device)``
    in exact ``POINTER_ORDER`` so consecutive tables are spaced by ``E * 8`` bytes
    (``3072`` bytes for ``E = 384``).
    """

    hot_trellis: dict[str, torch.Tensor | None]
    cold_trellis: dict[str, torch.Tensor | None]
    cold_regions: dict[str, object]
    suh: dict[str, torch.Tensor]
    svh: dict[str, torch.Tensor]
    pointer_slab: torch.Tensor
    pointers: dict[tuple[str, str], torch.Tensor]
    bits: int
    codebook: str
    hot_rows: int
    num_experts: int
    local_intermediate: int
    prefill_mode: str = "do_fp16"
    hot_map: torch.Tensor | None = None

    @property
    def parked(self) -> bool:
        return self.hot_rows < self.num_experts

    @property
    def pointer_stride_bytes(self) -> int:
        return int(self.pointer_slab.stride(0) * self.pointer_slab.element_size())


def _build_contiguous_pointer_slab(
    *,
    num_experts: int,
    hot_rows: int,
    hot_trellis: dict[str, torch.Tensor | None],
    cold_trellis: dict[str, torch.Tensor | None],
    suh: dict[str, torch.Tensor],
    svh: dict[str, torch.Tensor],
    device: torch.device | str,
    allocator,
) -> tuple[torch.Tensor, dict[tuple[str, str], torch.Tensor]]:
    """Allocate ONE contiguous ``(9, E)`` int64 slab in exact ``POINTER_ORDER``."""
    host_slab = torch.empty((len(POINTER_ORDER), num_experts), dtype=torch.int64)
    for row_idx, (matrix, part) in enumerate(POINTER_ORDER):
        if part == "trellis":
            hot_t = hot_trellis[matrix]
            cold_t = cold_trellis[matrix]
            if hot_rows > 0:
                assert hot_t is not None
                step = int(hot_t.stride(0) * hot_t.element_size())
                base = int(hot_t.data_ptr())
                host_slab[row_idx, :hot_rows] = (
                    torch.arange(hot_rows, dtype=torch.int64) * step + base
                )
            if hot_rows < num_experts:
                assert cold_t is not None
                cold_count = num_experts - hot_rows
                step = int(cold_t.stride(0) * cold_t.element_size())
                base = int(cold_t.data_ptr())
                host_slab[row_idx, hot_rows:] = (
                    torch.arange(cold_count, dtype=torch.int64) * step + base
                )
        else:
            tensor = suh[matrix] if part == "suh" else svh[matrix]
            step = int(tensor.stride(0) * tensor.element_size())
            base = int(tensor.data_ptr())
            host_slab[row_idx] = torch.arange(num_experts, dtype=torch.int64) * step + base

    slab = allocator((len(POINTER_ORDER), num_experts), torch.int64, device)
    slab.copy_(host_slab.to(device))
    pointers = {key: slab[idx] for idx, key in enumerate(POINTER_ORDER)}
    return slab, pointers


def _resolve_codebook(loader, first_prefix: str, codebook: str | None) -> str:
    if codebook is not None:
        cb = str(codebook).strip().lower()
        if cb not in ("mul1", "mcg"):
            raise ValueError(f"unsupported EXL3 codebook {codebook!r}; expected 'mul1' or 'mcg'")
        return cb
    has_mul1 = f"{first_prefix}.w1.mul1" in loader._sources
    has_mcg = f"{first_prefix}.w1.mcg" in loader._sources
    if has_mcg and not has_mul1:
        return "mcg"
    return "mul1"


def load_exl3_parked_experts(
    loader,
    prefixes: list[str] | tuple[str, ...],
    *,
    rank: int,
    world: int,
    layer: int | None = None,
    hot_rows: int | None = None,
    host_allocator=None,
    codebook: str | None = None,
    prefill_mode_override: str | None = None,
    hot_map: torch.Tensor | None = None,
) -> Exl3Experts:
    """Load rank-sliced EXL3 experts into split VRAM hot / pinned-host cold banks (Zero MixedRegion).

    - Hot trellis slots ``0..H-1``: ``persistent_empty((H, *mat_shape), torch.int16, device)``
    - Cold trellis slots ``H..E-1``:
      ``host_allocator(f"layers.{layer}.exl3.{m}.cold", (E - H, *mat_shape), torch.int16).device_view``
      staged via a 16-expert transient VRAM chunk before ``.copy_()``, then freed.
    - Scales ``suh``, ``svh``: ``persistent_empty((E, dim), torch.float16, device)``.
    - Pointer slab: ONE contiguous ``persistent_empty((9, E), torch.int64, device)`` in exact
      ``POINTER_ORDER`` (``3072``-byte stride between tables for ``E = 384``).
    """
    from ignition.preparation.persistent import persistent_empty

    device = loader.device
    prefixes = tuple(prefixes)
    count = len(prefixes)
    if count <= 0:
        raise ValueError("EXL3 expert layer requires at least one expert")
    hot_rows = count if hot_rows is None else int(hot_rows)
    if not 0 <= hot_rows <= count:
        raise ValueError(f"hot_rows={hot_rows} out of range [0, {count}]")
    if hot_rows < count and host_allocator is None:
        raise ValueError(f"EXL3 parking needs host_allocator for {count - hot_rows} cold experts")

    resolved_cb = _resolve_codebook(loader, prefixes[0], codebook)
    first_t = loader._sources[f"{prefixes[0]}.w1.trellis"]
    bits = int(first_t.shape[-1]) // 16
    if bits != 3 and not (bits == 2 and resolved_cb == "mcg"):
        raise ValueError(f"EXL3 xmoe supports K=3 MUL1/MCG (and K=2 MCG), got K={bits} {resolved_cb!r}")

    hot_trellis: dict[str, torch.Tensor | None] = {}
    cold_trellis: dict[str, torch.Tensor | None] = {}
    cold_regions: dict[str, object] = {}
    suh: dict[str, torch.Tensor] = {}
    svh: dict[str, torch.Tensor] = {}
    mat_shapes: dict[str, tuple[int, ...]] = {}
    local_inter = 0

    for matrix in MATRICES:
        shape = tuple(loader._sources[f"{prefixes[0]}.{matrix}.trellis"].shape)
        local = xmoe.shard_matrix(
            matrix,
            {
                "trellis": torch.empty(shape, dtype=torch.int16, device="meta"),
                "suh": torch.empty(shape[0] * 16, device="meta"),
                "svh": torch.empty(shape[1] * 16, device="meta"),
            },
            rank,
            world,
        )
        m_shape = tuple(local["trellis"].shape)
        mat_shapes[matrix] = m_shape
        if matrix == "w1":
            local_inter = m_shape[1] * xmoe.TILE
        if hot_rows > 0:
            hot_trellis[matrix] = persistent_empty((hot_rows, *m_shape), torch.int16, device)
        else:
            hot_trellis[matrix] = None
        if hot_rows < count:
            layer_prefix = (
                f"layers.{layer}" if layer is not None else prefixes[0].rsplit(".ffn.experts.", 1)[0]
            )
            region_name = f"{layer_prefix}.exl3.{matrix}.cold"
            region = host_allocator(region_name, (count - hot_rows, *m_shape), torch.int16)
            cold_regions[matrix] = region
            cold_trellis[matrix] = region.device_view
        else:
            cold_trellis[matrix] = None
        suh[matrix] = persistent_empty((count, int(local["suh"].shape[0])), torch.float16, device)
        svh[matrix] = persistent_empty((count, int(local["svh"].shape[0])), torch.float16, device)

    markers: set[str] = set()
    staging: dict[str, torch.Tensor] = {}
    chunk = STAGING_EXPERTS
    for start in range(0, count, chunk):
        stop = min(count, start + chunk)
        hot_stop = min(stop, max(start, hot_rows))
        for slot in range(start, stop):
            prefix = prefixes[slot]
            for matrix in MATRICES:
                name = f"{prefix}.{matrix}"
                source = {part: loader._sources[f"{name}.{part}"] for part in ("trellis", "suh", "svh")}
                for marker in ("mul1", "mcg"):
                    if f"{name}.{marker}" in loader._sources:
                        markers.add(marker)
                local = xmoe.shard_matrix(matrix, source, rank, world)
                if tuple(local["trellis"].shape) != mat_shapes[matrix]:
                    raise ValueError(
                        f"{name}: EXL3 trellis shape {tuple(source['trellis'].shape)} differs from bank"
                    )
                if slot < hot_stop:
                    hot_bank = hot_trellis[matrix]
                    assert hot_bank is not None
                    loader._copy(hot_bank[slot], local["trellis"])
                else:
                    if matrix not in staging:
                        staging[matrix] = torch.empty((chunk, *mat_shapes[matrix]), dtype=torch.int16, device=device)
                    loader._copy(staging[matrix][slot - hot_stop], local["trellis"])
                loader._copy(suh[matrix][slot], local["suh"])
                loader._copy(svh[matrix][slot], local["svh"])
        if hot_stop < stop:
            session = getattr(loader, "_session", None)
            if session is not None:
                session.flush()
            for matrix in MATRICES:
                cold_bank = cold_trellis[matrix]
                assert cold_bank is not None
                cold_bank[hot_stop - hot_rows : stop - hot_rows].copy_(staging[matrix][: stop - hot_stop])

    session = getattr(loader, "_session", None)
    if session is not None:
        session.flush()
    staging.clear()

    if markers != {resolved_cb}:
        raise ValueError(f"EXL3 experts carry codebook markers {sorted(markers)}, expected {resolved_cb!r}")

    pointer_slab, pointers = _build_contiguous_pointer_slab(
        num_experts=count,
        hot_rows=hot_rows,
        hot_trellis=hot_trellis,
        cold_trellis=cold_trellis,
        suh=suh,
        svh=svh,
        device=device,
        allocator=persistent_empty,
    )
    resolved_prefill = (
        normalize_prefill_mode(prefill_mode_override)
        if prefill_mode_override is not None
        else prefill_mode()
    )
    return Exl3Experts(
        hot_trellis=hot_trellis,
        cold_trellis=cold_trellis,
        cold_regions=cold_regions,
        suh=suh,
        svh=svh,
        pointer_slab=pointer_slab,
        pointers=pointers,
        bits=bits,
        codebook=resolved_cb,
        hot_rows=hot_rows,
        num_experts=count,
        local_intermediate=local_inter,
        prefill_mode=resolved_prefill,
        hot_map=hot_map,
    )


# ---- Runtime state & capture-safe custom ops --------------------------------------------------------------------

PREFILL_MODE = prefill_mode()
PREFILL_GROUPS = prefill_groups()
PREFILL_PASS_ROUTES = prefill_pass_routes()
PREFILL_COLD_SIDE = prefill_cold_side()
COLD_WIDTH = cold_width()
FUSED_PREP = fused_prep()
FUSED_PREP_MAX_ROWS = fused_prep_max_rows()
BULK_MIN_ROWS = bulk_min_rows()
_BANKS: list[tuple[Exl3Experts, int, str]] = []
_SIDE: dict = {}
_PREFILL_SIDE: dict = {}
_SCRATCH: dict = {}
_LOCKS: dict = {}
_DO_JOBS: dict = {}
_DO_I8_SCALES: dict = {}
_DO_I8_COUNTERS: dict = {}


def _is_decode_once_mode(mode: str) -> bool:
    return mode in ("do_fp16", "do_i8")


def _uses_decode_once(rows: int, mode: str) -> bool:
    return rows > 64 and rows >= DO_MIN_ROWS and _is_decode_once_mode(mode)


def _uses_prefill_side(experts: Exl3Experts, rows: int, mode: str) -> bool:
    return PREFILL_COLD_SIDE and experts.parked and _uses_decode_once(rows, mode)


def _ensure_side(device, experts: Exl3Experts, rows: int, groups: int) -> None:
    k = cold_side_sms()
    if not k or not experts.parked or rows > 64:
        return
    if device.index not in _SIDE:
        num_sms = torch.cuda.get_device_properties(device).multi_processor_count
        hot_sms, cold_sms = side_budgets(num_sms, k)
        _SIDE[device.index] = (torch.cuda.Stream(device=device), hot_sms, cold_sms)
    # Side-stream decode scratch is only used for rows <= 64; size once at peak (64)
    # so ascending decode graph shapes never leak smaller persistent_empty slabs.
    _scratch(device, max(rows, 64), experts.local_intermediate, groups, side=True)


def _ensure_prefill_side(device, experts: Exl3Experts, rows: int, mode: str) -> None:
    if PREFILL_COLD_SIDE and not _is_decode_once_mode(mode):
        raise ValueError("FLARE_DS41_EXL3_PREFILL_COLD_SIDE=1 requires do_fp16 or do_i8 prefill mode")
    if _uses_prefill_side(experts, rows, mode) and device.index not in _PREFILL_SIDE:
        _PREFILL_SIDE[device.index] = torch.cuda.Stream(device=device)


def _ensure_locks(device) -> None:
    if device.index in _LOCKS:
        return
    ext = xmoe.extension()
    if not hasattr(ext, "xmoe_set_lock_buffers"):
        _LOCKS[device.index] = None
        return
    from ignition.preparation.persistent import persistent_zeros

    nbytes = int(ext.xmoe_lock_buffer_bytes())
    buffers = persistent_zeros((2, (nbytes + 255) // 256 * 256), torch.uint8, device)
    ext.xmoe_set_lock_buffers(device.index, buffers[0].data_ptr(), buffers[1].data_ptr())
    _LOCKS[device.index] = buffers


def _scratch(device, rows: int, local: int, groups: int, *, decode_once: bool = False, side: bool = False, cold_side: bool = False):
    if rows > 64 and not side and transient_scratch():
        need = scratch_halfs(
            rows,
            local,
            groups,
            decode_once=decode_once,
            pass_routes=PREFILL_PASS_ROUTES if decode_once else 0,
            cold_side=bool(cold_side),
        )
        return torch.empty((need,), dtype=torch.float16, device=device)
    # Reserve cold-side headroom whenever PREFILL_COLD_SIDE is globally enabled so an
    # earlier unparked resident layer (e.g. L0 with parked=False) does not allocate a
    # smaller persistent_empty slab that a later parked layer (L2) immediately leaks.
    reserve_cold_side = bool(cold_side or (decode_once and PREFILL_COLD_SIDE and not side))
    need = scratch_halfs(
        rows,
        local,
        groups,
        decode_once=decode_once,
        pass_routes=PREFILL_PASS_ROUTES if decode_once else 0,
        cold_side=reserve_cold_side,
    )
    key = (device.index, local, side)
    buffer = _SCRATCH.get(key)
    if buffer is None or buffer.numel() < need:
        from ignition.preparation.persistent import persistent_empty

        buffer = persistent_empty((need,), torch.float16, device)
        _SCRATCH[key] = buffer
    return buffer


def preallocate_scratch(
    device,
    *,
    max_prefill_rows: int,
    local_intermediate: int,
    num_experts: int = 384,
    top_k: int = 6,
    prefill_mode_name: str | None = None,
    has_parked: bool = True,
) -> None:
    """Pre-allocate persistent EXL3 scratch slabs once at peak capacity before graph capture.

    Prevents progressive regrowth leaks in ``core_storage.persistent`` when graphs are
    constructed in ascending row order or when resident layers precede parked layers.
    When ``FLARE_DS41_EXL3_TRANSIENT_SCRATCH=1`` is set, prefill scratch and do_i8
    scale scratch are allocated transiently in ``pool0`` inside ``_moe()`` instead,
    leaving only the small decode ``rows <= 64`` slab in persistent storage.
    """
    if device.type != "cuda":
        return
    transient = transient_scratch()
    mode = normalize_prefill_mode(prefill_mode_name) if prefill_mode_name is not None else PREFILL_MODE
    decode_groups = max(1, torch.cuda.get_device_properties(device).multi_processor_count // xmoe.MOE_SMS_PER_EXPERT)
    decode_need = scratch_halfs(64, local_intermediate, decode_groups, decode_once=False, cold_side=False)
    prefill_rows = int(max_prefill_rows)
    decode_once = _uses_decode_once(prefill_rows, mode)
    cold_side = bool(PREFILL_COLD_SIDE and has_parked and decode_once)
    if transient:
        peak_need = decode_need
    else:
        prefill_need = scratch_halfs(
            prefill_rows,
            local_intermediate,
            PREFILL_GROUPS if prefill_rows > 64 else decode_groups,
            decode_once=decode_once,
            pass_routes=PREFILL_PASS_ROUTES if decode_once else 0,
            cold_side=cold_side,
        )
        peak_need = max(decode_need, prefill_need)
    key = (device.index, local_intermediate, False)
    buf = _SCRATCH.get(key)
    if buf is None or buf.numel() < peak_need:
        from ignition.preparation.persistent import persistent_empty

        _SCRATCH[key] = persistent_empty((peak_need,), torch.float16, device)
    if has_parked and cold_side_sms() > 0:
        _scratch(device, 64, local_intermediate, decode_groups, side=True)
    if decode_once:
        routed = prefill_rows * int(top_k)
        pass_r = min(routed, PREFILL_PASS_ROUTES) if PREFILL_PASS_ROUTES else routed
        _do_jobs(device, do_job_capacity(pass_r, num_experts))
        if mode == "do_i8" and local_intermediate >= DO_I8_MIN_INTER:
            if not transient:
                _do_i8_scales(device, pass_r, local_intermediate)
            _do_i8_counter(device)


def _do_jobs(device, capacity: int):
    """Per-device decode-once job tables ``(job_i32 [3, J], job_ptr [3, J], job_meta [2])`` grown before capture."""
    tables = _DO_JOBS.get(device.index)
    if tables is None or tables[0].shape[1] < capacity:
        from ignition.preparation.persistent import persistent_zeros

        tables = (
            persistent_zeros((3, capacity), torch.int32, device),
            persistent_zeros((3, capacity), torch.int64, device),
            persistent_zeros((2,), torch.int32, device),
        )
        _DO_JOBS[device.index] = tables
    return tables


def _do_i8_scales(device, routed: int, local: int) -> torch.Tensor:
    """FP32 activation scale scratch for capture-safe ``xmoe_do_i8_moe``."""
    need = do_i8_scale_floats(routed, local)
    if transient_scratch():
        return torch.empty((need,), dtype=torch.float32, device=device)
    buf = _DO_I8_SCALES.get(device.index)
    if buf is None or buf.numel() < need:
        from ignition.preparation.persistent import persistent_empty

        buf = persistent_empty((need,), torch.float32, device)
        _DO_I8_SCALES[device.index] = buf
    return buf


def _do_i8_counter(device) -> torch.Tensor:
    """Caller-owned persistent int32 [2] work counter for capture-safe ``xmoe_do_i8_moe``."""
    ctr = _DO_I8_COUNTERS.get(device.index)
    if ctr is None:
        from ignition.preparation.persistent import persistent_zeros

        ctr = persistent_zeros((2,), torch.int32, device)
        _DO_I8_COUNTERS[device.index] = ctr
    return ctr


def _do_views(buffer: torch.Tensor, routed: int, local: int):
    h, i = routed * xmoe.HIDDEN, routed * local
    return (
        buffer[:h].view(routed, xmoe.HIDDEN),
        buffer[h : 2 * h].view(routed, xmoe.HIDDEN),
        buffer[2 * h : 2 * h + i].view(routed, local),
        buffer[2 * h + i : 2 * h + 2 * i].view(routed, local),
    )


def _views(buffer: torch.Tensor, groups: int, rows: int, local: int):
    h = groups * rows * xmoe.HIDDEN
    i = groups * rows * local
    return (
        buffer[:h].view(groups, rows, xmoe.HIDDEN),
        buffer[h : 2 * h].view(groups, rows, xmoe.HIDDEN),
        buffer[2 * h : 2 * h + i].view(groups, rows, local),
        buffer[2 * h + i : 2 * h + 2 * i].view(groups, rows, local),
    )


def _launch_do(ext, bank: Exl3Experts, hidden, out, counts, token_sorted, weight_sorted, row_exp, buffer, limit, *, mode: str = "do_fp16"):
    routed = int(token_sorted.shape[0])
    jobs = _do_jobs(hidden.device, do_job_capacity(routed, bank.num_experts))
    xg, xu, cg, cu = _do_views(buffer, routed, bank.local_intermediate)
    p = bank.pointers
    cb_id = 2 if bank.codebook == "mul1" else 1
    if mode == "do_i8" and bank.local_intermediate >= DO_I8_MIN_INTER:
        sc = _do_i8_scales(hidden.device, routed, bank.local_intermediate)
        ctr = _do_i8_counter(hidden.device)
        ext.xmoe_do_i8_moe(
            hidden, out, token_sorted, weight_sorted, row_exp, counts, int(bank.hot_rows), *jobs,
            p["w1", "trellis"], p["w1", "suh"], p["w1", "svh"],
            p["w3", "trellis"], p["w3", "suh"], p["w3", "svh"],
            p["w2", "trellis"], p["w2", "suh"], p["w2", "svh"],
            xg, xu, cg, cu, sc, ctr,
            bank.bits, cb_id, float(limit), xmoe.ACT_SILU, -1, -1,
        )
    else:
        ext.xmoe_do_moe(
            hidden, out, token_sorted, weight_sorted, row_exp, counts, int(bank.hot_rows), *jobs,
            p["w1", "trellis"], p["w1", "suh"], p["w1", "svh"],
            p["w3", "trellis"], p["w3", "suh"], p["w3", "svh"],
            p["w2", "trellis"], p["w2", "suh"], p["w2", "svh"],
            xg, xu, cg, cu,
            bank.bits, cb_id, float(limit), xmoe.ACT_SILU,
        )


def _launch(ext, bank: Exl3Experts, hidden, out, counts, token_sorted, weight_sorted, views, limit, *, force_group, width,
            sm_budget=0, lock_slot=0, bulk=False):
    mul1 = bank.codebook == "mul1"
    p = bank.pointers
    ext.xmoe_set_flat_bulk(int(bulk and not force_group))
    ext.xmoe_set_force_group(int(force_group))
    ext.xmoe_set_group_width(int(width))
    ext.xmoe_set_sm_budget(int(sm_budget))
    ext.xmoe_set_lock_slot(int(lock_slot))
    try:
        ext.exl3_moe(
            hidden, out, counts, token_sorted, weight_sorted, *views, xmoe.ACT_SILU,
            bank.bits, bank.bits, bank.bits,
            p["w1", "trellis"], p["w1", "suh"], p["w1", "svh"],
            p["w3", "trellis"], p["w3", "suh"], p["w3", "svh"],
            p["w2", "trellis"], p["w2", "suh"], p["w2", "svh"],
            not mul1, mul1, not mul1, mul1, not mul1, mul1, float(limit), -1,
        )
    finally:
        ext.xmoe_set_flat_bulk(0)
        ext.xmoe_set_force_group(0)
        ext.xmoe_set_group_width(0)
        ext.xmoe_set_sm_budget(0)
        ext.xmoe_set_lock_slot(0)


def _finish(acc, out, add):
    if add is None:
        out.copy_(acc)
    else:
        from . import merges

        merges.extension().xmoe_epilogue_add(acc, add.contiguous(), out)


def _moe(handle: int, hidden, ids, weights, out, limit: float, add=None):
    bank, groups, mode = _BANKS[handle]
    ext = xmoe.extension()
    rows, top_k = ids.shape
    prefill = rows > 64
    if FUSED_PREP and not prefill and rows <= FUSED_PREP_MAX_ROWS:
        _fused_moe(ext, bank, groups, hidden, ids, weights, out, limit, add=add)
        return
    flat = _sanitize_ids(ids, bank.num_experts).reshape(-1).to(torch.int64)
    order = torch.argsort(flat, stable=True)
    token_sorted = torch.div(order, top_k, rounding_mode="floor")
    weight_sorted = weights.reshape(-1).index_select(0, order).to(torch.float16)
    counts = torch.zeros(bank.num_experts + 1, dtype=torch.int64, device=hidden.device)
    counts.scatter_add_(0, flat, torch.ones_like(flat))
    decode_once = _uses_decode_once(rows, mode)
    g = PREFILL_GROUPS if prefill else groups
    cold_side = _uses_prefill_side(bank, rows, mode)
    buffer = _scratch(hidden.device, rows, bank.local_intermediate, g, decode_once=decode_once, cold_side=cold_side)
    views = _views(buffer, g, rows, bank.local_intermediate)
    width = PREFILL_GROUP_WIDTH if prefill else 0
    cold_w = width if prefill else COLD_WIDTH
    bulk = not prefill and use_bulk(rows)
    acc = torch.zeros((rows, xmoe.HIDDEN), dtype=torch.float32, device=hidden.device)
    x = hidden.to(torch.float16).contiguous()
    if decode_once:
        sorted_ids = flat.index_select(0, order)
        row_exp = torch.where(sorted_ids < bank.hot_rows, sorted_ids, torch.full_like(sorted_ids, -1)).to(torch.int32)
        side = None
        if bank.parked:
            slots = torch.arange(bank.num_experts + 1, device=hidden.device)
            cold = torch.where(slots < bank.hot_rows, -counts, counts)
            if cold_side:
                side, main = _PREFILL_SIDE[hidden.device.index], torch.cuda.current_stream(hidden.device)
                side.wait_stream(main)
                buffer.record_stream(side)
                with torch.cuda.stream(side):
                    _launch(ext, bank, x, acc, cold, token_sorted, weight_sorted, views, limit, force_group=True, width=width, lock_slot=1)
        do_buffer = buffer[g * rows * (2 * xmoe.HIDDEN + 2 * bank.local_intermediate) :] if cold_side else buffer
        routed = token_sorted.shape[0]
        for start, stop in do_passes(routed, PREFILL_PASS_ROUTES):
            part = counts if (start, stop) == (0, routed) else pass_counts(counts, start, stop)
            _launch_do(
                ext, bank, x, acc, part, token_sorted[start:stop], weight_sorted[start:stop],
                row_exp[start:stop], do_buffer, limit, mode=mode,
            )
        if side is not None:
            main.wait_stream(side)
        elif bank.parked:
            _launch(ext, bank, x, acc, cold, token_sorted, weight_sorted, views, limit, force_group=True, width=width)
    elif not bank.parked:
        _launch(ext, bank, x, acc, counts, token_sorted, weight_sorted, views, limit, force_group=False, width=width, bulk=bulk)
    else:
        slots = torch.arange(bank.num_experts + 1, device=hidden.device)
        hot = torch.where(slots < bank.hot_rows, counts, -counts)
        cold = torch.where(slots < bank.hot_rows, -counts, counts)
        side = _SIDE.get(hidden.device.index) if not prefill else None
        if side is None:
            _launch(ext, bank, x, acc, hot, token_sorted, weight_sorted, views, limit, force_group=False, width=width, bulk=bulk)
            _launch(ext, bank, x, acc, cold, token_sorted, weight_sorted, views, limit, force_group=True, width=cold_w)
        else:
            stream, hot_sms, cold_sms = side
            side_views = _views(_scratch(hidden.device, rows, bank.local_intermediate, g, side=True), g, rows, bank.local_intermediate)
            main = torch.cuda.current_stream(hidden.device)
            stream.wait_stream(main)
            with torch.cuda.stream(stream):
                _launch(ext, bank, x, acc, cold, token_sorted, weight_sorted, side_views, limit, force_group=True,
                        width=cold_w, sm_budget=cold_sms, lock_slot=1)
            _launch(ext, bank, x, acc, hot, token_sorted, weight_sorted, views, limit, force_group=False, width=width,
                    sm_budget=hot_sms, bulk=bulk)
            main.wait_stream(stream)
    _finish(acc, out, add)


def _fused_moe(ext, bank: Exl3Experts, groups, hidden, ids, weights, out, limit: float, *, add=None, prepped=None):
    rows = hidden.shape[0]
    if prepped is None:
        hot_rows = bank.hot_rows if bank.parked else bank.num_experts + 1
        prepped = fused_prep_outputs(ext, ids, weights, hidden, bank.num_experts, hot_rows)
    token_sorted, weight_sorted, hot, cold, x, acc = prepped
    views = _views(_scratch(hidden.device, rows, bank.local_intermediate, groups), groups, rows, bank.local_intermediate)
    bulk = use_bulk(rows)
    if not bank.parked:
        _launch(ext, bank, x, acc, hot, token_sorted, weight_sorted, views, limit, force_group=False, width=0, bulk=bulk)
    else:
        side = _SIDE.get(hidden.device.index)
        if side is None:
            _launch(ext, bank, x, acc, hot, token_sorted, weight_sorted, views, limit, force_group=False, width=0, bulk=bulk)
            _launch(ext, bank, x, acc, cold, token_sorted, weight_sorted, views, limit, force_group=True, width=COLD_WIDTH)
        else:
            stream, hot_sms, cold_sms = side
            side_views = _views(_scratch(hidden.device, rows, bank.local_intermediate, groups, side=True), groups, rows, bank.local_intermediate)
            main = torch.cuda.current_stream(hidden.device)
            stream.wait_stream(main)
            with torch.cuda.stream(stream):
                _launch(ext, bank, x, acc, cold, token_sorted, weight_sorted, side_views, limit, force_group=True,
                        width=COLD_WIDTH, sm_budget=cold_sms, lock_slot=1)
            _launch(ext, bank, x, acc, hot, token_sorted, weight_sorted, views, limit, force_group=False, width=0,
                    sm_budget=hot_sms, bulk=bulk)
            main.wait_stream(stream)
    _finish(acc, out, add)


@torch.library.custom_op("flare::ds41_exl3_moe", mutates_args=("out",))
def ds41_exl3_moe(handle: int, hidden: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor,
                  out: torch.Tensor, limit: float) -> None:
    _moe(handle, hidden, ids, weights, out, limit)


@ds41_exl3_moe.register_fake
def _ds41_exl3_moe_fake(handle, hidden, ids, weights, out, limit):
    pass


@torch.library.custom_op("flare::ds41_exl3_moe_after", mutates_args=("out",))
def ds41_exl3_moe_after(handle: int, hidden: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor,
                        after: torch.Tensor, out: torch.Tensor, limit: float) -> None:
    ds41_exl3_moe(handle, hidden, ids, weights, out, limit)


@ds41_exl3_moe_after.register_fake
def _ds41_exl3_moe_after_fake(handle, hidden, ids, weights, after, out, limit):
    pass


@torch.library.custom_op("flare::ds41_exl3_moe_after_sum", mutates_args=("out",))
def ds41_exl3_moe_after_sum(handle: int, hidden: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor,
                            after: torch.Tensor, out: torch.Tensor, limit: float) -> None:
    _moe(handle, hidden, ids, weights, out, limit, add=after)


@ds41_exl3_moe_after_sum.register_fake
def _ds41_exl3_moe_after_sum_fake(handle, hidden, ids, weights, after, out, limit):
    pass


@torch.library.custom_op(
    "flare::ds41_exl3_moe_prep",
    mutates_args=("token_sorted", "weight_sorted", "hot", "cold", "x16", "acc"),
)
def ds41_exl3_moe_prep(
    handle: int,
    hidden: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    hot_map: torch.Tensor | None,
    token_sorted: torch.Tensor,
    weight_sorted: torch.Tensor,
    hot: torch.Tensor,
    cold: torch.Tensor,
    x16: torch.Tensor,
    acc: torch.Tensor,
) -> None:
    from . import merges

    bank, _, _ = _BANKS[handle]
    hot_rows = bank.hot_rows if bank.parked else bank.num_experts + 1
    if hot_map is not None:
        safe_idx = ids.clamp(0, bank.num_experts - 1).to(torch.int64)
        mapped = torch.index_select(hot_map, 0, safe_idx.reshape(-1)).view(ids.shape)
        safe_ids = torch.where(
            (ids >= 0) & (ids < bank.num_experts),
            mapped,
            torch.full_like(mapped, bank.num_experts),
        ).contiguous()
    else:
        safe_ids = _sanitize_ids(ids, bank.num_experts).contiguous()
    table = torch.empty(0, dtype=torch.int32, device=ids.device)
    merges.extension().xmoe_decode_prep_mapped(
        safe_ids, table, weights.contiguous(), hidden.contiguous(),
        int(hot_rows), token_sorted, weight_sorted, hot, cold, x16, acc,
    )


@ds41_exl3_moe_prep.register_fake
def _ds41_exl3_moe_prep_fake(handle, hidden, ids, weights, hot_map, token_sorted, weight_sorted, hot, cold, x16, acc):
    pass


@torch.library.custom_op("flare::ds41_exl3_moe_prepped", mutates_args=("acc", "out"))
def ds41_exl3_moe_prepped(
    handle: int,
    token_sorted: torch.Tensor,
    weight_sorted: torch.Tensor,
    hot: torch.Tensor,
    cold: torch.Tensor,
    x16: torch.Tensor,
    acc: torch.Tensor,
    after: torch.Tensor | None,
    add_after: bool,
    out: torch.Tensor,
    limit: float,
) -> None:
    bank, groups, _ = _BANKS[handle]
    _fused_moe(
        xmoe.extension(),
        bank,
        groups,
        x16,
        None,
        None,
        out,
        limit,
        add=after if add_after else None,
        prepped=(token_sorted, weight_sorted, hot, cold, x16, acc),
    )


@ds41_exl3_moe_prepped.register_fake
def _ds41_exl3_moe_prepped_fake(handle, token_sorted, weight_sorted, hot, cold, x16, acc, after, add_after, out, limit):
    pass


def merge_prep_rows(rows: int) -> bool:
    from . import merges

    return merges.MERGE_TOPK and FUSED_PREP and rows <= min(64, FUSED_PREP_MAX_ROWS)


@dataclass(frozen=True)
class Exl3Prep:
    token_sorted: torch.Tensor
    weight_sorted: torch.Tensor
    hot: torch.Tensor
    cold: torch.Tensor
    x16: torch.Tensor
    acc: torch.Tensor

    def tensors(self):
        return self.token_sorted, self.weight_sorted, self.hot, self.cold, self.x16, self.acc


class PreparedExl3Experts:
    """Drop-in for ``PreparedRoutedExperts`` when a layer holds split-bank ``Exl3Experts``."""

    plan = None
    scale_plan = None
    supports_preinit_scatter = False
    supports_strided_a = False
    supports_w1_scale_reuse = False
    supports_async_csf_decode = False
    accepts_draft_ctx = False

    def __init__(
        self,
        source,
        experts: Exl3Experts,
        ids,
        weights,
        output,
        *,
        session=None,
        name="",
        workspace=None,
        router_plan=None,
        limit: float = xmoe.SWIGLU_LIMIT,
        prefill_mode_override: str | None = None,
        a_scales=None,
        reserve_sms=0,
        skip_zero_scatter=False,
        async_csf_decode=False,
    ):
        del session, name, workspace, router_plan, a_scales, reserve_sms, skip_zero_scatter, async_csf_decode
        if source.shape[-1] != xmoe.HIDDEN or output.shape != source.shape:
            raise ValueError("EXL3 experts take [rows, 5120] activations and write [rows, 5120]")
        self.experts = experts
        self.output = output
        self.limit = float(limit)
        self.prefill_mode = (
            normalize_prefill_mode(prefill_mode_override)
            if prefill_mode_override is not None
            else normalize_prefill_mode(experts.prefill_mode)
        )
        rows = int(source.shape[0])
        self.top_k = int(ids.shape[-1])
        self.output_layout = tuple(output.shape), output.dtype
        self.merge_prep = merge_prep_rows(rows)
        if source.device.type == "cuda":
            groups = max(1, torch.cuda.get_device_properties(source.device).multi_processor_count // xmoe.MOE_SMS_PER_EXPERT)
            _ensure_locks(source.device)
            g = PREFILL_GROUPS if rows > 64 else groups
            decode_once = _uses_decode_once(rows, self.prefill_mode)
            cold_side = _uses_prefill_side(experts, rows, self.prefill_mode)
            transient = transient_scratch()
            if not (rows > 64 and transient):
                _scratch(source.device, rows, experts.local_intermediate, g, decode_once=decode_once, cold_side=cold_side)
            _ensure_side(source.device, experts, rows, g)
            _ensure_prefill_side(source.device, experts, rows, self.prefill_mode)
            if decode_once:
                routed = rows * self.top_k
                pass_r = min(routed, PREFILL_PASS_ROUTES) if PREFILL_PASS_ROUTES else routed
                _do_jobs(source.device, do_job_capacity(pass_r, experts.num_experts))
                if self.prefill_mode == "do_i8" and experts.local_intermediate >= DO_I8_MIN_INTER:
                    if not transient:
                        _do_i8_scales(source.device, pass_r, experts.local_intermediate)
                    _do_i8_counter(source.device)
            if self.merge_prep:
                from . import merges

                merges.extension()
        else:
            groups = 1
        self.handle = len(_BANKS)
        _BANKS.append((experts, groups, self.prefill_mode))

    def prep(self, normalized, ids, weights, hot_map=None) -> Exl3Prep:
        rows, dev = normalized.shape[0], normalized.device
        routes, bins = rows * self.top_k, self.experts.num_experts + 1
        prep = Exl3Prep(
            torch.empty(routes, dtype=torch.int64, device=dev),
            torch.empty(routes, dtype=torch.float16, device=dev),
            torch.empty(bins, dtype=torch.int64, device=dev),
            torch.empty(bins, dtype=torch.int64, device=dev),
            torch.empty((rows, xmoe.HIDDEN), dtype=torch.float16, device=dev),
            torch.empty((rows, xmoe.HIDDEN), dtype=torch.float32, device=dev),
        )
        ds41_exl3_moe_prep(self.handle, normalized, ids, weights, hot_map, *prep.tensors())
        return prep

    def functional(self, *, session=None):
        del session
        self.output = None
        return self

    def __call__(
        self,
        normalized,
        ids,
        weights,
        *,
        router_logits=None,
        selected_logits=None,
        image_mask=None,
        prequant_a_values=None,
        prequant_a_scales=None,
        has_draft_ctx=False,
        after=None,
        prepped: Exl3Prep | None = None,
        add_after: bool = False,
    ):
        del router_logits, selected_logits, image_mask, prequant_a_values, prequant_a_scales, has_draft_ctx
        shape, dtype = self.output_layout
        out = torch.empty(shape, dtype=dtype, device=normalized.device)
        if add_after and after is None:
            raise ValueError("the merged epilogue adds the shared expert's output: pass it as after")
        if prepped is not None:
            ds41_exl3_moe_prepped(self.handle, *prepped.tensors(), after, bool(add_after), out, self.limit)
            return out
        if add_after:
            ds41_exl3_moe_after_sum(self.handle, normalized, ids, weights, after, out, self.limit)
            return out
        if after is not None:
            ds41_exl3_moe_after(self.handle, normalized, ids, weights, after, out, self.limit)
            return out
        ds41_exl3_moe(self.handle, normalized, ids, weights, out, self.limit)
        return out
