# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Hybrid DeepSeek-V4.1-Flash-1214 expert ranking and global hot-budget allocation.

Combines:
1. Diffbot's ``plan-1214-agent30-c512.json`` (which marks 5,296 cold expert IDs across
   the 40 backbone layers, leaving 10,064 definitely-hot IDs for the 1214 checkpoint), and
2. Legacy 1017 routing frequency counts (``expert-routes-rank0-layer{L}.json``) to order
   the definitely-hot IDs at the front of each layer and rank the remaining cold IDs so
   dialing ``HOT`` above the plan's baseline (~249 avg) promotes the warmest experts first.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re

DEFAULT_PLAN_1214_PATH = Path(
    "/mnt/ai_a/DeepSeek-V4.1-Flash-1214-EXL3-3bpw/recipe/plans/plan-1214-agent30-c512.json"
)
DEFAULT_LEGACY_ORDER_DIR = Path(
    "/home/aabduh/ds41-tp3/analysis/work/exl3-flare/release/public/recipes/"
    "DeepSeek-V4.1-Flash Hyperflare-tp2-exl3-20261117/expert-order"
)
DEFAULT_RESIDENT_LAYERS: tuple[int, ...] = (0, 1, 5)
DEFAULT_TARGET_HOT: int = 328

_LAYER_KEY_RE = re.compile(r"(?:^|\.)layers\.(\d+)(?:\.|$)")


def parse_resident_layers(spec: str | Iterable[int] | None) -> frozenset[int]:
    """Parse a resident layer specification (e.g. ``'0,1,5'`` or ``(0, 1, 5)``)."""
    if spec is None:
        return frozenset(DEFAULT_RESIDENT_LAYERS)
    if isinstance(spec, str):
        text = spec.strip()
        if not text:
            return frozenset(DEFAULT_RESIDENT_LAYERS)
        if text.lower() == "none":
            return frozenset()
        out = []
        for tok in text.split(","):
            tok = tok.strip()
            if tok:
                out.append(int(tok))
        return frozenset(out)
    return frozenset(int(x) for x in spec)


def _extract_layer_id(key: str) -> int | None:
    if key.isdigit():
        return int(key)
    match = _LAYER_KEY_RE.search(key)
    return int(match.group(1)) if match is not None else None


def load_plan_1214_cold_sets(
    plan_path: Path | str,
    *,
    num_layers: int = 40,
    num_experts: int = 384,
) -> dict[int, frozenset[int]]:
    """Load per-layer cold (host-resident) expert ID sets from a Diffbot plan JSON."""
    raw = json.loads(Path(plan_path).read_text())
    if not isinstance(raw, dict):
        raise ValueError(f"{plan_path}: expected JSON object mapping layer keys to cold expert ID lists")
    result: dict[int, frozenset[int]] = {}
    for key, ids in raw.items():
        layer = _extract_layer_id(str(key))
        if layer is None or not 0 <= layer < num_layers:
            continue
        if not isinstance(ids, list):
            raise ValueError(f"{plan_path}: key {key!r} must map to a list of expert IDs")
        parsed = frozenset(int(e) for e in ids)
        if any(not 0 <= e < num_experts for e in parsed):
            raise ValueError(f"{plan_path}: key {key!r} contains out-of-range expert ID")
        result[layer] = parsed
    for layer in range(num_layers):
        result.setdefault(layer, frozenset())
    return result


def load_legacy_route_counts(
    order_dir: Path | str,
    *,
    num_layers: int = 40,
    num_experts: int = 384,
) -> dict[int, tuple[int, ...]]:
    """Load per-layer routing count vectors from ``expert-routes-rank0-layer{L}.json``."""
    root = Path(order_dir)
    result: dict[int, tuple[int, ...]] = {}
    for layer in range(num_layers):
        path = root / f"expert-routes-rank0-layer{layer}.json"
        if not path.is_file():
            raise FileNotFoundError(f"missing legacy route counts file: {path}")
        raw = json.loads(path.read_text())
        counts = raw.get("counts")
        if not isinstance(counts, list) or len(counts) != num_experts:
            raise ValueError(
                f"{path}: expected 'counts' list of length {num_experts}, got {type(counts).__name__}"
            )
        result[layer] = tuple(int(c) for c in counts)
    return result


def build_hybrid_layer_order(
    cold_ids: Iterable[int],
    legacy_counts: Sequence[int] | None,
    *,
    num_experts: int = 384,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Order one layer's experts: ``plan-1214`` definitely-hot IDs first, then cold IDs by legacy rank.

    Returns ``(bank_order, hot_map)`` where:
      - ``bank_order[slot] = router_id`` (permutation of ``0..num_experts-1``)
      - ``hot_map[router_id] = slot`` (inverse permutation)
    """
    cold_set = frozenset(int(e) for e in cold_ids)
    if any(not 0 <= e < num_experts for e in cold_set):
        raise ValueError(f"cold_ids contains out-of-range expert index for num_experts={num_experts}")
    if legacy_counts is not None and len(legacy_counts) != num_experts:
        raise ValueError(f"legacy_counts length {len(legacy_counts)} != num_experts {num_experts}")

    def _sort_key(expert_id: int) -> tuple[int, int]:
        cnt = int(legacy_counts[expert_id]) if legacy_counts is not None else 0
        return (-cnt, expert_id)

    definitely_hot = sorted((e for e in range(num_experts) if e not in cold_set), key=_sort_key)
    cold_ranked = sorted(cold_set, key=_sort_key)
    bank_order = tuple(definitely_hot) + tuple(cold_ranked)
    hot_map = [0] * num_experts
    for slot, router_id in enumerate(bank_order):
        hot_map[router_id] = slot
    return bank_order, tuple(hot_map)


def allocate_global_hot_budget(
    plan_cold_sets: Mapping[int, frozenset[int]],
    legacy_counts: Mapping[int, Sequence[int]] | None,
    *,
    resident_layers: Iterable[int] = DEFAULT_RESIDENT_LAYERS,
    target_hot: int = DEFAULT_TARGET_HOT,
    num_layers: int = 40,
    num_experts: int = 384,
    global_budget: bool = True,
) -> dict[int, int]:
    """Compute per-layer VRAM hot expert counts across ``0..num_layers-1``.

    Resident layers receive all ``num_experts`` slots. Parked layers receive:
      - uniform ``target_hot`` when ``global_budget=False``;
      - globally ranked per-layer counts summing to ``len(parked) * target_hot`` when
        ``global_budget=True``, prioritizing ``plan-1214`` definitely-hot experts first and
        then promoting the highest-share cold candidates using normalized legacy route shares.
    """
    if not 0 <= target_hot <= num_experts:
        raise ValueError(f"target_hot={target_hot} must be in [0, {num_experts}]")
    res_set = frozenset(int(L) for L in resident_layers if 0 <= int(L) < num_layers)
    parked = [L for L in range(num_layers) if L not in res_set]
    hot_counts: dict[int, int] = {L: num_experts for L in res_set}
    if not parked:
        return hot_counts

    if not global_budget or target_hot == 0 or target_hot == num_experts:
        for L in parked:
            hot_counts[L] = target_hot
        return hot_counts

    def _share(layer: int, expert_id: int) -> tuple[float, int, int, int]:
        if legacy_counts is not None and layer in legacy_counts:
            vec = legacy_counts[layer]
            total = sum(vec)
            cnt = int(vec[expert_id])
            share = cnt / total if total > 0 else 0.0
        else:
            cnt = 0
            share = 0.0
        return (-share, -cnt, layer, expert_id)

    budget = len(parked) * target_hot
    base = {L: num_experts - len(plan_cold_sets.get(L, frozenset())) for L in parked}
    base_total = sum(base.values())

    if base_total <= budget:
        for L in parked:
            hot_counts[L] = base[L]
        rem = budget - base_total
        if rem > 0:
            candidates = [
                (_share(L, e), L)
                for L in parked
                for e in plan_cold_sets.get(L, frozenset())
            ]
            candidates.sort(key=lambda item: item[0])
            for _, L in candidates[:rem]:
                hot_counts[L] += 1
    else:
        for L in parked:
            hot_counts[L] = 0
        candidates = [
            (_share(L, e), L)
            for L in parked
            for e in range(num_experts)
            if e not in plan_cold_sets.get(L, frozenset())
        ]
        candidates.sort(key=lambda item: item[0])
        for _, L in candidates[:budget]:
            hot_counts[L] += 1
    return hot_counts


@dataclass(frozen=True)
class HybridExpertPlan:
    """Complete per-layer residency, bank order, and router->slot map for parked EXL3."""

    resident_layers: frozenset[int]
    hot_counts: dict[int, int]
    bank_orders: dict[int, tuple[int, ...]]
    hot_maps: dict[int, tuple[int, ...]]
    plan_hot_counts: dict[int, int]
    target_hot: int
    global_budget: bool
    num_layers: int = 40
    num_experts: int = 384

    def is_resident(self, layer: int) -> bool:
        return layer in self.resident_layers or self.hot_counts.get(layer, self.num_experts) >= self.num_experts

    def hot_rows_for(self, layer: int) -> int:
        return self.hot_counts.get(layer, self.num_experts)

    def parked_layers(self) -> tuple[int, ...]:
        return tuple(L for L in range(self.num_layers) if not self.is_resident(L))

    def total_hot_experts(self) -> int:
        return sum(self.hot_counts[L] for L in range(self.num_layers))

    def total_cold_experts(self) -> int:
        return self.num_layers * self.num_experts - self.total_hot_experts()


def build_hybrid_expert_plan(
    *,
    plan_path: Path | str | None = None,
    legacy_order_dir: Path | str | None = None,
    resident_layers: str | Iterable[int] | None = None,
    target_hot: int = DEFAULT_TARGET_HOT,
    global_budget: bool = True,
    num_layers: int = 40,
    num_experts: int = 384,
) -> HybridExpertPlan:
    """Build a :class:`HybridExpertPlan` from ``plan-1214`` + legacy ``1017`` route ranks."""
    resolved_plan = (
        Path(plan_path)
        if plan_path is not None
        else Path(os.environ.get("FLARE_DS41_EXL3_PLAN_PATH", str(DEFAULT_PLAN_1214_PATH)))
    )
    resolved_order = (
        Path(legacy_order_dir)
        if legacy_order_dir is not None
        else Path(os.environ.get("FLARE_DS41_EXL3_ORDER_DIR", str(DEFAULT_LEGACY_ORDER_DIR)))
    )
    res_set = parse_resident_layers(resident_layers)

    if resolved_plan.is_file():
        plan_cold_sets = load_plan_1214_cold_sets(
            resolved_plan, num_layers=num_layers, num_experts=num_experts
        )
    else:
        plan_cold_sets = {L: frozenset() for L in range(num_layers)}

    legacy_counts: dict[int, tuple[int, ...]] | None = None
    if resolved_order.is_dir():
        legacy_counts = load_legacy_route_counts(
            resolved_order, num_layers=num_layers, num_experts=num_experts
        )

    hot_counts = allocate_global_hot_budget(
        plan_cold_sets,
        legacy_counts,
        resident_layers=res_set,
        target_hot=target_hot,
        num_layers=num_layers,
        num_experts=num_experts,
        global_budget=global_budget,
    )
    bank_orders: dict[int, tuple[int, ...]] = {}
    hot_maps: dict[int, tuple[int, ...]] = {}
    plan_hot_counts: dict[int, int] = {}
    for layer in range(num_layers):
        cold_ids = plan_cold_sets.get(layer, frozenset())
        plan_hot_counts[layer] = num_experts - len(cold_ids)
        if layer in res_set or hot_counts[layer] >= num_experts:
            identity = tuple(range(num_experts))
            bank_orders[layer] = identity
            hot_maps[layer] = identity
        else:
            order, hmap = build_hybrid_layer_order(
                cold_ids,
                None if legacy_counts is None else legacy_counts[layer],
                num_experts=num_experts,
            )
            bank_orders[layer] = order
            hot_maps[layer] = hmap

    return HybridExpertPlan(
        resident_layers=res_set,
        hot_counts=hot_counts,
        bank_orders=bank_orders,
        hot_maps=hot_maps,
        plan_hot_counts=plan_hot_counts,
        target_hot=int(target_hot),
        global_budget=bool(global_budget),
        num_layers=num_layers,
        num_experts=num_experts,
    )


def resolve_exl3_hot_experts(explicit: int | None) -> int | None:
    if explicit is not None:
        return int(explicit)
    for env_key in ("FLARE_DS41_EXL3_HOT_EXPERTS", "FLARE_DS41_HOT_EXPERTS"):
        raw = os.environ.get(env_key, "").strip()
        if raw:
            return int(raw)
    return None


def resolve_exl3_resident_layers(explicit: str | None) -> str | None:
    if explicit is not None:
        return explicit
    raw = os.environ.get("FLARE_DS41_EXL3_RESIDENT_LAYERS", "").strip()
    return raw or None


def resolve_exl3_global_hot_budget(explicit: bool) -> bool:
    for env_key in ("FLARE_DS41_EXL3_GLOBAL_HOT_BUDGET", "GLOBAL_HOT_BUDGET"):
        raw = os.environ.get(env_key, "").strip()
        if raw in ("0", "1"):
            return raw == "1"
    return bool(explicit)


def resolve_exl3_resident_backend(explicit: str) -> str:
    raw = os.environ.get("FLARE_DS41_EXL3_RESIDENT_BACKEND", "").strip().lower()
    return raw if raw in ("b12x_w4a16", "xmoe") else explicit


def resolve_exl3_prefill_mode(explicit: str) -> str:
    from .experts import normalize_prefill_mode

    raw = os.environ.get("FLARE_DS41_EXL3_PREFILL", "").strip()
    return normalize_prefill_mode(raw) if raw else normalize_prefill_mode(explicit)


def resolve_engram_tables_dir(explicit: str | Path | None) -> str | None:
    if explicit is not None:
        return str(explicit)
    raw = os.environ.get("FLARE_ENGRAM_TABLES_DIR", "").strip()
    return raw or None
