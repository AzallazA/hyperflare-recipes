# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Split-bank parked EXL3 routed experts, hybrid 1214 ranking, and INT4_FP16_BLOCK32 Engram."""

from .engram_int4 import ENCODING_NAME, ENCODING_VALUE, decode_rows, encode_rows, lookup
from .engram_lookup import PreparedEngramLookupInt4, lookup_int4
from .experts import (
    POINTER_ORDER,
    PREFILL_MODES,
    Exl3Experts,
    PreparedExl3Experts,
    do_i8_scale_floats,
    do_job_capacity,
    load_exl3_parked_experts,
    normalize_prefill_mode,
    prefill_mode,
    transient_scratch,
)
from .ranking import (
    DEFAULT_LEGACY_ORDER_DIR,
    DEFAULT_PLAN_1214_PATH,
    DEFAULT_RESIDENT_LAYERS,
    DEFAULT_TARGET_HOT,
    HybridExpertPlan,
    allocate_global_hot_budget,
    build_hybrid_expert_plan,
    build_hybrid_layer_order,
    load_legacy_route_counts,
    load_plan_1214_cold_sets,
    parse_resident_layers,
)

__all__ = [
    "DEFAULT_LEGACY_ORDER_DIR",
    "DEFAULT_PLAN_1214_PATH",
    "DEFAULT_RESIDENT_LAYERS",
    "DEFAULT_TARGET_HOT",
    "ENCODING_NAME",
    "ENCODING_VALUE",
    "Exl3Experts",
    "HybridExpertPlan",
    "POINTER_ORDER",
    "PREFILL_MODES",
    "PreparedEngramLookupInt4",
    "PreparedExl3Experts",
    "allocate_global_hot_budget",
    "build_hybrid_expert_plan",
    "build_hybrid_layer_order",
    "decode_rows",
    "do_i8_scale_floats",
    "do_job_capacity",
    "encode_rows",
    "load_exl3_parked_experts",
    "load_legacy_route_counts",
    "load_plan_1214_cold_sets",
    "lookup",
    "lookup_int4",
    "normalize_prefill_mode",
    "parse_resident_layers",
    "prefill_mode",
    "transient_scratch",
]
