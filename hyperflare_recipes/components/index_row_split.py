# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Long-context prefill graph variant helpers for DeepSeek-V4.1 Flash.

With ``index_row_split_min_context`` set on :class:`PrefillSchedulePolicy`,
listed prefill capacities emit a ``<base>-split-ctx<tokens>`` long-context
variant graph (selected by Helios ``catalog::select_context_variant`` when
``chunk_start >= min_context``). Because the base graph of capacity ``C``
only executes chunks with ``chunk_start <= min_context - 1``, its final token
attends to at most ``min_context + C - 1`` KV positions (:func:`base_max_kv_len`),
allowing the base graph to bound ``DSAIndexerCapabilities.max_kv_len`` (e.g.,
``258048 + 18432 - 1 = 276479 < 276480``) while the deep-context variant runs
unbounded.
"""

from __future__ import annotations

# Suffix marking a long-context prefill variant (kept in lockstep with Helios catalog.rs).
CONTEXT_VARIANT_MARK: str = "-split-ctx"


def context_variant_name(base: str, min_context: int) -> str:
    """Return ``<base>-split-ctx<min_context>`` for a long-context prefill graph variant."""
    if CONTEXT_VARIANT_MARK in base or min_context <= 0:
        raise ValueError(f"no context variant of {base!r} at {min_context}")
    return f"{base}{CONTEXT_VARIANT_MARK}{min_context}"


def _prefill_policy(policy):
    """Extract the ``PrefillSchedulePolicy`` from either a full policy or prefill sub-policy."""
    if policy is None:
        return None
    return getattr(policy, "prefill", policy)


def base_max_kv_len(min_context: int, capacity: int) -> int:
    """Return the inclusive max KV length reached by a base prefill graph of ``capacity`` tokens.

    Helios ``catalog::select_context_variant`` dispatches ``<base>-split-ctx<min_context>``
    whenever ``chunk_start >= min_context``. Consequently, the base graph executes only
    chunks with ``chunk_start <= min_context - 1``, whose final token attends to at most
    ``(min_context - 1) + capacity`` KV positions.
    """
    min_ctx = int(min_context)
    cap = int(capacity)
    if min_ctx <= 0 or cap <= 0:
        raise ValueError(f"min_context and capacity must be positive, got ({min_ctx}, {cap})")
    return min_ctx + cap - 1


def split_variants(
    policy,
    *,
    mode: str,
    capacity: int,
    scoring,
    world: int,
    graph: str = "prefill",
) -> tuple[bool | None, ...]:
    """Return the variant flags built for a prefill capacity.

    - ``(None,)``: one graph (no min-context split, unlisted/scored/decode/terminal graph).
    - ``(False, True)``: base graph plus its ``-split-ctx<min_context>`` deep-context variant.
    """
    pref = _prefill_policy(policy)
    if pref is None:
        return (None,)
    split_caps = getattr(pref, "index_row_split", None)
    listed = (
        mode == "prefill"
        and graph == "prefill"
        and scoring is None
        and bool(split_caps)
        and capacity in split_caps
        and world >= 2
    )
    min_ctx = getattr(pref, "index_row_split_min_context", None)
    if listed and min_ctx is not None:
        return (False, True)
    return (None,)
