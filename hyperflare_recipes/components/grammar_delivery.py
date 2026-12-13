# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Shared recipe helper for allocating and binding asynchronous grammar delivery."""

from __future__ import annotations

from ignition.components.grammar_delivery import GrammarDeliveryState


def resolve_grammar_delivery(requests, grammar_delivery=None, *, enabled: bool = True):
    """Resolve tri-state grammar delivery binding (``False`` opts out, ``None`` inherits ``requests``)."""
    if not enabled or grammar_delivery is False:
        return None
    if grammar_delivery is None:
        return getattr(requests, "grammar_delivery", None)
    return grammar_delivery


def recipe_max_packed_rows(capacity: int, config, *, min_packed_rows: int = 0) -> int:
    """Derive the maximum packed verification row count across a recipe's shape catalogs."""
    max_rows = max(int(capacity), int(min_packed_rows))
    round_shapes = getattr(config, "speculative_round_shapes", None)
    if round_shapes is not None:
        for shape in round_shapes:
            rows = int(shape[2]) if len(shape) >= 3 else int(shape[0]) * int(shape[1])
            if rows > max_rows:
                max_rows = rows
    else:
        for shape in getattr(config, "speculative_shapes", None) or ():
            rows = int(shape[2]) if len(shape) >= 3 else int(shape[0]) * int(shape[1])
            if rows > max_rows:
                max_rows = rows
    for attr in (
        "packed_speculative_shapes",
        "packed_speculative_depth_shapes",
        "packed_speculative_round_shapes",
    ):
        if attr == "packed_speculative_depth_shapes" and not getattr(config, "packed_speculative_depths", True):
            continue
        for shape in getattr(config, attr, None) or ():
            rows = int(shape[-1])
            if rows > max_rows:
                max_rows = rows
    return max_rows


def grammar_delivery_enabled(*, shard=None, sharded_vocabulary: bool = False) -> bool:
    """Return whether this rank attaches asynchronous grammar delivery."""
    if shard is not None and shard.world_size > 1:
        return shard.rank == 0 and not sharded_vocabulary
    return True


def grammar_delivery_readiness_enabled(
    *,
    shard=None,
    sharded_vocabulary: bool = False,
    has_engram: bool = False,
) -> bool:
    """Return whether this rank reserves a readiness timing interval for grammar delivery.

    Multi-rank Engram cores share one ``readiness_timestamps`` buffer schema across
    ranks while validating each rank's interval count against its active delivery
    intervals, so only single-rank Engram cores reserve an extra interval for
    asynchronous grammar delivery.
    """
    if not grammar_delivery_enabled(shard=shard, sharded_vocabulary=sharded_vocabulary):
        return False
    return not (has_engram and shard is not None and shard.world_size > 1)


def attach_recipe_grammar_delivery(
    requests,
    config,
    completion,
    *,
    frame=None,
    timings=None,
    readiness_interval: int | None = None,
    min_packed_rows: int = 0,
    shard=None,
    sharded_vocabulary: bool = False,
) -> GrammarDeliveryState | None:
    """Allocate and bind ``GrammarDeliveryState`` sized to a recipe's graph catalog.

    Derives ``max_packed_rows`` from the recipe's speculative round and packed shape
    catalogs plus request capacity, and ``commit_token_capacity`` from
    ``completion.token_capacity`` so exported manifests never under-size packed
    grammar buffers. On multi-rank topologies (``shard.world_size > 1``), Helios
    runs one rank-0 grammar controller for replicated sampling and rejects peer-rank
    or multi-rank sharded-vocabulary ``Execution.grammar_delivery`` declarations, so
    peer ranks and multi-rank sharded-vocabulary configurations return ``None``.
    """
    if not grammar_delivery_enabled(shard=shard, sharded_vocabulary=sharded_vocabulary):
        return None
    max_rows = recipe_max_packed_rows(requests.capacity, config, min_packed_rows=min_packed_rows)
    return GrammarDeliveryState.attach(
        requests,
        max_packed_rows=max_rows,
        commit_token_capacity=int(completion.token_capacity),
        frame=frame,
        timings=timings,
        readiness_interval=readiness_interval,
    )
