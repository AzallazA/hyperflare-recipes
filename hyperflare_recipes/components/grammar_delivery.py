# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Shared recipe helper for allocating and binding asynchronous grammar delivery."""

from __future__ import annotations

from ignition.components.grammar_delivery import GrammarDeliveryState


def attach_recipe_grammar_delivery(
    requests,
    config,
    completion,
    *,
    frame=None,
    timings=None,
    readiness_interval: int | None = None,
    min_packed_rows: int = 0,
) -> GrammarDeliveryState:
    """Allocate and bind ``GrammarDeliveryState`` sized to a recipe's graph catalog.

    Derives ``max_packed_rows`` from the recipe's speculative round shapes and
    request capacity, and ``commit_token_capacity`` from ``completion.token_capacity``
    so exported manifests never under-size packed grammar buffers.
    """
    max_rows = max(int(requests.capacity), int(min_packed_rows))
    round_shapes = getattr(config, "speculative_round_shapes", None)
    if round_shapes is None:
        round_shapes = getattr(config, "speculative_shapes", ())
    for shape in round_shapes or ():
        rows = int(shape[2]) if len(shape) >= 3 else int(shape[0]) * int(shape[1])
        if rows > max_rows:
            max_rows = rows
    return GrammarDeliveryState.attach(
        requests,
        max_packed_rows=max_rows,
        commit_token_capacity=int(completion.token_capacity),
        frame=frame,
        timings=timings,
        readiness_interval=readiness_interval,
    )
