# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Shared catalog sizing and graph naming for packed multi-request terminal prefill."""

from __future__ import annotations

DEFAULT_PACKED_PREFILL_CANDIDATES: tuple[tuple[int, int, int], ...] = (
    (4, 128, 512),
    (8, 128, 1024),
    (16, 128, 1024),
    (16, 128, 2048),
)

SMALL_BATCH_PACKED_PREFILL_CANDIDATES: tuple[tuple[int, int, int], ...] = (
    (2, 128, 256),
)

# Max packed prefill tokens when row-sharded DMA handles larger chunks without needing an
# all-reduce capable DMA runtime (keeps shapes to (4, 128, 512), (8, 128, 1024), (16, 128, 1024)
# so PCIe oneshot stays at 1024 rows and pool0 grows by +0 MiB).
NON_AR_PACKED_PREFILL_MAX_TOKENS = 1024


def has_terminal_prefill_op() -> bool:
    """Return whether the installed Ignition protobuf schema declares `TERMINAL_PREFILL`."""
    from ignition.preparation import runtime_core_pb2 as _pb2

    return hasattr(_pb2, "TERMINAL_PREFILL")


def require_packed_prefill_support(enabled: bool) -> None:
    """Reject `--packed-prefill` when `runtime_core_pb2` lacks `TERMINAL_PREFILL`."""
    if enabled and not has_terminal_prefill_op():
        raise ValueError(
            "--packed-prefill requires an Ignition runtime_core_pb2 with TERMINAL_PREFILL support"
        )


def packed_prefill_shapes(
    *,
    enabled: bool,
    max_active: int,
    request_capacity: int,
    prefill_chunk_size: int,
    max_tokens: int | None = None,
    candidates: tuple[tuple[int, int, int], ...] = DEFAULT_PACKED_PREFILL_CANDIDATES,
    small_batch_candidates: tuple[tuple[int, int, int], ...] = SMALL_BATCH_PACKED_PREFILL_CANDIDATES,
) -> tuple[tuple[int, int, int], ...]:
    """Return `(batch, max_tokens_per_request, packed_token_capacity)` packed terminal-prefill shapes."""
    if not enabled or max_active < 2:
        return ()
    max_batch = min(max_active, request_capacity)
    token_limit = prefill_chunk_size if max_tokens is None else min(prefill_chunk_size, int(max_tokens))
    selected = small_batch_candidates if max_batch < 4 else candidates
    return tuple(
        (batch, width, packed)
        for batch, width, packed in selected
        if batch <= max_batch and packed <= token_limit
    )


def packed_prefill_max_tokens(shapes: tuple[tuple[int, int, int], ...]) -> int:
    """Largest packed token capacity across `shapes`, or 0 when empty."""
    return max((packed for _, _, packed in shapes), default=0)


def packed_prefill_max_batch(shapes: tuple[tuple[int, int, int], ...]) -> int:
    """Largest batch capacity across `shapes`, or 1 when empty."""
    return max((batch for batch, _, _ in shapes), default=1)


def packed_prefill_graph_name(batch: int, width: int, packed: int, *, suffix: str = "") -> str:
    """Canonical graph name for a packed multi-request `terminal_prefill` shape."""
    return f"packed-terminal-prefill-b{batch}-w{width}-p{packed}{suffix}"
