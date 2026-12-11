# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Dedicated non-blocking side-stream cache for captured-graph auxiliary work.

Streams are created with ``cuStreamCreate`` (non-blocking), one per device and purpose, never from PyTorch's
round-robin pool (it can alias a later capture stream; same reason as ``ScratchArena.auxiliary_stream``).
"""

import torch

_STREAMS = {}  # (device index, purpose, low_priority, high_priority) -> torch.cuda.ExternalStream


def side_stream(device, purpose, *, low_priority: bool = False, high_priority: bool = False):
    """Return the dedicated side stream of ``purpose`` on ``device`` (created on first use)."""
    if low_priority and high_priority:
        raise ValueError("side_stream cannot set both low_priority and high_priority")
    device = torch.device(device)
    index = device.index if device.index is not None else torch.cuda.current_device()
    key = (index, purpose, bool(low_priority), bool(high_priority))
    stream = _STREAMS.get(key)
    if stream is None:
        from cuda.bindings import driver as cuda

        with torch.cuda.device(index):
            handle = None
            if (
                (low_priority or high_priority)
                and hasattr(cuda, "cuCtxGetStreamPriorityRange")
                and hasattr(cuda, "cuStreamCreateWithPriority")
            ):
                try:
                    p_status, least_prio, greatest_prio = cuda.cuCtxGetStreamPriorityRange()
                    if p_status == cuda.CUresult.CUDA_SUCCESS:
                        target_prio = int(greatest_prio) if high_priority else int(least_prio)
                        c_status, c_handle = cuda.cuStreamCreateWithPriority(
                            cuda.CUstream_flags.CU_STREAM_NON_BLOCKING, target_prio
                        )
                        if c_status == cuda.CUresult.CUDA_SUCCESS:
                            handle = c_handle
                except Exception:
                    handle = None
            if handle is None:
                status, handle = cuda.cuStreamCreate(cuda.CUstream_flags.CU_STREAM_NON_BLOCKING)
                if status != cuda.CUresult.CUDA_SUCCESS:
                    raise RuntimeError(f"cannot create the {purpose} side stream: {status}")
            stream = torch.cuda.ExternalStream(int(handle), device=torch.device("cuda", index))
        _STREAMS[key] = stream
    return stream


def streams_on(device, purposes=None):
    """Return registered side streams created on ``device`` (optionally filtered by ``purposes``)."""
    device = torch.device(device)
    index = device.index if device.index is not None else torch.cuda.current_device()
    allowed = None if purposes is None else frozenset(purposes)
    return tuple(
        stream
        for (dev_idx, purpose, _, _), stream in _STREAMS.items()
        if dev_idx == index and (allowed is None or purpose in allowed)
    )
