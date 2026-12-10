# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract tests for side-stream view-aliasing guards and TorchDynamo tracing."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch


def test_side_streams_view_aliasing_and_overlapping_launch_rejection(monkeypatch):
    """side_streams catches overlapping view aliases and rejects overlapping in-flight launches."""
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.fx.experimental.symbolic_shapes import ShapeEnv
    from hyperflare_recipes.components import side_streams

    x = torch.zeros((8, 4), dtype=torch.bfloat16)
    y = torch.zeros((8, 4), dtype=torch.bfloat16)
    anchor = torch.zeros((1,), dtype=torch.bfloat16)

    # Exact and sliced view aliasing against an output must fail.
    with pytest.raises(ValueError, match="alias|overlap|operand"):
        side_streams._check_disjoint(anchor, [x], [x[:4]])
    with pytest.raises(ValueError, match="alias|overlap|operand"):
        side_streams._check_disjoint(x[:4], [y], [x])
    with pytest.raises(ValueError, match="alias|overlap|operand"):
        side_streams._check_disjoint(anchor, [y], [x[:4], x[2:6]])
    with pytest.raises(ValueError, match="alias|overlap|operand"):
        side_streams._check_disjoint(anchor, [x.view(torch.uint8)], [x])

    # Disjoint slices of the same storage (e.g. ScratchArena sub-views) are permitted.
    side_streams._check_disjoint(anchor, [x[:4]], [x[4:]])
    # Aliasing between read-only anchor and read-only input is permitted.
    side_streams._check_disjoint(x[:4], [x], [y])

    # FakeTensorMode tracing must also catch view aliasing without emitting data_ptr warnings.
    with FakeTensorMode(shape_env=ShapeEnv()) as mode:
        fx = mode.from_tensor(x)
        fy = mode.from_tensor(y)
        fa = mode.from_tensor(anchor)
        with pytest.raises(ValueError, match="alias|overlap|operand"):
            side_streams._check_disjoint(fa, [fx], [fx[:4]])
        side_streams._check_disjoint(fa, [fx[:4]], [fx[4:]])
        side_streams._check_disjoint(fa, [fx], [fy])

    # Overlapping in-flight launch on the same task handle raises RuntimeError.
    class _FakeStream:
        def __init__(self, handle=0, device=None):
            self.cuda_stream = handle
            self.device = device

        def wait_stream(self, _other):
            pass

        def wait_event(self, _ev):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    class _FakeEvent:
        def record(self, _stream):
            pass

    monkeypatch.setattr(torch.cuda, "ExternalStream", lambda handle, device=None: _FakeStream(handle, device))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: _FakeStream(0, device))
    monkeypatch.setattr(torch.cuda, "stream", lambda s: s)
    monkeypatch.setattr(torch.cuda, "Event", _FakeEvent)

    handle = 999_991
    side_streams._TASKS[handle] = SimpleNamespace(purpose="test-overlap", run=lambda ins, outs: None)
    side_streams._EVENTS.pop(handle, None)
    try:
        launch_impl = side_streams._launch._init_fn
        join_impl = side_streams._join._init_fn
        launch_impl(anchor, [x], [y], handle, 1234)
        with pytest.raises(RuntimeError, match="still in flight"):
            launch_impl(anchor, [x], [y], handle, 1234)
        join_impl(anchor, [x], [y], handle)
        # After join, re-launching succeeds cleanly.
        launch_impl(anchor, [x], [y], handle, 1234)
        join_impl(anchor, [x], [y], handle)

        # TorchDynamo fullgraph compile must trace Task.launch/join/wait_on without hitting
        # UntypedStorage.data_ptr(), while still rejecting overlapping views via register_fake.
        task = side_streams.Task.__new__(side_streams.Task)
        task.run = lambda ins, outs: None
        task.purpose = "test-compile"
        task.low_priority = False
        task.high_priority = False
        task.stream_handle = 1234
        task.handle = handle

        def _compiled_disjoint(a, inp, out):
            task.launch(a, (inp,), (out,))
            task.join(a, (inp,), (out,))
            return out + 1

        compiled = torch.compile(_compiled_disjoint, fullgraph=True, dynamic=False, backend="aot_eager")
        assert compiled(anchor, x, y).shape == y.shape

        def _compiled_disjoint_slices(a, buf):
            task.launch(a, (buf[:4],), (buf[4:],))
            task.join(a, (buf[:4],), (buf[4:],))
            return buf[4:] + 1

        assert torch.compile(
            _compiled_disjoint_slices, fullgraph=True, dynamic=False, backend="aot_eager"
        )(anchor, x).shape == x[4:].shape

        def _compiled_overlap(a, buf):
            task.launch(a, (buf[:6],), (buf[2:8],))
            task.join(a, (buf[:6],), (buf[2:8],))
            return buf + 1

        with pytest.raises(Exception, match="alias|overlap|operand"):
            torch.compile(_compiled_overlap, fullgraph=True, dynamic=False, backend="aot_eager")(anchor, x)

        def _compiled_wait_on_overlap(buf):
            task.wait_on(0, buf[:6], (buf[2:8],))
            return buf + 1

        with pytest.raises(Exception, match="alias|overlap|operand"):
            torch.compile(_compiled_wait_on_overlap, fullgraph=True, dynamic=False, backend="aot_eager")(x)
    finally:
        side_streams._EVENTS.pop(handle, None)
        side_streams._TASKS.pop(handle, None)
