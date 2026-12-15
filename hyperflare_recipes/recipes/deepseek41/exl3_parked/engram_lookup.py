# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""INT4_FP16_BLOCK32 (wire encoding 16) Engram lookup kernel for DeepSeek V4.1 Flash.

Supports both full 24-head staging (TP=1) and compact per-rank head staging (e.g. 12 heads
at TP=2, 8 heads at TP=3):
  - ``weights`` uint8 ``[tokens * heads, 128]`` (nibble pairs, even column low nibble, q + 8)
  - ``scales``  uint8 ``[tokens * heads, 16]``  (8 little-endian FP16 scales, 1 per 32 cols)
  - ``hashes``  int64 ``[tokens, heads]``       (-1 = absent)
  - ``out``     bf16  ``[tokens, heads * 256]`` ((nibble - 8) * scale in FP32 -> BF16)
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from ignition.components.readiness import PreparedReadinessWait, wait_for_readiness

WIDTH, ROW_BYTES, SCALE_BYTES = 256, 128, 16


@triton.jit
def _lookup_int4(
    weight,
    scales,
    hashes,
    num_tokens,
    out,
    T: tl.constexpr,
    HEADS: tl.constexpr,
):
    t, head = tl.program_id(0), tl.program_id(1)
    col = tl.arange(0, 256)
    nt = tl.load(num_tokens)
    live = (t < nt) & (nt >= 0) & (nt <= T)
    staged = t.to(tl.int64) * HEADS + head
    row = tl.load(hashes + staged, live, -1).to(tl.int64)
    local = live & (row >= 0)
    byte = tl.load(weight + staged * 128 + (col // 2).to(tl.int64), local, 0x88).to(tl.int32)
    nib = tl.where(col % 2 == 0, byte & 0xF, (byte >> 4) & 0xF)
    lo = tl.load(scales + staged * 16 + (col // 32).to(tl.int64) * 2, local, 0).to(tl.int32)
    hi = tl.load(scales + staged * 16 + (col // 32).to(tl.int64) * 2 + 1, local, 0).to(tl.int32)
    scale = (lo | (hi << 8)).to(tl.int16).to(tl.float16, bitcast=True).to(tl.float32)
    result = ((nib - 8).to(tl.float32) * scale).to(tl.bfloat16)
    tl.store(out + staged * 256 + col.to(tl.int64), tl.where(local, result, 0))


def lookup_int4(weight: torch.Tensor, scales: torch.Tensor, hashes: torch.Tensor, count: torch.Tensor, out: torch.Tensor) -> None:
    """Expand staged INT4_FP16_BLOCK32 rows into ``out`` (BF16 ``[tokens, heads * 256]``)."""
    if hashes.ndim != 2:
        raise ValueError(f"int4 Engram lookup needs 2D [tokens, heads] hashes, got {tuple(hashes.shape)}")
    tokens, heads = int(hashes.shape[0]), int(hashes.shape[1])
    if (
        weight.shape[-1] != ROW_BYTES
        or scales.shape[-1] != SCALE_BYTES
        or out.shape[-1] != heads * WIDTH
    ):
        raise ValueError(
            f"int4 Engram lookup needs [rows, {ROW_BYTES}] weights, [rows, {SCALE_BYTES}] scales "
            f"and [tokens, {heads * WIDTH}] output; got {tuple(weight.shape)}, {tuple(scales.shape)}, {tuple(out.shape)}"
        )
    if tokens == 0:
        return
    if weight.device.type == "cuda":
        _lookup_int4[(tokens, heads, 1)](weight, scales, hashes, count, out, T=tokens, HEADS=heads, num_warps=4)
        return
    # CPU reference fallback for unit tests (exact same math as _lookup_int4 and engram_int4.decode_rows).
    nt = int(count.reshape(-1)[0].item())
    out.zero_()
    live_tokens = max(0, min(tokens, nt))
    if live_tokens <= 0:
        return
    w_sub = weight[: live_tokens * heads].reshape(live_tokens, heads, ROW_BYTES).to(torch.int32)
    s_sub = scales[: live_tokens * heads].reshape(live_tokens, heads, 8, 2).to(torch.int32)
    sc_i16 = (s_sub[..., 0] | (s_sub[..., 1] << 8)).to(torch.int16)
    sc_f32 = sc_i16.view(torch.float16).to(torch.float32).repeat_interleave(32, dim=-1)
    q = torch.empty((live_tokens, heads, WIDTH), dtype=torch.float32)
    q[..., 0::2] = (w_sub & 0xF).to(torch.float32) - 8.0
    q[..., 1::2] = ((w_sub >> 4) & 0xF).to(torch.float32) - 8.0
    vals = (q * sc_f32).to(torch.bfloat16)
    valid = (hashes[:live_tokens] >= 0).unsqueeze(-1)
    out[:live_tokens].copy_(torch.where(valid, vals, torch.zeros_like(vals)).reshape(live_tokens, heads * WIDTH))


@torch.library.custom_op("flare::staged_engram_int4", mutates_args=("out", "timings", "barrier_output"))
def staged_engram_int4(
    source: torch.Tensor,
    weight: torch.Tensor,
    scales: torch.Tensor,
    hashes: torch.Tensor,
    count: torch.Tensor,
    out: torch.Tensor,
    timings: torch.Tensor,
    frame: torch.Tensor,
    barrier_input: torch.Tensor,
    barrier_output: torch.Tensor,
    interval: int,
    barrier: int,
    event: int,
) -> None:
    wait_for_readiness(source, event, timings, frame, interval, barrier_input, barrier_output, barrier)
    lookup_int4(weight, scales, hashes, count, out)


@staged_engram_int4.register_fake
def _staged_engram_int4_fake(
    source,
    weight,
    scales,
    hashes,
    count,
    out,
    timings,
    frame,
    barrier_input,
    barrier_output,
    interval,
    barrier,
    event,
):
    pass


class PreparedEngramLookupInt4:
    """Drop-in for ``PreparedEngramLookup`` when tables use ``INT4_FP16_BLOCK32`` (encoding 16)."""

    plan = None

    def __init__(
        self,
        inputs,
        output,
        count,
        *,
        layer,
        token_map,
        geometry,
        session,
        name,
        barrier=None,
        world_size=None,
        runtime=None,
        coordinator=None,
    ):
        del token_map, world_size
        tokens = int(output.shape[0])
        if inputs.hashes.ndim != 2 or inputs.hashes.shape[0] < tokens:
            raise ValueError(
                f"int4 Engram lookup requires [>= {tokens}, heads] hashes, got shape {tuple(inputs.hashes.shape)}"
            )
        heads = int(inputs.hashes.shape[1])
        if output.ndim != 2 or output.shape[1] != heads * WIDTH or output.dtype != torch.bfloat16:
            raise ValueError(
                f"int4 Engram lookup output must be [tokens, {heads * WIDTH}] bfloat16, got {tuple(output.shape)} {output.dtype}"
            )
        if inputs.weights.shape[-1] != ROW_BYTES or inputs.scales.shape[-1] != SCALE_BYTES:
            raise ValueError(
                f"int4 Engram lookup requires width-128 weights and width-16 scales, "
                f"got {tuple(inputs.weights.shape)} and {tuple(inputs.scales.shape)}"
            )
        self.weights = inputs.weights[: tokens * heads]
        self.scales = inputs.scales[: tokens * heads]
        self.hashes = inputs.hashes[:tokens]
        self.count = count
        self.output = output
        self.handle = inputs.ready.cuda_event
        self.table_rows = geometry.num_embeddings[geometry.layer_ids.index(layer)]
        if barrier is not None or (runtime is None and coordinator is None):
            self.wait = PreparedReadinessWait(inputs.timings, inputs.interval, barrier=barrier)
        else:
            self.wait = PreparedReadinessWait(
                inputs.timings,
                inputs.interval,
                runtime=runtime,
                session=session,
                coordinator=coordinator,
                name=name + ".readiness",
            )

    def functional(self, *, session):
        self.output_layout = tuple(self.output.shape), self.output.dtype
        self.count = self.output = None
        self.wait.functional(session=session)
        return self

    def __call__(self, source, count=None):
        output = self.output
        if output is None:
            shape, dtype = self.output_layout
            output = torch.empty(shape, dtype=dtype, device=source.device)
        barrier_input, barrier_output = self.wait.operands(source)
        staged_engram_int4(
            source,
            self.weights,
            self.scales,
            self.hashes,
            self.count if count is None else count,
            output,
            self.wait.timings.timestamps,
            self.wait.timings.frame,
            barrier_input,
            barrier_output,
            self.wait.interval,
            self.wait.handle,
            self.handle,
        )
        return output
