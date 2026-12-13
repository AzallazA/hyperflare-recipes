# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for pure-GPU zero-ABI Triton HostRowGather and MemoryPlacementPolicy validation."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from hyperflare_recipes.components.host_embedding import (
    DEFAULT_HOST_EMBED_MAX_CTAS,
    DEFAULT_HOST_EMBED_OVERLAP_MAX_CTAS,
    HostRowGather,
    device_noise_row,
    half_gather_grid_size,
    sharded_gather_grid_size,
)
from hyperflare_recipes.recipes.deepseek41.tp3_policy import (
    EMBED_TOKENS_BYTES,
    MARKOV_EMBED_BYTES,
    VISION_ARENA_BYTES,
    VISION_TOWER_BYTES,
    DeepSeek41TP3Policy,
    MemoryPlacementPolicy,
)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("ids_dtype", [torch.int32, torch.int64])
def test_host_row_gather_call_and_run_into_cpu(dtype: torch.dtype, ids_dtype: torch.dtype):
    gen = torch.Generator().manual_seed(2026)
    vocab, hidden = 32, 16
    # Test padded row stride (stride(0) > width, stride(1) == 1) as well as contiguous rows.
    backing = torch.randn((vocab, hidden + 4), generator=gen, dtype=dtype)
    table = backing[:, :hidden]
    assert table.stride(1) == 1 and table.stride(0) == hidden + 4

    gather = HostRowGather(table, rows=8, max_ctas=64)
    assert gather.noise_row is None
    assert gather.max_ctas == 64

    # Include negative, in-range, boundary, and out-of-range (e.g. vision sentinel) token IDs.
    ids = torch.tensor([-5, 0, 3, 17, 31, 32, 129280, 9], dtype=ids_dtype)
    clamped = ids.long().clamp(0, vocab - 1)
    expected_full = table[clamped]

    # Full gather (num_rows=None) via __call__ and run_into.
    out_call = gather(ids)
    assert out_call.shape == (8, hidden)
    assert out_call.dtype == dtype
    assert out_call.is_contiguous()
    assert torch.equal(out_call, expected_full)

    dst = torch.full((8, hidden), -7.0, dtype=dtype)
    returned = gather.run_into(ids, None, dst)
    assert returned is dst
    assert torch.equal(dst, expected_full)

    # Partial live count: active rows match, inactive rows are strictly zeroed.
    for live_val, eff_live in ((-3, 0), (0, 0), (5, 5), (8, 8), (99, 8)):
        num_rows = torch.tensor([live_val], dtype=torch.int32)
        out_masked = gather(ids, num_rows)
        dst_masked = torch.full((8, hidden), 42.0, dtype=dtype)
        assert gather.run_into(ids, num_rows, dst_masked) is dst_masked

        expected = torch.zeros((8, hidden), dtype=dtype)
        if eff_live > 0:
            expected[:eff_live] = expected_full[:eff_live]
        assert torch.equal(out_masked, expected)
        assert torch.equal(dst_masked, expected)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_host_row_gather_noise_token_cpu(dtype: torch.dtype):
    gen = torch.Generator().manual_seed(77)
    vocab, hidden = 24, 12
    table = torch.randn((vocab, hidden), generator=gen, dtype=dtype)
    noise_token = 7

    noise_copy = device_noise_row(table, noise_token)
    assert noise_copy.shape == (1, hidden)
    assert noise_copy.dtype == dtype
    assert noise_copy.is_contiguous()
    assert torch.equal(noise_copy[0], table[noise_token])

    gather = HostRowGather(table, rows=6, noise_token=noise_token)
    assert gather.noise_row is not None
    assert gather.noise_row.shape == (1, hidden)
    saved_noise = gather.noise_row[0].clone()

    # Mutating table[noise_token] after init proves __call__ and run_into read noise_row, not table.
    table[noise_token].fill_(123.0)

    ids = torch.tensor([1, noise_token, 4, noise_token, 9, noise_token], dtype=torch.int32)
    live = torch.tensor([4], dtype=torch.int32)

    out_call = gather(ids, live)
    dst = torch.full((6, hidden), -1.0, dtype=dtype)
    assert gather.run_into(ids, live, dst) is dst

    for out in (out_call, dst):
        assert torch.equal(out[0], table[1])
        assert torch.equal(out[1], saved_noise)
        assert torch.equal(out[2], table[4])
        assert torch.equal(out[3], saved_noise)
        assert torch.count_nonzero(out[4:]) == 0


@pytest.mark.parametrize("streams", [1, 4])
@pytest.mark.parametrize("world", [1, 2, 3])
@pytest.mark.parametrize("live", [0, 1, 5, 11, 12, 17, 24, 99])
def test_host_row_gather_sharded_cpu(streams: int, world: int, live: int):
    token_capacity = 24
    half = token_capacity // 2
    shard_tokens = half // world
    vocab, hidden = 37, 16
    table = (torch.arange(vocab * hidden, dtype=torch.float32).reshape(vocab, hidden) * 0.25).to(torch.bfloat16)

    # Include negative, in-range, boundary, and out-of-range/vision sentinel token IDs.
    tokens = torch.tensor(
        [
            -5, 0, 1, 36, 37, 999999, 12, 3, -1, 18, 22, 35,
            7, 8, 9, 10, 40, 11, -100, 14, 15, 16, 17, 36,
        ],
        dtype=torch.int64,
    )
    live_t = torch.tensor([live], dtype=torch.int32)
    gather = HostRowGather(table, rows=token_capacity, max_ctas=128)

    for rank in range(world):
        offset_a = rank * shard_tokens
        offset_b = half + rank * shard_tokens
        off_a_t = torch.tensor([offset_a], dtype=torch.int32)
        off_b_t = torch.tensor([offset_b], dtype=torch.int32)

        out_a, out_b = gather.gather_sharded(tokens, live_t, off_a_t, off_b_t, shard_tokens, streams=streams)
        expected_shape = (shard_tokens, hidden) if streams == 1 else (shard_tokens, streams, hidden)
        assert out_a.shape == expected_shape
        assert out_b.shape == expected_shape
        assert out_a.dtype == table.dtype and out_b.dtype == table.dtype

        for base, got in ((offset_a, out_a), (offset_b, out_b)):
            expected_rows = []
            for local in range(shard_tokens):
                g = base + local
                if 0 <= g < min(max(live, 0), token_capacity):
                    tid = int(tokens[g].clamp(0, vocab - 1).item())
                    expected_rows.append(table[tid])
                else:
                    expected_rows.append(torch.zeros((hidden,), dtype=table.dtype))
            expected_2d = torch.stack(expected_rows, dim=0)
            if streams == 1:
                assert torch.equal(got, expected_2d)
            else:
                for s in range(streams):
                    assert torch.equal(got[:, s, :], expected_2d)

    # Verify num_rows=None gathers full capacity and negative offset rows zero-fill cleanly.
    out_a_full, out_b_full = gather.gather_sharded(
        tokens,
        None,
        torch.tensor([-2], dtype=torch.int32),
        torch.tensor([half], dtype=torch.int32),
        shard_tokens,
        streams=streams,
    )
    if streams == 1:
        assert torch.count_nonzero(out_a_full[: min(2, shard_tokens)]) == 0
        if shard_tokens > 2:
            assert torch.equal(out_a_full[2], table[tokens[0].clamp(0, vocab - 1)])
        assert torch.equal(out_b_full[0], table[tokens[half].clamp(0, vocab - 1)])
    else:
        assert torch.count_nonzero(out_a_full[: min(2, shard_tokens)]) == 0
        if shard_tokens > 2:
            assert torch.equal(out_a_full[2, 3, :], table[tokens[0].clamp(0, vocab - 1)])
        assert torch.equal(out_b_full[0, 3, :], table[tokens[half].clamp(0, vocab - 1)])


def test_sharded_gather_grid_size_bounds():
    assert DEFAULT_HOST_EMBED_MAX_CTAS == 128
    assert DEFAULT_HOST_EMBED_OVERLAP_MAX_CTAS == 48
    assert sharded_gather_grid_size(12, max_ctas=128) == 24
    assert sharded_gather_grid_size(64, max_ctas=128) == 128
    assert sharded_gather_grid_size(3072, max_ctas=DEFAULT_HOST_EMBED_MAX_CTAS) == DEFAULT_HOST_EMBED_MAX_CTAS
    assert sharded_gather_grid_size(3072, max_ctas=0) == 6144
    assert sharded_gather_grid_size(8, max_ctas=-1) == 16
    assert half_gather_grid_size(3072, max_ctas=256) == 256
    assert half_gather_grid_size(3072, max_ctas=48) == 48
    assert half_gather_grid_size(32, max_ctas=48) == 32
    assert half_gather_grid_size(3072, max_ctas=0) == 3072


@pytest.mark.parametrize("streams", [1, 4])
def test_host_row_gather_half_and_run_half_into_cpu(streams: int):
    token_capacity = 24
    half = token_capacity // 2
    shard_tokens = half // 3
    vocab, hidden = 37, 16
    table = (torch.arange(vocab * hidden, dtype=torch.float32).reshape(vocab, hidden) * 0.25).to(torch.bfloat16)
    tokens = torch.tensor(
        [
            -5, 0, 1, 36, 37, 999999, 12, 3, -1, 18, 22, 35,
            7, 8, 9, 10, 40, 11, -100, 14, 15, 16, 17, 36,
        ],
        dtype=torch.int64,
    )
    live_t = torch.tensor([17], dtype=torch.int32)
    off_a = torch.tensor([4], dtype=torch.int32)
    off_b = torch.tensor([16], dtype=torch.int32)

    gather = HostRowGather(table, rows=token_capacity, max_ctas=256, overlap_max_ctas=48)
    assert gather.max_ctas == 256
    assert gather.overlap_max_ctas == 48

    ref_a, ref_b = gather.gather_sharded(tokens, live_t, off_a, off_b, shard_tokens, streams=streams)
    got_a = gather.gather_half(tokens, live_t, off_a, shard_tokens, streams=streams)
    got_b = gather.gather_half(tokens, live_t, off_b, shard_tokens, streams=streams)
    assert torch.equal(got_a, ref_a)
    assert torch.equal(got_b, ref_b)

    out_b = torch.full_like(ref_b, -3.0)
    ret = gather.run_half_into(tokens, live_t, off_b, out_b, streams=streams)
    assert ret is out_b
    assert torch.equal(out_b, ref_b)


@pytest.mark.parametrize("streams", [1, 4])
def test_host_row_gather_split_half_disjoint_buffers_cpu(streams: int):
    """Verify split-half Half-A (gather_half) and Half-B (run_half_into) match gather_sharded with disjoint outputs."""
    token_capacity = 24
    half = token_capacity // 2
    shard_tokens = half // 3
    vocab, hidden = 37, 16
    table = (torch.arange(vocab * hidden, dtype=torch.float32).reshape(vocab, hidden) * 0.25).to(torch.bfloat16)
    tokens = torch.tensor(
        [
            -5, 0, 1, 36, 37, 999999, 12, 3, -1, 18, 22, 35,
            7, 8, 9, 10, 40, 11, -100, 14, 15, 16, 17, 36,
        ],
        dtype=torch.int64,
    )
    off_a = torch.tensor([-1], dtype=torch.int32)
    off_b = torch.tensor([half + shard_tokens], dtype=torch.int32)
    gather = HostRowGather(table, rows=token_capacity, max_ctas=256, overlap_max_ctas=64)
    assert gather.overlap_max_ctas == 64

    ref_a, ref_b = gather.gather_sharded(tokens, None, off_a, off_b, shard_tokens, streams=streams)
    out_a = gather.gather_half(tokens, None, off_a, shard_tokens, streams=streams, max_ctas=128)
    out_b = torch.full_like(ref_b, -5.0)
    ret = gather.run_half_into(tokens, None, off_b, out_b, streams=streams, max_ctas=32)

    assert ret is out_b
    assert out_a.data_ptr() != out_b.data_ptr()
    assert torch.equal(out_a, ref_a)
    assert torch.equal(out_b, ref_b)
    if streams == 1:
        assert torch.count_nonzero(out_a[0]) == 0
    else:
        assert torch.count_nonzero(out_a[0, :, :]) == 0


def test_host_row_gather_validation_errors():
    table = torch.zeros((16, 8), dtype=torch.bfloat16)

    # Bad table geometry / strides.
    with pytest.raises(ValueError, match="table_rows"):
        HostRowGather(torch.zeros((8,), dtype=torch.bfloat16), rows=2)
    with pytest.raises(ValueError, match="table_rows"):
        HostRowGather(torch.zeros((2, 4, 8), dtype=torch.bfloat16), rows=2)
    with pytest.raises(ValueError, match="table_rows"):
        HostRowGather(table.t(), rows=2)

    # Unsupported table dtypes.
    with pytest.raises(TypeError, match="BF16 or FP32"):
        HostRowGather(torch.zeros((16, 8), dtype=torch.float16), rows=2)
    with pytest.raises(TypeError, match="BF16 or FP32"):
        HostRowGather(torch.zeros((16, 8), dtype=torch.int32), rows=2)

    # Invalid row capacity.
    with pytest.raises(ValueError, match="row capacity"):
        HostRowGather(table, rows=0)
    with pytest.raises(ValueError, match="row capacity"):
        HostRowGather(table, rows=-4)
    with pytest.raises(ValueError, match="row capacity"):
        HostRowGather(table, rows=True)

    # Invalid noise_token bounds.
    with pytest.raises(ValueError, match="noise token"):
        HostRowGather(table, rows=4, noise_token=-1)
    with pytest.raises(ValueError, match="noise token"):
        HostRowGather(table, rows=4, noise_token=16)

    gather = HostRowGather(table, rows=4)
    good_ids = torch.zeros((4,), dtype=torch.int32)
    good_out = torch.empty((4, 8), dtype=torch.bfloat16)
    off = torch.tensor([0], dtype=torch.int32)

    # Invalid ids in __call__, run_into, gather_sharded, gather_half, and run_half_into.
    good_half_out = torch.empty((2, 8), dtype=torch.bfloat16)
    for bad_ids in (
        torch.zeros((2, 2), dtype=torch.int32),
        torch.zeros((3,), dtype=torch.int32),
        torch.zeros((4,), dtype=torch.float32),
    ):
        with pytest.raises(ValueError, match="flat Int32/Int64 ids"):
            gather(bad_ids)
        with pytest.raises(ValueError, match="flat Int32/Int64 ids"):
            gather.run_into(bad_ids, None, good_out)
        with pytest.raises(ValueError, match="flat Int32/Int64 ids"):
            gather.gather_sharded(bad_ids, None, off, off, shard_tokens=2, streams=1)
        with pytest.raises(ValueError, match="flat Int32/Int64 ids"):
            gather.gather_half(bad_ids, None, off, shard_tokens=2, streams=1)
        with pytest.raises(ValueError, match="flat Int32/Int64 ids"):
            gather.run_half_into(bad_ids, None, off, good_half_out, streams=1)

    # Invalid output buffer in run_into and run_half_into.
    with pytest.raises(ValueError, match="contiguous"):
        gather.run_into(good_ids, None, torch.empty((3, 8), dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="contiguous"):
        gather.run_into(good_ids, None, torch.empty((4, 8), dtype=torch.float32))
    with pytest.raises(ValueError, match="contiguous"):
        gather.run_into(good_ids, None, torch.empty((4, 16), dtype=torch.bfloat16)[:, :8])
    with pytest.raises(ValueError, match="contiguous"):
        gather.run_half_into(good_ids, None, off, torch.empty((2, 8), dtype=torch.float32), streams=1)
    with pytest.raises(ValueError, match="contiguous"):
        gather.run_half_into(good_ids, None, off, torch.empty((2, 16), dtype=torch.bfloat16)[:, :8], streams=1)
    with pytest.raises(ValueError, match="contiguous"):
        gather.run_half_into(good_ids, None, off, torch.empty((2, 8), dtype=torch.bfloat16), streams=4)

    # Invalid streams in gather_sharded, gather_half, and run_half_into.
    for bad_streams in (0, 2, 8):
        with pytest.raises(ValueError, match="streams"):
            gather.gather_sharded(good_ids, None, off, off, shard_tokens=2, streams=bad_streams)
        with pytest.raises(ValueError, match="streams"):
            gather.gather_half(good_ids, None, off, shard_tokens=2, streams=bad_streams)
        with pytest.raises(ValueError, match="streams"):
            gather.run_half_into(good_ids, None, off, good_half_out, streams=bad_streams)


def test_memory_placement_policy_host_embed_validation_and_tp3_defaults():
    default = MemoryPlacementPolicy()
    assert default.embed_host is False
    assert default.embed_rows is False
    assert default.host_embed_max_ctas == DEFAULT_HOST_EMBED_MAX_CTAS
    assert default.shard_host_embed is False
    assert default.vision_stage_copy == "kernel"
    assert default.host_offload_bytes == 0

    # Validation invariants.
    with pytest.raises(ValueError, match="embed_rows requires embed_host=True"):
        MemoryPlacementPolicy(embed_rows=True)
    with pytest.raises(ValueError, match="shard_host_embed requires embed_rows=True"):
        MemoryPlacementPolicy(embed_host=True, shard_host_embed=True)
    with pytest.raises(ValueError, match="host_embed_max_ctas must be positive"):
        MemoryPlacementPolicy(host_embed_max_ctas=0)
    with pytest.raises(ValueError, match="host_embed_max_ctas must be positive"):
        MemoryPlacementPolicy(host_embed_max_ctas=-8)
    with pytest.raises(ValueError, match="vision_stage_copy"):
        MemoryPlacementPolicy(vision_stage_copy="invalid")

    # Valid combinations.
    valid = MemoryPlacementPolicy(
        embed_host=True,
        embed_rows=True,
        host_embed_max_ctas=64,
        shard_host_embed=True,
    )
    assert valid.host_offload_bytes == EMBED_TOKENS_BYTES

    # TP=3 resident resolution enables zero-ABI pure-GPU Triton HostRowGather and kernel vision staging.
    pol_rs = DeepSeek41TP3Policy.resolve(
        world_size=3,
        prefill_chunk_size=18432,
        row_shard_prefill=True,
        row_shard_attention=True,
        packed_prefill=True,
        vocabulary_parallel_sampling=True,
    )
    assert pol_rs.memory.embed_host is True
    assert pol_rs.memory.embed_rows is True
    assert pol_rs.memory.host_embed_max_ctas == DEFAULT_HOST_EMBED_MAX_CTAS
    assert pol_rs.memory.shard_host_embed is True
    assert pol_rs.memory.vision_stage_copy == "kernel"
    assert pol_rs.decode.overlap_host_embed is True
    assert pol_rs.memory.host_offload_bytes == (
        EMBED_TOKENS_BYTES + MARKOV_EMBED_BYTES + VISION_TOWER_BYTES + VISION_ARENA_BYTES
    )

    # Without row_shard_prefill, shard_host_embed turns off while embed_host/embed_rows remain enabled.
    pol_no_rs = DeepSeek41TP3Policy.resolve(
        world_size=3,
        prefill_chunk_size=4096,
        row_shard_prefill=False,
        row_shard_attention=False,
    )
    assert pol_no_rs.memory.embed_host is True
    assert pol_no_rs.memory.embed_rows is True
    assert pol_no_rs.memory.shard_host_embed is False
    assert pol_no_rs.memory.vision_stage_copy == "kernel"

    # embed_host participates in target weight layout fingerprinting and non-legacy detection.
    legacy = DeepSeek41TP3Policy.resolve(world_size=4, prefill_chunk_size=16384)
    assert legacy.has_non_legacy_target_weight_layout() is False
    with_embed = replace(legacy, memory=replace(legacy.memory, embed_host=True, embed_rows=True))
    assert with_embed.has_non_legacy_target_weight_layout() is True
    assert with_embed.target_weight_layout_fingerprint() != legacy.target_weight_layout_fingerprint()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("hidden", [48, 5120])
@pytest.mark.parametrize("streams", [1, 4])
def test_host_row_gather_triton_cuda_parity(hidden: int, streams: int):
    """Verify all three Triton kernels (__call__/run_into, gather_sharded, gather_half/run_half_into) on CUDA."""
    device = torch.device("cuda")
    vocab = 37
    token_capacity = 24
    half = token_capacity // 2
    shard_tokens = half // 3
    gen = torch.Generator(device="cpu").manual_seed(17 + hidden + streams)
    table_cpu = torch.randn((vocab, hidden), dtype=torch.float32, generator=gen).to(torch.bfloat16)
    table_gpu = table_cpu.to(device)
    tokens_cpu = torch.tensor(
        [
            -5, 0, 1, 36, 37, 999999, 12, 3, -1, 18, 22, 35,
            7, 8, 9, 10, 40, 11, -100, 14, 15, 16, 17, 36,
        ],
        dtype=torch.int64,
    )
    tokens_gpu = tokens_cpu.to(device)
    live_cpu = torch.tensor([17], dtype=torch.int32)
    live_gpu = live_cpu.to(device)
    off_a_cpu = torch.tensor([4], dtype=torch.int32)
    off_b_cpu = torch.tensor([16], dtype=torch.int32)
    off_a_gpu = off_a_cpu.to(device)
    off_b_gpu = off_b_cpu.to(device)

    ref_gather = HostRowGather(table_cpu, rows=token_capacity, noise_token=12, max_ctas=128, overlap_max_ctas=48)
    gpu_gather = HostRowGather(table_gpu, rows=token_capacity, noise_token=12, max_ctas=128, overlap_max_ctas=48)

    # 1. _gather_host_rows via __call__ and run_into (including noise_token and inactive row zero-fill).
    ref_full = ref_gather(tokens_cpu, live_cpu)
    got_full = gpu_gather(tokens_gpu, live_gpu)
    assert torch.equal(got_full.cpu(), ref_full)

    out_full = torch.full((token_capacity, hidden), -7.0, dtype=torch.bfloat16, device=device)
    assert gpu_gather.run_into(tokens_gpu, live_gpu, out_full) is out_full
    assert torch.equal(out_full.cpu(), ref_full)

    # 2. _gather_host_rows_sharded (exercises WIDTH == 5 * BLOCK unrolled path at hidden=5120).
    ref_a, ref_b = ref_gather.gather_sharded(tokens_cpu, live_cpu, off_a_cpu, off_b_cpu, shard_tokens, streams=streams)
    got_a, got_b = gpu_gather.gather_sharded(tokens_gpu, live_gpu, off_a_gpu, off_b_gpu, shard_tokens, streams=streams)
    assert torch.equal(got_a.cpu(), ref_a)
    assert torch.equal(got_b.cpu(), ref_b)

    # 3. _gather_host_rows_half via gather_half and run_half_into (also exercises WIDTH == 5 * BLOCK at hidden=5120).
    half_a = gpu_gather.gather_half(tokens_gpu, live_gpu, off_a_gpu, shard_tokens, streams=streams)
    assert torch.equal(half_a.cpu(), ref_a)
    half_b = torch.full_like(got_b, -5.0)
    assert gpu_gather.run_half_into(tokens_gpu, live_gpu, off_b_gpu, half_b, streams=streams) is half_b
    assert torch.equal(half_b.cpu(), ref_b)
