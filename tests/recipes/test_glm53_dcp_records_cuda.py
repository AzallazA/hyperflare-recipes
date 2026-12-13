# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Gathering latent records over a network, window by window, reproduces the slab CUDA IPC pulls on one host."""

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


@pytest.mark.parametrize("world", [2, 4])
@pytest.mark.parametrize("end", [1, 5, 37, 1000, 2048])
def test_windowed_records_match_the_ipc_pull(world, end):
    from hyperflare_recipes.recipes.glm53.dcp import (ContextShards, pack_records, pull_context, scatter_records,
                                            window_counts)

    torch.manual_seed(end + world)
    pages, columns, window = 6, 4, 192
    positions = columns * 256 * world
    table = torch.tensor([3, 0, 5, 1], dtype=torch.int32, device="cuda")
    caches = [torch.randint(-2**31, 2**31 - 1, (pages * 256, 132), dtype=torch.int32, device="cuda")
              for _ in range(world)]
    final = torch.tensor([end], dtype=torch.int64, device="cuda")
    expected = torch.zeros(positions, 132, dtype=torch.int32, device="cuda")
    addresses = torch.tensor([cache.data_ptr() for cache in caches], dtype=torch.int64, device="cuda")
    pull_context(addresses, table, final, expected, ContextShards.on(0, world, "cuda"))
    slab = torch.zeros_like(expected)
    total = 0
    for first in range(0, columns * 256, window):
        counts = window_counts(final, world, first, window)
        total += int(counts.sum())
        # Each rank packs its own row; the gather then delivers each row's counted bytes to every rank.
        gathered = torch.full((world, window * 528), 255, dtype=torch.uint8, device="cuda")
        for rank in range(world):
            records = torch.full((world, window * 528), 255, dtype=torch.uint8, device="cuda")
            pack_records(caches[rank], table, final, records, ContextShards.on(rank, world, "cuda"), first)
            gathered[rank, :int(counts[rank])] = records[rank, :int(counts[rank])]
        scatter_records(gathered.view(torch.bfloat16), final, slab, ContextShards.on(1, world, "cuda"), first)
    assert total == end * 528
    assert torch.equal(slab[:end], expected[:end])
    assert not slab[end:].any()


@pytest.mark.parametrize("world", [2, 4])
@pytest.mark.parametrize("end", [-5, 0, 1, 5, 64, 256, 257, 1000, 2048, 4113])
def test_fused_counts_and_hybrid_threshold_match_ipc_pull(world, end):
    from hyperflare_recipes.recipes.glm53.dcp import (ContextShards, pack_records, pull_context, scatter_records,
                                            window_counts)

    torch.manual_seed(abs(end) + world + 17)
    # 4 columns * 256 = 1024 local records per rank, not divisible by window=192, so the final window is partial.
    pages, columns, window, threshold = 6, 4, 192, 256
    positions = columns * 256 * world
    clamped = max(0, min(end, positions))
    table = torch.tensor([3, 0, 5, 1], dtype=torch.int32, device="cuda")
    caches = [torch.randint(-2**31, 2**31 - 1, (pages * 256, 132), dtype=torch.int32, device="cuda")
              for _ in range(world)]
    final = torch.tensor([end], dtype=torch.int64, device="cuda")
    clamped_tensor = torch.tensor([clamped], dtype=torch.int64, device="cuda")
    expected = torch.zeros(positions, 132, dtype=torch.int32, device="cuda")
    addresses = torch.tensor([cache.data_ptr() for cache in caches], dtype=torch.int64, device="cuda")
    pull_context(addresses, table, final, expected, ContextShards.on(0, world, "cuda"))

    slab = torch.zeros_like(expected)
    pull_context(addresses, table, final, slab, ContextShards.on(0, world, "cuda"), max_end=threshold)
    total = 0
    for first in range(0, columns * 256, window):
        gathered = torch.full((world, window * 528), 255, dtype=torch.uint8, device="cuda")
        ref_counts = (torch.zeros(world, dtype=torch.int64, device="cuda")
                      if clamped <= threshold else window_counts(clamped_tensor, world, first, window))
        for rank in range(world):
            records = torch.full((world, window * 528), 255, dtype=torch.uint8, device="cuda")
            counts = torch.full((world,), 999999, dtype=torch.int64, device="cuda")
            pack_records(caches[rank], table, final, records, ContextShards.on(rank, world, "cuda"),
                         first, counts=counts, min_end=threshold, rows=positions)
            assert torch.equal(counts, ref_counts)
            written = int(counts[rank])
            # Packing must leave record padding beyond counts[rank] and all other rows untouched.
            assert (records[rank, written:] == 255).all()
            for peer in range(world):
                if peer != rank:
                    assert (records[peer] == 255).all()
            gathered[rank, :written] = records[rank, :written]
        total += int(ref_counts.sum())
        scatter_records(gathered.view(torch.bfloat16), final, slab, ContextShards.on(1, world, "cuda"),
                        first, min_end=threshold)
    assert total == (0 if clamped <= threshold else clamped * 528)
    assert torch.equal(slab[:clamped], expected[:clamped])
    assert not slab[clamped:].any()


@pytest.mark.parametrize("world", [2, 4])
def test_clamp_before_cutoff_takes_pull_when_rows_equals_threshold(world):
    from hyperflare_recipes.recipes.glm53.dcp import ContextShards, pack_records, pull_context, scatter_records

    torch.manual_seed(99 + world)
    pages, columns, window = 6, 4, 192
    positions = columns * 256 * world
    threshold = positions
    table = torch.tensor([3, 0, 5, 1], dtype=torch.int32, device="cuda")
    caches = [torch.randint(-2**31, 2**31 - 1, (pages * 256, 132), dtype=torch.int32, device="cuda")
              for _ in range(world)]
    oversized = torch.tensor([positions + 17], dtype=torch.int64, device="cuda")
    expected = torch.zeros(positions, 132, dtype=torch.int32, device="cuda")
    addresses = torch.tensor([cache.data_ptr() for cache in caches], dtype=torch.int64, device="cuda")
    pull_context(addresses, table, oversized, expected, ContextShards.on(0, world, "cuda"))

    slab = torch.zeros_like(expected)
    pull_context(addresses, table, oversized, slab, ContextShards.on(0, world, "cuda"), max_end=threshold)
    assert torch.equal(slab, expected)

    for first in range(0, columns * 256, window):
        records = torch.full((world, window * 528), 255, dtype=torch.uint8, device="cuda")
        counts = torch.full((world,), 999999, dtype=torch.int64, device="cuda")
        pack_records(caches[0], table, oversized, records, ContextShards.on(0, world, "cuda"),
                     first, counts=counts, min_end=threshold, rows=positions)
        assert not counts.any()
        assert (records == 255).all()
        scatter_records(records.view(torch.bfloat16), oversized, slab, ContextShards.on(0, world, "cuda"),
                        first, min_end=threshold)
    assert torch.equal(slab, expected)
