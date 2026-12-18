# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for DeepSeek V4.1 grouped-superpage DCP geometry and block expansion."""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.recipes.deepseek41.dcp import (
    DCP_BLOCK_SIZE,
    DCP_BLOCK_TOPK,
    DCP_GATHER_INDEXED_PAGE_SIZE,
    DCP_GROUP_BLOCKS,
    DCP_TOPK,
    GROUP_TOKENS,
    LOCAL_PAGE_TOKENS,
    align_dcp_context,
    dcp_tile_rows,
    filter_expand_dcp_blocks,
    filter_expand_dcp_blocks_tensor,
    global_to_local_dcp_index,
    group_records_for_ratio,
    local_page_records_for_ratio,
    local_to_global_dcp_index,
    local_to_global_dcp_index_tensor,
    page_tokens_for_dcp,
    tokens_per_record_for_dcp,
)


def _filter_expand_dcp_blocks_prefix_sum_ref(
    global_block_indices: torch.Tensor,
    rank: int | torch.Tensor,
    world_size: int,
    group_blocks: int = DCP_GROUP_BLOCKS,
    *,
    block_size: int = DCP_BLOCK_SIZE,
    local_lengths: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact scalar prefix-sum reference oracle for block filtering and compaction."""
    w = int(world_size)
    gb = int(group_blocks)
    bs = int(block_size)
    rows, num_blocks = int(global_block_indices.shape[0]), int(global_block_indices.shape[1])
    width = num_blocks * bs
    device = global_block_indices.device
    out = torch.full((rows, width), -1, dtype=torch.int32, device=device)
    counts = torch.zeros((rows,), dtype=torch.int32, device=device)
    if rows == 0 or num_blocks == 0:
        return out, counts
    r_val = int(rank.item()) if isinstance(rank, torch.Tensor) else int(rank)
    gbi = global_block_indices.to(torch.int64)
    for row in range(rows):
        local_len = int(local_lengths[row].item()) if local_lengths is not None else None
        row_count = 0
        for b_idx in range(num_blocks):
            b_val = int(gbi[row, b_idx].item())
            if b_val < 0:
                continue
            global_group = b_val // gb
            if (global_group % w) != r_val:
                continue
            local_block = (global_group // w) * gb + (b_val - global_group * gb)
            base_rec = local_block * bs
            if local_len is not None:
                n_valid = max(0, min(bs, local_len - base_rec))
            else:
                n_valid = bs
            for j in range(n_valid):
                out[row, row_count + j] = base_rec + j
            row_count += n_valid
        counts[row] = row_count
    return out, counts


# ---------------------------------------------------------------------------
# 1. Constants, Geometry & Sizing
# ---------------------------------------------------------------------------


def test_dcp_geometry_constants_and_sizing():
    assert LOCAL_PAGE_TOKENS == 128
    assert GROUP_TOKENS == 16
    assert DCP_TOPK == 512
    assert DCP_BLOCK_TOPK == 2048
    assert DCP_BLOCK_SIZE == 8
    assert DCP_GROUP_BLOCKS == 2
    assert DCP_GATHER_INDEXED_PAGE_SIZE == 64

    assert page_tokens_for_dcp(1) == 128
    assert page_tokens_for_dcp(2) == 256
    assert page_tokens_for_dcp(3) == 384
    assert page_tokens_for_dcp(4) == 512
    assert align_dcp_context(1000, 384) == 768
    assert dcp_tile_rows(48, 32) == 24
    assert group_records_for_ratio(1) == 16
    assert group_records_for_ratio(2) == 8
    assert local_page_records_for_ratio(1) == 128
    assert local_page_records_for_ratio(2) == 64

    assert tokens_per_record_for_dcp(1, 1) == 1
    assert tokens_per_record_for_dcp(2, 1) == 2
    assert tokens_per_record_for_dcp(1, 3) == 3
    assert tokens_per_record_for_dcp(2, 3) == 6

    with pytest.raises(ValueError):
        page_tokens_for_dcp(0)
    with pytest.raises(ValueError):
        group_records_for_ratio(4)


def test_local_global_and_filter_expand_tensor_helpers_match_reference():
    torch.manual_seed(42)
    for group_rec in (8, 16):
        local_idx = torch.randint(-2, 400, (5, 32), dtype=torch.int32)
        for r in range(3):
            got = local_to_global_dcp_index_tensor(
                local_idx, torch.tensor([r], dtype=torch.int64), 3, group_rec
            )
            ref = local_to_global_dcp_index(local_idx, rank=r, world_size=3, group_records=group_rec)
            assert torch.equal(got, ref)
            # Round-trip valid entries back via global_to_local_dcp_index.
            valid = local_idx >= 0
            rt = global_to_local_dcp_index(got, rank=r, world_size=3, group_records=group_rec)
            assert torch.equal(rt[valid], local_idx[valid])

    global_blocks = torch.randint(-1, 150, (4, 64), dtype=torch.int32)
    local_lengths = torch.tensor([90, 120, 40, 200], dtype=torch.int32)
    for r in range(3):
        got_cands, got_counts = filter_expand_dcp_blocks_tensor(
            global_blocks,
            torch.tensor([r], dtype=torch.int64),
            3,
            group_blocks=DCP_GROUP_BLOCKS,
            block_size=DCP_BLOCK_SIZE,
            local_lengths=local_lengths,
        )
        ref_cands, ref_counts = filter_expand_dcp_blocks(
            global_blocks,
            rank=r,
            world_size=3,
            group_blocks=DCP_GROUP_BLOCKS,
            block_size=DCP_BLOCK_SIZE,
            local_lengths=local_lengths,
        )
        assert torch.equal(got_cands, ref_cands)
        assert torch.equal(got_counts, ref_counts)


def test_dcp_recon_geometry_helpers():
    from hyperflare_recipes.recipes.deepseek41.dcp import (
        dcp_global_record_counts,
        dcp_recon_index_pages,
        dcp_recon_latent_pages,
        dcp_recon_r1_max_superpages,
    )

    assert dcp_recon_latent_pages(2730, ratio=2, world_size=3) == 8190
    assert dcp_recon_latent_pages(683, ratio=1, world_size=3) == 4098
    assert dcp_recon_index_pages(2730, world_size=3) == 8190
    assert dcp_recon_r1_max_superpages(2) == 1024
    assert dcp_recon_r1_max_superpages(3) == 683
    assert dcp_recon_r1_max_superpages(4) == 512

    # world_size must be passed explicitly (no implicit DCP=3 default).
    with pytest.raises(TypeError):
        dcp_recon_latent_pages(2730, ratio=2)
    with pytest.raises(TypeError):
        dcp_recon_index_pages(2730)
    with pytest.raises(ValueError, match="DCP degree"):
        dcp_recon_latent_pages(10, ratio=2, world_size=5)
    with pytest.raises(ValueError, match="non-negative"):
        dcp_recon_index_pages(-1, world_size=3)

    pos = torch.tensor([-1, 0, 1, 2, 3, 383, 384], dtype=torch.int32)
    assert torch.equal(dcp_global_record_counts(pos, 2), torch.tensor([0, 0, 1, 1, 2, 192, 192], dtype=torch.int32))
    assert torch.equal(dcp_global_record_counts(pos, 1), torch.tensor([0, 1, 2, 3, 4, 384, 385], dtype=torch.int32))


def test_filter_expand_dcp_blocks_tensor_cpu_matches_reference_and_prefix_sum():
    """Verify CPU pure-PyTorch filter_expand_dcp_blocks_tensor matches local reference and scalar oracle."""
    torch.manual_seed(777)
    rows, num_blocks, world = 7, 300, 3
    gbi = torch.randint(-6, 150, (rows, num_blocks), dtype=torch.int32)
    gbi[0, :] = -1  # all invalid
    gbi[1, :40] = torch.arange(40, dtype=torch.int32)  # dense ascending
    gbi[2, :20] = torch.tensor(
        [0, 0, 1, 2, 2, -1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, -1, 13, 14, 15], dtype=torch.int32
    )  # ties/dups
    local_lens = torch.tensor([0, 37, 13, 1, 10000, 8 * 15 + 5, 8 * 2], dtype=torch.int32)

    for r in range(world):
        rank_t = torch.tensor([r], dtype=torch.int64)
        rank_3d = torch.tensor([[[r]]], dtype=torch.int64)
        for ll in (None, local_lens):
            out_ref, cnt_ref = filter_expand_dcp_blocks(
                gbi, r, world, DCP_GROUP_BLOCKS, block_size=DCP_BLOCK_SIZE, local_lengths=ll, compact=True
            )
            out_t, cnt_t = filter_expand_dcp_blocks_tensor(
                gbi, rank_t, world, DCP_GROUP_BLOCKS, block_size=DCP_BLOCK_SIZE, local_lengths=ll
            )
            out_3d, cnt_3d = filter_expand_dcp_blocks_tensor(
                gbi, rank_3d, world, DCP_GROUP_BLOCKS, block_size=DCP_BLOCK_SIZE, local_lengths=ll
            )
            out_ps, cnt_ps = _filter_expand_dcp_blocks_prefix_sum_ref(
                gbi, rank_t, world, DCP_GROUP_BLOCKS, block_size=DCP_BLOCK_SIZE, local_lengths=ll
            )
            assert torch.equal(out_t, out_ref)
            assert torch.equal(cnt_t, cnt_ref)
            assert torch.equal(out_3d, out_ref)
            assert torch.equal(cnt_3d, cnt_ref)
            assert torch.equal(out_ps, out_ref)
            assert torch.equal(cnt_ps, cnt_ref)


def test_b12x_dcp_index_helpers_parity():
    """Verify recipe-local helpers match b12x.attention.dsa_indexer directly when exported."""
    try:
        from b12x.attention.dsa_indexer import (
            filter_expand_dcp_blocks as b12x_filter_expand_dcp_blocks,
            global_to_local_dcp_index as b12x_global_to_local_dcp_index,
            local_to_global_dcp_index as b12x_local_to_global_dcp_index,
        )
    except ImportError:
        pytest.skip("b12x.attention.dsa_indexer does not export DCP index helpers")

    torch.manual_seed(123)
    local_idx = torch.randint(-2, 300, (4, 32), dtype=torch.int32)
    gbi = torch.randint(-4, 120, (4, 64), dtype=torch.int32)
    local_lens = torch.tensor([0, 37, 85, 500], dtype=torch.int32)
    for world in (2, 3, 4):
        for r in range(world):
            g_local = local_to_global_dcp_index(local_idx, r, world, 8)
            g_b12x = b12x_local_to_global_dcp_index(local_idx, r, world, 8)
            assert torch.equal(g_local, g_b12x)
            assert torch.equal(
                global_to_local_dcp_index(g_local, r, world, 8),
                b12x_global_to_local_dcp_index(g_local, r, world, 8),
            )
            out_l, cnt_l = filter_expand_dcp_blocks(
                gbi, r, world, DCP_GROUP_BLOCKS, block_size=DCP_BLOCK_SIZE, local_lengths=local_lens, compact=True
            )
            out_b, cnt_b = b12x_filter_expand_dcp_blocks(
                gbi, r, world, DCP_GROUP_BLOCKS, block_size=DCP_BLOCK_SIZE, local_lengths=local_lens, compact=True
            )
            assert torch.equal(out_l, out_b)
            assert torch.equal(cnt_l, cnt_b)


def test_dcp_shards_subgroup_requires_explicit_global_rank():
    """Verify sub-group DCP (1 < world < tp_world) requires explicit global_rank."""
    from hyperflare_recipes.recipes.deepseek41.dcp import DCPShards

    with pytest.raises(ValueError, match="requires explicit global_rank"):
        DCPShards.on(0, 2, "cpu", tp_world=4)
    with pytest.raises(ValueError, match="requires explicit global_rank"):
        DCPShards.on(1, 2, "cpu", tp_world=4)
    with pytest.raises(ValueError, match="requires explicit global_rank"):
        DCPShards.on(0, 2, "cuda", tp_world=4)

    sh = DCPShards.on(0, 2, "cpu", global_rank=2, tp_world=4)
    assert sh.rank == 0
    assert sh.world == 2
    assert sh.group_ranks is not None
    assert sh.group_ranks.tolist() == [2, 3]

    # Full-world DCP (world == tp_world) and DCP=1 do not require explicit global_rank.
    sh_full = DCPShards.on(1, 2, "cpu", tp_world=2)
    assert sh_full.group_ranks is None
    sh_single = DCPShards.on(0, 1, "cpu", tp_world=4)
    assert sh_single.group_ranks is None


def test_dcp_shards_subgroup_and_geometry_validation(monkeypatch):
    """Verify DCPShards.on subgroup slicing, validation before CUDA allocation, and input guards."""
    from hyperflare_recipes.recipes.deepseek41 import dcp as dcp_mod
    from hyperflare_recipes.recipes.deepseek41.dcp import (
        DCPShards,
        dcp_local_record_counts,
        dcp_recon_r1_max_superpages,
    )

    for g_rank in range(4):
        sh = DCPShards.on(g_rank % 2, 2, torch.device("cpu"), global_rank=g_rank, tp_world=4)
        assert sh.rank == g_rank % 2
        assert sh.world == 2
        assert sh.page_tokens == 256
        expected_grp = [0, 1] if g_rank < 2 else [2, 3]
        assert sh.group_ranks.tolist() == expected_grp

    # Invalid subgroup/rank/world combinations must fail loudly before any device allocation.
    with pytest.raises(ValueError, match="rank == global_rank % world"):
        DCPShards.on(0, 2, "cpu", global_rank=3, tp_world=4)
    with pytest.raises(ValueError, match="0 <= global_rank < 4"):
        DCPShards.on(1, 2, "cpu", global_rank=7, tp_world=4)
    with pytest.raises(ValueError, match="0 <= global_rank < 4"):
        DCPShards.on(1, 2, "cpu", global_rank=-1, tp_world=4)
    with pytest.raises(ValueError, match="tp_world >= world and tp_world % world == 0"):
        DCPShards.on(0, 2, "cpu", global_rank=2, tp_world=3)
    with pytest.raises(ValueError, match="tp_world >= world and tp_world % world == 0"):
        DCPShards.on(0, 2, "cpu", global_rank=0, tp_world=1)
    with pytest.raises(ValueError, match="0 <= global_rank < 2"):
        DCPShards.on(0, 2, "cpu", global_rank=2)
    # Invalid (rank, world) on CUDA must raise ValueError before touching torch.tensor / persistent_copy.
    with pytest.raises(ValueError, match="0 <= rank < world"):
        DCPShards.on(2, 2, "cuda")
    with pytest.raises(ValueError, match="world in"):
        DCPShards.on(0, 5, "cuda")

    # Negative global_lengths clamp cleanly to 0 local records.
    neg = torch.tensor([-5, -1, 0, 8, 16], dtype=torch.int32)
    got_neg = dcp_local_record_counts(neg, 0, 3, 8)
    assert got_neg.tolist() == [0, 0, 0, 8, 8]
    assert dcp_local_record_counts(neg, 0, 1, 8).tolist() == [0, 0, 0, 8, 16]

    # Unsupported degree raises ValueError instead of silently falling back.
    with pytest.raises(ValueError, match="unsupported DCP degree"):
        dcp_recon_r1_max_superpages(5)

    # Validation guards in filter_expand_dcp_blocks_tensor.
    with pytest.raises(ValueError, match="2D int32/int64"):
        filter_expand_dcp_blocks_tensor(torch.zeros((4,), dtype=torch.int32), 0, 3)
    with pytest.raises(ValueError, match="local_lengths"):
        filter_expand_dcp_blocks_tensor(
            torch.zeros((4, 8), dtype=torch.int32),
            0,
            3,
            local_lengths=torch.zeros((2,), dtype=torch.int32),
        )
    with pytest.raises(ValueError, match="rank tensor must be 1-element int32/int64"):
        filter_expand_dcp_blocks_tensor(
            torch.zeros((4, 8), dtype=torch.int32),
            torch.zeros((2,), dtype=torch.int64),
            3,
        )
    with pytest.raises(ValueError, match="rank tensor must be 1-element int32/int64"):
        filter_expand_dcp_blocks_tensor(
            torch.zeros((4, 8), dtype=torch.int32),
            torch.zeros((1,), dtype=torch.float32),
            3,
        )

    # Reject Python int rank and CPU rank tensor during CUDA graph capture on both Triton and non-Triton paths.
    class _FakeCudaGbi:
        ndim = 2
        dtype = torch.int32
        shape = (4, 8)
        device = SimpleNamespace(type="cuda")

        def contiguous(self):
            return self

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    for kernel_stub, gb, bs in ((object(), 2, 8), (None, 2, 8), (object(), 1, 16)):
        monkeypatch.setattr(dcp_mod, "_dcp_filter_expand_compact_kernel", kernel_stub)
        with pytest.raises(RuntimeError, match="device rank tensor"):
            filter_expand_dcp_blocks_tensor(_FakeCudaGbi(), 0, 3, group_blocks=gb, block_size=bs)
        with pytest.raises(RuntimeError, match="device rank tensor"):
            filter_expand_dcp_blocks_tensor(
                _FakeCudaGbi(), torch.tensor([0], dtype=torch.int64), 3, group_blocks=gb, block_size=bs
            )


def test_filter_expand_dcp_blocks_tensor_compiling_skips_stream_capture_check(monkeypatch):
    """Verify AOT/Dynamo compilation short-circuits is_current_stream_capturing() while still requiring a device rank tensor."""
    from torch._subclasses.fake_tensor import FakeTensorMode

    from hyperflare_recipes.recipes.deepseek41 import dcp as dcp_mod

    def _forbid_stream_capture_check():
        raise AssertionError("torch.cuda.is_current_stream_capturing() must not be called while compiling")

    # 1. Compiling path: torch.compiler.is_compiling() == True must short-circuit
    #    torch.cuda.is_current_stream_capturing(), reject Python int / CPU rank tensors,
    #    and accept a matching CUDA device rank tensor across both Triton and PyTorch paths.
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", _forbid_stream_capture_check)

    expected_err = (
        r"filter_expand_dcp_blocks_tensor requires a device rank tensor "
        r"during CUDA graph capture or AOT compilation"
    )
    real_kernel = dcp_mod._dcp_filter_expand_compact_kernel
    with FakeTensorMode():
        gbi_cuda = torch.zeros((4, 8), dtype=torch.int32, device="cuda:0")
        rank_cuda = torch.zeros((1,), dtype=torch.int64, device="cuda:0")
        rank_cpu = torch.zeros((1,), dtype=torch.int64, device="cpu")

        for kernel_impl, gb, bs in ((real_kernel, 2, 8), (None, 2, 8)):
            with monkeypatch.context() as m:
                m.setattr(dcp_mod, "_dcp_filter_expand_compact_kernel", kernel_impl)
                with pytest.raises(RuntimeError, match=expected_err):
                    filter_expand_dcp_blocks_tensor(gbi_cuda, 0, 3, group_blocks=gb, block_size=bs)
                with pytest.raises(RuntimeError, match=expected_err):
                    filter_expand_dcp_blocks_tensor(gbi_cuda, rank_cpu, 3, group_blocks=gb, block_size=bs)

                out, counts = filter_expand_dcp_blocks_tensor(
                    gbi_cuda, rank_cuda, 3, group_blocks=gb, block_size=bs
                )
                assert tuple(out.shape) == (4, 8 * bs)
                assert tuple(counts.shape) == (4,)
                assert out.dtype == torch.int32
                assert counts.dtype == torch.int32
                assert out.device == gbi_cuda.device
                assert counts.device == gbi_cuda.device

    # 2. Non-compiling path: torch.compiler.is_compiling() == False must still query
    #    torch.cuda.is_current_stream_capturing().
    capture_checks = 0
    capturing = True

    def _spy_stream_capturing():
        nonlocal capture_checks
        capture_checks += 1
        return capturing

    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", _spy_stream_capturing)

    with FakeTensorMode():
        gbi_cuda = torch.zeros((4, 8), dtype=torch.int32, device="cuda:0")
        rank_cuda = torch.zeros((1,), dtype=torch.int64, device="cuda:0")

        with pytest.raises(RuntimeError, match=expected_err):
            filter_expand_dcp_blocks_tensor(gbi_cuda, 0, 3, block_size=8)
        assert capture_checks == 1

        out, counts = filter_expand_dcp_blocks_tensor(gbi_cuda, rank_cuda, 3, block_size=8)
        assert capture_checks == 2
        assert tuple(out.shape) == (4, 64)
        assert tuple(counts.shape) == (4,)

        capturing = False
        out_eager, counts_eager = filter_expand_dcp_blocks_tensor(gbi_cuda, 0, 3, block_size=8)
        assert capture_checks == 3
        assert tuple(out_eager.shape) == (4, 64)
        assert tuple(counts_eager.shape) == (4,)


def test_filter_expand_dcp_blocks_tensor_make_fx_fake_tracing(monkeypatch):
    """Verify real make_fx(..., tracing_mode='fake') traces fake CUDA tensors on CPU CI without
    monkeypatching is_compiling, and rejects Python-int or CPU rank (including num_blocks == 0)."""
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.fx.experimental.proxy_tensor import make_fx

    from hyperflare_recipes.recipes.deepseek41 import dcp as dcp_mod

    def _forbid_stream_capture_check():
        raise AssertionError(
            "torch.cuda.is_current_stream_capturing() must not be called under make_fx proxy mode"
        )

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", _forbid_stream_capture_check)

    expected_err = (
        r"filter_expand_dcp_blocks_tensor requires a device rank tensor "
        r"during CUDA graph capture or AOT compilation"
    )
    real_kernel = dcp_mod._dcp_filter_expand_compact_kernel
    with FakeTensorMode():
        gbi_cuda = torch.zeros((4, 8), dtype=torch.int32, device="cuda:0")
        gbi_zero_blocks = torch.zeros((4, 0), dtype=torch.int32, device="cuda:0")
        gbi_zero_rows = torch.zeros((0, 8), dtype=torch.int32, device="cuda:0")
        rank_cuda = torch.zeros((1,), dtype=torch.int64, device="cuda:0")
        rank_cpu = torch.zeros((1,), dtype=torch.int64, device="cpu")

    # Valid fake CUDA (gbi, rank) traces cleanly on CPU CI for both Triton and PyTorch fallback
    # paths, and for empty shapes (num_blocks == 0, rows == 0).
    for kernel_impl in (real_kernel, None):
        with monkeypatch.context() as m:
            m.setattr(dcp_mod, "_dcp_filter_expand_compact_kernel", kernel_impl)
            gm = make_fx(lambda g, r: filter_expand_dcp_blocks_tensor(g, r, 3, block_size=8), tracing_mode="fake")(
                gbi_cuda, rank_cuda
            )
            assert len(gm.graph.nodes) > 0

    for empty_gbi in (gbi_zero_blocks, gbi_zero_rows):
        gm_empty = make_fx(
            lambda g, r: filter_expand_dcp_blocks_tensor(g, r, 3, block_size=8),
            tracing_mode="fake",
        )(empty_gbi, rank_cuda)
        assert len(gm_empty.graph.nodes) > 0

    # Python-int and CPU rank tensors must fail closed during make_fx fake tracing,
    # including when num_blocks == 0 or rows == 0.
    for gbi_case in (gbi_cuda, gbi_zero_blocks, gbi_zero_rows):
        for kernel_impl in (real_kernel, None):
            with monkeypatch.context() as m:
                m.setattr(dcp_mod, "_dcp_filter_expand_compact_kernel", kernel_impl)
                with pytest.raises(RuntimeError, match=expected_err):
                    make_fx(
                        lambda g: filter_expand_dcp_blocks_tensor(g, 0, 3, block_size=8),
                        tracing_mode="fake",
                    )(gbi_case)
                with pytest.raises(RuntimeError, match=expected_err):
                    make_fx(
                        lambda g, r: filter_expand_dcp_blocks_tensor(g, r, 3, block_size=8),
                        tracing_mode="fake",
                    )(gbi_case, rank_cpu)


def test_filter_expand_dcp_blocks_tensor_world1_descriptor_capture_and_make_fx(monkeypatch):
    """Verify DCPShards.on(0, 1, 'cuda') works under make_fx and CUDA capture while invalid ranks fail closed."""
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.fx.experimental.proxy_tensor import make_fx

    from hyperflare_recipes.recipes.deepseek41 import dcp as dcp_mod
    from hyperflare_recipes.recipes.deepseek41.dcp import DCPShards

    shards_w1 = DCPShards.on(0, 1, "cuda")
    assert shards_w1.world == 1
    assert shards_w1.index is None
    assert shards_w1.owner == 0

    expected_err = (
        r"filter_expand_dcp_blocks_tensor requires a device rank tensor "
        r"during CUDA graph capture or AOT compilation"
    )
    real_kernel = dcp_mod._dcp_filter_expand_compact_kernel

    # CPU eager parity for world=1 and out-of-range rank rejection.
    gbi_cpu = torch.tensor([[-1, 0, 1, 2], [3, -1, 4, 5]], dtype=torch.int32)
    ll_cpu = torch.tensor([20, 40], dtype=torch.int32)
    out_w1, cnt_w1 = filter_expand_dcp_blocks_tensor(
        gbi_cpu, shards_w1.owner, shards_w1.world, local_lengths=ll_cpu
    )
    ref_w1, ref_cnt_w1 = filter_expand_dcp_blocks(gbi_cpu, 0, 1, local_lengths=ll_cpu, compact=True)
    assert torch.equal(out_w1, ref_w1)
    assert torch.equal(cnt_w1, ref_cnt_w1)
    with pytest.raises(ValueError, match="rank 1 out of range for world_size=1"):
        filter_expand_dcp_blocks_tensor(gbi_cpu, 1, 1)
    with pytest.raises(ValueError, match="rank -1 out of range for world_size=1"):
        filter_expand_dcp_blocks_tensor(gbi_cpu, -1, 1)

    with FakeTensorMode():
        gbi_cuda = torch.zeros((4, 8), dtype=torch.int32, device="cuda:0")
        gbi_zero_blocks = torch.zeros((4, 0), dtype=torch.int32, device="cuda:0")
        rank_cpu = torch.zeros((1,), dtype=torch.int64, device="cpu")

    # 1. make_fx(..., tracing_mode="fake"): world=1 owner=0 traces cleanly on both Triton
    #    and PyTorch fallback paths without calling is_current_stream_capturing().
    def _forbid_stream_capture_check():
        raise AssertionError(
            "torch.cuda.is_current_stream_capturing() must not be called under make_fx proxy mode"
        )

    with monkeypatch.context() as m:
        m.setattr(torch.cuda, "is_current_stream_capturing", _forbid_stream_capture_check)
        for kernel_impl in (real_kernel, None):
            with monkeypatch.context() as mk:
                mk.setattr(dcp_mod, "_dcp_filter_expand_compact_kernel", kernel_impl)
                for gbi_case in (gbi_cuda, gbi_zero_blocks):
                    gm = make_fx(
                        lambda g: filter_expand_dcp_blocks_tensor(
                            g, shards_w1.owner, shards_w1.world, block_size=8
                        ),
                        tracing_mode="fake",
                    )(gbi_case)
                    assert len(gm.graph.nodes) > 0
                with pytest.raises(RuntimeError, match=expected_err):
                    make_fx(
                        lambda g, r: filter_expand_dcp_blocks_tensor(g, r, 1, block_size=8),
                        tracing_mode="fake",
                    )(gbi_cuda, rank_cpu)
                with pytest.raises(RuntimeError, match=expected_err):
                    make_fx(
                        lambda g: filter_expand_dcp_blocks_tensor(g, 0, 3, block_size=8),
                        tracing_mode="fake",
                    )(gbi_cuda)
                with pytest.raises(ValueError, match="rank 1 out of range for world_size=1"):
                    make_fx(
                        lambda g: filter_expand_dcp_blocks_tensor(g, 1, 1, block_size=8),
                        tracing_mode="fake",
                    )(gbi_cuda)

    # 2. Mocked CUDA graph capture: world=1 owner=0 succeeds across both Triton (with zero
    #    host-to-device torch.tensor allocation) and PyTorch fallback paths, while world > 1
    #    with int rank, world=1 with CPU tensor rank, and rank=1 with world=1 fail closed.
    def _forbid_h2d_tensor(*_args, **_kwargs):
        raise AssertionError("world=1 Triton path must allocate rank_t on device without torch.tensor H2D")

    with monkeypatch.context() as m:
        m.setattr(torch.compiler, "is_compiling", lambda: False)
        m.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
        with FakeTensorMode():
            gbi_cap = torch.zeros((4, 8), dtype=torch.int32, device="cuda:0")
            rank_cpu_cap = torch.zeros((1,), dtype=torch.int64, device="cpu")
            for kernel_impl in (real_kernel, None):
                with monkeypatch.context() as mk:
                    mk.setattr(dcp_mod, "_dcp_filter_expand_compact_kernel", kernel_impl)
                    if kernel_impl is not None:
                        mk.setattr(dcp_mod.torch, "tensor", _forbid_h2d_tensor)
                    out, counts = filter_expand_dcp_blocks_tensor(
                        gbi_cap, shards_w1.owner, shards_w1.world, block_size=8
                    )
                    assert tuple(out.shape) == (4, 64)
                    assert tuple(counts.shape) == (4,)
                    assert out.dtype == torch.int32
                    assert counts.dtype == torch.int32
                    assert out.device == gbi_cap.device
                    assert counts.device == gbi_cap.device
                    with pytest.raises(RuntimeError, match=expected_err):
                        filter_expand_dcp_blocks_tensor(gbi_cap, rank_cpu_cap, 1, block_size=8)
                    with pytest.raises(RuntimeError, match=expected_err):
                        filter_expand_dcp_blocks_tensor(gbi_cap, 0, 3, block_size=8)
                    with pytest.raises(ValueError, match="rank 1 out of range for world_size=1"):
                        filter_expand_dcp_blocks_tensor(gbi_cap, 1, 1, block_size=8)


def test_dcp_local_helpers_validation_and_rank_shape():
    """Verify argument validation and rank-tensor scalar normalization in local DCP helpers."""
    from hyperflare_recipes.recipes.deepseek41.dcp import (
        dcp_force_newest_rows,
        dcp_local_record_counts,
        dcp_local_slots,
    )

    positions = torch.tensor([-1, 0, 15, 16, 31, 32, 47, 48], dtype=torch.int32)
    pages = torch.tensor([-1, 0, 0, 0, 0, 0, 0, 0], dtype=torch.int32)
    lengths = torch.tensor([-1, 0, 8, 16, 24, 32], dtype=torch.int32)

    bad_rank_tensors = (
        torch.zeros((2,), dtype=torch.int64),
        torch.empty((0,), dtype=torch.int64),
        torch.zeros((1,), dtype=torch.float32),
        torch.zeros((1,), dtype=torch.bool),
    )

    # dcp_local_slots validation: ratio, world_size, int rank, tensor rank.
    for bad_ratio in (0, -1, 3, 4):
        with pytest.raises(ValueError, match="compression ratio must be 1 or 2"):
            dcp_local_slots(positions, pages, 0, 3, bad_ratio)
    for bad_world in (0, -1, 5):
        with pytest.raises(ValueError, match="DCP degree must be 1, 2, 3, or 4"):
            dcp_local_slots(positions, pages, 0, bad_world, 2)
    for bad_rank, world in ((-1, 1), (1, 1), (-1, 3), (3, 3)):
        with pytest.raises(ValueError, match="out of range"):
            dcp_local_slots(positions, pages, bad_rank, world, 2)
    for bad_rank_t in bad_rank_tensors:
        for world in (1, 3):
            with pytest.raises(ValueError, match="rank tensor must be 1-element int32/int64"):
                dcp_local_slots(positions, pages, bad_rank_t, world, 2)

    # dcp_local_record_counts validation: world_size, group_records, int rank, tensor rank.
    for bad_world, bad_group in ((0, 8), (-1, 8), (3, 0), (3, -8)):
        with pytest.raises(ValueError, match="must be positive"):
            dcp_local_record_counts(lengths, 0, bad_world, bad_group)
    for bad_rank, world in ((-1, 1), (1, 1), (-1, 3), (3, 3)):
        with pytest.raises(ValueError, match="out of range"):
            dcp_local_record_counts(lengths, bad_rank, world, 8)
    for bad_rank_t in bad_rank_tensors:
        for world in (1, 3):
            with pytest.raises(ValueError, match="rank tensor must be 1-element int32/int64"):
                dcp_local_record_counts(lengths, bad_rank_t, world, 8)

    # dcp_force_newest_rows validation: world_size, group_tokens, int rank, tensor rank.
    for bad_world, bad_group in ((0, 16), (-1, 16), (3, 0), (3, -16)):
        with pytest.raises(ValueError, match="must be positive"):
            dcp_force_newest_rows(positions, 0, bad_world, group_tokens=bad_group)
    for bad_rank, world in ((-1, 1), (1, 1), (-1, 3), (3, 3)):
        with pytest.raises(ValueError, match="out of range"):
            dcp_force_newest_rows(positions, bad_rank, world)
    for bad_rank_t in bad_rank_tensors:
        for world in (1, 3):
            with pytest.raises(ValueError, match="rank tensor must be 1-element int32/int64"):
                dcp_force_newest_rows(positions, bad_rank_t, world)

    # Scalar normalization: 0D, 1D (1,), and 3D (1, 1, 1) rank tensors preserve input shapes.
    pos_0d = torch.tensor(20, dtype=torch.int32)
    page_0d = torch.tensor(0, dtype=torch.int32)
    len_0d = torch.tensor(20, dtype=torch.int32)
    for dtype in (torch.int32, torch.int64):
        for shape in ((), (1,), (1, 1, 1)):
            rank_t = torch.full(shape, 1, dtype=dtype)
            got_slots = dcp_local_slots(positions, pages, rank_t, 3, 2)
            ref_slots = dcp_local_slots(positions, pages, 1, 3, 2)
            assert got_slots.shape == positions.shape
            assert torch.equal(got_slots, ref_slots)

            got_slots_0d = dcp_local_slots(pos_0d, page_0d, rank_t, 3, 2)
            assert got_slots_0d.shape == ()
            assert torch.equal(got_slots_0d, dcp_local_slots(pos_0d, page_0d, 1, 3, 2))

            got_counts = dcp_local_record_counts(lengths, rank_t, 3, 8)
            assert got_counts.shape == lengths.shape
            assert torch.equal(got_counts, dcp_local_record_counts(lengths, 1, 3, 8))

            got_counts_0d = dcp_local_record_counts(len_0d, rank_t, 3, 8)
            assert got_counts_0d.shape == ()
            assert torch.equal(got_counts_0d, dcp_local_record_counts(len_0d, 1, 3, 8))

            got_fnr = dcp_force_newest_rows(positions, rank_t, 3)
            assert got_fnr.shape == positions.shape
            assert torch.equal(got_fnr, dcp_force_newest_rows(positions, 1, 3))

            got_fnr_0d = dcp_force_newest_rows(pos_0d, rank_t, 3)
            assert got_fnr_0d.shape == ()
            assert torch.equal(got_fnr_0d, dcp_force_newest_rows(pos_0d, 1, 3))


def test_local_to_global_dcp_index_tensor_validation():
    """Verify tensor-rank branch of local_to_global_dcp_index_tensor matches scalar validation."""
    local_idx = torch.tensor([-1, 0, 7, 8, 15], dtype=torch.int32)
    rank_t = torch.tensor([1], dtype=torch.int64)

    for bad_world in (0, -2):
        with pytest.raises(ValueError, match="world_size must be positive"):
            local_to_global_dcp_index_tensor(local_idx, rank_t, bad_world, 8)
    for bad_group in (0, -8):
        with pytest.raises(ValueError, match="group_records must be positive"):
            local_to_global_dcp_index_tensor(local_idx, rank_t, 3, bad_group)
    for bad_idx in (
        torch.zeros((4,), dtype=torch.float32),
        torch.zeros((4,), dtype=torch.int16),
    ):
        with pytest.raises(TypeError, match="local_indices must be int32 or int64"):
            local_to_global_dcp_index_tensor(bad_idx, rank_t, 3, 8)
    for bad_rank_t in (
        torch.zeros((2,), dtype=torch.int64),
        torch.empty((0,), dtype=torch.int64),
        torch.zeros((1,), dtype=torch.float32),
    ):
        with pytest.raises(ValueError, match="rank tensor must be 1-element int32/int64"):
            local_to_global_dcp_index_tensor(local_idx, bad_rank_t, 3, 8)

    # Valid int32 and multi-dim 1-element rank tensors preserve shape and match scalar reference.
    ref = local_to_global_dcp_index(local_idx, 1, 3, 8)
    for rank_valid in (
        torch.tensor(1, dtype=torch.int32),
        torch.tensor([[[1]]], dtype=torch.int32),
        torch.tensor([[[1]]], dtype=torch.int64),
    ):
        got = local_to_global_dcp_index_tensor(local_idx, rank_valid, 3, 8)
        assert got.shape == local_idx.shape
        assert got.dtype == local_idx.dtype
        assert torch.equal(got, ref)


def test_filter_expand_triton_specialization_and_warmup_validation(monkeypatch):
    """Verify Triton do_not_specialize metadata and warmup_filter_expand_dcp_blocks_triton contract."""
    from hyperflare_recipes.recipes.deepseek41 import dcp as dcp_mod
    from hyperflare_recipes.recipes.deepseek41.dcp import (
        _dcp_filter_expand_compact_kernel,
        warmup_filter_expand_dcp_blocks_triton,
    )

    assert _dcp_filter_expand_compact_kernel is not None
    assert set(_dcp_filter_expand_compact_kernel.do_not_specialize) >= {
        "num_blocks",
        "gbi_stride",
        "out_stride",
    }
    assert set(_dcp_filter_expand_compact_kernel.do_not_specialize_on_alignment) >= {
        "gbi_ptr",
        "rank_ptr",
        "local_lengths_ptr",
        "out_ptr",
        "counts_ptr",
    }

    # CPU warmup is a validated no-op.
    assert warmup_filter_expand_dcp_blocks_triton("cpu", 3) is None

    # Input validation fires before device dispatch.
    with pytest.raises(ValueError, match="power of two <= 32"):
        warmup_filter_expand_dcp_blocks_triton("cpu", 3, block_size=6)
    with pytest.raises(ValueError, match="power of two <= 32"):
        warmup_filter_expand_dcp_blocks_triton("cpu", 3, block_size=64)
    gbi_sample = torch.zeros((2, 4), dtype=torch.int32)
    rank_sample = torch.zeros((1,), dtype=torch.int64)
    group_tokens_err = r"group_blocks \* block_size \(8\) must equal GROUP_TOKENS \(16\)"
    with pytest.raises(ValueError, match=group_tokens_err):
        warmup_filter_expand_dcp_blocks_triton("cpu", 3, group_blocks=2, block_size=4)
    with pytest.raises(ValueError, match=group_tokens_err):
        filter_expand_dcp_blocks(gbi_sample, 0, 3, group_blocks=2, block_size=4)
    with pytest.raises(ValueError, match=group_tokens_err):
        filter_expand_dcp_blocks_tensor(gbi_sample, rank_sample, 3, group_blocks=2, block_size=4)
    with pytest.raises(ValueError, match="must be positive"):
        warmup_filter_expand_dcp_blocks_triton("cpu", 0)
    with pytest.raises(ValueError, match="rows"):
        warmup_filter_expand_dcp_blocks_triton("cpu", 3, rows=0)
    with pytest.raises(ValueError, match="gbi_dtype"):
        warmup_filter_expand_dcp_blocks_triton("cpu", 3, gbi_dtype=torch.float32)
    with pytest.raises(ValueError, match="local_lengths_dtype"):
        warmup_filter_expand_dcp_blocks_triton("cpu", 3, local_lengths_dtype=torch.float32)

    # Verify gbi_dtype, local_lengths_dtype, and _init_handles wiring via CPU-simulated CUDA warmup.
    import ignition.preparation.triton as triton_prep

    recorded = []
    init_calls = []

    class _FakeCompiled:
        def _init_handles(self):
            init_calls.append(True)

    def _fake_warmup(kernel, args, grid, **options):
        recorded.append((kernel, args, grid, options))
        return _FakeCompiled()

    real_empty = torch.empty
    real_zeros = torch.zeros
    monkeypatch.setattr(triton_prep, "warmup_triton", _fake_warmup)
    monkeypatch.setattr(dcp_mod.torch, "device", lambda _d: SimpleNamespace(type="cuda"))
    monkeypatch.setattr(dcp_mod.torch, "empty", lambda shape, dtype, device: real_empty(shape, dtype=dtype))
    monkeypatch.setattr(dcp_mod.torch, "zeros", lambda shape, dtype, device: real_zeros(shape, dtype=dtype))

    res = warmup_filter_expand_dcp_blocks_triton(
        "cuda",
        3,
        has_local_len=True,
        rows=2,
        num_blocks=16,
        gbi_dtype=torch.int64,
        local_lengths_dtype=torch.int64,
    )
    assert isinstance(res, _FakeCompiled)
    assert init_calls == [True]
    kernel, args, grid, options = recorded[-1]
    assert kernel is _dcp_filter_expand_compact_kernel
    assert grid == (2,)
    assert args[0].dtype == torch.int64 and args[0].shape == (2, 16)
    assert args[1].dtype == torch.int64 and args[1].shape == (1,)
    assert args[2].dtype == torch.int64 and args[2].shape == (2,)
    assert options["WORLD"] == 3 and options["HAS_LOCAL_LEN"] is True and options["num_warps"] == 8


@pytest.mark.skipif(
    not (torch.cuda.is_available() and os.environ.get("FLARE_RUN_CUDA_TESTS") == "1"),
    reason="requires CUDA GPU and FLARE_RUN_CUDA_TESTS=1",
)
@pytest.mark.parametrize("world", (2, 3, 4))
def test_filter_expand_dcp_blocks_cuda_triton_parity_and_graph_capture(world: int, monkeypatch):
    """CUDA parity and capture-time zero-recompilation safety of _dcp_filter_expand_compact_kernel."""
    import triton.compiler as triton_compiler

    from hyperflare_recipes.recipes.deepseek41.dcp import (
        _dcp_filter_expand_compact_kernel,
        warmup_filter_expand_dcp_blocks_triton,
    )

    device = torch.device("cuda")
    torch.manual_seed(777 + world)
    rows, num_blocks = 7, 300
    gbi_cpu = torch.randint(-6, 150, (rows, num_blocks), dtype=torch.int32)
    gbi_cpu[0, :] = -1
    local_lens_cpu = torch.tensor([0, 37, 13, 1, 10000, 125, 16], dtype=torch.int32)
    gbi = gbi_cpu.to(device)
    local_lens = local_lens_cpu.to(device)

    # Warm with default num_blocks=DCP_BLOCK_TOPK (2048) across int32 and int64 input dtypes.
    for has_ll in (True, False):
        warmup_filter_expand_dcp_blocks_triton(device, world, has_local_len=has_ll)
    warmup_filter_expand_dcp_blocks_triton(
        device,
        world,
        has_local_len=True,
        gbi_dtype=torch.int64,
        local_lengths_dtype=torch.int64,
    )

    # Forbid both Triton compilation and lazy CUDA module loading immediately after default warmup
    # so both non-div16 eager calls and CUDA graph capture must hit the warmed specializations.
    def _forbid_compile(*_args, **_kwargs):
        raise AssertionError("_dcp_filter_expand_compact_kernel compiled after default warmup")

    def _forbid_init_handles(self):
        if self.module is None:
            raise AssertionError(
                f"uninitialized Triton kernel {self.name!r} loaded module after default warmup"
            )

    monkeypatch.setattr(_dcp_filter_expand_compact_kernel, "_do_compile", _forbid_compile)
    monkeypatch.setattr(triton_compiler.CompiledKernel, "_init_handles", _forbid_init_handles)

    for r in range(world):
        rank_t = torch.tensor([r], dtype=torch.int64, device=device)
        for ll_cpu, ll_gpu in ((None, None), (local_lens_cpu, local_lens)):
            ref_out, ref_cnt = filter_expand_dcp_blocks(
                gbi_cpu, r, world, DCP_GROUP_BLOCKS, block_size=DCP_BLOCK_SIZE, local_lengths=ll_cpu, compact=True
            )
            got_out, got_cnt = filter_expand_dcp_blocks_tensor(
                gbi, rank_t, world, DCP_GROUP_BLOCKS, block_size=DCP_BLOCK_SIZE, local_lengths=ll_gpu
            )
            torch.cuda.synchronize()
            assert torch.equal(got_out.cpu(), ref_out)
            assert torch.equal(got_cnt.cpu(), ref_cnt)

    # Empty / zero-block edge cases on CUDA.
    empty_out, empty_cnt = filter_expand_dcp_blocks_tensor(
        torch.empty((0, 8), dtype=torch.int32, device=device),
        torch.tensor([0], dtype=torch.int64, device=device),
        world,
    )
    assert empty_out.shape == (0, 64) and empty_cnt.shape == (0,)

    # Capture non-div16 num_blocks=300, non-16B-aligned local_lens[1:], num_blocks=1, and int64 inputs.
    rank_t = torch.tensor([0], dtype=torch.int64, device=device)
    gbi_i64 = gbi.to(torch.int64)
    local_lens_i64 = local_lens.to(torch.int64)
    stream = torch.cuda.Stream(device=device)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        cap_out, cap_cnt = filter_expand_dcp_blocks_tensor(
            gbi, rank_t, world, DCP_GROUP_BLOCKS, block_size=DCP_BLOCK_SIZE, local_lengths=local_lens
        )
        cap_unaligned_out, cap_unaligned_cnt = filter_expand_dcp_blocks_tensor(
            gbi[1:], rank_t, world, DCP_GROUP_BLOCKS, block_size=DCP_BLOCK_SIZE, local_lengths=local_lens[1:]
        )
        cap_one_out, cap_one_cnt = filter_expand_dcp_blocks_tensor(
            gbi[:, :1], rank_t, world, DCP_GROUP_BLOCKS, block_size=DCP_BLOCK_SIZE, local_lengths=None
        )
        cap_i64_out, cap_i64_cnt = filter_expand_dcp_blocks_tensor(
            gbi_i64, rank_t, world, DCP_GROUP_BLOCKS, block_size=DCP_BLOCK_SIZE, local_lengths=local_lens_i64
        )
        with pytest.raises(RuntimeError, match="device rank tensor"):
            filter_expand_dcp_blocks_tensor(
                gbi, 0, world, DCP_GROUP_BLOCKS, block_size=DCP_BLOCK_SIZE, local_lengths=local_lens
            )
        with pytest.raises(RuntimeError, match="device rank tensor"):
            filter_expand_dcp_blocks_tensor(
                gbi,
                torch.tensor([0], dtype=torch.int64),
                world,
                DCP_GROUP_BLOCKS,
                block_size=DCP_BLOCK_SIZE,
                local_lengths=local_lens,
            )
    graph.replay()
    torch.cuda.synchronize()
    ref_out, ref_cnt = filter_expand_dcp_blocks(
        gbi_cpu, 0, world, DCP_GROUP_BLOCKS, block_size=DCP_BLOCK_SIZE, local_lengths=local_lens_cpu, compact=True
    )
    ref_unaligned_out, ref_unaligned_cnt = filter_expand_dcp_blocks(
        gbi_cpu[1:],
        0,
        world,
        DCP_GROUP_BLOCKS,
        block_size=DCP_BLOCK_SIZE,
        local_lengths=local_lens_cpu[1:],
        compact=True,
    )
    ref_one_out, ref_one_cnt = filter_expand_dcp_blocks(
        gbi_cpu[:, :1], 0, world, DCP_GROUP_BLOCKS, block_size=DCP_BLOCK_SIZE, local_lengths=None, compact=True
    )
    assert torch.equal(cap_out.cpu(), ref_out)
    assert torch.equal(cap_cnt.cpu(), ref_cnt)
    assert torch.equal(cap_unaligned_out.cpu(), ref_unaligned_out)
    assert torch.equal(cap_unaligned_cnt.cpu(), ref_unaligned_cnt)
    assert torch.equal(cap_one_out.cpu(), ref_one_out)
    assert torch.equal(cap_one_cnt.cpu(), ref_one_cnt)
    assert torch.equal(cap_i64_out.cpu(), ref_out)
    assert torch.equal(cap_i64_cnt.cpu(), ref_cnt)
