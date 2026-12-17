# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU-only unit & end-to-end simulation tests for DeepSeek V4.1 Wave 47 TP=3 Architecture B DCP=3."""

from __future__ import annotations

import ast
import inspect
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from b12x.attention.dsa_indexer.hierarchical_fused import (
    filter_expand_dcp_blocks,
    global_to_local_dcp_index,
    local_to_global_dcp_index,
)
from b12x.comm.pcie.pcie_dcp_kv_gather import as_compressed_mla_kv_view, kv_gather_reference
from ignition.parameters import ParameterContext, SpeculationParameters
from ignition.planning import UsageError
from ignition.preparation.execution import GraphSignature

from hyperflare_recipes.components.compressed_mla import PreparedCompressedMLA
from hyperflare_recipes.components.mxfp4_indexer import PreparedMXFP4Indexer, _bind_mxfp4_plan
from hyperflare_recipes.components.paged_batch import Metadata
from hyperflare_recipes.recipes.deepseek41 import contract as ds41_contract
from hyperflare_recipes.recipes.deepseek41 import pool as ds41_pool
from hyperflare_recipes.recipes.deepseek41.attention import AttentionIndices
from hyperflare_recipes.recipes.deepseek41.bootstrap import PreparationConfig
from hyperflare_recipes.recipes.deepseek41.dcp import (
    DCP_BLOCK_SIZE,
    DCP_BLOCK_TOPK,
    DCP_GATHER_INDEXED_PAGE_SIZE,
    DCP_GROUP_BLOCKS,
    DCP_TOPK,
    GROUP_TOKENS,
    LOCAL_PAGE_TOKENS,
    NVFP4_LATENT_RECORD_BYTES,
    align_dcp_context,
    dcp_force_newest_rows,
    dcp_local_record_counts,
    dcp_local_slots,
    dcp_topk_merge_reference,
    filter_expand_dcp_blocks_tensor,
    group_records_for_ratio,
    local_page_records_for_ratio,
    local_to_global_dcp_index_tensor,
    page_tokens_for_dcp,
    tokens_per_record_for_dcp,
)
from hyperflare_recipes.recipes.deepseek41.recipe import DeepSeek41Parameters
from hyperflare_recipes.recipes.deepseek41.tp3_policy import DeepSeek41TP3Policy


# ---------------------------------------------------------------------------
# 1. Constants, Geometry, Pool & Contract Sizing
# ---------------------------------------------------------------------------


def test_dcp_geometry_constants_and_sizing():
    assert LOCAL_PAGE_TOKENS == 128
    assert GROUP_TOKENS == 16
    assert DCP_TOPK == 512
    assert DCP_BLOCK_TOPK == 2048
    assert DCP_BLOCK_SIZE == 8
    assert DCP_GROUP_BLOCKS == 2
    assert DCP_GATHER_INDEXED_PAGE_SIZE == 64
    assert NVFP4_LATENT_RECORD_BYTES == 288

    assert page_tokens_for_dcp(1) == 128
    assert page_tokens_for_dcp(3) == 384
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


def test_contract_prepare_dcp3_vs_non_dcp():
    # Minimal mock pool matching DeepSeek V4.1's 4 KV-source layers: L2/L8/L14 (ratio=2), L20 (ratio=1).
    ratios = [0] * 40
    for l in (2, 8, 14):
        ratios[l] = 2
    ratios[20] = 1

    pages = {}
    buffers = {
        "state_pool": torch.zeros((4, 64), dtype=torch.uint8),
        "request_pending_token": torch.zeros((4,), dtype=torch.int64),
        "page_tables": torch.zeros((4, 8), dtype=torch.int32),
    }
    for l in (2, 8, 14):
        t_lat = torch.zeros((4, 64, 288), dtype=torch.uint8)
        t_idx = torch.zeros((4, 64, 68), dtype=torch.uint8)
        pages[f"layer{l}.latent_page"] = t_lat
        pages[f"layer{l}.index_page"] = t_idx
        buffers[f"cache.layer{l}.latent_page"] = t_lat
        buffers[f"cache.layer{l}.index_page"] = t_idx
    t_lat20 = torch.zeros((4, 128, 288), dtype=torch.uint8)
    t_idx20 = torch.zeros((4, 128, 68), dtype=torch.uint8)
    pages["layer20.latent_page"] = t_lat20
    pages["layer20.index_page"] = t_idx20
    buffers["cache.layer20.latent_page"] = t_lat20
    buffers["cache.layer20.index_page"] = t_idx20

    class _MockLayout:
        row_bytes = 64

        def region(self, name):
            assert name == "consumed_tokens"
            return SimpleNamespace(offset=0, nbytes=8)

        def iter_regions(self):
            return ()

    pool = SimpleNamespace(
        pages=pages,
        config=SimpleNamespace(text={"compress_ratios": ratios}),
        layout=_MockLayout(),
    )
    sigs = {
        "decode1": GraphSignature("decode", 1, 1, ("request_state_rows",)),
    }

    # DCP=3 contract: page_tokens=384, tokens_per_record=6 for L2/8/14, 3 for L20.
    c_dcp = ds41_contract.prepare(sigs, buffers, pool, image_slots=0, page_tokens=384, draft_lag=0, dcp_degree=3)
    assert c_dcp["cache"]["page_tokens"] == 384
    by_buf = {r["storage"]["buffer"]: r["tokens_per_record"] for r in c_dcp["cache"]["regions"]}
    for l in (2, 8, 14):
        assert by_buf[f"cache.layer{l}.latent_page"] == 6
        assert by_buf[f"cache.layer{l}.index_page"] == 6
    assert by_buf["cache.layer20.latent_page"] == 3
    assert by_buf["cache.layer20.index_page"] == 3

    # Non-DCP contract: 100% unchanged.
    c_std = ds41_contract.prepare(sigs, buffers, pool, image_slots=0, page_tokens=128, draft_lag=0)
    assert c_std["cache"]["page_tokens"] == 128
    by_buf_std = {r["storage"]["buffer"]: r["tokens_per_record"] for r in c_std["cache"]["regions"]}
    for l in (2, 8, 14):
        assert by_buf_std[f"cache.layer{l}.latent_page"] == 2
    assert by_buf_std["cache.layer20.latent_page"] == 1

    # Mismatched page_tokens / dcp_degree fails closed.
    with pytest.raises(ValueError, match="LOCAL_PAGE_TOKENS"):
        ds41_contract.prepare(sigs, buffers, pool, image_slots=0, page_tokens=128, draft_lag=0, dcp_degree=3)

    # Local page bytes in pool.py remain unchanged at 113,920 B/page (LOCAL_PAGE_TOKENS=128).
    assert ds41_pool.LOCAL_PAGE_TOKENS == 128
    mock_cfg = SimpleNamespace(
        text={"compress_ratios": ratios},
        sources=tuple(
            SimpleNamespace(layer=l, ratio=ratios[l], records=(lambda n, r=ratios[l]: n // r))
            for l in (2, 8, 14, 20)
        ),
    )
    assert ds41_pool.page_bytes(mock_cfg) == 113920


# ---------------------------------------------------------------------------
# 2. CLI, Policy, Context Alignment (Carbon Bug #2) & Fail-Closed Guards (#8)
# ---------------------------------------------------------------------------


def test_parameters_dcp_alignment_and_fail_closed():
    sm120_3 = tuple(SimpleNamespace(capability=(12, 0), total_bytes=96 << 30) for _ in range(3))
    sm120_4 = tuple(SimpleNamespace(capability=(12, 0), total_bytes=96 << 30) for _ in range(4))
    sm120_6 = tuple(SimpleNamespace(capability=(12, 0)) for _ in range(6))
    ctx3 = ParameterContext(world_size=3, gpus=sm120_3)
    ctx4 = ParameterContext(world_size=4, gpus=sm120_4)
    ctx6 = ParameterContext(world_size=6, gpus=sm120_6)
    params = DeepSeek41Parameters(dcp=True)
    assert params.effective_dcp_degree(3) == 3
    assert params.effective_dcp_degree(4) == 4
    assert params.adjust_page_tokens(128, ctx3) == 384
    assert params.adjust_page_tokens(128, ctx4) == 512
    assert params.adjust_context(1048576, ctx3) == 1048320
    assert params.adjust_context(1048576, ctx4) == 1048576
    assert params.adjust_context(262144, ctx3) == 261888
    assert params.adjust_context(131072, ctx3) == 130944
    assert params.filter_world_sizes((1, 2, 3, 4, 6), ctx3) == (3, 4)

    # Valid TP=3 and TP=4 Target + DSpark pass validate().
    params.validate(ctx3)
    params.validate(ctx4)

    # Reject world_size not in (2, 3, 4).
    with pytest.raises((UsageError, ValueError), match="TP in \\(2, 3, 4\\)"):
        params.validate(ctx6)

    # Reject DFly2 in Phase 1 (Carbon Bug #8).
    dfly_params = DeepSeek41Parameters(
        dcp=True,
        speculation=SpeculationParameters(method="dfly2", draft_tokens=5, max_draft_tokens=7),
    )
    with pytest.raises((UsageError, ValueError), match="DFly2"):
        dfly_params.validate(ctx3)

    # Reject explicit misaligned context in validate() if --context passed explicitly.
    explicit_ctx = ParameterContext(world_size=3, gpus=(0, 1, 2), explicit_flags=frozenset({"context"}))
    assert params.adjust_context(261888, explicit_ctx) == 261888

    # Non-DCP defaults stay 100% unchanged.
    base = DeepSeek41Parameters()
    assert base.dcp is False
    assert base.effective_dcp_degree(3) == 1
    assert base.adjust_page_tokens(128, ctx3) == 128
    assert base.adjust_context(1048576, ctx3) == 1048576


def test_preparation_config_dcp_alignment_and_guards():
    # Aligned 384-token context succeeds.
    cfg = PreparationConfig(
        parameters=DeepSeek41Parameters(dcp=True, prefill_chunk=4096),
        devices=(0, 1, 2),
        context=1048320,
    )
    assert cfg.dcp is True
    assert cfg.dcp_degree == 3
    assert cfg.page_tokens == 384
    assert cfg.policy is not None
    assert cfg.policy.dcp_degree == 3

    # Explicit misaligned contexts raise crisp ValueError (Carbon Bug #2).
    for bad_ctx in (1048576, 262144, 131072, 256):
        with pytest.raises(ValueError, match="384-aligned"):
            PreparationConfig(
                parameters=DeepSeek41Parameters(dcp=True, prefill_chunk=4096),
                devices=(0, 1, 2),
                context=bad_ctx,
            )

    # Reject DFly2 in PreparationConfig.
    with pytest.raises(ValueError, match="DFly2"):
        PreparationConfig(
            parameters=DeepSeek41Parameters(
                dcp=True,
                prefill_chunk=4096,
                speculation=SpeculationParameters(method="dfly2", draft_tokens=5, max_draft_tokens=7),
            ),
            devices=(0, 1, 2),
            context=261888,
        )

    # TP=4 DCP=4 (512-aligned context, staged_row_shard_max_tokens=0) succeeds.
    cfg4 = PreparationConfig(
        parameters=DeepSeek41Parameters(dcp=True, prefill_chunk=4096),
        devices=(0, 1, 2, 3),
        context=1048576,
    )
    assert cfg4.dcp is True
    assert cfg4.dcp_degree == 4
    assert cfg4.page_tokens == 512
    assert cfg4.policy is not None
    assert cfg4.policy.dcp_degree == 4
    assert cfg4.policy.prefill.staged_row_shard_max_tokens == 0

    # Reject TP=6 with DCP.
    with pytest.raises(ValueError, match="2, 3, or 4 GPUs"):
        PreparationConfig(
            parameters=DeepSeek41Parameters(dcp=True, prefill_chunk=4096),
            devices=(0, 1, 2, 3, 4, 5),
            context=1048576,
        )

    # Policy fail-closed checks.
    with pytest.raises(ValueError, match="DFly2"):
        DeepSeek41TP3Policy.resolve(world_size=3, is_dfly2=True, dcp=True)
    with pytest.raises(ValueError, match="\\(2, 3, 4\\)"):
        DeepSeek41TP3Policy.resolve(world_size=6, dcp=True)
    tp4_dcp = DeepSeek41TP3Policy.resolve(world_size=4, dcp=True, row_shard_prefill=True, row_shard_attention=True)
    assert tp4_dcp.dcp_degree == 4
    assert tp4_dcp.prefill.staged_row_shard_max_tokens == 0

    # Non-DCP PreparationConfig remains 100% unchanged.
    cfg_std = PreparationConfig(
        parameters=DeepSeek41Parameters(dcp=False, prefill_chunk=4096),
        devices=(0, 1, 2),
        context=1048576,
    )
    assert cfg_std.dcp is False
    assert cfg_std.dcp_degree == 1
    assert cfg_std.page_tokens == 128
    assert cfg_std.policy.dcp_degree == 1


# ---------------------------------------------------------------------------
# 3. Carbon Bug #1 — PreparedMaintenance / PreparedBatch / SpeculativePreparation page_tokens
# ---------------------------------------------------------------------------


def test_bootstrap_passes_page_tokens_to_maintenance_batch_and_speculation():
    bootstrap_path = (
        Path(__file__).resolve().parents[2]
        / "hyperflare_recipes"
        / "recipes"
        / "deepseek41"
        / "bootstrap.py"
    )
    tree = ast.parse(bootstrap_path.read_text())

    maint_calls = []
    batch_calls_main = []
    spec_calls = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func_name = node.func.id if isinstance(node.func, ast.Name) else None
        kw_names = {kw.arg for kw in node.keywords if kw.arg is not None}
        if func_name == "PreparedMaintenance":
            maint_calls.append((node.lineno, kw_names))
        elif func_name == "SpeculativePreparation":
            spec_calls.append((node.lineno, kw_names))
        elif func_name == "PreparedBatch" and node.lineno > 2000:
            batch_calls_main.append((node.lineno, kw_names))

    assert len(maint_calls) >= 2, f"expected >=2 PreparedMaintenance calls, got {maint_calls}"
    for lineno, kws in maint_calls:
        assert "page_tokens" in kws, f"PreparedMaintenance at line {lineno} missing page_tokens="

    assert len(spec_calls) >= 1
    for lineno, kws in spec_calls:
        assert "page_tokens" in kws, f"SpeculativePreparation at line {lineno} missing page_tokens="

    assert len(batch_calls_main) >= 2
    for lineno, kws in batch_calls_main:
        assert "page_tokens" in kws, f"PreparedBatch at line {lineno} missing page_tokens="


# ---------------------------------------------------------------------------
# 4. Carbon Bug #5 — AttentionIndices Owner Masking, local_lengths & force_newest_rows
# ---------------------------------------------------------------------------


def _make_cpu_metadata(positions: list[int], page_table: list[int], *, mode: str = "verify") -> Metadata:
    tokens = len(positions)
    blocks = len(page_table)
    pos_t = torch.tensor(positions, dtype=torch.int64)
    pt_t = torch.tensor([page_table], dtype=torch.int32)
    req_t = torch.zeros((tokens,), dtype=torch.int64)
    starts_t = torch.tensor([min((p for p in positions if p >= 0), default=0)], dtype=torch.int64)
    lengths_t = torch.tensor([sum(1 for p in positions if p >= 0)], dtype=torch.int64)
    qsl_t = torch.tensor([0, tokens], dtype=torch.int32)
    state_rows_t = torch.zeros((1,), dtype=torch.int64)
    live_t = torch.tensor([tokens], dtype=torch.int64)
    return Metadata(
        token_ids=torch.zeros((tokens,), dtype=torch.int64),
        positions=pos_t,
        requests=req_t,
        starts=starts_t,
        lengths=lengths_t,
        query_start_loc=qsl_t,
        page_table=pt_t,
        token_page_table=pt_t.expand(tokens, blocks).contiguous(),
        state_rows=state_rows_t,
        sample_indices=torch.arange(tokens, dtype=torch.int64),
        max_query_tokens=tokens,
        live_counts=live_t,
    )


@pytest.mark.parametrize("ratio", [1, 2])
def test_attention_indices_dcp3_verify_boundary_and_superpage_wrap(ratio: int):
    # Crosses 16-token owner boundary (14..19), 384-token superpage boundary (382..385), plus inactive (-1).
    positions = [14, 15, 16, 17, 18, 19, 47, 48, 382, 383, 384, 385, -1]
    page_table = [7, 13, 21]  # physical page IDs for superpages 0, 1, 2
    meta = _make_cpu_metadata(positions, page_table)

    outs = []
    geoms = []
    for r in range(3):
        idx = AttentionIndices(
            meta,
            mode="verify",
            tokens=len(positions),
            page_size=128 + len(positions),
            width=128,
            ratios=(ratio,),
            fuse_decode_prologue=False,
            dcp_degree=3,
            dcp_rank=torch.tensor([r], dtype=torch.int64),
        )
        out = idx(meta)
        outs.append(out)
        geoms.append(out.compressed(ratio))

    group_rec = group_records_for_ratio(ratio)
    local_page_rec = local_page_records_for_ratio(ratio)
    pos_t = torch.tensor(positions, dtype=torch.int64)

    for row, p in enumerate(positions):
        slots = [int(geoms[r].slots[row].item()) for r in range(3)]
        lens = [int(geoms[r].lengths[row].item()) for r in range(3)]
        idx_lens = [int(geoms[r].index_lengths[row].item()) for r in range(3)]
        fnrs = [int(outs[r].force_newest_rows[row].item()) for r in range(3)]

        if p < 0:
            assert slots == [-1, -1, -1]
            assert lens == [0, 0, 0]
            assert fnrs == [0, 0, 0]
            assert idx_lens == [0, 0, 0]
            continue

        expected_owner = (p // GROUP_TOKENS) % 3
        expected_global_len = (p + 1) // ratio

        # Exactly one rank owns the write slot.
        owned_ranks = [r for r in range(3) if slots[r] >= 0]
        assert owned_ranks == [expected_owner], f"pos={p}: slots={slots}, expected owner {expected_owner}"

        # Verify physical slot value on owner rank matches physical page_table[p // 384] * local_page_rec + local_off.
        superpage = p // 384
        within_sp = p % 384
        cycle_in_sp = within_sp // (3 * GROUP_TOKENS)
        in_group = within_sp % GROUP_TOKENS
        expected_local_off = (cycle_in_sp * GROUP_TOKENS + in_group) // ratio
        expected_slot = page_table[superpage] * local_page_rec + expected_local_off
        assert slots[expected_owner] == expected_slot

        # Sum of per-rank local_lengths equals global_length!
        assert sum(lens) == expected_global_len, f"pos={p}, ratio={ratio}: lens={lens}, global={expected_global_len}"

        # Global index_lengths = min(global_len, 512) on every rank!
        assert idx_lens == [min(expected_global_len, 512)] * 3

        # force_newest_rows: exactly one rank has 1 (the owner of the newest global token)!
        assert sum(fnrs) == 1
        assert fnrs[expected_owner] == 1
        for r in range(3):
            if r != expected_owner:
                assert fnrs[r] == 0

    # Explicitly verify verify-boundary switch at pos=15 -> pos=16:
    # row 1 is pos=15 (owner R0), row 2 is pos=16 (owner R1).
    assert [int(outs[r].force_newest_rows[1].item()) for r in range(3)] == [1, 0, 0]
    assert [int(outs[r].force_newest_rows[2].item()) for r in range(3)] == [0, 1, 0]

    # Verify helper functions match AttentionIndices identically.
    safe_block = (pos_t.clamp(min=0) // 384).clamp(max=len(page_table) - 1)
    resolved_pages = torch.where(
        pos_t >= 0,
        meta.token_page_table[torch.arange(len(positions)), safe_block].to(torch.int64),
        -1,
    )
    for r in range(3):
        expected_fnr = dcp_force_newest_rows(pos_t, r, 3)
        assert torch.equal(outs[r].force_newest_rows, expected_fnr)
        global_len = torch.where(pos_t >= 0, (pos_t + 1) // ratio, 0)
        expected_ll = dcp_local_record_counts(global_len, r, 3, group_records=group_rec)
        assert torch.equal(geoms[r].lengths, expected_ll)
        expected_sl = dcp_local_slots(pos_t, resolved_pages, r, 3, ratio=ratio)
        assert torch.equal(geoms[r].slots, expected_sl)


def test_local_global_and_filter_expand_tensor_helpers_match_stage1():
    torch.manual_seed(42)
    for group_rec in (8, 16):
        local_idx = torch.randint(-2, 400, (5, 32), dtype=torch.int32)
        for r in range(3):
            got = local_to_global_dcp_index_tensor(
                local_idx, torch.tensor([r], dtype=torch.int64), 3, group_rec
            )
            ref = local_to_global_dcp_index(local_idx, rank=r, world_size=3, group_records=group_rec)
            assert torch.equal(got, ref)
            # Round-trip valid entries back via Stage 1 global_to_local_dcp_index.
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


# ---------------------------------------------------------------------------
# 5. Carbon Bug #6 — mxfp4_indexer Plumbing Verification
# ---------------------------------------------------------------------------


def test_mxfp4_indexer_bind_plumbs_dcp_kwargs(monkeypatch):
    import hyperflare_recipes.components.mxfp4_indexer as mxfp4_mod

    recorded_calls = []

    class _MockDSA:
        def bind(self, plan, **kwargs):
            recorded_calls.append((plan, kwargs))
            return SimpleNamespace(plan=plan, kwargs=kwargs)

    monkeypatch.setattr(mxfp4_mod, "dsa", _MockDSA())
    plan = SimpleNamespace(name="mock_plan")
    scratch = torch.zeros((64,), dtype=torch.uint8)
    q_mxfp4 = torch.zeros((4, 32, 64), dtype=torch.uint8)
    q_scales = torch.zeros((4, 32, 4), dtype=torch.uint8)
    qw = torch.zeros((4, 32), dtype=torch.bfloat16)
    cache = torch.zeros((2, 128, 68), dtype=torch.uint8)
    pages = torch.zeros((1, 2), dtype=torch.int32)
    lengths = torch.full((4,), 64, dtype=torch.int32)
    active = torch.tensor([64], dtype=torch.int32)
    out = torch.empty((4, 512), dtype=torch.int32)
    scores = torch.empty((4, 512), dtype=torch.float32)
    cands_out = torch.empty((4, 2048), dtype=torch.int32)
    counts_out = torch.empty((4,), dtype=torch.int32)
    blk_idx = torch.empty((4, 2048), dtype=torch.int32)
    blk_sc = torch.empty((4, 2048), dtype=torch.float32)
    fnr = torch.ones((4,), dtype=torch.int32)

    base_kw = dict(
        scratch=scratch,
        q_mxfp4=q_mxfp4,
        q_scales=q_scales,
        query_weights=qw,
        index_k_cache=cache,
        page_table=pages,
        cache_lengths=lengths,
        active_width=active,
        output_indices=out,
        candidate_indices=None,
        candidate_lengths=None,
        candidate_output=None,
        candidate_output_lengths=None,
    )

    # 1) Legacy non-DCP call: no scores / block outputs / force_newest_rows.
    _bind_mxfp4_plan(plan, **base_kw)
    assert "output_scores" not in recorded_calls[-1][1]
    assert "output_block_indices" not in recorded_calls[-1][1]
    assert "output_block_scores" not in recorded_calls[-1][1]
    assert "force_newest_rows" not in recorded_calls[-1][1]

    # 2) DCP non-producer (L2/8/14, L24..36): plumbs output_scores only.
    _bind_mxfp4_plan(plan, **base_kw, output_scores=scores)
    assert recorded_calls[-1][1]["output_scores"] is scores
    assert "output_block_indices" not in recorded_calls[-1][1]
    assert "force_newest_rows" not in recorded_calls[-1][1]

    # 3) DCP L20 producer: plumbs output_scores + block outputs + dynamic force_newest_rows.
    _bind_mxfp4_plan(
        plan,
        **{**base_kw, "candidate_output": cands_out, "candidate_output_lengths": counts_out},
        output_scores=scores,
        output_block_indices=blk_idx,
        output_block_scores=blk_sc,
        force_newest_rows=fnr,
    )
    call = recorded_calls[-1][1]
    assert call["output_scores"] is scores
    assert call["output_block_indices"] is blk_idx
    assert call["output_block_scores"] is blk_sc
    assert call["force_newest_rows"] is fnr

    # Confirm PreparedMXFP4Indexer.__init__ & __call__ expose the new optional parameters.
    init_params = inspect.signature(PreparedMXFP4Indexer.__init__).parameters
    call_params = inspect.signature(PreparedMXFP4Indexer.__call__).parameters
    for p in (
        "output_scores",
        "output_block_indices",
        "output_block_scores",
        "force_newest_rows",
        "emit_block_outputs",
        "dynamic_force_newest",
    ):
        assert p in init_params
    for p in ("output_scores", "output_block_indices", "output_block_scores", "force_newest_rows"):
        assert p in call_params


# ---------------------------------------------------------------------------
# 6. Multi-Rank Pure-CPU End-to-End Architecture B Pipeline Parity Simulation
# ---------------------------------------------------------------------------


def test_end_to_end_cpu_dcp3_l20_to_l24_to_kv_gather_parity():
    """Full 3-rank pure-CPU simulation of L20 -> filter_expand -> L24 -> kv_gather -> MLA view parity."""
    torch.manual_seed(2026)
    world = 3
    seq_len = 900  # Spans 2 full 384-token superpages + 132-token tail (multiple 16-token chunks!)
    num_superpages = (seq_len + 383) // 384  # 3 superpages
    page_ids = [5, 2, 9]  # Non-contiguous physical page table!
    num_phys_pages = 12
    page_table = torch.tensor([page_ids], dtype=torch.int32)

    # ---- Step A: Populate single-rank reference & 3-rank DCP latent caches (ratio=1 for L20..39) ----
    # Each record has unique deterministic 288-byte payload encoding its global record ID.
    ref_latents_r1 = torch.zeros((seq_len, NVFP4_LATENT_RECORD_BYTES), dtype=torch.uint8)
    for g in range(seq_len):
        # Fill each 288-byte record with a unique byte signature derived from global index g.
        ref_latents_r1[g, 0] = g & 0xFF
        ref_latents_r1[g, 1] = (g >> 8) & 0xFF
        ref_latents_r1[g, 2:] = ((g * 37 + torch.arange(NVFP4_LATENT_RECORD_BYTES - 2)) & 0xFF).to(torch.uint8)

    rank_caches_r1 = [
        torch.zeros((num_phys_pages, 128, NVFP4_LATENT_RECORD_BYTES), dtype=torch.uint8)
        for _ in range(world)
    ]
    all_positions = torch.arange(seq_len, dtype=torch.int64)
    all_pages = page_table[0, all_positions // 384].to(torch.int64)
    for r in range(world):
        slots = dcp_local_slots(all_positions, all_pages, r, world, ratio=1)
        for g in range(seq_len):
            sl = int(slots[g].item())
            if sl >= 0:
                pg = sl // 128
                off = sl % 128
                rank_caches_r1[r][pg, off] = ref_latents_r1[g]

    # Verify every global record was written to EXACTLY ONE rank!
    written_count = sum(
        int((dcp_local_slots(all_positions, all_pages, r, world, ratio=1) >= 0).sum().item())
        for r in range(world)
    )
    assert written_count == seq_len

    # ---- Step B: Query rows (verify boundary crossing pos=15->16, plus long-context rows up to 899) ----
    query_positions = torch.tensor([14, 15, 16, 17, 450, 899], dtype=torch.int64)
    num_rows = query_positions.numel()
    # Synthetic deterministic L20 record scores [rows, seq_len] and L24 record scores [rows, seq_len].
    l20_scores = torch.randn((num_rows, seq_len), dtype=torch.float32)
    l24_scores = torch.randn((num_rows, seq_len), dtype=torch.float32)

    # Block max scores for L20 (block_size=8): num_blocks = ceil(seq_len / 8) = 113 blocks.
    # For each row i, visible length is query_positions[i] + 1.
    # In L20, the newest visible block (last_pos // 8) is force-included with +inf score.
    num_global_blocks = (seq_len + DCP_BLOCK_SIZE - 1) // DCP_BLOCK_SIZE
    k_blocks = 32  # Use K=32 blocks (256 records) to exercise real top-k pruning on 113 blocks!

    # Single-rank reference L20 top-K blocks:
    ref_top_blocks = torch.full((num_rows, k_blocks), -1, dtype=torch.int32)
    for i in range(num_rows):
        vis = int(query_positions[i].item()) + 1
        vis_blocks = (vis + DCP_BLOCK_SIZE - 1) // DCP_BLOCK_SIZE
        newest_blk = (vis - 1) // DCP_BLOCK_SIZE
        blk_sc = torch.full((vis_blocks,), float("-inf"), dtype=torch.float32)
        for b in range(vis_blocks):
            lo = b * DCP_BLOCK_SIZE
            hi = min(vis, lo + DCP_BLOCK_SIZE)
            blk_sc[b] = l20_scores[i, lo:hi].max()
        blk_sc[newest_blk] = float("inf")
        k_eff = min(k_blocks, vis_blocks)
        _, top_b = torch.topk(blk_sc, k=k_eff, largest=True, sorted=True)
        ref_top_blocks[i, :k_eff] = top_b.to(torch.int32)

    # 3-rank DCP L20 local block scoring with force_newest_rows gating:
    rank_blk_indices = []
    rank_blk_scores = []
    rank_local_lengths = []
    for r in range(world):
        fnr = dcp_force_newest_rows(query_positions, r, world)
        local_lens = dcp_local_record_counts(query_positions + 1, r, world, group_records=16)
        rank_local_lengths.append(local_lens)
        loc_blk_idx = torch.full((num_rows, k_blocks), -1, dtype=torch.int32)
        loc_blk_sc = torch.full((num_rows, k_blocks), float("-inf"), dtype=torch.float32)
        for i in range(num_rows):
            ll = int(local_lens[i].item())
            if ll <= 0:
                continue
            n_loc_blk = (ll + DCP_BLOCK_SIZE - 1) // DCP_BLOCK_SIZE
            sc_vec = torch.full((n_loc_blk,), float("-inf"), dtype=torch.float32)
            for lb in range(n_loc_blk):
                gb = int(local_to_global_dcp_index(torch.tensor([lb], dtype=torch.int32), r, world, DCP_GROUP_BLOCKS).item())
                lo = gb * DCP_BLOCK_SIZE
                hi = min(int(query_positions[i].item()) + 1, lo + DCP_BLOCK_SIZE)
                sc_vec[lb] = l20_scores[i, lo:hi].max()
            if int(fnr[i].item()) == 1:
                sc_vec[n_loc_blk - 1] = float("inf")
            k_eff = min(k_blocks, n_loc_blk)
            vals, idxs = torch.topk(sc_vec, k=k_eff, largest=True, sorted=True)
            loc_blk_idx[i, :k_eff] = idxs.to(torch.int32)
            loc_blk_sc[i, :k_eff] = vals
        rank_blk_indices.append(loc_blk_idx)
        rank_blk_scores.append(loc_blk_sc)

    merged_global_blocks = dcp_topk_merge_reference(
        rank_blk_indices, rank_blk_scores, world_size=world, group_records=DCP_GROUP_BLOCKS, topk=k_blocks,
    )

    # Assert set-equality of L20 global top-K blocks against single-rank reference for every row!
    for i in range(num_rows):
        ref_set = {int(x) for x in ref_top_blocks[i].tolist() if x >= 0}
        got_set = {int(x) for x in merged_global_blocks[i].tolist() if x >= 0}
        assert got_set == ref_set, f"L20 block mismatch on row {i}: got={got_set}, ref={ref_set}"

    # ---- Step C: filter_expand_dcp_blocks on each rank -> L24 local re-indexing -> global top-K ----
    k_l24 = 64  # Top-64 selected records from the 256 candidate records!
    # Single-rank reference L24 over the exact same global candidate blocks:
    ref_l24_selected = torch.full((num_rows, k_l24), -1, dtype=torch.int32)
    for i in range(num_rows):
        vis = int(query_positions[i].item()) + 1
        cand_recs = []
        for gb in merged_global_blocks[i].tolist():
            if gb < 0:
                continue
            lo = gb * DCP_BLOCK_SIZE
            for g in range(lo, min(vis, lo + DCP_BLOCK_SIZE)):
                cand_recs.append(g)
        cand_t = torch.tensor(cand_recs, dtype=torch.int32)
        cand_sc = l24_scores[i, cand_t.long()]
        k_eff = min(k_l24, cand_t.numel())
        _, pos = torch.topk(cand_sc, k=k_eff, largest=True, sorted=True)
        ref_l24_selected[i, :k_eff] = cand_t[pos]

    # 3-rank DCP L24 local re-indexing over filtered candidates:
    rank_l24_glob_idx = []
    rank_l24_scores = []
    total_expanded_per_row = torch.zeros(num_rows, dtype=torch.int32)
    for r in range(world):
        cands, counts = filter_expand_dcp_blocks_tensor(
            merged_global_blocks,
            torch.tensor([r], dtype=torch.int64),
            world,
            group_blocks=DCP_GROUP_BLOCKS,
            block_size=DCP_BLOCK_SIZE,
            local_lengths=rank_local_lengths[r],
        )
        total_expanded_per_row += counts
        loc_sel = torch.full((num_rows, k_l24), -1, dtype=torch.int32)
        loc_sc = torch.full((num_rows, k_l24), float("-inf"), dtype=torch.float32)
        for i in range(num_rows):
            cnt = int(counts[i].item())
            if cnt == 0:
                continue
            local_cands = cands[i, :cnt]
            global_cands = local_to_global_dcp_index(local_cands, rank=r, world_size=world, group_records=16)
            sc = l24_scores[i, global_cands.long()]
            k_eff = min(k_l24, cnt)
            vals, pos = torch.topk(sc, k=k_eff, largest=True, sorted=True)
            loc_sel[i, :k_eff] = local_cands[pos]
            loc_sc[i, :k_eff] = vals
        rank_l24_glob_idx.append(loc_sel)
        rank_l24_scores.append(loc_sc)

    # Confirm filtered candidates across the 3 ranks partition the global candidates without loss/duplication!
    for i in range(num_rows):
        vis = int(query_positions[i].item()) + 1
        expected_cands = sum(
            max(0, min(vis, (gb + 1) * DCP_BLOCK_SIZE) - gb * DCP_BLOCK_SIZE)
            for gb in merged_global_blocks[i].tolist()
            if gb >= 0
        )
        assert int(total_expanded_per_row[i].item()) == expected_cands

    merged_l24_global = dcp_topk_merge_reference(
        rank_l24_glob_idx, rank_l24_scores, world_size=world, group_records=16, topk=k_l24,
    )
    for i in range(num_rows):
        assert torch.equal(merged_l24_global[i], ref_l24_selected[i])

    # ---- Step D: Stage 1 kv_gather_reference -> as_compressed_mla_kv_view -> bit-for-bit parity ----
    # Pad merged_l24_global from k_l24=64 to topk=512 (with -1 sentinel) to test indexed_page_size=64 view!
    global_selected_512 = torch.full((num_rows, DCP_TOPK), -1, dtype=torch.int32)
    global_selected_512[:, :k_l24] = merged_l24_global

    gathered_kv, scratch_indices = kv_gather_reference(
        global_selected_512,
        rank_caches_r1,
        [page_table] * world,
        group_records=16,
        local_page_records=128,
        record_bytes=NVFP4_LATENT_RECORD_BYTES,
    )
    mla_kv_view = as_compressed_mla_kv_view(gathered_kv, indexed_page_size=DCP_GATHER_INDEXED_PAGE_SIZE)
    assert mla_kv_view.shape == (num_rows * (DCP_TOPK // 64), 64 * NVFP4_LATENT_RECORD_BYTES)
    mla_kv_pages = mla_kv_view.view(-1, 64, NVFP4_LATENT_RECORD_BYTES)

    for i in range(num_rows):
        for k in range(DCP_TOPK):
            g_id = int(global_selected_512[i, k].item())
            s_id = int(scratch_indices[i, k].item())
            if g_id < 0:
                assert s_id == -1
            else:
                pg = s_id // 64
                off = s_id % 64
                assert torch.equal(mla_kv_pages[pg, off], ref_latents_r1[g_id])

    # ---- Step E: Also verify ratio=2 (L2/8/14: group_records=8, local_page_records=64) gather parity! ----
    n_rec_r2 = seq_len // 2  # 450 compressed records
    ref_latents_r2 = torch.zeros((n_rec_r2, NVFP4_LATENT_RECORD_BYTES), dtype=torch.uint8)
    for g in range(n_rec_r2):
        ref_latents_r2[g, 0] = (g ^ 0xA5) & 0xFF
        ref_latents_r2[g, 1] = (g >> 8) & 0xFF
        ref_latents_r2[g, 2:] = ((g * 19 + torch.arange(NVFP4_LATENT_RECORD_BYTES - 2)) & 0xFF).to(torch.uint8)

    rank_caches_r2 = [
        torch.zeros((num_phys_pages, 64, NVFP4_LATENT_RECORD_BYTES), dtype=torch.uint8)
        for _ in range(world)
    ]
    odd_positions = torch.arange(1, seq_len, 2, dtype=torch.int64)  # 450 compressed-emit positions
    odd_pages = page_table[0, odd_positions // 384].to(torch.int64)
    for r in range(world):
        slots_r2 = dcp_local_slots(odd_positions, odd_pages, r, world, ratio=2)
        for g in range(n_rec_r2):
            sl = int(slots_r2[g].item())
            if sl >= 0:
                rank_caches_r2[r][sl // 64, sl % 64] = ref_latents_r2[g]

    gidx_r2 = torch.full((2, DCP_TOPK), -1, dtype=torch.int32)
    gidx_r2[0, :n_rec_r2] = torch.arange(n_rec_r2, dtype=torch.int32)
    gidx_r2[1, :100] = torch.arange(0, 400, 4, dtype=torch.int32)
    gathered_r2, scratch_r2 = kv_gather_reference(
        gidx_r2,
        rank_caches_r2,
        [page_table] * world,
        group_records=8,
        local_page_records=64,
        record_bytes=NVFP4_LATENT_RECORD_BYTES,
    )
    mla_r2_pages = as_compressed_mla_kv_view(gathered_r2, indexed_page_size=64).view(-1, 64, NVFP4_LATENT_RECORD_BYTES)
    for i in range(2):
        for k in range(DCP_TOPK):
            g_id = int(gidx_r2[i, k].item())
            s_id = int(scratch_r2[i, k].item())
            if g_id < 0:
                assert s_id == -1
            else:
                assert torch.equal(mla_r2_pages[s_id // 64, s_id % 64], ref_latents_r2[g_id])


# ---------------------------------------------------------------------------
# 7. Ping-Pong Slot Alternation & PreparedCompressedMLA indexed override
# ---------------------------------------------------------------------------


def test_ping_pong_slot_assignment_across_ds41_layers():
    # DeepSeek V4.1 40-layer schedule:
    # L0..1: SWA (ratio=0)
    # Index sources: L2, L8, L14 (ratio=2), L20, L24, L28, L32, L36 (ratio=1)
    index_sources = {2, 8, 14, 20, 24, 28, 32, 36}
    ratios = [0, 0] + [2] * 18 + [1] * 20

    active_slot = 0
    next_slot = 0
    assigned = {}
    for layer in range(40):
        if ratios[layer] == 0:
            assigned[layer] = 0
        elif layer in index_sources:
            assigned[layer] = next_slot
            active_slot = next_slot
            next_slot ^= 1
        else:
            assigned[layer] = active_slot

    # The 8 index-source layers alternate 0, 1, 0, 1, 0, 1, 0, 1!
    expected_source_slots = {2: 0, 8: 1, 14: 0, 20: 1, 24: 0, 28: 1, 32: 0, 36: 1}
    for src, slot in expected_source_slots.items():
        assert assigned[src] == slot

    # Every consumer layer inherits its preceding source layer's active slot!
    for lo, hi, slot in (
        (2, 7, 0),
        (8, 13, 1),
        (14, 19, 0),
        (20, 23, 1),
        (24, 27, 0),
        (28, 31, 1),
        (32, 35, 0),
        (36, 39, 1),
    ):
        for l in range(lo, hi + 1):
            assert assigned[l] == slot, f"layer {l}: expected slot {slot}, got {assigned[l]}"


def test_compressed_mla_supports_indexed_override():
    func_sig = inspect.signature(PreparedCompressedMLA.functional).parameters
    call_sig = inspect.signature(PreparedCompressedMLA.__call__).parameters
    assert "indexed" in func_sig
    assert "indexed" in call_sig
    assert call_sig["indexed"].default is None


# ---------------------------------------------------------------------------
# 8. Staged-Compile & Carbon Audit Regression Tests
# ---------------------------------------------------------------------------


def test_staged_geometry_layout_packs_and_unpacks_force_newest_rows():
    from hyperflare_recipes.recipes.deepseek41.staged import (
        _GeometryLayout,
        _pack_geometry,
        _unpack_geometry,
    )

    positions = [14, 15, 16, 17, 18, 19]
    page_table = [3, 7]
    meta = _make_cpu_metadata(positions, page_table)
    dev = torch.device("cpu")

    # 1) DCP=3 with ratios=(1, 2): has_force_newest_rows=True and exact tensor round-trip.
    wm_dcp = AttentionIndices(
        meta,
        mode="verify",
        tokens=len(positions),
        page_size=128 + len(positions),
        width=128,
        ratios=(1, 2),
        fuse_decode_prologue=False,
        dcp_degree=3,
        dcp_rank=torch.tensor([1], dtype=torch.int64),
    )
    geom_in = wm_dcp(meta)
    layout_dcp = _GeometryLayout.from_window_metadata(
        wm_dcp, tokens=len(positions), has_image_mask=False, device=dev,
    )
    assert layout_dcp.has_force_newest_rows is True
    specs = layout_dcp.specs()
    assert len(specs) == layout_dcp.tensor_count
    assert specs[-1].shape == (len(positions),)
    assert specs[-1].dtype == torch.int32

    packed = _pack_geometry(geom_in, None, layout_dcp)
    assert len(packed) == layout_dcp.tensor_count
    geom_out, img_out, next_pos = _unpack_geometry(packed, 0, layout_dcp)
    assert img_out is None
    assert next_pos == len(packed)
    assert geom_out.force_newest_rows is not None
    assert torch.equal(geom_out.force_newest_rows, geom_in.force_newest_rows)
    # Rank 1 owns pos=16..19 (rows 2..5) and NOT pos=14..15 (rows 0..1).
    assert geom_out.force_newest_rows.tolist() == [0, 0, 1, 1, 1, 1]

    # 2) DCP=3 encoder-only (ratios=(2,), no ratio=1): has_force_newest_rows=False.
    wm_enc = AttentionIndices(
        meta,
        mode="prefill",
        tokens=len(positions),
        page_size=128 + len(positions),
        width=128,
        ratios=(2,),
        fuse_decode_prologue=False,
        dcp_degree=3,
        dcp_rank=torch.tensor([1], dtype=torch.int64),
    )
    layout_enc = _GeometryLayout.from_window_metadata(
        wm_enc, tokens=len(positions), has_image_mask=False, device=dev,
    )
    assert layout_enc.has_force_newest_rows is False

    # 3) Non-DCP (dcp_degree=1) with ratios=(1, 2): has_force_newest_rows=False and unpacked is None.
    wm_std = AttentionIndices(
        meta,
        mode="verify",
        tokens=len(positions),
        page_size=128 + len(positions),
        width=128,
        ratios=(1, 2),
        fuse_decode_prologue=False,
        dcp_degree=1,
    )
    geom_std = wm_std(meta)
    layout_std = _GeometryLayout.from_window_metadata(
        wm_std, tokens=len(positions), has_image_mask=False, device=dev,
    )
    assert layout_std.has_force_newest_rows is False
    packed_std = _pack_geometry(geom_std, None, layout_std)
    geom_std_out, _, _ = _unpack_geometry(packed_std, 0, layout_std)
    assert geom_std_out.force_newest_rows is None


def test_staged_attention_sig_includes_dcp_enabled_and_gather_slot():
    from hyperflare_recipes.recipes.deepseek41.staged import _attention_sig

    def _mk_attn(*, dcp_enabled: bool, slot: int):
        return SimpleNamespace(
            mode="decode",
            ratio=1,
            window_page_size=128,
            global_kv=None,
            selectors=(),
            is_candidate_producer=False,
            uses_candidates=True,
            indexer_query_rows=512,
            dedup_map_indexed=False,
            mla_uses_request_page_table=False,
            mla_fuses_mxfp8_wo=False,
            mla_fused_q_rope=False,
            external_tail=True,
            split_swa_h24=False,
            concurrent_query=None,
            use_attn_micro_tiling=False,
            output_projection=None,
            dcp_enabled=dcp_enabled,
            dcp_gather_slot=slot,
        )

    a_off_0 = _mk_attn(dcp_enabled=False, slot=0)
    a_off_1 = _mk_attn(dcp_enabled=False, slot=1)
    a_on_0 = _mk_attn(dcp_enabled=True, slot=0)
    a_on_1 = _mk_attn(dcp_enabled=True, slot=1)

    # Non-DCP ignores dcp_gather_slot; DCP distinguishes both enabled flag and ping-pong slot!
    for ex_head in (False, True):
        assert _attention_sig(a_off_0, exclude_head_dependent=ex_head) == _attention_sig(
            a_off_1, exclude_head_dependent=ex_head
        )
        assert _attention_sig(a_off_0, exclude_head_dependent=ex_head) != _attention_sig(
            a_on_0, exclude_head_dependent=ex_head
        )
        assert _attention_sig(a_on_0, exclude_head_dependent=ex_head) != _attention_sig(
            a_on_1, exclude_head_dependent=ex_head
        )
        assert _attention_sig(a_on_0, exclude_head_dependent=ex_head)[-2:] == (True, 0)
        assert _attention_sig(a_on_1, exclude_head_dependent=ex_head)[-2:] == (True, 1)


def test_staged_row_shard_sel_rows_uses_half_tokens_under_dcp():
    from hyperflare_recipes.recipes.deepseek41.staged import _RowShardCarryLayout, _rs_sel_rows

    carry = _RowShardCarryLayout(
        shard_tokens=3072,
        half_tokens=9216,
        world_size=3,
        hidden=5120,
        uses_non_zero_copy_paced=False,
        device=torch.device("cpu"),
    )
    dec_std = SimpleNamespace(dcp_context=None, layers=(SimpleNamespace(attention=SimpleNamespace(dcp_enabled=False)),))
    dec_dcp_ctx = SimpleNamespace(dcp_context=object(), layers=(SimpleNamespace(attention=SimpleNamespace(dcp_enabled=False)),))
    dec_dcp_layer = SimpleNamespace(dcp_context=None, layers=(SimpleNamespace(attention=SimpleNamespace(dcp_enabled=True)),))

    assert _rs_sel_rows(dec_std, carry) == 3072
    assert _rs_sel_rows(dec_dcp_ctx, carry) == 9216
    assert _rs_sel_rows(dec_dcp_layer, carry) == 9216


def test_bootstrap_before_run_resets_dcp_next_slot_and_fallback_inf():
    bootstrap_path = (
        Path(__file__).resolve().parents[2]
        / "hyperflare_recipes"
        / "recipes"
        / "deepseek41"
        / "bootstrap.py"
    )
    src = bootstrap_path.read_text()
    assert "if tight_tp3_resident or dcp_context is not None:" in src
    assert "dcp_context.kv_gather._next_slot = 0" in src

    import b12x.attention.dsa_indexer.hierarchical_fused as hf_mod

    hf_src = Path(hf_mod.__file__).read_text()
    assert "if newest >= Int32(0) and index == newest:" in hf_src
    assert 'value = Float32(float("inf"))' in hf_src


def test_dcp_prefill_recon_constants_and_geometry_helpers():
    from hyperflare_recipes.recipes.deepseek41.dcp import (
        DCP_GATHER_MAX_ROWS,
        DCP_PREFILL_TILE_ROWS,
        DCP_RSA_TILE_ROWS,
        dcp_global_record_counts,
        dcp_recon_index_pages,
        dcp_recon_latent_pages,
    )

    assert DCP_GATHER_MAX_ROWS == 64
    assert DCP_PREFILL_TILE_ROWS == 64
    assert DCP_RSA_TILE_ROWS == 16
    assert dcp_recon_latent_pages(2730, ratio=2, world_size=3) == 8190
    assert dcp_recon_latent_pages(683, ratio=1, world_size=3) == 4098
    assert dcp_recon_index_pages(2730, world_size=3) == 8190
    pos = torch.tensor([-1, 0, 1, 2, 3, 383, 384], dtype=torch.int32)
    assert torch.equal(dcp_global_record_counts(pos, 2), torch.tensor([0, 0, 1, 1, 2, 192, 192], dtype=torch.int32))
    assert torch.equal(dcp_global_record_counts(pos, 1), torch.tensor([0, 1, 2, 3, 4, 384, 385], dtype=torch.int32))


@pytest.mark.parametrize(
    ("ratio", "record_bytes", "max_superpages", "shard_capacity"),
    [
        (2, 288, 10, 3 * 64 * 288),  # multi-chunk + remainder for r=2 latent
        (2, 68, 10, 4 * 64 * 68),    # multi-chunk + remainder for r=2 index
        (1, 288, 7, 3 * 128 * 288),  # multi-chunk + remainder for r=1 latent
        (1, 68, 7, 3 * 128 * 68),    # multi-chunk + remainder for r=1 index
    ],
)
def test_dcp_kv_reconstruct_full_and_half_b_bit_exact_parity(ratio, record_bytes, max_superpages, shard_capacity):
    from hyperflare_recipes.recipes.deepseek41.dcp import (
        LOCAL_PAGE_TOKENS,
        PreparedDCPKVReconstruct,
        dcp_local_slots,
        dcp_reconstruct_reference,
        local_page_records_for_ratio,
    )

    world = 3
    page_tokens = LOCAL_PAGE_TOKENS * world
    local_recs = local_page_records_for_ratio(ratio)
    num_phys_pages = max_superpages + 4
    torch.manual_seed(100 + ratio * 10 + record_bytes)
    # Permuted physical page table (proves pack respects indirect physical page mapping).
    perm = torch.randperm(num_phys_pages, dtype=torch.int32)[:max_superpages]
    page_table = perm.view(1, max_superpages)

    # Populate each rank's physical cache using exact dcp_local_slots mapping from global tokens.
    total_tokens = max_superpages * page_tokens
    total_recs = total_tokens // ratio
    global_records = torch.randint(0, 256, (total_recs, record_bytes), dtype=torch.uint8)
    rank_caches = [
        torch.zeros((num_phys_pages, local_recs * record_bytes), dtype=torch.uint8)
        for _ in range(world)
    ]

    def _write_record(cache_u8: torch.Tensor, phys: int, off: int, rec_u8: torch.Tensor) -> None:
        if record_bytes == 68:
            cache_u8[phys, off * 64 : (off + 1) * 64].copy_(rec_u8[:64])
            cache_u8[phys, local_recs * 64 + off * 4 : local_recs * 64 + (off + 1) * 4].copy_(rec_u8[64:68])
        else:
            cache_u8[phys, off * record_bytes : (off + 1) * record_bytes].copy_(rec_u8)

    def _flatten_dst(dst_u8: torch.Tensor) -> torch.Tensor:
        if record_bytes == 68:
            n_pages = dst_u8.shape[0]
            data = dst_u8[:, : local_recs * 64].reshape(n_pages * local_recs, 64)
            scales = dst_u8[:, local_recs * 64 :].reshape(n_pages * local_recs, 4)
            return torch.cat([data, scales], dim=-1)
        return dst_u8.view(-1, record_bytes)

    def _write_range(tok_start: int, tok_end: int) -> None:
        pos = torch.arange(tok_start, tok_end, dtype=torch.int32)
        sp = pos // page_tokens
        pages = page_table[0, sp]
        for r in range(world):
            slots = dcp_local_slots(pos, pages, r, world, ratio)
            for idx_t in range(pos.numel()):
                s = int(slots[idx_t].item())
                if s >= 0:
                    grec = int(pos[idx_t].item()) // ratio
                    phys = s // local_recs
                    off = s % local_recs
                    _write_record(rank_caches[r], phys, off, global_records[grec])

    # Simulate Half A covering first ~60% of tokens (ending at an odd token right at a superpage boundary!).
    half_a_end = min(total_tokens - 16, 4 * page_tokens - 1)  # ends at pos 383*4 + 2 = odd boundary!
    _write_range(0, half_a_end)

    class _MockAllGatherRuntime:
        def __init__(self, caches_by_rank, my_rank, cap):
            self.caches_by_rank = caches_by_rank
            self.my_rank = my_rank
            self.shard_capacity = cap
            self.world_size = len(caches_by_rank)
            self.calls = 0

        def all_gather_to_dst(self, inp, *, out, plan=None):
            del plan
            self.calls += 1
            # Gather every rank's packed shard synchronously using stored callback state.
            for r in range(self.world_size):
                out[r].copy_(self._peer_sends[r])
            return out

    # Build rank-0 reconstructor and simulate 3-rank synchronized pack -> all_gather -> uninterleave.
    reconstructors = []
    runtimes = []
    for r in range(world):
        rt = _MockAllGatherRuntime(rank_caches, r, shard_capacity)
        runtimes.append(rt)
        reconstructors.append(
            PreparedDCPKVReconstruct(
                max_superpages=max_superpages,
                ratio=ratio,
                record_bytes=record_bytes,
                world_size=world,
                runtime=rt,
                session=None,
                coordinator=None,
                name=f"test_recon_r{r}",
                device=torch.device("cpu"),
                half_tokens=2 * page_tokens,
            )
        )

    def _run_all_ranks_full(positions, dsts):
        # Execute chunk-by-chunk across all 3 ranks so mock all_gather exchanges exact rank shards.
        rec0 = reconstructors[0]
        has_live = (positions >= 0).any()
        max_pos = positions.clamp_min(0).to(torch.int64).amax()
        end_sp = torch.where(
            has_live,
            (torch.div(max_pos, page_tokens, rounding_mode="trunc") + 1).clamp(0, max_superpages),
            torch.zeros((), dtype=torch.int64),
        ).to(torch.int32).view(1)
        start_sp = torch.zeros((1,), dtype=torch.int32)
        from hyperflare_recipes.recipes.deepseek41.dcp import _dcp_pack_pages_cpu

        for base_sp, n_sp in rec0.full_chunks:
            sends = []
            for r in range(world):
                s = torch.zeros((n_sp, rec0.local_page_bytes), dtype=torch.uint8)
                _dcp_pack_pages_cpu(
                    rank_caches[r], page_table, s, start_sp, end_sp,
                    base_offset=base_sp, max_superpages=max_superpages,
                )
                sends.append(s.view(torch.bfloat16))
            for r in range(world):
                runtimes[r]._peer_sends = sends
        # Now run full reconstruct_full on rank 0 (single-chunk mock exchange via per-call queue).
        # To support multi-chunk cleanly, queue peer sends per chunk call!
        chunk_sends = []
        end_sp_i = int(end_sp.item())
        for base_sp, n_sp in rec0.full_chunks:
            active_n = max(0, min(n_sp, end_sp_i - base_sp))
            sends = []
            for r in range(world):
                s = torch.zeros((n_sp, rec0.local_page_bytes), dtype=torch.uint8)
                _dcp_pack_pages_cpu(
                    rank_caches[r], page_table, s, start_sp, end_sp,
                    base_offset=base_sp, max_superpages=max_superpages,
                )
                sends.append(s.view(torch.bfloat16))
            chunk_sends.append((active_n, sends))

        def _make_queued_ag(rt_obj, queue):
            idx_box = [0]
            def _ag(inp, *, out, plan=None):
                del plan
                active_n, sends = queue[idx_box[0]]
                idx_box[0] += 1
                if active_n > 0:
                    assert torch.equal(
                        inp.view(torch.uint8)[:active_n], sends[rt_obj.my_rank].view(torch.uint8)[:active_n]
                    )
                for rr in range(world):
                    out[rr].copy_(sends[rr])
                return out
            return _ag

        for r in range(world):
            runtimes[r].all_gather_to_dst = _make_queued_ag(runtimes[r], chunk_sends)
            reconstructors[r].reconstruct_full(rank_caches[r], page_table, positions, dsts[r])

    dsts = [torch.zeros(reconstructors[0].dst_shape, dtype=torch.uint8) for _ in range(world)]
    pos_a = torch.cat([torch.arange(0, half_a_end, dtype=torch.int32), torch.full((17,), -1, dtype=torch.int32)])
    _run_all_ranks_full(pos_a, dsts)

    active_sp_a = (half_a_end - 1) // page_tokens + 1
    ref_a = dcp_reconstruct_reference(
        rank_caches, page_table, ratio=ratio, record_bytes=record_bytes,
        max_superpages=max_superpages, active_superpages=active_sp_a,
    )
    active_recs_a = half_a_end // ratio
    for r in range(world):
        assert torch.equal(dsts[r], ref_a)
        assert torch.equal(_flatten_dst(dsts[r])[:active_recs_a], global_records[:active_recs_a])

    # Now simulate Half B writing new tokens crossing superpage boundary into the SAME dsts!
    half_b_end = min(total_tokens, half_a_end + 2 * page_tokens)
    _write_range(half_a_end, half_b_end)
    pos_b = torch.cat([torch.arange(half_a_end, half_b_end, dtype=torch.int32), torch.full((11,), -1, dtype=torch.int32)])
    # Compute exact Half B window sends for all 3 ranks.
    from hyperflare_recipes.recipes.deepseek41.dcp import _dcp_pack_pages_cpu

    rec0 = reconstructors[0]
    live_b = pos_b >= 0
    min_pos_b = torch.where(live_b, pos_b.to(torch.int64), torch.full_like(pos_b, 1 << 30, dtype=torch.int64)).amin()
    max_pos_b = pos_b.clamp_min(0).to(torch.int64).amax()
    start_sp_b = torch.div((min_pos_b - 1).clamp_min(0), page_tokens, rounding_mode="trunc").clamp(
        0, max_superpages - rec0.half_b_sp
    ).to(torch.int32).view(1)
    end_sp_b = (torch.div(max_pos_b, page_tokens, rounding_mode="trunc") + 1).clamp(0, max_superpages).to(torch.int32).view(1)
    start_sp_b_i = int(start_sp_b.item())
    end_sp_b_i = int(end_sp_b.item())
    chunk_sends_b = []
    for base_off, n_sp in rec0.half_b_chunks:
        active_b_n = max(0, min(n_sp, end_sp_b_i - (start_sp_b_i + base_off)))
        sends_b = []
        for r in range(world):
            s = torch.zeros((n_sp, rec0.local_page_bytes), dtype=torch.uint8)
            _dcp_pack_pages_cpu(
                rank_caches[r], page_table, s, start_sp_b, end_sp_b,
                base_offset=base_off, max_superpages=max_superpages,
            )
            sends_b.append(s.view(torch.bfloat16))
        chunk_sends_b.append((active_b_n, sends_b))
    for r in range(world):
        hb_idx = [0]

        def _ag_b(inp, *, out, plan=None, _r=r, _idx=hb_idx):
            del plan
            active_n, sends_c = chunk_sends_b[_idx[0]]
            _idx[0] += 1
            if active_n > 0:
                assert torch.equal(inp.view(torch.uint8)[:active_n], sends_c[_r].view(torch.uint8)[:active_n])
            for rr in range(world):
                out[rr].copy_(sends_c[rr])
            return out

        runtimes[r].all_gather_to_dst = _ag_b
        reconstructors[r].reconstruct_half_b(rank_caches[r], page_table, pos_b, dsts[r])

    active_sp_b = (half_b_end - 1) // page_tokens + 1
    ref_b = dcp_reconstruct_reference(
        rank_caches, page_table, ratio=ratio, record_bytes=record_bytes,
        max_superpages=max_superpages, active_superpages=active_sp_b,
    )
    active_recs_b = half_b_end // ratio
    for r in range(world):
        assert torch.equal(dsts[r], ref_b)
        assert torch.equal(_flatten_dst(dsts[r])[:active_recs_b], global_records[:active_recs_b])


def test_staged_row_shard_sel_rows_reverts_to_shard_tokens_under_dcp_recon():
    from hyperflare_recipes.recipes.deepseek41.staged import _RowShardCarryLayout, _rs_sel_rows

    carry = _RowShardCarryLayout(
        shard_tokens=3072,
        half_tokens=9216,
        world_size=3,
        hidden=5120,
        uses_non_zero_copy_paced=False,
        device=torch.device("cpu"),
    )
    dec_recon = SimpleNamespace(
        dcp_context=object(),
        layers=(SimpleNamespace(attention=SimpleNamespace(dcp_enabled=True, dcp_prefill_recon=True)),),
    )
    assert _rs_sel_rows(dec_recon, carry) == 3072


def test_filter_expand_dcp_blocks_prefix_sum_and_triton_parity():
    from hyperflare_recipes.recipes.deepseek41.dcp import (
        DCP_BLOCK_SIZE,
        DCP_GROUP_BLOCKS,
        _dcp_filter_expand_compact_kernel,
        _filter_expand_dcp_blocks_prefix_sum_ref,
        filter_expand_dcp_blocks,
        filter_expand_dcp_blocks_tensor,
    )

    torch.manual_seed(777)
    rows, num_blocks, world = 7, 300, 3
    gbi = torch.randint(-6, 150, (rows, num_blocks), dtype=torch.int32)
    gbi[0, :] = -1  # all invalid
    gbi[1, :40] = torch.arange(40, dtype=torch.int32)  # dense ascending
    gbi[2, :20] = torch.tensor([0, 0, 1, 2, 2, -1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, -1, 13, 14, 15], dtype=torch.int32)  # ties/dups
    local_lens = torch.tensor([0, 37, 13, 1, 10000, 8 * 15 + 5, 8 * 2], dtype=torch.int32)

    assert _dcp_filter_expand_compact_kernel is not None
    for r in range(world):
        rank_t = torch.tensor([r], dtype=torch.int64)
        for ll in (None, local_lens):
            out_b12x, cnt_b12x = filter_expand_dcp_blocks(
                gbi, r, world, DCP_GROUP_BLOCKS, block_size=DCP_BLOCK_SIZE, local_lengths=ll, compact=True
            )
            out_t, cnt_t = filter_expand_dcp_blocks_tensor(
                gbi, rank_t, world, DCP_GROUP_BLOCKS, block_size=DCP_BLOCK_SIZE, local_lengths=ll
            )
            out_ps, cnt_ps = _filter_expand_dcp_blocks_prefix_sum_ref(
                gbi, rank_t, world, DCP_GROUP_BLOCKS, block_size=DCP_BLOCK_SIZE, local_lengths=ll
            )
            assert torch.equal(out_t, out_b12x)
            assert torch.equal(cnt_t, cnt_b12x)
            assert torch.equal(out_ps, out_b12x)
            assert torch.equal(cnt_ps, cnt_b12x)
            if torch.cuda.is_available():
                gbi_c = gbi.cuda()
                ll_c = None if ll is None else ll.cuda()
                out_g, cnt_g = filter_expand_dcp_blocks_tensor(
                    gbi_c, rank_t.cuda(), world, DCP_GROUP_BLOCKS, block_size=DCP_BLOCK_SIZE, local_lengths=ll_c
                )
                assert torch.equal(out_g.cpu(), out_b12x)
                assert torch.equal(cnt_g.cpu(), cnt_b12x)


@pytest.mark.parametrize(("ratio", "record_bytes", "half_sp_tokens"), [(2, 288, 3), (1, 68, 4)])
def test_dcp_kv_reconstruct_half_b_multi_chunk_bit_exact(ratio, record_bytes, half_sp_tokens):
    from hyperflare_recipes.recipes.deepseek41.dcp import (
        LOCAL_PAGE_TOKENS,
        PreparedDCPKVReconstruct,
        _dcp_pack_pages_cpu,
        dcp_local_slots,
        dcp_reconstruct_reference,
        local_page_records_for_ratio,
    )

    world = 3
    page_tokens = LOCAL_PAGE_TOKENS * world
    local_recs = local_page_records_for_ratio(ratio)
    local_page_bytes = local_recs * record_bytes
    max_superpages = 9
    # Force chunk_sp == 2 while half_b_sp == half_sp_tokens + 2 >= 5 (3 chunks including remainder!).
    shard_cap = 2 * local_page_bytes
    torch.manual_seed(909 + ratio * 17 + record_bytes)
    page_table = torch.randperm(max_superpages + 3, dtype=torch.int32)[:max_superpages].view(1, max_superpages)
    total_tokens = max_superpages * page_tokens
    global_records = torch.randint(0, 256, (total_tokens // ratio, record_bytes), dtype=torch.uint8)
    rank_caches = [torch.zeros((max_superpages + 3, local_page_bytes), dtype=torch.uint8) for _ in range(world)]

    def _write_record(cache_u8: torch.Tensor, phys: int, off: int, rec_u8: torch.Tensor) -> None:
        if record_bytes == 68:
            cache_u8[phys, off * 64 : (off + 1) * 64].copy_(rec_u8[:64])
            cache_u8[phys, local_recs * 64 + off * 4 : local_recs * 64 + (off + 1) * 4].copy_(rec_u8[64:68])
        else:
            cache_u8[phys, off * record_bytes : (off + 1) * record_bytes].copy_(rec_u8)

    def _flatten_dst(dst_u8: torch.Tensor) -> torch.Tensor:
        if record_bytes == 68:
            n_pages = dst_u8.shape[0]
            data = dst_u8[:, : local_recs * 64].reshape(n_pages * local_recs, 64)
            scales = dst_u8[:, local_recs * 64 :].reshape(n_pages * local_recs, 4)
            return torch.cat([data, scales], dim=-1)
        return dst_u8.view(-1, record_bytes)

    def _write_range(tok_start: int, tok_end: int) -> None:
        pos = torch.arange(tok_start, tok_end, dtype=torch.int32)
        pages = page_table[0, pos // page_tokens]
        for r in range(world):
            slots = dcp_local_slots(pos, pages, r, world, ratio)
            for i in range(pos.numel()):
                s = int(slots[i].item())
                if s >= 0:
                    grec = int(pos[i].item()) // ratio
                    phys, off = s // local_recs, s % local_recs
                    _write_record(rank_caches[r], phys, off, global_records[grec])

    half_a_end = 3 * page_tokens - 1
    _write_range(0, half_a_end)

    class _Rt:
        def __init__(self, r):
            self.my_rank = r
            self.shard_capacity = shard_cap
            self.world_size = world
            self.all_gather_to_dst = None

    runtimes = [_Rt(r) for r in range(world)]
    recons = [
        PreparedDCPKVReconstruct(
            max_superpages=max_superpages,
            ratio=ratio,
            record_bytes=record_bytes,
            world_size=world,
            runtime=runtimes[r],
            session=None,
            coordinator=None,
            name=f"mc_hb_r{r}",
            device=torch.device("cpu"),
            half_tokens=half_sp_tokens * page_tokens,
        )
        for r in range(world)
    ]
    assert len(recons[0].half_b_chunks) >= 3
    assert all(n <= 2 for _, n in recons[0].half_b_chunks)

    # Seed dsts with Half A reference, then run multi-chunk Half B update.
    ref_a = dcp_reconstruct_reference(
        rank_caches, page_table, ratio=ratio, record_bytes=record_bytes,
        max_superpages=max_superpages, active_superpages=(half_a_end - 1) // page_tokens + 1,
    )
    dsts = [ref_a.clone() for _ in range(world)]

    half_b_end = min(total_tokens, half_a_end + half_sp_tokens * page_tokens)
    _write_range(half_a_end, half_b_end)
    pos_b = torch.arange(half_a_end, half_b_end, dtype=torch.int32)
    min_pos_b = pos_b.to(torch.int64).amin()
    max_pos_b = pos_b.to(torch.int64).amax()
    start_sp_b = torch.div((min_pos_b - 1).clamp_min(0), page_tokens, rounding_mode="trunc").clamp(
        0, max_superpages - recons[0].half_b_sp
    ).to(torch.int32).view(1)
    end_sp_b = (torch.div(max_pos_b, page_tokens, rounding_mode="trunc") + 1).clamp(0, max_superpages).to(torch.int32).view(1)

    chunk_queue = []
    for base_off, n_sp in recons[0].half_b_chunks:
        sends = []
        for r in range(world):
            s = torch.zeros((n_sp, local_page_bytes), dtype=torch.uint8)
            _dcp_pack_pages_cpu(
                rank_caches[r], page_table, s, start_sp_b, end_sp_b,
                base_offset=base_off, max_superpages=max_superpages,
            )
            sends.append(s.view(torch.bfloat16))
        chunk_queue.append(sends)

    for r in range(world):
        call_idx = [0]

        def _ag(inp, *, out, plan=None, _ci=call_idx):
            del inp, plan
            sends = chunk_queue[_ci[0]]
            _ci[0] += 1
            for rr in range(world):
                out[rr].copy_(sends[rr])
            return out

        runtimes[r].all_gather_to_dst = _ag
        recons[r].reconstruct_half_b(rank_caches[r], page_table, pos_b, dsts[r])
        assert call_idx[0] == len(recons[0].half_b_chunks)

    ref_b = dcp_reconstruct_reference(
        rank_caches, page_table, ratio=ratio, record_bytes=record_bytes,
        max_superpages=max_superpages, active_superpages=(half_b_end - 1) // page_tokens + 1,
    )
    active_recs_b = half_b_end // ratio
    for r in range(world):
        assert torch.equal(dsts[r], ref_b)
        assert torch.equal(_flatten_dst(dsts[r])[:active_recs_b], global_records[:active_recs_b])


def test_staged_dcp_recon_kv_and_idx_plumbing():
    from hyperflare_recipes.recipes.deepseek41.staged import (
        _CarryLayout,
        _GeometryLayout,
        _MetadataLayout,
        _RowShardCarryLayout,
        _RowShardLayerStage,
        _StandardLayerStage,
    )

    dev = torch.device("cpu")
    tokens = 4
    cl = _CarryLayout(
        tokens=tokens,
        hidden=8,
        has_mhc4=False,
        has_deferred5=False,
        has_mega_pn=False,
        qkv_dense_layout=None,
        device=dev,
    )
    ml = _MetadataLayout(
        tokens=tokens,
        rows=1,
        blocks=4,
        samples=1,
        max_query_tokens=4,
        has_rotary_positions=False,
        has_steering_scale=False,
        device=dev,
    )
    gl = _GeometryLayout(
        tokens=tokens,
        width=4,
        window_page_size=128,
        ratio_ids=(),
        packed_angle_keys=(),
        alias_r1_to_r0=False,
        angles_realized=False,
        has_image_mask=False,
        device=dev,
        has_force_newest_rows=False,
    )

    captured = {}

    class _SpyLayer:
        def __init__(self, ratio: int, latent_pages: int):
            self.attention = SimpleNamespace(
                dcp_prefill_recon=True,
                dcp_recon_latent_pages=latent_pages,
                ratio=ratio,
            )

        def __call__(self, incoming, pre_mix, metadata, indices, selection, **kw):
            captured["kw"] = kw
            return incoming, pre_mix, None, selection

    kv_buf = torch.zeros((12, 64 * 288), dtype=torch.uint8)
    idx_buf = torch.zeros((6, 128 * 68), dtype=torch.uint8)

    # Ratio=1 layer receives sliced dcp_recon_kv AND dcp_recon_index.
    for ratio, latent_pages, expect_idx in ((1, 8, True), (2, 12, False)):
        captured.clear()
        stage = _StandardLayerStage(
            _SpyLayer(ratio, latent_pages),
            carry_layout=cl,
            meta_layout=ml,
            geom_layout=gl,
            in_mode="single",
            out_mode="single",
            has_selection=False,
            has_candidates=False,
            has_staging=False,
            has_mma_pads_slot=False,
            mma_pads_const=None,
            mma_pads_count=0,
            has_mega_ws_slot=False,
            has_dcp_recon_kv_slot=True,
            has_dcp_recon_idx_slot=True,
            is_aux=False,
            is_deferred_aux=False,
            fused_feedback=False,
            has_suffix_live=False,
            is_verify_r2_comp=False,
            has_engram_proj_in=False,
            has_engram_s1_in=False,
            has_engram_s1_out=False,
            has_engram_proj_out=False,
        )
        args = [
            *cl.allocate(dev),
            *cl.allocate(dev),
            *[torch.zeros(s.shape, dtype=s.dtype, device=dev) for s in ml.specs()],
            *[torch.zeros(s.shape, dtype=s.dtype, device=dev) for s in gl.specs()],
            kv_buf,
            idx_buf,
        ]
        stage(*args)
        assert captured["kw"]["dcp_recon_kv"].shape == (latent_pages, 64 * 288)
        if expect_idx:
            assert captured["kw"]["dcp_recon_index"] is idx_buf
        else:
            assert "dcp_recon_index" not in captured["kw"]

    # RowShardLayerStage also unpacks and forwards both rs_dcp_kv and rs_dcp_idx.
    rs_cl = _RowShardCarryLayout(
        shard_tokens=2, half_tokens=6, world_size=3, hidden=8, uses_non_zero_copy_paced=False, device=dev
    )
    captured.clear()
    rs_stage = _RowShardLayerStage(
        _SpyLayer(1, 8),
        bound_wg=None,
        prev_cr_mlp_1a=None,
        prev_cr_mlp_1b=None,
        rs_carry_layout=rs_cl,
        meta_layout=ml,
        geom_layout=gl,
        shard_layout=None,
        in_mode="rs_two",
        out_mode="rs_two",
        prev_defer_mlp_b=False,
        prev_pace_mlp_b=False,
        prev_pace_mlp_b_zero_copy=False,
        has_wg=False,
        wg_has_woa_slots=False,
        has_next_wg=False,
        has_early_woa_in=False,
        cur_woa_waited=False,
        early_woa_out=False,
        eng_l1_layout=None,
        has_dcp_recon_kv=True,
        has_dcp_recon_idx=True,
    )
    rs_args = [
        *[torch.zeros(s.shape, dtype=s.dtype, device=dev) for s in rs_cl.specs()],
        *[torch.zeros(s.shape, dtype=s.dtype, device=dev) for s in ml.specs()],
        *[torch.zeros(s.shape, dtype=s.dtype, device=dev) for s in gl.specs()],
        torch.zeros((2, 512), dtype=torch.int32),
        torch.zeros((2, 512), dtype=torch.int32),
        kv_buf,
        idx_buf,
    ]
    rs_stage(*rs_args)
    assert captured["kw"]["dcp_recon_kv"].shape == (8, 64 * 288)
    assert captured["kw"]["dcp_recon_index"] is idx_buf


def test_tp4_dcp2_and_dcp4_subgroup_contracts():
    from hyperflare_recipes.recipes.deepseek41.dcp import (
        DCPShards,
        dcp_recon_latent_pages,
        dcp_recon_r1_max_superpages,
    )
    from hyperflare_recipes.recipes.deepseek41.attention import AttentionIndices

    sm120_3 = tuple(SimpleNamespace(capability=(12, 0), total_bytes=96 << 30) for _ in range(3))
    sm120_4 = tuple(SimpleNamespace(capability=(12, 0), total_bytes=96 << 30) for _ in range(4))
    ctx3 = ParameterContext(world_size=3, gpus=sm120_3)
    ctx4 = ParameterContext(world_size=4, gpus=sm120_4)

    # TP=4 with --dcp-degree 2 (paired {0,1} and {2,3} subgroups)
    p_dcp2 = DeepSeek41Parameters(dcp_degree=2)
    assert p_dcp2.dcp_enabled is True
    assert p_dcp2.effective_dcp_degree(4) == 2
    assert p_dcp2.adjust_page_tokens(128, ctx4) == 256
    assert p_dcp2.adjust_context(1048576, ctx4) == 1048576
    assert p_dcp2.filter_world_sizes((1, 2, 3, 4, 6), ctx4) == (4,)
    p_dcp2.validate(ctx4)

    # Reject --dcp-degree 2 on TP=3 (2 does not divide 3).
    with pytest.raises((UsageError, ValueError), match="divide TP world size"):
        p_dcp2.validate(ctx3)

    # PreparationConfig + Policy for TP=4 DCP=2 and TP=4 DCP=4
    cfg4_d2 = PreparationConfig(
        parameters=DeepSeek41Parameters(dcp_degree=2, prefill_chunk=4096),
        devices=(0, 1, 2, 3),
        context=1048576,
    )
    assert cfg4_d2.dcp is True
    assert cfg4_d2.dcp_degree == 2
    assert cfg4_d2.page_tokens == 256
    assert cfg4_d2.policy.dcp_degree == 2
    assert cfg4_d2.policy.prefill.staged_row_shard_max_tokens == 0

    cfg4_d4 = PreparationConfig(
        parameters=DeepSeek41Parameters(dcp_degree=4, prefill_chunk=4096),
        devices=(0, 1, 2, 3),
        context=1048576,
    )
    assert cfg4_d4.dcp_degree == 4
    assert cfg4_d4.page_tokens == 512
    assert cfg4_d4.policy.dcp_degree == 4

    # DCPShards subgroup rank tensors (rank-agnostic identical shapes across all 4 TP ranks)
    dev = torch.device("cpu")
    for gr in range(4):
        s = DCPShards.on(gr % 2, 2, dev, global_rank=gr, tp_world=4)
        assert s.rank == gr % 2
        assert s.world == 2
        assert s.index.tolist() == [gr % 2]
        assert s.group_ranks.tolist() == ([0, 1] if gr < 2 else [2, 3])

    # Recon superpage caps (~72 MiB latent <= 262K ctx) and latent page divisibility
    assert dcp_recon_r1_max_superpages(2) == 1024
    assert dcp_recon_r1_max_superpages(3) == 683
    assert dcp_recon_r1_max_superpages(4) == 512
    assert dcp_recon_latent_pages(1024, 1, 2) == 4096
    assert dcp_recon_latent_pages(512, 1, 4) == 4096
    assert dcp_recon_latent_pages(2048, 2, 4) == 8192

    # AttentionIndices accepts dcp_degree in (1, 2, 3, 4)
    dummy_meta = SimpleNamespace(
        positions=torch.zeros(4, dtype=torch.int32),
        page_table=torch.zeros((1, 4), dtype=torch.int32),
        lengths=torch.zeros(1, dtype=torch.int32),
        starts=torch.zeros(1, dtype=torch.int32),
        requests=torch.zeros(4, dtype=torch.int32),
        window_slots=torch.zeros(4, dtype=torch.int32),
        max_query_tokens=4,
    )
    for deg in (2, 3, 4):
        idx = AttentionIndices(
            dummy_meta,
            mode="decode",
            tokens=4,
            page_size=128,
            width=128,
            ratios=(1, 2),
            dcp_degree=deg,
            dcp_rank=torch.tensor([0], dtype=torch.int64),
        )
        assert idx.dcp_degree == deg

    # Verify resolve_policy honors --dcp-degree 2 BOTH with and without --dcp (Carbon HIGH #1).
    pol_only_deg2 = DeepSeek41Parameters(dcp_degree=2).resolve_policy(ctx4)
    assert pol_only_deg2.dcp_degree == 2
    assert pol_only_deg2.prefill.staged_row_shard_max_tokens == 0
    pol_both_deg2 = DeepSeek41Parameters(dcp=True, dcp_degree=2).resolve_policy(ctx4)
    assert pol_both_deg2.dcp_degree == 2
    pol_dcp4 = DeepSeek41Parameters(dcp=True).resolve_policy(ctx4)
    assert pol_dcp4.dcp_degree == 4
    assert pol_dcp4.prefill.staged_row_shard_max_tokens == 0

    # Simulated 4-rank end-to-end oracle across TP=4 DCP=2 ({0,1}/{2,3}) and TP=4 DCP=4:
    # verify every global position maps to exact owner rank & unique local slot, and that
    # ranks 2 & 3 in TP=4 DCP=2 slice their own [2, 3] RSA shards in _dcp_run_tiled_mla.
    from hyperflare_recipes.recipes.deepseek41.dcp import (
        dcp_local_record_counts,
        dcp_local_slots,
        group_records_for_ratio,
    )

    for deg in (2, 4):
        pt_toks = 128 * deg
        num_sp = 3
        total_toks = num_sp * pt_toks
        for ratio in (1, 2):
            pos = torch.arange(total_toks, dtype=torch.int32)
            pages = pos // pt_toks
            g_rec = group_records_for_ratio(ratio)
            # Check all ranks in each DCP subgroup partition [0..total_toks//ratio) bijectively
            for subgroup_base in range(0, 4, deg):
                seen_global = {}
                for local_r in range(deg):
                    slots = dcp_local_slots(pos, pages, local_r, deg, ratio)
                    valid_mask = slots >= 0
                    valid_pos = pos[valid_mask]
                    valid_slots = slots[valid_mask]
                    # For ratio=2, adjacent token pairs (2k, 2k+1) share one compressed record slot k.
                    assert valid_slots.numel() == total_toks // deg
                    assert torch.unique(valid_slots).numel() == total_toks // (deg * ratio)
                    assert int(valid_slots.max()) == num_sp * (128 // ratio) - 1
                    for p_i in valid_pos.tolist():
                        rec_id = p_i // ratio
                        owner = subgroup_base + local_r
                        if rec_id in seen_global:
                            assert seen_global[rec_id] == owner
                        else:
                            seen_global[rec_id] = owner
                assert len(seen_global) == total_toks // ratio
            # Verify dcp_local_record_counts sums across subgroup to exact global record count
            g_len = torch.tensor([total_toks // ratio], dtype=torch.int32)
            tot_local = sum(
                int(dcp_local_record_counts(g_len, r, deg, g_rec).item()) for r in range(deg)
            )
            assert tot_local == total_toks // ratio

    # Verify rank-agnostic group_ranks slicing for TP=4 DCP=2 RSA fallback on all 4 ranks (Carbon BLOCKER #3)
    tp_world, deg, shard_rows, tile = 4, 2, 32, 16
    global_sel = torch.arange(tp_world * shard_rows * 512, dtype=torch.int32).view(tp_world * shard_rows, 512)
    for gr in range(tp_world):
        shards = DCPShards.on(gr % deg, deg, dev, global_rank=gr, tp_world=tp_world)
        tile_gidx = (
            global_sel.view(tp_world, shard_rows, 512)[:, 0:tile]
            .index_select(0, shards.group_ranks)
            .reshape(deg * tile, 512)
        )
        my_gidx = torch.index_select(tile_gidx.view(deg, tile, 512), 0, shards.index).squeeze(0)
        expected = global_sel[gr * shard_rows : gr * shard_rows + tile]
        assert torch.equal(my_gidx, expected), f"TP=4 DCP=2 RSA slice mismatch on global rank {gr}"


def test_tp2_dcp2_all_modes_policy_and_geometry():
    """Verify TP=2 DCP=2 across MXFP4 tiered_offload, TrellisMX (resident/offload), and EXL3."""
    from hyperflare_recipes.recipes.deepseek41.dcp import (
        DCPShards,
        dcp_local_record_counts,
        dcp_local_slots,
        dcp_recon_r1_max_superpages,
        group_records_for_ratio,
        page_tokens_for_dcp,
    )
    from hyperflare_recipes.recipes.deepseek41.tp3_policy import DeepSeek41TP3Policy

    assert page_tokens_for_dcp(2) == 256
    assert dcp_recon_r1_max_superpages(2) == 1024

    for mode_kw in (
        dict(tiered_offload=True),
        dict(trellismx=True),
        dict(trellismx=True, tiered_offload=True),
        dict(is_exl3=True),
    ):
        pol = DeepSeek41TP3Policy.resolve(
            world_size=2,
            prefill_chunk_size=16384,
            row_shard_prefill=True,
            row_shard_attention=True,
            packed_prefill=True,
            vocabulary_parallel_sampling=True,
            dcp=True,
            dcp_degree=2,
            **mode_kw,
        )
        assert pol.dcp_degree == 2, f"Expected dcp_degree=2 for {mode_kw}"
        assert pol.prefill.staged_row_shard_max_tokens == 0, (
            f"Expected staged_row_shard_max_tokens=0 under DCP=2 for {mode_kw}, "
            f"got {pol.prefill.staged_row_shard_max_tokens}"
        )

    # Verify 2-rank bijection for both ratio=1 and ratio=2
    dev = torch.device("cpu")
    num_sp = 4
    total_toks = num_sp * 256
    pos = torch.arange(total_toks, dtype=torch.int32)
    pages = pos // 256
    for ratio in (1, 2):
        g_rec = group_records_for_ratio(ratio)
        seen = {}
        for r in range(2):
            shards = DCPShards.on(r, 2, dev, global_rank=r, tp_world=2)
            assert int(shards.index.item()) == r
            assert shards.group_ranks is None
            slots = dcp_local_slots(pos, pages, r, 2, ratio)
            valid = slots >= 0
            assert int(valid.sum().item()) == total_toks // 2
            for p_i in pos[valid].tolist():
                seen[p_i // ratio] = r
        assert len(seen) == total_toks // ratio
        g_len = torch.tensor([total_toks // ratio], dtype=torch.int32)
        assert sum(int(dcp_local_record_counts(g_len, r, 2, g_rec).item()) for r in range(2)) == total_toks // ratio


def test_suffix128_tiled_follower_gather_reuse_and_fallback():
    """Target A2: suffix128 persists non-identity contiguous-packed scratch_indices in DCPContext
    slots (0, 1) on source layers (L20/24/28/32/36) and reads them directly on followers (10 gathers
    on L20..L39 vs 40, zero follower torch.where), while tokens=192 falls back to normal gathers."""
    from hyperflare_recipes.recipes.deepseek41.attention import PreparedAttention
    from hyperflare_recipes.recipes.deepseek41.dcp import (
        DCP_GATHER_INDEXED_PAGE_SIZE,
        DCP_PREFILL_TILE_ROWS,
        NVFP4_LATENT_RECORD_BYTES,
        dcp_tile_rows,
    )
    from hyperflare_recipes.recipes.deepseek41.staged import _attention_sig

    slot_views = (
        torch.full((64 * 8, DCP_GATHER_INDEXED_PAGE_SIZE * NVFP4_LATENT_RECORD_BYTES), 0x11, dtype=torch.uint8),
        torch.full((64 * 8, DCP_GATHER_INDEXED_PAGE_SIZE * NVFP4_LATENT_RECORD_BYTES), 0x22, dtype=torch.uint8),
    )

    def _run_l20_l39(tokens: int) -> tuple[int, list[tuple[int, int, torch.Tensor, torch.Tensor]]]:
        tile = dcp_tile_rows(tokens, DCP_PREFILL_TILE_ROWS)
        gather_count = 0
        mla_calls: list[tuple[int, int, torch.Tensor, torch.Tensor]] = []
        source_layers = {20, 24, 28, 32, 36}
        # Shared persistent [2, tile, 512] int32 tile_scratch_indices buffer (256 KiB on DCPContext).
        persistent_tile_idx = torch.full((2, tile, 512), -99, dtype=torch.int32)
        global_selected = torch.randint(-1, 500, (tokens, 512), dtype=torch.int32)
        query_block = torch.zeros((tokens, 4, 8), dtype=torch.bfloat16)
        win_idx = torch.zeros((tokens, 1), dtype=torch.int32)
        win_len = torch.ones((tokens,), dtype=torch.int32)
        idx_len = torch.full((tokens,), 512, dtype=torch.int32)
        metadata = SimpleNamespace(
            page_table=torch.zeros((1, 4), dtype=torch.int32),
            requests=torch.zeros((tokens,), dtype=torch.int32),
        )

        can_persist = tokens <= 2 * tile
        persist_views = (persistent_tile_idx[0], persistent_tile_idx[1]) if can_persist else None

        for layer_idx in range(20, 40):
            is_source = layer_idx in source_layers
            reuse = (not is_source) and can_persist
            # Simulate Builder B's contiguous-packed non-identity remapped scratch_indices!
            layer_seed = layer_idx * 1000

            def _make_gather(slot: int, _seed: int = layer_seed):
                def _gather(gidx, cache, pt, *, request_ids=None, scratch_indices=None, dependencies=()):
                    nonlocal gather_count
                    gather_count += 1
                    # Non-identity rank-packed permutation (reversed/shifted slots per row, -1 for padding).
                    remapped = torch.where(
                        gidx >= 0,
                        (torch.arange(tile * 512, dtype=torch.int32).flip(0).view(tile, 512) + _seed) % (tile * 512),
                        -1,
                    )
                    if scratch_indices is not None:
                        scratch_indices.copy_(remapped)
                        return slot_views[slot], scratch_indices
                    return slot_views[slot], remapped
                return _gather

            def _make_attn(l_idx: int):
                def _attn(q, wi, wl, *, indexed, indexed_indices, indexed_lengths, page_table, window):
                    mla_calls.append((l_idx, int(q.shape[0]), indexed, indexed_indices.clone()))
                    return torch.zeros_like(q)
                return _attn

            fake_attn = SimpleNamespace(
                dcp_mla_tile_rows=tile,
                dcp_gather_slot=0,
                dcp_tiled_persist_indices=is_source and can_persist,
                dcp_tiled_follower_reuse=reuse,
                dcp_tile_scratch_indices=persist_views,
                dcp_consumer_kv_views=slot_views,
                dcp_kv_gather_tiles=() if reuse else (_make_gather(0), _make_gather(1)),
                dcp_latent_cache=None,
                row_shard_attention=False,
                mla_fused_q_rope=False,
                attention=_make_attn(layer_idx),
            )
            out = PreparedAttention._dcp_run_tiled_mla(
                fake_attn,
                query_block,
                win_idx,
                win_len,
                global_selected=global_selected,
                idx_len=idx_len,
                metadata=metadata,
                window_cache=None,
                layer_angles=None,
            )
            assert out.shape == query_block.shape
        return gather_count, mla_calls

    # tokens=128 (2 tiles == 2 persistent slots): only 5 source layers x 2 tiles = 10 gathers!
    gathers_128, calls_128 = _run_l20_l39(128)
    assert gathers_128 == 10
    assert len(calls_128) == 20 * 2
    # Every follower group [L21..23], [L25..27], ... receives the exact non-identity remapped
    # scratch_indices written by its preceding source layer (L20, L24, ...), and L24 updates them!
    for group_idx in range(5):
        base = group_idx * 4 * 2
        src_t0_kv, src_t0_idx = calls_128[base][2], calls_128[base][3]
        src_t1_kv, src_t1_idx = calls_128[base + 1][2], calls_128[base + 1][3]
        for follower_off in (1, 2, 3):
            assert calls_128[base + follower_off * 2][2] is src_t0_kv
            assert torch.equal(calls_128[base + follower_off * 2][3], src_t0_idx)
            assert calls_128[base + follower_off * 2 + 1][2] is src_t1_kv
            assert torch.equal(calls_128[base + follower_off * 2 + 1][3], src_t1_idx)
    # Confirm L24 actually overwrote L20's non-identity remapped indices!
    assert not torch.equal(calls_128[0][3], calls_128[8][3])

    # _attention_sig separates persisting sources, reusing followers, and normal tiled layers.
    sig_src = _attention_sig(SimpleNamespace(dcp_tiled_persist_indices=True, dcp_tiled_follower_reuse=False))
    sig_fol = _attention_sig(SimpleNamespace(dcp_tiled_persist_indices=False, dcp_tiled_follower_reuse=True))
    sig_std = _attention_sig(SimpleNamespace(dcp_tiled_persist_indices=False, dcp_tiled_follower_reuse=False))
    assert len({sig_src, sig_fol, sig_std}) == 3

    # tokens=192 (3 tiles > 2 persistent slots): fallback to normal gather on all 20 layers (60 gathers)!
    gathers_192, calls_192 = _run_l20_l39(192)
    assert gathers_192 == 20 * 3
    assert len(calls_192) == 20 * 3


def test_rsa_tiled_mla_slices_remapped_scratch_indices_and_non_tiled_writes_sel_dst_inplace():
    """Verify RSA tiled MLA slices non-identity scratch_indices directly from gather_op (layout-agnostic)
    and non-tiled _dcp_merge_and_gather writes scratch_indices directly into selected_out (zero sel_dst.copy_)."""
    from hyperflare_recipes.recipes.deepseek41.attention import PreparedAttention
    from hyperflare_recipes.recipes.deepseek41.dcp import DCPShards

    world, tile = 3, 4
    rank = 1
    shards = DCPShards.on(rank, world, torch.device("cpu"))
    remapped_full = torch.arange(world * tile * 512, dtype=torch.int32).flip(0).view(world * tile, 512)
    seen_mla_idx: list[torch.Tensor] = []

    def _gather_rsa(tile_gidx, cache, pt, *, request_ids=None, dependencies=()):
        assert tuple(tile_gidx.shape) == (world * tile, 512)
        return torch.zeros((1,), dtype=torch.uint8), remapped_full

    fake_rsa_attn = SimpleNamespace(
        row_shard_attention=True,
        half_tokens=world * tile,
        dcp_mla_tile_rows=tile,
        dcp_gather_slot=0,
        dcp_degree=world,
        dcp_shards=shards,
        _dcp_rank_offsets=tuple(r * tile for r in range(world)),
        dcp_kv_gather_tiles=(_gather_rsa, _gather_rsa),
        dcp_latent_cache=None,
        mla_fused_q_rope=False,
        attention=lambda q, wi, wl, *, indexed, indexed_indices, indexed_lengths, page_table, window: (
            seen_mla_idx.append(indexed_indices.clone()) or torch.zeros_like(q)
        ),
    )
    PreparedAttention._dcp_run_tiled_mla(
        fake_rsa_attn,
        torch.zeros((tile, 4, 8), dtype=torch.bfloat16),
        torch.zeros((tile, 1), dtype=torch.int32),
        torch.ones((tile,), dtype=torch.int32),
        global_selected=torch.zeros((world * tile, 512), dtype=torch.int32),
        idx_len=torch.full((tile,), 512, dtype=torch.int32),
        metadata=SimpleNamespace(page_table=torch.zeros((1, 4), dtype=torch.int32)),
        window_cache=None,
        layer_angles=None,
        half_idx=0,
    )
    assert len(seen_mla_idx) == 1
    assert torch.equal(seen_mla_idx[0], remapped_full[rank * tile : (rank + 1) * tile])

    # Non-tiled _dcp_merge_and_gather writes scratch_indices directly into sel_dst (no staged.py copy_).
    rows = 4
    sel_dst = torch.full((rows, 512), -99, dtype=torch.int32)
    expected_remapped = torch.arange(rows * 512, dtype=torch.int32).flip(0).view(rows, 512)

    def _gather_direct(gidx, cache, pt, *, request_ids=None, scratch_indices=None, dependencies=()):
        assert scratch_indices is sel_dst
        scratch_indices.copy_(expected_remapped)
        return torch.zeros((1,), dtype=torch.uint8), scratch_indices

    fake_decode_attn = SimpleNamespace(
        dcp_tiled_mla=False,
        dcp_topk_512=lambda li, ls, act, *, dependencies=(): li.clone(),
        dcp_kv_gather=_gather_direct,
        dcp_latent_cache=None,
    )
    sel_out, _, _, _ = PreparedAttention._dcp_merge_and_gather(
        fake_decode_attn,
        torch.zeros((rows, 512), dtype=torch.int32),
        torch.zeros((rows, 512), dtype=torch.float32),
        metadata=SimpleNamespace(page_table=torch.zeros((1, 4), dtype=torch.int32)),
        local_lengths=torch.full((rows,), 100, dtype=torch.int32),
        active_rows=torch.ones((rows,), dtype=torch.bool),
        is_producer=False,
        selected_out=sel_dst,
    )
    assert sel_out is sel_dst
    assert torch.equal(sel_dst, expected_remapped)


def test_target_a3_disjoint_sm_p2p_recon_unlocks_prefill_dma_overlap():
    """Target A3: PCIeDCPKVReconstruct (USES_DMA_COPY=False) does not serialize prefill_collective DMA
    ops (wo_b/wo/cr_mlp_1b/kv_b/ffn_a) while preserving Half-A -> Half-B recon_deps ordering and
    keeping (kv_a_done, att_a) on p_kv_b whenever kv_uses_separate_dma is False."""
    import inspect
    from b12x.comm.pcie.pcie_dcp_kv_reconstruct import PCIeDCPKVReconstruct
    from hyperflare_recipes.recipes.deepseek41.decoder import PreparedLayer
    from hyperflare_recipes.recipes.deepseek41.staged import _attention_sig

    from hyperflare_recipes.recipes.deepseek41.attention import PreparedAttention
    assert PCIeDCPKVReconstruct.USES_DMA_COPY is False
    src = inspect.getsource(PreparedLayer)
    attn_src = inspect.getsource(PreparedAttention)
    assert "dcp_recon_uses_prefill_dma = bool(" in src
    assert 'getattr(self.attention, "dcp_recon_uses_dma", True)' in src
    assert "self.dcp_recon_uses_dma = bool(" in attn_src
    assert 'recon_src_kw_b["recon_deps"] = (att_a, kv_b_dep)' in src
    assert 'recon_src_kw_b2["recon_deps"] = (att_a, kv_b_done)' in src
    assert 'elif not getattr(self, "kv_uses_separate_dma", False):\n                        p_kv_b = _start_kv(1, kv_b_sh, (kv_a_done, att_a))' in src

    # Verify _attention_sig separates dynamic SM-P2P recon vs DMA recon (Audit LOW #6)
    # without touching ProcessLocalProxy(recon_runtime).
    sig_dyn = _attention_sig(
        SimpleNamespace(
            dcp_prefill_recon=True,
            dcp_recon_uses_dma=False,
            dcp_latent_recon=SimpleNamespace(is_dynamic_p2p=True),
        )
    )
    sig_dma = _attention_sig(
        SimpleNamespace(
            dcp_prefill_recon=True,
            dcp_recon_uses_dma=True,
            dcp_latent_recon=SimpleNamespace(is_dynamic_p2p=False),
        )
    )
    assert sig_dyn != sig_dma
    sig_sm_ag = _attention_sig(
        SimpleNamespace(
            dcp_prefill_recon=True,
            dcp_recon_uses_dma=False,
            dcp_latent_recon=SimpleNamespace(is_dynamic_p2p=False),
        )
    )
    assert sig_sm_ag != sig_dyn
    assert sig_sm_ag != sig_dma


def test_fused_mxfp8_wo_respects_already_mapped_guard():
    """Verify all 3 fused_mxfp8_wo attention branches suppress page_table when already_mapped is True."""
    import inspect
    from hyperflare_recipes.recipes.deepseek41.attention import PreparedAttention

    for method_name in ("run_half", "run_mla_wo_half", "_run"):
        src = inspect.getsource(getattr(PreparedAttention, method_name))
        idx_wo = src.index('getattr(self, "fused_mxfp8_wo", False)')
        idx_am = src.index("already_mapped = bool(")
        assert idx_am < idx_wo, f"{method_name} must compute already_mapped before fused_mxfp8_wo branch"
        wo_block = src[idx_wo : idx_wo + 500]
        assert "page_table=None if (self.dcp_enabled or already_mapped)" in wo_block, (
            f"{method_name} fused_mxfp8_wo branch missing already_mapped page_table guard"
        )


@pytest.mark.parametrize("world", [2, 3, 4])
@pytest.mark.parametrize("ratio", [1, 2])
@pytest.mark.parametrize("record_bytes", [68, 288])
def test_prepared_dcp_kv_reconstruct_dynamic_p2p_forwards_planar_index(world, ratio, record_bytes):
    """Verify PreparedDCPKVReconstruct forwards planar_index=True for 68B MXFP4 index pages and
    planar_index=False for 288B NVFP4 latent pages into PCIeDCPKVReconstruct (eager, Half B, make_fx,
    and prepare_kernel finalizer)."""
    from torch.fx.experimental.proxy_tensor import make_fx
    from hyperflare_recipes.recipes.deepseek41.dcp import (
        DCP_RECON_MAX_CHUNK_BYTES,
        INDEX_DATA_BYTES,
        INDEX_RECORD_BYTES,
        INDEX_SCALE_BYTES,
        LOCAL_PAGE_TOKENS,
        NVFP4_LATENT_RECORD_BYTES,
        PreparedDCPKVReconstruct,
        dcp_local_slots,
        dcp_reconstruct_reference,
        local_page_records_for_ratio,
    )

    assert INDEX_RECORD_BYTES == INDEX_DATA_BYTES + INDEX_SCALE_BYTES == 68
    expected_planar = record_bytes == INDEX_RECORD_BYTES
    page_tokens = LOCAL_PAGE_TOKENS * world
    local_recs = local_page_records_for_ratio(ratio)
    local_page_bytes = local_recs * record_bytes
    max_superpages = 6
    num_phys = max_superpages + 3
    torch.manual_seed(4740 + world * 100 + ratio * 10 + record_bytes)
    page_table = torch.randperm(num_phys, dtype=torch.int32)[:max_superpages].view(1, max_superpages).contiguous()
    total_tokens = max_superpages * page_tokens
    global_records = torch.randint(0, 256, (total_tokens // ratio, record_bytes), dtype=torch.uint8)
    rank_caches = [torch.zeros((num_phys, local_page_bytes), dtype=torch.uint8) for _ in range(world)]

    pos_all = torch.arange(0, total_tokens, dtype=torch.int32)
    pages_all = page_table[0, pos_all // page_tokens]
    for r in range(world):
        slots = dcp_local_slots(pos_all, pages_all, r, world, ratio)
        for i in range(pos_all.numel()):
            s = int(slots[i].item())
            if s >= 0:
                grec = int(pos_all[i].item()) // ratio
                phys, off = s // local_recs, s % local_recs
                if expected_planar:
                    rank_caches[r][phys, off * 64 : (off + 1) * 64].copy_(global_records[grec, :64])
                    rank_caches[r][phys, local_recs * 64 + off * 4 : local_recs * 64 + (off + 1) * 4].copy_(
                        global_records[grec, 64:68]
                    )
                else:
                    rank_caches[r][phys, off * record_bytes : (off + 1) * record_bytes].copy_(global_records[grec])

    calls: list[dict] = []
    prepared_planar_args: list[bool | None] = []

    class _FakeDynamicReconRuntime:
        DYNAMIC_DCP_KV_RECONSTRUCT = True
        USES_DMA_COPY = False
        shard_capacity = DCP_RECON_MAX_CHUNK_BYTES

        def prepare_kernel(self, *, bounds_i64: bool = False, planar_index: bool = False):
            del bounds_i64
            prepared_planar_args.append(bool(planar_index))

        def reconstruct(
            self,
            cache,
            pt,
            dst,
            start_sp,
            end_sp,
            *,
            max_superpages,
            local_page_bytes,
            group_bytes,
            planar_index=False,
        ):
            del cache
            calls.append(
                {
                    "start_sp": int(start_sp.item()),
                    "end_sp": int(end_sp.item()),
                    "max_superpages": max_superpages,
                    "local_page_bytes": local_page_bytes,
                    "group_bytes": group_bytes,
                    "planar_index": planar_index,
                }
            )
            s0 = max(0, min(max_superpages, int(start_sp.item())))
            e0 = max(0, min(max_superpages, int(end_sp.item())))
            if e0 > s0:
                ref = dcp_reconstruct_reference(
                    rank_caches,
                    pt,
                    ratio=ratio,
                    record_bytes=record_bytes,
                    max_superpages=max_superpages,
                    active_superpages=e0,
                )
                if planar_index:
                    dst[s0 * world : e0 * world].copy_(ref[s0 * world : e0 * world])
                else:
                    dst_sp = dst.view(max_superpages, -1)
                    ref_sp = ref.view(max_superpages, -1)
                    dst_sp[s0:e0].copy_(ref_sp[s0:e0])
            return dst

    rt = _FakeDynamicReconRuntime()
    recon = PreparedDCPKVReconstruct(
        max_superpages=max_superpages,
        ratio=ratio,
        record_bytes=record_bytes,
        world_size=world,
        runtime=rt,
        session=None,
        coordinator=None,
        name=f"dyn_planar_w{world}_r{ratio}_b{record_bytes}",
        device=torch.device("cpu"),
        half_tokens=2 * page_tokens,
    )
    assert recon.is_dynamic_p2p is True
    assert recon.planar_index is expected_planar
    assert recon._dynamic_op is not None
    assert recon._dynamic_op.planar_index is expected_planar

    # Verify _prepare_kernel forwards planar_index when accepted, and falls back when omitted.
    recon._dynamic_op._prepare_kernel()
    assert prepared_planar_args == [expected_planar]

    legacy_called = []

    class _LegacyPrepareRt:
        def prepare_kernel(self):
            legacy_called.append(True)

    orig_rt = recon._dynamic_op.runtime
    try:
        recon._dynamic_op.runtime = _LegacyPrepareRt()
        recon._dynamic_op._prepare_kernel()
        assert legacy_called == [True]
    finally:
        recon._dynamic_op.runtime = orig_rt

    # Phase 1: reconstruct_full forwards planar_index cleanly and matches reference bit-for-bit.
    dst = torch.zeros(recon.dst_shape, dtype=torch.uint8)
    pos_a = torch.arange(0, 3 * page_tokens - 5, dtype=torch.int32)
    recon.reconstruct_full(rank_caches[0], page_table, pos_a, dst)
    assert calls[-1]["planar_index"] is expected_planar
    assert (calls[-1]["start_sp"], calls[-1]["end_sp"]) == (0, 3)
    ref_a = dcp_reconstruct_reference(
        rank_caches, page_table, ratio=ratio, record_bytes=record_bytes,
        max_superpages=max_superpages, active_superpages=3,
    )
    assert torch.equal(dst, ref_a)

    # Phase 2: reconstruct_half_b forwards planar_index cleanly and updates tail superpages bit-for-bit.
    pos_b = torch.arange(3 * page_tokens - 5, 5 * page_tokens + 7, dtype=torch.int32)
    recon.reconstruct_half_b(rank_caches[0], page_table, pos_b, dst)
    assert calls[-1]["planar_index"] is expected_planar
    assert (calls[-1]["start_sp"], calls[-1]["end_sp"]) == (2, 6)
    ref_b = dcp_reconstruct_reference(
        rank_caches, page_table, ratio=ratio, record_bytes=record_bytes,
        max_superpages=max_superpages, active_superpages=6,
    )
    assert torch.equal(dst, ref_b)

    # Phase 3: make_fx captures planar_index in the custom op graph node and replays bit-exact.
    fx_dst = torch.zeros(recon.dst_shape, dtype=torch.uint8)
    gm = make_fx(lambda c, pt, pos, out: recon.reconstruct_full(c, pt, pos, out))(
        rank_caches[0], page_table, pos_a, fx_dst.clone()
    )
    dyn_nodes = [n for n in gm.graph.nodes if "dcp_kv_reconstruct_dynamic" in str(n.target)]
    assert len(dyn_nodes) == 1
    traced_planar = dyn_nodes[0].args[7] if len(dyn_nodes[0].args) > 7 else False
    assert traced_planar is expected_planar
    calls_before_fx = len(calls)
    out_fx = gm(rank_caches[0], page_table, pos_a, fx_dst)
    assert len(calls) == calls_before_fx + 1
    assert calls[-1]["planar_index"] is expected_planar
    assert torch.equal(out_fx, ref_a)
    assert record_bytes in (INDEX_RECORD_BYTES, NVFP4_LATENT_RECORD_BYTES)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA for Triton planar index recon + MXFP4 indexer")
@pytest.mark.parametrize("world", [2, 3, 4])
@pytest.mark.parametrize("ratio", [1, 2])
def test_dcp_index_reconstruct_cuda_mxfp4_indexer_parity(world, ratio):
    """End-to-end CUDA regression: planar SoA index recon matches non-DCP PreparedMXFP4Indexer bit-for-bit."""
    from hyperflare_recipes.components.mxfp4_indexer import PreparedMXFP4Indexer, _write as _write_mxfp4_keys
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession
    from hyperflare_recipes.recipes.deepseek41.dcp import (
        INDEX_RECORD_BYTES,
        LOCAL_PAGE_TOKENS,
        PreparedDCPKVReconstruct,
        _dcp_pack_pages_kernel,
        dcp_local_slots,
        dcp_reconstruct_reference,
        local_page_records_for_ratio,
    )

    dev = torch.device("cuda")
    session = RecordedPreparationSession(
        device=dev,
        checkpoint="test_dcp_idx_recon",
        workload_schema="test_dcp_idx_recon",
        numerical_policy="default",
        autotune_effort="off",
    )
    workspace = ScratchArena(dev)
    session.register_scratch(workspace)
    page_tokens = LOCAL_PAGE_TOKENS * world
    local_recs = local_page_records_for_ratio(ratio)
    local_page_bytes = local_recs * INDEX_RECORD_BYTES
    max_superpages = 8
    num_phys_pages = max_superpages + 4
    total_tokens = max_superpages * page_tokens
    active_tokens_a = 4 * page_tokens - 17  # crosses multiple superpages, ends mid-group
    active_tokens_b = 7 * page_tokens + 29  # > 1024 records for both r=1 and r=2 so top-512 genuinely selects!
    assert active_tokens_b <= total_tokens

    torch.manual_seed(4200 + world * 10 + ratio)
    # Permuted physical page table for DCP superpages and non-DCP reference pages
    dcp_pt = torch.randperm(num_phys_pages, dtype=torch.int32, device=dev)[:max_superpages].view(1, max_superpages)
    ref_num_pages = max_superpages * world
    ref_pt = torch.randperm(ref_num_pages + 5, dtype=torch.int32, device=dev)[:ref_num_pages].view(1, ref_num_pages)

    # Real BF16 index keys with wide dynamic range (exercises varying UE8M0 scales + E2M1 nibbles!)
    total_recs = total_tokens // ratio
    all_keys = (torch.randn(total_recs, 128, dtype=torch.float32, device=dev) * (2.0 ** torch.randint(-4, 5, (total_recs, 1), device=dev))).to(torch.bfloat16)

    ref_cache = torch.zeros((ref_num_pages + 5, local_page_bytes), dtype=torch.uint8, device=dev)
    rank_caches = [torch.zeros((num_phys_pages, local_page_bytes), dtype=torch.uint8, device=dev) for _ in range(world)]

    q_rows = 16
    iq = torch.randn(q_rows, 32, 128, dtype=torch.bfloat16, device=dev)
    iw = torch.randn(q_rows, 32, dtype=torch.bfloat16, device=dev)
    q_lens = torch.linspace(active_tokens_a // ratio, active_tokens_b // ratio, q_rows, device=dev).to(torch.int32)
    active_w = q_lens.amax().view(1)
    id_pt = torch.arange(ref_num_pages, dtype=torch.int32, device=dev).view(1, ref_num_pages)

    sel_ref_out = torch.empty((q_rows, 512), dtype=torch.int32, device=dev)
    sel_ref_sc = torch.empty((q_rows, 512), dtype=torch.float32, device=dev)
    sel_dcp_out = torch.empty((q_rows, 512), dtype=torch.int32, device=dev)
    sel_dcp_sc = torch.empty((q_rows, 512), dtype=torch.float32, device=dev)

    idx_ref = PreparedMXFP4Indexer(
        iq, iw, ref_cache, ref_pt.expand(q_rows, -1), q_lens, active_w, sel_ref_out,
        page_size=local_recs, session=session, name=f"ref_w{world}_r{ratio}", workspace=workspace, mode="prefill",
        output_scores=sel_ref_sc,
    )
    recon_dst = torch.zeros((ref_num_pages, local_page_bytes), dtype=torch.uint8, device=dev)
    idx_dcp = PreparedMXFP4Indexer(
        iq, iw, recon_dst, id_pt.expand(q_rows, -1), q_lens, active_w, sel_dcp_out,
        page_size=local_recs, session=session, name=f"dcp_w{world}_r{ratio}", workspace=workspace, mode="prefill",
        output_scores=sel_dcp_sc,
    )
    session.tune()

    def _write_keys_range(tok_start: int, tok_end: int) -> None:
        pos = torch.arange(tok_start, tok_end, dtype=torch.int32, device=dev)
        # Only write one token per compressed record (pos % ratio == ratio - 1) matching production
        write_mask = (pos % ratio) == (ratio - 1)
        pos_w = pos[write_mask]
        grecs = (pos_w // ratio).to(torch.long)
        keys_w = all_keys[grecs]
        # Non-DCP reference slots using permuted ref_pt
        ref_pages = ref_pt[0, grecs // local_recs]
        ref_slots = (ref_pages.to(torch.int64) * local_recs + (grecs % local_recs)).to(torch.int64)
        _write_mxfp4_keys(keys_w, ref_cache, ref_slots, idx_ref.plan.handle)
        # Rank-local DCP slots
        dcp_pages = dcp_pt[0, pos_w // page_tokens]
        for r in range(world):
            slots_r = dcp_local_slots(pos_w, dcp_pages, r, world, ratio).to(torch.int64)
            _write_mxfp4_keys(keys_w, rank_caches[r], slots_r, idx_ref.plan.handle)

    class _CudaMockRt:
        def __init__(self, cap):
            self.shard_capacity = cap
            self.world_size = world
            self.all_gather_to_dst = None

    # Force multi-chunk exchange (chunk_sp = 3)
    rt = _CudaMockRt(3 * local_page_bytes)
    recon = PreparedDCPKVReconstruct(
        max_superpages=max_superpages,
        ratio=ratio,
        record_bytes=INDEX_RECORD_BYTES,
        world_size=world,
        runtime=rt,
        session=None,
        coordinator=None,
        name=f"cuda_idx_recon_w{world}_r{ratio}",
        device=dev,
        half_tokens=3 * page_tokens,
    )

    def _pack_all_ranks(chunks, start_sp_t, end_sp_t):
        q = []
        for base_off, n_sp in chunks:
            sends = []
            for r in range(world):
                s = torch.zeros((n_sp, local_page_bytes), dtype=torch.uint8, device=dev)
                torch.library.wrap_triton(_dcp_pack_pages_kernel)[(n_sp,)](
                    rank_caches[r].view(torch.int32),
                    dcp_pt[0],
                    s.view(torch.int32),
                    start_sp_t,
                    end_sp_t,
                    BASE_OFFSET=int(base_off),
                    PAGE_I32=local_page_bytes // 4,
                    MAX_SUPERPAGES=max_superpages,
                    BLOCK_I32=1024,
                    num_warps=8,
                )
                sends.append(s.view(torch.bfloat16))
            q.append(sends)
        return q

    def _bind_ag(queue):
        ci = [0]

        def _ag(inp, *, out, plan=None):
            del inp, plan
            sends = queue[ci[0]]
            ci[0] += 1
            for rr in range(world):
                out[rr].copy_(sends[rr])
            return out

        rt.all_gather_to_dst = _ag

    # Phase 1: Half A full reconstruct
    _write_keys_range(0, active_tokens_a)
    pos_a = torch.arange(0, active_tokens_a, dtype=torch.int32, device=dev)
    end_sp_a = torch.tensor([(active_tokens_a - 1) // page_tokens + 1], dtype=torch.int32, device=dev)
    start_sp_0 = torch.zeros((1,), dtype=torch.int32, device=dev)
    _bind_ag(_pack_all_ranks(recon.full_chunks, start_sp_0, end_sp_a))
    recon.reconstruct_full(rank_caches[0], dcp_pt, pos_a, recon_dst)

    ref_cpu_a = dcp_reconstruct_reference(
        [c.cpu() for c in rank_caches], dcp_pt.cpu(), ratio=ratio,
        record_bytes=INDEX_RECORD_BYTES, max_superpages=max_superpages,
        active_superpages=int(end_sp_a.item()),
    )
    assert torch.equal(recon_dst.cpu(), ref_cpu_a)

    # Phase 2: Half B incremental reconstruct
    _write_keys_range(active_tokens_a, active_tokens_b)
    pos_b = torch.arange(active_tokens_a, active_tokens_b, dtype=torch.int32, device=dev)
    raw_start = max(0, (active_tokens_a - 1) // page_tokens)
    start_sp_b = torch.tensor([min(raw_start, max_superpages - recon.half_b_sp)], dtype=torch.int32, device=dev)
    end_sp_b = torch.tensor([(active_tokens_b - 1) // page_tokens + 1], dtype=torch.int32, device=dev)
    _bind_ag(_pack_all_ranks(recon.half_b_chunks, start_sp_b, end_sp_b))
    recon.reconstruct_half_b(rank_caches[0], dcp_pt, pos_b, recon_dst)

    ref_cpu_b = dcp_reconstruct_reference(
        [c.cpu() for c in rank_caches], dcp_pt.cpu(), ratio=ratio,
        record_bytes=INDEX_RECORD_BYTES, max_superpages=max_superpages,
        active_superpages=int(end_sp_b.item()),
    )
    assert torch.equal(recon_dst.cpu(), ref_cpu_b)

    # Verify linear recon_dst matches non-DCP ref_cache page-by-page across all active full pages
    # AND across the active prefix of the partial tail page (both data and UE8M0 scale planes)!
    active_recs_b = active_tokens_b // ratio
    active_full_pages = active_recs_b // local_recs
    tail_recs = active_recs_b % local_recs
    for p in range(active_full_pages):
        phys_ref = int(ref_pt[0, p].item())
        assert torch.equal(recon_dst[p], ref_cache[phys_ref]), f"Mismatch on linear page {p}"
    if tail_recs > 0:
        phys_tail = int(ref_pt[0, active_full_pages].item())
        assert torch.equal(recon_dst[active_full_pages, : tail_recs * 64], ref_cache[phys_tail, : tail_recs * 64])
        assert torch.equal(
            recon_dst[active_full_pages, local_recs * 64 : local_recs * 64 + tail_recs * 4],
            ref_cache[phys_tail, local_recs * 64 : local_recs * 64 + tail_recs * 4],
        )

    # Verify real PreparedMXFP4Indexer produces bit-exact identical top-512 scores & index sets!
    idx_ref(iq, iw, ref_pt.expand(q_rows, -1), q_lens, active_w, output=sel_ref_out, output_scores=sel_ref_sc, cache=ref_cache)
    idx_dcp(iq, iw, id_pt.expand(q_rows, -1), q_lens, active_w, output=sel_dcp_out, output_scores=sel_dcp_sc, cache=recon_dst)
    torch.cuda.synchronize()
    # Sorted top-512 scores must be 100% bit-exact identical across all rows.
    assert torch.equal(sel_dcp_sc.sort(dim=-1).values, sel_ref_sc.sort(dim=-1).values), (
        f"Indexer top-512 scores mismatch (world={world}, ratio={ratio})"
    )
    # Every common index must have bit-exact identical score, and any difference can only be a boundary tie.
    for row in range(q_rows):
        m_ref = dict(zip(sel_ref_out[row].tolist(), sel_ref_sc[row].tolist()))
        m_dcp = dict(zip(sel_dcp_out[row].tolist(), sel_dcp_sc[row].tolist()))
        cutoff = min(m_ref.values())
        for k in set(m_ref) & set(m_dcp):
            assert m_ref[k] == m_dcp[k], f"Score mismatch at row={row} key={k}: {m_ref[k]} vs {m_dcp[k]}"
        for k in set(m_ref) - set(m_dcp):
            assert m_ref[k] == cutoff, f"Non-tie index missing from DCP at row={row} key={k}: {m_ref[k]} != {cutoff}"
        for k in set(m_dcp) - set(m_ref):
            assert m_dcp[k] == cutoff, f"Non-tie extra index in DCP at row={row} key={k}: {m_dcp[k]} != {cutoff}"










