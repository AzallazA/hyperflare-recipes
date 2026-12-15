# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU unit tests for TP=2 EXL3 3bpw parked experts, .mcg/.mul1 loading, hybrid 1214 ranking,
INT4_FP16_BLOCK32 Engram, and capture-safe exl3_do_i8 contracts."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.recipes.deepseek41 import decoder, engram as ds41_engram, recipe
from hyperflare_recipes.recipes.deepseek41.config import QUALIFIED_ENCODER_SCHEDULE, TEXT_GEOMETRY
from hyperflare_recipes.recipes.deepseek41.exl3 import (
    EXL3_MCG_SENTINEL,
    EXL3_MUL1_SENTINEL,
    Exl3CheckpointBytes,
    estimate_exl3_checkpoint_bytes,
    load_exl3_mul1_experts,
)
from hyperflare_recipes.recipes.deepseek41.exl3_parked import (
    DEFAULT_LEGACY_ORDER_DIR,
    DEFAULT_PLAN_1214_PATH,
    ENCODING_NAME,
    ENCODING_VALUE,
    POINTER_ORDER,
    Exl3Experts,
    PreparedExl3Experts,
    allocate_global_hot_budget,
    build_hybrid_expert_plan,
    build_hybrid_layer_order,
    decode_rows,
    do_i8_scale_floats,
    do_job_capacity,
    encode_rows,
    load_exl3_parked_experts,
    lookup_int4,
    merges,
    normalize_prefill_mode,
    xmoe,
)
from hyperflare_recipes.recipes.deepseek41.exl3_parked import experts as parked_experts_mod
from ignition import planning
from ignition.parameters import SpeculationParameters


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class _FakeHostRegion:
    def __init__(self, name: str, shape: tuple[int, ...], dtype: torch.dtype):
        self.name = name
        self.host_view = torch.zeros(shape, dtype=dtype, device="cpu")
        self.device_view = self.host_view
        self.nbytes = self.host_view.numel() * self.host_view.element_size()
        self.closed = False


class _FakeSourceSlice:
    def __init__(self, tensor: torch.Tensor):
        self._t = tensor
        self.shape = tuple(tensor.shape)
        self.dtype = tensor.dtype

    def __getitem__(self, item):
        return _FakeSourceSlice(self._t[item])


class _FakeExl3Loader:
    def __init__(self, sources: dict[str, torch.Tensor], *, device: str = "cpu"):
        self.device = torch.device(device)
        self.progress = None
        self._sources = {k: _FakeSourceSlice(v) for k, v in sources.items()}
        self._session = SimpleNamespace(flush=lambda: None)
        self.config = SimpleNamespace(text={**TEXT_GEOMETRY, "swiglu_limit": 10.0})

    def _require_open(self) -> None:
        pass

    def _copy(self, dst: torch.Tensor, src, *, numeric: bool = True) -> None:
        del numeric
        data = src._t if isinstance(src, _FakeSourceSlice) else src
        dst.copy_(data.to(device=dst.device, dtype=dst.dtype))


def _make_expert_sources(
    prefix_base: str,
    *,
    num_experts: int,
    hidden: int,
    inter: int,
    bits: int,
    codebook: str,
    sentinel_override: int | None = None,
) -> dict[str, torch.Tensor]:
    sentinel = (
        sentinel_override
        if sentinel_override is not None
        else (EXL3_MUL1_SENTINEL if codebook == "mul1" else EXL3_MCG_SENTINEL)
    )
    # Signed int32 representation matching safetensors I32 storage.
    s_i32 = sentinel - (1 << 32) if sentinel >= (1 << 31) else sentinel
    tile_i16 = 16 * bits
    sources: dict[str, torch.Tensor] = {}
    for e in range(num_experts):
        p = f"{prefix_base}.{e}"
        for proj, (k_dim, n_dim) in (
            ("w1", (hidden, inter)),
            ("w3", (hidden, inter)),
            ("w2", (inter, hidden)),
        ):
            # Deterministic unique values per (expert, proj) for copy verification.
            fill = ((e + 1) * 7 + (0 if proj == "w1" else 1 if proj == "w3" else 2)) % 30000
            sources[f"{p}.{proj}.trellis"] = torch.full(
                (k_dim // 16, n_dim // 16, tile_i16), fill, dtype=torch.int16
            )
            sources[f"{p}.{proj}.suh"] = torch.full((k_dim,), float(e + 1) * 0.25, dtype=torch.float16)
            sources[f"{p}.{proj}.svh"] = torch.full((n_dim,), float(e + 1) * 0.5, dtype=torch.float16)
            sources[f"{p}.{proj}.{codebook}"] = torch.tensor(s_i32, dtype=torch.int32)
    return sources


# ---------------------------------------------------------------------------
# 1. .mcg & .mul1 auto-detection in load_exl3_mul1_experts
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("codebook", ("mul1", "mcg"))
def test_load_exl3_mul1_experts_autodetects_mul1_and_mcg(monkeypatch, codebook: str) -> None:
    hidden, inter, num_experts, bits = 256, 256, 4, 3
    sources = _make_expert_sources(
        "mtp.0.ffn.experts",
        num_experts=num_experts,
        hidden=hidden,
        inter=inter,
        bits=bits,
        codebook=codebook,
    )
    loader = _FakeExl3Loader(sources)
    prefixes = [f"mtp.0.ffn.experts.{i}" for i in range(num_experts)]

    captured: dict[str, object] = {}

    def _fake_prepare_experts_weights(*, plan, weights, device, allocate):
        del weights, device, allocate
        captured["codebook"] = plan.source.config.codebook
        captured["uniform_bits"] = plan.source.uniform_bits
        trellis = SimpleNamespace(
            codebook=plan.source.config.codebook,
            gate_suh=None,
            up_suh=None,
            intermediate_rotations=None,
            down_svh=None,
        )
        return SimpleNamespace(representation=SimpleNamespace(value=SimpleNamespace(trellis=trellis)))

    monkeypatch.setattr(
        "hyperflare_recipes.recipes.deepseek41.exl3.prepare_experts_weights",
        _fake_prepare_experts_weights,
    )
    prepared = load_exl3_mul1_experts(
        loader,
        prefixes,
        hidden_size=hidden,
        intermediate_size=inter,
        intermediate_range=(0, 128),
        swiglu_limit=10.0,
        layer=0,
        draft=(codebook == "mcg"),
    )
    assert captured["codebook"] == codebook
    assert captured["uniform_bits"] == bits
    assert prepared.representation.value.trellis.codebook == codebook


def test_load_exl3_mul1_experts_rejects_bad_mcg_sentinel(monkeypatch) -> None:
    sources = _make_expert_sources(
        "mtp.0.ffn.experts",
        num_experts=2,
        hidden=256,
        inter=256,
        bits=3,
        codebook="mcg",
        sentinel_override=EXL3_MUL1_SENTINEL,  # wrong sentinel for .mcg!
    )
    loader = _FakeExl3Loader(sources)
    prefixes = ["mtp.0.ffn.experts.0", "mtp.0.ffn.experts.1"]
    with pytest.raises(ValueError, match="expected EXL3 MCG sentinel 0xcbac1fed"):
        load_exl3_mul1_experts(
            loader,
            prefixes,
            hidden_size=256,
            intermediate_size=256,
            intermediate_range=(0, 128),
            swiglu_limit=10.0,
            layer=0,
            draft=True,
        )


# ---------------------------------------------------------------------------
# 2. Exl3CheckpointBytes & Diffbot 1214 parked + int4 Engram estimation
# ---------------------------------------------------------------------------


def test_estimate_exl3_checkpoint_bytes_diffbot_1214_and_parked_split(tmp_path: Path) -> None:
    text = {
        **TEXT_GEOMETRY,
        **QUALIFIED_ENCODER_SCHEDULE,
        "swiglu_limit": 10.0,
        "engram_layer_ids": [1, 14],
        "engram_num_embeddings": [384006168, 384016682],
        "num_nextn_predict_layers": 3,
        "dspark_block_size": 5,
        "dspark_noise_token_id": 128799,
        "dspark_target_layer_ids": [37, 38, 39],
        "dspark_markov_rank": 256,
        "dspark_n_routed_experts": 128,
        "dspark_num_experts_per_tok": 3,
    }
    text["compress_ratios"] = list(text["compress_ratios"]) + [0, 0, 0]
    raw_cfg = {
        "model_type": "deepseek_v41",
        "architectures": ["DeepseekV41ForCausalLM"],
        "text_config": text,
        "quantization_config": {
            "quant_method": "exl3",
            "bits": 3,
            "codebook": "mul1",
            "mtp_experts": "exl3",
            "non_routed_quantization": {"quant_method": "deepseek_v4_fp8"},
            "layer_bits": {str(i): 3 for i in range(43)},
            "engram_embed_format": "int4_fp16s32",
        },
    }
    est = estimate_exl3_checkpoint_bytes(tmp_path, raw_cfg)
    assert est.non_routed_fp8 is True
    assert est.engram_format == "int4_fp16s32"
    assert est.engram_host_bytes == (384006168 + 384016682) * 144

    # All-resident TP=2 vs parked TP=2 (3 resident layers + 37 parked layers @ HOT=328).
    full_tp2 = est.rank_weights_bytes(2, include_dspark=True)
    parked_tp2 = est.rank_weights_bytes(
        2, include_dspark=True, parked_resident_layers=3, parked_hot_experts=328
    )
    cold_host = est.parked_host_routed_bytes(2, parked_resident_layers=3, parked_hot_experts=328)
    expected_cold_per_rank = 37 * (384 - 328) * (3 * 5120 * 1152 * 3 // 8)
    assert cold_host == expected_cold_per_rank
    assert full_tp2 - parked_tp2 == cold_host - 37 * 9 * 384 * 8

    # Verify planning.fit succeeds on 2x 95.1 GiB ECC-OFF GPUs with MAXC=16, PREFILL=16384, draft=5, HOT=328.
    (tmp_path / "config.json").write_text(json.dumps(raw_cfg))
    ckpt = recipe._inspect_exl3_replacement(tmp_path, recipe.RECIPE.checkpoints[1])
    assert ckpt is not None
    gpu0 = SimpleNamespace(
        index=0, name="RTX PRO 6000", capability=(12, 0),
        total_bytes=int(95.59 * (1 << 30)), free_bytes=int(95.1 * (1 << 30)), integrated=False,
    )
    gpu1 = SimpleNamespace(**{**gpu0.__dict__, "index": 1})
    params = recipe.DeepSeek41Parameters(
        max_concurrency=16,
        prefill_chunk=16384,
        exl3_hot_experts=328,
        speculation=SpeculationParameters(
            draft_tokens=5, max_draft_tokens=7, token_capacity=128,
            packed_verification=True, draft_prefix_selection="gpu", graph_budget=64,
        ),
    )
    fit = planning.fit(recipe.RECIPE, ckpt, (gpu0, gpu1), parameters=params)
    assert fit.fits is True
    assert fit.pages >= 10000


# ---------------------------------------------------------------------------
# 3. Split persistent_empty + host_allocate & 3072-byte pointer slab stride
# ---------------------------------------------------------------------------


def test_split_bank_parked_loader_zero_mixed_region_and_3072_stride(monkeypatch) -> None:
    """Verify Zero MixedRegion, split VRAM/host banks, and exact 3072-byte pointer slab stride for E=384."""
    num_experts, hot_rows, hidden, inter, bits = 384, 328, 128, 256, 3
    sources = _make_expert_sources(
        "layers.7.ffn.experts",
        num_experts=num_experts,
        hidden=hidden,
        inter=inter,
        bits=bits,
        codebook="mul1",
    )
    loader = _FakeExl3Loader(sources, device="cpu")
    prefixes = [f"layers.7.ffn.experts.{i}" for i in range(num_experts)]

    persistent_allocs: list[tuple[tuple[int, ...], torch.dtype]] = []
    host_allocs: list[_FakeHostRegion] = []

    def _fake_persistent_empty(shape, dtype, device, **_kw):
        t = torch.empty(shape, dtype=dtype, device=device)
        persistent_allocs.append((tuple(shape), dtype))
        return t

    def _fake_host_allocate(name: str, shape, dtype):
        reg = _FakeHostRegion(name, tuple(shape), dtype)
        host_allocs.append(reg)
        return reg

    monkeypatch.setattr("ignition.preparation.persistent.persistent_empty", _fake_persistent_empty)
    # Match synthetic inter=256 so xmoe.shard_matrix splits cleanly at TP=2 (128 per rank).
    monkeypatch.setattr(xmoe, "INTERMEDIATE", inter)
    monkeypatch.setattr(
        xmoe,
        "shard_interval",
        lambda rank, world, intermediate=inter: (rank * (inter // world), (rank + 1) * (inter // world)),
    )

    bank = load_exl3_parked_experts(
        loader,
        prefixes,
        rank=0,
        world=2,
        layer=7,
        hot_rows=hot_rows,
        host_allocator=_fake_host_allocate,
        codebook="mul1",
        prefill_mode_override="do_i8",
    )
    assert isinstance(bank, Exl3Experts)
    assert bank.parked is True
    assert bank.hot_rows == hot_rows
    assert bank.num_experts == num_experts
    assert bank.local_intermediate == 128
    assert bank.prefill_mode == "do_i8"

    # Exactly 3 host allocations (one per cold matrix) with canonical names.
    assert [r.name for r in host_allocs] == [
        "layers.7.exl3.w1.cold",
        "layers.7.exl3.w3.cold",
        "layers.7.exl3.w2.cold",
    ]
    for m in ("w1", "w3", "w2"):
        assert bank.hot_trellis[m] is not None and bank.hot_trellis[m].shape[0] == hot_rows
        assert bank.cold_trellis[m] is not None and bank.cold_trellis[m].shape[0] == num_experts - hot_rows
        assert bank.suh[m].shape[0] == num_experts
        assert bank.svh[m].shape[0] == num_experts

    # CRITICAL @Nepherpitou invariant: ONE contiguous (9, 384) int64 slab -> 3072-byte stride!
    assert bank.pointer_slab.shape == (9, 384)
    assert bank.pointer_slab.dtype == torch.int64
    assert bank.pointer_slab.is_contiguous()
    assert bank.pointer_stride_bytes == 384 * 8 == 3072
    for i in range(len(POINTER_ORDER) - 1):
        p_cur = bank.pointers[POINTER_ORDER[i]]
        p_nxt = bank.pointers[POINTER_ORDER[i + 1]]
        assert p_nxt.data_ptr() - p_cur.data_ptr() == 3072

    # Verify slot 0..H-1 pointers land in hot_bank and slots H..E-1 land in cold_bank!
    for m in ("w1", "w3", "w2"):
        ptrs = bank.pointers[m, "trellis"]
        hot_b = bank.hot_trellis[m]
        cold_b = bank.cold_trellis[m]
        assert hot_b is not None and cold_b is not None
        for s in (0, 1, hot_rows - 1):
            assert int(ptrs[s].item()) == hot_b[s].data_ptr()
        for s in (hot_rows, hot_rows + 1, num_experts - 1):
            assert int(ptrs[s].item()) == cold_b[s - hot_rows].data_ptr()
        # Verify copied contents in both hot and cold banks.
        assert int(hot_b[0, 0, 0, 0].item()) == int(sources[f"layers.7.ffn.experts.0.{m}.trellis"][0, 0, 0].item())
        assert int(cold_b[0, 0, 0, 0].item()) == int(
            sources[f"layers.7.ffn.experts.{hot_rows}.{m}.trellis"][0, 0, 0].item()
        )


def test_resident_xmoe_loader_autodetects_mcg(monkeypatch) -> None:
    num_experts, hidden, inter, bits = 8, 128, 256, 3
    sources = _make_expert_sources(
        "mtp.0.ffn.experts", num_experts=num_experts, hidden=hidden, inter=inter, bits=bits, codebook="mcg"
    )
    loader = _FakeExl3Loader(sources, device="cpu")
    prefixes = [f"mtp.0.ffn.experts.{i}" for i in range(num_experts)]
    monkeypatch.setattr(
        "ignition.preparation.persistent.persistent_empty",
        lambda shape, dtype, device, **_kw: torch.empty(shape, dtype=dtype, device=device),
    )
    monkeypatch.setattr(
        xmoe,
        "shard_interval",
        lambda rank, world, intermediate=inter: (rank * (inter // world), (rank + 1) * (inter // world)),
    )
    bank = load_exl3_parked_experts(loader, prefixes, rank=1, world=2, layer=0, hot_rows=num_experts)
    assert bank.codebook == "mcg"
    assert bank.parked is False
    assert bank.pointer_stride_bytes == num_experts * 8
    assert all(bank.cold_trellis[m] is None for m in ("w1", "w3", "w2"))


# ---------------------------------------------------------------------------
# 4. Hybrid 1214 expert ranking + global hot budget
# ---------------------------------------------------------------------------


def test_hybrid_layer_order_and_global_hot_budget_synthetic() -> None:
    cold_ids = {1, 3, 5}
    legacy = [10, 500, 20, 100, 30, 900, 5, 40]  # 8 experts
    order, hmap = build_hybrid_layer_order(cold_ids, legacy, num_experts=8)
    # Definitely hot = {0, 2, 4, 6, 7} sorted desc by legacy: 7(40), 4(30), 2(20), 0(10), 6(5)
    # Cold = {1, 3, 5} sorted desc by legacy: 5(900), 1(500), 3(100)
    assert order == (7, 4, 2, 0, 6, 5, 1, 3)
    for slot, eid in enumerate(order):
        assert hmap[eid] == slot

    # Global budget across 4 layers with L0 resident (3 parked layers: L1, L2, L3), E=8, target_hot=6.
    plan_cold = {0: frozenset({0, 1}), 1: frozenset({0, 1, 2, 3}), 2: frozenset({0, 1}), 3: frozenset({0, 1, 2})}
    counts = {
        0: [1] * 8,
        1: [100, 90, 5, 1, 10, 10, 10, 10],
        2: [2, 1, 50, 50, 50, 50, 50, 50],
        3: [80, 70, 60, 10, 10, 10, 10, 10],
    }
    alloc = allocate_global_hot_budget(
        plan_cold, counts, resident_layers=(0,), target_hot=6, num_layers=4, num_experts=8, global_budget=True
    )
    assert alloc[0] == 8
    assert alloc[1] + alloc[2] + alloc[3] == 3 * 6
    # Every parked layer keeps at least its plan definitely-hot count!
    for L in (1, 2, 3):
        assert alloc[L] >= 8 - len(plan_cold[L])


@pytest.mark.skipif(
    not (DEFAULT_PLAN_1214_PATH.is_file() and DEFAULT_LEGACY_ORDER_DIR.is_dir()),
    reason="1214 plan JSON or legacy expert-order dir not available on this host",
)
def test_hybrid_expert_plan_real_1214_and_legacy_routes() -> None:
    plan = build_hybrid_expert_plan(target_hot=328, global_budget=True)
    assert plan.resident_layers == frozenset({0, 1, 5})
    assert len(plan.parked_layers()) == 37
    assert sum(plan.plan_hot_counts.values()) == 10064
    assert 40 * 384 - sum(plan.plan_hot_counts.values()) == 5296
    assert plan.total_hot_experts() == 3 * 384 + 37 * 328
    for L in (0, 1, 5):
        assert plan.is_resident(L)
        assert plan.hot_rows_for(L) == 384
    for L in plan.parked_layers():
        assert plan.hot_rows_for(L) >= plan.plan_hot_counts[L]
        order = plan.bank_orders[L]
        hmap = plan.hot_maps[L]
        assert len(order) == 384 and len(set(order)) == 384
        for slot, eid in enumerate(order):
            assert hmap[eid] == slot


# ---------------------------------------------------------------------------
# 5. INT4_FP16_BLOCK32 = 16 Engram dequant parity & Tables.prepare
# ---------------------------------------------------------------------------


def test_engram_int4_dequant_parity_full_and_compact_heads() -> None:
    assert ENCODING_NAME == "INT4_FP16_BLOCK32"
    assert ENCODING_VALUE == 16

    rng = np.random.default_rng(12345)
    raw = rng.standard_normal((3, 256)).astype(np.float32) * 0.75
    packed, scales = encode_rows(raw)
    assert packed.shape == (3, 128) and packed.dtype == np.uint8
    assert scales.shape == (3, 8) and scales.dtype == np.float16

    # Exact reference formula: bf16((nibble - 8) * fp16_scale).
    decoded = decode_rows(packed, scales)
    ref = np.zeros((3, 256), dtype=np.float32)
    for r in range(3):
        for c in range(256):
            b = int(packed[r, c // 2])
            nib = (b & 0xF) if (c % 2 == 0) else ((b >> 4) & 0xF)
            sc = float(scales[r, c // 32].astype(np.float32))
            ref[r, c] = float(torch.tensor((nib - 8) * sc, dtype=torch.float32).to(torch.bfloat16).float().item())
    np.testing.assert_array_equal(decoded, ref)

    # Verify lookup_int4 for BOTH 24 heads (TP=1) and 12 compact heads (TP=2)!
    for heads in (24, 12):
        tokens = 3
        w_np = rng.integers(0, 256, size=(tokens * heads, 128), dtype=np.uint8)
        s_f16 = (rng.uniform(0.01, 0.5, size=(tokens * heads, 8))).astype(np.float16)
        s_u8 = s_f16.view(np.uint8).reshape(tokens * heads, 16)
        hashes = torch.arange(tokens * heads, dtype=torch.int64).reshape(tokens, heads)
        hashes[1, 0] = -1  # absent entry must output 0
        count = torch.tensor([2], dtype=torch.int32)  # token 2 is dead tail -> must output 0
        out = torch.full((tokens, heads * 256), 99.0, dtype=torch.bfloat16)

        lookup_int4(torch.from_numpy(w_np), torch.from_numpy(s_u8), hashes, count, out)
        expected = torch.from_numpy(decode_rows(w_np, s_f16)).to(torch.bfloat16).reshape(tokens, heads, 256)
        expected[1, 0] = 0
        expected[2] = 0
        assert torch.equal(out, expected.reshape(tokens, heads * 256))


def test_tables_prepare_autodetects_int4_and_engram_tables_dir_override(monkeypatch, tmp_path: Path) -> None:
    """Verify Tables.prepare auto-detects INT4_FP16_BLOCK32 and honors FLARE_ENGRAM_TABLES_DIR."""
    rows_l1, rows_l14 = 1024, 1024
    fake_geom = SimpleNamespace(
        layer_ids=(1, 14),
        num_embeddings=(rows_l1, rows_l14),
        offsets=(tuple(i * 40 for i in range(24)), tuple(i * 40 for i in range(24))),
        multipliers=([3] * 24, [5] * 24),
        primes=([37] * 24, [37] * 24),
        compressed_vocab_size=99092,
    )
    fake_cfg = SimpleNamespace(
        text={
            "engram_layer_ids": [1, 14],
            "engram_vocab_size": 16000000,
            "engram_compressed_vocab_size": 99092,
            "engram_num_embeddings": [rows_l1, rows_l14],
        }
    )

    def _make_manifest(root: Path, *, int4: bool):
        w_cols, w_dt = (128, "U8") if int4 else (256, "F8_E4M3")
        s_bytes, s_dt = (16, "F16") if int4 else (8, "F8_E8M0")
        tensors = {}
        for L, r in ((1, rows_l1), (14, rows_l14)):
            shard_file = root / f"s{L}.safetensors"
            with shard_file.open("wb") as fh:
                fh.truncate(r * (w_cols + s_bytes))
            tensors[f"layers.{L}.engram.embed.weight"] = SimpleNamespace(
                shard=shard_file.name, offset=0, shape=(r, w_cols), dtype=w_dt
            )
            tensors[f"layers.{L}.engram.embed.scale"] = SimpleNamespace(
                shard=shard_file.name, offset=r * w_cols, shape=(r, 8), dtype=s_dt
            )
        return SimpleNamespace(snapshot=root, metadata_path=root, tensors=tensors)

    int4_dir = tmp_path / "int4_ckpt"
    fp8_dir = tmp_path / "fp8_ckpt"
    int4_dir.mkdir()
    fp8_dir.mkdir()
    int4_manifest = _make_manifest(int4_dir, int4=True)
    fp8_manifest = _make_manifest(fp8_dir, int4=False)

    monkeypatch.setattr("transformers.PreTrainedTokenizerFast", lambda **_kw: object())
    monkeypatch.setattr(ds41_engram.engram, "build_compressed_token_map", lambda _tok: (list(range(16)), 99092))
    monkeypatch.setattr(ds41_engram.engram, "build_geometry", lambda **_kw: fake_geom)
    monkeypatch.setattr(
        "ignition.preparation.persistent.persistent_copy",
        lambda t, **_kw: t.clone(),
    )
    monkeypatch.setattr(
        ds41_engram,
        "persistent_copy",
        lambda t, **_kw: t.clone(),
    )
    monkeypatch.setattr(
        ds41_engram,
        "persistent_zeros",
        lambda shape, dtype, device, **_kw: torch.zeros(shape, dtype=dtype, device=device),
    )
    monkeypatch.setattr(
        "ignition.components.readiness.ReadinessTimings.allocate",
        staticmethod(lambda frame, n: SimpleNamespace(timestamps=torch.zeros(n), frame=frame)),
    )
    monkeypatch.setattr(
        "ignition.preparation.checkpoint.inspect_indexed_checkpoint",
        lambda p: fp8_manifest if Path(p) == fp8_dir.resolve() else int4_manifest,
    )

    host_alloc = lambda name, shape, dtype: _FakeHostRegion(name, shape, dtype)
    # 1) INT4 auto-detection (with host staging on CPU so no CUDA Event record is called).
    tables_i4 = ds41_engram.Tables.prepare(
        int4_manifest,
        fake_cfg,
        tokens=16,
        device=torch.device("cpu"),
        sequence=torch.zeros(1, dtype=torch.int64),
        frame=torch.zeros(1, dtype=torch.int32),
        host_allocator=host_alloc,
        shard=TensorParallelShard(0, 2),
        engram_staging_host=True,
    )
    assert tables_i4.encoding == "INT4_FP16_BLOCK32"
    assert tables_i4.weight_row_bytes == 128
    assert tables_i4.scale_row_bytes == 16
    assert tables_i4.inputs[1].weights.shape[-1] == 128
    assert tables_i4.inputs[1].scales.shape[-1] == 16
    meta_i4 = tables_i4.export_metadata()
    assert meta_i4["tables"][0]["encoding"] == "INT4_FP16_BLOCK32"
    assert tables_i4.resident_catalog()["tables"][0]["planes"][0]["row_bytes"] == 128
    assert tables_i4.resident_catalog()["tables"][0]["planes"][1]["row_bytes"] == 16

    # 2) FLARE_ENGRAM_TABLES_DIR pointing to stock FP8 Engram overrides INT4 seamlessly.
    monkeypatch.setenv("FLARE_ENGRAM_TABLES_DIR", str(fp8_dir))
    tables_fp8 = ds41_engram.Tables.prepare(
        int4_manifest,
        fake_cfg,
        tokens=16,
        device=torch.device("cpu"),
        sequence=torch.zeros(1, dtype=torch.int64),
        frame=torch.zeros(1, dtype=torch.int32),
        host_allocator=host_alloc,
        shard=TensorParallelShard(0, 2),
        engram_staging_host=True,
    )
    assert tables_fp8.encoding == "FP8_E4M3_E8M0"
    assert tables_fp8.weight_row_bytes == 256
    assert tables_fp8.scale_row_bytes == 8
    assert tables_fp8.export_metadata()["tables"][0]["encoding"] == "FP8_E4M3_E8M0"


# ---------------------------------------------------------------------------
# 6. Capture-safe exl3_do_i8 wrapper contracts & pre-compiled sm_120a .so
# ---------------------------------------------------------------------------


def test_precompiled_sm120a_extensions_import_and_exports() -> None:
    ext_xmoe = xmoe.extension()
    ext_merges = merges.extension()
    for sym in (
        "exl3_moe",
        "xmoe_do_moe",
        "xmoe_do_i8_moe",
        "xmoe_do_i8_info",
        "xmoe_decode_prep",
        "xmoe_set_lock_buffers",
        "xmoe_lock_buffer_bytes",
    ):
        assert hasattr(ext_xmoe, sym), f"missing {sym} in precompiled ds41_xmoe extension"
    for sym in ("xmoe_decode_prep_mapped", "xmoe_epilogue_add"):
        assert hasattr(ext_merges, sym), f"missing {sym} in precompiled ds41_exl3_merges extension"
    info = ext_xmoe.xmoe_do_i8_info()
    assert "capture-safe" in info


def test_exl3_do_i8_source_is_capture_safe_and_skips_cold_rows() -> None:
    src = (xmoe.KERNELS / "quant" / "exl3_do_i8.cu").read_text()
    code_lines = "\n".join(line.split("//", 1)[0] for line in src.splitlines())
    assert "torch::empty" not in code_lines
    assert "index_select" not in code_lines
    assert "static torch::Tensor" not in code_lines
    # All 7 elementwise kernels skip cold rows (e < 0).
    assert code_lines.count("if (e < 0) return;") >= 7
    assert "xmoe_do_build_jobs_on_stream" in code_lines


def test_do_i8_wrapper_dispatch_and_contracts(monkeypatch) -> None:
    assert normalize_prefill_mode("do_fp16") == "do_fp16"
    assert normalize_prefill_mode("do") == "do_fp16"
    assert normalize_prefill_mode("do_i8") == "do_i8"
    assert normalize_prefill_mode("group") == "group"
    with pytest.raises(ValueError):
        normalize_prefill_mode("invalid_mode")

    assert do_job_capacity(16384 * 6, 384) == (16384 * 6) // 128 + 384
    assert do_i8_scale_floats(24576, 1152) == 24576 * (2 * 40 + 9)

    # Verify _launch_do dispatches cleanly to xmoe_do_i8_moe with pre-allocated sc & ctr (and falls back when local < 640).
    routed, local = 256, 1152
    slab = torch.zeros((9, 4), dtype=torch.int64)
    ptrs = {k: slab[i] for i, k in enumerate(POINTER_ORDER)}
    bank = Exl3Experts(
        hot_trellis={"w1": None, "w3": None, "w2": None},
        cold_trellis={"w1": None, "w3": None, "w2": None},
        cold_regions={},
        suh={},
        svh={},
        pointer_slab=slab,
        pointers=ptrs,
        bits=3,
        codebook="mul1",
        hot_rows=2,
        num_experts=4,
        local_intermediate=local,
        prefill_mode="do_i8",
    )
    fake_ext = MagicMock()
    monkeypatch.setattr(
        "ignition.preparation.persistent.persistent_empty",
        lambda shape, dtype, device, **_kw: torch.empty(shape, dtype=dtype, device=device),
    )
    monkeypatch.setattr(
        "ignition.preparation.persistent.persistent_zeros",
        lambda shape, dtype, device, **_kw: torch.zeros(shape, dtype=dtype, device=device),
    )
    buf = torch.empty(routed * (2 * xmoe.HIDDEN + 2 * local), dtype=torch.float16)
    hidden = torch.zeros((64, xmoe.HIDDEN), dtype=torch.float16)
    out = torch.zeros((64, xmoe.HIDDEN), dtype=torch.float32)
    counts = torch.zeros((5,), dtype=torch.int64)
    tok = torch.zeros((routed,), dtype=torch.int64)
    wts = torch.zeros((routed,), dtype=torch.float16)
    row_exp = torch.full((routed,), -1, dtype=torch.int32)

    parked_experts_mod._launch_do(fake_ext, bank, hidden, out, counts, tok, wts, row_exp, buf, 10.0, mode="do_i8")
    assert fake_ext.xmoe_do_i8_moe.call_count == 1
    assert fake_ext.xmoe_do_moe.call_count == 0
    call_args = fake_ext.xmoe_do_i8_moe.call_args.args
    sc_arg, ctr_arg = call_args[23], call_args[24]
    assert sc_arg.dtype == torch.float32 and sc_arg.numel() >= do_i8_scale_floats(routed, local)
    assert ctr_arg.dtype == torch.int32 and ctr_arg.numel() == 2

    parked_experts_mod._launch_do(fake_ext, bank, hidden, out, counts, tok, wts, row_exp, buf, 10.0, mode="do_fp16")
    assert fake_ext.xmoe_do_moe.call_count == 1

    # Fallback to xmoe_do_moe if local_intermediate < 640 (e.g. TP=6 inter=384).
    bank_narrow = Exl3Experts(**{**bank.__dict__, "local_intermediate": 384})
    buf_narrow = torch.empty(routed * (2 * xmoe.HIDDEN + 2 * 384), dtype=torch.float16)
    parked_experts_mod._launch_do(
        fake_ext, bank_narrow, hidden, out, counts, tok, wts, row_exp, buf_narrow, 10.0, mode="do_i8"
    )
    assert fake_ext.xmoe_do_moe.call_count == 2


def test_decoder_prepare_routed_experts_routes_exl3_experts() -> None:
    slab = torch.zeros((9, 4), dtype=torch.int64)
    ptrs = {k: slab[i] for i, k in enumerate(POINTER_ORDER)}
    bank = Exl3Experts(
        hot_trellis={"w1": None, "w3": None, "w2": None},
        cold_trellis={"w1": None, "w3": None, "w2": None},
        cold_regions={},
        suh={},
        svh={},
        pointer_slab=slab,
        pointers=ptrs,
        bits=3,
        codebook="mul1",
        hot_rows=2,
        num_experts=4,
        local_intermediate=1152,
        prefill_mode="do_fp16",
    )
    src = torch.zeros((8, xmoe.HIDDEN), dtype=torch.bfloat16)
    ids = torch.zeros((8, 6), dtype=torch.int32)
    wts = torch.zeros((8, 6), dtype=torch.float32)
    out = torch.zeros((8, xmoe.HIDDEN), dtype=torch.bfloat16)
    prepared = decoder._prepare_routed_experts(
        src, bank, ids, wts, out, session=None, name="l0.experts", workspace=None, limit=10.0
    )
    assert isinstance(prepared, PreparedExl3Experts)
    assert prepared.plan is None
    assert prepared.prefill_mode == "do_fp16"
