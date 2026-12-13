"""A prefill context gather prepares ring windows only with a records runtime and binds one transport.

The race itself, peer memory, capture and replay run on four GPUs in
tests/recipes/test_glm53_context_transport_tp_cuda.py, which also checks that the winner is bound to the
gather it registered.
"""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch


def _context(selection_tuning=None, *, records=object()):
    from hyperflare_recipes.recipes.glm53.dcp import ContextParallel, ContextShards

    coordinator = SimpleNamespace(ranks=(0, 1, 2, 3), group=object(), barrier=lambda *args: None)
    return ContextParallel(ContextShards.on(0, 4, "cpu"), heads=None, candidates=None,
        coordinator=coordinator, records=records, selection_tuning=selection_tuning)


def _scratch(positions=4096, window=1024):
    return SimpleNamespace(slab=torch.zeros(positions, 132, dtype=torch.int32),
        records=torch.zeros(4, window * 528, dtype=torch.uint8), record_counts=torch.zeros(4, dtype=torch.int64))


def test_trial_context_must_not_register_the_models_gathers():
    from hyperflare_recipes.recipes.glm53 import selection_tuning as tuning

    with pytest.raises(ValueError):
        tuning.ContextGatherTuning(_context(selection_tuning=object()))


def test_gathers_of_one_preparation_share_one_slab_shape(monkeypatch):
    from hyperflare_recipes.recipes.glm53 import dcp, selection_tuning as tuning

    monkeypatch.setattr(dcp, "PreparedVarlenGather", lambda *args, **kwargs: object())
    registry = tuning.ContextGatherTuning(_context())
    context = replace(_context(), selection_tuning=registry)
    dcp.PreparedContextGather(None, _scratch(), context, session=None, name="a")
    with pytest.raises(ValueError, match="share one slab shape"):
        dcp.PreparedContextGather(None, _scratch(8192, 1024), context, session=None, name="b")


def _prefill_gather(monkeypatch, *, remote, records, window=True):
    from hyperflare_recipes.recipes.glm53 import dcp
    from hyperflare_recipes.recipes.glm53.dcp import ContextParallel, ContextShards
    from hyperflare_recipes.recipes.glm53.mla import MLAScratch

    monkeypatch.setattr(dcp, "PreparedVarlenGather", lambda *args, **kwargs: object())
    scratch = MLAScratch.allocate(1, 16, 1, "prefill", "cpu", context_ranks=4,
                                  remote=remote, gather_context=records and window)
    context = ContextParallel(ContextShards.on(0, 4, "cpu"), heads=None, candidates=None,
        coordinator=None, remote=remote, records=object() if records else None)
    return scratch, dcp.PreparedContextGather(None, scratch, context, session=None, name="fixture")


@pytest.mark.parametrize("remote,records,expected", [(False, False, "pull"), (False, True, "pull"), (True, True, "ring")])
def test_context_gather_prepares_windows_only_with_a_records_runtime(monkeypatch, remote, records, expected):
    scratch, gather = _prefill_gather(monkeypatch, remote=remote, records=records)
    assert gather.implementation == expected
    assert bool(gather.windows) == bool(scratch.records.numel()) == records
    assert gather.uses_records == (expected == "ring")


def test_context_gather_rejects_a_records_runtime_without_scratch_records(monkeypatch):
    with pytest.raises(ValueError, match="require scratch records"):
        _prefill_gather(monkeypatch, remote=False, records=True, window=False)


def test_context_gather_binds_only_prepared_implementations(monkeypatch):
    _, gather = _prefill_gather(monkeypatch, remote=False, records=True)
    gather.bind("ring")
    assert gather.implementation == "ring"
    assert gather.uses_records
    gather.bind("hybrid")
    assert gather.implementation == "hybrid"
    assert gather.uses_records
    gather.bind("pull")
    assert gather.implementation == "pull"
    assert not gather.uses_records
    with pytest.raises(ValueError):
        gather.bind("tree")
    _, without = _prefill_gather(monkeypatch, remote=False, records=False)
    with pytest.raises(ValueError):
        without.bind("ring")
    with pytest.raises(ValueError):
        without.bind("hybrid")
    _, remote_gather = _prefill_gather(monkeypatch, remote=True, records=True)
    remote_gather.bind("ring")
    with pytest.raises(ValueError):
        remote_gather.bind("pull")
    with pytest.raises(ValueError):
        remote_gather.bind("hybrid")


@pytest.mark.parametrize("mode,remote,records,bound,allocated", [
    ("prefill", False, True, "ring", True),
    ("prefill", False, True, "hybrid", True),
    # Peer pull never packs records, so a host where it wins keeps the memory.
    ("prefill", False, True, "pull", False),
    ("prefill", True, True, None, True),
    ("prefill", False, False, None, False),
    ("decode", False, False, None, False)])
def test_forward_allocates_records_only_for_the_selected_ring(monkeypatch, mode, remote, records, bound, allocated):
    from hyperflare_recipes.recipes.glm53.mla import MLAScratch, PreparedGlmMLA

    prepared = object.__new__(PreparedGlmMLA)
    prepared.heads, prepared.blocks, prepared.mode, prepared.device = 16, 1, mode, "cpu"
    prepared.context_ranks, prepared.remote = 4, remote
    prepared.context_gather = None
    if mode == "prefill":
        scratch, prepared.context_gather = _prefill_gather(monkeypatch, remote=remote, records=records)
        if bound:
            prepared.context_gather.bind(bound)
    class Allocated(Exception):
        pass
    allocate = MLAScratch.allocate
    def capture(cls, *args, **kwargs):
        raise Allocated(allocate(*args, **kwargs))
    monkeypatch.setattr(MLAScratch, "allocate", classmethod(capture))
    with pytest.raises(Allocated) as raised:
        prepared.forward(torch.zeros(1, 4096, dtype=torch.bfloat16), None)
    s = raised.value.args[0]
    assert bool(s.records.numel()) == bool(s.record_counts.numel()) == allocated
    if allocated:
        # The windows were prepared for this row width, and the pack view the ring path takes must accept it.
        assert s.records.shape == scratch.records.shape and s.record_counts.shape == scratch.record_counts.shape
        assert s.records.view(torch.uint8).view(torch.int32).shape[1] // 132 == prepared.context_gather.window


def test_context_across_hosts_requires_its_records_runtime(monkeypatch):
    from hyperflare_recipes.recipes.glm53 import dcp
    from hyperflare_recipes.recipes.glm53.dcp import ContextParallel, ContextShards

    context = ContextParallel(ContextShards.on(0, 4, "cpu"), heads=None, candidates=None,
                              coordinator=None, remote=True, records=None)
    with pytest.raises(ValueError, match="records runtime"):
        dcp.PreparedContextGather(None, _scratch(), context, session=None, name="fixture")


@pytest.mark.parametrize("agreed", [True, False])
def test_every_rank_must_select_the_same_transport(agreed):
    from hyperflare_recipes.recipes.glm53 import selection_tuning as tuning

    context = _context()
    context.coordinator.same_on_every_rank = lambda value: agreed
    registry = tuning.ContextGatherTuning(context)
    if agreed:
        registry._require_agreement("ring")
    else:
        with pytest.raises(RuntimeError, match="different prefill context transports"):
            registry._require_agreement("ring")


def test_context_gather_plans_match_ring_and_hybrid_only(monkeypatch):
    from hyperflare_recipes.recipes.glm53 import dcp

    created = []
    def fake_varlen(*args, name, **kwargs):
        plan = f"plan:{name}"
        created.append(plan)
        return SimpleNamespace(plan=plan)

    monkeypatch.setattr(dcp, "PreparedVarlenGather", fake_varlen)
    gather = dcp.PreparedContextGather(None, _scratch(positions=16384, window=1024), _context(),
                                       session=None, name="layer0")
    assert len(gather.windows) == 4
    assert gather.plans("pull") == ()
    assert gather.plans("ring") == gather.plans("hybrid")
    assert gather.plans("hybrid") == tuple((f"window{i * 1024}", created[i]) for i in range(4))


def test_context_gather_dispatch_uses_fused_counts_and_hybrid_cutoff(monkeypatch):
    from hyperflare_recipes.recipes.glm53 import dcp

    calls = []

    class FakeVarlen:
        def __init__(self, *args, name, **kwargs):
            self.name = name
            self.plan = f"plan:{name}"

        def __call__(self, *, output, counts):
            calls.append(("gather", self.name, output.shape, counts.shape))

    monkeypatch.setattr(dcp, "PreparedVarlenGather", FakeVarlen)
    monkeypatch.setattr(dcp, "pull_context",
                        lambda peers, table, end, slab, shards, *, max_end=0: calls.append(("pull", max_end)))
    monkeypatch.setattr(dcp, "pack_records",
                        lambda cache, table, end, records, shards, first, *, counts=None, min_end=0, rows=None:
                        calls.append(("pack", first, counts is not None, min_end, rows)))
    monkeypatch.setattr(dcp, "scatter_records",
                        lambda records, end, slab, shards, first, *, min_end=0:
                        calls.append(("scatter", first, min_end)))
    monkeypatch.setattr(dcp, "window_counts",
                        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("unfused window_counts called")))

    scratch = _scratch(positions=8192, window=1024)
    state = SimpleNamespace(cache=torch.zeros(2048, 132, dtype=torch.int32),
                            peers=torch.zeros(4, dtype=torch.int64))
    gather = dcp.PreparedContextGather(state, scratch, _context(), session=None, name="ctx")
    table = torch.zeros(8, dtype=torch.int32)
    end = torch.tensor([64], dtype=torch.int64)

    gather(scratch, table, end, implementation="pull")
    assert calls == [("pull", 0)]

    calls.clear()
    gather(scratch, table, end, implementation="ring")
    assert calls == [
        ("pack", 0, True, 0, 8192),
        ("gather", "ctx.gather_records0", scratch.records.shape, scratch.record_counts.shape),
        ("scatter", 0, 0),
        ("pack", 1024, True, 0, 8192),
        ("gather", "ctx.gather_records1024", scratch.records.shape, scratch.record_counts.shape),
        ("scatter", 1024, 0),
    ]

    calls.clear()
    gather(scratch, table, end, implementation="hybrid")
    threshold = dcp.HYBRID_PULL_THRESHOLD
    assert calls == [
        ("pull", threshold),
        ("pack", 0, True, threshold, 8192),
        ("gather", "ctx.gather_records0", scratch.records.shape, scratch.record_counts.shape),
        ("scatter", 0, threshold),
        ("pack", 1024, True, threshold, 8192),
        ("gather", "ctx.gather_records1024", scratch.records.shape, scratch.record_counts.shape),
        ("scatter", 1024, threshold),
    ]

    with pytest.raises(ValueError, match="not prepared"):
        gather(scratch, table, end, implementation="tree")

    # Direct implementation= overrides must enforce the same eligibility rules as bind().
    _, without = _prefill_gather(monkeypatch, remote=False, records=False)
    for bad in ("ring", "hybrid"):
        with pytest.raises(ValueError, match="not prepared"):
            without(scratch, table, end, implementation=bad)
    _, remote_gather = _prefill_gather(monkeypatch, remote=True, records=True)
    for bad in ("pull", "hybrid"):
        with pytest.raises(ValueError, match="not prepared"):
            remote_gather(scratch, table, end, implementation=bad)


@pytest.mark.parametrize("world", [2, 4])
def test_launch_grids_are_bounded_on_million_position_slabs(monkeypatch, world):
    from hyperflare_recipes.recipes.glm53 import dcp

    launches = []
    monkeypatch.setattr(dcp, "_launch", lambda kernel, grid, args, **meta: launches.append((kernel, grid, args, meta)))

    shards = dcp.ContextShards.on(0, world, "cpu")
    addresses = torch.zeros(world, dtype=torch.int64)
    table = torch.zeros(1024, dtype=torch.int32)
    end = torch.tensor([64], dtype=torch.int64)
    slab = torch.empty((1_048_576, 132), dtype=torch.int32)
    cache = torch.empty((16, 132), dtype=torch.int32)
    records = torch.empty((world, dcp.WINDOW_RECORDS * 528), dtype=torch.uint8)
    counts = torch.zeros(world, dtype=torch.int64)

    dcp.pull_context(addresses, table, end, slab, shards)
    dcp.pull_context(addresses, table, end, slab, shards, max_end=dcp.HYBRID_PULL_THRESHOLD)
    dcp.pack_records(cache, table, end, records, shards, 0)
    dcp.pack_records(cache, table, end, records, shards, 0, counts=counts, min_end=dcp.HYBRID_PULL_THRESHOLD)
    dcp.scatter_records(records, end, slab, shards, 0, min_end=dcp.HYBRID_PULL_THRESHOLD)

    assert launches[0][0] is dcp._pull_context
    assert launches[0][1] == (dcp._MAX_PULL_BLOCKS,)
    assert launches[0][3]["MAX_END"] == 0

    assert launches[1][0] is dcp._pull_context
    assert launches[1][1] == (dcp.HYBRID_PULL_THRESHOLD // dcp._PULL_TOKENS,)
    assert launches[1][3]["MAX_END"] == dcp.HYBRID_PULL_THRESHOLD

    assert launches[2][0] is dcp._pack_records
    assert launches[2][1] == (dcp._MAX_WINDOW_BLOCKS,)
    assert launches[2][3]["WINDOW"] == dcp.WINDOW_RECORDS
    assert launches[2][3]["MIN_END"] == 0

    assert launches[3][0] is dcp._pack_records_with_counts
    assert launches[3][1] == (dcp._MAX_WINDOW_BLOCKS,)
    assert launches[3][3]["WINDOW"] == dcp.WINDOW_RECORDS
    assert launches[3][3]["COUNT_BLOCK"] == 4
    assert launches[3][3]["MIN_END"] == dcp.HYBRID_PULL_THRESHOLD

    assert launches[4][0] is dcp._scatter_records
    assert launches[4][1] == (dcp._MAX_SCATTER_BLOCKS, world)
    assert launches[4][3]["WINDOW"] == dcp.WINDOW_RECORDS
    assert launches[4][3]["MIN_END"] == dcp.HYBRID_PULL_THRESHOLD

    with pytest.raises(ValueError, match="max_end"):
        dcp.pull_context(addresses, table, end, slab, shards, max_end=-1)
    with pytest.raises(ValueError, match="min_end"):
        dcp.pack_records(cache, table, end, records, shards, 0, min_end=-1)
    with pytest.raises(ValueError, match="min_end"):
        dcp.scatter_records(records, end, slab, shards, 0, min_end=-1)
    with pytest.raises(ValueError, match="counts must be"):
        dcp.pack_records(cache, table, end, records, shards, 0, counts=torch.zeros(world, dtype=torch.int32))
    with pytest.raises(ValueError, match="counts must be"):
        dcp.pack_records(cache, table, end, records, shards, 0, counts=torch.zeros(world - 1, dtype=torch.int64))
    with pytest.raises(ValueError, match="counts must be"):
        dcp.pack_records(cache, table, end, records, shards, 0, counts=torch.zeros(world * 2, dtype=torch.int64)[::2])
    with pytest.raises(ValueError, match="rows must be"):
        dcp.pack_records(cache, table, end, records, shards, 0, rows=-1)
    # Explicit rows cap is forwarded to both pack kernels.
    launches.clear()
    dcp.pack_records(cache, table, end, records, shards, 0, counts=counts, rows=12345)
    dcp.pack_records(cache, table, end, records, shards, 0, rows=12345)
    assert launches[0][0] is dcp._pack_records_with_counts
    assert launches[0][2][-1] == 12345
    assert launches[1][0] is dcp._pack_records
    assert launches[1][2][-1] == 12345


@pytest.mark.parametrize("world", [2, 4])
@pytest.mark.parametrize("end_val", [0, 1, 5, 37, 64, 255, 256, 257, 4096, 8191, 262144])
def test_hybrid_cutoff_and_scatter_bijection_reference(world, end_val):
    from hyperflare_recipes.recipes.glm53.dcp import HYBRID_PULL_THRESHOLD, window_counts

    threshold = HYBRID_PULL_THRESHOLD
    pull_end = end_val if end_val <= threshold else 0
    ring_end = end_val if end_val > threshold else 0
    # Exactly one side handles any positive end; zero does nothing on both sides.
    assert pull_end + ring_end == end_val
    assert not (pull_end and ring_end)

    window = 65536
    span = 4 * world
    end_tensor = torch.tensor([ring_end], dtype=torch.int64)
    total_bytes = 0
    for first in range(0, 262144 // world, window):
        expected = window_counts(end_tensor, world, first, window)
        fused = []
        for owner in range(world):
            owned = (ring_end // span) * 4 + min(max(ring_end % span - owner * 4, 0), 4)
            limit = min(max(owned - first, 0), window)
            fused.append(limit * 528)
            # Bijection check at window boundaries: local < owned iff token < ring_end.
            if limit > 0:
                last_local = first + limit - 1
                last_token = (last_local // 4) * span + owner * 4 + last_local % 4
                assert last_token < ring_end
            if first + limit == owned:
                next_token = (owned // 4) * span + owner * 4 + owned % 4
                assert next_token >= ring_end
        assert expected.tolist() == fused
        total_bytes += sum(fused)
    assert total_bytes == ring_end * 528


@pytest.mark.parametrize("positions", [1, 64, 256, 257, 258, 384, 512, 4096, 8186, 8187, 8191, 8192, 1_048_576])
def test_race_schedule_covers_reachable_sides_and_untimed_holdouts(positions):
    from hyperflare_recipes.recipes.glm53.dcp import HYBRID_PULL_THRESHOLD
    from hyperflare_recipes.recipes.glm53.selection_tuning import _race_schedule

    supports_hybrid, short_raced, long_raced, holdouts = _race_schedule(positions)
    raced = (*short_raced, *long_raced)
    assert len(raced) == len(set(raced))
    assert all(1 <= n <= positions for n in (*raced, *holdouts))

    if positions <= HYBRID_PULL_THRESHOLD:
        assert not supports_hybrid
        assert short_raced == ()
        assert len(holdouts) == 1
        if positions > len(raced):
            assert holdouts[0] not in raced
    else:
        assert supports_hybrid
        assert short_raced == (5, 64, HYBRID_PULL_THRESHOLD)
        assert all(n <= HYBRID_PULL_THRESHOLD for n in short_raced)
        assert all(HYBRID_PULL_THRESHOLD < n <= positions for n in long_raced)
        assert len(holdouts) == 2
        short_h, long_h = holdouts
        assert 1 <= short_h <= HYBRID_PULL_THRESHOLD and short_h not in raced
        assert HYBRID_PULL_THRESHOLD < long_h <= positions
        # Whenever an untimed length exists above HYBRID_PULL_THRESHOLD, the long holdout must be untimed.
        untimed_long = [n for n in range(HYBRID_PULL_THRESHOLD + 1, positions + 1) if n not in raced]
        if untimed_long:
            assert long_h not in raced
        else:
            assert long_h == positions


@pytest.mark.parametrize("positions,stage1,stage2,agree,expected", [
    (16384, "pull", None, [True], "pull"),
    (16384, "ring", "hybrid", [True, True], "hybrid"),
    (16384, "ring", "ring", [True, True], "ring"),
    (16384, "ring", None, [False], None),
    (16384, "ring", "hybrid", [True, False], None),
    # Intermediate slab where positions // 2 + 3 <= 256 still validates both sides of 256.
    (384, "ring", "hybrid", [True, True], "hybrid"),
    # Small slab (<= 256) has no ring branch for hybrid, so Stage 2 is skipped even when ring wins Stage 1.
    (256, "ring", None, [True], "ring"),
])
def test_context_gather_tuning_two_stage_race_and_holdouts(monkeypatch, positions, stage1, stage2, agree, expected):
    from contextlib import nullcontext
    from hyperflare_recipes.recipes.glm53 import dcp, selection_tuning as tuning

    window = 512
    race_calls = []
    race_sessions = []
    clock_locks = []
    holdout_runs = []

    class FakeFixture:
        def __init__(self, pos, win, context, session):
            self.positions = pos
            self.window = win
            (self.supports_hybrid, self.short_raced, self.long_raced,
             self.holdouts) = tuning._race_schedule(pos)
            self.raced = (*self.short_raced, *self.long_raced)
            self.lengths = (*self.raced, *self.holdouts)
            self.short_indices = tuple(range(len(self.short_raced)))
            self.long_indices = tuple(range(len(self.short_raced), len(self.raced)))
            self.holdout_indices = tuple(range(len(self.raced), len(self.lengths)))
            self.step = 0
            self.scratch = SimpleNamespace(slab=torch.zeros(pos, 132, dtype=torch.int32))
            self.shared = SimpleNamespace(close=lambda: None)
            windows = tuple((f"window{first}", "plan0") for first in range(0, pos // context.shards.world, win))
            self.operation = SimpleNamespace(
                window=win,
                plans=lambda kind: windows if kind in ("ring", "hybrid") else (),
            )
            kinds = dcp.PreparedContextGather.IMPLEMENTATIONS if self.supports_hybrid else ("pull", "ring")
            self.forwards = {kind: (lambda k=kind: None) for kind in kinds}
            self.nbytes = 4096
            self.validated = []

        def produce(self, index):
            self.step = index

        def reset(self):
            pass

        def validate(self):
            self.validated.append(self.lengths[self.step])

    created_fixtures = []

    def make_fixture(pos, win, context, session):
        f = FakeFixture(pos, win, context, session)
        created_fixtures.append(f)
        return f

    class FakeTrials:
        def tune(self, show_progress=False):
            pass

        def _tuning_clocks(self):
            clock_locks.append(1)
            return nullcontext()

    def fake_race_session(*args, **kwargs):
        race_sessions.append(kwargs)
        return nullcontext("shared-race-session")

    def fake_capture(forwards, signatures, **kwargs):
        compiled = {}
        for kind in forwards:
            class FakeForward:
                def __init__(self, name):
                    self.name = name

                def __call__(self):
                    holdout_runs.append((self.name, created_fixtures[-1].lengths[created_fixtures[-1].step]))

                def retire_after_capture(self):
                    pass

            compiled[kind] = FakeForward(kind)
        return {}, compiled

    def fake_race(candidates, **kwargs):
        race_calls.append((tuple(candidates), kwargs))
        impl = stage1 if len(race_calls) == 1 else stage2
        return dict(implementation=impl, source="benchmarked", cache_hits=0,
                    benchmarked_candidates=len(candidates), rejected_candidates=0, coverage={})

    agree_iter = iter(agree)
    context = _context()
    context.coordinator.same_on_every_rank = lambda value: next(agree_iter)

    monkeypatch.setattr(tuning, "_Fixture", make_fixture)
    monkeypatch.setattr(tuning, "trial_session", lambda *args, **kwargs: nullcontext(FakeTrials()))
    monkeypatch.setattr(tuning, "capture_forwards", fake_capture)
    monkeypatch.setattr(tuning, "plan_identity", lambda plan: plan)
    monkeypatch.setattr(tuning, "composition_race_session", fake_race_session)
    monkeypatch.setattr(tuning, "race_compositions", fake_race)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device=None: None)
    monkeypatch.setattr(torch.cuda, "Stream", lambda device=None: None)
    monkeypatch.setattr(torch.cuda, "graph_pool_handle", lambda: None)

    monkeypatch.setattr(dcp, "PreparedVarlenGather", lambda *args, **kwargs: SimpleNamespace(plan="plan0"))
    registry = tuning.ContextGatherTuning(context)
    gather = dcp.PreparedContextGather(None, _scratch(positions, window),
                                       replace(context, selection_tuning=registry), session=None, name="g0")

    if expected is None:
        with pytest.raises(RuntimeError, match="different prefill context transports"):
            registry.tune(session=None)
        # Stage 1 disagreement must abort before Stage 2 runs.
        assert len(race_calls) == (1 if stage2 is None else 2)
        assert gather.implementation == "pull"
        assert not holdout_runs
        return

    report = registry.tune(session=None)
    fixture = created_fixtures[-1]
    assert report["implementation"] == expected
    assert report["positions"] == positions
    assert gather.implementation == expected
    assert len(clock_locks) == 1
    assert len(race_sessions) == 1
    assert fixture.validated == list(fixture.holdouts)
    assert holdout_runs == [(expected, h) for h in fixture.holdouts]

    assert race_calls[0][0] == ("pull", "ring")
    assert race_calls[0][1]["operation"] == "glm-prefill-context"
    assert race_calls[0][1]["workload"]["lengths"] == fixture.long_raced
    assert race_calls[0][1]["race_session"] == "shared-race-session"

    if stage1 == "pull" or not fixture.supports_hybrid:
        assert len(race_calls) == 1
        assert "long_race" not in report
    else:
        assert len(race_calls) == 2
        assert race_calls[1][0] == ("ring", "hybrid")
        assert race_calls[1][1]["operation"] == "glm-prefill-context-short"
        assert race_calls[1][1]["geometry"]["threshold"] == dcp.HYBRID_PULL_THRESHOLD
        assert race_calls[1][1]["workload"]["lengths"] == (5, 64, dcp.HYBRID_PULL_THRESHOLD)
        assert race_calls[1][1]["race_session"] == "shared-race-session"
        assert report["long_race"]["implementation"] == "ring"
    # Verify _tune_slab performs no redundant rank-agreement check after _race returns.
    assert list(agree_iter) == []


@pytest.mark.parametrize("bad_positions", ["4096", "8193"])
def test_tp4_latency_benchmark_rejects_invalid_positions_before_spawn(monkeypatch, tmp_path, bad_positions):
    from tests.recipes import test_glm53_context_transport_tp_cuda as tp_mod

    monkeypatch.setenv("FLARE_GLM53_BENCH_POSITIONS", bad_positions)
    with pytest.raises(ValueError, match="1024-aligned"):
        tp_mod.test_context_transport_short_vs_long_latency_tp4(tmp_path)


def test_tp4_model_path_test_skips_when_checkpoint_snapshot_absent(monkeypatch, tmp_path):
    from tests.recipes import test_glm53_context_transport_tp_cuda as tp_mod

    monkeypatch.setenv("FLARE_GLM53_SNAPSHOT", str(tmp_path / "missing-glm53-snapshot"))
    with pytest.raises(pytest.skip.Exception, match="checkpoint snapshot not present"):
        tp_mod.test_glm_mla_prefill_ring_matches_peer_pull_tp4(tmp_path, False)
