"""Peer pull and the counted ring each reproduce the latent bytes on four GPUs, and the race binds its winner.

The model-path test runs PreparedGlmMLA prefill with each transport on identical inputs.
"""

from datetime import timedelta
import json
import os
from pathlib import Path

import pytest
import torch

pytestmark = pytest.mark.skipif(os.environ.get("FLARE_RUN_TP_CUDA_TESTS") != "1",
                              reason="requires four explicitly assigned CUDA devices")


def _worker(rank, rendezvous, cache_dir):
    from ignition import runtime_patches
    runtime_patches.apply()
    import torch.distributed as dist
    from ignition.preparation.capture import capture_forwards
    from ignition.preparation.collectives import CollectivePreparation
    from hyperflare_recipes.components.collectives import create_varlen_gather_runtime
    from ignition.preparation.execution import GraphSignature
    from ignition.preparation.tuning import RecordedPreparationSession
    from hyperflare_recipes.recipes.glm53.dcp import ContextParallel, ContextShards
    # The trial fixture is private to the tuning module; this test drives it directly to replay
    # each transport against the race's oracle.
    from hyperflare_recipes.recipes.glm53.selection_tuning import ContextGatherTuning, _Fixture

    torch.set_num_threads(2)
    torch.set_grad_enabled(False)
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=4,
                            timeout=timedelta(minutes=5))
    runtime, fixture, graphs = None, None, {}
    try:
        coordinator = CollectivePreparation(dist.group.WORLD)
        runtime = create_varlen_gather_runtime(dist.group.WORLD, device)
        context = ContextParallel(ContextShards.on(rank, 4, device), heads=None, candidates=None,
                                  records=runtime, coordinator=coordinator)
        with RecordedPreparationSession(device=device, checkpoint="context-transport-fixture",
                workload_schema="tp4-dcp4-context", numerical_policy="exact-cache-bytes",
                coordinator=coordinator, compile_workers=4) as session:
            fixture = _Fixture(8192, 512, context, session)
            session.tune(show_progress=False)
            registry = ContextGatherTuning(context)
            registry.register(fixture.operation)
            report = registry.tune(session)
            # The winner is bound to the gather that registered, and every rank bound the same one.
            assert fixture.operation.implementation == report["implementation"]
            bound = [None] * 4
            dist.all_gather_object(bound, fixture.operation.implementation)
            assert len(set(bound)) == 1
            if rank == 0:
                print("context transport race: " + json.dumps(report), flush=True)
            fixture.produce(0)
            signatures = {kind: GraphSignature("prefill", 1, 8192) for kind in fixture.forwards}
            graphs, _ = capture_forwards(fixture.forwards, signatures, session=session, device=device,
                stream=torch.cuda.Stream(device=device), pool=torch.cuda.graph_pool_handle(),
                coordinator=coordinator, report_catalog=False, cache_root=Path(cache_dir))
            # Every transport must reproduce the exact bytes, whichever one the race selected.
            for kind in fixture.forwards:
                for length in (0, 1, 5, 37, 64, 256, 257, 2049, 4096, 8191, 8192):
                    fixture.lengths = (length,)
                    fixture.produce(0)
                    torch.cuda.synchronize(device)
                    coordinator.barrier(f"{kind} context replay", coordinator.ranks)
                    fixture.reset()
                    graphs[kind].replay()
                    torch.cuda.synchronize(device)
                    fixture.validate()
    finally:
        for graph in graphs.values():
            graph.reset()
        if fixture is not None:
            fixture.shared.close()
        if runtime is not None:
            runtime.close()
        dist.destroy_process_group()


def test_prepared_context_transport_tp4(tmp_path):
    import torch.multiprocessing as mp

    mp.spawn(_worker, args=((tmp_path / "gloo").as_uri(), str(tmp_path / "forward-cache")), nprocs=4, join=True)


# The model-path test below attends over a context of four ranks' interleaved records. The local cache holds
# more records than one gather window, and the context ends inside the second window.
PAGES = 260
WINDOW = 65536
ROWS = 128
START = 4 * WINDOW + 200
SELECTED = 2051


def _selection(start, rows, seed):
    """Selected global positions of every row, as the prefill indexer produces them: 512 pools and the tail.

    Choosing the pools here keeps attention independent of the indexer's tie-breaking, and covers the
    records of every owner rank across every window.
    """
    generator = torch.Generator().manual_seed(seed)
    physical = torch.full((rows, SELECTED), -1, dtype=torch.int32)
    lengths = torch.zeros(rows, dtype=torch.int32)
    for row in range(rows):
        length = start + row + 1
        complete = length // 4
        # The last pools lie in the final window of every rank.
        pools = torch.cat([torch.arange(complete - 16, complete),
                           torch.randperm(complete - 16, generator=generator)[:496]])
        chosen = torch.cat([(pools[:, None] * 4 + torch.arange(4)).reshape(-1),
                            torch.arange(length // 4 * 4, length)]).int()
        physical[row, :len(chosen)] = chosen
        lengths[row] = len(chosen)
    return physical, lengths


class _FixedSelection:
    """Attend over a fixed selection in place of the indexer's, which reaches every owner rank and window.

    A forward is serialized to compile, so its parts are module-level classes rather than closures.
    """

    def __init__(self, attention, physical, lengths):
        self.attention, self.physical, self.lengths = attention, physical, lengths

    def __call__(self, s, m, query, selected, selected_lengths):
        from hyperflare_recipes.recipes.glm53.mla import PreparedGlmMLA

        selected.copy_(self.physical)
        selected_lengths.copy_(self.lengths)
        return PreparedGlmMLA.attend_gathered_context(self.attention, s, m, query, selected, selected_lengths)


class _ModelForward:
    """One prefill forward of PreparedGlmMLA whose results are copied into persistent storage."""

    def __init__(self, attention, source, metadata, scratch):
        self.attention, self.source, self.metadata = attention, source, metadata
        self.expanded = torch.zeros_like(scratch.expanded)
        self.output = torch.zeros_like(scratch.output)
        self.slab = torch.zeros_like(scratch.slab)
        # A forward allocates the records of a gather that packs them; the stored shape records whether it did.
        self.records = torch.zeros_like(scratch.records)
        # What the indexer selected for this forward.
        self.selected = torch.zeros_like(scratch.index.physical)
        self.selected_lengths = torch.zeros_like(scratch.index.selected_lengths)
        self.pools = torch.zeros_like(scratch.index.global_pools)

    def __call__(self):
        _, local = self.attention.forward(self.source, self.metadata)
        self.expanded.copy_(local.expanded)
        self.output.copy_(local.output)
        self.slab.copy_(local.slab)
        self.records.copy_(local.records)
        self.selected.copy_(local.index.physical)
        self.selected_lengths.copy_(local.index.selected_lengths)
        self.pools.copy_(local.index.global_pools)


def _oracle_slab(caches, table, end):
    """The slab of the first `end` positions, read from every owner's cache bytes."""
    token = torch.arange(end)
    local = (token // 16) * 4 + token % 4
    record = table[(local // 256).long()].long() * 256 + local % 256
    slab = torch.zeros((PAGES * 256 * 4, 528), dtype=torch.uint8)
    for owner, cache in enumerate(caches):
        mine = (token // 4) % 4 == owner
        slab[token[mine]] = cache.view(-1, 528)[record[mine]]
    return slab


def _model_worker(rank, rendezvous, snapshot, indexer_selects=False, cache_dir=None):
    from dataclasses import replace

    from b12x.attention._shared.mla.reference import pack_mla_kv_cache_reference

    from ignition import runtime_patches
    runtime_patches.apply()
    import torch.distributed as dist
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.components.shared_pages import SharedPages
    from ignition.preparation.capture import capture_forwards
    from ignition.preparation.checkpoint import inspect_indexed_checkpoint
    from ignition.preparation.collectives import CollectivePreparation
    from hyperflare_recipes.components.collectives import create_all_gather_runtime, create_varlen_gather_runtime
    from ignition.preparation.execution import GraphSignature
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession
    from hyperflare_recipes.recipes.glm53.dcp import (HYBRID_PULL_THRESHOLD, ContextParallel, ContextShards, window_counts)
    from hyperflare_recipes.recipes.glm53.indexer import IndexMetadata
    from hyperflare_recipes.recipes.glm53.mla import MLAScratch, MLAState, PreparedGlmMLA
    from hyperflare_recipes.recipes.glm53.model import create_model_tree
    from hyperflare_recipes.recipes.glm53.weights import TEXT_PREFIX, GlmWeightLoader

    torch.set_num_threads(2)
    torch.set_grad_enabled(False)
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=4,
                            timeout=timedelta(minutes=10))
    shared = records = candidates = None
    graphs = {}
    try:
        coordinator = CollectivePreparation(dist.group.WORLD)
        records = create_varlen_gather_runtime(dist.group.WORLD, device)
        candidates = create_all_gather_runtime(dist.group.WORLD, device, max_rows=ROWS, columns=2048 * 4)
        tree = create_model_tree(snapshot)
        with GlmWeightLoader(inspect_indexed_checkpoint(snapshot), device, shard=TensorParallelShard(rank, 4),
                prefixes=(f"{TEXT_PREFIX}.layers.3.self_attn.",)) as loader:
            weights = loader.load_attention(3)
        module = tree.model.language_model.layers[3].self_attn

        # Every rank's latent cache is readable by its peers; the table and the input are the same on every rank.
        shared = SharedPages(dist.group.WORLD, device, PAGES * 256 * 528)
        generator = torch.Generator(device).manual_seed(53 + rank)
        shared.tensor.view(-1, 64, 528).copy_(pack_mla_kv_cache_reference(
            torch.randn(PAGES * 256, 512, device=device, generator=generator)).view(-1, 64, 528))
        state = replace(MLAState.allocate(PAGES, 4, device), cache=shared.tensor.view(PAGES * 4, 64, 528),
                        peers=shared.addresses)
        state.index.cache.zero_()
        state.index.tail.normal_(std=.1)
        if indexer_selects:
            # Index keys repeat: a few valid byte patterns, so that equal scores occur at the selection cutoff.
            rows = state.index.cache.view(-1, state.index.cache[0].numel())
            templates = torch.randint(0x28, 0x48, (16, rows.shape[1]), dtype=torch.uint8, generator=generator, device=device)
            rows.copy_(templates[torch.randint(0, 16, (rows.shape[0],), generator=generator, device=device)])
        saved = (state.index.cache.clone(), state.index.tail.clone())
        shards = ContextShards.on(rank, 4, device)
        common = torch.Generator().manual_seed(7)
        source = (torch.randn((ROWS, 4096), generator=common) * .1).to(torch.bfloat16).to(device)
        metadata = IndexMetadata.allocate(ROWS, 1, PAGES, device)
        table = torch.randperm(PAGES, generator=common).int()
        metadata.block_table[0].copy_(table)
        metadata.positions.copy_(torch.arange(ROWS, device=device) + START)
        metadata.state_slots.fill_(2)
        metadata.query_start_loc.copy_(torch.tensor([0, ROWS], dtype=torch.int32))
        metadata.token_slots.copy_(shards.token_slots(metadata.positions, metadata.block_table[0].expand(ROWS, -1)))
        physical, lengths = (value.to(device) for value in _selection(START, ROWS, 11))

        arena = ScratchArena(device)
        forwards = {}
        with RecordedPreparationSession(device=device, checkpoint="glm-context-gather-model",
                workload_schema="tp4-dcp4-glm-mla-prefill", numerical_policy="exact-cache-bytes",
                coordinator=coordinator, compile_workers=4) as session:
            session.register_scratch(arena)
            for kind in ("pull", "ring", "hybrid"):
                uses_records = kind in ("ring", "hybrid")
                # Peer pull has no records runtime or record scratch; ring and hybrid prepare both.
                context = ContextParallel(shards, heads=None, candidates=candidates, coordinator=coordinator,
                                          records=records if uses_records else None)
                scratch = MLAScratch.allocate(ROWS, 16, PAGES, "prefill", device, context_ranks=4,
                                              gather_context=uses_records)
                attention = PreparedGlmMLA(module, weights, source, scratch, state, metadata, mode="prefill",
                    session=session, name=f"mla.{kind}", workspace=arena, context=context)
                if uses_records:
                    attention.context_gather.bind(kind)
                assert attention.context_gather.implementation == kind
                assert attention.context_gather.uses_records == uses_records
                if not indexer_selects:
                    attention.attend_gathered_context = _FixedSelection(attention, physical, lengths)
                attention.functional(session=session)
                forwards[kind] = _ModelForward(attention, source, metadata, scratch)
            session.tune(show_progress=False)
            arena.release_preparation()
            graphs, _ = capture_forwards(forwards, {kind: GraphSignature("prefill", 1, ROWS) for kind in forwards},
                session=session, device=device, stream=torch.cuda.Stream(device=device),
                pool=torch.cuda.graph_pool_handle(), coordinator=coordinator, report_catalog=False,
                cache_root=None if cache_dir is None else Path(cache_dir))
            results = {}
            for kind in ("pull", "ring", "hybrid"):
                for repeat in range(2):
                    for tensor in (forwards[kind].expanded, forwards[kind].output, forwards[kind].slab,
                                   forwards[kind].records):
                        tensor.zero_()
                    # Every replay starts from the same index state.
                    state.index.cache.copy_(saved[0])
                    state.index.tail.copy_(saved[1])
                    torch.cuda.synchronize(device)
                    coordinator.barrier(f"{kind} replay {repeat}", coordinator.ranks)
                    graphs[kind].replay()
                    torch.cuda.synchronize(device)
                    results[kind, repeat] = {name: getattr(forwards[kind], name).cpu()
                                             for name in ("expanded", "output", "slab", "records", "selected",
                                                          "selected_lengths", "pools")}
            caches = [torch.empty(PAGES * 256 * 528, dtype=torch.uint8) for _ in range(4)]
            dist.all_gather(caches, shared.tensor.cpu())
            boundary_results = {}
            if indexer_selects:
                # Replay both sides of HYBRID_PULL_THRESHOLD while session owns the captured graphs.
                boundary_names = ("slab", "expanded", "output", "selected", "selected_lengths", "pools")
                for boundary_end in (HYBRID_PULL_THRESHOLD, HYBRID_PULL_THRESHOLD + 1):
                    metadata.positions.copy_(torch.arange(boundary_end - ROWS, boundary_end, device=device))
                    metadata.token_slots.copy_(
                        shards.token_slots(metadata.positions, metadata.block_table[0].expand(ROWS, -1))
                    )
                    boundary_results[boundary_end] = {}
                    for kind in ("pull", "hybrid"):
                        for tensor in (forwards[kind].expanded, forwards[kind].output, forwards[kind].slab,
                                       forwards[kind].records):
                            tensor.zero_()
                        state.index.cache.copy_(saved[0])
                        state.index.tail.copy_(saved[1])
                        torch.cuda.synchronize(device)
                        coordinator.barrier(f"{kind} boundary {boundary_end}", coordinator.ranks)
                        graphs[kind].replay()
                        torch.cuda.synchronize(device)
                        boundary_results[boundary_end][kind] = {
                            name: getattr(forwards[kind], name).cpu() for name in boundary_names
                        }

        end = START + ROWS
        expected = _oracle_slab(caches, table.cpu(), end)
        # The selection reaches every owner and both windows of the local records.
        chosen = results["pull", 0]["selected"] if indexer_selects else physical.cpu()
        covered = {(int(position) // 4 % 4, ((int(position) // 16) * 4 + int(position) % 4) // WINDOW)
                   for position in chosen.flatten().tolist() if position >= 0}
        if indexer_selects:
            print(f"rank {rank}: indexer selection covers {len(covered)} of 8 (owner, window) cells", flush=True)
        else:
            assert covered == {(owner, window) for owner in range(4) for window in range(2)}, covered
        last_window = max(range(0, PAGES * 256, WINDOW))
        last_counts = window_counts(torch.tensor(end), 4, last_window, WINDOW).tolist()
        for kind in ("pull", "ring", "hybrid"):
            first, again = results[kind, 0], results[kind, 1]
            # The gathered slab holds the owners' bytes at every position of the context.
            assert torch.equal(first["slab"][:end], expected[:end]), f"{kind} slab differs from the owners' records"
            assert torch.equal(first["slab"][:end], again["slab"][:end]), f"{kind} slab differs between replays"
            if kind in ("ring", "hybrid"):
                for owner, count in enumerate(last_counts):
                    assert torch.equal(first["records"][owner, :count], again["records"][owner, :count]), (
                        f"{kind} records row {owner} differs between replays"
                    )
            # With the fixed selection the indexer's own output is unused and may differ between replays.
            replay_names = (
                ("expanded", "output", "selected", "selected_lengths", "pools")
                if indexer_selects else ("expanded", "output")
            )
            for name in replay_names:
                assert torch.equal(first[name], again[name]), f"{kind} {name} differs between replays"
            assert torch.isfinite(first["expanded"].float()).all() and first["expanded"].any()
        assert not results["pull", 0]["records"].numel() and any(
            results["ring", 0]["records"][owner, :count].any() for owner, count in enumerate(last_counts)
        )
        names = ("slab", "expanded", "output") + (("selected", "selected_lengths", "pools") if indexer_selects else ())
        for kind in ("ring", "hybrid"):
            differing = {}
            for name in names:
                a, b = results["pull", 0][name], results[kind, 0][name]
                if name == "slab":
                    a, b = a[:end], b[:end]
                if not torch.equal(a, b):
                    differing[name] = int((a != b).sum())
            if indexer_selects:
                print(f"rank {rank}: {kind} differs from pull in {differing or 'nothing'}", flush=True)
            assert not differing, f"{kind} differs from pull in {differing}"
        if indexer_selects:
            # Verify hybrid matches peer pull on both sides of HYBRID_PULL_THRESHOLD in the compiled model path.
            for boundary_end, boundary in boundary_results.items():
                for name in names:
                    a, b = boundary["pull"][name], boundary["hybrid"][name]
                    if name == "slab":
                        a, b = a[:boundary_end], b[:boundary_end]
                    assert torch.equal(a, b), f"hybrid differs from pull at end={boundary_end} in {name}"
    finally:
        for graph in graphs.values():
            graph.reset()
        if shared is not None:
            shared.close()
        for runtime in (records, candidates):
            if runtime is not None:
                runtime.close()
        dist.destroy_process_group()


@pytest.mark.parametrize("indexer_selects", [False, True], ids=["fixed-selection", "indexer-selection"])
def test_glm_mla_prefill_ring_matches_peer_pull_tp4(tmp_path, indexer_selects):
    """The ring and peer pull gather the same slab and give bit-identical attention output through PreparedGlmMLA."""
    import torch.multiprocessing as mp

    snapshot = Path(os.environ.get("FLARE_GLM53_SNAPSHOT",
        "/data/checkpoint-releases/GLM-5.3-Flash-NVFP4-MXFP8-CSF-QAD"))
    if not snapshot.exists():
        pytest.skip(f"GLM-5.3 checkpoint snapshot not present: {snapshot}")
    mp.spawn(_model_worker, args=((tmp_path / "gloo").as_uri(), snapshot, indexer_selects, str(tmp_path / "forward-cache")), nprocs=4, join=True)


def _latency_worker(rank, rendezvous, positions, cache_dir):
    from ignition import runtime_patches
    runtime_patches.apply()
    import torch.distributed as dist
    from ignition.preparation.capture import capture_forwards
    from ignition.preparation.collectives import CollectivePreparation
    from hyperflare_recipes.components.collectives import create_varlen_gather_runtime
    from ignition.preparation.execution import GraphSignature
    from ignition.preparation.tuning import RecordedPreparationSession
    from hyperflare_recipes.recipes.glm53.dcp import ContextParallel, ContextShards, WINDOW_RECORDS
    from hyperflare_recipes.recipes.glm53.selection_tuning import _Fixture

    if positions < 8192:
        raise ValueError("FLARE_GLM53_BENCH_POSITIONS must be at least 8192")

    torch.set_num_threads(2)
    torch.set_grad_enabled(False)
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=4,
                            timeout=timedelta(minutes=10))
    runtime, fixture, graphs = None, None, {}
    try:
        coordinator = CollectivePreparation(dist.group.WORLD)
        runtime = create_varlen_gather_runtime(dist.group.WORLD, device)
        context = ContextParallel(ContextShards.on(rank, 4, device), heads=None, candidates=None,
                                  records=runtime, coordinator=coordinator)
        with RecordedPreparationSession(device=device, checkpoint="context-transport-latency",
                workload_schema="tp4-dcp4-context", numerical_policy="exact-cache-bytes",
                coordinator=coordinator, compile_workers=4) as session:
            fixture = _Fixture(positions, WINDOW_RECORDS, context, session)
            session.tune(show_progress=False)
            fixture.produce(0)
            signatures = {kind: GraphSignature("prefill", 1, positions) for kind in fixture.forwards}
            graphs, _ = capture_forwards(fixture.forwards, signatures, session=session, device=device,
                stream=torch.cuda.Stream(device=device), pool=torch.cuda.graph_pool_handle(),
                coordinator=coordinator, report_catalog=False, cache_root=Path(cache_dir))

            from hyperflare_recipes.recipes.glm53.dcp import HYBRID_PULL_THRESHOLD

            # Verify exact bytes across the hybrid threshold and full slab before timing.
            for kind in ("pull", "ring", "hybrid"):
                for length in (0, 5, 37, 64, HYBRID_PULL_THRESHOLD, HYBRID_PULL_THRESHOLD + 1, 4096, 8191, positions):
                    fixture.lengths = (length,)
                    fixture.produce(0)
                    torch.cuda.synchronize(device)
                    coordinator.barrier(f"verify {kind} {length}", coordinator.ranks)
                    fixture.reset()
                    graphs[kind].replay()
                    torch.cuda.synchronize(device)
                    fixture.validate()

            # Time each transport across short, crossover, and long context lengths.
            # GLM-5.3 Flash has 11 target MLA (indexed_attention) layers per prefill chunk.
            # Aggregate slowest-rank wall time across TP4.
            mla_layers = 11
            warmup, iters = 8, 32
            sweep_lengths = tuple(dict.fromkeys((5, 64, HYBRID_PULL_THRESHOLD, 512, 1024, 4096, 8191, positions)))
            timings = {}
            for length in sweep_lengths:
                fixture.lengths = (length,)
                fixture.produce(0)
                timings[length] = {}
                for kind in ("pull", "ring", "hybrid"):
                    torch.cuda.synchronize(device)
                    coordinator.barrier(f"time {kind} {length}", coordinator.ranks)
                    for _ in range(warmup):
                        graphs[kind].replay()
                    torch.cuda.synchronize(device)
                    coordinator.barrier(f"measure {kind} {length}", coordinator.ranks)
                    start = torch.cuda.Event(enable_timing=True)
                    stop = torch.cuda.Event(enable_timing=True)
                    start.record()
                    for _ in range(iters):
                        graphs[kind].replay()
                    stop.record()
                    torch.cuda.synchronize(device)
                    local_ms = start.elapsed_time(stop) / iters
                    all_ms = [0.0] * 4
                    dist.all_gather_object(all_ms, local_ms)
                    slowest_ms = max(all_ms)
                    timings[length][kind] = dict(layer_ms=round(slowest_ms, 5),
                                                 chunk_11_ms=round(slowest_ms * mla_layers, 4))
            if rank == 0:
                print("glm53 context transport latency (positions=" + str(positions) + "): "
                      + json.dumps(timings), flush=True)
            for short_len in (5, 64):
                delta_ms = timings[short_len]["hybrid"]["chunk_11_ms"] - timings[short_len]["pull"]["chunk_11_ms"]
                assert delta_ms <= 0.2, (
                    f"hybrid short-context chunk latency exceeded 0.2 ms target at len={short_len}: "
                    f"hybrid={timings[short_len]['hybrid']['chunk_11_ms']} ms, "
                    f"pull={timings[short_len]['pull']['chunk_11_ms']} ms (delta={delta_ms:.4f} ms)"
                )
            for long_len in (4096, 8191, positions):
                hybrid_ms = timings[long_len]["hybrid"]["layer_ms"]
                ring_ms = timings[long_len]["ring"]["layer_ms"]
                assert hybrid_ms <= ring_ms * 1.15 + 0.02, (
                    f"hybrid failed to track ring at long context len={long_len}: "
                    f"hybrid={hybrid_ms} ms/L, ring={ring_ms} ms/L"
                )
    finally:
        for graph in graphs.values():
            graph.reset()
        if fixture is not None:
            fixture.shared.close()
        if runtime is not None:
            runtime.close()
        dist.destroy_process_group()


@pytest.mark.skipif(os.environ.get("FLARE_RUN_TP_CUDA_BENCHMARKS") != "1",
                    reason="requires explicit TP4 SM120 qualification benchmark opt-in")
def test_context_transport_short_vs_long_latency_tp4(tmp_path):
    """Qualification benchmark for pull, ring, and hybrid on a 1,048,576-position TP4 SM120 slab.

    Asserts hybrid short-context 11-layer chunk parity within 0.2 ms of peer pull at 5 and 64
    positions, verifies hybrid tracks ring on long contexts (8,191 and full slab), and logs
    slowest-rank crossover timings across (5, 64, 256, 512, 1024, 4096, 8191, positions).
    """
    import torch.multiprocessing as mp

    positions = int(os.environ.get("FLARE_GLM53_BENCH_POSITIONS", 1_048_576))
    if positions < 8192 or positions % 1024 != 0:
        raise ValueError(f"FLARE_GLM53_BENCH_POSITIONS must be >= 8192 and 1024-aligned, got {positions}")
    mp.spawn(_latency_worker, args=((tmp_path / "gloo").as_uri(), positions, str(tmp_path / "forward-cache")), nprocs=4, join=True)
