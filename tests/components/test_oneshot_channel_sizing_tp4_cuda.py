# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Live TP4 verification of sized one-shot, DMA prefill, and MiMo context-gather channels."""

from datetime import timedelta
from pathlib import Path
import os

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_TP_CUDA_TESTS") != "1",
    reason="requires four explicitly assigned GPUs",
)


def _measure_oversized_rank(rank: int, rendezvous: str, out_path: str, hidden: int = 4096, prefill_chunk: int = 4096):
    import torch.distributed as dist
    from ignition.preparation.core_storage import CoreStorage
    from hyperflare_recipes.components.collectives import create_all_reduce_runtime

    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    dist.init_process_group(
        backend="gloo",
        init_method=rendezvous,
        world_size=4,
        rank=rank,
        timeout=timedelta(seconds=60),
    )
    try:
        with CoreStorage(rank=rank, world=4, device=rank) as base_storage:
            oversized = create_all_reduce_runtime(
                dist.group.WORLD, device, max_tokens=prefill_chunk, hidden_size=hidden,
                ipc=base_storage.peer_storage,
            )
            oversized_ipc_bytes = sum(base_storage.peer_storage.owned.values())
            if rank == 0:
                Path(out_path).write_text(str(oversized_ipc_bytes), encoding="utf-8")
            oversized.close()
    finally:
        dist.destroy_process_group()


def _rank(rank: int, rendezvous: str, oversized_ipc_bytes: int):
    from hyperflare_recipes.components.collectives import (
        PreparedAllGather,
        PreparedAllReduce,
        create_all_gather_runtime,
        create_all_reduce_runtime,
        create_dma_all_reduce_runtime,
        one_shot_all_reduce_tokens,
    )
    from ignition.components.capacity import prefill_capacities
    from ignition.preparation.collectives import CollectivePreparation
    from ignition.preparation.core_storage import CoreStorage
    from ignition.preparation.tuning import RecordedPreparationSession

    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group(
        "gloo", init_method=rendezvous, rank=rank, world_size=4, timeout=timedelta(minutes=5)
    )
    try:
        hidden = 4096
        prefill_chunk = 4096
        sized_tokens = one_shot_all_reduce_tokens(
            decode_tokens=128,
            prefill_capacities=prefill_capacities(prefill_chunk),
            draft_tokens=160,
        )
        assert sized_tokens == 512

        # 1. Compare exact PeerStorage IPC bytes against isolated oversized (4096) baseline.
        with CoreStorage(rank=rank, world=4, device=rank) as storage:
            coordinator = CollectivePreparation(dist.group.WORLD)
            oneshot = create_all_reduce_runtime(
                dist.group.WORLD, device, max_tokens=sized_tokens, hidden_size=hidden,
                ipc=storage.peer_storage,
            )
            sized_ipc_bytes = sum(storage.peer_storage.owned.values())
            assert sized_ipc_bytes < oversized_ipc_bytes
            saved_bytes = oversized_ipc_bytes - sized_ipc_bytes
            min_expected_saved = 2 * (prefill_chunk - sized_tokens) * hidden * 2
            assert saved_bytes >= min_expected_saved, (
                f"expected >={min_expected_saved / (1 << 20):.1f} MiB/rank saved, "
                f"got {saved_bytes / (1 << 20):.1f} MiB"
            )

            dma = create_dma_all_reduce_runtime(
                dist.group.WORLD, device, max_tokens=prefill_chunk, hidden_size=hidden,
                ipc=storage.peer_storage,
            )
            context = create_all_gather_runtime(
                dist.group.WORLD, device, max_rows=prefill_chunk, columns=hidden,
                ipc=storage.peer_storage,
            )
            try:
                with RecordedPreparationSession(
                    device=device,
                    checkpoint="tp4-oneshot-channel-sizing",
                    workload_schema="tp4-oneshot-dma-context",
                    numerical_policy="default",
                    coordinator=coordinator,
                    compile_workers=4,
                ) as session:
                    gen = torch.Generator().manual_seed(2026 + rank)
                    # A. 512-row small prefill over sized one-shot channel.
                    h_small = (torch.randint(-512, 513, (512, hidden), generator=gen).float() / 512).to(torch.bfloat16)
                    peers_small = [torch.empty_like(h_small) for _ in range(4)]
                    dist.all_gather(peers_small, h_small)
                    src_small = h_small.to(device)
                    out_small = torch.empty_like(src_small)
                    op_small = PreparedAllReduce(
                        src_small, out_small, runtime=oneshot, session=session,
                        coordinator=coordinator, name="oneshot.512",
                    )
                    exp_small = torch.stack(peers_small).float().sum(0).to(torch.bfloat16).to(device)

                    # B. 4096-row large prefill over separate DMA channel.
                    h_big = (torch.randint(-512, 513, (prefill_chunk, hidden), generator=gen).float() / 512).to(torch.bfloat16)
                    peers_big = [torch.empty_like(h_big) for _ in range(4)]
                    dist.all_gather(peers_big, h_big)
                    src_big = h_big.to(device)
                    out_big = torch.empty_like(src_big)
                    op_big = PreparedAllReduce(
                        src_big, out_big, runtime=dma, session=session,
                        coordinator=coordinator, name="dma.4096",
                    )
                    exp_big = torch.stack(peers_big).float().sum(0).to(torch.bfloat16).to(device)

                    # C. 4096-row MiMo DFlash full-prefill context gather (1024 cols/rank -> 4096 cols).
                    h_ctx = (torch.randint(-512, 513, (prefill_chunk, hidden // 4), generator=gen).float() / 512).to(torch.bfloat16)
                    peers_ctx = [torch.empty_like(h_ctx) for _ in range(4)]
                    dist.all_gather(peers_ctx, h_ctx)
                    src_ctx = h_ctx.to(device)
                    out_ctx = torch.empty((prefill_chunk, hidden), dtype=torch.bfloat16, device=device)
                    op_ctx = PreparedAllGather(
                        src_ctx, out_ctx, runtime=context, session=session,
                        coordinator=coordinator, name="context.4096",
                    )
                    exp_ctx = torch.cat(peers_ctx, dim=1).to(device)

                    session.tune(show_progress=False)
                    op_small(src_small)
                    op_big(src_big)
                    op_ctx(src_ctx)
                    torch.cuda.synchronize(device)

                    torch.testing.assert_close(out_small, exp_small, atol=2e-2, rtol=2e-2)
                    torch.testing.assert_close(out_big, exp_big, atol=2e-2, rtol=2e-2)
                    torch.testing.assert_close(out_ctx, exp_ctx, atol=0.0, rtol=0.0)
                    if rank == 0:
                        print(
                            f"TP4_IPC_SAVINGS oversized={oversized_ipc_bytes} "
                            f"sized={sized_ipc_bytes} saved={saved_bytes} "
                            f"saved_mib={saved_bytes / (1 << 20):.2f}"
                        )
            finally:
                context.close()
                dma.close()
                oneshot.close()
    finally:
        dist.destroy_process_group()


def test_tp4_sized_oneshot_dma_and_mimo_context_gather(tmp_path):
    if torch.cuda.device_count() < 4:
        pytest.skip("requires 4 GPUs")
    out_file = tmp_path / "oversized_bytes.txt"
    mp.spawn(
        _measure_oversized_rank,
        args=(f"file://{tmp_path / 'rendezvous_base'}", str(out_file)),
        nprocs=4,
        join=True,
    )
    oversized_ipc_bytes = int(out_file.read_text(encoding="utf-8").strip())
    mp.spawn(
        _rank,
        args=(f"file://{tmp_path / 'rendezvous_sized'}", oversized_ipc_bytes),
        nprocs=4,
        join=True,
    )


def _recipe_tp4_oneshot_tokens(recipe_name: str, hidden: int, prefill_chunk: int) -> tuple[int, int | None]:
    """Derive single-host TP4 one-shot token capacity and optional Qwen3.8 tail width from production bootstrap code."""
    from dataclasses import replace

    if recipe_name == "gemma4_31b_h5376":
        from hyperflare_recipes.recipes.gemma4 import bootstrap as gemma4_bootstrap
        from hyperflare_recipes.recipes.gemma4 import recipe as gemma4_recipe

        config = gemma4_bootstrap.PreparationConfig(
            devices=(0, 1, 2, 3),
            parameters=replace(
                gemma4_recipe.RECIPE.parameters,
                max_concurrency=32,
                prefill_chunk=prefill_chunk,
                speculation=None,
            ),
        )
        return config.all_reduce_tokens, None

    if recipe_name == "qwen38_h2560":
        from hyperflare_recipes.recipes.qwen38 import bootstrap as qwen38_bootstrap
        from hyperflare_recipes.recipes.qwen38 import recipe as qwen38_recipe
        from hyperflare_recipes.recipes.qwen38.geometry import QWEN38_GEOMETRY

        config = qwen38_bootstrap.PreparationConfig(
            devices=(0, 1, 2, 3),
            parameters=replace(
                qwen38_recipe.RECIPE.parameters,
                max_concurrency=32,
                prefill_chunk=prefill_chunk,
                speculation=None,
                shard_hyperconnections=False,
            ),
        )
        one_shot_tokens = qwen38_bootstrap._sized_one_shot_tokens(
            config,
            geometry=QWEN38_GEOMETRY,
            world_size=4,
            reduction_width=hidden,
            draft_rows=0,
            uses_prefill_dma=True,
        )
        align = 64 * 4
        tail_cols = (
            (QWEN38_GEOMETRY.hidden_size + QWEN38_GEOMETRY.residual_width + QWEN38_GEOMETRY.hc_count + align - 1)
            // align
            * align
        )
        return one_shot_tokens, tail_cols

    raise ValueError(f"unsupported recipe_name={recipe_name!r}")


def _measure_sized_pair_rank(
    rank: int,
    rendezvous: str,
    recipe_name: str,
    hidden: int,
    oversized_ipc_bytes: int,
    prefill_chunk: int,
):
    import torch.distributed as dist
    from ignition.preparation.collectives import CollectivePreparation
    from ignition.preparation.core_storage import CoreStorage
    from ignition.preparation.tuning import RecordedPreparationSession
    from hyperflare_recipes.components.collectives import (
        PreparedAllReduce,
        create_all_reduce_runtime,
        create_dma_all_reduce_runtime,
    )

    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    dist.init_process_group(
        backend="gloo",
        init_method=rendezvous,
        world_size=4,
        rank=rank,
        timeout=timedelta(seconds=60),
    )
    try:
        coordinator = CollectivePreparation(dist.group.WORLD)
        one_shot_tokens, tail_cols = _recipe_tp4_oneshot_tokens(recipe_name, hidden, prefill_chunk)
        assert one_shot_tokens == 512
        with CoreStorage(rank=rank, world=4, device=rank) as storage:
            oneshot = create_all_reduce_runtime(
                dist.group.WORLD, device, max_tokens=one_shot_tokens, hidden_size=hidden,
                ipc=storage.peer_storage,
            )
            sized_ipc_bytes = sum(storage.peer_storage.owned.values())
            assert sized_ipc_bytes < oversized_ipc_bytes
            saved_bytes = oversized_ipc_bytes - sized_ipc_bytes
            min_expected_saved = (prefill_chunk - one_shot_tokens) * hidden * 2
            assert saved_bytes >= min_expected_saved
            dma = create_dma_all_reduce_runtime(
                dist.group.WORLD, device, max_tokens=prefill_chunk, hidden_size=hidden,
                ipc=storage.peer_storage,
            )
            try:
                if recipe_name == "gemma4_31b_h5376":
                    from hyperflare_recipes.recipes.gemma4 import bootstrap as gemma4_bootstrap

                    rt_small = gemma4_bootstrap._graph_all_reduce_runtime(
                        kind="prefill",
                        tokens=one_shot_tokens,
                        collective=oneshot,
                        prefill_collective=dma,
                    )
                    rt_big = gemma4_bootstrap._graph_all_reduce_runtime(
                        kind="prefill",
                        tokens=prefill_chunk,
                        collective=oneshot,
                        prefill_collective=dma,
                    )
                else:
                    from hyperflare_recipes.recipes.qwen38 import bootstrap as qwen38_bootstrap

                    base = {"runtime": oneshot, "barrier_runtime": oneshot}
                    rt_small = qwen38_bootstrap._decoder_collectives(
                        base,
                        mode="prefill",
                        capacity=one_shot_tokens,
                        collective=oneshot,
                        prefill_collective=dma,
                    )["runtime"]
                    rt_big = qwen38_bootstrap._decoder_collectives(
                        base,
                        mode="prefill",
                        capacity=prefill_chunk,
                        collective=oneshot,
                        prefill_collective=dma,
                    )["runtime"]
                assert rt_small is oneshot
                assert rt_big is dma

                with RecordedPreparationSession(
                    device=device,
                    checkpoint=f"tp4-oneshot-sizing-{recipe_name}",
                    workload_schema="tp4-oneshot-dma",
                    numerical_policy="default",
                    coordinator=coordinator,
                    compile_workers=4,
                ) as session:
                    gen = torch.Generator().manual_seed(2026 + rank)
                    h_small = (torch.randint(-512, 513, (one_shot_tokens, hidden), generator=gen).float() / 512).to(torch.bfloat16)
                    peers_small = [torch.empty_like(h_small) for _ in range(4)]
                    dist.all_gather(peers_small, h_small)
                    src_small = h_small.to(device)
                    out_small = torch.empty_like(src_small)
                    op_small = PreparedAllReduce(
                        src_small, out_small, runtime=rt_small, session=session,
                        coordinator=coordinator, name="oneshot.512",
                    )
                    exp_small = torch.stack(peers_small).float().sum(0).to(torch.bfloat16).to(device)

                    h_big = (torch.randint(-512, 513, (prefill_chunk, hidden), generator=gen).float() / 512).to(torch.bfloat16)
                    peers_big = [torch.empty_like(h_big) for _ in range(4)]
                    dist.all_gather(peers_big, h_big)
                    src_big = h_big.to(device)
                    out_big = torch.empty_like(src_big)
                    op_big = PreparedAllReduce(
                        src_big, out_big, runtime=rt_big, session=session,
                        coordinator=coordinator, name="dma.4096",
                    )
                    exp_big = torch.stack(peers_big).float().sum(0).to(torch.bfloat16).to(device)

                    op_tail = src_tail = out_tail = exp_tail = None
                    if tail_cols is not None:
                        h_tail = (torch.randint(-512, 513, (1, tail_cols), generator=gen).float() / 512).to(torch.bfloat16)
                        peers_tail = [torch.empty_like(h_tail) for _ in range(4)]
                        dist.all_gather(peers_tail, h_tail)
                        src_tail = h_tail.to(device)
                        out_tail = torch.empty_like(src_tail)
                        op_tail = PreparedAllReduce(
                            src_tail, out_tail, runtime=rt_small, session=session,
                            coordinator=coordinator, name="oneshot.tail",
                        )
                        exp_tail = torch.stack(peers_tail).float().sum(0).to(torch.bfloat16).to(device)

                    session.tune(show_progress=False)
                    op_small(src_small)
                    op_big(src_big)
                    if op_tail is not None:
                        op_tail(src_tail)
                    torch.cuda.synchronize(device)

                    torch.testing.assert_close(out_small, exp_small, atol=2e-2, rtol=2e-2)
                    torch.testing.assert_close(out_big, exp_big, atol=2e-2, rtol=2e-2)
                    if out_tail is not None:
                        torch.testing.assert_close(out_tail, exp_tail, atol=2e-2, rtol=2e-2)
                    if rank == 0:
                        print(
                            f"TP4_IPC_SAVINGS recipe={recipe_name} hidden={hidden} oversized={oversized_ipc_bytes} "
                            f"sized={sized_ipc_bytes} saved={saved_bytes} "
                            f"saved_mib={saved_bytes / (1 << 20):.2f}"
                        )
            finally:
                dma.close()
                oneshot.close()
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize(
    ("recipe_name", "hidden"),
    [("qwen38_h2560", 2560), ("gemma4_31b_h5376", 5376)],
    ids=["qwen38_h2560", "gemma4_31b_h5376"],
)
def test_tp4_sized_oneshot_gemma4_and_qwen38_shapes(tmp_path, recipe_name, hidden):
    if torch.cuda.device_count() < 4:
        pytest.skip("requires 4 GPUs")
    out_file = tmp_path / f"oversized_{recipe_name}.txt"
    mp.spawn(
        _measure_oversized_rank,
        args=(f"file://{tmp_path}/rendezvous_base_{recipe_name}", str(out_file), hidden, 4096),
        nprocs=4,
        join=True,
    )
    oversized_ipc_bytes = int(out_file.read_text(encoding="utf-8").strip())
    mp.spawn(
        _measure_sized_pair_rank,
        args=(f"file://{tmp_path}/rendezvous_sized_{recipe_name}", recipe_name, hidden, oversized_ipc_bytes, 4096),
        nprocs=4,
        join=True,
    )
