# SPDX-License-Identifier: Apache-2.0
"""Prepare exact candidate transport and byte-preserving row-owner broadcasts."""

import itertools
import weakref

import torch
import triton
import triton.language as tl
from b12x.comm import pcie

from hyperflare_recipes.components.collectives import PreparedAllReduce
from ignition.preparation.tuning import declare, register_finalizer

_OWNERS = weakref.WeakValueDictionary()
_HANDLES = itertools.count()
_AG_OWNERS = weakref.WeakValueDictionary()
_AG_HANDLES = itertools.count()


@torch.library.custom_op("flare::owned_row_allgather", mutates_args=("out",))
def _owned_row_allgather_op(
    source: torch.Tensor,
    out: torch.Tensor,
    dependencies: list[torch.Tensor],
    handle: int,
) -> None:
    del dependencies
    operation = _AG_OWNERS[handle]
    operation.runtime.all_gather_to_dst(source, out=out)


@_owned_row_allgather_op.register_fake
def _fake_owned_row_allgather(source, out, dependencies, handle):
    pass


@torch.library.custom_op("flare::candidate_owner_stage", mutates_args=("indices", "scores"))
def _stage(local_indices: torch.Tensor, local_scores: torch.Tensor,
           indices: torch.Tensor, scores: torch.Tensor, dependencies: list[torch.Tensor], handle: int) -> None:
    operation = _OWNERS[handle]
    if (indices.data_ptr() != operation.indices.data_ptr()
            or scores.data_ptr() != operation.scores.data_ptr()):
        raise ValueError("candidate-stage outputs must alias the reserved channel views")
    with operation.runtime.capture(plan=operation.plan):
        operation.runtime.stage_candidates(local_indices, local_scores, plan=operation.plan)


@_stage.register_fake
def _fake_stage(local_indices, local_scores, indices, scores, dependencies, handle):
    pass


@torch.library.custom_op("flare::candidate_owner_stage_counted", mutates_args=("indices", "scores", "counts"))
def _stage_counted(local_indices: torch.Tensor, local_scores: torch.Tensor, local_counts: torch.Tensor,
                   indices: torch.Tensor, scores: torch.Tensor, counts: torch.Tensor,
                   dependencies: list[torch.Tensor], handle: int) -> None:
    operation = _OWNERS[handle]
    if (indices.data_ptr() != operation.indices.data_ptr()
            or scores.data_ptr() != operation.scores.data_ptr()
            or counts.data_ptr() != operation.counts.data_ptr()):
        raise ValueError("counted candidate-stage outputs must alias the reserved channel views")
    with operation.runtime.capture(plan=operation.plan):
        operation.runtime.stage_candidates(local_indices, local_scores, local_counts, plan=operation.plan)


@_stage_counted.register_fake
def _fake_stage_counted(local_indices, local_scores, local_counts, indices, scores, counts, dependencies, handle):
    pass


class PreparedCandidateOwnerStage:
    """Deliver rank-major score/ID rows to their contiguous row partitions.

    Every rank declares and executes the same call. Outputs alias fixed channel
    storage; their consumers must complete before another call reuses it.
    """

    def __init__(self, local_indices, local_scores, *, runtime, session, coordinator, name,
                 local_counts=None, dependencies=()):
        self.runtime = runtime
        self.local_indices, self.local_scores, self.local_counts = local_indices, local_scores, local_counts
        self.dependencies = list(dependencies)
        self.indices, self.scores = runtime.graph_candidate_views(local_indices.shape[0])
        self.counts = None if local_counts is None else runtime.graph_count_views(local_indices.shape[0])
        call = dict(local_indices=local_indices, local_scores=local_scores, local_counts=local_counts)
        self.plan = pcie.owner_plan(
            pcie.owner_query_from_runtime(runtime, call=call), runtime=runtime)
        declare(session, (self.plan.request(name=name,
            prepare_call=lambda state: pcie.owner_prepared_call(state, **call),
            collective=pcie.owner_collective(runtime, key=name)),), coordinator=coordinator)
        self.handle = next(_HANDLES)
        _OWNERS[self.handle] = self

    def functional(self, *, session):
        register_finalizer(session, self._release_examples)
        return self

    def _release_examples(self):
        self.local_indices = self.local_scores = self.local_counts = None
        self.dependencies = []

    def __call__(self, local_indices=None, local_scores=None, local_counts=None, *, dependencies=()):
        local_indices = self.local_indices if local_indices is None else local_indices
        local_scores = self.local_scores if local_scores is None else local_scores
        if self.counts is not None:
            local_counts = self.local_counts if local_counts is None else local_counts
            _stage_counted(local_indices, local_scores, local_counts,
                           self.indices, self.scores, self.counts,
                           [*self.dependencies, *dependencies], self.handle)
            return self.indices, self.scores, self.counts
        _stage(local_indices, local_scores, self.indices, self.scores,
               [*self.dependencies, *dependencies], self.handle)
        return self.indices, self.scores


@triton.jit
def _encode_owned_rows(Source, Rank, Send, ROWS: tl.constexpr, OWNER_ROWS: tl.constexpr,
                       ROW_BYTES: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    column = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    local_row = row - tl.load(Rank) * OWNER_ROWS
    value = tl.full((BLOCK,), 0, tl.uint8)
    if (local_row >= 0) & (local_row < OWNER_ROWS):
        value = tl.load(Source + local_row * ROW_BYTES + column, column < ROW_BYTES, other=0)
    tl.store(Send + row * ROW_BYTES + column, value.to(tl.float32), column < ROW_BYTES)


@triton.jit
def _decode_owned_rows(Received, Output, ROW_BYTES: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    column = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    value = tl.load(Received + row * ROW_BYTES + column, column < ROW_BYTES, other=0)
    tl.store(Output + row * ROW_BYTES + column, value.to(tl.uint8), column < ROW_BYTES)


class PreparedOwnedRowBroadcast:
    """Copy contiguous row partitions to every rank without changing payload bits.

    Source rows belong to the channel rank: rank r supplies rows starting at
    r*ceil(total_rows/world). The supplied int64 rank tensor must identify that
    rank on the device. Each byte is represented as a BF16 integer in [0,255];
    all other ranks contribute zero. Reduction is therefore exact, including
    payloads that represent negative integers, signed zero or NaNs.
    """

    def __init__(self, source, output, rank, *, runtime, session, coordinator, name, buffers=None):
        world = 1 if runtime is None else runtime.world_size
        if (source.ndim != 2 or output.ndim != 2 or min(output.shape) <= 0
                or source.shape != (-(-output.shape[0] // world), output.shape[1])
                or source.dtype != output.dtype or source.device != output.device
                or not source.is_contiguous() or not output.is_contiguous()
                or rank.shape != (1,) or rank.dtype != torch.int64 or rank.device != source.device):
            raise ValueError("owned-row broadcast requires contiguous matching row partitions and an int64 group rank")
        self.source, self.output, self.rank = source, output, rank
        self.rows, self.owner_rows = output.shape[0], source.shape[0]
        self.row_bytes = output.shape[1] * output.element_size()
        if self.row_bytes % 16:
            raise ValueError("owned-row payload bytes must be a multiple of 16")
        def allocate():
            shape = (self.rows, self.row_bytes)
            return (torch.empty(shape, dtype=torch.bfloat16, device=source.device) if buffers is None
                    else buffers.zeros(shape, torch.bfloat16))
        self.send, self.received = allocate(), allocate()
        self.reduction = PreparedAllReduce(self.send, self.received, runtime=runtime,
            session=session, coordinator=coordinator, name=name)

    def functional(self, *, session):
        self.output_layout = tuple(self.output.shape), self.output.dtype
        self.source = self.output = self.send = self.received = None
        self.reduction.functional(session=session)
        return self

    def reduce_and_decode(self, send, output=None):
        """All-reduce pre-encoded BF16 byte rows in ``send`` and decode bit-exact into ``output``."""
        if output is None:
            if self.output is not None:
                output = self.output
            else:
                shape, dtype = self.output_layout
                output = torch.empty(shape, dtype=dtype, device=send.device)
        received = self.reduction(send)
        if received.is_cuda:
            grid = (self.rows, triton.cdiv(self.row_bytes, 1024))
            torch.library.wrap_triton(_decode_owned_rows)[grid](
                received, output.view(torch.uint8), ROW_BYTES=self.row_bytes, BLOCK=1024, num_warps=4)
        else:
            output.view(torch.uint8).reshape(self.rows, self.row_bytes).copy_(received.to(torch.uint8))
        return output

    def __call__(self, source=None):
        if source is None:
            source, output, send = self.source, self.output, self.send
        else:
            shape, dtype = self.output_layout
            output = torch.empty(shape, dtype=dtype, device=source.device)
            send = torch.empty((self.rows, self.row_bytes), dtype=torch.bfloat16, device=source.device)
        grid = (self.rows, triton.cdiv(self.row_bytes, 1024))
        torch.library.wrap_triton(_encode_owned_rows)[grid](
            source.view(torch.uint8), self.rank, send,
            ROWS=self.rows, OWNER_ROWS=self.owner_rows, ROW_BYTES=self.row_bytes, BLOCK=1024, num_warps=4)
        return self.reduce_and_decode(send, output=output)


class PreparedOwnedRowAllGather:
    """Replicate contiguous owned row partitions raw via ``PCIeSmP2PAllGather``.

    Rank ``r`` supplies its owned slice ``[owner_rows, cols]`` (for global rows
    ``[r * owner_rows : min(rows, (r + 1) * owner_rows)]``) directly in raw payload
    bytes (e.g. ``int32``, 4 B/elem, zero BF16 encoding/decoding and zero all-reduce
    zero-padding bloat). When ``rows % world == 0`` and caller passes a contiguous
    ``output``, writes directly into ``output.view(world, owner_rows, cols)`` with
    zero copy.
    """

    def __init__(self, source, output, *, runtime, session=None):
        if runtime is None or not callable(getattr(runtime, "all_gather_to_dst", None)):
            raise ValueError("owned-row allgather requires a runtime exposing all_gather_to_dst")
        world = int(runtime.world_size)
        if (
            source.ndim != 2
            or output.ndim != 2
            or min(output.shape) <= 0
            or source.shape != (-(-output.shape[0] // world), output.shape[1])
            or source.dtype != output.dtype
            or source.device != output.device
            or not source.is_contiguous()
            or not output.is_contiguous()
        ):
            raise ValueError("owned-row allgather requires contiguous matching row partitions")
        shard_bytes = int(source.numel()) * int(source.element_size())
        if shard_bytes <= 0 or shard_bytes % 16 != 0:
            raise ValueError(
                f"owned-row allgather shard bytes ({shard_bytes}) must be a positive multiple of 16"
            )
        shard_cap = getattr(runtime, "shard_capacity", shard_bytes)
        if shard_bytes > shard_cap:
            raise ValueError(
                f"owned-row allgather shard bytes ({shard_bytes}) exceeds runtime shard_capacity ({shard_cap})"
            )
        self.runtime = runtime
        self.source, self.output = source, output
        self.world = world
        self.rows, self.cols = int(output.shape[0]), int(output.shape[1])
        self.owner_rows = int(source.shape[0])
        self.output_layout = (tuple(output.shape), output.dtype)
        prepare_kernel = getattr(runtime, "prepare_kernel", None)
        if callable(prepare_kernel) and torch.device(source.device).type == "cuda":
            register_finalizer(session, prepare_kernel)
        self.handle = next(_AG_HANDLES)
        _AG_OWNERS[self.handle] = self

    def functional(self, *, session):
        del session
        self.source = self.output = None
        return self

    def __call__(self, source=None, *, output=None, dependencies=()):
        owned = (self.source if source is None else source).contiguous()
        target = self.output if output is None else output
        if (
            target is not None
            and self.rows == self.world * self.owner_rows
            and target.is_contiguous()
            and tuple(target.shape) == (self.rows, self.cols)
            and target.dtype == owned.dtype
        ):
            gathered = target.view(self.world, self.owner_rows, self.cols)
            _owned_row_allgather_op(owned, gathered, [*dependencies, owned], self.handle)
            return target
        gathered = torch.empty(
            (self.world, self.owner_rows, self.cols),
            dtype=owned.dtype,
            device=owned.device,
        )
        _owned_row_allgather_op(owned, gathered, [*dependencies, owned], self.handle)
        result = gathered.view(self.world * self.owner_rows, self.cols)[: self.rows]
        if target is not None:
            target.copy_(result)
            return target
        return result


class PreparedGatheredRows:
    """Gather complete packets of owned rows and restore contiguous rank order."""

    @staticmethod
    def fits(source, runtime):
        if runtime is None:
            return False
        packet_bytes = runtime.heads_per_rank * runtime.query_head_dim * torch.bfloat16.itemsize
        row_bytes = source.shape[1] * source.element_size()
        return (packet_bytes % row_bytes == 0 and source.nbytes % packet_bytes == 0
                and 0 < source.nbytes // packet_bytes <= runtime.max_batch_size)

    def __init__(self, source, output, *, runtime, session, coordinator, name, buffers):
        from hyperflare_recipes.components.collectives import PreparedAllGather

        self.source, self.output = source, output
        self.rows, self.columns = output.shape
        self.world, self.owned = runtime.world_size, source.shape[0]
        self.packet_width = runtime.heads_per_rank * runtime.query_head_dim
        if not self.fits(source, runtime) or self.owned != -(-self.rows // self.world):
            raise ValueError("owned rows must occupy whole gather packets and cover the output")
        self.packets = source.nbytes // (self.packet_width * torch.bfloat16.itemsize)
        self.gather = PreparedAllGather(source.view(torch.bfloat16).view(self.packets, self.packet_width),
            buffers.zeros((self.packets, self.packet_width * self.world), torch.bfloat16), runtime=runtime,
            session=session, coordinator=coordinator, name=name)

    def functional(self, *, session):
        self.gather.functional(session=session)
        self.source = self.output = None
        return self

    def __call__(self, source=None):
        owned = self.source if source is None else source
        packets = self.gather(owned.view(torch.bfloat16).view(self.packets, self.packet_width))
        by_rank = packets.view(owned.dtype).reshape(self.packets, self.world, -1, self.columns)
        result = by_rank.transpose(0, 1).reshape(self.world * self.owned, self.columns)[:self.rows]
        if source is None:
            self.output.copy_(result)
            return self.output
        return result
