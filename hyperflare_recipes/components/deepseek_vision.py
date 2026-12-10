# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared DeepSeek ViT, spatial aligner, and bounded image feature delivery."""

import copy
from contextlib import nullcontext
from dataclasses import dataclass, replace

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from ignition.components.vision_delivery import PreparedFeaturePublication
from hyperflare_recipes.components.linear import UnquantizedProjection
from hyperflare_recipes.components.mlp import MLPScratch, PreparedMLP
from hyperflare_recipes.components.rms_norm import PreparedRMSNorm
from hyperflare_recipes.components.varlen_attention import PreparedVarlenAttention
from hyperflare_recipes.components.vision_staging import stage_copies
from hyperflare_recipes.components.weights import MLPWeights
from ignition.preparation.persistent import persistent_copy, persistent_empty, persistent_zeros
from ignition.preparation.tensor_metadata import NumericStorage, record_numeric_tensor
from ignition.preparation.tuning import register_finalizer

BLOCK_WEIGHTS = ("norm1.weight", "attn.wqkv.weight", "attn.wqkv.bias", "attn.wo.weight", "attn.wo.bias",
                 "norm2.weight", "mlp.w1.weight", "mlp.w2.weight")
RESIDENT_WEIGHTS = ("vision.patch_embed.proj.weight", "vision.patch_embed.proj.bias", "vision.norm.weight")
ALIGNER_WEIGHTS = ("aligner.w1.weight", "aligner.w1.bias", "aligner.w2.weight", "aligner.w2.bias")
VISION_BLOCKS = 32


def _full(tensor):
    return tensor if tensor._base is None else tensor._base


def staging_example_donors(scratch, block, resident, aligner):
    return (({"block." + suffix: tensor for suffix, tensor in block.items()},
             [_full(scratch.merged), _full(scratch.aligned), _full(scratch.activated), _full(scratch.output)]),
            (dict(resident), [_full(scratch.output), _full(scratch.activated), _full(scratch.aligned)]),
            (dict(aligner), [_full(scratch.mlp.gate_up), _full(scratch.qkv), _full(scratch.mlp.intermediate),
                             _full(scratch.projected), _full(scratch.attended)]))


def carve_examples(templates, donors, alignment=256):
    used, views, fresh = [0] * len(donors), {}, 0
    for role, template in sorted(templates.items(), key=lambda item: -item[1].nbytes):
        shape, dtype, nbytes = tuple(template.shape), template.dtype, template.nbytes
        for index, donor in enumerate(donors):
            start = -(-used[index] // alignment) * alignment
            if donor.is_contiguous() and donor.device == template.device and start + nbytes <= donor.nbytes:
                flat = donor.reshape(-1).view(torch.uint8)
                views[role] = flat[start:start + nbytes].view(dtype).view(shape)
                used[index] = start + nbytes
                break
        else:
            views[role] = torch.zeros(shape, dtype=dtype, device=template.device)
            fresh += nbytes
    return views, fresh


def _projection_with(projection, weight, bias):
    rebound = copy.copy(projection)
    rebound.weight, rebound.bias = weight, bias
    return rebound


def _mlp_with(mlp, gate_up, down):
    rebound = copy.copy(mlp)
    rebound.up_projection = _projection_with(mlp.up_projection, gate_up, None)
    rebound.down_projection = _projection_with(mlp.down_projection, down, None)
    return rebound


@dataclass(frozen=True)
class VisionInputs:
    vision_pixel_values: torch.Tensor
    vision_position_ids: torch.Tensor
    vision_merge_indices: torch.Tensor
    vision_cu_seqlens: torch.Tensor
    vision_num_patches: torch.Tensor
    vision_num_features: torch.Tensor
    vision_slot: torch.Tensor
    vision_generation: torch.Tensor
    vision_feature_offset: torch.Tensor

    @classmethod
    def allocate(cls, device, *, patches, host_allocator=None):
        def pzeros(shape, dtype=torch.int32):
            return persistent_zeros(shape, dtype, device)

        if host_allocator is not None:
            pixel_values = host_allocator("vision_pixel_values", (patches, 588), torch.float32).device_view
            pixel_values.zero_()
        else:
            pixel_values = torch.zeros((patches, 588), dtype=torch.float32, device=device)

        return cls(
            pixel_values,
            pzeros((patches, 2), torch.int64),
            pzeros((patches // 9, 9)),
            pzeros(2),
            pzeros(1),
            pzeros(1),
            persistent_empty(1, torch.int32, device).fill_(-1),
            pzeros(1, torch.int64),
            pzeros(1),
        )

    def buffers(self):
        return {name: getattr(self, name) for name in self.__dataclass_fields__}


@dataclass(frozen=True)
class VisionScratch:
    patches: torch.Tensor
    residual: torch.Tensor
    normalized: torch.Tensor
    qkv: torch.Tensor
    query: torch.Tensor
    key: torch.Tensor
    value: torch.Tensor
    attended: torch.Tensor
    projected: torch.Tensor
    mlp: MLPScratch
    merged: torch.Tensor
    aligned: torch.Tensor
    activated: torch.Tensor
    output: torch.Tensor

    @classmethod
    def allocate(cls, patches, device, *, hidden, shared_slab: bool = False):
        def zeros(*shape):
            return torch.zeros(shape, dtype=torch.bfloat16, device=device)

        if not shared_slab:
            return cls(zeros(patches, 588), zeros(patches, 1024), zeros(patches, 1024),
                zeros(patches, 3072), *(zeros(patches, 16, 64) for _ in range(3)),
                zeros(patches, 1024), zeros(patches, 1024), MLPScratch.allocate(patches, 1024, 2816, device),
                zeros(patches // 9, 9216), *(zeros(patches // 9, hidden) for _ in range(3)))

        from math import prod

        def _align256(n: int) -> int:
            return (n + 255) & ~255

        def _bytes(shape) -> int:
            return prod(shape) * 2

        attn_bytes = sum(
            _align256(_bytes(s))
            for s in (
                (patches, 3072), (patches, 16, 64), (patches, 16, 64),
                (patches, 16, 64), (patches, 1024), (patches, 1024),
            )
        )
        mlp_bytes = sum(
            _align256(_bytes(s))
            for s in ((patches, 2 * 2816), (patches, 2816), (patches, 1024))
        )
        head_bytes = sum(
            _align256(_bytes(s))
            for s in (
                (patches // 9, 9216), (patches // 9, hidden),
                (patches // 9, hidden), (patches // 9, hidden),
            )
        )
        slab = torch.zeros(max(attn_bytes, mlp_bytes, head_bytes), dtype=torch.uint8, device=device)

        def _slice(off, shape):
            n = _bytes(shape)
            return slab[off : off + n].view(torch.bfloat16).view(shape), _align256(off + n)

        off = 0
        qkv, off = _slice(off, (patches, 3072))
        q, off = _slice(off, (patches, 16, 64))
        k, off = _slice(off, (patches, 16, 64))
        v, off = _slice(off, (patches, 16, 64))
        attended, off = _slice(off, (patches, 1024))
        projected, off = _slice(off, (patches, 1024))

        off = 0
        gu, off = _slice(off, (patches, 2 * 2816))
        inter, off = _slice(off, (patches, 2816))
        mlp_out, off = _slice(off, (patches, 1024))
        mlp = MLPScratch(gu, inter, mlp_out)

        off = 0
        merged, off = _slice(off, (patches // 9, 9216))
        aligned, off = _slice(off, (patches // 9, hidden))
        activated, off = _slice(off, (patches // 9, hidden))
        output, off = _slice(off, (patches // 9, hidden))

        return cls(
            zeros(patches, 588), zeros(patches, 1024), zeros(patches, 1024),
            qkv, q, k, v, attended, projected, mlp,
            merged, aligned, activated, output,
        )

    def rows(self, patches):
        return type(self)(
            *(
                self.mlp.rows(patches)
                if name == "mlp"
                else getattr(self, name)[
                    : patches // 9 if name in ("merged", "aligned", "activated", "output") else patches
                ]
                for name in self.__dataclass_fields__
            )
        )


class PreparedVision:
    def __init__(self, weights, scratch, inputs, *, session, workspace, name, stage_weights=False,
                 kernel_copy=False, examples=None):
        self.inputs = inputs
        self.capacity = scratch.patches.shape[0]
        self.position_limit = self.capacity
        tokens, device = scratch.patches.shape[0], scratch.patches.device
        self.frequencies = persistent_copy(10000 ** (-torch.arange(0, 32, 2, dtype=torch.float32, device=device) / 32))
        cu = persistent_zeros(2, torch.int32, device)
        self.staged, self.kernel_copy = bool(stage_weights), bool(kernel_copy)
        bound = weights
        if self.staged:
            bound = self._prepare_staging(weights, scratch, {} if examples is None else examples)

        def project(key, source, out):
            return UnquantizedProjection(
                source,
                bound[key + ".weight"],
                out,
                bias=bound.get(key + ".bias"),
                session=session,
                name=name + "." + key,
            ).functional(session=session)

        # Isolate staging scratch slots from the outer checkpoint NumericStorage;
        # the host-mapped source weights are recorded explicitly in _prepare_staging.
        with NumericStorage() if self.staged else nullcontext():
            self._prepare_kernels(bound, scratch, tokens, cu, project, session=session, workspace=workspace, name=name)
        if self.staged:
            register_finalizer(session, self._release_examples)

    def _prepare_kernels(self, weights, scratch, tokens, cu, project, *, session, workspace, name):
        self.patch = project("vision.patch_embed.proj", scratch.patches, scratch.residual)
        self.blocks = []
        for index in range(32):
            prefix = f"vision.blocks.{index}"
            norm1 = PreparedRMSNorm(
                scratch.residual,
                weights[prefix + ".norm1.weight"],
                scratch.normalized,
                eps=1e-6,
                session=session,
                name=f"{name}.{index}.norm1",
            ).functional()
            qkv = project(prefix + ".attn.wqkv", scratch.normalized, scratch.qkv)
            output = project(prefix + ".attn.wo", scratch.attended, scratch.projected)
            norm2 = PreparedRMSNorm(
                scratch.residual,
                weights[prefix + ".norm2.weight"],
                scratch.normalized,
                eps=1e-6,
                session=session,
                name=f"{name}.{index}.norm2",
            ).functional()
            mlp = PreparedMLP(
                scratch.normalized,
                MLPWeights(weights[prefix + ".mlp.w1.weight"], weights[prefix + ".mlp.w2.weight"]),
                scratch.mlp.gate_up,
                scratch.mlp.intermediate,
                scratch.mlp.output,
                session=session,
                name=f"{name}.{index}.mlp",
                workspace=workspace,
                round_silu=True,
            ).functional(session=session)
            self.blocks.append((norm1, qkv, output, norm2, mlp))
        self.attention = PreparedVarlenAttention(
            scratch.query,
            scratch.key,
            scratch.value,
            cu,
            scratch.attended.view(tokens, 16, 64),
            session=session,
            workspace=workspace,
            name=name + ".attention",
        ).functional(session=session)
        self.norm = PreparedRMSNorm(
            scratch.residual,
            weights["vision.norm.weight"],
            scratch.normalized,
            eps=1e-6,
            session=session,
            name=name + ".norm",
        ).functional()
        self.align1 = project("aligner.w1", scratch.merged, scratch.aligned)
        self.align2 = project("aligner.w2", scratch.activated, scratch.output)

    def _prepare_staging(self, weights, scratch, examples):
        self.block_sources = tuple(
            {suffix: weights[f"vision.blocks.{index}.{suffix}"]
             for suffix in BLOCK_WEIGHTS if f"vision.blocks.{index}.{suffix}" in weights}
            for index in range(VISION_BLOCKS))
        self.resident_sources = {name: weights[name] for name in RESIDENT_WEIGHTS if name in weights}
        self.aligner_sources = {name: weights[name] for name in ALIGNER_WEIGHTS if name in weights}
        first = self.block_sources[0]
        if any(set(sources) != set(first) or any(sources[key].shape != first[key].shape
                                                 or sources[key].dtype != first[key].dtype for key in first)
               for sources in self.block_sources):
            raise ValueError("vision weight staging requires every block to share one weight geometry")
        for sources in (*self.block_sources, self.resident_sources, self.aligner_sources):
            for tensor in sources.values():
                record_numeric_tensor(tensor)

        self.staging_example_bytes = 0
        for roles, donors in staging_example_donors(scratch, first, self.resident_sources, self.aligner_sources):
            if all("vision.staging." + role in examples for role in roles):
                continue
            carved, fresh = carve_examples(roles, donors)
            examples.update(("vision.staging." + role, value) for role, value in carved.items())
            self.staging_example_bytes += fresh

        def example(role, tensor):
            value = examples["vision.staging." + role]
            if value.shape != tensor.shape or value.dtype != tensor.dtype:
                raise ValueError(f"vision staging example {role} does not match the parked geometry")
            return value

        bound = dict(weights)
        for index in range(VISION_BLOCKS):
            for suffix, tensor in self.block_sources[index].items():
                bound[f"vision.blocks.{index}.{suffix}"] = example("block." + suffix, tensor)
        for name, tensor in (*self.resident_sources.items(), *self.aligner_sources.items()):
            bound[name] = example(name, tensor)
        return bound

    def _release_examples(self):
        self.patch = _projection_with(self.patch, None, None)
        self.blocks = [(replace(norm1, weight=None), _projection_with(qkv, None, None),
                        _projection_with(output, None, None), replace(norm2, weight=None), _mlp_with(mlp, None, None))
                       for norm1, qkv, output, norm2, mlp in self.blocks]
        self.norm = replace(self.norm, weight=None)
        self.align1 = _projection_with(self.align1, None, None)
        self.align2 = _projection_with(self.align2, None, None)

    @property
    def staging_bytes(self):
        if not self.staged:
            return None

        def size(sources):
            return sum(tensor.nbytes for tensor in sources.values())

        return size(self.block_sources[0]), size(self.resident_sources), size(self.aligner_sources)

    def __call__(self, pixels, positions, cu, indices):
        patch, norm, align1, align2 = self.patch, self.norm, self.align1, self.align2
        if self.staged:
            resident = stage_copies(pixels, self.resident_sources, kernel_copy=self.kernel_copy)
            patch = _projection_with(patch, resident["vision.patch_embed.proj.weight"],
                                     resident.get("vision.patch_embed.proj.bias"))
            norm = replace(norm, weight=resident["vision.norm.weight"])
        residual = patch(pixels)
        angles = (positions.float()[:, :, None] * self.frequencies).flatten(1)[:, None, :]
        cos, sin = angles.cos(), angles.sin()

        def rotate(source):
            a, b = source.float().chunk(2, dim=-1)
            return torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1).to(source.dtype)

        for index, (norm1, qkv, output, norm2, mlp) in enumerate(self.blocks):
            if self.staged:
                slot = stage_copies(residual, self.block_sources[index], kernel_copy=self.kernel_copy)
                norm1, norm2 = replace(norm1, weight=slot["norm1.weight"]), replace(norm2, weight=slot["norm2.weight"])
                qkv = _projection_with(qkv, slot["attn.wqkv.weight"], slot.get("attn.wqkv.bias"))
                output = _projection_with(output, slot["attn.wo.weight"], slot.get("attn.wo.bias"))
                mlp = _mlp_with(mlp, slot["mlp.w1.weight"], slot["mlp.w2.weight"])
            q, k, v = qkv(norm1(residual)).view(-1, 3, 16, 64).unbind(1)
            attended = self.attention(rotate(q), rotate(k), v.contiguous(), cu).flatten(1)
            residual = residual + output(attended)
            residual = residual + mlp(norm2(residual))
        normalized = norm(residual)
        merged = merge_image_features(normalized, indices)
        if self.staged:
            aligner = stage_copies(merged, self.aligner_sources, kernel_copy=self.kernel_copy)
            align1 = _projection_with(align1, aligner["aligner.w1.weight"], aligner.get("aligner.w1.bias"))
            align2 = _projection_with(align2, aligner["aligner.w2.weight"], aligner.get("aligner.w2.bias"))
        return align2(F.gelu(align1(merged)))


def merge_image_features(features, indices):
    """Concatenate each spatial patch group in channel-major order."""
    indices = indices.long()
    gathered = features[indices.clamp(0, features.shape[0] - 1)]
    gathered = torch.where(indices[:, :, None] >= 0, gathered, 0)
    return gathered.transpose(1, 2).reshape(indices.shape[0], -1)


@dataclass(frozen=True)
class PrefillVisionInputs:
    vision_token_indices: torch.Tensor
    vision_left: torch.Tensor
    vision_right: torch.Tensor
    vision_feature_slot: torch.Tensor

    @classmethod
    def allocate(cls, tokens, device):
        return cls(
            persistent_empty((tokens,), torch.int32, device).fill_(-1),
            persistent_zeros(tokens, torch.int32, device),
            persistent_zeros(tokens, torch.int32, device),
            persistent_empty((1,), torch.int32, device).fill_(-1),
        )

    def buffers(self):
        return {name: getattr(self, name) for name in self.__dataclass_fields__}


@triton.jit
def _vision_inject_kernel(
    Embedding,
    Tokens,
    Indices,
    RowIndices,
    FeatureSlot,
    Arena,
    Sentinels,
    N_ROWS,
    ARENA_SLOTS,
    ARENA_FEATURES,
    NUM_SENTINELS,
    HIDDEN: tl.constexpr,
    STREAMS: tl.constexpr,
    TOKEN_BASE: tl.constexpr,
    FEATURE_TOKEN: tl.constexpr,
    HAS_ROW_INDICES: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= N_ROWS:
        return
    src_row = tl.load(RowIndices + row).to(tl.int64) if HAS_ROW_INDICES else row.to(tl.int64)
    tok = tl.load(Tokens + src_row).to(tl.int64)
    # Early-return on text tokens before touching host-mapped Arena over PCIe.
    if tok < TOKEN_BASE:
        return
    if tok == FEATURE_TOKEN:
        slot = tl.load(FeatureSlot).to(tl.int64)
        slot = tl.maximum(tl.minimum(slot, ARENA_SLOTS - 1), 0)
        idx = tl.load(Indices + src_row).to(tl.int64)
        idx = tl.maximum(tl.minimum(idx, ARENA_FEATURES - 1), 0)
        src_base = Arena + (slot * ARENA_FEATURES + idx) * HIDDEN
    else:
        s_idx = tl.maximum(tl.minimum(tok - TOKEN_BASE, NUM_SENTINELS - 1), 0)
        src_base = Sentinels + s_idx * HIDDEN
    emb_base = Embedding + row.to(tl.int64) * (STREAMS * HIDDEN)
    for col0 in tl.static_range(0, HIDDEN, BLOCK):
        offs = col0 + tl.arange(0, BLOCK)
        mask = offs < HIDDEN
        val = tl.load(src_base + offs, mask=mask)
        for s in tl.static_range(STREAMS):
            tl.store(emb_base + s * HIDDEN + offs, val, mask=mask)


class VisionState:
    def __init__(self, weights, inputs, prefill, requests, *, features, token_base, sentinel_names, feature_type,
                 image_slots=None, arena=None):
        from ignition.components.capacity import image_capacity

        self.inputs, self.prefill, self.requests = inputs, prefill, requests
        self.token_base, self.feature_token = token_base, token_base + feature_type
        device = inputs.token_ids.device
        self.feature_slot = prefill.vision_feature_slot
        shape = (image_capacity(requests.capacity, image_slots), features, weights["image_start"].numel())
        if arena is None:
            arena = torch.zeros(shape, dtype=torch.bfloat16, device=device)
        elif (arena.shape != shape or arena.dtype != torch.bfloat16 or arena.device != device
              or not arena.is_contiguous()):
            raise ValueError("image feature arena must be contiguous BF16 storage with the prepared shape and device")
        self.arena = arena
        self.generation = persistent_zeros(requests.capacity, torch.int64, device)
        self.count = persistent_zeros(requests.capacity, torch.int32, device)
        self.sentinels = persistent_copy(torch.stack([weights[name] for name in sentinel_names]))

    def visible(self, metadata):
        count = metadata.token_ids.numel()
        return self.prefill.vision_left[:count], self.prefill.vision_right[:count]

    def validate_prefill(self, tokens, lengths):
        b, p = self.inputs, self.prefill
        slot = b.row_slot_ids[:1].long().clamp(0, self.requests.capacity - 1)
        index = p.vision_token_indices[: tokens.numel()]
        offsets = torch.arange(tokens.numel(), device=tokens.device)
        live, image = offsets < lengths[0], tokens >= self.token_base
        feature = tokens == self.feature_token
        valid = (p.vision_left[: tokens.numel()] >= 0) & (p.vision_left[: tokens.numel()] <= offsets)
        valid &= (p.vision_right[: tokens.numel()] >= 0) & (
            p.vision_right[: tokens.numel()] + offsets < lengths[0]
        )
        valid &= (~feature & (index == -1)) | (feature & (index >= 0) & (index < self.count[slot]))
        valid &= ~image | (self.generation[slot] == b.row_generations[0])
        valid &= ~image | ((self.feature_slot >= 0) & (self.feature_slot < self.arena.shape[0]))
        return (~live | valid).all()

    def _inject_impl(self, metadata, embedding, row_indices=None):
        if embedding.ndim == 2:
            rows, hidden = embedding.shape
            streams = 1
        elif embedding.ndim == 3:
            rows, streams, hidden = embedding.shape
        else:
            raise ValueError(
                f"vision injection expects 2D [N, H] or 3D [N, S, H] embedding, got shape {tuple(embedding.shape)}"
            )
        if hidden != self.arena.shape[2]:
            raise ValueError(f"vision injection hidden {hidden} does not match arena width {self.arena.shape[2]}")
        tokens_full = metadata.token_ids
        indices_full = self.prefill.vision_token_indices[: tokens_full.numel()]
        if (
            embedding.is_cuda
            and embedding.is_contiguous()
            and self.arena.is_contiguous()
            and self.sentinels.is_contiguous()
            and tokens_full.is_contiguous()
            and indices_full.is_contiguous()
            and (row_indices is None or row_indices.is_contiguous())
        ):
            if rows == 0:
                return
            block = min(1024, triton.next_power_of_2(hidden))
            torch.library.wrap_triton(_vision_inject_kernel)[(rows,)](
                embedding,
                tokens_full,
                indices_full,
                tokens_full if row_indices is None else row_indices,
                self.feature_slot,
                self.arena,
                self.sentinels,
                rows,
                self.arena.shape[0],
                self.arena.shape[1],
                self.sentinels.shape[0],
                HIDDEN=hidden,
                STREAMS=streams,
                TOKEN_BASE=self.token_base,
                FEATURE_TOKEN=self.feature_token,
                HAS_ROW_INDICES=row_indices is not None,
                BLOCK=block,
                num_warps=4,
            )
            return
        tokens = tokens_full if row_indices is None else torch.index_select(tokens_full, 0, row_indices)
        is_vision = tokens >= self.token_base
        if not torch.compiler.is_compiling() and not bool(is_vision.any()):
            return
        slot = self.feature_slot.long().clamp(0, self.arena.shape[0] - 1)
        index = (
            indices_full if row_indices is None else torch.index_select(indices_full, 0, row_indices)
        ).long().clamp(0, self.arena.shape[1] - 1)
        value = torch.where(
            (tokens == self.feature_token)[:, None],
            self.arena[slot, index],
            self.sentinels[(tokens - self.token_base).clamp(0, self.sentinels.shape[0] - 1)],
        )
        if streams > 1:
            value = value[:, None, :].expand(-1, streams, -1)
            mask = is_vision[:, None, None]
        else:
            mask = is_vision[:, None]
        embedding.copy_(torch.where(mask, value, embedding))

    def inject(self, metadata, embedding):
        self._inject_impl(metadata, embedding, row_indices=None)

    def inject_rows(self, metadata, embedding, row_indices):
        """Inject vision features/sentinels into a rank-sharded ``embedding`` slice (2D ``[N, H]`` or 3D ``[N, S, H]``)."""
        self._inject_impl(metadata, embedding, row_indices=row_indices)


class PreparedVisionGeneration:
    def __init__(self, encoder, state, completion, frame, sequence):
        self.encoder, self.state = encoder, state
        self.publish = PreparedFeaturePublication(state, encoder.inputs, completion, frame, sequence)

    def __call__(self):
        e, s = self.encoder, self.state
        i, r = e.inputs, s.requests
        capacity = e.capacity
        slot = i.vision_slot.long().clamp(0, r.capacity - 1)
        count, features = i.vision_num_patches, i.vision_num_features
        offset = i.vision_feature_offset
        current = (i.vision_slot >= 0) & (i.vision_slot < r.capacity)
        current &= (i.vision_generation == r.generation[slot]) & (r.status[slot] == 1)
        valid = current & (count > 0) & (count <= capacity) & (features > 0) & (features <= capacity // 9)
        valid &= (offset >= 0) & (offset + features <= s.arena.shape[1])
        valid &= (offset == 0) | ((s.generation[slot] == i.vision_generation) & (s.count[slot] == offset))
        valid &= (i.vision_cu_seqlens[0] == 0) & (i.vision_cu_seqlens[1] == count)
        patch_live = torch.arange(capacity, device=count.device) < count
        indices = i.vision_merge_indices[: capacity // 9]
        feature_live = torch.arange(capacity // 9, device=count.device) < features
        valid &= (~feature_live[:, None] | ((indices >= -1) & (indices < count))).all()
        valid &= (~patch_live[:, None] | torch.isfinite(i.vision_pixel_values[:capacity])).all()
        valid &= (
            ~patch_live[:, None]
            | ((i.vision_position_ids[:capacity] >= 0) & (i.vision_position_ids[:capacity] < capacity))
        ).all()
        valid &= (s.feature_slot >= 0) & (s.feature_slot < s.arena.shape[0])
        errors = (~valid).to(torch.int32)
        pixels = torch.where(valid & patch_live[:, None], i.vision_pixel_values[:capacity], 0).to(torch.bfloat16)
        positions = torch.where(valid & patch_live[:, None], i.vision_position_ids[:capacity], 0)
        merge = torch.where(valid & feature_live[:, None], indices, -1)
        cu = torch.where(valid, i.vision_cu_seqlens, 0)
        num_features = torch.where(valid, features, 0)
        output = e(pixels, positions, cu, merge)
        finite = (~feature_live[:, None] | torch.isfinite(output)).all()
        errors = errors | (~finite).int() * 64
        self.publish(output, num_features, errors)
