# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Feature-gated native ``b12x`` CuTe DSL 3-stage persistent megakernel for DS41 TrellisMX (TP=1/2/3/4).

Wraps ``b12x.moe.persistent`` around native TrellisMX P8
routed MoE FC1/FC2 execution using SM120 Programmatic Dependent Launch (PDL) and zero-copy
P8 scratch views:

1. ``TrellisMXPreFFNMegakernel``:
   ``invRoPE + wo_a + wo_b + Push-v2 Attn P2P AllReduce (J_XA) + Post-Attn mHC (J_OWNA)
   + FFN mHC Sinkhorn-20 (J_MIX) + Pre-FFN RMSNorm (J_XNORM) + Router GEMV + Exact Top-K
   + Early MXFP8 Shared Expert (Gate/Up+SwiGLU+Down -> shared_out)
   + Warp-level P8 H512 -> suh -> H128 -> MXFP8 input packing directly into P8 scratch``
2. ``P8NativeTPMoE.run_routed_fc1_fc2(..., prepacked_input=True)``:
   Skips redundant P8 input boundary prep and standalone ``P8CoupledTopKSumKernel``, leaving
   raw per-route outputs in P8 scratch and PDL-triggering Stage 3.
3. ``TrellisMXPostFFNMegakernel``:
   ``PDL wait + Fused P8CoupledTopKSum (H128 -> svh -> H512) + shared_out
   + Push-v2 MLP P2P AllReduce (J_XF)
   + optional J_PN (Post-FFN mHC + Next-Layer Pre-Attn RMSNorm + optional MXFP8 quant)``.

All three stages execute inside a single ``@torch.library.custom_op`` while transient
P8 scratch / routing / shared buffers are allocated inside the traced forward so Inductor
reuses them across decoder layers with zero persistent VRAM overhead.
"""

from __future__ import annotations

import itertools
import weakref

import torch

from b12x.gemm.blockscaled import MXFP8LinearWeight
from hyperflare_recipes.components.ds41_mxfp4_megakernel import (
    _allowed_shared_down_strides,
    _as_uint8_view_if_e8m0,
    _extract_wo_parts,
    _fallback_oa_for_intermediate,
    _reject,
)
from hyperflare_recipes.components.moe import _is_trellismx_p8_experts
from ignition.preparation.persistent import persistent_zeros
from ignition.preparation.tensor_metadata import record_numeric_tensor
from ignition.preparation.tuning import register_finalizer

try:
    from b12x.moe.persistent import (
        LAYER_HIDDEN as TRELLISMX_LAYER_HIDDEN,
        LAYER_MAX_ROWS as TRELLISMX_LAYER_MAX_ROWS,
        TRELLISMX_SUPPORTED_INTERS as TRELLISMX_LAYER_SUPPORTED_INTERS,
        TRELLISMX_SUPPORTED_OA as TRELLISMX_LAYER_SUPPORTED_OA,
        TRELLISMX_SUPPORTED_WORLD_SIZES as TRELLISMX_LAYER_SUPPORTED_WORLD_SIZES,
        compile_trellismx_post_ffn,
        compile_trellismx_pre_ffn,
        default_trellismx_oa_for_intermediate,
        launch_trellismx_post_ffn,
        launch_trellismx_pre_ffn,
        pack_peer_ptrs_tensor,
        resolve_layer_max_rows as resolve_trellismx_layer_max_rows,
        trellismx_persistent_layer_workspace_nbytes as trellismx_layer_workspace_nbytes,
    )

    _HAS_TRELLISMX_PERSISTENT_LAYER = True
except ImportError:
    _HAS_TRELLISMX_PERSISTENT_LAYER = False
    TRELLISMX_LAYER_HIDDEN = 5120
    TRELLISMX_LAYER_MAX_ROWS = 96
    TRELLISMX_LAYER_SUPPORTED_INTERS = ()
    TRELLISMX_LAYER_SUPPORTED_OA = ()
    TRELLISMX_LAYER_SUPPORTED_WORLD_SIZES = ()
    compile_trellismx_post_ffn = None
    compile_trellismx_pre_ffn = None
    default_trellismx_oa_for_intermediate = None
    launch_trellismx_post_ffn = None
    launch_trellismx_pre_ffn = None
    pack_peer_ptrs_tensor = None
    resolve_trellismx_layer_max_rows = None
    trellismx_layer_workspace_nbytes = None


_HANDLES = itertools.count(1)
_OWNERS: weakref.WeakValueDictionary[int, object] = weakref.WeakValueDictionary()
_LOGGED_ACTIVATIONS: set[tuple] = set()


def has_trellismx_persistent_layer() -> bool:
    """Return True when ``b12x.moe.persistent`` provides the TrellisMX Pre/Post-FFN persistent megakernels."""
    return _HAS_TRELLISMX_PERSISTENT_LAYER


def supported_trellismx_layer_world_sizes() -> tuple[int, ...]:
    """Return the Push-v2 world sizes supported by the installed TrellisMX 3-stage layer megakernel."""
    return tuple(int(w) for w in TRELLISMX_LAYER_SUPPORTED_WORLD_SIZES)


def _resolve_trellismx_regime(tokens: int) -> int:
    return int(resolve_trellismx_layer_max_rows(int(tokens)))


def _trellis_intermediate_size(routed) -> int | None:
    inter = getattr(routed, "intermediate_size", None)
    if inter is None:
        impl = getattr(routed, "_impl", None)
        if impl is not None:
            inter = getattr(impl, "intermediate_size", None)
            if inter is None:
                rep = getattr(impl, "representation", None)
                val = None if rep is None else getattr(rep, "value", None)
                inter = None if val is None else getattr(val, "intermediate_size", None)
    return None if inter is None else int(inter)


def _trellismx_p8_runtime(routed):
    from b12x.moe.fused_moe.trellismx_p8 import trellismx_p8_attachment

    attachment = trellismx_p8_attachment(routed)
    return None if attachment is None else getattr(attachment, "runtime", None)


def _shared_trellismx_workspace(
    device: torch.device,
    session,
    intermediate: int,
    max_rows: int,
    oa: int,
) -> torch.Tensor:
    """Share one self-resetting 3-stage layer workspace per ``(session, device, intermediate, regime, oa)``."""
    nbytes = int(
        trellismx_layer_workspace_nbytes(
            intermediate=intermediate,
            max_rows=max_rows,
            oa=oa,
            full_tail=True,
        )
    )
    if session is None:
        ws = persistent_zeros((nbytes,), dtype=torch.uint8, device=device)
        record_numeric_tensor(ws)
        return ws
    cache = getattr(session, "_ds41_trellismx_layer_workspaces", None)
    if cache is None:
        cache = {}
        session._ds41_trellismx_layer_workspaces = cache
    key = (int(device.index or 0), int(intermediate), int(max_rows), int(oa))
    ws = cache.get(key)
    if ws is None:
        ws = persistent_zeros((nbytes,), dtype=torch.uint8, device=device)
        record_numeric_tensor(ws)
        cache[key] = ws
    return ws


@torch.library.custom_op(
    "flare::ds41_trellismx_layer_megakernel",
    mutates_args=(
        "workspace",
        "p8_scratch",
        "topk_ids",
        "topk_weights",
        "shared_out",
        "y_norm_buf",
        "combined_out",
        "resid1",
        "ffn_pre",
        "ffn_post",
        "ffn_comb",
    ),
)
def _run_ds41_trellismx_layer_megakernel(
    o_attn: torch.Tensor,
    cos_sin: torch.Tensor,
    wo_a_vals: torch.Tensor,
    wo_a_scale_mma: torch.Tensor,
    wo_b_vals: torch.Tensor,
    wo_b_scale_mma: torch.Tensor,
    resid0: torch.Tensor,
    attn_post: torch.Tensor,
    attn_comb: torch.Tensor,
    attn_pre: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    ffn_norm: torch.Tensor,
    w_router: torch.Tensor,
    correction_bias: torch.Tensor,
    vision_correction_bias: torch.Tensor | None,
    image_mask: torch.Tensor | None,
    num_valid_tokens: torch.Tensor | None,
    positions: torch.Tensor | None,
    sh_gu_vals: torch.Tensor,
    sh_gu_scale_mma: torch.Tensor,
    sh_dn_vals: torch.Tensor,
    sh_dn_scale_mma: torch.Tensor,
    workspace: torch.Tensor,
    p8_scratch: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    shared_out: torch.Tensor,
    y_norm_buf: torch.Tensor | None,
    combined_out: torch.Tensor,
    resid1: torch.Tensor,
    ffn_pre: torch.Tensor,
    ffn_post: torch.Tensor,
    ffn_comb: torch.Tensor,
    handle: int,
) -> None:
    owner: PreparedDS41TrellisMXLayerMegakernel = _OWNERS[handle]  # type: ignore[assignment]
    owner._launch_3stage(
        o_attn=o_attn,
        cos_sin=cos_sin,
        wo_a_vals=wo_a_vals,
        wo_a_scale_mma=wo_a_scale_mma,
        wo_b_vals=wo_b_vals,
        wo_b_scale_mma=wo_b_scale_mma,
        resid0=resid0,
        attn_post=attn_post,
        attn_comb=attn_comb,
        attn_pre=attn_pre,
        fn=fn,
        hc_scale=hc_scale,
        hc_base=hc_base,
        ffn_norm=ffn_norm,
        w_router=w_router,
        correction_bias=correction_bias,
        vision_correction_bias=vision_correction_bias,
        image_mask=image_mask,
        num_valid_tokens=num_valid_tokens,
        positions=positions,
        sh_gu_vals=sh_gu_vals,
        sh_gu_scale_mma=sh_gu_scale_mma,
        sh_dn_vals=sh_dn_vals,
        sh_dn_scale_mma=sh_dn_scale_mma,
        workspace=workspace,
        p8_scratch=p8_scratch,
        topk_ids=topk_ids,
        topk_weights=topk_weights,
        shared_out=shared_out,
        y_norm_buf=y_norm_buf,
        combined_out=combined_out,
        resid1=resid1,
        ffn_pre=ffn_pre,
        ffn_post=ffn_post,
        ffn_comb=ffn_comb,
    )


@_run_ds41_trellismx_layer_megakernel.register_fake
def _fake_ds41_trellismx_layer_megakernel(
    o_attn,
    cos_sin,
    wo_a_vals,
    wo_a_scale_mma,
    wo_b_vals,
    wo_b_scale_mma,
    resid0,
    attn_post,
    attn_comb,
    attn_pre,
    fn,
    hc_scale,
    hc_base,
    ffn_norm,
    w_router,
    correction_bias,
    vision_correction_bias,
    image_mask,
    num_valid_tokens,
    positions,
    sh_gu_vals,
    sh_gu_scale_mma,
    sh_dn_vals,
    sh_dn_scale_mma,
    workspace,
    p8_scratch,
    topk_ids,
    topk_weights,
    shared_out,
    y_norm_buf,
    combined_out,
    resid1,
    ffn_pre,
    ffn_post,
    ffn_comb,
    handle,
):
    pass


@torch.library.custom_op(
    "flare::ds41_trellismx_layer_post_norm",
    mutates_args=(
        "workspace",
        "p8_scratch",
        "topk_ids",
        "topk_weights",
        "shared_out",
        "y_norm_buf",
        "combined_out",
        "resid1",
        "ffn_pre",
        "ffn_post",
        "ffn_comb",
        "pm_next_resid",
        "pm_next_norm_out",
    ),
)
def _run_ds41_trellismx_layer_post_norm(
    o_attn: torch.Tensor,
    cos_sin: torch.Tensor,
    wo_a_vals: torch.Tensor,
    wo_a_scale_mma: torch.Tensor,
    wo_b_vals: torch.Tensor,
    wo_b_scale_mma: torch.Tensor,
    resid0: torch.Tensor,
    attn_post: torch.Tensor,
    attn_comb: torch.Tensor,
    attn_pre: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    ffn_norm: torch.Tensor,
    w_router: torch.Tensor,
    correction_bias: torch.Tensor,
    vision_correction_bias: torch.Tensor | None,
    image_mask: torch.Tensor | None,
    num_valid_tokens: torch.Tensor | None,
    positions: torch.Tensor | None,
    sh_gu_vals: torch.Tensor,
    sh_gu_scale_mma: torch.Tensor,
    sh_dn_vals: torch.Tensor,
    sh_dn_scale_mma: torch.Tensor,
    workspace: torch.Tensor,
    p8_scratch: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    shared_out: torch.Tensor,
    y_norm_buf: torch.Tensor | None,
    pm_next_norm: torch.Tensor,
    combined_out: torch.Tensor,
    resid1: torch.Tensor,
    ffn_pre: torch.Tensor,
    ffn_post: torch.Tensor,
    ffn_comb: torch.Tensor,
    pm_next_resid: torch.Tensor,
    pm_next_norm_out: torch.Tensor,
    pm_norm_eps: float,
    pm_min_amax: float,
    handle: int,
) -> None:
    owner: PreparedDS41TrellisMXLayerMegakernel = _OWNERS[handle]  # type: ignore[assignment]
    owner._launch_3stage(
        o_attn=o_attn,
        cos_sin=cos_sin,
        wo_a_vals=wo_a_vals,
        wo_a_scale_mma=wo_a_scale_mma,
        wo_b_vals=wo_b_vals,
        wo_b_scale_mma=wo_b_scale_mma,
        resid0=resid0,
        attn_post=attn_post,
        attn_comb=attn_comb,
        attn_pre=attn_pre,
        fn=fn,
        hc_scale=hc_scale,
        hc_base=hc_base,
        ffn_norm=ffn_norm,
        w_router=w_router,
        correction_bias=correction_bias,
        vision_correction_bias=vision_correction_bias,
        image_mask=image_mask,
        num_valid_tokens=num_valid_tokens,
        positions=positions,
        sh_gu_vals=sh_gu_vals,
        sh_gu_scale_mma=sh_gu_scale_mma,
        sh_dn_vals=sh_dn_vals,
        sh_dn_scale_mma=sh_dn_scale_mma,
        workspace=workspace,
        p8_scratch=p8_scratch,
        topk_ids=topk_ids,
        topk_weights=topk_weights,
        shared_out=shared_out,
        y_norm_buf=y_norm_buf,
        pm_next_norm=pm_next_norm,
        combined_out=combined_out,
        resid1=resid1,
        ffn_pre=ffn_pre,
        ffn_post=ffn_post,
        ffn_comb=ffn_comb,
        pm_next_resid=pm_next_resid,
        pm_next_norm_out=pm_next_norm_out,
        pm_next_a_vals=None,
        pm_next_a_smma=None,
        pm_norm_eps=pm_norm_eps,
        pm_min_amax=pm_min_amax,
    )


@_run_ds41_trellismx_layer_post_norm.register_fake
def _fake_ds41_trellismx_layer_post_norm(
    o_attn,
    cos_sin,
    wo_a_vals,
    wo_a_scale_mma,
    wo_b_vals,
    wo_b_scale_mma,
    resid0,
    attn_post,
    attn_comb,
    attn_pre,
    fn,
    hc_scale,
    hc_base,
    ffn_norm,
    w_router,
    correction_bias,
    vision_correction_bias,
    image_mask,
    num_valid_tokens,
    positions,
    sh_gu_vals,
    sh_gu_scale_mma,
    sh_dn_vals,
    sh_dn_scale_mma,
    workspace,
    p8_scratch,
    topk_ids,
    topk_weights,
    shared_out,
    y_norm_buf,
    pm_next_norm,
    combined_out,
    resid1,
    ffn_pre,
    ffn_post,
    ffn_comb,
    pm_next_resid,
    pm_next_norm_out,
    pm_norm_eps,
    pm_min_amax,
    handle,
):
    pass


@torch.library.custom_op(
    "flare::ds41_trellismx_layer_post_norm_mxfp8",
    mutates_args=(
        "workspace",
        "p8_scratch",
        "topk_ids",
        "topk_weights",
        "shared_out",
        "y_norm_buf",
        "combined_out",
        "resid1",
        "ffn_pre",
        "ffn_post",
        "ffn_comb",
        "pm_next_resid",
        "pm_next_norm_out",
        "pm_next_a_vals",
        "pm_next_a_smma",
    ),
)
def _run_ds41_trellismx_layer_post_norm_mxfp8(
    o_attn: torch.Tensor,
    cos_sin: torch.Tensor,
    wo_a_vals: torch.Tensor,
    wo_a_scale_mma: torch.Tensor,
    wo_b_vals: torch.Tensor,
    wo_b_scale_mma: torch.Tensor,
    resid0: torch.Tensor,
    attn_post: torch.Tensor,
    attn_comb: torch.Tensor,
    attn_pre: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    ffn_norm: torch.Tensor,
    w_router: torch.Tensor,
    correction_bias: torch.Tensor,
    vision_correction_bias: torch.Tensor | None,
    image_mask: torch.Tensor | None,
    num_valid_tokens: torch.Tensor | None,
    positions: torch.Tensor | None,
    sh_gu_vals: torch.Tensor,
    sh_gu_scale_mma: torch.Tensor,
    sh_dn_vals: torch.Tensor,
    sh_dn_scale_mma: torch.Tensor,
    workspace: torch.Tensor,
    p8_scratch: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    shared_out: torch.Tensor,
    y_norm_buf: torch.Tensor | None,
    pm_next_norm: torch.Tensor,
    combined_out: torch.Tensor,
    resid1: torch.Tensor,
    ffn_pre: torch.Tensor,
    ffn_post: torch.Tensor,
    ffn_comb: torch.Tensor,
    pm_next_resid: torch.Tensor,
    pm_next_norm_out: torch.Tensor,
    pm_next_a_vals: torch.Tensor,
    pm_next_a_smma: torch.Tensor,
    pm_norm_eps: float,
    pm_min_amax: float,
    handle: int,
) -> None:
    owner: PreparedDS41TrellisMXLayerMegakernel = _OWNERS[handle]  # type: ignore[assignment]
    owner._launch_3stage(
        o_attn=o_attn,
        cos_sin=cos_sin,
        wo_a_vals=wo_a_vals,
        wo_a_scale_mma=wo_a_scale_mma,
        wo_b_vals=wo_b_vals,
        wo_b_scale_mma=wo_b_scale_mma,
        resid0=resid0,
        attn_post=attn_post,
        attn_comb=attn_comb,
        attn_pre=attn_pre,
        fn=fn,
        hc_scale=hc_scale,
        hc_base=hc_base,
        ffn_norm=ffn_norm,
        w_router=w_router,
        correction_bias=correction_bias,
        vision_correction_bias=vision_correction_bias,
        image_mask=image_mask,
        num_valid_tokens=num_valid_tokens,
        positions=positions,
        sh_gu_vals=sh_gu_vals,
        sh_gu_scale_mma=sh_gu_scale_mma,
        sh_dn_vals=sh_dn_vals,
        sh_dn_scale_mma=sh_dn_scale_mma,
        workspace=workspace,
        p8_scratch=p8_scratch,
        topk_ids=topk_ids,
        topk_weights=topk_weights,
        shared_out=shared_out,
        y_norm_buf=y_norm_buf,
        pm_next_norm=pm_next_norm,
        combined_out=combined_out,
        resid1=resid1,
        ffn_pre=ffn_pre,
        ffn_post=ffn_post,
        ffn_comb=ffn_comb,
        pm_next_resid=pm_next_resid,
        pm_next_norm_out=pm_next_norm_out,
        pm_next_a_vals=pm_next_a_vals,
        pm_next_a_smma=pm_next_a_smma,
        pm_norm_eps=pm_norm_eps,
        pm_min_amax=pm_min_amax,
    )


@_run_ds41_trellismx_layer_post_norm_mxfp8.register_fake
def _fake_ds41_trellismx_layer_post_norm_mxfp8(
    o_attn,
    cos_sin,
    wo_a_vals,
    wo_a_scale_mma,
    wo_b_vals,
    wo_b_scale_mma,
    resid0,
    attn_post,
    attn_comb,
    attn_pre,
    fn,
    hc_scale,
    hc_base,
    ffn_norm,
    w_router,
    correction_bias,
    vision_correction_bias,
    image_mask,
    num_valid_tokens,
    positions,
    sh_gu_vals,
    sh_gu_scale_mma,
    sh_dn_vals,
    sh_dn_scale_mma,
    workspace,
    p8_scratch,
    topk_ids,
    topk_weights,
    shared_out,
    y_norm_buf,
    pm_next_norm,
    combined_out,
    resid1,
    ffn_pre,
    ffn_post,
    ffn_comb,
    pm_next_resid,
    pm_next_norm_out,
    pm_next_a_vals,
    pm_next_a_smma,
    pm_norm_eps,
    pm_min_amax,
    handle,
):
    pass


class PreparedDS41TrellisMXLayerMegakernel:
    """Feature-gated 3-stage PDL persistent layer megakernel wrapping resident TrellisMX P8 MoE.

    Exposes the same ``run_full_layer(...)`` and ``run_post_norm(...)`` surface as
    :class:`PreparedDS41FullLayerMegakernel` so ``decoder.py``, ``staged.py``, and
    :func:`link_cute_megakernel_post_norm_layers` integrate without special-casing.
    """

    @staticmethod
    def fits(
        source: torch.Tensor,
        layer_weights,
        *,
        top_k: int,
        score_func: str,
        renormalize: bool,
        swiglu_limit: float | None,
        world_size: int = 1,
        allreduce_peer_ptrs=None,
        enabled: bool = True,
        max_rows: int = TRELLISMX_LAYER_MAX_ROWS,
    ) -> bool:
        if not enabled or not has_trellismx_persistent_layer():
            return False
        if (
            source.device.type != "cuda"
            or source.ndim != 2
            or source.dtype != torch.bfloat16
            or not source.is_contiguous()
        ):
            return False
        tokens, hidden = int(source.shape[0]), int(source.shape[1])
        row_limit = min(int(max_rows), TRELLISMX_LAYER_MAX_ROWS)
        if not (1 <= tokens <= row_limit):
            return False
        tag = "DS41-TRELLISMX-MEGA"
        if int(world_size) not in TRELLISMX_LAYER_SUPPORTED_WORLD_SIZES:
            return _reject(source.device, tokens, f"unsupported world_size={world_size}", tag=tag)
        if int(world_size) > 1 and allreduce_peer_ptrs is None:
            return _reject(source.device, tokens, "missing push_v2 allreduce_peer_ptrs", tag=tag)
        cap = torch.cuda.get_device_capability(source.device)
        if cap != (12, 0):
            return _reject(source.device, tokens, f"cap={cap}", tag=tag)
        if hidden != TRELLISMX_LAYER_HIDDEN:
            return _reject(source.device, tokens, f"hidden={hidden}", tag=tag)
        if score_func not in ("sqrtsoftplus", "sigmoid") or not renormalize or swiglu_limit is None:
            return _reject(
                source.device,
                tokens,
                f"score_func={score_func!r} renorm={renormalize} swiglu_limit={swiglu_limit}",
                tag=tag,
            )

        expert_weights = getattr(layer_weights, "experts", None)
        if expert_weights is None or getattr(expert_weights, "hot_map", None) is not None:
            return False
        routed = getattr(expert_weights, "experts", None)
        if (
            routed is None
            or getattr(routed, "_is_offloaded_layer_scales", False)
            or not _is_trellismx_p8_experts(routed)
        ):
            return False

        p8_runtime = _trellismx_p8_runtime(routed)
        if (
            p8_runtime is None
            or not getattr(p8_runtime, "full_coupled", False)
            or not getattr(p8_runtime, "deterministic_output", False)
            or not callable(getattr(p8_runtime, "scratch_views", None))
            or not callable(getattr(p8_runtime, "run_routed_fc1_fc2", None))
        ):
            return _reject(source.device, tokens, "P8 runtime lacks coupled pre/post-FFN bridge", tag=tag)

        router = getattr(expert_weights, "router", None)
        cb = getattr(expert_weights, "correction", None)
        if router is None or not isinstance(router, torch.Tensor):
            return False
        experts = int(router.shape[0]) if router.ndim == 2 else -1
        if (
            router.ndim != 2
            or router.dtype != torch.bfloat16
            or not router.is_contiguous()
            or router.shape[1] != TRELLISMX_LAYER_HIDDEN
            or (experts, int(top_k)) != (384, 6)
            or cb is None
            or cb.dtype != torch.float32
            or not cb.is_contiguous()
            or tuple(cb.shape) != (experts,)
        ):
            return _reject(source.device, tokens, f"router={tuple(router.shape)} top_k={top_k}", tag=tag)

        sm_count = torch.cuda.get_device_properties(source.device).multi_processor_count
        max_rows_regime = _resolve_trellismx_regime(tokens)
        max_tgs = max(1, (max_rows_regime + 7) // 8)
        gate_kp = 20 if max_tgs == 1 else 10
        gate_tasks_per_tg = (experts // 64) * gate_kp
        max_mix_tiles = (max_rows_regime + 7) // 8
        min_grid = max(160, gate_tasks_per_tg + max_mix_tiles, max_mix_tiles + 1)
        grid_ctas = sm_count * 2
        if grid_ctas < min_grid:
            return _reject(
                source.device,
                tokens,
                f"grid_ctas={grid_ctas} (sm_count={sm_count}, cps=2) < {min_grid}",
                tag=tag,
            )
        vcb = getattr(expert_weights, "vision_correction", None)
        if vcb is not None and (
            vcb.dtype != torch.float32 or not vcb.is_contiguous() or tuple(vcb.shape) != (experts,)
        ):
            return _reject(source.device, tokens, f"vcb={tuple(vcb.shape)}/{vcb.dtype}", tag=tag)

        inter = _trellis_intermediate_size(routed)
        if inter not in TRELLISMX_LAYER_SUPPORTED_INTERS:
            return _reject(source.device, tokens, f"intermediate={inter}", tag=tag)

        shared = getattr(expert_weights, "shared", None)
        gu = getattr(shared, "gate_up", None)
        dn = getattr(shared, "down", None)
        if not isinstance(gu, MXFP8LinearWeight) or not isinstance(dn, MXFP8LinearWeight):
            return _reject(source.device, tokens, "shared weights are not MXFP8LinearWeight", tag=tag)
        allowed_strides = _allowed_shared_down_strides(inter)
        if (
            gu.out_features != 2 * inter
            or gu.in_features != TRELLISMX_LAYER_HIDDEN
            or gu.padded_in_features != TRELLISMX_LAYER_HIDDEN
            or dn.out_features != TRELLISMX_LAYER_HIDDEN
            or dn.in_features != inter
            or dn.padded_in_features not in allowed_strides
            or gu.weight.values.dtype != torch.float8_e4m3fn
            or dn.weight.values.dtype != torch.float8_e4m3fn
            or not gu.weight.values.is_contiguous()
            or not dn.weight.values.is_contiguous()
            or gu.weight.scale_mma.storage_offset() != 0
            or dn.weight.scale_mma.storage_offset() != 0
        ):
            return _reject(source.device, tokens, f"shared geometry mismatch N={inter}", tag=tag)

        attn_w = getattr(layer_weights, "attention", None)
        if not isinstance(attn_w, dict) or "output" not in attn_w:
            return _reject(source.device, tokens, "missing attention['output']", tag=tag)
        wo_parts = _extract_wo_parts(attn_w["output"], supported_oa=TRELLISMX_LAYER_SUPPORTED_OA)
        if wo_parts is None:
            return _reject(source.device, tokens, "attention['output'] is not packed MXFP8 wo_a/wo_b", tag=tag)
        oa_dim = wo_parts[4]
        try:
            expected_oa = (
                default_trellismx_oa_for_intermediate(inter)
                if default_trellismx_oa_for_intermediate is not None
                else _fallback_oa_for_intermediate(inter)
            )
        except ValueError:
            expected_oa = None
        if expected_oa is None or oa_dim != expected_oa:
            return _reject(source.device, tokens, f"oa_dim={oa_dim} != expected {expected_oa} for inter={inter}", tag=tag)

        res_w = getattr(layer_weights, "residual", None)
        if not isinstance(res_w, dict):
            return _reject(source.device, tokens, "missing residual weight dict", tag=tag)
        for key in ("hc_ffn_fn", "hc_ffn_scale", "hc_ffn_base", "ffn_norm.weight"):
            if key not in res_w:
                return _reject(source.device, tokens, f"missing residual key {key!r}", tag=tag)
        return True

    def __init__(
        self,
        source: torch.Tensor,
        layer_weights,
        *,
        routed_experts,
        session,
        top_k: int,
        routed_scaling_factor: float,
        swiglu_limit: float,
        has_image_mask: bool,
        has_valid_tokens: bool,
        rank: int = 0,
        world_size: int = 1,
        allreduce_peer_ptrs=None,
        norm_eps: float = 1e-6,
        hc_eps: float = 1e-6,
        score_func: str = "sqrtsoftplus",
        use_pdl: bool = True,
    ):
        self.device = source.device
        self.tokens = int(source.shape[0])
        self.hidden = int(source.shape[1])
        self.max_rows = _resolve_trellismx_regime(self.tokens)
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.norm_eps = float(norm_eps)
        self.hc_eps = float(hc_eps)
        self.score_func = str(score_func)
        self.routed_scaling_factor = float(routed_scaling_factor)
        self.swiglu_limit = float(swiglu_limit)
        self.has_image_mask = bool(has_image_mask)
        self.has_valid_tokens = bool(has_valid_tokens)
        self.use_pdl = bool(use_pdl)
        self.routed_experts = routed_experts

        expert_weights = layer_weights.experts
        self.experts = int(expert_weights.router.shape[0])
        self.top_k = int(top_k)
        self.w_router = expert_weights.router
        self.correction_bias = expert_weights.correction
        self.vision_correction_bias = (
            expert_weights.vision_correction if self.has_image_mask else None
        )
        inter = _trellis_intermediate_size(expert_weights.experts)
        assert inter is not None
        self.intermediate = int(inter)
        self.csf_inline = False

        gu = expert_weights.shared.gate_up
        dn = expert_weights.shared.down
        self.sh_gu_vals = gu.weight.values
        self.sh_gu_scale_mma = _as_uint8_view_if_e8m0(gu.weight.scale_mma)
        self.sh_dn_vals = dn.weight.values
        self.sh_dn_scale_mma = _as_uint8_view_if_e8m0(dn.weight.scale_mma)
        self.sh_dn_k_stride = int(dn.padded_in_features)

        wo_parts = _extract_wo_parts(layer_weights.attention["output"], supported_oa=TRELLISMX_LAYER_SUPPORTED_OA)
        assert wo_parts is not None
        self.wo_a_vals, self.wo_a_scale_mma, self.wo_b_vals, self.wo_b_scale_mma, self.oa = wo_parts

        res_w = layer_weights.residual
        self.fn = res_w["hc_ffn_fn"]
        self.hc_scale = res_w["hc_ffn_scale"]
        self.hc_base = res_w["hc_ffn_base"]
        self.ffn_norm = res_w["ffn_norm.weight"]
        self.fuse_post_mhc = False

        self.allreduce_peer_ptrs = (
            pack_peer_ptrs_tensor(allreduce_peer_ptrs, device=self.device)
            if (
                self.world_size > 1
                and allreduce_peer_ptrs is not None
                and pack_peer_ptrs_tensor is not None
                and not isinstance(allreduce_peer_ptrs, torch.Tensor)
            )
            else allreduce_peer_ptrs
        )
        self.cps = 2

        for t in (
            self.wo_a_vals,
            self.wo_a_scale_mma,
            self.wo_b_vals,
            self.wo_b_scale_mma,
            self.fn,
            self.hc_scale,
            self.hc_base,
            self.ffn_norm,
            self.w_router,
            self.correction_bias,
            self.vision_correction_bias,
            self.sh_gu_vals,
            self.sh_gu_scale_mma,
            self.sh_dn_vals,
            self.sh_dn_scale_mma,
        ):
            if t is not None:
                record_numeric_tensor(t)

        self.workspace = _shared_trellismx_workspace(
            self.device, session, self.intermediate, self.max_rows, self.oa
        )

        # Resolved after P8 tuning completes in ``_finalize`` (or lazily in standalone tests).
        self._p8_runtime = None
        self._p8_config = None
        self._p8_reserve_sms = 0
        self.p8_scratch_nbytes = 0
        self._p8_input_mode = "1plane"
        self._p8_rp2_stride = 0
        self._p8_fp16_route_output = False
        self._p8_supports_prepacked = True

        self._compiled_pre = None
        self._compiled_post = None
        self._compiled_fuse_post_mhc = False
        self.handle = next(_HANDLES)
        _OWNERS[self.handle] = self

        if session is not None:
            register_finalizer(session, self._finalize)

        act_key = (
            "trellismx_layer",
            self.tokens,
            self.max_rows,
            self.experts,
            self.top_k,
            self.intermediate,
            self.oa,
            self.world_size,
        )
        if int(self.device.index or 0) == 0 and act_key not in _LOGGED_ACTIVATIONS:
            _LOGGED_ACTIVATIONS.add(act_key)
            print(
                f"[DS41-TRELLISMX-MEGA] Activated native CuTe 3-stage PDL TrellisMX megakernel: "
                f"M={self.tokens} (regime={self.max_rows}) N={self.intermediate} oa={self.oa} "
                f"TP={self.world_size} E={self.experts} K={self.top_k}",
                flush=True,
            )

    def _inbox_max_rows(self) -> int:
        return TRELLISMX_LAYER_MAX_ROWS if self.world_size > 1 else self.max_rows

    def _resolve_p8_state(self) -> None:
        """Bind the autotuned P8 runtime, launch config, scratch size, and boundary mode."""
        if self._p8_runtime is not None and self.p8_scratch_nbytes > 0:
            return
        re = self.routed_experts
        plan = getattr(re, "plan", None)
        prepared = None if plan is None else getattr(plan, "_prepared", None)
        state = None if prepared is None else getattr(prepared, "state", None)
        if state is not None:
            variant = state.for_tokens(self.tokens) if hasattr(state, "for_tokens") else state
            attachment = variant.attachment
            runtime = attachment.require_live().runtime if hasattr(attachment, "require_live") else attachment.runtime
            config = variant.config
            reserve_sms = int(getattr(variant, "reserve_sms", 0))
            specs = variant.scratch.scratch_specs()
            scratch_nbytes = int(specs[0].nbytes)
        else:
            # Standalone non-session path: derive runtime & default scratch size directly.
            experts = getattr(re, "experts", re)
            runtime = _trellismx_p8_runtime(experts)
            if runtime is None:
                raise RuntimeError("PreparedDS41TrellisMXLayerMegakernel requires an attached P8NativeTPMoE runtime")
            config = getattr(re, "p8_config", None)
            reserve_sms = int(getattr(re, "reserve_sms", 0))
            specs = runtime.scratch_specs(self.device, self.tokens, config=config)
            scratch_nbytes = int(specs[0].nbytes)

        probe_scratch = getattr(re, "scratch", None)
        if probe_scratch is None or (
            isinstance(probe_scratch, torch.Tensor)
            and probe_scratch.numel() * probe_scratch.element_size() < scratch_nbytes
        ):
            probe_scratch = torch.empty((scratch_nbytes,), dtype=torch.uint8, device=self.device)
        views = runtime.scratch_views(self.tokens, probe_scratch, config=config)

        self._p8_runtime = runtime
        self._p8_config = config
        self._p8_reserve_sms = reserve_sms
        self.p8_scratch_nbytes = scratch_nbytes
        self._p8_input_mode = str(views["p8_input_mode"])
        self._p8_rp2_stride = int(views["rp2_stride"])
        self._p8_fp16_route_output = bool(views["fp16_route_output"])
        self._p8_supports_prepacked = bool(views["supports_prepacked_input"])

    def _compile_pre(self):
        return compile_trellismx_pre_ffn(
            mode="full_tail",
            num_experts=self.experts,
            top_k=self.top_k,
            hidden=self.hidden,
            intermediate=self.intermediate,
            oa=self.oa,
            max_rows=self.max_rows,
            ctas_per_sm=self.cps,
            use_pdl=self.use_pdl,
            score_func=self.score_func,
            world_size=self.world_size,
            p8_input_mode=self._p8_input_mode,
            inbox_max_rows=self._inbox_max_rows(),
            device=int(self.device.index or 0),
        )

    def _compile_post(self, *, fuse_post_mhc: bool | None = None):
        eff_fuse = self.fuse_post_mhc if fuse_post_mhc is None else bool(fuse_post_mhc)
        return compile_trellismx_post_ffn(
            num_experts=self.experts,
            top_k=self.top_k,
            hidden=self.hidden,
            max_rows=self.max_rows,
            ctas_per_sm=self.cps,
            use_pdl=self.use_pdl,
            world_size=self.world_size,
            fp16_route_output=self._p8_fp16_route_output,
            has_shared_out=True,
            fuse_post_mhc=eff_fuse,
            inbox_max_rows=self._inbox_max_rows(),
            device=int(self.device.index or 0),
        )

    def _finalize(self):
        from b12x.preparation import load_programs

        self._resolve_p8_state()
        compiled_pre = self._compile_pre()
        compiled_post = self._compile_post(fuse_post_mhc=self.fuse_post_mhc)
        load_programs(compiled_pre)
        load_programs(compiled_post)
        self._compiled_pre = compiled_pre
        self._compiled_post = compiled_post
        self._compiled_fuse_post_mhc = bool(self.fuse_post_mhc)

    def functional(self, *, session=None):
        del session
        return self

    def _launch_3stage(self, **kwargs) -> None:
        self._resolve_p8_state()
        runtime = self._p8_runtime
        assert runtime is not None

        p8_scratch = kwargs["p8_scratch"]
        topk_ids = kwargs["topk_ids"]
        topk_weights = kwargs["topk_weights"]
        shared_out = kwargs["shared_out"]
        y_norm_buf = kwargs.get("y_norm_buf")
        m_tokens = int(shared_out.shape[0])

        views = runtime.scratch_views(m_tokens, p8_scratch, config=self._p8_config)
        inbox_max_rows = self._inbox_max_rows()

        # Stage 1: Attn tail + Push-v2 J_XA + mHC + Pre-FFN Norm + Router/TopK
        #          + Early MXFP8 Shared Expert + P8 H512->suh->H128->MXFP8 input packing
        launch_trellismx_pre_ffn(
            o_attn=kwargs["o_attn"],
            cos_sin=kwargs["cos_sin"],
            wo_a_vals=kwargs["wo_a_vals"],
            wo_a_scale_mma=kwargs["wo_a_scale_mma"],
            wo_b_vals=kwargs["wo_b_vals"],
            wo_b_scale_mma=kwargs["wo_b_scale_mma"],
            resid0=kwargs["resid0"],
            attn_post=kwargs["attn_post"],
            attn_comb=kwargs["attn_comb"],
            attn_pre=kwargs["attn_pre"],
            fn=kwargs["fn"],
            hc_scale=kwargs["hc_scale"],
            hc_base=kwargs["hc_base"],
            ffn_norm=kwargs["ffn_norm"],
            resid1=kwargs["resid1"],
            ffn_pre=kwargs["ffn_pre"],
            ffn_post=kwargs["ffn_post"],
            ffn_comb=kwargs["ffn_comb"],
            y_norm_out=None if self._p8_supports_prepacked else y_norm_buf,
            w_router=kwargs["w_router"],
            correction_bias=kwargs["correction_bias"],
            sh_gu_vals=kwargs["sh_gu_vals"],
            sh_gu_scale_mma=kwargs["sh_gu_scale_mma"],
            sh_dn_vals=kwargs["sh_dn_vals"],
            sh_dn_scale_mma=kwargs["sh_dn_scale_mma"],
            gate_up_suh=views["gate_up_suh"],
            p8_packed_a=views["packed_a"],
            p8_scale_flat=views["scale_flat"],
            topk_ids_out=topk_ids,
            topk_weights_out=topk_weights,
            shared_out=shared_out,
            ws=kwargs["workspace"],
            vision_correction_bias=kwargs["vision_correction_bias"],
            image_mask=kwargs["image_mask"],
            num_valid_tokens=kwargs["num_valid_tokens"],
            positions=kwargs["positions"],
            mode="full_tail",
            num_experts=self.experts,
            top_k=self.top_k,
            intermediate=self.intermediate,
            oa=self.oa,
            max_rows=self.max_rows,
            ctas_per_sm=self.cps,
            use_pdl=self.use_pdl,
            score_func=self.score_func,
            p8_input_mode=self._p8_input_mode,
            p8_rp2_stride=self._p8_rp2_stride,
            routed_scaling_factor=self.routed_scaling_factor,
            swiglu_limit=self.swiglu_limit,
            norm_eps=self.norm_eps,
            hc_eps=self.hc_eps,
            allreduce_peer_ptrs=self.allreduce_peer_ptrs,
            rank=self.rank,
            world_size=self.world_size,
            inbox_max_rows=inbox_max_rows,
            compiled=self._compiled_pre,
        )

        # Stage 2: Native TrellisMX P8 Routed MoE FC1 + FC2 (zero-copy via p8_scratch)
        routes, fp16_route = runtime.run_routed_fc1_fc2(
            topk_weights,
            topk_ids,
            scratch=p8_scratch,
            x=None if self._p8_supports_prepacked else y_norm_buf,
            config=self._p8_config,
            reserve_sms=self._p8_reserve_sms,
            prepacked_input=self._p8_supports_prepacked,
        )

        # Stage 3: PDL wait + Fused P8CoupledTopKSum (H128->svh->H512) + shared_out
        #          + Push-v2 MLP P2P AllReduce (J_XF) + optional J_PN
        pm_next_resid = kwargs.get("pm_next_resid")
        pm_next_norm_out = kwargs.get("pm_next_norm_out")
        want_fuse = pm_next_resid is not None or pm_next_norm_out is not None
        compiled_post = (
            self._compiled_post
            if (
                self._compiled_post is not None
                and self._compiled_fuse_post_mhc == want_fuse
                and self._p8_fp16_route_output == bool(fp16_route)
            )
            else None
        )
        launch_trellismx_post_ffn(
            routes=routes,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            ws=kwargs["workspace"],
            combined_out=kwargs["combined_out"],
            down_svh=views["down_svh"] if fp16_route else None,
            shared_out=shared_out,
            num_valid_tokens=kwargs["num_valid_tokens"],
            positions=kwargs["positions"],
            num_experts=self.experts,
            top_k=self.top_k,
            intermediate=self.intermediate,
            oa=self.oa,
            full_tail=True,
            max_rows=self.max_rows,
            ctas_per_sm=self.cps,
            use_pdl=self.use_pdl,
            fp16_route_output=bool(fp16_route),
            allreduce_peer_ptrs=self.allreduce_peer_ptrs,
            rank=self.rank,
            world_size=self.world_size,
            inbox_max_rows=inbox_max_rows,
            pm_resid1=kwargs.get("resid1") if want_fuse else None,
            pm_ffn_post=kwargs.get("ffn_post") if want_fuse else None,
            pm_ffn_comb=kwargs.get("ffn_comb") if want_fuse else None,
            pm_ffn_pre=kwargs.get("ffn_pre") if want_fuse else None,
            pm_next_norm=kwargs.get("pm_next_norm"),
            pm_next_resid=pm_next_resid,
            pm_next_norm_out=pm_next_norm_out,
            pm_next_a_vals=kwargs.get("pm_next_a_vals"),
            pm_next_a_smma=kwargs.get("pm_next_a_smma"),
            pm_norm_eps=self.norm_eps if kwargs.get("pm_norm_eps") is None else float(kwargs["pm_norm_eps"]),
            pm_min_amax=float(kwargs.get("pm_min_amax", 0.0)),
            compiled=compiled_post,
        )

    def _alloc_transient_buffers(self, m: int, dev: torch.device):
        self._resolve_p8_state()
        p8_scratch = torch.empty((self.p8_scratch_nbytes,), dtype=torch.uint8, device=dev)
        topk_ids = torch.empty((m, self.top_k), dtype=torch.int32, device=dev)
        topk_weights = torch.empty((m, self.top_k), dtype=torch.float32, device=dev)
        shared_out = torch.empty((m, self.hidden), dtype=torch.bfloat16, device=dev)
        y_norm_buf = (
            None
            if self._p8_supports_prepacked
            else torch.empty((m, self.hidden), dtype=torch.bfloat16, device=dev)
        )
        return p8_scratch, topk_ids, topk_weights, shared_out, y_norm_buf

    def run_post_norm(
        self,
        attended: torch.Tensor,
        residual: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor,
        attn_mix: torch.Tensor,
        positions: torch.Tensor | None,
        next_norm: torch.Tensor,
        *,
        angles: torch.Tensor,
        image_mask: torch.Tensor | None = None,
        num_valid_tokens: torch.Tensor | None = None,
        dense_encoded_layout=None,
        mma_pads=None,
        norm_eps: float | None = None,
        min_amax: float = 0.0,
        out_residual: torch.Tensor | None = None,
        out_normalized: torch.Tensor | None = None,
        out_qkv_bases=None,
        out_pre_mix: torch.Tensor | None = None,
        token_scale=None,
    ):
        """Run Pre-FFN -> TrellisMX P8 FC1/FC2 -> Post-FFN + fused Post-FFN mHC + next Pre-Attn RMSNorm."""
        if token_scale is not None:
            raise ValueError("TrellisMX persistent layer megakernel does not support non-None token_scale")
        o_attn = attended.reshape(attended.shape[0], -1)
        m = int(residual.shape[0])
        dev = residual.device
        p8_scratch, topk_ids, topk_weights, shared_out, y_norm_buf = self._alloc_transient_buffers(m, dev)
        combined_out = torch.empty((m, self.hidden), dtype=torch.bfloat16, device=dev)
        resid1 = torch.empty_like(residual)
        ffn_pre = torch.empty((m, 4), dtype=torch.float32, device=dev) if out_pre_mix is None else out_pre_mix
        ffn_post = torch.empty((m, 4), dtype=torch.float32, device=dev)
        ffn_comb = torch.empty((m, 4, 4), dtype=torch.float32, device=dev)
        next_resid = torch.empty_like(residual) if out_residual is None else out_residual
        next_norm_out = (
            torch.empty((m, self.hidden), dtype=torch.bfloat16, device=dev)
            if out_normalized is None
            else out_normalized
        )
        im_u8 = None
        if image_mask is not None and self.has_image_mask:
            if image_mask.dtype == torch.bool and image_mask.is_contiguous():
                im_u8 = image_mask.view(torch.uint8)
            else:
                im_u8 = image_mask.to(torch.uint8).contiguous()
        eff_eps = self.norm_eps if norm_eps is None else float(norm_eps)
        if out_qkv_bases is not None or dense_encoded_layout is not None:
            if out_qkv_bases is not None:
                a_values, a_scales, a_scales_mma = out_qkv_bases
            else:
                from hyperflare_recipes.components.mla_norm_quant import dense_bases_with_pads

                a_values, a_scales, a_scales_mma = dense_bases_with_pads(
                    dense_encoded_layout, dev, mma_pads
                )
            _run_ds41_trellismx_layer_post_norm_mxfp8(
                o_attn,
                angles,
                self.wo_a_vals,
                self.wo_a_scale_mma,
                self.wo_b_vals,
                self.wo_b_scale_mma,
                residual,
                post,
                comb,
                attn_mix,
                self.fn,
                self.hc_scale,
                self.hc_base,
                self.ffn_norm,
                self.w_router,
                self.correction_bias,
                self.vision_correction_bias,
                im_u8,
                num_valid_tokens if self.has_valid_tokens else None,
                positions,
                self.sh_gu_vals,
                self.sh_gu_scale_mma,
                self.sh_dn_vals,
                self.sh_dn_scale_mma,
                self.workspace,
                p8_scratch,
                topk_ids,
                topk_weights,
                shared_out,
                y_norm_buf,
                next_norm,
                combined_out,
                resid1,
                ffn_pre,
                ffn_post,
                ffn_comb,
                next_resid,
                next_norm_out,
                a_values,
                a_scales_mma,
                eff_eps,
                float(min_amax),
                self.handle,
            )
            prequant_qkv_bases = (a_values, a_scales, a_scales_mma)
        else:
            _run_ds41_trellismx_layer_post_norm(
                o_attn,
                angles,
                self.wo_a_vals,
                self.wo_a_scale_mma,
                self.wo_b_vals,
                self.wo_b_scale_mma,
                residual,
                post,
                comb,
                attn_mix,
                self.fn,
                self.hc_scale,
                self.hc_base,
                self.ffn_norm,
                self.w_router,
                self.correction_bias,
                self.vision_correction_bias,
                im_u8,
                num_valid_tokens if self.has_valid_tokens else None,
                positions,
                self.sh_gu_vals,
                self.sh_gu_scale_mma,
                self.sh_dn_vals,
                self.sh_dn_scale_mma,
                self.workspace,
                p8_scratch,
                topk_ids,
                topk_weights,
                shared_out,
                y_norm_buf,
                next_norm,
                combined_out,
                resid1,
                ffn_pre,
                ffn_post,
                ffn_comb,
                next_resid,
                next_norm_out,
                eff_eps,
                float(min_amax),
                self.handle,
            )
            prequant_qkv_bases = None
        return (next_resid, next_norm_out, prequant_qkv_bases), ffn_pre

    def run_full_layer(
        self,
        attended: torch.Tensor,
        residual: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor,
        attn_mix: torch.Tensor,
        positions: torch.Tensor | None,
        *,
        angles: torch.Tensor,
        image_mask: torch.Tensor | None = None,
        num_valid_tokens: torch.Tensor | None = None,
        out=None,
        token_scale=None,
    ):
        if token_scale is not None:
            raise ValueError("TrellisMX persistent layer megakernel does not support non-None token_scale")
        o_attn = attended.reshape(attended.shape[0], -1)
        m = int(residual.shape[0])
        dev = residual.device
        p8_scratch, topk_ids, topk_weights, shared_out, y_norm_buf = self._alloc_transient_buffers(m, dev)
        if out is not None:
            combined_out, resid1, ffn_post, ffn_comb, ffn_pre = out
        else:
            combined_out = torch.empty((m, self.hidden), dtype=torch.bfloat16, device=dev)
            resid1 = torch.empty_like(residual)
            ffn_pre = torch.empty((m, 4), dtype=torch.float32, device=dev)
            ffn_post = torch.empty((m, 4), dtype=torch.float32, device=dev)
            ffn_comb = torch.empty((m, 4, 4), dtype=torch.float32, device=dev)
        im_u8 = None
        if image_mask is not None and self.has_image_mask:
            if image_mask.dtype == torch.bool and image_mask.is_contiguous():
                im_u8 = image_mask.view(torch.uint8)
            else:
                im_u8 = image_mask.to(torch.uint8).contiguous()
        _run_ds41_trellismx_layer_megakernel(
            o_attn,
            angles,
            self.wo_a_vals,
            self.wo_a_scale_mma,
            self.wo_b_vals,
            self.wo_b_scale_mma,
            residual,
            post,
            comb,
            attn_mix,
            self.fn,
            self.hc_scale,
            self.hc_base,
            self.ffn_norm,
            self.w_router,
            self.correction_bias,
            self.vision_correction_bias,
            im_u8,
            num_valid_tokens if self.has_valid_tokens else None,
            positions,
            self.sh_gu_vals,
            self.sh_gu_scale_mma,
            self.sh_dn_vals,
            self.sh_dn_scale_mma,
            self.workspace,
            p8_scratch,
            topk_ids,
            topk_weights,
            shared_out,
            y_norm_buf,
            combined_out,
            resid1,
            ffn_pre,
            ffn_post,
            ffn_comb,
            self.handle,
        )
        return combined_out, (resid1, ffn_post, ffn_comb), ffn_pre
