"""Vectorized Spatial Attention Concentration (SAC) and Cumulative Attention Radius (CAR) metrics."""

from __future__ import annotations

from typing import List, Tuple

import torch
from torch import Tensor


def compute_spatial_attention_concentration(
    t2i_attn: Tensor,
    car_thresholds: List[float] = [0.5, 0.75, 0.9],
    eps: float = 1e-8,
) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """
    Compute SAC and CAR metrics for multi-view attention analysis.

    Args:
        t2i_attn: Target-to-input attention weights of shape ``[..., Vi, NP, NP]``.
            Raw (unnormalized across views) attention weights where ``Vi`` is the
            number of input views and ``NP x NP`` is the patch grid.
        car_thresholds: Cumulative attention thresholds for effective receptive
            field computation.
        eps: Small constant for numerical stability.

    Returns:
        A tuple of:
        - **sac** ``[...]``: Spatial Attention Concentration (higher = more concentrated, [0, 1]).
        - **erf** ``[..., N_thresholds]``: Effective Receptive Field in patch units at each threshold (aggregated across views).
        - **erf_per_view** ``[..., Vi, N_thresholds]``: Per-view Effective Receptive Field.
        - **view_weights** ``[..., Vi]``: Per-view attention mass.
        - **centroids** ``[..., Vi, 2]``: Per-view attention centroid coordinates (h, w).
    """
    orig_dtype = t2i_attn.dtype
    t2i_attn = t2i_attn.float()

    NP = t2i_attn.shape[-1]

    # Step 1: Per-view attention mass
    w_v = t2i_attn.sum(dim=(-2, -1))  # [..., Vi]

    # Step 2: Per-view normalization
    p = t2i_attn / (w_v[..., None, None] + eps)  # [..., Vi, NP, NP]

    # Step 3: Build 2D coordinate grid
    grid_h = torch.arange(NP, device=t2i_attn.device, dtype=torch.float32)
    grid_w = torch.arange(NP, device=t2i_attn.device, dtype=torch.float32)
    coords = torch.stack(
        torch.meshgrid(grid_h, grid_w, indexing="ij"), dim=-1
    )  # [NP, NP, 2]

    # Step 4: Attention-weighted centroid per view
    centroid = (p[..., None] * coords).sum(dim=(-3, -2))  # [..., Vi, 2]

    # Step 5: Spatial variance per view
    diff = coords - centroid[..., None, None, :]  # [..., Vi, NP, NP, 2]
    sq_dist = (diff**2).sum(dim=-1)  # [..., Vi, NP, NP]
    var_per_view = (p * sq_dist).sum(dim=(-2, -1))  # [..., Vi]

    # Step 6: Aggregate across views (attention-weighted)
    total_w = w_v.sum(dim=-1, keepdim=True) + eps  # [..., 1]
    sav = (w_v * var_per_view).sum(dim=-1) / total_w.squeeze(-1)  # [...]

    # Step 7: Normalize and invert to get SAC
    sigma2_max = (NP**2 - 1) / 6.0
    sac = (1.0 - sav / sigma2_max).clamp(0.0, 1.0)  # [...]

    # Step 8: Compute ERF (Effective Receptive Field)
    dist_from_centroid = sq_dist.sqrt()  # [..., Vi, NP, NP]

    flat_dist = dist_from_centroid.flatten(-2, -1)  # [..., Vi, NP*NP]
    flat_p = p.flatten(-2, -1)  # [..., Vi, NP*NP]

    sorted_idx = flat_dist.argsort(dim=-1)
    sorted_dist = flat_dist.gather(-1, sorted_idx)  # [..., Vi, NP*NP]
    sorted_p = flat_p.gather(-1, sorted_idx)  # [..., Vi, NP*NP]

    cum_p = sorted_p.cumsum(dim=-1)  # [..., Vi, NP*NP]

    erf_per_view = []
    for tau in car_thresholds:
        mask = cum_p >= tau  # [..., Vi, NP*NP]
        first_idx = mask.float().argmax(dim=-1)  # [..., Vi]
        radius = sorted_dist.gather(-1, first_idx.unsqueeze(-1)).squeeze(-1)  # [..., Vi]
        erf_per_view.append(radius)
    erf_per_view = torch.stack(erf_per_view, dim=-1)  # [..., Vi, N_thresholds]

    erf = (w_v.unsqueeze(-1) * erf_per_view).sum(dim=-2) / total_w  # [..., N_thresholds]

    # Cast back to original dtype if needed
    if orig_dtype != torch.float32:
        sac = sac.to(orig_dtype)
        erf = erf.to(orig_dtype)
        erf_per_view = erf_per_view.to(orig_dtype)
        w_v = w_v.to(orig_dtype)
        centroid = centroid.to(orig_dtype)

    return sac, erf, erf_per_view, w_v, centroid
