from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor


@torch.no_grad()
def sinkhorn_log(cost: Tensor, epsilon: float, num_iters: int) -> Tensor:
    """
    Log-domain Sinkhorn algorithm for uniform marginals.

    Args:
        cost: [B, N, N] pairwise cost matrix (e.g. squared L2 distances).
        epsilon: Entropic regularization strength.
        num_iters: Number of row/column normalization iterations.

    Returns:
        P: [B, N, N] doubly-stochastic transport plan (rows & cols sum to 1).
    """
    log_K = -cost / epsilon  # [B, N, N]
    log_u = cost.new_zeros(cost.shape[0], cost.shape[1], 1)  # [B, N, 1]
    log_v = cost.new_zeros(cost.shape[0], 1, cost.shape[2])  # [B, 1, N]
    for _ in range(num_iters):
        log_u = -torch.logsumexp(log_K + log_v, dim=2, keepdim=True)
        log_v = -torch.logsumexp(log_K + log_u, dim=1, keepdim=True)
    return (log_u + log_K + log_v).exp()


@dataclass
class SinkhornOTLoss:

    """
    Sinkhorn optimal-transport loss for permutation-invariant set matching.

    Finds a soft doubly-stochastic assignment P between predicted and GT token
    sets via entropic OT, then uses `<P, C>` (transport cost) as the loss.
    P is detached so gradients flow only through the cost matrix.

    The output is normalized to ``F.mse_loss`` scale: ``mean_{n,d} cost``, so
    loss values are directly comparable when switching between MSE and Sinkhorn.

    Memory: O(B * N^2) for the N×N cost & plan matrices.
    """

    epsilon: float = 1.0
    """Entropic regularization.  Lower → sharper (approaches Hungarian).
    Should be on the order of typical pairwise squared-L2 costs.
    For VecSet latents (64-D, per-channel std ~0.3-0.8) typical costs are
    O(1)–O(30), so epsilon ∈ [0.1, 10] is a reasonable search range."""

    num_iters: int = 50
    """Number of Sinkhorn iterations.  50 is typically sufficient for
    well-conditioned cost matrices; increase if epsilon is very small."""

    def __call__(self, pred: Tensor, *, gt: Tensor) -> Tensor:
        """
        Args:
            pred: ``[B, N, D]`` predicted tokens.
            gt:   ``[B, N, D]`` ground-truth tokens (same shape).

        Returns:
            Scalar loss (mean matched transport cost, MSE-scale normalized).
        """
        assert pred.shape == gt.shape, f'{pred.shape} != {gt.shape}'
        B, N, D = pred.shape

        # Float32 for numerical stability inside Sinkhorn.
        pred_f = pred.float()
        gt_f = gt.float()

        # Pairwise squared-L2 cost  [B, N, N]
        cost = torch.cdist(pred_f, gt_f).square()

        # Soft assignment (detached — no grad through Sinkhorn iters)
        P = sinkhorn_log(cost, self.epsilon, self.num_iters)

        # <P, C> / (N*D) → same scale as F.mse_loss
        loss = (P * cost).sum(dim=(1, 2)).mean() / (N * D)
        return loss.to(pred.dtype)
