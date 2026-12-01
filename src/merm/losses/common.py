from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch.nn.functional as F
from torch import Tensor


@dataclass
class BasicLoss:

    l1: Optional[float] = None
    mse: Optional[float] = None
    bce: Optional[float] = None

    def compute_l1(self, pred: Tensor, *, gt: Tensor) -> Tensor:
        return F.l1_loss(pred, gt)

    def compute_mse(self, pred: Tensor, *, gt: Tensor) -> Tensor:
        return F.mse_loss(pred, gt)

    def compute_bce(self, pred_logits: Tensor, *, gt: Tensor) -> Tensor:
        return F.binary_cross_entropy_with_logits(pred_logits, gt)

    def __call__(self, pred: Tensor, *, gt: Tensor, logits: bool = False) -> Tensor:
        assert pred.shape == gt.shape, (pred.shape, gt.shape)
        assert self.bce is None or logits
        loss = pred.new_zeros(1)
        if self.bce is not None:
            loss = loss + self.bce * self.compute_bce(pred, gt=gt)
        if logits:
            pred = pred.sigmoid()
        if self.l1 is not None:
            loss = loss + self.l1 * self.compute_l1(pred, gt=gt)
        if self.mse is not None:
            loss = loss + self.mse * self.compute_mse(pred, gt=gt)
        return loss
