from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
from einops import rearrange
from torch import Tensor

from merm.representations import GeometryImages

from merm.losses.image import _get_frozen_vgg19, _get_frozen_vgg_lpips


@dataclass
class GeometryLoss:

    depth_l1: Optional[float] = None
    depth_l2: Optional[float] = None
    normal_l1: Optional[float] = None
    normal_angular_l1: Optional[float] = None
    normal_lpips: Optional[float] = None
    normal_perceptual: Optional[float] = None
    mask_l1: Optional[float] = None
    mask_mse: Optional[float] = None

    def compute_l1(self, pred: Tensor, *, gt: Tensor, mask: Tensor) -> Tensor:
        return ((pred - gt) * mask).abs().sum(-1).mean()

    def compute_l2(self, pred: Tensor, *, gt: Tensor, mask: Tensor) -> Tensor:
        return (((pred - gt) * mask).square().sum(-1) + 1e-8).sqrt().mean()

    def compute_lpips(self, pred: Tensor, *, gt: Tensor, mask: Tensor) -> Tensor:
        mask = mask > 0.5
        return _get_frozen_vgg_lpips(pred.device)(
            rearrange(torch.where(mask, pred, 1), '... h w c -> (...) c h w'),
            rearrange(torch.where(mask, gt, 1), '... h w c -> (...) c h w'),
        ).mean()

    def compute_perceptual(self, pred: Tensor, *, gt: Tensor, mask: Tensor) -> Tensor:
        mask = mask > 0.5
        return _get_frozen_vgg19(pred.device)(
            rearrange(torch.where(mask, pred, 1), '... h w c -> (...) c h w'),
            rearrange(torch.where(mask, gt, 1), '... h w c -> (...) c h w'),
        )

    def __call__(self, pred: GeometryImages, *, gt: GeometryImages) -> Tensor:
        assert pred.shape == gt.shape, (pred.shape, gt.shape)
        loss = pred.depths.new_zeros(())
        if self.depth_l1 is not None:
            loss = loss + self.depth_l1 * self.compute_l1(pred.depths, gt=gt.depths, mask=gt.masks)
        if self.depth_l2 is not None:
            loss = loss + self.depth_l2 * self.compute_l2(pred.depths, gt=gt.depths, mask=gt.masks)
        if self.normal_l1 is not None:
            loss = loss + self.normal_l1 * self.compute_l1(pred.normals, gt=gt.normals, mask=gt.masks)
        if self.normal_angular_l1 is not None:
            loss = loss + self.normal_angular_l1 * self.compute_l1(
                (pred.normals * gt.normals).sum(-1, keepdim=True),
                gt=1, mask=gt.masks,
            )
        if self.normal_lpips is not None:
            loss = loss + self.normal_lpips * self.compute_lpips(pred.normals, gt=gt.normals, mask=gt.masks)
        if self.normal_perceptual is not None:
            loss = loss + self.normal_perceptual * self.compute_perceptual(pred.normals, gt=gt.normals, mask=gt.masks)
        if self.mask_l1 is not None:
            loss = loss + self.mask_l1 * (pred.masks - gt.masks).abs().mean()
        if self.mask_mse is not None:
            loss = loss + self.mask_mse * (pred.masks - gt.masks).square().mean()
        return loss
