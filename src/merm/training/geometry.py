from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Literal, Optional, Tuple, Type, TypeVar, Union
import torch
from einops import rearrange
from torch import Tensor, nn
from merm.representations import (
    GeometryImages,
    GeometryMetrics,
    MultiViewMeshes,
    PosedGeometryViews,
    PosedViews,
    RGBImages,
)
from merm.representations.math import safe_normalize
from merm.losses import GeometryLoss
from merm.nn import BasicTokenizerConfig, BasicTransformerConfig, Module, UnaryModuleType
from merm.nn.utils.hook import AttentionHook
from merm.nn.utils.init import init_weights
from merm.utils.tensor_dataclass import Float, Size, TensorDataclass
from merm.models.geometry import *

class GeometryObjective:

    loss = GeometryLoss(depth_l2=1.0, normal_angular_l1=0.5, normal_perceptual=0.5, mask_mse=1.0)
    def train_step(
        self,
        model: GeometryModel,
        batch: Union[MultiViewMeshes, PosedGeometryViews],
        *,
        visual: bool = False,
    ) -> Tuple[Optional[Tensor], Optional[GeometryMetrics], Optional[RGBImages]]:
        batch = batch.to(model.device)
        if isinstance(batch, MultiViewMeshes):
            gt_geos = batch.rendered(memory_efficient=True)
            source_views = batch.views
            del batch
        else:
            source_views = batch.as_posed_views()
            gt_geos = batch.geometries
        pred_geos = model(source_views) # [B]
        pred_geos.replace_(depths=torch.cat((gt_geos.depths[..., :2], pred_geos.depths[..., 2:]), dim=-1))
        metrics = pred_geos.eval_with(gt_geos)
        loss = self.loss(pred_geos, gt=gt_geos)

        if visual:
            pred_geos = pred_geos.replace(depths=torch.where(pred_geos.masks > 0.5, pred_geos.depths, 0))
            vis = (
                source_views.images
                    .vstack(pred_geos.visualize_depths())
                    .vstack(gt_geos.visualize_depths())
                    .vstack(pred_geos.visualize_normals())
                    .vstack(gt_geos.visualize_normals())
            )
        else:
            vis = None
        return loss, metrics, vis
