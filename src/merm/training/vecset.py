from __future__ import annotations
import gc
import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Dict, Literal, Optional, Tuple, Type, TypeVar
import torch
import torch.nn.functional as F
from einops import rearrange
from torch import Tensor, nn
from merm.representations import BaseMetrics, GeometryMetrics, MultiViewVecSet, PosedViews, RGBImages, VecSet
from merm.losses import SinkhornOTLoss
from merm.nn import Module
from merm.nn.geometry.ngtformer import NGTFormerConfig
from merm.nn.utils.hook import AttentionHook
from merm.utils.tensor_dataclass import Float, Size, TensorDataclass
from merm.models.vecset import *

class VecSetObjective:

    loss_type = "sinkhorn"
    sinkhorn_epsilon = 1.0
    sinkhorn_iters = 10
    def train_step(
        self,
        model: VecSetModel,
        batch: MultiViewVecSet,
        *,
        visual: bool = False,
    ) -> Tuple[Optional[Tensor], Optional[VecSetMetrics], Optional[RGBImages]]:
        batch = batch.to(model.device)
        pred_vecset = model(batch.views, scale=batch.vecset.scale)

        pred_feats = pred_vecset.features
        gt_feats = batch.vecset.features
        mse_loss = F.mse_loss(pred_feats, gt_feats)

        if self.loss_type == 'sinkhorn':
            sinkhorn = SinkhornOTLoss(epsilon=self.sinkhorn_epsilon, num_iters=self.sinkhorn_iters)
            ot_loss = sinkhorn(pred_feats, gt=gt_feats)
            loss = ot_loss
            metrics = VecSetMetrics(
                attr_mse=mse_loss.detach().expand(batch.shape[0]),
                ot_cost=ot_loss.detach().expand(batch.shape[0]),
            )
        else:
            loss = mse_loss
            metrics = VecSetMetrics(
                attr_mse=mse_loss.detach().expand(batch.shape[0]),
            )

        if visual:
            gc.collect()
            torch.cuda.empty_cache()
            pred_geos = batch.replace(vecset=pred_vecset.detach()).as_multiview_meshes().rendered(memory_efficient=True)
            gt_geos = batch.as_multiview_meshes().rendered(memory_efficient=True)
            vis = (
                batch.views.images
                    .vstack(pred_geos.visualize_normals())
                    .vstack(gt_geos.visualize_normals())
                    .get_stacked()
            )
        else:
            vis = None
        return loss, metrics, vis
