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
from merm.representations import BaseMetrics, GeometryMetrics, MultiViewSLATs, PosedViews, RGBImages, SLATs
from merm.nn import Module, sparse as sp
from merm.nn.geometry.ngtformer import NGTFormerConfig
from merm.nn.utils.hook import AttentionHook
from merm.utils.tensor_dataclass import Float, Size, TensorDataclass
from merm.models.slat import *

class SLATObjective:
    def train_step(
        self,
        model: SLATBaseModel,
        batch: MultiViewSLATs,
        *,
        visual: bool = False,
    ) -> Tuple[Optional[Tensor], Optional[SLATMetrics], Optional[RGBImages]]:
        batch = batch.to(model.device)
        pred_slats, info = model(batch.views, ref_slats=batch.slats) # [B]
        mse_loss = F.mse_loss(pred_slats.features, batch.slats.features) * 0.04

        metrics = SLATMetrics(
            attr_mse=mse_loss.detach().expand(batch.shape[0]),
            flag_acc=info.flag_acc.detach(),
            flag_rec=info.flag_rec.detach(),
        )
        loss = mse_loss + info.flag_bce.mean() * 0.4
        if visual:
            gc.collect()
            torch.cuda.empty_cache()
            pred_geos = batch.replace(slats=pred_slats.detach()).as_multiview_meshes().rendered(memory_efficient=True)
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
