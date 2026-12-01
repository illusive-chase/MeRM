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
from merm.utils.dataclass import DF
from merm.losses import SinkhornOTLoss
from merm.nn import Module
from merm.nn.geometry.ngtformer import NGTFormerConfig
from merm.nn.utils.hook import AttentionHook
from merm.utils.tensor_dataclass import Float, Size, TensorDataclass


# ---------------------------------------------------------------------------
# Per-channel normalization stats (computed from 64 GSO VecSet latents)
# bias = per-channel mean, mean = per-channel std (following SLAT naming)
# ---------------------------------------------------------------------------

VECSET_BIAS = torch.tensor([
    -0.008208, -0.019674,  0.012517, -0.037767,  0.097535,  0.064775, -0.084454, -0.081534,
    -0.042648, -0.105739,  0.004260,  0.007930, -0.075774, -0.003083, -0.053768, -0.013311,
    -0.010450, -0.014566,  0.111271, -0.034699,  0.055732,  0.003643,  0.010963, -0.005925,
    -0.045889, -0.110868,  0.085578, -0.010729,  0.015319,  0.028912,  0.046860,  0.012446,
    -0.052821,  0.033030, -0.041830,  0.048588,  0.042040,  0.009664,  0.008526, -0.003369,
     0.051806,  0.009524, -0.027604, -0.066584, -0.020571,  0.023598,  0.016169, -0.054431,
     0.008091,  0.058168,  0.026217,  0.049465,  0.002013,  0.045588,  0.037190,  0.017414,
    -0.002663, -0.017508,  0.019945,  0.058776, -0.041943, -0.004404,  0.041396, -0.016415,
])

VECSET_MEAN = torch.tensor([
    0.514489, 0.430235, 0.277927, 0.726547, 0.443108, 0.333261, 0.429822, 0.688286,
    0.425515, 0.405858, 0.454692, 0.417113, 0.297232, 0.715996, 0.629807, 0.588266,
    0.723501, 0.562022, 0.648822, 0.531352, 0.490610, 0.612928, 0.558484, 0.643114,
    0.767975, 0.355890, 0.604049, 0.570950, 0.598250, 0.493714, 0.337004, 0.438867,
    0.461079, 0.314779, 0.489127, 0.417313, 0.577224, 0.614888, 0.467311, 0.644750,
    0.440496, 0.752316, 0.498748, 0.604279, 0.548913, 0.426786, 0.599464, 0.281726,
    0.562187, 0.374382, 0.601573, 0.441793, 0.456243, 0.708999, 0.409216, 0.539200,
    0.621073, 0.578305, 0.277268, 0.658652, 0.507504, 0.786274, 0.699867, 0.515089,
])


@dataclass
class VecSetConfig:
    hidden_dim: int = 768
    image_size: int = 518
    learnable_embedding_dim: int = 768
    latent_dim: int = 64
    ngtformer: NGTFormerConfig = NGTFormerConfig(
        num_layers=12,
        num_heads=12,
        checkpoint_every=1,
        use_special_init=True,
        use_depth_init=True,
        use_qk_norm=True,
        auto_query_mode='lift-sparse',
        use_rope=True,
        query_type='vecset',
    )@DF

    def init(self, device: torch.device) -> VecSetModel:
        return VecSetModel(self).to(device)

@dataclass
class VecSetMetrics(BaseMetrics):
    attr_mse: Optional[Tensor] = Float[...]
    ot_cost: Optional[Tensor] = Float[...]

@dataclass
class VecSetFullMetrics(BaseMetrics):
    vecset: VecSetMetrics = VecSetMetrics[...]
    geometry: GeometryMetrics = GeometryMetrics[...]


@dataclass
class VecSetGeometryAttention(TensorDataclass):

    """Cross-view attention from the geometry tokenizer (odd layers only)."""

    num_views: int = Size.Dynamic
    patch_height: int = Size.Dynamic
    patch_width: int = Size.Dynamic

    cross_view: Tensor = Float[
        ..., num_views, patch_height, patch_width, num_views, patch_height, patch_width
    ]


class VecSetModel(Module):

    def __init__(self, config: VecSetConfig) -> None:
        super().__init__()
        self.config = config
        self.ngtformer = config.ngtformer.init(
            hidden_dim=self.config.hidden_dim,
            in_channels=config.learnable_embedding_dim,
            out_channels=config.latent_dim,
        )
        self.bias = nn.Parameter(VECSET_BIAS.clone(), requires_grad=False)
        self.mean = nn.Parameter(VECSET_MEAN.clone(), requires_grad=False)

    @staticmethod
    def _compute_sparse_attention(
        q: Tensor,
        k: Tensor,
        *,
        head_reduce: Literal['max', 'mean', 'std'] = 'max',
    ) -> Tensor:
        """
        Compute attention from packed sparse Q/K tensors (mirrors slat.py).

        Args:
            q: [T_q, H, D] packed query tensor.
            k: [T_kv, H, D] packed key tensor.
            head_reduce: Head reduction method.

        Returns:
            Attention matrix [T_q, T_kv] after head reduction.
        """
        scale = q.shape[-1] ** -0.5
        attn = torch.bmm(
            q.transpose(0, 1) * scale,
            k.transpose(0, 1).transpose(-1, -2),
        )
        attn = torch.cat([
            chunk.softmax(dim=-1)
            for chunk in attn.chunk(max(1, (attn.shape[1] + 4095) // 4096), dim=1)
        ], dim=1)
        if head_reduce == 'max':
            return attn.amax(0)
        elif head_reduce == 'mean':
            return attn.float().mean(0)
        elif head_reduce == 'std':
            return attn.float().std(0)
        else:
            raise ValueError(head_reduce)

    @classmethod
    def _reduce_sparse_attns(
        cls,
        results: Dict[str, Tuple[Tensor, Tensor]],
        *,
        head_reduce: Literal['max', 'mean', 'std'] = 'max',
        layer_reduce: Literal['max', 'mean', 'std', 'none'] = 'max',
        quantize: bool = False,
    ) -> Tensor:
        """Stack + layer-reduce per-layer sparse (Q, K) hooks → [B=1, (N_layer), L, L] on CPU."""
        per_layer = []
        for q, k in results.values():
            a = cls._compute_sparse_attention(q, k, head_reduce=head_reduce)  # [L, L] float
            if quantize:
                a = (a * 255).clamp(0, 255).byte()
            per_layer.append(a)
        attns = torch.stack(per_layer, dim=0).unsqueeze(0)  # [B=1, N_layer, L, L]
        if layer_reduce == 'max':
            attns = attns.amax(1)
        elif layer_reduce == 'mean':
            attns = attns.float().mean(1).type(attns.dtype)
        elif layer_reduce == 'std':
            attns = attns.float().std(1).type(attns.dtype)
        elif layer_reduce != 'none':
            raise ValueError(layer_reduce)
        return attns.cpu()

    @torch.no_grad()
    def get_geometry_attention(
        self,
        input_views: PosedViews,
        *,
        head_reduce: Literal['max', 'mean', 'std'] = 'max',
        layer_reduce: Literal['max', 'mean', 'std', 'none'] = 'max',
        quantize: bool = False,
    ) -> VecSetGeometryAttention:
        """
        Get 2d↔2d attention over visual tokens.

        - With `ngtformer.config.ablation is None` (default, pretrained tokenizer):
          records the geometry tokenizer's decoder odd (global) layers.
        - With `ablation != None` (e.g. 'from-scratch'): the geo tokenizer is a
          plain patch embed with no decoder. We record the aggregator's context
          self-attention (`self_layers.*.attn.attn_hook`) instead — the analogous
          2d↔2d signal in that configuration.

        Returns VecSetGeometryAttention.cross_view of shape
        [..., V, VH, VW, V, VH, VW] (query patch on the left triplet).
        """
        Vi = input_views.num_views
        PS = self.ngtformer.config.geometry_backbone.patch_size
        VH = self.config.image_size // PS
        VW = VH

        if self.ngtformer.config.ablation is None:
            tok = self.ngtformer.geometry_backbone
            with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                with AttentionHook.record(tok.multiview_transformer) as results:
                    with self.ngtformer.cache():
                        self.ngtformer.compute_mvcache(voxel_resolution=0, views=input_views)

            odd_results = {}
            for key, value in results.items():
                m = re.search(r'blocks\.(\d+)\.', key)
                if m and int(m.group(1)) % 2 == 1:
                    odd_results[key] = value

            attns = AttentionHook.postprocess(
                odd_results,
                head_reduce=head_reduce,
                layer_reduce=layer_reduce,
                quantize=quantize,
            )  # [B, (N_layer), L, L] where L = Vi*Ni
        else:
            # Ablation: record aggregator's context self-attention. Vecset's
            # forward(query=None) runs the aggregator directly via learnable_queries.
            with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                with self.ngtformer.cache():
                    with AttentionHook.record(self.ngtformer.aggregator) as results:
                        self.ngtformer(query=None, voxel_resolution=0, views=input_views)
            self_results = {
                k: v for k, v in results.items()
                if 'self_layers' in k and '.attn.attn_hook' in k
            }
            attns = self._reduce_sparse_attns(
                self_results,
                head_reduce=head_reduce,
                layer_reduce=layer_reduce,
                quantize=quantize,
            )  # [B=1, (N_layer), L, L]

        attns = rearrange(
            attns,
            '... (v1 h1 w1) (v2 h2 w2) -> ... v1 h1 w1 v2 h2 w2',
            v1=Vi, h1=VH, w1=VW,
            v2=Vi, h2=VH, w2=VW,
        )
        return VecSetGeometryAttention(cross_view=attns)

    def reconstruct(self, input_views: PosedViews, *, scale: float = 0.5 / 0.9) -> VecSet:
        B = input_views.shape[0]
        with self.ngtformer.cache():
            features = self.ngtformer(query=None, voxel_resolution=0, views=input_views)
        features = features.replace(features.feats * self.mean + self.bias)

        feats = features.feats.reshape(B, -1, self.config.latent_dim)  # [B, 4096, 64]
        if not isinstance(scale, Tensor):
            scale = torch.full((B,), scale, device=self.device)
        return VecSet(features=feats, scale=scale)

    if TYPE_CHECKING:
        def __call__(self, input_views: PosedViews, *, scale: float = 0.5 / 0.9) -> VecSet:
            ...
    else:
        def forward(self, input_views: PosedViews, *, scale: float = 0.5 / 0.9) -> VecSet:
            return self.reconstruct(input_views, scale=scale)


