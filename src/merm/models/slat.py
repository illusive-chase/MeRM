from __future__ import annotations

import gc
from merm.utils.lazy import LazyModule
o_voxel = LazyModule('o_voxel')
import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Dict, Literal, Optional, Tuple, Type, TypeVar

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import Tensor, nn

from merm.representations import BaseMetrics, GeometryMetrics, MultiViewSLATs, PosedViews, RGBImages, SLATs
from merm.utils.dataclass import DF
from merm.nn import Module, sparse as sp
from merm.nn.geometry.ngtformer import NGTFormerConfig
from merm.nn.utils.hook import AttentionHook
from merm.utils.tensor_dataclass import Float, Size, TensorDataclass


@dataclass
class SLATBaseConfig:
    hidden_dim: int = 768
    image_size: int = 518

    def init(self, device: torch.device) -> SLATBaseModel:
        raise NotImplementedError

@dataclass
class SLATConfig(SLATBaseConfig):
    ngtformer: NGTFormerConfig = NGTFormerConfig(
        num_layers=12,
        num_heads=12,
        checkpoint_every=1,
        use_special_init=True,
        use_depth_init=True,
        use_qk_norm=True,
        auto_query_mode='lift-sparse',
        use_rope=True,
    )@DF
    positional_embedding_dim: int = 96

    def init(self, device: torch.device) -> SLATModel:
        return SLATModel(self).to(device)

@dataclass
class SLATMetrics(BaseMetrics):
    attr_mse: Optional[Tensor] = Float[...]
    flag_acc: Optional[Tensor] = Float[...]
    flag_rec: Optional[Tensor] = Float[...]

@dataclass
class SLATFullMetrics(BaseMetrics):
    slat: SLATMetrics = SLATMetrics[...]
    geometry: GeometryMetrics = GeometryMetrics[...]

@dataclass
class SLATInfo:
    flag_bce: Tensor
    flag_acc: Tensor
    flag_rec: Tensor

@dataclass
class SLATGeometryAttention(TensorDataclass):

    """Cross-view attention from the geometry tokenizer (odd layers only)."""

    num_views: int = Size.Dynamic
    patch_height: int = Size.Dynamic
    patch_width: int = Size.Dynamic

    cross_view: Tensor = Float[
        ..., num_views, patch_height, patch_width, num_views, patch_height, patch_width
    ]


@dataclass
class SLATSparseAttention:

    """
    Attention from one NGTFormer sparse transformer stage.

    Not a TensorDataclass because voxel count varies per scene.
    """

    cross_attention: Tensor
    """Voxel-to-image cross-attention. Shape: [N_layer, T_q, Vi, VH, VW] or [T_q, Vi, VH, VW] after layer_reduce."""

    voxel_coords: Tensor
    """Voxel coordinates for the cross-attention queries. Shape: [T_q, 4] (batch, x, y, z)."""

    context_self_attention: Tensor
    """Image token self-attention. Shape: [N_layer, L, L] or [L, L] after layer_reduce, where L = Vi*Ni."""

    num_input_views: int
    """Number of input views."""

    patch_height: int
    """Patch grid height per view."""

    patch_width: int
    """Patch grid width per view."""

    num_cross_layers: int
    """Number of cross-attention layers."""

    num_self_layers: int
    """Number of context self-attention layers."""



class SLATBaseModel(Module):

    def reconstruct(self, input_views: PosedViews, *, ref_slats: SLATs) -> Tuple[SLATs, SLATInfo]:
        raise NotImplementedError

    if TYPE_CHECKING:
        def __call__(self, input_views: PosedViews, *, ref_slats: SLATs) -> Tuple[SLATs, SLATInfo]:
            ...
    else:
        def forward(self, input_views: PosedViews, *, ref_slats: SLATs) -> Tuple[SLATs, SLATInfo]:
            return self.reconstruct(input_views, ref_slats=ref_slats)

class SLATModel(SLATBaseModel):

    def __init__(self, config: SLATConfig) -> None:
        super().__init__()
        self.config = config
        self.ngtformer = config.ngtformer.init(
            hidden_dim=self.config.hidden_dim,
            in_channels=config.positional_embedding_dim,
            out_channels=32,
        )
        self.bias = nn.Parameter(
            torch.tensor([
                0.781296, 0.018091, -0.495192, -0.558457, 1.060530, 0.093252, 1.518149, -0.933218,
                -0.732996, 2.604095, -0.118341, -2.143904, 0.495076, -2.179512, -2.130751, -0.996944,
                0.261421, -2.217463, 1.260067, -0.150213, 3.790713, 1.481266, -1.046058, -1.523667,
                -0.059621, 2.220780, 1.621212, 0.877230, 0.567247, -3.175944, -3.186688, 1.578665
            ]),
            requires_grad=False,
        )
        self.mean = nn.Parameter(
            torch.tensor([
                5.972266, 4.706852, 5.445010, 5.209927, 5.320220, 4.547237, 5.020802, 5.444004,
                5.226681, 5.683095, 4.831436, 5.286469, 5.652043, 5.367606, 5.525084, 4.730578,
                4.805265, 5.124013, 5.530808, 5.619001, 5.103930, 5.417670, 5.269677, 5.547194,
                5.634698, 5.235274, 6.110351, 5.511298, 6.237273, 4.879207, 5.347008, 5.405691
            ]),
            requires_grad=False,
        )

    def z_order(self, x: sp.SparseTensor) -> sp.SparseTensor:
        feat_lst = []
        coord_lst = []
        for feats, coords in zip(*x.to_tensor_list()):
            mapping = o_voxel.serialize.encode_seq(coords[..., 1:]).argsort()
            feat_lst.append(feats[mapping, ...])
            coord_lst.append(coords[mapping, ...])
        return sp.SparseTensor.from_tensor_list(feat_lst, coord_lst)

    @staticmethod
    def _compute_sparse_attention(
        q: Tensor,
        k: Tensor,
        *,
        head_reduce: Literal['max', 'mean', 'std'] = 'max',
    ) -> Tensor:
        """
        Compute attention from packed sparse Q/K tensors.

        Args:
            q: [T_q, H, D] packed query tensor.
            k: [T_kv, H, D] packed key tensor.
            head_reduce: Head reduction method.

        Returns:
            Attention matrix [T_q, T_kv] after head reduction.
        """
        scale = q.shape[-1] ** -0.5
        # [H, T_q, D] @ [H, D, T_kv] -> [H, T_q, T_kv]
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

    @torch.no_grad()
    def get_geometry_attention(
        self,
        input_views: PosedViews,
        *,
        head_reduce: Literal['max', 'mean', 'std'] = 'max',
        layer_reduce: Literal['max', 'mean', 'std', 'none'] = 'max',
        quantize: bool = False,
    ) -> SLATGeometryAttention:
        """
        Get 2d↔2d attention over visual tokens.

        - With `ngtformer.config.ablation is None` (default, pretrained tokenizer):
          records the geometry tokenizer's decoder odd (global) layers — true
          cross-view attention from the pretrained geo backbone.
        - With `ablation != None` (e.g. 'from-scratch'): the geo tokenizer is just
          a patch embed and has no decoder. We instead record the aggregator's
          context self-attention (`self_layers.*.attn.attn_hook`), which is the
          analogous 2d↔2d signal in that configuration.

        Args:
            input_views: Input multi-view images with poses.
            head_reduce: How to reduce across attention heads.
            layer_reduce: How to reduce across layers.
            quantize: Store post-softmax attention as uint8 (saves memory when
                layer_reduce='none').

        Returns:
            SLATGeometryAttention with cross_view shape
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
                        self.ngtformer.compute_mvcache(voxel_resolution=16, views=input_views)

            # Filter to odd-layer keys only (cross-view attention)
            odd_results = {}
            for key, value in results.items():
                m = re.search(r'blocks\.(\d+)\.', key)
                if m and int(m.group(1)) % 2 == 1:
                    odd_results[key] = value

            # Dense Q/K postprocessing.
            attns = AttentionHook.postprocess(
                odd_results,
                head_reduce=head_reduce,
                layer_reduce=layer_reduce,
                quantize=quantize,
            )  # [B, (N_layer), L, L] where L = Vi*Ni
        else:
            # Ablation: record aggregator's context self-attention. For SLAT
            # (query_type='voxel') we need filter→aggregator like get_sparse_attention.
            with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                with self.ngtformer.cache():
                    flags = self.ngtformer(query=None, voxel_resolution=16, views=input_views)
                    mask = (flags.feats > 0).squeeze(-1)
                    query = sp.SparseTensor(
                        feats=flags.coords[mask, :],
                        coords=flags.coords[mask, :],
                    )
                    with AttentionHook.record(self.ngtformer.aggregator) as results:
                        self.ngtformer(query=query, voxel_resolution=16, views=input_views)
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
        return SLATGeometryAttention(cross_view=attns)

    @classmethod
    def _reduce_sparse_attns(
        cls,
        results: Dict[str, Tuple[Tensor, Tensor]],
        *,
        head_reduce: Literal['max', 'mean', 'std'] = 'max',
        layer_reduce: Literal['max', 'mean', 'std', 'none'] = 'max',
        quantize: bool = False,
    ) -> Tensor:
        """
        Stack + layer-reduce a dict of sparse (Q, K) per-layer recordings into a
        [B=1, (N_layer), L, L] tensor on CPU, optionally quantized to uint8.

        Mirrors AttentionHook.postprocess but for the packed sparse Q/K shape
        ([T, H, D] instead of [B, T, H, D]).
        """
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
    def get_sparse_attention(
        self,
        input_views: PosedViews,
        *,
        ref_slats: Optional[SLATs] = None,
        stage: Literal['filter', 'aggregator'] = 'aggregator',
        head_reduce: Literal['max', 'mean', 'std'] = 'max',
        layer_reduce: Literal['max', 'mean', 'std', 'none'] = 'max',
    ) -> SLATSparseAttention:
        """
        Get sparse attention from an NGTFormer stage.

        Records cross-attention (voxel->image) and context self-attention
        (image->image) from the specified sparse transformer stage.

        Args:
            input_views: Input multi-view images with poses.
            ref_slats: Reference SLATs for aggregator query. If None, uses filter output.
            stage: Which sparse transformer stage to record ('filter' or 'aggregator').
            head_reduce: How to reduce across attention heads.
            layer_reduce: How to reduce across layers.

        Returns:
            SLATSparseAttention with cross-attention and context self-attention maps.
        """
        target_transformer = self.ngtformer.filter if stage == 'filter' else self.ngtformer.aggregator
        R = ref_slats.resolution.item() if ref_slats is not None else 16

        with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            with self.ngtformer.cache():
                if stage == 'filter':
                    with AttentionHook.record(target_transformer) as results:
                        flags = self.ngtformer(query=None, voxel_resolution=R, views=input_views)
                    voxel_coords = flags.coords
                else:
                    # Run filter first without recording
                    flags = self.ngtformer(query=None, voxel_resolution=R, views=input_views)
                    if ref_slats is not None:
                        query = ref_slats.as_sparse()
                    else:
                        mask = (flags.feats > 0).squeeze(-1)
                        query = sp.SparseTensor(
                            feats=flags.coords[mask, :],
                            coords=flags.coords[mask, :],
                        )
                    with AttentionHook.record(target_transformer) as results:
                        self.ngtformer(query=query, voxel_resolution=R, views=input_views)
                    voxel_coords = query.coords

        # Group results by attention type using path parsing:
        # - self_layers.{i}.attn.attn_hook -> context self-attention (image tokens)
        # - cross_layers.{i}.self_attn.attn_hook -> voxel self-attention (skip)
        # - cross_layers.{i}.cross_attn.attn_hook -> voxel cross-attention
        cross_attn_results: Dict[str, Tuple[Tensor, Tensor]] = {}
        context_self_results: Dict[str, Tuple[Tensor, Tensor]] = {}
        for key, value in results.items():
            if 'self_layers' in key and '.attn.attn_hook' in key:
                context_self_results[key] = value
            elif 'cross_layers' in key and '.cross_attn.attn_hook' in key:
                cross_attn_results[key] = value

        # Process cross-attention: Q=[T_q, H, D], K=[T_kv, H, D]
        cross_attn_layers = []
        for q, k in cross_attn_results.values():
            cross_attn_layers.append(self._compute_sparse_attention(q, k, head_reduce=head_reduce))

        # Process context self-attention: Q=[T_kv, H, D], K=[T_kv, H, D]
        context_self_layers = []
        for q, k in context_self_results.values():
            context_self_layers.append(self._compute_sparse_attention(q, k, head_reduce=head_reduce))

        # Stack layers
        cross_attn = torch.stack(cross_attn_layers, dim=0)  # [N_cross, T_q, T_kv]
        context_self = torch.stack(context_self_layers, dim=0)  # [N_self, L, L]

        # Reshape cross-attention: T_kv = Vi * VH * VW (when no mask tokens)
        Vi = input_views.num_views
        PS = self.ngtformer.config.geometry_backbone.patch_size
        VH = self.config.image_size // PS
        VW = VH
        expected_T_kv = Vi * VH * VW
        T_kv = cross_attn.shape[-1]
        if T_kv == expected_T_kv:
            cross_attn = cross_attn.view(*cross_attn.shape[:-1], Vi, VH, VW)

        # Layer reduction
        num_cross_layers = cross_attn.shape[0]
        num_self_layers = context_self.shape[0]
        if layer_reduce == 'max':
            cross_attn = cross_attn.amax(0)
            context_self = context_self.amax(0)
        elif layer_reduce == 'mean':
            cross_attn = cross_attn.float().mean(0)
            context_self = context_self.float().mean(0)
        elif layer_reduce == 'std':
            cross_attn = cross_attn.float().std(0)
            context_self = context_self.float().std(0)

        return SLATSparseAttention(
            cross_attention=cross_attn.cpu(),
            voxel_coords=voxel_coords.cpu(),
            context_self_attention=context_self.cpu(),
            num_input_views=Vi,
            patch_height=VH,
            patch_width=VW,
            num_cross_layers=num_cross_layers,
            num_self_layers=num_self_layers,
        )

    def reconstruct(self, input_views: PosedViews, *, ref_slats: Optional[SLATs]) -> Tuple[SLATs, SLATInfo]:
        R = ref_slats.resolution.item() if ref_slats is not None else 16
        with self.ngtformer.cache():
            flags = self.ngtformer(
                query=None,
                voxel_resolution=R,
                views=input_views,
            ) # [Nt, 1]
            if self.training:
                assert ref_slats is not None
                query = ref_slats.as_sparse()
            else:
                mask = (flags.feats > 0).squeeze(-1)
                query = sp.SparseTensor(
                    feats=flags.coords[mask, :],
                    coords=flags.coords[mask, :],
                    shape=None if mask.any() else (input_views.shape[0], flags.coords.shape[-1]),
                )
            features = self.ngtformer(query=query, voxel_resolution=R, views=input_views)
        features = features.replace(features.feats * self.mean + self.bias)
        pred_slats = SLATs.from_sparse(features, resolution=R)
        if ref_slats is None:
            B = input_views.shape[0]
            return pred_slats, SLATInfo(
                flag_bce=pred_slats.features.new_zeros(B),
                flag_acc=pred_slats.features.new_zeros(B),
                flag_rec=pred_slats.features.new_zeros(B),
            )
        flag_slats = SLATs.from_sparse(flags, resolution=R)
        gt_flags = flag_slats.compare_with(ref_slats) # [Nt]
        flag_bce = []
        flag_acc = []
        flag_rec = []
        for start, end in flag_slats.batch_indices.cpu().view(-1, 2):
            local_slice = slice(start.item(), end.item())
            pred_flag = flags.feats[local_slice].squeeze(-1)
            gt_flag = gt_flags[local_slice]
            flag_bce.append(F.binary_cross_entropy_with_logits(pred_flag, gt_flag.type(flags.feats.dtype)))
            with torch.no_grad():
                pred_flag = pred_flag > 0
                tp = (pred_flag & gt_flag).long().sum()
                flag_acc.append(tp / pred_flag.long().sum().clamp_min(1))
                flag_rec.append(tp / gt_flag.long().sum().clamp_min(1))
        info = SLATInfo(
            flag_bce=torch.stack(flag_bce),
            flag_acc=torch.stack(flag_acc),
            flag_rec=torch.stack(flag_rec),
        )
        return pred_slats, info
