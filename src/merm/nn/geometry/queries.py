from __future__ import annotations
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Iterator, List, Literal, NamedTuple, Optional, Tuple
import torch
from einops import rearrange, repeat
from jaxtyping import Bool as Boolean, Float32
from torch import Tensor, nn
from merm.representations import GeometryImages, PosedGeometryViews, PosedViews
from merm.representations.math import safe_normalize
from merm.utils.dataclass import DF
from merm.nn import UnaryModuleType, sparse as sp
from merm.nn.sparse.attention.sparse_cross_attn import build_sparse_cross_attn_block_map, build_sparse_cross_attn_map, build_sparse_cross_attn_mask, compute_ray_voxel_intersections
from ..sparse.transformer import SparseTransformerBlock, SparseTransformerCrossBlock
from merm.nn.tokenizers import BasicTokenizerConfig, DINOv2Tokenizer, DINOv2TokenizerConfig, GeometryEncoder, GeometryEncoderConfig
from merm.nn.utils.cast import zero_module
from merm.nn.utils.init import init_weights


class GeometryQueryBuilder:
    def compute_mvcache(self, *, voxel_resolution: int, views: PosedViews):
        if self._cache is not None and self._cache:
            return self._cache
        tok = self.geometry_backbone
        inputs = views.ray_embed('plucker') # [B, Vi, C, H, W]

        if self.config.ablation is not None:
            input_tokens = tok(inputs) # [B, Vi, Ni, D]
            posed_tokens = input_tokens.flatten(1, 2) # [B, Vi*Ni, D]
            visual_tokens = posed_tokens # [B, Vi*Ni, D]
            B, V, N = input_tokens.shape[:3]
        else:
            input_tokens = tok.input_tokenizer(inputs) # [B, Vi, Ni, D]
            B, V, N = input_tokens.shape[:3]
            assert N == tok.multiview_transformer.alternation_size
            posed_tokens = tok.ln1(input_tokens.flatten(1, 2)) # [B, Vi*Ni, D]
            visual_tokens = tok.proj(tok.multiview_transformer(posed_tokens)) # [B, Vi*Ni, D]

        mask_tokens = None
        if self.config.auto_query_mode in ['lift', 'lift-sparse'] and self.config.ablation is None:
            result_tokens = rearrange(visual_tokens, 'b (v n) d -> (b v) n d', v=V, n=N) # [B*Vi, Ni, D]
            final_tokens = result_tokens + tok.header(tok.ln2(result_tokens)) # [B*Vi, Ni, D]
            del input_tokens, result_tokens
            final_tokens = tok.detokenizer(final_tokens).float() # [B*Vi, 5, H, W]

            depths = final_tokens[..., :1, :, :] # [B*Vi, 1, H, W]
            normals = final_tokens[..., 1:4, :, :] # [B*Vi, 3, H, W]
            masks = final_tokens[..., 4:, :, :].sigmoid() # [B*Vi, 1, H, W]
            depths = rearrange(depths, '(b v) c h w -> b v h w c', v=V).clamp(-2.3, 2.3).exp() # [B, Vi, H, W, 1]
            ray_dirs = views.cameras.ray_canonical(
                width=inputs.shape[-1],
                height=inputs.shape[-2],
            ) # [B, Vi, H, W, 3]
            geometries = GeometryImages(
                depths=ray_dirs * depths,
                normals=safe_normalize(rearrange(normals, '(b v) c h w -> b v h w c', v=V)),
                masks=rearrange(masks, '(b v) c h w -> b v h w c', v=V),
            )
            if self.config.auto_query_mode == 'lift-sparse':
                mask_tokens = (
                    rearrange(
                        geometries.masks,
                        'b v (h p1) (w p2) c -> b (v h w) (p1 p2 c)',
                        p1=self.config.geometry_backbone.patch_size,
                        p2=self.config.geometry_backbone.patch_size,
                    ) > 0.05
                ).any(-1, keepdim=True) # [B, Vi*Ni, 1]
                if not mask_tokens.any(1).all():
                    print('[WARNING] Some batches have no valid mask tokens.')
                    mask_tokens = None
            del ray_dirs, depths, normals, masks, final_tokens
            if self.config.query_type == 'voxel':
                spatial_tokens = PosedGeometryViews.from_data(
                    posed_views=views,
                    geo_images=geometries,
                ).as_sparse(resolution=voxel_resolution)
                assert spatial_tokens is not None
            else:
                spatial_tokens = sp.SparseTensor.full(
                    aabb=[0, 0, 0, self.config.num_learnable_queries - 1, 0, 0],
                    dim=(B, self.in_channels),
                    value=0.0,
                    device=visual_tokens.device,
                )
                spatial_tokens = spatial_tokens.replace(repeat(self.learnable_queries, 'n d -> (b n) d', b=B))
        elif self.config.auto_query_mode in ['lift', 'lift-sparse'] and self.config.ablation is not None:
            assert self.config.query_type == 'vecset'
            assert self.config.auto_query_mode == 'lift'
            spatial_tokens = sp.SparseTensor.full(
                aabb=[0, 0, 0, self.config.num_learnable_queries - 1, 0, 0],
                dim=(B, self.in_channels),
                value=0.0,
                device=visual_tokens.device,
            )
            spatial_tokens = spatial_tokens.replace(repeat(self.learnable_queries, 'n d -> (b n) d', b=B))
        elif self.config.auto_query_mode == 'dense':
            assert self.config.query_type == 'voxel'
            spatial_tokens = sp.SparseTensor.full(
                aabb=[0, 0, 0, voxel_resolution - 1, voxel_resolution - 1, voxel_resolution - 1],
                dim=(B, 1),
                value=0.0,
                device=visual_tokens.device,
            )
        else:
            raise ValueError(f'Unknown auto_query_mode: {self.config.auto_query_mode}')
        ray_codes = None
        ray_valid = None
        if self.config.sparse_cross_attn_filter or self.config.sparse_cross_attn_aggregator:
            ray_codes, ray_valid = compute_ray_voxel_intersections(
                views.cameras,
                image_height=inputs.shape[-2],
                image_width=inputs.shape[-1],
                patch_size=self.config.geometry_backbone.patch_size,
                voxel_resolution=voxel_resolution,
            )
        from .ngtformer import GeometryQueryCache
        results = GeometryQueryCache(
            plucker=inputs,
            masks=mask_tokens,
            posed_tokens=posed_tokens,
            visual_tokens=visual_tokens,
            spatial_tokens=spatial_tokens,
            ray_codes=ray_codes,
            ray_valid=ray_valid,
        )
        if self._cache is not None:
            self._cache = results
        return results


    @contextmanager
    def cache(self) -> Iterator[None]:
        try:
            self._cache = ()
            yield
        finally:
            del self._cache
            self._cache = None


    def embed(
        self,
        x: sp.SparseTensor,
        *,
        resolution: int,
        min_log_freq: float = 0.0,
        max_log_freq: float = 8.0,
    ) -> sp.SparseTensor:
        dim = self.in_channels
        local_dim = (dim + 5) // 6
        freqs = torch.linspace(min_log_freq, max_log_freq, local_dim, device=x.device).exp() # [LD]
        XYZs = (x.coords[..., 1:] + 0.5) / resolution * 2 - 1 # [N, 3]
        emb = XYZs[..., None] * freqs[None, None, :] # [N, 3, LD]
        emb = emb.flatten(-2, -1) # [N, 3*LD]
        return x.replace(torch.cat((emb.sin(), emb.cos()), dim=-1)[..., :dim]) # [N, D]


    @staticmethod
    def pack_cond(
        cond_tokens: Float32[Tensor, "B L D"],
        *,
        masks: Optional[Boolean[Tensor, "B L 1"]] = None,
    ) -> sp.VarLenTensor:
        B, N = cond_tokens.shape[:2]
        if masks is None:
            layout = [slice(i * N, (i + 1) * N) for i in range(B)]
            return sp.VarLenTensor(cond_tokens.flatten(0, 1), layout)
        results = []
        layout = []
        cnt = 0
        for i in range(B):
            results.append(cond_tokens[i, masks[i].squeeze(-1), :])
            inc = results[-1].shape[0]
            layout.append(slice(cnt, cnt + inc))
            cnt += inc
        return sp.VarLenTensor(torch.cat(results, dim=0), layout)
