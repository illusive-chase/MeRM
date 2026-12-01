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


class GeometryQueryCache(NamedTuple):
    plucker: Float32[Tensor, "B V C H W"]
    posed_tokens: Float32[Tensor, "B L D"]
    visual_tokens: Float32[Tensor, "B L D"]
    spatial_tokens: sp.SparseTensor
    masks: Optional[Boolean[Tensor, "B L 1"]]
    ray_codes: Optional[Tensor] = None
    ray_valid: Optional[Tensor] = None


from .transformer import SparseTransformerConfig
from .queries import GeometryQueryBuilder

@dataclass
class NGTFormerConfig(SparseTransformerConfig):

    ray_tokenizer: BasicTokenizerConfig = BasicTokenizerConfig(14, use_bias=True)@DF
    geometry_backbone: GeometryEncoderConfig = GeometryEncoderConfig(
        ckpt=None,
        frozen=True,
        recipe='std-header',
    )@DF
    ablation: Optional[Literal['dinov2', 'from-scratch']] = None
    query_type: Literal['voxel', 'vecset'] = 'voxel'
    num_learnable_queries: int = 4096
    auto_query_mode: Literal['lift', 'dense', 'lift-sparse'] = 'lift-sparse'
    num_flag_layers: int = 6
    sparse_cross_attn_filter: bool = False
    sparse_cross_attn_aggregator: bool = False
    sparse_cross_attn_mode: Literal['gather', 'mask', 'block'] = 'gather'
    sparse_cross_attn_block_size: int = 2

    def init(self, *, hidden_dim: int, in_channels: int, out_channels: int) -> NGTFormer:
        return NGTFormer(self, hidden_dim=hidden_dim, in_channels=in_channels, out_channels=out_channels)

class NGTFormer(GeometryQueryBuilder, nn.Module):
    def __init__(self, config: NGTFormerConfig, *, hidden_dim: int, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.config = config
        self.hidden_dim = hidden_dim
        self.in_channels = in_channels
        self.out_channels = out_channels
        H = config.geometry_backbone.hidden_dim
        if config.ablation is not None:
            if config.ablation == 'dinov2':
                self.geometry_backbone: DINOv2Tokenizer = DINOv2TokenizerConfig(
                    frozen=config.geometry_backbone.frozen,
                    posed=True,
                ).init_tokenizer()
            elif config.ablation == 'from-scratch':
                self.geometry_backbone: UnaryModuleType = BasicTokenizerConfig(
                    patch_size=config.geometry_backbone.patch_size,
                    use_bias=True,
                ).init_tokenizer(
                    hidden_dim=config.geometry_backbone.hidden_dim,
                    image_channels=9,
                    init_std=0.05,
                )
            else:
                raise ValueError(f'Unknown ablation {config.ablation}')
        else:
            self.geometry_backbone: GeometryEncoder = config.geometry_backbone.init_tokenizer()
        HH = H + hidden_dim
        self.aggregator = SparseTransformerConfig(
            num_layers=config.num_layers,
            num_heads=HH // 64,
            checkpoint_every=config.checkpoint_every,
            use_special_init=config.use_special_init,
            use_depth_init=config.use_depth_init,
            use_qk_norm=config.use_qk_norm,
            attention_mode=config.attention_mode,
            window_size=config.window_size,
        ).init_transformer(hidden_dim=HH)
        if config.query_type == 'voxel':
            if config.auto_query_mode == 'dense':
                if config.ablation is None:
                    del self.geometry_backbone.detokenizer
                    del self.geometry_backbone.ln2
                    del self.geometry_backbone.header
            else:
                assert config.ablation is None
            self.filter = SparseTransformerConfig(
                num_layers=config.num_flag_layers,
                num_heads=config.num_heads,
                checkpoint_every=config.checkpoint_every,
                use_special_init=config.use_special_init,
                use_depth_init=config.use_depth_init,
                use_qk_norm=config.use_qk_norm,
                attention_mode=config.attention_mode,
                window_size=config.window_size,
            ).init_transformer(hidden_dim=hidden_dim)
            self.ln_filter_in: UnaryModuleType = nn.LayerNorm(hidden_dim, bias=False)
            self.proj_filter_in = sp.SparseLinear(in_channels, hidden_dim, bias=False)
            self.ln_filter_out: UnaryModuleType = nn.LayerNorm(hidden_dim, bias=False)
            self.ln_filter_cond: UnaryModuleType = nn.LayerNorm(H, bias=False)
            self.proj_filter_out = sp.SparseLinear(hidden_dim, 1, bias=False)
            if config.ablation is None:
                self.proj_filter_cond = zero_module(nn.Linear(2 * H, hidden_dim, bias=False))
        else:
            self.learnable_queries = nn.Parameter(torch.randn(config.num_learnable_queries, in_channels) * 0.02)

        self.ln_in: UnaryModuleType = nn.LayerNorm(HH, bias=False)
        self.ln_out: UnaryModuleType = nn.LayerNorm(HH, bias=False)
        self.ln_cond: UnaryModuleType = nn.LayerNorm(HH, bias=False)
        self.proj_in = sp.SparseLinear(in_channels, HH, bias=False)
        self.proj_out = sp.SparseLinear(HH, out_channels, bias=False)
        self.ray_tokenizer = config.ray_tokenizer.init_tokenizer(
            hidden_dim=hidden_dim,
            image_channels=9,
        )
        self._cache: Optional[GeometryQueryCache] = None





    def forward(self, query: Optional[sp.SparseTensor], *, voxel_resolution: int, views: PosedViews) -> sp.SparseTensor:
        mv_cache = self.compute_mvcache(voxel_resolution=voxel_resolution, views=views)
        if query is None and self.config.query_type == 'voxel':
            cond_tokens = self.ln_filter_cond(mv_cache.visual_tokens) # [B, Vi*Ni, D]
            if self.config.ablation is None:
                cond_tokens = (
                    cond_tokens +
                    self.proj_filter_cond(torch.cat((mv_cache.posed_tokens, cond_tokens), dim=-1))
                ) # [B, Vi*Ni, D]
            cond = self.pack_cond(cond_tokens, masks=mv_cache.masks)
            input_tokens = self.embed(mv_cache.spatial_tokens, resolution=voxel_resolution)
            input_tokens = input_tokens.replace(self.ln_filter_in(self.proj_filter_in(input_tokens).feats))
            input_tokens = input_tokens.to(mv_cache.visual_tokens.dtype)
            filter_attn_map = None
            if self.config.sparse_cross_attn_filter and mv_cache.ray_codes is not None:
                mode = self.config.sparse_cross_attn_mode
                if mode == 'mask':
                    _build_fn = build_sparse_cross_attn_mask
                elif mode == 'block':
                    _build_fn = lambda *a, **kw: build_sparse_cross_attn_block_map(  # noqa: E731
                        *a, **kw, block_size=self.config.sparse_cross_attn_block_size,
                    )
                else:
                    _build_fn = build_sparse_cross_attn_map
                filter_attn_map = _build_fn(
                    mv_cache.ray_codes, mv_cache.ray_valid,
                    input_tokens, cond.layout, masks=mv_cache.masks,
                )
            target_tokens = self.filter(input_tokens, cond=cond, cross_attn_map=filter_attn_map) # [Nt, D]
            return self.proj_filter_out(target_tokens.replace(self.ln_filter_out(target_tokens.feats))) # [Nt, C]
        posed_tokens = self.ray_tokenizer(mv_cache.plucker).flatten(1, 2) # [B, Vi*Ni, D]
        cond_tokens = self.ln_cond(torch.cat((posed_tokens, mv_cache.visual_tokens), dim=-1)) # [B, Vi*Ni, D]
        cond = self.pack_cond(cond_tokens, masks=mv_cache.masks)
        if self.config.query_type == 'voxel':
            input_tokens = self.embed(query, resolution=voxel_resolution)
        else:
            assert query is None
            input_tokens = mv_cache.spatial_tokens
        input_tokens = input_tokens.replace(self.ln_in(self.proj_in(input_tokens).feats))
        input_tokens = input_tokens.to(mv_cache.visual_tokens.dtype)
        agg_attn_map = None
        if self.config.sparse_cross_attn_aggregator and mv_cache.ray_codes is not None:
            mode = self.config.sparse_cross_attn_mode
            if mode == 'mask':
                _build_fn = build_sparse_cross_attn_mask
            elif mode == 'block':
                _build_fn = lambda *a, **kw: build_sparse_cross_attn_block_map(  # noqa: E731
                    *a, **kw, block_size=self.config.sparse_cross_attn_block_size,
                )
            else:
                _build_fn = build_sparse_cross_attn_map
            agg_attn_map = _build_fn(
                mv_cache.ray_codes, mv_cache.ray_valid,
                input_tokens, cond.layout, masks=mv_cache.masks,
            )
        target_tokens = self.aggregator(input_tokens, cond=cond, cross_attn_map=agg_attn_map) # [Nt, D]
        return self.proj_out(target_tokens.replace(self.ln_out(target_tokens.feats))) # [Nt, C]

    if TYPE_CHECKING:
        def __call__(self, query: sp.SparseTensor, *, voxel_resolution: int, views: PosedViews) -> sp.SparseTensor:
            ...

