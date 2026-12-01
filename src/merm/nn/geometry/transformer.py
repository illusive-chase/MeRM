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


@dataclass
class SparseTransformerConfig:

    num_layers: int
    num_heads: int
    checkpoint_every: Optional[int] = None
    use_special_init: bool = False
    use_depth_init: bool = False
    use_qk_norm: bool = False
    use_rope: bool = False
    attention_mode: Literal['full', 'windowed', 'double_windowed'] = 'full'
    window_size: int = 3

    def init_transformer(
        self,
        *,
        hidden_dim: int,
    ) -> SparseTransformer:
        if self.num_layers <= 0:
            raise ValueError(f'num_layers must be positive, got {self.num_layers}')
        blocks = [
            (
                SparseTransformerCrossBlock(
                    channels=hidden_dim,
                    ctx_channels=hidden_dim,
                    num_heads=self.num_heads,
                    attn_mode=self.attention_mode,
                    window_size=self.window_size,
                    use_checkpoint=self.checkpoint_every is not None,
                    use_rope=self.use_rope,
                    qk_rms_norm=self.use_qk_norm,
                    qk_rms_norm_cross=self.use_qk_norm,
                    qkv_bias=False,
                ),
                SparseTransformerBlock(
                    channels=hidden_dim,
                    num_heads=self.num_heads,
                    attn_mode='full',
                    use_checkpoint=self.checkpoint_every is not None,
                    use_rope=False,
                    qk_rms_norm=self.use_qk_norm,
                    qkv_bias=False,
                ),
            )
            for _ in range(self.num_layers)
        ]
        if self.use_special_init:
            for idx, (block1, block2) in enumerate(blocks):
                if self.use_depth_init:
                    weight_init_std = 0.02 / (2 * (idx + 1)) ** 0.5
                else:
                    weight_init_std = 0.02 / (2 * self.num_layers) ** 0.5

                block1.apply(lambda module: init_weights(module, weight_init_std))
                block2.apply(lambda module: init_weights(module, weight_init_std))
        else:
            for block1, block2 in blocks:
                block1.apply(init_weights)
                block2.apply(init_weights)

        for block1, block2 in blocks:
            _scaled_init = lambda module: init_weights(module, std=1.0 / (5 * len(blocks) * hidden_dim) ** 0.5)
            block1.self_attn.to_out.apply(_scaled_init)
            block1.cross_attn.to_out.apply(_scaled_init)
            block1.mlp.mlp[2].apply(_scaled_init)
            block2.attn.to_out.apply(_scaled_init)
            block2.mlp.mlp[2].apply(_scaled_init)
        return SparseTransformer(blocks)


class SparseTransformer(nn.Module):

    def __init__(self, blocks: List[Tuple[SparseTransformerCrossBlock, SparseTransformerBlock]]) -> None:
        super().__init__()
        self.cross_layers: List[SparseTransformerCrossBlock] = nn.ModuleList([cross_layer for cross_layer, _ in blocks])
        self.self_layers: List[SparseTransformerBlock] = nn.ModuleList([self_layer for _, self_layer in blocks])

    def forward(self, x: sp.SparseTensor, *, cond: Tensor, cross_attn_map=None) -> sp.SparseTensor:
        for cross_layer, self_layer in zip(self.cross_layers, self.self_layers):
            cond = self_layer(cond)
            x = cross_layer(x, context=cond, cross_attn_map=cross_attn_map)
        return x
