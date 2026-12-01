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
from merm.utils.dataclass import DF
from merm.losses import GeometryLoss
from merm.nn import BasicTokenizerConfig, BasicTransformerConfig, Module, UnaryModuleType
from merm.nn.utils.hook import AttentionHook
from merm.nn.utils.init import init_weights
from merm.utils.tensor_dataclass import Float, Size, TensorDataclass


@dataclass
class GeometryBaseConfig:
    hidden_dim: int = 768
    image_size: int = 518
    input_tokenizer: BasicTokenizerConfig = BasicTokenizerConfig(14, use_bias=True)@DF

    def init(self, device: torch.device) -> GeometryModel:
        raise NotImplementedError


@dataclass
class GeometryConfig(GeometryBaseConfig):
    decoder: BasicTransformerConfig = BasicTransformerConfig(
        num_layers=24,
        num_heads=12,
        checkpoint_every=1,
        use_special_init=True,
        use_depth_init=True,
        use_qk_norm=True,
        special_init_factor=0.33,
    )@DF
    header: BasicTransformerConfig = BasicTransformerConfig(
        num_layers=4,
        num_heads=12,
        use_special_init=True,
        use_depth_init=True,
        use_qk_norm=True,
        special_init_factor=0.33,
    )@DF
    header_dim: int = 768
    alternated_attention: bool = True

    def init(self, device: torch.device) -> GeometryBackbone:
        return GeometryBackbone(self).to(device)


class GeometryModel(Module):

    def synthesize(self, input_views: PosedViews) -> GeometryImages:
        raise NotImplementedError

    if TYPE_CHECKING:
        def __call__(self, input_views: PosedViews) -> GeometryImages:
            ...
    else:

        def forward(self, input_views: PosedViews) -> GeometryImages:
            return self.synthesize(input_views)

@dataclass
class GeometryAttention(TensorDataclass):
    patch_size: int = Size.Dynamic
    num_views: int = Size.Dynamic
    attns: Tensor = Float[..., num_views, num_views, patch_size, patch_size, patch_size, patch_size]

class GeometryBackbone(GeometryModel):

    def __init__(self, config: GeometryConfig) -> None:
        super().__init__()
        self.config = config
        self.input_tokenizer = config.input_tokenizer.init_tokenizer(
            hidden_dim=config.hidden_dim,
            image_channels=9,
            init_std=0.05,
        )
        self.multiview_transformer = config.decoder.init_transformer(
            hidden_dim=config.hidden_dim,
            alternation_size=(
                (config.image_size // config.input_tokenizer.patch_size) ** 2
                if config.alternated_attention
                else None
            ),
        )
        decoder_out_dim = config.hidden_dim * 2 if config.alternated_attention else config.hidden_dim
        self.proj: UnaryModuleType = nn.Linear(decoder_out_dim, config.header_dim, bias=False)
        self.header = config.header.init_transformer(
            hidden_dim=config.header_dim,
            init_std=0.01,
        )
        self.detokenizer = config.input_tokenizer.init_detokenizer(
            hidden_dim=config.header_dim,
            image_size=config.image_size,
            image_channels=5,
            init_std=0.02,
            activation='none',
        )
        self.ln1: UnaryModuleType = nn.LayerNorm(config.hidden_dim, bias=False)
        self.ln2: UnaryModuleType = nn.LayerNorm(config.header_dim, bias=False)
        init_weights(self.proj, std=0.025)

    def synthesize(self, input_views: PosedViews) -> GeometryImages:
        inputs = input_views.ray_embed(method='plucker') # [B, Vi, C, H, W]
        input_tokens = self.input_tokenizer(inputs) # [B, Vi, Ni, D]
        V, N = input_tokens.shape[1:3]
        if self.config.alternated_attention:
            assert N == self.multiview_transformer.alternation_size
        result_tokens = self.multiview_transformer(self.ln1(input_tokens.flatten(1, 2))) # [B, Vi*Ni, D]
        result_tokens = rearrange(self.proj(result_tokens), 'b (v n) d -> (b v) n d', v=V, n=N) # [B*Vi, Ni, D]
        result_tokens = result_tokens + self.header(self.ln2(result_tokens)) # [B*Vi, Ni, D]
        result_tokens = self.detokenizer(result_tokens).float() # [B*Vi, 5, H, W]
        depths = result_tokens[..., :1, :, :] # [B*Vi, 1, H, W]
        normals = result_tokens[..., 1:4, :, :] # [B*Vi, 3, H, W]
        masks = result_tokens[..., 4:, :, :].sigmoid() # [B*Vi, 1, H, W]
        if self.training:
            depths = rearrange(depths, '(b v) c h w -> b v h w c', v=V).clamp(-2.3, 2.3).exp().expand(-1, -1, -1, -1, 3)
        else:
            depths = rearrange(depths, '(b v) c h w -> b v h w c', v=V).clamp(-2.3, 2.3).exp() # [B, Vi, H, W, 1]
            ray_dirs = input_views.cameras.ray_canonical(
                width=inputs.shape[-1],
                height=inputs.shape[-2],
            ) # [B, Vi, H, W, 3]
            depths = ray_dirs * depths # [B, Vi, H, W, 3]
        return GeometryImages(
            depths=depths,
            normals=safe_normalize(rearrange(normals, '(b v) c h w -> b v h w c', v=V)),
            masks=rearrange(masks, '(b v) c h w -> b v h w c', v=V),
        )

    @torch.no_grad()
    def get_attention_map(
        self,
        input_views: PosedViews,
        *,
        head_reduce: Literal['max', 'mean', 'std'] = 'max',
        layer_reduce: Literal['max', 'mean', 'std', 'none'] = 'max',
        quantize: bool = False,
    ) -> GeometryAttention:

        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            with AttentionHook.record(self.multiview_transformer) as results:
                self.synthesize(input_views) # [B]
        global_layers = {
            k: v
            for i, (k, v) in enumerate(results.items())
            if i % 2 != 0
        }
        attns = AttentionHook.postprocess(
            global_layers,
            head_reduce=head_reduce,
            layer_reduce=layer_reduce,
            quantize=quantize,
        )
        NP = self.config.image_size // self.config.input_tokenizer.patch_size
        V = input_views.num_views
        assert attns.shape[-1] == (NP * NP * V)
        return GeometryAttention(
            attns=rearrange(
                attns,
                '... (n1 vh1 vw1) (n2 vh2 vw2) -> ... n1 n2 vh1 vw1 vh2 vw2',
                n1=V, n2=V,
                vh1=NP, vh2=NP,
                vw1=NP, vw2=NP,
            )
        )
