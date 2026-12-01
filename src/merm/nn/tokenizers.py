from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Literal, Union

import torch
import xformers.ops as xops
from einops import rearrange
from einops.layers.torch import Rearrange
from jaxtyping import Float32
from torch import Tensor, nn

from merm.utils.distributed import iter_ranks
from merm.utils.download import download_from_torch_hub

from merm.nn.transformer import BasicTransformerConfig, RMSNorm
from merm.nn.utils.cast import zero_module
from merm.nn.utils.init import init_weights
from merm.nn.utils.typing import UnaryModuleType


class DynamicRearrange(nn.Module):
    def __init__(self, pattern: str, **axes_lengths: Union[int, Callable[[torch.Size], int]]) -> None:
        super().__init__()
        self.pattern = pattern
        self.axes_lengths = axes_lengths

    def forward(self, x: Tensor) -> Tensor:
        axes_lengths = {
            k: v(x.shape) if callable(v) else v
            for k, v in self.axes_lengths.items()
        }
        return rearrange(x, self.pattern, **axes_lengths)

class Bias(nn.Module):
    def __init__(self, bias: float) -> None:
        super().__init__()
        self.bias = bias

    def forward(self, x: Tensor) -> Tensor:
        return x + self.bias

@dataclass
class BasicTokenizerConfig:

    patch_size: int
    use_bias: bool = False

    def init_tokenizer(self, *, hidden_dim: int, image_channels: int, init_std: float = 0.02) -> UnaryModuleType:
        module = nn.Sequential(
            Rearrange(
                "... c (hh ph) (ww pw) -> ... (hh ww) (ph pw c)",
                ph=self.patch_size,
                pw=self.patch_size,
            ),
            nn.Linear(
                image_channels * (self.patch_size ** 2),
                hidden_dim,
                bias=self.use_bias,
            ),
        )
        module.apply(lambda m: init_weights(m, init_std))
        return module

    def init_detokenizer(
        self,
        *,
        hidden_dim: int,
        image_size: int,
        image_channels: int,
        init_std: float = 0.02,
        activation: Literal['sigmoid', 'tanh', 'none'] = 'sigmoid',
    ) -> UnaryModuleType:
        module = nn.Sequential(
            nn.LayerNorm(hidden_dim, bias=self.use_bias),
            nn.Linear(
                hidden_dim,
                self.patch_size ** 2 * image_channels,
                bias=False,
            ),
            {
                'sigmoid': nn.Sigmoid,
                'tanh': nn.Tanh,
                'none': nn.Identity,
            }[activation](),
            Rearrange(
                "... (h w) (p1 p2 c) -> ... c (h p1) (w p2)",
                h=image_size // self.patch_size,
                w=image_size // self.patch_size,
                p1=self.patch_size,
                p2=self.patch_size,
                c=image_channels,
            ),
        )
        module.apply(lambda m: init_weights(m, init_std))
        return module

@dataclass
class GeometryEncoderConfig:

    ckpt: Path | None = None
    frozen: bool = False
    recipe: Literal['std', 'std-header', 'mini', 'mini-header'] = 'std-header'
    ablated_layers: int = 12

    @property
    def patch_size(self) -> int:
        return 14

    @property
    def hidden_dim(self) -> int:
        return 768

    @property
    def image_channels(self) -> int:
        return 9

    def init_tokenizer(self) -> UnaryModuleType:
        if self.recipe in ('std', 'std-header'):
            return self.init_std()
        if self.recipe in ('mini', 'mini-header'):
            return self.init_mini()
        raise ValueError(f'Unknown recipe {self.recipe}')

    def init_std(self) -> UnaryModuleType:
        tokenizer = GeometryEncoder(use_header=(self.recipe == 'std-header'), num_layers=24)
        if self.ckpt is not None:
            from safetensors.torch import load_file
            tokenizer.load_state_dict(load_file(str(self.ckpt)), strict=True)
        if self.frozen:
            tokenizer.requires_grad_(False)
        if not tokenizer.use_header:
            del tokenizer.header
            del tokenizer.ln2
        return tokenizer

    def init_mini(self) -> UnaryModuleType:
        tokenizer = GeometryEncoder(
            use_header=(self.recipe == 'mini-header'),
            num_layers=self.ablated_layers,
            image_size=336,
        )
        if self.ckpt is not None:
            from safetensors.torch import load_file
            tokenizer.load_state_dict(load_file(str(self.ckpt)), strict=True)
        if self.frozen:
            tokenizer.requires_grad_(False)
        if not tokenizer.use_header:
            del tokenizer.header
            del tokenizer.ln2
        return tokenizer

class GeometryEncoder(nn.Module):
    def __init__(self, use_header: bool = False, num_layers: int = 24, image_size: int = 518) -> None:
        super().__init__()
        self.use_header = use_header
        hidden_dim = 768
        header_dim = 768
        patch_size = 14
        self.input_tokenizer = BasicTokenizerConfig(patch_size, use_bias=True).init_tokenizer(
            hidden_dim=hidden_dim,
            image_channels=9,
            init_std=0.05,
        )
        self.multiview_transformer = BasicTransformerConfig(
            num_layers=num_layers,
            num_heads=12,
            use_qk_norm=True,
        ).init_transformer(
            hidden_dim=hidden_dim,
            alternation_size=(image_size // patch_size) ** 2,
        )
        self.proj: UnaryModuleType = nn.Linear(hidden_dim * 2, header_dim, bias=False)
        self.header = BasicTransformerConfig(
            num_layers=max(2, num_layers // 6),
            num_heads=header_dim // 64,
            use_qk_norm=True,
        ).init_transformer(hidden_dim=header_dim)
        self.detokenizer = BasicTokenizerConfig(patch_size, use_bias=True).init_detokenizer(
            hidden_dim=header_dim,
            image_size=image_size,
            image_channels=5,
            activation='none',
        )
        self.ln1: UnaryModuleType = nn.LayerNorm(hidden_dim, bias=False)
        self.ln2: UnaryModuleType = nn.LayerNorm(header_dim, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        inputs = x # [B, Vi, C, H, W]
        input_tokens = self.input_tokenizer(inputs) # [B, Vi, Ni, D]
        B, V, N = input_tokens.shape[:3]
        assert N == self.multiview_transformer.alternation_size
        result_tokens = self.proj(self.multiview_transformer(self.ln1(input_tokens.flatten(1, 2)))) # [B, Vi*Ni, D]
        if self.use_header:
            result_tokens = rearrange(result_tokens, 'b (v n) d -> (b v) n d', v=V, n=N) # [B*Vi, Ni, D]
            result_tokens = result_tokens + self.header(self.ln2(result_tokens)) # [B*Vi, Ni, D]
        final_tokens = result_tokens.view(B, V * N, -1)
        if not input_tokens.requires_grad:
            del input_tokens, result_tokens
        return final_tokens

    if TYPE_CHECKING:
        def __call__(self, x: Tensor) -> Tensor: ...

@dataclass
class DINOv2TokenizerConfig:

    use_qk_norm: bool = True
    frozen: bool = False
    posed: bool = False

    @property
    def patch_size(self) -> int:
        return 14

    @property
    def hidden_dim(self) -> int:
        return 768

    @property
    def image_channels(self) -> int:
        return 3

    def init_tokenizer(self) -> UnaryModuleType:
        tokenizer = DINOv2Tokenizer(self.use_qk_norm, posed=self.posed)
        if self.frozen:
            tokenizer.requires_grad_(False)
            if self.posed:
                tokenizer.pose_tokenizer.requires_grad_(True)
        return tokenizer

class DINOv2Tokenizer(nn.Module):
    def __init__(self, use_qk_norm: bool, posed: bool = False) -> None:
        super().__init__()
        for _ in iter_ranks(force_first=0):
            dinov2 = download_from_torch_hub('facebookresearch/dinov2', 'dinov2_vitb14_reg')
        for block in dinov2.blocks:
            block.attn = _ModifiedDINOv2Attention(block.attn, use_qk_norm=use_qk_norm)
        dinov2.mask_token = None
        del dinov2.mask_token
        self.dino_vit = dinov2
        self.posed = posed
        if posed:
            self.pose_tokenizer: UnaryModuleType = zero_module(
                BasicTokenizerConfig(patch_size=14, use_bias=True).init_tokenizer(
                    hidden_dim=768,
                    image_channels=6,
                )
            )

    def forward(self, x: Float32[Tensor, "... C H W"]) -> Float32[Tensor, "... Ni D"]:
        inputs = x.flatten(0, -4) # [B, C, H, W]
        if self.posed:
            assert inputs.shape[1] == 9
            result = self.dino_vit(inputs[:, :3], is_training=True)
            patch_tokens = result['x_norm_patchtokens']
            if not patch_tokens.requires_grad:
                del result
            patch_tokens = patch_tokens + self.pose_tokenizer(inputs[:, 3:])
        else:
            assert inputs.shape[1] == 3
            result = self.dino_vit(inputs, is_training=True)
            patch_tokens = result['x_norm_patchtokens']
            if not patch_tokens.requires_grad:
                del result
        return patch_tokens.unflatten(0, x.shape[:-3])

class _ModifiedDINOv2Attention(nn.Module):
    def __init__(
        self,
        original_attention: nn.Module,
        *,
        use_qk_norm: bool = True,
    ) -> None:
        super().__init__()
        self.num_heads = original_attention.num_heads
        self.scale = original_attention.scale

        self.qkv = original_attention.qkv
        self.attn_drop = original_attention.attn_drop
        self.proj = original_attention.proj
        self.proj_drop = original_attention.proj_drop
        self.use_qk_norm = use_qk_norm

        # Optional Q-K normalization
        if self.use_qk_norm:
            head_dim = original_attention.qkv.in_features // self.num_heads
            self.q_norm = RMSNorm(head_dim)
            self.k_norm = RMSNorm(head_dim)

    def forward(self, x: Tensor, attn_bias=None) -> Tensor:

        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads)

        q, k, v = xops.unbind(qkv, 2)

        # Apply qk normalization if enabled
        if self.use_qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)

        x = xops.memory_efficient_attention(q, k, v, attn_bias=attn_bias)
        x = x.reshape([B, N, C])

        x = self.proj(x)
        x = self.proj_drop(x)
        return x

@dataclass
class VoxelTokenizerConfig:

    patch_size: int

    def init_tokenizer(self, *, hidden_dim: int, voxel_channels: int) -> UnaryModuleType:
        module = nn.Sequential(
            Rearrange(
                "... c (zz pz) (yy py) (xx px) -> ... (zz yy xx) (pz py px c)",
                pz=self.patch_size,
                py=self.patch_size,
                px=self.patch_size,
            ),
            nn.Linear(
                voxel_channels * (self.patch_size ** 3),
                hidden_dim,
                bias=False,
            ),
        )
        module.apply(init_weights)
        return module

    def init_detokenizer(self, *, hidden_dim: int, voxel_channels: int, bias: float = -2) -> UnaryModuleType:
        module = nn.Sequential(
            nn.LayerNorm(hidden_dim, bias=False),
            nn.Linear(
                hidden_dim,
                (self.patch_size ** 3) * voxel_channels,
                bias=False,
            ),
            Bias(bias=bias),
            DynamicRearrange(
                "... (zz yy xx) (pz py px c) -> ... c (zz pz) (yy py) (xx px)",
                zz=lambda s: round(s[-2] ** (1 / 3)),
                yy=lambda s: round(s[-2] ** (1 / 3)),
                xx=lambda s: round(s[-2] ** (1 / 3)),
                pz=self.patch_size,
                py=self.patch_size,
                px=self.patch_size,
                c=voxel_channels,
            ),
        )
        module.apply(init_weights)
        return module
