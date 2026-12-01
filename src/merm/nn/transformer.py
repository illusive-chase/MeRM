from __future__ import annotations

import gc
from contextlib import contextmanager
from dataclasses import dataclass
from typing import (
    TYPE_CHECKING,
    Dict,
    Iterator,
    List,
    Literal,
    Optional,
    Protocol,
    Tuple,
    Union,
    runtime_checkable,
)

import torch
import torch.nn.functional as F
import torch.utils.checkpoint
import xformers.ops as xops
from einops import einsum, rearrange
from jaxtyping import Float32
from torch import Tensor, nn

from merm.nn.utils.hook import AttentionHook, FeatureHook
from merm.nn.utils.init import init_weights


@dataclass
class BasicTransformerConfig:

    num_layers: int
    num_heads: int
    checkpoint_every: Optional[int] = None
    use_special_init: bool = False
    special_init_factor: float = 0.5 # The larger the factor, the larger the gradient norm of the deep layers.
    use_depth_init: bool = False
    use_qk_norm: bool = False
    use_bias: bool = False
    init_weight: Optional[float] = None
    registers: Optional[int] = None

    def init_transformer(
        self,
        *,
        hidden_dim: int,
        special_init_bias: int = 0,
        init_std: float = 0.02,
        alternation_size: Optional[int] = None,
    ) -> BasicTransformer:
        blocks = [
            QK_Norm_TransformerBlock(
                hidden_dim,
                hidden_dim // self.num_heads,
                use_qk_norm=self.use_qk_norm,
                ln_bias=self.use_bias,
                attn_fc_bias=self.use_bias,
                attn_qkv_bias=self.use_bias,
                mlp_bias=self.use_bias,
                init_weight=self.init_weight,
            )
            for _ in range(self.num_layers)
        ]
        if self.use_special_init:
            for idx, block in enumerate(blocks):
                if self.use_depth_init:
                    weight_init_std = init_std / (2 * (idx + 1 + special_init_bias)) ** self.special_init_factor
                else:
                    weight_init_std = init_std / (2 * (self.num_layers + special_init_bias)) ** self.special_init_factor

                block.apply(lambda module: init_weights(module, weight_init_std))
        else:
            for block in blocks:
                block.apply(lambda module: init_weights(module, init_std))
        return BasicTransformer(
            blocks,
            checkpoint_every=self.checkpoint_every,
            alternation_size=alternation_size,
            register_shape=(self.registers, hidden_dim) if self.registers is not None else None,
        )



@runtime_checkable
class RecorderType(Protocol):
    def __init__(self, device: Optional[torch.device] = None) -> None: ...
    @property
    def results(self) -> Dict[str, Tensor]: ...
    def record(self, x: Tensor, *, name: str) -> None: ...
    @property
    def requirements(self) -> Dict[str, bool]: ...

class AttentionWeightRecorder:

    def __init__(self, device: Optional[torch.device] = None) -> None:
        self._dict = {}
        self._shape = None
        self._device = device

    @property
    def requirements(self) -> Dict[str, bool]:
        return { "return_attention": True }

    def record(self, x: Tensor, *, name: str) -> None:
        self._dict[name] = x.to(self._device) if self._device is not None else x
        if self._shape is None:
            self._shape = x.shape # [B, N_head, L, L]
        else:
            assert self._shape == x.shape

    def downsample(self, *, target_size: int = 800) -> None:
        K = 1
        L = self._shape[-1]
        while L >= target_size and L % 2 == 0:
            K *= 2
            L = L // 2
        self._dict = {
            k: F.max_pool2d(v, kernel_size=(K, K))
            for k, v in self._dict.items()
        }

    def clean_up(self) -> None:
        del self._dict
        self._dict = {}
        self._shape = None
        gc.collect()
        torch.cuda.empty_cache()

    @property
    def results(self) -> Dict[str, Tensor]:
        return self._dict

class AttentionEntropyRecorder(AttentionWeightRecorder):

    @property
    def requirements(self) -> Dict[str, bool]:
        return { "return_entropy": True }


@runtime_checkable
class RopeType(Protocol):
    def __call__(
        self,
        q: Float32[Tensor, "... L N_head D_head"],
        k: Float32[Tensor, "... L N_head D_head"],
    ) -> Tuple[
        Float32[Tensor, "... L N_head D_head"],
        Float32[Tensor, "... L N_head D_head"],
    ]:
        ...


class SE3Rope:

    def __init__(self, *ropes: Float32[Tensor, "... Li 3 4"]) -> None:
        rope = torch.cat(ropes, dim=-3) # [..., L, 3, 4]
        padding = torch.tensor([0, 0, 0, 1]).to(rope).expand(rope.shape[:-2] + (1, 4)) # [..., L, 1, 4]
        self.q_T = torch.cat((rope, padding), dim=-2).transpose(-1, -2) # [..., L, 4, 4]
        R_inv = rope[..., :3, :3].transpose(-1, -2) # [..., L, 3, 3]
        rope_inv = torch.cat((R_inv, R_inv @ -rope[..., :3, 3:]), dim=-1) # [..., L, 3, 4]
        self.k_T = torch.cat((rope_inv, padding), dim=-2) # [..., L, 4, 4]

    def __call__(
        self,
        q: Float32[Tensor, "... L N_head D_head"],
        k: Float32[Tensor, "... L N_head D_head"],
    ) -> Tuple[
        Float32[Tensor, "... L N_head D_head"],
        Float32[Tensor, "... L N_head D_head"],
    ]:
        q = einsum(
            self.q_T,
            q.unflatten(-1, (-1, 4)),
            "... l i j, ... l nh ldh i -> ... l nh ldh j",
        ).flatten(-2, -1)
        k = einsum(
            self.k_T,
            k.unflatten(-1, (-1, 4)),
            "... l i j, ... l nh ldh i -> ... l nh ldh j",
        ).flatten(-2, -1)
        return q, k


class RegisterAwareRope:

    def __init__(self, rope: RopeType, num_registers: int) -> None:
        self.rope = rope
        self.num_registers = num_registers

    def __call__(
        self,
        q: Float32[Tensor, "... L N_head D_head"],
        k: Float32[Tensor, "... L N_head D_head"],
    ) -> Tuple[
        Float32[Tensor, "... L N_head D_head"],
        Float32[Tensor, "... L N_head D_head"],
    ]:
        if q.shape[-3] <= self.num_registers:
            return q, k

        q_reg = q[..., :self.num_registers, :, :]
        k_reg = k[..., :self.num_registers, :, :]

        q_content = q[..., self.num_registers:, :, :]
        k_content = k[..., self.num_registers:, :, :]

        q_content, k_content = self.rope(q_content, k_content)

        q = torch.cat((q_reg, q_content), dim=-3)
        k = torch.cat((k_reg, k_content), dim=-3)

        return q, k


class BasicTransformer(nn.Module):

    def __init__(
        self,
        blocks: List[QK_Norm_TransformerBlock],
        *,
        checkpoint_every: Optional[int],
        alternation_size: Optional[int] = None,
        register_shape: Optional[Tuple[int, int]] = None,
    ) -> None:
        super().__init__()
        self.blocks: List[QK_Norm_TransformerBlock] = nn.ModuleList(blocks)
        self.checkpoint_every = checkpoint_every
        self.register_shape = register_shape
        self.alternation_size = alternation_size
        if self.alternation_size is not None and self.checkpoint_every is not None:
            assert self.checkpoint_every == 1, "checkpoint_every larger than 1 is not allowed for alternated attention."
        self.rope: Optional[RopeType] = None

        if self.register_shape is not None:
            self.register_tokens = nn.Parameter(torch.randn(self.register_shape) * 1e-6)

    @contextmanager
    def use_se3_rope(
        self,
        *ropes: Float32[Tensor, "... Nj 3 4"],
    ) -> Iterator[None]:
        assert self.rope is None
        try:
            self.rope = SE3Rope(*ropes)
            if self.register_shape is not None:
                self.rope = RegisterAwareRope(self.rope, self.register_shape[0])
            yield
        finally:
            self.rope = None

    @contextmanager
    def record_attention_weights(
        self,
        name: str,
        *,
        downsample_to: Optional[int] = None,
        device: Optional[torch.device] = None,
    ) -> Iterator[AttentionWeightRecorder]:
        try:
            recorder = AttentionWeightRecorder(device=device)
            for idx, block in enumerate(self.blocks):
                if self.alternation_size is not None and idx % 2 == 0:
                    continue
                block.bind(recorder, name=f'{name}.{idx}')
            yield recorder
            if downsample_to is not None:
                recorder.downsample(target_size=downsample_to)
        finally:
            for idx, block in enumerate(self.blocks):
                if self.alternation_size is not None and idx % 2 == 0:
                    continue
                block.unbind()

    @contextmanager
    def record_attention_entropy(
        self,
        name: str,
        *,
        device: Optional[torch.device] = None,
    ) -> Iterator[AttentionEntropyRecorder]:
        try:
            recorder = AttentionEntropyRecorder(device=device)
            for idx, block in enumerate(self.blocks):
                block.bind(recorder, name=f'{name}.{idx}')
            yield recorder
        finally:
            for block in self.blocks:
                block.unbind()

    def forward_alternated(self, *args: Tensor) -> Union[Tensor, Tuple[Tensor, ...]]:
        N = len(self.blocks)
        input_tokens = torch.cat(args, dim=-2) # [B, L, D]
        if self.register_shape is not None:
            V = input_tokens.shape[-2] // self.alternation_size
            input_tokens = torch.cat((
                self.register_tokens.expand(input_tokens.shape[0], V, -1, -1),
                rearrange(input_tokens, 'b (v n) d -> b v n d', v=V),
            ), dim=-2).flatten(1, 2) # [B, L, D]
        results = []
        if self.checkpoint_every is None or not self.training:
            for i, layer in enumerate(self.blocks):
                if i % 2 == 0:
                    V = input_tokens.shape[-2] // (
                        self.alternation_size +
                        (0 if self.register_shape is None else self.register_shape[0])
                    )
                    input_tokens = rearrange(input_tokens, 'b (v n) d -> (b v) n d', v=V)
                    input_tokens = layer(input_tokens, rope=self.rope)
                    input_tokens = rearrange(input_tokens, '(b v) n d -> b (v n) d', v=V)
                    if i >= N - 2:
                        results.append(input_tokens)
                else:
                    input_tokens = layer(input_tokens, rope=self.rope)
                    if i >= N - 2:
                        results.append(input_tokens)
        else:
            # Gradient checkpointing enabled - process layers in groups
            def _process_layer_group(tokens, start_idx, end_idx, rope):
                """Helper to process a group of consecutive layers."""
                for idx in range(start_idx, end_idx):
                    if idx % 2 == 0:
                        V = tokens.shape[-2] // (
                            self.alternation_size +
                            (0 if self.register_shape is None else self.register_shape[0])
                        )
                        tokens = rearrange(tokens, 'b (v n) d -> (b v) n d', v=V)
                        tokens = self.blocks[idx](tokens, rope=rope)
                        tokens = rearrange(tokens, '(b v) n d -> b (v n) d', v=V)
                    else:
                        tokens = self.blocks[idx](tokens, rope=rope)
                return tokens

            # Process layer groups with gradient checkpointing
            assert self.checkpoint_every == 1
            for start_idx in range(0, N, self.checkpoint_every):
                end_idx = min(start_idx + self.checkpoint_every, N)
                input_tokens = torch.utils.checkpoint.checkpoint(
                    _process_layer_group,
                    input_tokens,
                    start_idx,
                    end_idx,
                    self.rope,
                    use_reentrant=False
                )
                if start_idx >= N - 2:
                    results.append(input_tokens)
        result_tokens = torch.cat(results, dim=-1) # [B, L, 2D]
        if self.register_shape is not None:
            V = result_tokens.shape[-2] // (
                self.alternation_size +
                (0 if self.register_shape is None else self.register_shape[0])
            )
            result_tokens = rearrange(result_tokens, 'b (v n) d -> b v n d', v=V)[..., self.register_shape[0]:, :]
            result_tokens = result_tokens.flatten(1, 2)
        if len(args) == 1:
            return result_tokens # [B, L, 2D]
        return torch.split(result_tokens, [t.shape[-2] for t in args], dim=-2)

    def forward(self, *args: Tensor) -> Union[Tensor, Tuple[Tensor, ...]]:
        if self.alternation_size is not None:
            return self.forward_alternated(*args)
        N = len(self.blocks)
        B = args[0].shape[0]
        if self.register_shape is not None:
            input_tokens = torch.cat((self.register_tokens.expand(B, -1, -1),) + args, dim=-2) # [B, L, D]
        else:
            input_tokens = torch.cat(args, dim=-2) # [B, L, D]
        if self.checkpoint_every is None or not self.training:
            for layer in self.blocks:
                input_tokens = layer(input_tokens, rope=self.rope)
        else:
            # Gradient checkpointing enabled - process layers in groups
            def _process_layer_group(tokens, start_idx, end_idx, rope):
                """Helper to process a group of consecutive layers."""
                for idx in range(start_idx, end_idx):
                    tokens = self.blocks[idx](tokens, rope=rope)
                return tokens

            # Process layer groups with gradient checkpointing
            for start_idx in range(0, N, self.checkpoint_every):
                end_idx = min(start_idx + self.checkpoint_every, N)
                input_tokens = torch.utils.checkpoint.checkpoint(
                    _process_layer_group,
                    input_tokens,
                    start_idx,
                    end_idx,
                    self.rope,
                    use_reentrant=False
                )
        if self.register_shape is not None:
            input_tokens = input_tokens[:, self.register_shape[0]:, :]
        if len(args) == 1:
            return input_tokens
        return torch.split(input_tokens, [t.shape[-2] for t in args], dim=-2)

    if TYPE_CHECKING:
        def __call__(self, *args: Tensor) -> Union[Tensor, Tuple[Tensor, ...]]: ...


# src: https://github.com/pytorch/benchmark/blob/main/torchbenchmark/models/llama/model.py#L28
class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-3):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def _norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x):
        output = self._norm(x.float()).type_as(x)

        return output * self.weight.type_as(x)


class LayerScale(nn.Module):
    def __init__(
        self,
        dim: int,
        init_values: Union[float, Tensor] = 1e-5,
        inplace: bool = False,
    ) -> None:
        super().__init__()
        self.inplace = inplace
        self.gamma = nn.Parameter(init_values * torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        return x.mul_(self.gamma) if self.inplace else x * self.gamma


class MLP(nn.Module):

    """
    Multi-Layer Perceptron block.
    Reference: https://github.com/facebookresearch/dino/blob/7c446df5b9f45747937fb0d72314eb9f7b66930a/vision_transformer.py#L49-L65
    """

    def __init__(
        self,
        dim,
        mlp_ratio=4,
        bias=False,
        dropout=0.0,
        activation=nn.GELU,
        mlp_dim=None,
    ):
        """
        Args:
            dim: Input dimension
            mlp_ratio: Multiplier for hidden dimension
            bias: Whether to use bias in linear layers
            dropout: Dropout probability
            activation: Activation function
            mlp_dim: Optional explicit hidden dimension (overrides mlp_ratio)
        """
        super().__init__()
        hidden_dim = mlp_dim if mlp_dim is not None else int(dim * mlp_ratio)

        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden_dim, bias=bias),
            activation(),
            nn.Linear(hidden_dim, dim, bias=bias),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.mlp(x)



class QK_Norm_SelfAttention(nn.Module):

    """
    Self-attention with optional Q-K normalization.
    Reference: https://github.com/facebookresearch/dino/blob/7c446df5b9f45747937fb0d72314eb9f7b66930a/vision_transformer.py#L68-L92
    """

    def __init__(
        self,
        dim,
        head_dim,
        qkv_bias=False,
        fc_bias=True,
        attn_dropout=0.0,
        fc_dropout=0.0,
        use_qk_norm=True,
    ):
        """
        Args:
            dim: Input dimension
            head_dim: Dimension of each attention head
            qkv_bias: Whether to use bias in QKV projection
            fc_bias: Whether to use bias in output projection
            attn_dropout: Dropout probability for attention weights
            fc_dropout: Dropout probability for output projection
            use_qk_norm: Whether to use Q-K normalization
        We use flash attention V2 for efficiency.
        """
        super().__init__()
        assert dim % head_dim == 0, f"Token dimension {dim} should be divisible by head dimension {head_dim}"

        self.dim = dim
        self.head_dim = head_dim
        self.num_heads = dim // head_dim
        self.attn_dropout = attn_dropout
        self.use_qk_norm = use_qk_norm

        self.to_qkv = nn.Linear(dim, 3 * dim, bias=qkv_bias)
        self.fc = nn.Linear(dim, dim, bias=fc_bias)
        self.attn_fc_dropout = nn.Dropout(fc_dropout)
        self.attn_hook = AttentionHook()

        # Optional Q-K normalization
        if self.use_qk_norm:
            self.q_norm = RMSNorm(head_dim)
            self.k_norm = RMSNorm(head_dim)

    def forward(self, x, rope=None, attn_bias=None, return_attention=False, return_entropy=False):
        """
        Args:
            x: Input tensor of shape (batch, seq_len, dim)
            attn_bias: Optional attention bias mask
            return_attention: Whether to return attention weights

        Returns:
            Output tensor of shape (batch, seq_len, dim)
            If return_attention is True, also returns attention weights
        """
        q, k, v = self.to_qkv(x).chunk(3, dim=-1)

        q, k, v = (rearrange(t, "b l (nh dh) -> b l nh dh", dh=self.head_dim) for t in (q, k, v))

        # Apply qk normalization if enabled
        if self.use_qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)

        if rope is not None:
            q, k = rope(q, k)

        q, k = self.attn_hook(q, k)

        x = xops.memory_efficient_attention(
            q, k, v,
            attn_bias=attn_bias,
            p=self.attn_dropout if self.training else 0.0,
            op=(xops.fmha.flash.FwOp, xops.fmha.flash.BwOp),
            )
        if return_attention:
            assert not return_entropy
            # Compute attention weights manually for visualization
            q, k, v = (rearrange(t, "b l nh dh -> b nh l dh") for t in (q, k, v))
            q = q * (self.head_dim ** -0.5)  # Scale
            attn_ = torch.matmul(q, k.transpose(-2, -1))
            if attn_.shape[-1] < 8192:
                attn = attn_.softmax(dim=-1)
            else:
                # memory efficient
                CK = attn_.shape[-1] // 1024
                attn = torch.stack([
                    local_attn.softmax(-1).cpu()
                    for local_attn in attn_.flatten(0, 1).chunk(CK, dim=0)
                ]).view_as(attn_)
            del attn_
            if self.training and self.attn_dropout > 0:
                attn = torch.nn.functional.dropout(attn, p=self.attn_dropout)
        if return_entropy:
            assert not return_attention and self.attn_dropout == 0.0
            q, k = (rearrange(t, "b l nh dh -> b nh l dh") for t in (q, k))
            q = q * (self.head_dim ** -0.5)  # Scale

            def compute_entropy(q_, k_):
                attn = torch.matmul(q_, k_.transpose(-2, -1)) # [nh l l]
                # Compute attention entropy
                return (-attn.softmax(-1) * attn.log_softmax(-1)).sum(-1).mean(-2)
            entropy = []
            for b in range(q.shape[0]):
                entropy.append(torch.utils.checkpoint.checkpoint(compute_entropy, q[b], k[b], use_reentrant=False))
            entropy = torch.stack(entropy, dim=0) # [b, l]

        x = rearrange(x, "b l nh dh -> b l (nh dh)")
        x = self.attn_fc_dropout(self.fc(x))

        if return_attention:
            return x, attn
        if return_entropy:
            return x, entropy
        return x

class QK_Norm_CrossAttention(nn.Module):

    """
    Cross-attention with optional Q-K normalization.
    Reference: https://github.com/facebookresearch/dino/blob/7c446df5b9f45747937fb0d72314eb9f7b66930a/vision_transformer.py#L68-L92
    """

    def __init__(
        self,
        dim,
        head_dim,
        q_bias=False,
        kv_bias=False,
        fc_bias=True,
        attn_dropout=0.0,
        fc_dropout=0.0,
        use_qk_norm=True,
    ):
        """
        Args:
            dim: Input dimension
            head_dim: Dimension of each attention head
            q_bias: Whether to use bias in Q projection
            kv_bias: Whether to use bias in KV projection
            fc_bias: Whether to use bias in output projection
            attn_dropout: Dropout probability for attention weights
            fc_dropout: Dropout probability for output projection
            use_qk_norm: Whether to use Q-K normalization
        We use flash attention V2 for efficiency.
        """
        super().__init__()
        assert dim % head_dim == 0, f"Token dimension {dim} should be divisible by head dimension {head_dim}"

        self.dim = dim
        self.head_dim = head_dim
        self.num_heads = dim // head_dim
        self.attn_dropout = attn_dropout
        self.use_qk_norm = use_qk_norm

        self.q_linear = nn.Linear(dim, dim, bias=q_bias)
        self.kv_linear = nn.Linear(dim, 2 * dim, bias=kv_bias)
        self.fc = nn.Linear(dim, dim, bias=fc_bias)
        self.attn_fc_dropout = nn.Dropout(fc_dropout)
        self.attn_hook = AttentionHook()

        # Optional Q-K normalization
        if self.use_qk_norm:
            self.q_norm = RMSNorm(head_dim)
            self.k_norm = RMSNorm(head_dim)

    def forward(self, x, cond, attn_bias=None, return_attention=False):
        """
        Args:
            x: Input tensor of shape (batch, seq_len, dim)
            attn_bias: Optional attention bias mask
            return_attention: Whether to return attention weights

        Returns:
            Output tensor of shape (batch, seq_len, dim)
            If return_attention is True, also returns attention weights
        """
        q = self.q_linear(x)
        k, v = self.kv_linear(cond).chunk(2, dim=-1)

        q, k, v = (rearrange(t, "b l (nh dh) -> b l nh dh", dh=self.head_dim) for t in (q, k, v))

        # Apply qk normalization if enabled
        if self.use_qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)

        q, k = self.attn_hook(q, k)

        x = xops.memory_efficient_attention(
            q, k, v,
            attn_bias=attn_bias,
            p=self.attn_dropout if self.training else 0.0,
            op=(xops.fmha.flash.FwOp, xops.fmha.flash.BwOp),
            )
        if return_attention:
            # Compute attention weights manually for visualization
            q, k, v = (rearrange(t, "b l nh dh -> b nh l dh") for t in (q, k, v))
            q = q * (self.head_dim ** -0.5)  # Scale
            attn = torch.matmul(q, k.transpose(-2, -1))
            attn = attn.softmax(dim=-1)
            if self.training and self.attn_dropout > 0:
                attn = torch.nn.functional.dropout(attn, p=self.attn_dropout)

        x = rearrange(x, "b l nh dh -> b l (nh dh)")
        x = self.attn_fc_dropout(self.fc(x))

        if return_attention:
            return x, attn
        return x


class QK_Norm_TransformerBlock(nn.Module):

    """
    Standard transformer block with pre-normalization architecture.
    Reference: https://github.com/facebookresearch/dino/blob/7c446df5b9f45747937fb0d72314eb9f7b66930a/vision_transformer.py#L95-L113
    """

    def __init__(
        self,
        dim,
        head_dim,
        ln_bias=False,
        attn_qkv_bias=False,
        attn_dropout=0.0,
        attn_fc_bias=False,
        attn_fc_dropout=0.0,
        mlp_ratio=4,
        mlp_bias=False,
        mlp_dropout=0.0,
        use_qk_norm=True,
        init_weight=None,
        mode: Literal['self', 'cross'] = 'self',
    ) -> None:
        super().__init__()
        self.mode = mode
        self.norm1 = nn.LayerNorm(dim, bias=ln_bias)
        if mode == 'self':
            self.attn = QK_Norm_SelfAttention(
                dim=dim,
                head_dim=head_dim,
                qkv_bias=attn_qkv_bias,
                fc_bias=attn_fc_bias,
                attn_dropout=attn_dropout,
                fc_dropout=attn_fc_dropout,
                use_qk_norm=use_qk_norm,
            )
        elif mode == 'cross':
            self.attn = QK_Norm_CrossAttention(
                dim=dim,
                head_dim=head_dim,
                q_bias=attn_qkv_bias,
                kv_bias=attn_qkv_bias,
                fc_bias=attn_fc_bias,
                attn_dropout=attn_dropout,
                fc_dropout=attn_fc_dropout,
                use_qk_norm=use_qk_norm,
            )
        else:
            raise ValueError(mode)

        self.norm2 = nn.LayerNorm(dim, bias=ln_bias)
        self.mlp = MLP(
            dim=dim,
            mlp_ratio=mlp_ratio,
            bias=mlp_bias,
            dropout=mlp_dropout,
        )
        if init_weight is not None:
            self.ls1 = LayerScale(dim, init_weight)
            self.ls2 = LayerScale(dim, init_weight)
        else:
            self.ls1 = nn.Identity()
            self.ls2 = nn.Identity()
        self.feat_hook = FeatureHook()
        self._recorder: Optional[RecorderType] = None
        self._record_name: Optional[str] = None

    def bind(self, recorder: RecorderType, *, name: str) -> None:
        assert self._recorder is None
        assert isinstance(recorder, RecorderType)
        self._recorder = recorder
        self._record_name = name

    def unbind(self) -> None:
        assert self._recorder is not None
        self._recorder = None
        self._record_name = None

    def forward(self, x, *, rope=None, **kwargs):
        if self._recorder is None:
            x = x + self.ls1(self.attn(self.norm1(x), rope=rope, **kwargs))
        else:
            attn, ret = self.attn(self.norm1(x), rope=rope, **self._recorder.requirements, **kwargs)
            self._recorder.record(ret, name=self._record_name)
            x = x + self.ls1(attn)
        x = x + self.ls2(self.mlp(self.norm2(x)))
        x = self.feat_hook(x)
        return x
