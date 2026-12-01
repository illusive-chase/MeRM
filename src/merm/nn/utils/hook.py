from __future__ import annotations

from contextlib import contextmanager
from typing import TYPE_CHECKING, Callable, Dict, Generic, Iterator, Literal, Optional, Tuple, Type, TypeVar

import torch
from einops import rearrange
from jaxtyping import Float32
from torch import Tensor, nn
from torch.utils.hooks import RemovableHandle

T = TypeVar('T')
Self = TypeVar('Self', bound='BaseHook')


class BaseHook(Generic[T], nn.Module):
    def forward(self, *args: Tensor) -> T:
        if len(args) == 1:
            return args[0]
        return args

    @classmethod
    def register(
        cls: Type[Self],
        module: nn.Module,
        hook: Callable[[str, T, T], Optional[T]],
    ) -> Dict[str, RemovableHandle]:
        lst = {}

        def _make_hook(p: str) -> Callable[[nn.Module, T, T], Optional[T]]:
            def h(_: nn.Module, i: T, o: T) -> Optional[T]:
                return hook(p, i, o)
            return h

        for prefix, submodule in module.named_modules():
            if isinstance(submodule, cls):
                lst[prefix] = submodule.register_forward_hook(_make_hook(prefix))
        return lst

    @classmethod
    @contextmanager
    def record(cls: Type[Self], module: nn.Module) -> Iterator[Dict[str, Tensor]]:
        result = {}
        def _record(prefix: str, i: T, o: T) -> None:
            result[prefix] = o
        handles = cls.register(module, _record)
        try:
            yield result
        finally:
            for handle in handles.values():
                handle.remove()

class AttentionHook(BaseHook[Tuple[Tensor, Tensor]]):
    if TYPE_CHECKING:
        def __call__(
            self,
            q: Float32[Tensor, 'batch num_token num_head head_dim'],
            k: Float32[Tensor, 'batch num_token num_head head_dim'],
        ) -> Tuple[Tensor, Tensor]:
            ...

    @staticmethod
    def compute_entropy(
        results: Dict[str, Tuple[Tensor, Tensor]],
        *,
        head_reduce: Literal['max', 'mean', 'std', 'min'] = 'mean',
        layer_reduce: Literal['max', 'mean', 'std', 'none'] = 'none',
    ) -> Tensor:
        entropy_lst = []
        for q, k in results.values():
            q, k = (rearrange(t, "b l nh dh -> b nh l dh") for t in (q, k))
            q: Tensor = q * (q.shape[-1] ** -0.5)
            t = q @ k.transpose(-2, -1) # [B, N_head, L, L]
            assert t.ndim == 4
            r = torch.cat([
                -(local_t.softmax(dim=-1) * local_t.log_softmax(dim=-1)).sum(-1)
                for local_t in t.chunk((t.shape[-2] + 4095) // 4096, dim=-2)
            ], dim=-1) # [B, N_head, L]
            del t
            if head_reduce == 'max':
                r = r.amax(1) # [B, L]
            elif head_reduce == 'min':
                r = r.amin(1) # [B, L]
            elif head_reduce == 'mean':
                r = r.float().mean(1).type(r.dtype) # [B, L]
            elif head_reduce == 'std':
                r = r.float().std(1).type(r.dtype) # [B, L]
            else:
                raise ValueError(head_reduce)
            entropy_lst.append(r)
        entropy = torch.stack(entropy_lst, dim=1) # [B, N_layer, L]
        assert not entropy.isnan().any(), 'Attention entropy is NaN'
        if layer_reduce == 'max':
            entropy = entropy.amax(1) # [B, L]
        elif layer_reduce == 'mean':
            entropy = entropy.mean(1) # [B, L]
        elif layer_reduce == 'std':
            entropy = entropy.std(1) # [B, L]
        elif layer_reduce == 'none':
            pass
        else:
            raise ValueError(layer_reduce)
        return entropy.cpu()

    @staticmethod
    def postprocess(
        results: Dict[str, Tuple[Tensor, Tensor]],
        *,
        head_reduce: Literal['max', 'mean', 'std'] = 'max',
        layer_reduce: Literal['max', 'mean', 'std', 'none'] = 'max',
        quantize: bool = True,
    ) -> Tensor:

        def reduce_fn(q: Float32[Tensor, 'b l nh dh'], k: Float32[Tensor, 'b l nh dh']) -> Tensor:
            q, k = (rearrange(t, "b l nh dh -> b nh l dh") for t in (q, k))
            q = q * (q.shape[-1] ** -0.5)
            t = q @ k.transpose(-2, -1) # [B, N_head, L, L]
            assert t.ndim == 4
            r = torch.cat([
                (local_t.softmax(dim=-1) * 255).byte() if quantize else local_t.softmax(dim=-1)
                for local_t in t.chunk((t.shape[-2] + 4095) // 4096, dim=-2)
            ], dim=-2) # [B, N_head, L, L]
            del t
            if head_reduce == 'max':
                r = r.amax(1) # [B, L, L]
            elif head_reduce == 'mean':
                r = r.float().mean(1).type(r.dtype) # [B, L, L]
            elif head_reduce == 'std':
                r = r.float().std(1).type(r.dtype) # [B, L, L]
            else:
                raise ValueError(head_reduce)
            return r

        attns = torch.stack([reduce_fn(q, k) for q, k in results.values()], dim=1) # [B, N_layer, L, L]
        if layer_reduce == 'max':
            attns = attns.amax(1) # [B, L, L]
        elif layer_reduce == 'mean':
            attns = attns.float().mean(1).type(attns.dtype) # [B, L, L]
        elif layer_reduce == 'std':
            attns = attns.float().std(1).type(attns.dtype) # [B, L, L]
        elif layer_reduce == 'none':
            pass
        else:
            raise ValueError(layer_reduce)
        return attns.cpu()

class FeatureHook(BaseHook[Tensor]):
    if TYPE_CHECKING:
        def __call__(
            self,
            f: Float32[Tensor, 'batch num_token hidden_dim'],
        ) -> Tensor:
            ...
