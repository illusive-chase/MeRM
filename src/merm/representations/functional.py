from __future__ import annotations

from typing import Dict, Iterator, List, Optional, Tuple, Union

import torch
import torch.nn.functional as F
from jaxtyping import Float32
from torch import Tensor

from merm.utils.decorator import cache as _cache


@_cache(maxsize=8)
def lazy_meshgrid3D(res_z: int, res_y: int, res_x: int, *, device: torch.device) -> Float32[Tensor, "Rz Ry Rx 3"]:
    return torch.stack(
        torch.meshgrid(
            torch.arange(res_z, device=device),
            torch.arange(res_y, device=device),
            torch.arange(res_x, device=device),
            indexing="ij",
        )[::-1],
        dim=-1,
    )

@_cache(maxsize=8)
def lazy_meshgrid2D(height: int, width: int, *, device: torch.device) -> Float32[Tensor, "H W 2"]:
    return torch.stack(
        torch.meshgrid(
            torch.arange(height, device=device),
            torch.arange(width, device=device),
            indexing="ij",
        )[::-1],
        dim=-1,
    )


def iter_batch(
    shape: Tuple[int, ...],
    batch_size: Optional[Union[int, Tuple[int, ...]]] = None,
) -> Iterator[Tuple[slice, ...]]:
    if shape == ():
        yield ()
        return
    if batch_size is None:
        batch_size = (1,) * len(shape)
    elif isinstance(batch_size, int):
        batch_size = (batch_size,) * len(shape)
    assert len(shape) == len(batch_size)
    meshgrids = [
        item.flatten()
        for item in torch.meshgrid(*[torch.arange(0, s, bs) for s, bs in zip(shape, batch_size)], indexing="ij")
    ]
    for indices in zip(*meshgrids):
        yield tuple(
            slice(i.item(), min(i.item() + bs, s)) if bs > 1 else i.item()
            for i, s, bs in zip(indices, shape, batch_size)
        )

@torch.no_grad()
def resample(
    tensor: Tensor,
    /,
    pattern: str,
    *,
    nearest: bool = False,
    **axes_lengths: int,
) -> Tensor:
    left_str, right_str = pattern.split("->")
    left_syms = left_str.strip().split()
    right_syms = right_str.strip().split()
    assert len(left_syms) == len(right_syms), f"Pattern lengths mismatch: {len(left_syms)} -> {len(right_syms)}."
    has_ellipsis = ('...' in left_syms)
    if len(left_syms) != tensor.ndim:
        assert has_ellipsis, f"Numbers of dim mismatch: {len(left_syms)} {tensor.ndim}"
    if has_ellipsis:
        assert left_syms.count('...') == right_syms.count('...') == 1
        idx = left_syms.index('...')
        assert right_syms[idx] == '...'
        pad_syms = ['_'] * (tensor.ndim - len(left_syms) + 1)
        left_syms = left_syms[:idx] + pad_syms + left_syms[idx+1:]
        right_syms = right_syms[:idx] + pad_syms + right_syms[idx+1:]

    dim_to_resample: Dict[int, Tuple[int, int]] = {}
    other_dims: List[int] = []
    for i in range(len(left_syms)):
        if left_syms[i] == right_syms[i]:
            other_dims.append(i)
            continue
        assert right_syms[i] in axes_lengths.keys(), f"Axe length not found: {right_syms[i]}"
        dim_to_resample[i] = (tensor.shape[i], axes_lengths[right_syms[i]])
    Nd = len(dim_to_resample)
    assert Nd in (1, 2, 3), f"only support 1D/2D/3D resampling, but get {Nd}-D"

    x = (
        tensor.permute(*other_dims, *dim_to_resample.keys())
            .reshape(-1, 1, *[item[0] for item in dim_to_resample.values()])
    ) # [B, C, ...]
    if nearest:
        mode = 'nearest'
    else:
        mode = (
            ['linear', 'bilinear', 'trilinear'][Nd - 1]
            if torch.tensor([before / after for before, after in dim_to_resample.values()]).prod().item() > 1
            else 'area'
        )
    x = F.interpolate(
        x,
        size=[item[1] for item in dim_to_resample.values()],
        align_corners=False if mode.endswith('linear') else None,
        mode=mode,
        antialias=(mode == 'bilinear'),
    ).squeeze(-Nd - 1)
    return x.permute(*torch.tensor([*other_dims, *dim_to_resample.keys()]).argsort().tolist()).contiguous()
