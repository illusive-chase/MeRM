from __future__ import annotations

from typing import Literal, Tuple, Union

import numpy as np
import torch
from jaxtyping import Float32
from matplotlib import colormaps
from torch import Tensor

from merm.utils.decorator import cache as _cache


@_cache(maxsize=128)
def _baked_colormaps(
    name: Literal["viridis", "plasma", "inferno", "magma", "cividis"],
    *,
    device: torch.device,
) -> Float32[Tensor, "64 3"]:
    return torch.from_numpy(colormaps[name](np.linspace(0, 1, 64))[:, :3]).float().to(device)

def colorize(
    x: Float32[Tensor, "..."],
    *,
    min_bound: Union[Float32[Tensor, "..."], float] = 0.0,
    max_bound: Union[Float32[Tensor, "..."], float] = 1.0,
    colormap: Literal["viridis", "plasma", "inferno", "magma", "cividis"],
) -> Float32[Tensor, "... 3"]:
    baked_colormap = _baked_colormaps(colormap, device=x.device) # [N, 3]
    x_normalized = ((x - min_bound) / (max_bound - min_bound)).clamp(0, 1).flatten() * (len(baked_colormap) - 1) # [B]
    x_indices = x_normalized.floor().long().clamp(0, len(baked_colormap) - 2) # [B]
    return torch.lerp(
        baked_colormap[x_indices],
        baked_colormap[x_indices + 1],
        (x_normalized - x_indices).unsqueeze(-1).type(baked_colormap.dtype),
    ).view(*x.shape, baked_colormap.shape[-1])

def alpha_blend(
    fg: Float32[Tensor, "... C"],
    bg: Union[float, Tuple[float, float, float], Float32[Tensor, "... C"]],
    *,
    alpha: Union[float, Float32[Tensor, "... 1"]],
) -> Float32[Tensor, "... C"]:
    assert isinstance(fg, Tensor)
    if not isinstance(bg, Tensor):
        bg = torch.tensor(bg, dtype=fg.dtype, device=fg.device)
    if not isinstance(alpha, Tensor):
        alpha = torch.tensor(alpha, dtype=fg.dtype, device=fg.device)
    return torch.lerp(bg.type(fg.dtype), fg, alpha.type(fg.dtype))
