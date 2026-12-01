from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Literal, NoReturn, Optional, Tuple

import torch
from einops import rearrange
from jaxtyping import Float32
from torch import Tensor

from merm.utils.tensor_dataclass import Long, Size, TensorDataclass

from merm.representations.cameras import Cameras
from merm.representations.images import RGBImages
from merm.representations.math import get_random_sphere_sample, get_rotation_from_axis_angle


@dataclass
class PosedViews(TensorDataclass):
    num_views: int = Size.Dynamic
    images: RGBImages = RGBImages[..., num_views]
    cameras: Cameras = Cameras[..., num_views]
    indices: Optional[Tensor] = Long[..., num_views]

    def ray_embed(
        self,
        method: Literal['plucker', 'raw', 'residual_plucker', 'relative'],
    ) -> Float32[Tensor, "... V C H W"]:
        return torch.cat((
            self.images.pixels * 2.0 - 1.0,
            self.cameras.ray_embed(method, height=self.images.height, width=self.images.width),
        ), dim=-3)

    def unsqueeze_view_dim(self) -> PosedViews:
        return self.replace(
            images=self.images.reshape(*self.images.shape, 1),
            cameras=self.cameras.reshape(*self.cameras.shape, 1),
            indices=self.indices.unsqueeze(-1) if self.indices is not None else None,
        )

    def squeeze_view_dim(self) -> PosedViews:
        assert self.num_views == 1
        return self.replace(
            images=self.images.reshape(*self.images.shape[:-1]),
            cameras=self.cameras.reshape(*self.cameras.shape[:-1]),
            indices=self.indices.squeeze(-1) if self.indices is not None else None,
        )

    def concat_views(self, other: PosedViews) -> PosedViews:
        return PosedViews(
            images=RGBImages.cat((self.images, other.images), dim=-1),
            cameras=Cameras.cat((self.cameras, other.cameras), dim=-1),
            indices=torch.cat((self.indices, other.indices), dim=-1) if self.indices is not None else None,
        )

    def split_views(self, *num_views: int) -> Tuple[PosedViews, ...]:
        assert len(num_views) > 1
        idx_auto = [idx for idx, n in enumerate(num_views) if n == -1]
        assert len(idx_auto) < 2
        num_views = list(num_views)
        if len(idx_auto) > 0:
            num_auto = self.num_views - sum(num_views) - 1
            assert num_auto >= 0
            num_views[idx_auto[0]] = num_auto
        assert all([n >= 0 for n in num_views])
        num_views = torch.tensor([0] + num_views).cumsum(dim=0)
        return tuple(
            PosedViews(
                images=self.images[..., start:end],
                cameras=self.cameras[..., start:end],
                indices=self.indices[..., start:end] if self.indices is not None else None,
            )
            for start, end in zip(num_views[:-1], num_views[1:])
        )

    def sample_views(self, num_samples: int) -> PosedViews:
        randperms = torch.tensor([random.sample(range(self.num_views), num_samples) for _ in range(self.numel())])
        randperms = randperms.long().to(self.device) # [B, S]
        randperms = torch.add(
            randperms,
            torch.arange(randperms.shape[0], device=self.device).unsqueeze(-1) * self.num_views
        ).flatten() # [B*S]
        return PosedViews(
            images=self.images.flatten()[randperms].reshape(*self.shape, num_samples),
            cameras=self.cameras.flatten()[randperms].reshape(*self.shape, num_samples),
            indices=(
                self.indices.flatten()[randperms].reshape(*self.shape, num_samples)
                if self.indices is not None else None
            ),
        )

    def evenly_sample_views(self, num_samples: int) -> PosedViews:
        inds = torch.linspace(0, self.num_views - 1, num_samples, dtype=torch.long, device=self.device)
        return PosedViews(
            images=self.images.flatten()[inds].reshape(*self.shape, num_samples),
            cameras=self.cameras.flatten()[inds].reshape(*self.shape, num_samples),
            indices=(
                self.indices.flatten()[inds].reshape(*self.shape, num_samples)
                if self.indices is not None else None
            ),
        )

    def with_view_indices(self) -> PosedViews:
        return self.replace(indices=torch.arange(self.num_views, device=self.device).expand(self.images.shape))

    def canonicalize(self) -> PosedViews:
        relative_cameras = self.cameras.get_relative_to(self.cameras[..., 0:1])
        return self.replace(cameras=relative_cameras)


    @property
    def apply_perturbation(self) -> _PosedViewsPerturbation:
        """Return a descriptor that provides in-place perturbation methods."""
        return _PosedViewsPerturbation(self)



class _PosedViewsPerturbation:

    """Descriptor for applying perturbations to :class:`PosedViews` in-place."""

    def __init__(self, posed_views: PosedViews) -> None:
        self._views = posed_views

    def camera_rotate_(self, deg: float = 20.0) -> PosedViews:
        c2ws = self._views.cameras.c2w
        axis = get_random_sphere_sample(self._views.num_views, device=self._views.device) # [V, 3]
        angle = torch.tensor(deg).deg2rad().to(axis) # [V, 1]
        R_noise = get_rotation_from_axis_angle(axis=axis, angle=angle) # [V, 3, 3]
        c2ws[..., :3, :3] = R_noise @ self._views.cameras.c2w[..., :3, :3]
        return self._views

    def camera_translate_(self, offset: float = 0.2) -> PosedViews:
        c2ws = self._views.cameras.c2w
        dirs = get_random_sphere_sample(
            self._views.cameras.numel(),
            device=self._views.device,
        ).view(*self._views.cameras.shape, 3)
        c2ws[..., :3, 3] += dirs * offset
        return self._views

    def camera_zoom_(self, scale: float = 1.6) -> PosedViews:
        fxfycxcy = self._views.cameras.fxfycxcy
        fxfycxcy[..., :2] *= torch.where(torch.rand_like(fxfycxcy[..., :1]) > 0, scale, 1 / scale).float()
        fxfycxcy[..., :2].clamp_min_(1e-3)
        return self._views

    def camera_shuffle_(self) -> PosedViews:
        cameras = self._views.cameras[..., torch.randperm(self._views.num_views, device=self._views.device)]
        self._views.cameras.c2w.copy_(cameras.c2w)
        return self._views

    def image_gaussian_noise_(self, noise_std: float = 0.1) -> PosedViews:
        pixels = self._views.images.pixels
        pixels += torch.randn_like(pixels) * noise_std
        pixels.clamp_(0, 1)
        return self._views

    def image_patch_shuffle_(self, patch_size: int) -> PosedViews:
        pixels = self._views.images.pixels  # [..., V, C, H, W]
        pixels_flat = rearrange(
            pixels,
            '... (nh ph) (nw pw) -> ... (nh nw) ph pw',
            ph=patch_size,
            pw=patch_size,
        ) # [..., V, C, N, PH, PW]
        pixels_flat = pixels_flat[..., torch.randperm(pixels_flat.shape[-2], device=self._views.device), :, :]
        pixels.copy_(
            rearrange(
                pixels_flat,
                '... (nh nw) ph pw -> ... (nh ph) (nw pw)',
                nw=pixels.shape[-1] // patch_size,
            )
        )
        return self._views
