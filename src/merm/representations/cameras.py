from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
from einops import rearrange
from jaxtyping import Float32
from torch import Tensor

from merm.utils.tensor_dataclass import Float, TensorDataclass

from merm.representations.functional import lazy_meshgrid2D
from merm.representations.math import quat2rot, safe_normalize


@dataclass
class Cameras(TensorDataclass):

    '''
    Cameras class (COLMAP/OpenCV convention: forward +z, up -y, right +x).

    c2w: Tensor = Float[..., 4, 4]
    fxfycxcy: Tensor = Float[..., 4]
    '''

    c2w: Tensor = Float[..., 4, 4]
    fxfycxcy: Tensor = Float[..., 4]

    @property
    def forward(self) -> Float32[Tensor, "... 3"]:
        return self.c2w[..., :3, 2] # [..., 3]

    @property
    def up(self) -> Float32[Tensor, "... 3"]:
        return -self.c2w[..., :3, 1] # [..., 3]

    @property
    def right(self) -> Float32[Tensor, "... 3"]:
        return self.c2w[..., :3, 0] # [..., 3]

    @property
    def origin(self) -> Float32[Tensor, "... 3"]:
        return self.c2w[..., :3, 3] # [..., 3]

    def ray_canonical(self, *, width: int, height: int) -> Float32[Tensor, "... H W 3"]:
        XYs = lazy_meshgrid2D(height, width, device=self.device) # [H, W, 2]
        ray_d = torch.cat((
            (XYs + 0.5 - self.fxfycxcy[..., None, None, 2:]) / self.fxfycxcy[..., None, None, :2],
            torch.ones(*self.shape, height, width, 1, device=self.device),
        ), dim=-1) # [..., H, W, 3]
        return ray_d # [..., H, W, 3]

    def ray_embed(
        self,
        method: Literal['plucker', 'raw', 'residual_plucker', 'relative'],
        *,
        width: int,
        height: int,
    ) -> Float32[Tensor, "... C H W"]:
        ray_d = self.ray_canonical(width=width, height=height) # [..., H, W, 3]
        if method == 'relative':
            return rearrange(safe_normalize(ray_d), '... H W C -> ... C H W') # [..., H, W, 3]
        ray_d = (self.c2w[..., None, None, :3, :3] @ safe_normalize(ray_d).unsqueeze(-1)).squeeze(-1) # [..., H, W, 3]
        ray_o = self.c2w[..., None, None, :3, 3].expand_as(ray_d) # [..., H, W, 3]
        if method == 'residual_plucker':
            ray_d_center = ray_d[..., height//2:height//2+1, width//2:width//2+1, :] # [..., 1, 1, 3]
            o_cross_d = torch.cross(ray_o, ray_d - ray_d_center, dim=-1) # [..., H, W, 3]
            embedding = torch.cat((
                o_cross_d,
                ray_d - ray_d_center,
                ray_d_center.expand_as(ray_d),
            ), dim=-1) # [..., H, W, 9]
        elif method == 'plucker':
            o_cross_d = torch.cross(ray_o, ray_d, dim=-1) # [..., H, W, 3]
            embedding = torch.cat((o_cross_d, ray_d), dim=-1) # [..., H, W, 6]
        elif method == 'raw':
            embedding = torch.cat((ray_o, ray_d), dim=-1) # [..., H, W, 6]
        else:
            raise ValueError(method)
        return rearrange(embedding, '... H W C -> ... C H W')

    @classmethod
    def from_quaternion(
        cls,
        non_unit_quaternion: Float32[Tensor, "... 4"],
        *,
        translation: Float32[Tensor, "... 3"],
        fxfycxcy: Float32[Tensor, "... 4"],
    ) -> Cameras:
        quats = non_unit_quaternion # [..., 4]
        pad_1x4 = torch.tensor([0, 0, 0, 1], device=quats.device).expand_as(quats.unsqueeze(-2)) # [..., 1, 4]
        c2w_3x4 = torch.cat((quat2rot(quats), translation.unsqueeze(-1)), dim=-1) # [..., 3, 4]
        return Cameras(
            c2w=torch.cat((c2w_3x4, pad_1x4), dim=-2), # [..., 4, 4]
            fxfycxcy=fxfycxcy,
        )

    def rotate_by_quat(self, non_unit_quats: Float32[Tensor, "... 4"]) -> Cameras:
        return self.rotate_by_matrix(quat2rot(non_unit_quats))

    def rotate_by_matrix(self, rotation_matrix: Float32[Tensor, "... 3 3"]) -> Cameras:
        return Cameras(
            c2w=torch.cat((
                torch.cat((
                    rotation_matrix @ self.c2w[..., :3, :3], # [..., 3, 3]
                    rotation_matrix @ self.c2w[..., :3, 3:], # [..., 3, 1]
                ), dim=-1), # [..., 3, 4]
                self.c2w[..., 3:, :], # [..., 1, 4]
            ), dim=-2),
            fxfycxcy=self.fxfycxcy,
        )

    def get_relative_to(self, ref_cameras: Cameras) -> Cameras:
        R = ref_cameras.c2w[..., :3, :3]  # [..., 3, 3]
        T = ref_cameras.c2w[..., :3, 3:4] # [..., 3, 1]
        R_inv = R.transpose(-1, -2)
        T_inv = R_inv @ -T
        return Cameras(
            c2w=torch.cat((
                torch.cat((
                    R_inv @ self.c2w[..., :3, :3], # [..., 3, 3]
                    R_inv @ self.c2w[..., :3, 3:] + T_inv, # [..., 3, 1]
                ), dim=-1), # [..., 3, 4]
                self.c2w[..., 3:, :], # [..., 1, 4]
            ), dim=-2),
            fxfycxcy=self.fxfycxcy,
        )

    def get_intrinsic_matrix(self) -> Float32[Tensor, "... 3 3"]:
        zeros = torch.zeros_like(self.fxfycxcy[..., 0])
        return torch.stack((
            self.fxfycxcy[..., 0],
            zeros,
            self.fxfycxcy[..., 2],
            zeros,
            self.fxfycxcy[..., 1],
            self.fxfycxcy[..., 3],
            zeros,
            zeros,
            torch.ones_like(zeros),
        ), dim=-1).view(*self.shape, 3, 3)

    def get_view_matrix(self) -> Float32[Tensor, "... 4 4"]:
        R = self.c2w[..., :3, :3]              # 3 x 3
        T = self.c2w[..., :3, 3:4]             # 3 x 1
        R_inv = R.transpose(-1, -2)
        T_inv = R_inv @ -T
        viewmat = self.c2w.new_zeros(self.shape + (4, 4))
        viewmat[..., 3, 3] = 1.0               # homogenous
        viewmat[..., :3, :3] = R_inv
        viewmat[..., :3, 3:4] = T_inv
        return viewmat

    def get_projection_matrix(
        self,
        *,
        width: int,
        height: int,
        near: float = 0.01,
        far: float = 100.0,
    ) -> Float32[Tensor, "... 4 4"]:
        P = self.c2w.new_zeros(self.shape + (4, 4))
        t = self.fxfycxcy[..., 3] * (near / self.fxfycxcy[..., 1])
        b = (self.fxfycxcy[..., 3] - height) * (near / self.fxfycxcy[..., 1])
        r = self.fxfycxcy[..., 2] * (near / self.fxfycxcy[..., 0])
        l = (self.fxfycxcy[..., 2] - width) * (near / self.fxfycxcy[..., 0])  # noqa: E741
        n = near
        f = far
        P[..., 0, 0] = 2 * n / (r - l)
        P[..., 0, 2] = (r + l) / (r - l)
        P[..., 1, 1] = 2 * n / (t - b)
        P[..., 1, 2] = (t + b) / (t - b)
        P[..., 2, 2] = (f + n) / (f - n)
        P[..., 2, 3] = -2 * f * n / (f - n)
        P[..., 3, 2] = 1.0
        return P
