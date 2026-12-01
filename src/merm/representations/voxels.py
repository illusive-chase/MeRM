from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import NoReturn, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import trimesh
from einops import rearrange, repeat
from jaxtyping import Bool as Boolean, Float32, Int64
from torch import Tensor

from merm.utils.decorator import cache
from merm.utils.tensor_dataclass import Bool, Float, Size, TensorDataclass

from merm.representations.cameras import Cameras
from merm.representations.images import RGBImages
from merm.representations.metrics import BaseMetrics
from merm.representations.posed_views import PosedViews
from merm.representations.math import safe_normalize


def _voxel_edge_mask(
    hit_code: Tensor,
    hit_nrm: Tensor,
    mask: Tensor,
    *,
    thickness: int,
) -> Tensor:
    same = lambda a, b: (hit_code[a] == hit_code[b]) & (hit_nrm[a] == hit_nrm[b])
    edge = torch.zeros_like(mask)
    for a, b in (
        ((slice(None), slice(None, -1)), (slice(None), slice(1, None))),
        ((slice(None, -1), slice(None)), (slice(1, None), slice(None))),
    ):
        is_edge = (mask[a] != mask[b]) | (mask[a] & mask[b] & ~same(a, b))
        edge[a] |= is_edge
        edge[b] |= is_edge
    if thickness > 1:
        k = 2 * (thickness // 2) + 1
        edge = F.max_pool2d(edge.float()[None, None], k, 1, k // 2).squeeze(0).squeeze(0).bool()
    return edge


@cache(maxsize=8)
def _cached_ray_intersections(v_res: int, r_res: int, device: torch.device) -> Tuple[Tensor, Tensor, Tensor]:
    voxels = Voxels.from_data(
        torch.empty((v_res, v_res, v_res), dtype=torch.bool),
        bound=0.5,
    ).to(device)
    cameras = Cameras(
        c2w=torch.tensor([
            [ 0.7071,  0.4082, -0.5774,  1.3000],
            [ 0.7071, -0.4082,  0.5774, -1.3000],
            [ 0.0000, -0.8165, -0.5774,  1.2000],
            [ 0.0000,  0.0000,  0.0000,  1.0000],
        ], dtype=torch.float32),
        fxfycxcy=torch.tensor([r_res * 1.2, r_res * 1.2, r_res / 2, r_res / 2], dtype=torch.float32),
    ).to(device)
    rays = cameras.ray_embed('raw', width=r_res, height=r_res).permute(1, 2, 0) # [6, H, W] -> [H, W, 6]
    inds, nrms, valid = voxels.query_ray_intersections(
        ray_origins=rays[..., :3].reshape(-1, 3),
        ray_directions=rays[..., 3:].reshape(-1, 3),
    )
    return inds, nrms, valid

@dataclass
class VoxelMetrics(BaseMetrics):
    l1: Optional[Tensor] = Float[...]
    mse: Optional[Tensor] = Float[...]
    bce: Optional[Tensor] = Float[...]
    iou: Optional[Tensor] = Float[...]
    acc: Optional[Tensor] = Float[...]
    recall: Optional[Tensor] = Float[...]
    f1: Optional[Tensor] = Float[...]


@dataclass
class Voxels(TensorDataclass):
    resolution: int = Size.Dynamic
    occupancies: Tensor = Bool[..., resolution, resolution, resolution]
    min_bounds: Tensor = Float[..., 3]
    max_bounds: Tensor = Float[..., 3]
    probabilities: Optional[Tensor] = Float[..., resolution, resolution, resolution]

    @classmethod
    def from_npy_file(cls, npy_file: Path, *, bound: float = 0.5) -> Voxels:
        data = torch.from_numpy(np.load(npy_file))
        assert data.dtype == torch.bool
        assert data.ndim == 3
        return Voxels(
            occupancies=data,
            min_bounds=torch.full((3,), -bound, dtype=torch.float32, device=data.device),
            max_bounds=torch.full((3,), bound, dtype=torch.float32, device=data.device),
        )

    @classmethod
    def from_points(cls, points: Float32[Tensor, "... N 4"], *, resolution: int, bound: float = 0.5) -> Voxels:
        results = []
        normalized = torch.floor((points[..., :3].flatten(0, -3) + bound) * resolution / (2 * bound)).long() # [B, N, 3]
        valid = points[..., 3].flatten(0, -2) > 0.5 # [B, N]
        valid = valid & ((normalized >= 0) & (normalized < resolution)).all(-1) # [B, N]
        for local_points, local_valid in zip(normalized, valid):
            occupancies = torch.zeros(resolution, resolution, resolution, dtype=torch.bool, device=points.device)
            occupancies[local_points[local_valid, 2], local_points[local_valid, 1], local_points[local_valid, 0]] = True
            results.append(occupancies)
        return Voxels.from_data(torch.stack(results, dim=0).unflatten(0, points.shape[:-2]), bound=bound)

    @classmethod
    def from_data(cls, data: Float32[Tensor, "... R R R"], *, bound: float = 0.5) -> Voxels:
        if data.dtype != torch.bool:
            probabilities = data.float()
            data = data > 0.5
        else:
            probabilities = None
        return Voxels(
            occupancies=data,
            min_bounds=torch.full((*data.shape[:-3], 3), -bound, dtype=torch.float32, device=data.device),
            max_bounds=torch.full((*data.shape[:-3], 3), bound, dtype=torch.float32, device=data.device),
            probabilities=probabilities,
        )

    @classmethod
    def from_mesh_file(
        cls,
        mesh_file: Path,
        *,
        bound: float = 0.5,
        strict: bool = False,
        resolution: int = 64,
        num_samples: int = 100_000,
    ) -> Voxels:
        assert mesh_file.exists()
        mesh = trimesh.load_mesh(mesh_file, process=False)
        if strict:
            assert not mesh.is_empty
        elif mesh.is_empty:
            warnings.warn(f'Mesh {mesh_file} is empty')
            return Voxels(
                occupancies=torch.zeros(resolution, resolution, resolution, dtype=torch.bool),
                min_bounds=torch.full((3,), -bound, dtype=torch.float32),
                max_bounds=torch.full((3,), bound, dtype=torch.float32),
            )

        vertices = mesh.vertices
        min_coords = vertices.min(axis=0)
        max_coords = vertices.max(axis=0)

        eps = 1e-5 * bound
        within_range = (
            (min_coords[0] >= -bound - eps and max_coords[0] <= bound + eps) and
            (min_coords[1] >= -bound - eps and max_coords[1] <= bound + eps) and
            (min_coords[2] >= -bound - eps and max_coords[2] <= bound + eps)
        )
        if strict:
            assert within_range
        elif not within_range:
            warnings.warn(
                f'Mesh {mesh_file} out of range {bound}: '
                f'min={min_coords.tolist()}, max={max_coords.tolist()}'
            )

        pts, _ = trimesh.sample.sample_surface(mesh, num_samples)
        pts = torch.from_numpy(pts).float()
        voxel_size = 2 * bound / resolution
        indices = ((pts + bound) / voxel_size).floor().long().clamp(0, resolution - 1) # [S, 3]
        voxel = torch.zeros((resolution, resolution, resolution), dtype=torch.uint8)
        code = indices[:, 2] * (resolution * resolution) + indices[:, 1] * resolution + indices[:, 0]
        voxel.view(-1).scatter_(0, code, 1)

        return Voxels(
            occupancies=voxel > 0,
            min_bounds=torch.full((3,), -bound, dtype=torch.float32),
            max_bounds=torch.full((3,), bound, dtype=torch.float32),
        )

    @staticmethod
    def get_positions(
        resolution: int,
        *,
        device: Optional[torch.device] = None,
    ) -> Float32[Tensor, "R R R 3"]:
        rng = torch.linspace(-1.0, 1.0, resolution, device=device)
        Zs, Ys, Xs = torch.meshgrid(rng, rng, rng, indexing='ij') # [R, R, R]
        return torch.stack((Xs, Ys, Zs), dim=-1) # [R, R, R, 3]

    @staticmethod
    def get_positional_embeddings(
        resolution: int,
        *,
        dim: int,
        device: Optional[torch.device] = None,
        min_log_freq: float = 0.0,
        max_log_freq: float = 6.0,
    ) -> Float32[Tensor, "D R R R"]:
        local_dim = (dim + 5) // 6
        XYZs = torch.pi * Voxels.get_positions(resolution, device=device) # [R, R, R, 3]
        freqs = torch.linspace(min_log_freq, max_log_freq, local_dim, device=device).exp() # [LD]

        emb = XYZs[..., None] * freqs[None, None, None, :] # [R, R, R, 3, LD]
        emb = emb.flatten(-2, -1).permute(3, 0, 1, 2) # [3*LD, R, R, R]
        return torch.cat((emb.sin(), emb.cos()))[:dim] # [D, R, R, R]

    def resample_to(self, target_resolution: int) -> Voxels:
        if target_resolution > self.resolution:
            return self.upsample_to(target_resolution)
        return self.downsample_to(target_resolution)

    def upsample_to(self, target_resolution: int) -> Voxels:
        assert target_resolution % self.resolution == 0
        patch_size = target_resolution // self.resolution
        assert patch_size > 0
        if patch_size == 1:
            return self.clone()
        probabilities = self.occupancies.float() if self.probabilities is None else self.probabilities
        upsampled_probabilities = repeat(
            probabilities,
            '... r1 r2 r3 -> ... (r1 p1) (r2 p2) (r3 p3)',
            p1=patch_size, p2=patch_size, p3=patch_size,
        ) # [..., R, R, R]
        return Voxels(
            occupancies=upsampled_probabilities > 0.5,
            min_bounds=self.min_bounds,
            max_bounds=self.max_bounds,
            probabilities=upsampled_probabilities,
        )

    def downsample_to(self, target_resolution: int) -> Voxels:
        assert self.resolution % target_resolution == 0
        patch_size = self.resolution // target_resolution
        assert patch_size > 0
        if patch_size == 1:
            return self.clone()
        probabilities = self.occupancies.float() if self.probabilities is None else self.probabilities
        downsampled_probabilities = 1 - rearrange(
            1 - probabilities,
            '... (r1 p1) (r2 p2) (r3 p3) -> ... r1 r2 r3 (p1 p2 p3)',
            p1=patch_size, p2=patch_size, p3=patch_size,
            r1=target_resolution, r2=target_resolution, r3=target_resolution,
        ).prod(-1) # [..., R, R, R]
        return Voxels(
            occupancies=downsampled_probabilities > 0.5,
            min_bounds=self.min_bounds,
            max_bounds=self.max_bounds,
            probabilities=downsampled_probabilities,
        )

    @torch.no_grad()
    def rendered(self, *, resolution: int = 800) -> RGBImages:
        inds, nrms, valid = _cached_ray_intersections(self.resolution, resolution, self.device)
        inds = inds.view(resolution, resolution, 3 * self.resolution, 3) # [H, W, 3R, 3]
        codes = (inds * (self.resolution ** torch.arange(3, device=self.device))).sum(-1) # [H, W, 3R]
        nrms = nrms.view(resolution, resolution, 3 * self.resolution) # [H, W, 3R]
        valid = valid.view(resolution, resolution, 3 * self.resolution) # [H, W, 3R]
        queries = (
            valid &
            self.occupancies.flatten(-3, -1)[..., codes.flatten()].reshape(*self.shape, *valid.shape)
        ).int().max(-1, keepdim=True) # [..., H, W, 3R] -> [..., H, W, 1]
        hit_nrms = torch.where(
            queries.values > 0, # [..., H, W, 1]
            nrms.expand(*queries.values.shape[:-1], -1).gather(dim=-1, index=queries.indices), # [..., H, W, 1]
            -1,
        ).squeeze(-1) # [..., H, W, 1] -> [..., H, W]
        colormap = torch.tensor([
            [0.3, 0.3, 0.3],
            [0.6, 0.6, 0.6],
            [0.9, 0.9, 0.9],
            [1.0, 1.0, 1.0],
        ], dtype=torch.float32, device=self.device) # [4, 3]
        colors = colormap[hit_nrms.flatten()].reshape(*hit_nrms.shape, 3) # [..., H, W, 3]
        return RGBImages(pixels=rearrange(colors, '... h w c -> ... c h w'))

    @torch.no_grad()
    def query_ray_intersections(
        self,
        ray_origins: Float32[Tensor, "N 3"],
        ray_directions: Float32[Tensor, "N 3"],
    ) -> Tuple[Int64[Tensor, "... N 3R 3"], Int64[Tensor, "... N 3R"], Boolean[Tensor, "... N 3R"]]:
        N: int = ray_origins.shape[0]
        R: int = self.resolution
        assert ray_origins.shape == ray_directions.shape == (N, 3)
        scale = (self.max_bounds - self.min_bounds).unsqueeze(-2)  # [..., 1, 3]
        ndc_ray_origins = (ray_origins - self.min_bounds.unsqueeze(-2)) / scale# [..., N, 3]
        ndc_ray_directions = safe_normalize(ray_directions) / scale # [..., N, 3]
        three_d_permutation = ndc_ray_directions.abs().argsort(-1, descending=True) # [..., N, 3]
        ndc_ray_origins = ndc_ray_origins.gather(dim=-1, index=three_d_permutation) # [..., N, 3]
        ndc_ray_directions = ndc_ray_directions.gather(dim=-1, index=three_d_permutation) # [..., N, 3]
        main_ts = (
            (torch.linspace(0, 1, R + 1, device=self.device) - ndc_ray_origins[..., 0:1]) /
            ndc_ray_directions[..., 0:1]
        ) # [..., N, R+1]
        hits = (
            ndc_ray_origins[..., 1:, None] +
            ndc_ray_directions[..., 1:, None] * main_ts.unsqueeze(-2)
        ) # [..., N, 2, R+1]
        hit_inds = (hits * R).floor().long() # [..., N, 2, R+1]
        bounds = (hit_inds[..., :-1] + hit_inds[..., 1:] + 1) / (2 * R) # [..., N, 2, R+1]
        secondary_ts = (bounds - ndc_ray_origins[..., 1:, None]) / ndc_ray_directions[..., 1:, None] # [..., N, 2, R+1]
        secondary_ts = torch.where(hit_inds[..., :-1] == hit_inds[..., 1:], -1.0, secondary_ts) # [..., N, 2, R+1]
        all_ts = torch.cat((main_ts, secondary_ts.flatten(-2, -1)), dim=-1) # [..., N, 3R+1]
        all_nrms = torch.cat((
            three_d_permutation[..., 0:1].expand_as(main_ts),
            three_d_permutation[..., 1:2].expand_as(secondary_ts[..., 0, :]),
            three_d_permutation[..., 2:3].expand_as(secondary_ts[..., 1, :]),
        ), dim=-1) # [..., N, 3R+1]

        t_min = -ndc_ray_origins / ndc_ray_directions # [..., N, 3]
        t_max = (1 - ndc_ray_origins) / ndc_ray_directions # [..., N, 3]
        t_enter_max = torch.minimum(t_min, t_max).max(-1).values # [..., N]
        t_exit_min = torch.maximum(t_min, t_max).min(-1).values # [..., N]
        valid = (t_enter_max.unsqueeze(-1) <= all_ts) & (all_ts <= t_exit_min.unsqueeze(-1)) # [..., N, 3R+1]
        valid_ts = torch.where(valid, all_ts, torch.inf) # [..., N, 3R+1]
        valid_ts, ts_sorted_indices = valid_ts.sort(dim=-1) # [..., N, 3R+1]
        fine_hits = (
            ray_origins.unsqueeze(-2) +
            safe_normalize(ray_directions).unsqueeze(-2) * valid_ts.unsqueeze(-1)
        ).clip(self.min_bounds[..., None, None, :], self.max_bounds[..., None, None, :]) # [..., N, 3R+1, 3]
        fine_hits = fine_hits.nan_to_num(0.0)
        fine_nrms = all_nrms.gather(dim=-1, index=ts_sorted_indices) # [..., N, 3R+1]
        fine_valid = valid.gather(dim=-1, index=ts_sorted_indices) # [..., N, 3R+1]

        centers = (fine_hits[..., :-1, :] + fine_hits[..., 1:, :]) / 2 # [..., N, 3R, 3]
        centers = (centers - self.min_bounds[..., None, None, :]) / scale.unsqueeze(-2) # [..., N, 3R, 3]
        center_inds = (centers * R).floor().clamp(0, R - 1).long() # [..., N, 3R, 3]
        return center_inds, fine_nrms[..., :-1], fine_valid[..., :-1] & fine_valid[..., 1:]

    @torch.no_grad()
    def compute_certainties(
        self,
        ray_origins: Float32[Tensor, "N 3"],
        ray_directions: Float32[Tensor, "N 3"],
    ) -> Voxels:
        inds, _, valid = self.query_ray_intersections(ray_origins, ray_directions) # [..., N, 3R, 3], [..., N, 3R]
        codes = (inds * (self.resolution ** torch.arange(3, device=self.device))).sum(-1) # [..., N, 3R]
        N = ray_origins.shape[0]
        queries = (
            valid &
            repeat(self.occupancies, '... x y z -> ... n (x y z)', n=N).gather(dim=-1, index=codes) # [..., N, 3R]
        ).int().max(-1, keepdim=True) # [..., N, 3R] -> [..., N, 1]
        visible_mask = torch.where(
            queries.values > 0, # [..., N, 1]
            torch.arange(valid.shape[-1], device=self.device) <= queries.indices, # [..., N, 3R]
            valid,
        ) # [..., N, 3R]
        certainties = torch.zeros_like(self.occupancies.flatten(-3, -1), dtype=torch.uint8) # [..., R * R * R]
        certainties = certainties.scatter_reduce(
            dim=-1,
            index=codes.flatten(-2, -1),
            src=visible_mask.flatten(-2, -1).byte(),
            reduce='amax',
        ).view_as(self.occupancies) # [..., R, R, R]
        return self.replace(occupancies=certainties > 0)

    def transpose(self) -> Voxels:
        return self.replace(
            occupancies=rearrange(self.occupancies, '... x y z -> ... z y x').contiguous(),
            probabilities=(
                rearrange(self.probabilities, '... x y z -> ... z y x').contiguous()
                if self.probabilities is not None
                else None
            ),
        )

    @torch.no_grad()
    def eval_with(
        self,
        target: Voxels,
        *,
        l1: bool = True,
        mse: bool = True,
        bce: bool = True,
        iou: bool = True,
        acc: bool = True,
        recall: bool = True,
        f1: bool = True,
        certainty: Optional[Voxels] = None,
    ) -> VoxelMetrics:
        if certainty is not None:
            return self.replace(occupancies=self.occupancies & certainty.occupancies).eval_with(
                target.replace(occupancies=target.occupancies & certainty.occupancies),
                l1=l1,
                mse=mse,
                iou=iou,
                acc=acc,
                recall=recall,
                f1=f1,
            )
        assert self.occupancies.shape == target.occupancies.shape
        if l1:
            assert self.probabilities is not None
            l1_value = (self.probabilities - target.occupancies.float()).abs().mean((-1, -2, -3))
        else:
            l1_value = None

        if mse:
            assert self.probabilities is not None
            mse_value = (self.probabilities - target.occupancies.float()).square().mean((-1, -2, -3))
        else:
            mse_value = None

        if bce:
            assert self.probabilities is not None
            logits = self.probabilities.float().logit(eps=1e-6).clamp(-10, 10).type(self.probabilities.dtype)
            bce_value = F.binary_cross_entropy_with_logits(
                logits,
                target.occupancies.float(),
                reduction='none',
            ).mean((-1, -2, -3))
        else:
            bce_value = None

        if iou:
            iou_value = (
                (self.occupancies & target.occupancies).long().sum((-1, -2, -3)) /
                (self.occupancies | target.occupancies).long().sum((-1, -2, -3)).clamp_min(1)
            )
        else:
            iou_value = None

        if acc or f1:
            acc_value = (
                (self.occupancies & target.occupancies).long().sum((-1, -2, -3)) /
                self.occupancies.long().sum((-1, -2, -3)).clamp_min(1)
            )
        else:
            acc_value = None

        if recall or f1:
            recall_value = (
                (self.occupancies & target.occupancies).long().sum((-1, -2, -3)) /
                target.occupancies.long().sum((-1, -2, -3)).clamp_min(1)
            )
        else:
            recall_value = None

        if f1:
            f1_value = 2 * acc_value * recall_value / (acc_value + recall_value).clamp_min(1)
        else:
            f1_value = None

        return VoxelMetrics(
            l1=l1_value,
            mse=mse_value,
            bce=bce_value,
            iou=iou_value,
            acc=acc_value if acc else None,
            recall=recall_value if recall else None,
            f1=f1_value,
        )



@dataclass
class MultiViewVoxels(TensorDataclass):
    voxels: Voxels = Voxels[...]
    views: PosedViews = PosedViews[...]


    @torch.no_grad()
    def compute_certainties(self) -> Voxels:
        certainties = []
        for voxel, view in zip(self.voxels.flatten(), self.views.flatten()):
            rays = rearrange(
                view.cameras.ray_embed('raw', width=view.images.width, height=view.images.height), # [V, 6, H, W]
                'v c h w -> (v h w) c',
            ) # [V * H * W, 6]
            certainties.append(voxel.compute_certainties(rays[..., :3], rays[..., 3:]).occupancies)
        return self.voxels.replace(occupancies=torch.stack(certainties, dim=0).view_as(self.voxels.occupancies))

    @torch.no_grad()
    def rendered(
        self,
        x_color: Tuple[float, float, float] = (0.3, 0.3, 0.3),
        y_color: Tuple[float, float, float] = (0.6, 0.6, 0.6),
        z_color: Tuple[float, float, float] = (0.9, 0.9, 0.9),
        bg_color: Tuple[float, float, float] = (1.0, 1.0, 1.0),
        wireframe: bool = False,
        edge_thickness: int = 2,
    ) -> RGBImages:
        W, H = self.views.images.width, self.views.images.height
        R = self.voxels.resolution
        rays = rearrange(
            self.views.cameras.ray_embed('raw', width=W, height=H),
            '... c h w -> ... (h w) c',
        ).reshape(-1, self.views.num_views, H * W, 6) # [B, V, H * W, 6]
        voxels = self.voxels.flatten() # [B]
        results = []
        colormap = torch.tensor([
            x_color,
            y_color,
            z_color,
            bg_color
        ], dtype=torch.float32, device=self.device).t() # [4, 3] -> [3, 4]
        for i in range(voxels.shape[0]):
            for j in range(self.views.num_views):
                inds_lst = []
                nrms_lst = []
                valid_list = []
                for b in range(0, rays.shape[-2], 4096):
                    inds, nrms, valid = voxels[i].query_ray_intersections(
                        ray_origins=rays[i, j, b:b+4096, :3],
                        ray_directions=rays[i, j, b:b+4096, 3:],
                    )
                    inds_lst.append(inds)
                    nrms_lst.append(nrms)
                    valid_list.append(valid)
                inds = torch.cat(inds_lst, dim=0) # [H * W, 3 * R, 3]
                nrms = torch.cat(nrms_lst, dim=0) # [H * W, 3 * R]
                valid = torch.cat(valid_list, dim=0) # [H * W, 3 * R]
                del inds_lst, nrms_lst, valid_list

                inds = inds.view(H, W, 3 * R, 3) # [H, W, 3R, 3]
                codes = (inds * (R ** torch.arange(3, device=self.device))).sum(-1) # [H, W, 3R]
                nrms = nrms.view(H, W, 3 * R) # [H, W, 3R]
                valid = valid.view(H, W, 3 * R) # [H, W, 3R]
                queries = (
                    valid &
                    voxels[i].occupancies.flatten()[codes.flatten()].reshape(*valid.shape)
                ).int().max(-1, keepdim=True) # [H, W, 3R] -> [H, W, 1]
                hit_nrms = torch.where(
                    queries.values > 0, # [H, W, 1]
                    nrms.gather(dim=-1, index=queries.indices), # [H, W, 1]
                    -1,
                ).squeeze(-1) # [H, W, 1] -> [H, W]
                colors = colormap[:, hit_nrms.flatten()].reshape(3, H, W) # [3, H, W]
                if wireframe:
                    hit_code = codes.gather(dim=-1, index=queries.indices).squeeze(-1) # [H, W]
                    hit_nrm = nrms.gather(dim=-1, index=queries.indices).squeeze(-1) # [H, W]
                    mask = queries.values.squeeze(-1) > 0 # [H, W]
                    edge = _voxel_edge_mask(hit_code, hit_nrm, mask, thickness=edge_thickness)
                    colors = torch.where(edge[None], colors.new_zeros(()), colors)
                results.append(colors)
        return RGBImages(pixels=torch.stack(results).unflatten(0, self.views.cameras.shape))
