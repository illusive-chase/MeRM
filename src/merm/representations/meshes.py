from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Literal, NoReturn, Optional

import numpy as np
from merm.utils.lazy import LazyModule
dr = LazyModule('nvdiffrast.torch')
import torch
import trimesh
from einops import rearrange, repeat
from jaxtyping import Float32, Int64
from torch import Tensor

from merm.utils.tensor_dataclass import Float, Long, Size, TensorDataclass

from merm.representations.cameras import Cameras
from merm.representations.images import RGBImages
from merm.representations.metrics import BaseMetrics
from merm.representations.posed_views import PosedViews
from merm.representations.voxels import Voxels
from merm.representations.functional import lazy_meshgrid2D, resample
from merm.representations.math import safe_normalize
from merm.representations.visual import alpha_blend, colorize


@dataclass
class Meshes(TensorDataclass):

    num_vertices: int = Size.Dynamic
    num_faces: int = Size.Dynamic

    vertices: Tensor = Float[num_vertices, 3]
    faces: Tensor = Long[num_faces, 3]
    vertex_normals: Optional[Tensor] = Float[num_vertices, 3]
    face_normals: Optional[Tensor] = Float[num_faces, 3]

    vertex_indices: Tensor = Long[..., 2]
    face_indices: Tensor = Long[..., 2]

    @property
    def is_empty(self) -> bool:
        return self.num_faces == 0

    @classmethod
    def from_file(cls, file_path: Path) -> Meshes:
        mesh = trimesh.load_mesh(file_path, process=False)
        return cls(
            vertices=torch.from_numpy(mesh.vertices).float(),
            faces=torch.from_numpy(mesh.faces).long(),
            vertex_indices=torch.tensor([0, mesh.vertices.shape[0]], dtype=torch.long),
            face_indices=torch.tensor([0, mesh.faces.shape[0]], dtype=torch.long),
        )

    @classmethod
    def from_data(cls, *, vertices: Float32[Tensor, "V 3"], faces: Int64[Tensor, "F 3"]) -> Meshes:
        return cls(
            vertices=vertices.float(),
            faces=faces.long(),
            vertex_indices=torch.tensor([0, vertices.shape[0]], dtype=torch.long, device=vertices.device),
            face_indices=torch.tensor([0, faces.shape[0]], dtype=torch.long, device=faces.device),
        )

    @classmethod
    def stack(cls, meshes: Iterable[Meshes], *, dim: int) -> Meshes:
        meshes = list(meshes)
        assert len(meshes) > 0
        has_vertex_normals = meshes[0].vertex_normals is not None
        has_face_normals = meshes[0].face_normals is not None
        device = meshes[0].device
        assert all((m.vertex_normals is not None) == has_vertex_normals for m in meshes)
        assert all((m.face_normals is not None) == has_face_normals for m in meshes)
        assert all(m.device == device for m in meshes)
        if not all(m.shape == () for m in meshes):
            raise NotImplementedError('only unbatched meshes can be stacked')
        vertex_ranges = torch.tensor([0] + [m.num_vertices for m in meshes], dtype=torch.long, device=device).cumsum(0)
        face_ranges = torch.tensor([0] + [m.num_faces for m in meshes], dtype=torch.long, device=device).cumsum(0)
        return cls(
            vertices=torch.cat([m.vertices for m in meshes], dim=0),
            faces=torch.cat([m.faces + offset for m, offset in zip(meshes, vertex_ranges[:-1])], dim=0),
            vertex_normals=torch.cat([m.vertex_normals for m in meshes], dim=0) if has_vertex_normals else None,
            face_normals=torch.cat([m.face_normals for m in meshes], dim=0) if has_face_normals else None,
            vertex_indices=torch.stack((vertex_ranges[:-1], vertex_ranges[1:]), dim=-1),
            face_indices=torch.stack((face_ranges[:-1], face_ranges[1:]), dim=-1),
        )

    def with_face_normals(self) -> Meshes:
        return self.replace(
            face_normals=safe_normalize(torch.cross(
                self.vertices[self.faces[..., 1]] - self.vertices[self.faces[..., 0]],
                self.vertices[self.faces[..., 2]] - self.vertices[self.faces[..., 1]],
                dim=-1,
            ), eps=1e-12),
        )

    def export(self, path: Path) -> None:
        assert path.suffix in ['.ply', '.obj', '.glb'], f'Invalid file suffix: {path.suffix}'
        path.parent.mkdir(parents=True, exist_ok=True)
        trimesh.Trimesh(
            vertices=self.vertices.detach().cpu().numpy(),
            faces=self.faces.detach().cpu().numpy(),
            process=False,
        ).export(path)


    def eval_with(
        self,
        target: Meshes,
        *,
        cd: bool = True,
        f1: bool = True,
        threshold: float = 0.005,
        num_samples: Optional[int] = None,
        cameras: Optional[Cameras] = None,
        visibility_resolution: int = 512,
    ) -> MeshMetrics:
        assert self.shape == target.shape
        assert cd or f1
        from merm.losses import ChamferDistanceFscoreMetric
        metric = ChamferDistanceFscoreMetric(
            target_num_points=num_samples,
            threshold=threshold,
            visibility_resolution=visibility_resolution,
        )
        flat_self = self.flatten()
        flat_target = target.flatten()
        if cameras is not None:
            assert cameras.shape[:-1] == self.shape, (cameras.shape, self.shape)
            flat_cameras = cameras.reshape(flat_self.shape[0], cameras.shape[-1])
        else:
            flat_cameras = None
        cd_list = []
        f1_list = []
        for i, (a, b) in enumerate(zip(flat_self, flat_target)):
            if a.is_empty:
                cd_value = torch.tensor(torch.inf, device=a.device)
                f1_value = torch.tensor(0.0, device=a.device)
            else:
                cam = flat_cameras[i] if flat_cameras is not None else None
                cd_value, f1_value = metric(a, b, a_cameras=cam, b_cameras=cam)
            if cd:
                cd_list.append(cd_value)
            if f1:
                f1_list.append(f1_value)
        return MeshMetrics(
            cd=torch.stack(cd_list, dim=0) if cd else None,
            f1=torch.stack(f1_list, dim=0) if f1 else None,
        ).view(*self.shape)

@dataclass
class GeometryMetrics(BaseMetrics):
    normal_mae: Optional[Tensor] = Float[...]
    normal_psnr: Optional[Tensor] = Float[...]
    normal_ssim: Optional[Tensor] = Float[...]
    normal_lpips: Optional[Tensor] = Float[...]
    depth_absrel: Optional[Tensor] = Float[...]
    depth_acc: Optional[Tensor] = Float[...]
    mask_iou: Optional[Tensor] = Float[...]

@dataclass
class MeshMetrics(BaseMetrics):
    cd: Optional[Tensor] = Float[...]
    f1: Optional[Tensor] = Float[...]

@dataclass
class MultiViewMeshMetrics(BaseMetrics):
    mesh: MeshMetrics = MeshMetrics[...]
    rendering: GeometryMetrics = GeometryMetrics[...]

@dataclass
class GeometryImages(TensorDataclass):
    width: int = Size.Dynamic
    height: int = Size.Dynamic
    depths: Tensor = Float[..., height, width, 3]
    normals: Tensor = Float[..., height, width, 3]
    masks: Tensor = Float[..., height, width, 1]

    @property
    def binary_masks(self) -> Tensor:
        return (self.depths[..., 2:] > 1e-10).float()

    def export(self, npz_file: Path, *, compressed: bool = False) -> None:
        assert npz_file.suffix == '.npz'
        depths = self.depths.detach()
        normals = self.normals.detach()
        masks = self.masks.detach()
        if compressed:
            normals = normals.half()
            masks = masks.half()
        export_data = {
            'depths': depths.cpu().numpy(),
            'normals': normals.cpu().numpy(),
            'masks': masks.cpu().numpy(),
        }
        if compressed:
            return np.savez_compressed(npz_file, **export_data)
        return np.savez(npz_file, **export_data)

    @classmethod
    def from_file(cls, npz_file: Path) -> GeometryImages:
        data = np.load(npz_file)
        return GeometryImages(
            depths=torch.from_numpy(data['depths']).float(),
            normals=torch.from_numpy(data['normals']).float(),
            masks=torch.from_numpy(data['masks']).float(),
        )

    @classmethod
    def from_canonical_data(
        cls,
        depths: Float32[Tensor, "... H W 1"],
        canonical_normals: Float32[Tensor, "... H W 3"],
        masks: Float32[Tensor, "... H W 1"],
        cameras: Cameras,
    ) -> GeometryImages:
        height, width = depths.shape[-3:-1]
        XYs = lazy_meshgrid2D(height, width, device=depths.device) # [H, W, 2]
        fxfycxcy = cameras.fxfycxcy[..., None, None, :] # [..., 1, 1, 4]
        xys = (XYs + 0.5 - fxfycxcy[..., 2:]) / fxfycxcy[..., :2] # [..., H, W, 2]
        points = torch.cat([xys.type(depths.dtype) * depths, depths], dim=-1) # [..., H, W, 3]
        normals = torch.einsum('... i j, ... h w j -> ... h w i', cameras.c2w[..., :3, :3], canonical_normals)
        return GeometryImages(
            depths=points,
            normals=safe_normalize(normals),
            masks=masks,
        )

    def relative_to(self, cameras: Cameras) -> GeometryImages:
        c2w = cameras.c2w[..., :3, :3].expand(*self.shape, 3, 3) # [..., 3, 3]
        normals = torch.einsum('... j i, ... h w j -> ... h w i', c2w, self.normals)
        return GeometryImages(
            depths=self.depths,
            normals=safe_normalize(normals),
            masks=self.masks,
        )

    def crop(self, *, x0: int, y0: int, x1: int, y1: int) -> GeometryImages:
        return GeometryImages(
            depths=self.depths[..., y0:y1, x0:x1, :],
            normals=self.normals[..., y0:y1, x0:x1, :],
            masks=self.masks[..., y0:y1, x0:x1, :],
        )

    def resize(self, *, width: int, height: int) -> GeometryImages:
        return GeometryImages(
            depths=resample(self.depths, '... h w c -> ... hh ww c', hh=height, ww=width, nearest=True),
            normals=resample(self.normals, '... h w c -> ... hh ww c', hh=height, ww=width, nearest=True),
            masks=resample(self.masks, '... h w c -> ... hh ww c', hh=height, ww=width, nearest=True),
        )

    @torch.no_grad()
    def eval_with(
        self,
        target: GeometryImages,
        *,
        normal_mae: bool = True,
        normal_psnr: bool = True,
        normal_ssim: bool = True,
        normal_lpips: bool = True,
        depth_absrel: bool = True,
        depth_acc: bool = True,
        mask_iou: bool = True,
    ) -> GeometryMetrics:
        assert self.shape == target.shape
        a = self.flatten()
        b = target.flatten()
        target_mask = (a.binary_masks * b.binary_masks).squeeze(-1) # [B, H, W]

        normal_mae_value = None
        if normal_mae:
            normal_mae_value = (a.normals * b.normals).sum(-1).clamp(-1, 1).acos().rad2deg() # [B, H, W]
            normal_mae_value = (
                (normal_mae_value * target_mask).sum([-1, -2]) /
                target_mask.sum([-1, -2]).clamp_min(1)
            ) # [B]

        depth_absrel_value = None
        if depth_absrel:
            depth_absrel_value = (a.depths[..., 2] - b.depths[..., 2]).abs() / b.depths[..., 2].clamp_min(1e-8)
            depth_absrel_value = (
                (depth_absrel_value * target_mask).sum([-1, -2]) /
                target_mask.sum([-1, -2]).clamp_min(1)
            ) # [B]

        depth_acc_value = None
        if depth_acc:
            depth_acc_value = (torch.maximum(
                a.depths[..., 2] / b.depths[..., 2].clamp_min(1e-8),
                b.depths[..., 2] / a.depths[..., 2].clamp_min(1e-8),
            ) < 1.25).float() # [B, H, W]
            depth_acc_value = (
                (depth_acc_value * target_mask).sum([-1, -2]) /
                target_mask.sum([-1, -2]).clamp_min(1)
            ) # [B]

        mask_iou_value = None
        if mask_iou:
            mask_iou_value = (
                torch.minimum(a.masks, b.masks).sum([-1, -2, -3]) /
                torch.maximum(a.masks, b.masks).sum([-1, -2, -3]).clamp_min(1e-8)
            ) # [B, H, W, 1] -> [B]

        normal_psnr_value = None
        normal_ssim_value = None
        normal_lpips_value = None
        if normal_psnr or normal_ssim or normal_lpips:
            rgb_a = a.replace(masks=b.masks).visualize_normals()
            rgb_b = b.visualize_normals()
            normal_metrics = rgb_a.eval_with(
                rgb_b,
                psnr=normal_psnr,
                ssim=normal_ssim,
                lpips=normal_lpips,
            )
            normal_psnr_value = normal_metrics.psnr
            normal_ssim_value = normal_metrics.ssim
            normal_lpips_value = normal_metrics.lpips

        return GeometryMetrics(
            normal_mae=normal_mae_value,
            depth_absrel=depth_absrel_value,
            depth_acc=depth_acc_value,
            mask_iou=mask_iou_value,
            normal_psnr=normal_psnr_value,
            normal_ssim=normal_ssim_value,
            normal_lpips=normal_lpips_value,
        ).view(*self.shape)

    @torch.no_grad()
    def visualize_depths(
        self,
        *,
        max_bound: Optional[float] = None,
        colormap: Literal['viridis', 'plasma', 'inferno', 'magma', 'cividis'] = 'magma',
    ) -> RGBImages:
        if max_bound is None:
            max_bound = self.depths[..., 2].flatten(-2, -1).max(-1).values.unsqueeze(-1).unsqueeze(-1) # [..., V, 1, 1]
        elif not isinstance(max_bound, Tensor):
            max_bound = torch.tensor(max_bound).to(self.depths)
        depths = self.depths[..., 2]
        fg = colorize(depths, min_bound=0.0, max_bound=max_bound, colormap=colormap)
        bg = colorize(max_bound, min_bound=0.0, max_bound=max_bound, colormap=colormap)
        colors = alpha_blend(fg, bg=bg, alpha=self.binary_masks)
        return RGBImages(pixels=rearrange(colors, '... h w c -> ... c h w'))

    @torch.no_grad()
    def visualize_positions(self, *, max_bound: Optional[float] = None) -> RGBImages:
        if max_bound is None:
            max_bound = self.depths.abs().flatten(-3, -2).max(-2).values.unsqueeze(-2).unsqueeze(-2) # [..., V, 1, 1, 3]
        colors = alpha_blend((self.depths / (2 * max_bound) + 0.5).clamp(0, 1), bg=1, alpha=self.binary_masks)
        return RGBImages(pixels=rearrange(colors, '... h w c -> ... c h w'))

    @torch.no_grad()
    def visualize_normals(self) -> RGBImages:
        colors = alpha_blend((self.normals * 0.5 + 0.5).clamp(0, 1), bg=1, alpha=self.binary_masks)
        return RGBImages(pixels=rearrange(colors, '... h w c -> ... c h w'))

    @torch.no_grad()
    def visualize_masks(self) -> RGBImages:
        return RGBImages(pixels=repeat(self.masks, '... h w 1 -> ... c h w', c=3))

@dataclass
class PosedGeometryViews(TensorDataclass):
    num_views: int = Size.Dynamic
    colors: RGBImages = RGBImages[..., num_views]
    geometries: GeometryImages = GeometryImages[..., num_views]
    cameras: Cameras = Cameras[..., num_views]
    voxels: Optional[Voxels] = Voxels[...]
    indices: Optional[Tensor] = Long[..., num_views]

    def as_posed_views(self) -> PosedViews:
        return PosedViews(
            images=self.colors,
            cameras=self.cameras,
            indices=self.indices,
        )

    @classmethod
    def from_data(
        cls,
        *,
        posed_views: PosedViews,
        geo_images: GeometryImages,
        voxels: Optional[Voxels] = None,
    ) -> PosedGeometryViews:
        assert posed_views.images.shape == geo_images.shape
        assert posed_views.device == geo_images.device
        return PosedGeometryViews(
            colors=posed_views.images,
            geometries=geo_images,
            cameras=posed_views.cameras,
            voxels=voxels,
            indices=posed_views.indices,
        )

    @torch.no_grad()
    def get_ray_embed(self):
        from merm.nn import sparse as sp
        W, H = self.colors.width, self.colors.height
        R = self.voxels.resolution
        XYs = lazy_meshgrid2D(H, W, device=self.device) # [H, W, 2]
        rays = rearrange(
            self.cameras.ray_embed('raw', width=W, height=H),
            '... c h w -> ... (h w) c',
        ).reshape(-1, self.num_views, H * W, 6) # [B, V, H * W, 6]
        voxels = self.voxels.flatten() # [B]
        coords = []
        pixels = []
        for i in range(voxels.shape[0]):
            for j in range(self.num_views):
                inds, _, valid = voxels[i].query_ray_intersections(
                    ray_origins=rays[i, j, :, :3],
                    ray_directions=rays[i, j, :, 3:],
                ) # [H * W, R, 3], [H * W, R]
                coords.append(inds.view(-1, 3)[valid.flatten()]) # [S', 3]
                pixels.append(repeat(XYs, 'h w c -> (h w) r c', r=R)[valid.flatten()]) # [S', 2]
        return sp.SparseTensor.from_tensor_list(pixels, coords)

    def with_voxels(
        self,
        *,
        resolution: int,
        alpha_threshold: float = 0.95,
        bound: float = 0.5,
        dot_threshold: float = 0.0,
    ) -> PosedGeometryViews:
        points = self.as_points(
            alpha_threshold=alpha_threshold,
            dot_threshold=dot_threshold,
        ).flatten(-4, -2) # [..., V * H * W, 4]
        voxels = Voxels.from_points(points, resolution=resolution, bound=bound)
        return self.replace(voxels=voxels)

    def as_points(self, *, alpha_threshold: float = 0.95, dot_threshold: float = 0.0) -> Float32[Tensor, "... V H W 4"]:
        c2ws = self.cameras.c2w[..., None, None, :, :] # [..., V, 1, 1, 3, 3]
        points = self.geometries.depths.unsqueeze(-1) # [..., V, H, W, 3, 1]
        view_dirs = c2ws[..., :3, :3] @ points # [..., V, H, W, 3, 1]
        points = view_dirs + c2ws[..., :3, 3:] # [..., V, H, W, 3, 1]
        dots = -(safe_normalize(view_dirs.squeeze(-1)) * self.geometries.normals).sum(-1) # [..., V, H, W]
        valid = self.geometries.masks > alpha_threshold # [..., V, H, W, 1]
        valid = valid & (dots > dot_threshold).unsqueeze(-1) # [..., V, H, W, 1]
        return torch.cat((points.squeeze(-1), valid.float()), dim=-1) # [..., V, H, W, 4]

    @torch.no_grad()
    def as_sparse(
        self,
        *,
        resolution: int,
        bound: float = 0.5,
        alpha_threshold: float = 0.95,
        dot_threshold: float = 0.0,
    ):
        from merm.nn import sparse as sp
        points = self.as_points(
            alpha_threshold=alpha_threshold,
            dot_threshold=dot_threshold,
        ).flatten(-4, -2) # [..., V * H * W, 4]
        coords = ((points[..., :3] + bound) / (2 * bound) * resolution).floor().int() # [..., V * H * W, 3]
        valid = (points[..., -1] > 0.5) & (coords >= 0).all(-1) & (coords < resolution).all(-1) # [..., V * H * W]
        if not valid.any():
            return None
        feats = []
        indices = []
        for local_coords, local_valid in zip(coords.flatten(0, -3), valid.flatten(0, -2)):
            if not local_valid.any():
                print('############## EMPTYYYYYYYY #################')
                print('############## EMPTYYYYYYYY #################')
                print('############## EMPTYYYYYYYY #################')
                print('############## EMPTYYYYYYYY #################')
                local_valid = torch.cat((local_valid[:-1], torch.ones_like(local_valid[-1:])), dim=-1)
            local_coords: Tensor = local_coords[local_valid, :].unique(dim=0) # [N, 3]
            feats.append((local_coords + 0.5) / resolution * 2 - 1) # [N, 3]
            indices.append(torch.cat((torch.zeros_like(local_coords[..., :1]), local_coords), dim=-1))
        return sp.SparseTensor.from_tensor_list(feats, indices)



@dataclass
class MultiViewMeshes(TensorDataclass):
    meshes: Meshes = Meshes[...]
    views: PosedViews = PosedViews[...]

    def eval_with(
        self,
        target: MultiViewMeshes,
        *,
        cd: bool = True,
        f1: bool = True,
        depth_absrel: bool = True,
        depth_acc: bool = True,
        normal_mae: bool = True,
        normal_psnr: bool = False,
        normal_ssim: bool = False,
        normal_lpips: bool = False,
        mask_iou: bool = False,
        mesh_threshold: float = 0.005,
        mesh_num_samples: Optional[int] = None,
        mesh_visibility_filter: bool = False,
        mesh_visibility_resolution: int = 512,
    ) -> MultiViewMeshMetrics:
        cameras = self.views.cameras if mesh_visibility_filter else None
        return MultiViewMeshMetrics(
            mesh=self.meshes.eval_with(
                target.meshes,
                cd=cd,
                f1=f1,
                threshold=mesh_threshold,
                num_samples=mesh_num_samples,
                cameras=cameras,
                visibility_resolution=mesh_visibility_resolution,
            ),
            rendering=self.rendered(memory_efficient=True).eval_with(
                target.rendered(memory_efficient=True),
                depth_absrel=depth_absrel,
                depth_acc=depth_acc,
                normal_mae=normal_mae,
                normal_psnr=normal_psnr,
                normal_ssim=normal_ssim,
                normal_lpips=normal_lpips,
                mask_iou=mask_iou,
            ).mean(-1),
        )

    def canonicalize(self) -> MultiViewMeshes:
        V = self.views.num_views
        vertices = torch.cat((self.meshes.vertices, torch.ones_like(self.meshes.vertices[..., :1])), dim=-1) # [Nv, 4]
        vertex_ranges = self.meshes.vertex_indices.view(-1, 2).detach().cpu() # [B, 2]
        canonicalized = torch.cat([
            torch.einsum('vij,nj->vni', mv, vertices[start:end])
            for mv, (start, end) in zip(self.views.cameras.get_view_matrix().view(-1, V, 4, 4), vertex_ranges)
        ], dim=1)[..., :3].reshape(-1, 3).contiguous()
        return MultiViewMeshes(
            meshes=self.meshes.replace(vertices=canonicalized),
            views=self.views.canonicalize(),
        )

    @torch.autocast(device_type='cuda', dtype=torch.float32)
    def rendered_single(
        self,
        *,
        back_face: Literal['keep', 'flip', 'cull'] = 'flip',
        max_face_indices: Optional[int] = None,
        batch_size: Optional[int] = None,
    ) -> GeometryImages:
        assert self.is_cuda and self.shape == ()

        if self.meshes.face_normals is None:
            self.replace_(meshes=self.meshes.with_face_normals())

        W, H = self.views.images.width, self.views.images.height
        V = self.views.num_views

        if self.meshes.is_empty:
            return GeometryImages(
                depths=self.meshes.vertices.new_zeros(V, H, W, 3),
                normals=safe_normalize(self.meshes.vertices.new_zeros(3)).expand(V, H, W, 3),
                masks=self.meshes.vertices.new_zeros(V, H, W, 1),
            )

        vstart, vend = self.meshes.vertex_indices.view(2).detach().cpu()
        fstart, fend = self.meshes.face_indices.view(2).detach().cpu()
        vertices = self.meshes.vertices[vstart:vend] # [Nv, 3]
        vertices = torch.cat((vertices, torch.ones_like(vertices[..., :1])), dim=-1) # [Nv, 4]
        mvs = self.views.cameras.get_view_matrix() # [V, 4, 4]
        mvps = self.views.cameras.get_projection_matrix(width=W, height=H) @ mvs # [V, 4, 4]
        projected = torch.einsum('vij,nj->vni', mvps, vertices).contiguous() # [V, Nv, 4]
        canonicalized = torch.einsum('vij,nj->vni', mvs, vertices)[..., :3].contiguous() # [V, Nv, 3]
        face_normals = repeat(self.meshes.face_normals[fstart:fend], 'n c -> v n c', v=V).contiguous() # [V, Nf, 3]
        indices = (self.meshes.faces[fstart:fend].int() - vstart).contiguous() # [Nf, 3]
        if max_face_indices is not None:
            assert indices.shape[0] < max_face_indices, (
                f'Face indices must be less than {max_face_indices}, '
                f'but got {indices.shape[0]}'
            )
        if indices.shape[0] > (1 << 23):
            return GeometryImages(
                depths=self.meshes.vertices.new_zeros(V, H, W, 3),
                normals=safe_normalize(self.meshes.vertices.new_zeros(3)).expand(V, H, W, 3),
                masks=self.meshes.vertices.new_zeros(V, H, W, 1),
            )
        f_indices = repeat(
            torch.arange(indices.shape[0], dtype=torch.int32, device=self.device),
            'n -> n c', c=3,
        ).contiguous() # [Nf, 3]

        ctx = dr.RasterizeCudaContext(self.device)
        if batch_size is None:
            with dr.DepthPeeler(ctx, projected, indices, resolution=(H, W)) as peeler:
                rast: Tensor = peeler.rasterize_next_layer()[0] # [V, H, W, 4]
                valid = (rast[..., -1:] > 0)
        else:
            B = batch_size
            rast = []
            valid = []
            for i in range(0, V, B):
                torch.cuda.empty_cache()
                with dr.DepthPeeler(ctx, projected[i:i+B], indices, resolution=(H, W)) as peeler:
                    rast.append(peeler.rasterize_next_layer()[0]) # [1, H, W, 4]
                    valid.append((rast[-1][..., -1:] > 0))
            torch.cuda.empty_cache()
            rast = torch.cat(rast) # [V, H, W, 4]
            valid = torch.cat(valid) # [V, H, W, 1]

        mask_map: Tensor = dr.antialias(valid.float(), rast, projected, indices).clamp(0, 1) # [V, H, W, 1]
        depth_map: Tensor = torch.where(valid, dr.interpolate(canonicalized, rast, indices)[0], 0) # [V, H, W, 3]
        normal_map: Tensor = safe_normalize(dr.interpolate(face_normals, rast, f_indices)[0]) # [V, H, W, 3]

        if back_face == 'cull':
            raise NotImplementedError('Back face culling is not supported yet.')
        elif back_face == 'flip':
            with torch.no_grad():
                eye2vertices = self.meshes.vertices[vstart:vend] - self.views.cameras.origin.view(V, 1, 3) # [V, Nv, 3]
                pos_map: Tensor = dr.interpolate(eye2vertices.contiguous(), rast, indices)[0] # [V, H, W, 3]
                bend_map = (pos_map * normal_map).sum(dim=-1, keepdim=True) # [V, H, W, 1]
                normal_map = torch.where(bend_map < 0, normal_map, -normal_map)

        return GeometryImages(depths=depth_map, normals=normal_map, masks=mask_map)

    @torch.autocast(device_type='cuda', dtype=torch.float32)
    def rendered(
        self,
        *,
        back_face: Literal['keep', 'flip', 'cull'] = 'flip',
        max_face_indices: Optional[int] = None,
        memory_efficient: bool = False,
    ) -> GeometryImages:
        assert self.is_cuda

        if self.meshes.face_normals is None:
            self.replace_(meshes=self.meshes.with_face_normals())

        W, H = self.views.images.width, self.views.images.height
        V = self.views.num_views

        if memory_efficient:
            return GeometryImages.stack([
                m.rendered_single(back_face=back_face, max_face_indices=max_face_indices, batch_size=1)
                for m in self.flatten()
            ], dim=0).view(*self.shape, V)

        if self.meshes.is_empty:
            return GeometryImages(
                depths=self.meshes.vertices.new_zeros(*self.shape, V, H, W, 3),
                normals=safe_normalize(self.meshes.vertices.new_zeros(3)).expand(*self.shape, V, H, W, 3),
                masks=self.meshes.vertices.new_zeros(*self.shape, V, H, W, 1),
            )

        vertices = torch.cat((self.meshes.vertices, torch.ones_like(self.meshes.vertices[..., :1])), dim=-1) # [Nv, 4]
        mvs = self.views.cameras.get_view_matrix() # [..., V, 4, 4]
        mvps = (self.views.cameras.get_projection_matrix(width=W, height=H) @ mvs).view(-1, V, 4, 4) # [B, V, 4, 4]
        vertex_ranges = self.meshes.vertex_indices.view(-1, 2).detach().cpu() # [B, 2]
        projected = torch.cat([
            torch.einsum('vij,nj->vni', mvp, vertices[start:end])
            for mvp, (start, end) in zip(mvps, vertex_ranges)
        ], dim=1).view(-1, 4) # [V * Nv, 4]
        canonicalized = torch.cat([
            torch.einsum('vij,nj->vni', mv, vertices[start:end])
            for mv, (start, end) in zip(mvs.view(-1, V, 4, 4), vertex_ranges)
        ], dim=1)[..., :3].reshape(-1, 3).contiguous() # [V * Nv, 3]
        face_normals = repeat(self.meshes.face_normals, 'n c -> (v n) c', v=V) # [V * Nf, 3]
        rng = torch.arange(V, device=self.device).view(-1, 1, 1) # [V, 1, 1]
        indices = (self.meshes.faces + rng * self.meshes.num_vertices).int().flatten(0, 1) # [V * Nf, 3]
        if max_face_indices is not None:
            assert indices.shape[0] < max_face_indices, (
                f'Face indices must be less than {max_face_indices}, '
                f'but got {indices.shape[0]}'
            )
        f_indices = repeat(
            torch.arange(self.meshes.num_faces, dtype=torch.int32, device=self.device),
            'n -> (v n) c', v=V, c=3,
        ).contiguous() # [V * Nf, 3]
        face_ranges = self.meshes.face_indices.view(-1, 2).detach() # [B, 2]
        ranges = (face_ranges + rng * self.meshes.num_faces).int().flatten(0, 1) # [V * B, 2]
        ranges = torch.stack((ranges[:, 0], ranges[:, 1] - ranges[:, 0]), dim=-1).cpu() # [V * B, 2]

        ctx = dr.RasterizeCudaContext(self.device)
        with dr.DepthPeeler(ctx, projected, indices, ranges=ranges, resolution=(H, W)) as peeler:
            rast: Tensor = peeler.rasterize_next_layer()[0] # [V * B, H, W, 4]
            valid = (rast[..., -1:] > 0)
        mask_map: Tensor = dr.antialias(valid.float(), rast, projected, indices).clamp(0, 1) # [V * B, H, W, 1]
        depth_map: Tensor = torch.where(valid, dr.interpolate(canonicalized, rast, indices)[0], 0) # [V * B, H, W, 3]
        normal_map: Tensor = safe_normalize(dr.interpolate(face_normals, rast, f_indices)[0]) # [V * B, H, W, 3]

        if back_face == 'cull':
            raise NotImplementedError('Back face culling is not supported yet.')
        elif back_face == 'flip':
            with torch.no_grad():
                eye2vertices = torch.cat([
                    self.meshes.vertices[start:end] - eye
                    for eye, (start, end) in zip(self.views.cameras.origin.view(-1, V, 1, 3), vertex_ranges)
                ], dim=1).reshape(-1, 3).contiguous() # [V * Nv, 3]
                pos_map: Tensor = dr.interpolate(eye2vertices, rast, indices)[0] # [V * B, H, W, 3]
                bend_map = (pos_map * normal_map).sum(dim=-1, keepdim=True) # [V * B, H, W, 1]
                normal_map = torch.where(bend_map < 0, normal_map, -normal_map)

        return GeometryImages(
            depths=rearrange(depth_map.unflatten(0, (V, *self.shape)), 'v ... h w c -> ... v h w c',),
            normals=rearrange(normal_map.unflatten(0, (V, *self.shape)), 'v ... h w c -> ... v h w c',),
            masks=rearrange(mask_map.unflatten(0, (V, *self.shape)), 'v ... h w c -> ... v h w c',),
        )
