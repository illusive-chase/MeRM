from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, NoReturn, Optional

import numpy as np
from merm.utils.lazy import LazyModule
o_voxel = LazyModule('o_voxel')
import torch
import trimesh
import trimesh.visual
from jaxtyping import Float32
from torch import Tensor

from merm.nn import sparse as sp
from merm.utils.tensor_dataclass import Bool, Float, Int, Size, TensorDataclass

from merm.representations.meshes import Meshes, MultiViewMeshes
from merm.representations.posed_views import PosedViews
from merm.representations.voxels import Voxels


@dataclass
class OVoxelAttributes(TensorDataclass):
    base_color: Tensor = Float[..., 3]
    metallic: Optional[Tensor] = Float[..., 1]
    roughness: Optional[Tensor] = Float[..., 1]
    normal: Optional[Tensor] = Float[..., 3]

@dataclass
class OVoxels(TensorDataclass):
    num_voxels: int = Size.Dynamic
    indices: Tensor = Int[num_voxels, 3]
    dual_vertices: Tensor = Float[num_voxels, 3]
    intersected: Tensor = Bool[num_voxels, 3]
    attributes: Optional[OVoxelAttributes] = OVoxelAttributes[num_voxels]
    resolution: Tensor = Int[1]
    batch_indices: Tensor = Int[..., 2]

    @classmethod
    def stack(cls, ovoxels: Iterable[OVoxels], *, dim: int) -> OVoxels:
        ovoxels = list(ovoxels)
        assert len(ovoxels) > 0
        has_attributes = ovoxels[0].attributes is not None
        device = ovoxels[0].device
        assert all((m.attributes is not None) == has_attributes for m in ovoxels)
        assert all(m.device == device for m in ovoxels)
        assert all(m.resolution.item() == ovoxels[0].resolution.item() for m in ovoxels)
        if not all(m.shape == () for m in ovoxels):
            raise NotImplementedError('only unbatched voxel sets can be stacked')
        index_ranges = torch.tensor([0] + [m.num_voxels for m in ovoxels], dtype=torch.long, device=device).cumsum(0)
        return cls(
            indices=torch.cat([m.indices for m in ovoxels], dim=0),
            dual_vertices=torch.cat([m.dual_vertices for m in ovoxels], dim=0),
            intersected=torch.cat([m.intersected for m in ovoxels], dim=0),
            attributes=torch.cat([m.attributes for m in ovoxels], dim=0) if has_attributes else None,
            resolution=ovoxels[0].resolution.clone(),
            batch_indices=torch.stack((index_ranges[:-1], index_ranges[1:]), dim=-1),
        )

    @classmethod
    def from_compressed_dict(cls, compressed_dict: Dict[str, Tensor]) -> OVoxels:
        indices = compressed_dict['indices']
        dual_vertices = compressed_dict['dual_vertices']
        intersected = compressed_dict['intersected']
        attributes = compressed_dict.get('attributes', None)
        resolution = compressed_dict['resolution']
        intersected = torch.cat((
            intersected % 2,
            (intersected // 2) % 2,
            (intersected // 4) % 2,
        ), dim=-1).bool()
        return cls(
            indices=indices,
            dual_vertices=dual_vertices.float() / 255.0,
            intersected=intersected,
            attributes=OVoxelAttributes(**attributes) if attributes is not None else None,
            resolution=resolution,
            batch_indices=torch.tensor([0, indices.shape[0]]).to(indices),
        )

    @classmethod
    def from_vxz_file(cls, vxz_file: Path, *, resolution: int) -> OVoxels:
        assert vxz_file.exists()
        voxel_indices, attributes = o_voxel.io.read(vxz_file)
        dual_vertices = attributes.pop('dual_vertices')
        intersected = attributes.pop('intersected')
        intersected = torch.cat((
            intersected % 2,
            (intersected // 2) % 2,
            (intersected // 4) % 2,
        ), dim=-1).bool()
        if 'base_color' in attributes:
            attributes = OVoxelAttributes(**attributes)
        else:
            attributes = None
        return cls(
            indices=voxel_indices,
            dual_vertices=dual_vertices.float() / 255.0,
            intersected=intersected,
            attributes=attributes,
            resolution=torch.tensor([resolution]).to(voxel_indices),
            batch_indices=torch.tensor([0, voxel_indices.shape[0]]).to(voxel_indices),
        )

    @classmethod
    @torch.no_grad()
    def from_mesh(
        cls,
        mesh: Meshes,
        *,
        bound: float = 0.5,
        resolution: int = 512,
        face_weight: float = 1.0,
        boundary_weight: float = 0.2,
        regularization_weight: float = 0.01,
    ) -> OVoxels:
        assert mesh.numel() == 1
        vertices = mesh.vertices.view(-1, 3)
        max_abs_value = vertices.abs().max()
        if max_abs_value > bound:
            print(f'[WARNING] Vertices max abs value {max_abs_value} exceeds bound {bound}. Clamped.')
            vertices = vertices.clamp(-bound, bound)
        faces = mesh.faces.view(-1, 3)
        voxel_indices, dual_vertices, intersected = o_voxel.convert.mesh_to_flexible_dual_grid(
            vertices.detach().cpu(),
            faces.detach().cpu(),
            grid_size=resolution,
            aabb=[[-bound] * 3, [bound] * 3],
            face_weight=face_weight,
            boundary_weight=boundary_weight,
            regularization_weight=regularization_weight,
        ) # [N, 3], [N, 3], [N, 3]
        voxel_indices = voxel_indices.to(vertices.device)
        dual_vertices = dual_vertices.to(vertices.device)
        intersected = intersected.to(vertices.device)
        mapping = o_voxel.serialize.encode_seq(voxel_indices).argsort()
        voxel_indices = voxel_indices[mapping]
        dual_vertices = dual_vertices[mapping]
        intersected = intersected[mapping]
        dual_vertices = (dual_vertices * resolution - voxel_indices).clamp(0, 1)
        return cls(
            indices=voxel_indices,
            dual_vertices=dual_vertices,
            intersected=intersected,
            resolution=torch.tensor([resolution]).to(voxel_indices),
            batch_indices=torch.tensor([0, voxel_indices.shape[0]]).to(voxel_indices),
        )

    @classmethod
    def from_mesh_file(
        cls,
        mesh_file: Path,
        *,
        bound: float = 0.5,
        resolution: int = 512,
        face_weight: float = 1.0,
        boundary_weight: float = 0.2,
        regularization_weight: float = 0.01,
        device: Optional[torch.device] = None,
        include_material: bool = False,
    ) -> OVoxels:
        assert mesh_file.exists()
        asset = trimesh.load_mesh(mesh_file)
        max_abs_value = np.abs(asset.vertices).max()
        if max_abs_value > bound:
            print(f'[WARNING] Vertices max abs value {max_abs_value} exceeds bound {bound}. Clamped.')
            asset.vertices = np.clip(asset.vertices, -bound, bound)
        aabb = [[-bound] * 3, [bound] * 3]
        if include_material:
            default_pbr = trimesh.visual.material.PBRMaterial(
                baseColorFactor=[180, 180, 180, 255],
                metallicFactor=0.0,
                roughnessFactor=0.8
            )

            if hasattr(asset, 'visual') and hasattr(asset.visual, 'material'):
                if not isinstance(asset.visual.material, trimesh.visual.material.PBRMaterial):
                    if hasattr(asset.visual.material, 'diffuse'):
                        default_pbr.baseColorFactor = asset.visual.material.diffuse
                    asset.visual.material = default_pbr
        vertices = torch.from_numpy(asset.vertices).float()
        faces = torch.from_numpy(asset.faces).long()
        voxel_indices, dual_vertices, intersected = o_voxel.convert.mesh_to_flexible_dual_grid(
            vertices,
            faces,
            grid_size=resolution,
            aabb=aabb,
            face_weight=face_weight,
            boundary_weight=boundary_weight,
            regularization_weight=regularization_weight,
        ) # [N, 3], [N, 3], [N, 3]
        voxel_indices = voxel_indices.to(device)
        dual_vertices = dual_vertices.to(device)
        intersected = intersected.to(device)
        mapping = o_voxel.serialize.encode_seq(voxel_indices).argsort()
        voxel_indices = voxel_indices[mapping]
        dual_vertices = dual_vertices[mapping]
        intersected = intersected[mapping]

        if include_material:
            voxel_indices_mat, attributes = o_voxel.convert.textured_mesh_to_volumetric_attr(
                asset,
                grid_size=resolution,
                aabb=aabb,
            )
            voxel_indices_mat = voxel_indices_mat.to(device)
            vid_mapping_mat = o_voxel.serialize.encode_seq(voxel_indices_mat).argsort()
            attributes = {
                k: (v.to(device)[vid_mapping_mat] if v.ndim > 1 else v.to(device)[vid_mapping_mat, None])
                for k, v in attributes.items()
            }
            attributes = OVoxelAttributes(
                base_color=attributes['base_color'],
                metallic=attributes.get('metallic', None),
                roughness=attributes.get('roughness', None),
                normal=attributes.get('normal', None),
            )
        else:
            attributes = None

        dual_vertices = (dual_vertices * resolution - voxel_indices).clamp(0, 1)
        return cls(
            indices=voxel_indices,
            dual_vertices=dual_vertices,
            intersected=intersected,
            attributes=attributes,
            resolution=torch.tensor([resolution]).to(voxel_indices),
            batch_indices=torch.tensor([0, voxel_indices.shape[0]]).to(voxel_indices),
        )

    def export_vxz(self, vxz_file: Path) -> None:
        assert self.shape == ()
        local_slice = slice(self.batch_indices[0].item(), self.batch_indices[1].item())
        vxz_file.parent.mkdir(parents=True, exist_ok=True)
        dual_vertices = (self.dual_vertices[local_slice].clamp(0, 1) * 255).byte()
        intersected = self.intersected[local_slice].byte()
        intersected = intersected[:, 0:1] + 2 * intersected[:, 1:2] + 4 * intersected[:, 2:3]
        o_voxel.io.write(
            str(vxz_file),
            self.indices,
            {
                'dual_vertices': dual_vertices,
                'intersected': intersected,
                **(self.attributes[local_slice].as_dict() if self.attributes is not None else {}),
            }
        )

    def export_compressed_dict(self) -> Dict[str, Tensor]:
        assert self.shape == ()
        local_slice = slice(self.batch_indices[0].item(), self.batch_indices[1].item())
        dual_vertices = (self.dual_vertices[local_slice].clamp(0, 1) * 255).byte()
        intersected = self.intersected[local_slice].byte()
        intersected = intersected[:, 0:1] + 2 * intersected[:, 1:2] + 4 * intersected[:, 2:3]
        compressed_dict = {
            'indices': self.indices[local_slice],
            'dual_vertices': dual_vertices,
            'intersected': intersected,
            'resolution': self.resolution,
        }
        if self.attributes is not None:
            compressed_dict['attributes'] = self.attributes[local_slice].as_dict()
        return compressed_dict

    def get_positional_embeddings(
        self,
        *,
        dim: int,
        min_log_freq: float = 0.0,
        max_log_freq: float = 8.0,
    ) -> Float32[Tensor, "N D"]:
        feats = []
        for start, end in self.batch_indices.cpu().view(-1, 2):
            local_dim = (dim + 5) // 6
            local_slice = slice(start.item(), end.item())
            XYZs = ((self.indices[local_slice].float() + 0.5) / self.resolution) * 2 - 1 # [N, 3]
            freqs = torch.linspace(min_log_freq, max_log_freq, local_dim, device=XYZs.device).exp() # [LD]

            emb = XYZs[..., None] * freqs[None, None, :] # [N, 3, LD]
            emb = emb.flatten(-2, -1) # [N, 3*LD]
            feats.append(torch.cat((emb.sin(), emb.cos()), dim=-1)[..., :dim]) # [N, D]
        return torch.cat(feats)

    def get_sparse_embeddings(
        self,
        *,
        dim: int,
        min_log_freq: float = 0.0,
        max_log_freq: float = 9.0,
    ) -> sp.SparseTensor:
        indices = []
        feats = []
        full_feats = self.get_positional_embeddings(dim=dim, min_log_freq=min_log_freq, max_log_freq=max_log_freq)
        for start, end in self.batch_indices.cpu().view(-1, 2):
            local_slice = slice(start.item(), end.item())
            local_indices = self.indices[local_slice]
            indices.append(torch.cat((torch.empty_like(local_indices[..., :1]), local_indices), dim=-1))
            feats.append(full_feats[local_slice])
        return sp.SparseTensor.from_tensor_list(feats, indices)

    def get_downsampled_sparse_embeddings(
        self,
        *,
        dim: int,
        downsample_factor: int,
        min_log_freq: float = 0.0,
        max_log_freq: float = 6.0,
    ) -> sp.SparseTensor:
        R = self.resolution.item()
        assert downsample_factor > 0 and R >= 2 ** downsample_factor and R % (2 ** downsample_factor) == 0

        indices = []
        feats = []
        full_feats = self.dual_vertices.new_zeros(self.dual_vertices.shape[0], 8 ** downsample_factor)
        for start, end in self.batch_indices.cpu().view(-1, 2):
            local_slice = slice(start.item(), end.item())
            local_indices = self.indices[local_slice]
            indices.append(torch.cat((torch.empty_like(local_indices[..., :1]), local_indices), dim=-1))
            feats.append(full_feats[local_slice])
        sparse = sp.SparseTensor.from_tensor_list(feats, indices)
        downsample_fn = sp.SparseSpatial2Channel(factor=2)
        for _ in range(downsample_factor):
            sparse = downsample_fn(sparse)
        XYZs = ((sparse.coords[:, 1:].float() + 0.5) / (R // (2 ** downsample_factor))) * 2 - 1 # [N, 3]
        freqs = torch.linspace(min_log_freq, max_log_freq, (dim + 5) // 6, device=XYZs.device).exp() # [LD]
        emb = XYZs[..., None] * freqs[None, None, :] # [N, 3, LD]
        emb = emb.flatten(-2, -1) # [N, 3*LD]
        feats = torch.cat((emb.sin(), emb.cos()), dim=-1)[..., :dim] # [N, D]
        return sparse.replace(feats=feats)

    @torch.no_grad()
    def as_voxel(self, *, bound: float = 0.5) -> Voxels:
        voxels = []
        for start, end in self.batch_indices.cpu().view(-1, 2):
            local_slice = slice(start.item(), end.item())
            R = self.resolution.item()
            occupancies = torch.zeros((R, R, R), device=self.indices.device, dtype=torch.bool)
            occupancies[self.indices[local_slice, 2], self.indices[local_slice, 1], self.indices[local_slice, 0]] = True
            voxels.append(Voxels.from_data(occupancies, bound=bound))
        return Voxels.stack(voxels, dim=0).view(*self.shape)

    @torch.no_grad()
    def as_mesh(self, *, bound: float = 0.5) -> Meshes:
        assert self.is_cuda
        meshes = []
        for start, end in self.batch_indices.cpu().view(-1, 2):
            local_slice = slice(start.item(), end.item())
            vertices, faces = o_voxel.convert.flexible_dual_grid_to_mesh(
                self.indices[local_slice],
                self.dual_vertices[local_slice],
                self.intersected[local_slice],
                split_weight=None,
                grid_size=self.resolution.item(),
                aabb=[[-bound] * 3, [bound] * 3],
                train=False,
            )
            meshes.append(Meshes.from_data(vertices=vertices, faces=faces))
        return Meshes.stack(meshes, dim=0).view(*self.shape)


@dataclass
class MultiViewOVoxels(TensorDataclass):
    ovoxels: OVoxels = OVoxels[...]
    views: PosedViews = PosedViews[...]


    def as_multiview_meshes(self) -> MultiViewMeshes:
        return MultiViewMeshes(
            meshes=self.ovoxels.as_mesh(),
            views=self.views,
        )

    @classmethod
    def stack(cls, mv_ovoxels: Iterable[MultiViewOVoxels], *, dim: int) -> MultiViewOVoxels:
        return cls(
            ovoxels=OVoxels.stack([m.ovoxels for m in mv_ovoxels], dim=dim),
            views=PosedViews.stack([m.views for m in mv_ovoxels], dim=dim),
        )
