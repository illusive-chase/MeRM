from __future__ import annotations
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from trellis2.representations import Mesh

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Literal, NoReturn, Optional, Union

import numpy as np
from merm.utils.lazy import LazyModule
o_voxel = LazyModule('o_voxel')
import torch
import trimesh
from jaxtyping import Bool as Boolean
from torch import Tensor

from merm.nn import sparse as sp
from merm.utils.decorator import cache as _cache
from merm.utils.tensor_dataclass import Float, Int, Size, TensorDataclass
models = LazyModule('trellis2.models')

from merm.representations.meshes import Meshes, MultiViewMeshes
from merm.representations.ovoxels import OVoxels
from merm.representations.posed_views import PosedViews


@_cache(maxsize=8)
def _encoder(device: torch.device) -> Callable[[Tensor, Tensor], sp.SparseTensor]:
    from merm.backends import backend_path
    return models.from_pretrained(str(backend_path('slat') / 'ckpts/shape_enc_next_dc_f16c32_fp16')).eval().to(device)

@_cache(maxsize=8)
def _decoder(device: torch.device) -> Callable[[sp.SparseTensor], List[Mesh]]:
    from merm.backends import backend_path
    decoder = models.from_pretrained(str(backend_path('slat') / 'ckpts/shape_dec_next_dc_f16c32_fp16')).eval().to(device)
    return decoder

@dataclass
class SLATs(TensorDataclass):

    num_voxels: int = Size.Dynamic
    feature_dim: int = Size.Dynamic

    indices: Tensor = Int[num_voxels, 3]
    features: Tensor = Float[num_voxels, feature_dim]
    resolution: Tensor = Float[1]
    batch_indices: Tensor = Int[..., 2]

    def export_compressed_dict(self, *, as_numpy: bool = True) -> Dict[str, Union[np.ndarray, Tensor]]:
        assert self.numel() == 1, "Only support single slat"
        start, end = self.batch_indices.flatten().tolist()
        feats = self.features[start:end].cpu().float() # [N, 32]
        indices = self.indices[start:end].cpu().byte() # [N, 3]
        resolution = self.resolution.cpu() # [1]
        if as_numpy:
            feats = feats.numpy()
            indices = indices.numpy()
            resolution = resolution.numpy()
        return { 'feats': feats, 'indices': indices, 'resolution': resolution }

    def export(self, npz_file: Path, *, compressed: bool = False) -> None:
        pack = self.export_compressed_dict()
        if compressed:
            np.savez_compressed(npz_file, **pack)
        np.savez(npz_file, **pack)

    @classmethod
    def from_file(cls, npz_file: Path) -> SLATs:
        pack = np.load(npz_file)
        return cls.from_compressed_dict(pack)

    @classmethod
    def from_compressed_dict(cls, pack: Dict[str, Union[np.ndarray, Tensor]]) -> SLATs:
        indices = pack['indices']
        feats = pack['feats']
        resolution = pack['resolution']
        if isinstance(indices, np.ndarray):
            indices = torch.from_numpy(indices).int()
        else:
            indices = indices.int()
        if isinstance(feats, np.ndarray):
            feats = torch.from_numpy(feats).float()
        else:
            feats = feats.float()
        if isinstance(resolution, np.ndarray):
            resolution = torch.from_numpy(resolution).int()
        else:
            resolution = resolution.int()
        return cls(
            indices=indices, # [N, 3]
            features=feats, # [N, 32]
            resolution=resolution, # [1]
            batch_indices=torch.tensor([0, feats.shape[0]], dtype=torch.int32), # [2]
        )

    @classmethod
    @torch.no_grad()
    def from_mesh(cls, mesh: Meshes, *, resolution: int = 64, device: torch.device) -> SLATs:
        if not isinstance(device, torch.device):
            device = torch.device(device)
        assert device.type == 'cuda', "Only support CUDA device"
        ovoxel = OVoxels.from_mesh(mesh, resolution=resolution * 16).to(device)
        vertices = sp.SparseTensor(
            ovoxel.dual_vertices,
            torch.cat([torch.zeros_like(ovoxel.indices[:, :1]), ovoxel.indices], dim=-1),
        )
        intersected = vertices.replace(ovoxel.intersected)
        assert torch.isfinite(vertices.feats).all() and torch.isfinite(vertices.coords).all(), "NAN: vertices"
        assert torch.isfinite(intersected.feats).all() and torch.isfinite(intersected.coords).all(), "NAN: intersected"

        encoder = _encoder(device)
        with torch.autocast(device_type="cuda", enabled=False):
            z = encoder(vertices.cuda(), intersected.cuda())
        torch.cuda.synchronize()
        del ovoxel, vertices, intersected
        torch.cuda.empty_cache()

        assert torch.isfinite(z.feats).all(), "NAN: slat"
        return cls(
            indices=z.coords[..., 1:], # [N, 3]
            features=z.feats, # [N, 32]
            resolution=torch.tensor([resolution]).to(z.coords),
            batch_indices=torch.tensor([0, z.feats.shape[0]]).to(z.coords), # [2]
        )

    @classmethod
    def from_sparse(cls, z: sp.SparseTensor, *, resolution: Union[int, Tensor]) -> SLATs:
        cum_seqlen = z.cum_seqlen.int()
        return cls(
            indices=z.coords[..., 1:], # [N, 3]
            features=z.feats, # [N, 32]
            resolution=(resolution if isinstance(resolution, Tensor) else torch.tensor([resolution])).to(z.coords),
            batch_indices=torch.stack((cum_seqlen[:-1], cum_seqlen[1:]), dim=-1), # [B, 2]
        )

    @torch.no_grad()
    def compare_with(self, ref_slats: SLATs) -> Tensor:
        basis = self.resolution ** torch.tensor([2, 1, 0], dtype=torch.long, device=self.device)
        self_codes = (self.indices * basis).sum(-1) # [N]
        ref_codes = (ref_slats.indices * basis).sum(-1) # [N']
        results = []
        for (self_start, self_end), (ref_start, ref_end) in zip(
            self.batch_indices.view(-1, 2).cpu(),
            ref_slats.batch_indices.view(-1, 2).cpu(),
        ):
            self_coords = self_codes[self_start:self_end] # [S]
            ref_coords = ref_codes[ref_start:ref_end] # [S']
            isin = torch.isin(self_coords, ref_coords) # [S]
            results.append(isin)
        return torch.cat(results, dim=0) # [N]

    def as_sparse(self) -> sp.SparseTensor:
        indices = []
        features = []
        batch_indices = self.batch_indices.view(-1, 2).cpu().numpy()
        for i, (start, end) in enumerate(batch_indices):
            indices.append(
                torch.cat((
                    torch.full_like(self.indices[start:end, :1], i),
                    self.indices[start:end],
                ), dim=-1) # [N, 4]
            )
            features.append(self.features[start:end])
        B = batch_indices.shape[0]
        indices = torch.cat(indices, dim=0) # [N, 4]
        features = torch.cat(features, dim=0) # [N, 32]
        return sp.SparseTensor(features, indices, shape=torch.Size([B, *features.shape[1:]]))

    @torch.no_grad()
    def as_mesh(self, *, postprocess: Literal['none', 'lightweight', 'full'] = 'none') -> Meshes:
        if postprocess == 'full':
            meshes = [s.as_glb(verbose=False) for s in self.flatten()]
            return Meshes.stack([
                Meshes.from_data(
                    vertices=torch.from_numpy(m.vertices).float(),
                    faces=torch.from_numpy(m.faces).long(),
                )
                for m in meshes
            ], dim=0).to(self.device)
        decoder = _decoder(self.device)
        decoder.set_resolution(self.resolution.item() * 16)
        meshes: List[Mesh] = []
        with torch.autocast(device_type="cuda", enabled=False):
            for s in self.flatten():
                z = s.as_sparse().float()
                if z.shape[0] == 0:
                    meshes += [None]
                else:
                    try:
                        meshes += decoder(z)
                    except (RuntimeError, IndexError):
                        if z.feats.shape[0] < 16:
                            meshes += [None]
                        else:
                            raise
                torch.cuda.synchronize()
                del z
                torch.cuda.empty_cache()
        if postprocess == 'lightweight':
            for m in meshes:
                if m is not None:
                    m.fill_holes(max_hole_perimeter=0.07)
        return Meshes.stack([
            (
                Meshes.from_data(vertices=self.features.new_zeros(0, 3), faces=self.indices.new_zeros(0, 3))
                if m is None
                else Meshes.from_data(vertices=m.vertices.float(), faces=m.faces.long())
            ) for m in meshes
        ], dim=0)

    @torch.no_grad()
    def as_glb(self, *, verbose: bool = True, texture_size: Optional[int] = None) -> trimesh.Trimesh:
        from trellis2.representations import MeshWithVoxel
        assert self.numel() == 1, "Only support single slat"
        decoder = _decoder(self.device)
        R = self.resolution.item()
        decoder.set_resolution(R * 16)
        z = self.as_sparse().float()
        with torch.autocast(device_type="cuda", enabled=False):
            meshes, subs = decoder(z, return_subs=True)
        torch.cuda.synchronize()
        del z
        torch.cuda.empty_cache()
        mesh: Mesh = meshes[0]
        sub: sp.SparseTensor = subs[0]
        mesh.fill_holes()

        num_voxels = sub.coords.shape[0]
        if texture_size is not None:
            pbr_attr_layout = {
                'base_color': slice(0, 3),
                'metallic': slice(3, 4),
                'roughness': slice(4, 5),
                'alpha': slice(5, 6),
            }
            # Create default white material
            default_attrs = torch.ones(num_voxels, 6, device=sub.coords.device, dtype=torch.float32)
            default_attrs[:, 3] = 0.0  # metallic
            default_attrs[:, 4] = 0.5  # roughness
            default_attrs[:, 5] = 1.0  # alpha
        else:
            pbr_attr_layout = { 'dummy': slice(0, 1) }
            default_attrs = torch.ones(num_voxels, 1, device=sub.coords.device, dtype=torch.float32)
        mesh_with_voxel = MeshWithVoxel(
            mesh.vertices, mesh.faces,
            origin=[-0.5, -0.5, -0.5],
            voxel_size=1 / max(512, R * 16),
            coords=sub.coords[:, 1:],
            attrs=default_attrs,
            voxel_shape=torch.Size([*sub.shape, *sub.spatial_shape]),
            layout=pbr_attr_layout,
        )
        mesh_with_voxel.simplify(16777216)
        glb = o_voxel.postprocess.to_glb(
            vertices=mesh_with_voxel.vertices,
            faces=mesh_with_voxel.faces,
            attr_volume=mesh_with_voxel.attrs,
            coords=mesh_with_voxel.coords,
            attr_layout=mesh_with_voxel.layout,
            voxel_size=mesh_with_voxel.voxel_size,
            aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
            decimation_target=1000000,
            texture_size=texture_size,
            remesh=True,
            remesh_band=1,
            remesh_project=0,
            verbose=verbose,
        )
        return glb

    @classmethod
    def stack(cls, slats: Iterable[SLATs], *, dim: int) -> SLATs:
        slats = list(slats)
        assert len(slats) > 0
        device = slats[0].device
        assert all(s.device == device for s in slats)
        assert all(s.resolution == slats[0].resolution for s in slats)
        if not all(s.shape == () for s in slats):
            raise NotImplementedError('only unbatched latents can be stacked')
        ranges = torch.tensor([0] + [s.indices.shape[0] for s in slats], dtype=torch.long, device=device).cumsum(0)
        return cls(
            indices=torch.cat([s.indices for s in slats], dim=0),
            features=torch.cat([s.features for s in slats], dim=0),
            resolution=slats[0].resolution.clone(),
            batch_indices=torch.stack((ranges[:-1], ranges[1:]), dim=-1),
        )


@dataclass
class MultiViewSLATs(TensorDataclass):
    slats: SLATs = SLATs[...]
    views: PosedViews = PosedViews[...]


    @classmethod
    def stack(cls, mv_slats: Iterable[MultiViewSLATs], *, dim: int) -> MultiViewSLATs:
        return cls(
            slats=SLATs.stack([m.slats for m in mv_slats], dim=dim),
            views=PosedViews.stack([m.views for m in mv_slats], dim=dim),
        )

    def as_multiview_meshes(self, *, postprocess: bool = False) -> MultiViewMeshes:
        return MultiViewMeshes(
            meshes=self.slats.as_mesh(postprocess=postprocess),
            views=self.views,
        )
