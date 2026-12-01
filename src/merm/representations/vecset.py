from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, NoReturn, Union, Tuple

import numpy as np
import torch
import trimesh
from torch import Tensor

from merm.utils.decorator import cache as _cache
from merm.utils.tensor_dataclass import Float, Size, TensorDataclass

from merm.representations.meshes import Meshes, MultiViewMeshes
from merm.representations.posed_views import PosedViews

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

NUM_TOKENS = 4096
FEATURE_DIM = 64
_ENCODE_SCALE = 0.9

# ---------------------------------------------------------------------------
# Hunyuan3D VAE singleton (lazy-loaded per device)
# ---------------------------------------------------------------------------


@_cache(maxsize=8)
def _vae(device: torch.device):
    """Return a cached, frozen Hunyuan3D ShapeVAE on *device*."""
    from merm._vendor.hunyuan3d_vae import ShapeVAE
    from merm.backends import backend_path

    vae = ShapeVAE.from_pretrained(
        str(backend_path('vecset')),
        device=str(device),
        dtype=torch.float16,
        use_safetensors=False,
        variant='fp16',
    )
    vae.eval()
    return vae


# ---------------------------------------------------------------------------
# Surface sampling helpers (internal)
# ---------------------------------------------------------------------------


def _normalize_trimesh(mesh: trimesh.Trimesh) -> Tuple[trimesh.Trimesh, float]:
    """Center and scale *mesh* into [-_ENCODE_SCALE, _ENCODE_SCALE]^3."""
    bbox = mesh.bounds
    center = (bbox[1] + bbox[0]) / 2
    extent = (bbox[1] - bbox[0]).max()
    mesh.apply_translation(-center)
    scale = 1 / extent * 2 * _ENCODE_SCALE
    mesh.apply_scale(scale)
    return mesh, 1 / scale


def _sample_surface(
    mesh: trimesh.Trimesh,
    num_points: int = 81920,
    seed: int = 0,
) -> Tensor:
    """Sample *num_points* from *mesh* surface and return ``[1, N, 7]`` (xyz + normals + sharp-edge label)."""
    pts, face_idx = mesh.sample(max(num_points, 200_000), return_index=True)
    normals = mesh.face_normals[face_idx]

    rng = np.random.default_rng(seed=seed)
    idx = rng.choice(pts.shape[0], num_points, replace=False)
    pts = torch.from_numpy(pts[idx].astype(np.float32))
    normals = torch.from_numpy(normals[idx].astype(np.float32))
    labels = torch.zeros(num_points, 1)

    return torch.cat([pts, normals, labels], dim=-1).unsqueeze(0)  # [1, N, 7]


def _meshes_to_surface(mesh: Meshes, **kwargs) -> Tuple[Tensor, float]:
    """Convert a single-item :class:`Meshes` to a normalized surface tensor."""
    vstart, vend = mesh.vertex_indices.flatten().tolist()
    fstart, fend = mesh.face_indices.flatten().tolist()
    verts = mesh.vertices[vstart:vend].cpu().numpy()
    faces = mesh.faces[fstart:fend].cpu().numpy()
    tm = trimesh.Trimesh(vertices=verts, faces=faces)
    tm, scale = _normalize_trimesh(tm)
    return _sample_surface(tm, **kwargs), scale


# ---------------------------------------------------------------------------
# VecSet data type
# ---------------------------------------------------------------------------


@dataclass
class VecSet(TensorDataclass):

    """
    Hunyuan3D VecSet latent representation — compact, self-contained.

    Every shape is encoded as exactly ``[4096, 64]`` latent tokens via the
    Hunyuan3D-2.1 VAE.  Mesh normalization and coordinate-frame handling are
    fully internal to :meth:`from_mesh` / :meth:`as_mesh`.

    Compact format: all fields carry batch dims via ``...`` prefix.
    A single VecSet has shape ``()``, a batch has shape ``(B,)``.
    Stacking is handled by the inherited :meth:`TensorDataclass.stack`.
    """

    num_tokens: int = Size.Dynamic
    feature_dim: int = Size.Dynamic

    features: Tensor = Float[..., num_tokens, feature_dim]  # [..., 4096, 64]
    scale: Tensor = Float[...] # [...]

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def export_compressed_dict(self, *, as_numpy: bool = True) -> Dict[str, Union[np.ndarray, Tensor]]:
        assert self.numel() == 1, "Only support single VecSet"
        feats = self.features.cpu().float()      # [4096, 64]
        scale = self.scale.cpu().float()        # []
        if as_numpy:
            feats = feats.numpy()
            scale = scale.numpy()
        return {'feats': feats, 'scale': scale}

    def export(self, npz_file: Path, *, compressed: bool = False) -> None:
        pack = self.export_compressed_dict()
        save_fn = np.savez_compressed if compressed else np.savez
        save_fn(npz_file, **pack)

    @classmethod
    def from_file(cls, npz_file: Path) -> VecSet:
        pack = np.load(npz_file)
        return cls.from_compressed_dict(pack)

    @classmethod
    def from_compressed_dict(cls, pack: Dict[str, Union[np.ndarray, Tensor]]) -> VecSet:
        feats = pack['feats']
        scale = pack['scale']
        if isinstance(feats, np.ndarray):
            feats = torch.from_numpy(feats).float()
            scale = torch.from_numpy(scale).float()
        else:
            feats = feats.float()
            scale = scale.float()
        return cls(features=feats, scale=scale)

    # ------------------------------------------------------------------
    # Encoding / decoding via Hunyuan3D VAE
    # ------------------------------------------------------------------

    @classmethod
    @torch.no_grad()
    def from_mesh(cls, mesh: Meshes, *, device: Union[torch.device, str, None] = None) -> VecSet:
        """
        Encode a single-item :class:`Meshes` to VecSet latents via Hunyuan3D VAE.

        The mesh is normalized internally before encoding.
        """
        if device is None:
            device = mesh.device
        if not isinstance(device, torch.device):
            device = torch.device(device)
        assert device.type == 'cuda', "Only support CUDA device"

        surface, scale = _meshes_to_surface(mesh)
        surface = surface.to(device, dtype=torch.float16)

        vae = _vae(device)
        with torch.autocast(device_type="cuda", enabled=False):
            latents = vae.encode(surface, sample_posterior=True)  # [1, 4096, 64]
        torch.cuda.synchronize()

        feats = latents.squeeze(0).float()  # [4096, 64]
        return cls(features=feats, scale=torch.tensor(scale).to(feats))

    @torch.no_grad()
    def as_mesh(
        self,
        *,
        octree_resolution: int = 256,
        mc_level: float = 0.0,
        bounds: float = 1.01,
        num_chunks: int = 20000,
    ) -> Meshes:
        """
        Decode VecSet latents back to meshes via Hunyuan3D VAE decoder.

        Output vertices are in the decoder's canonical space.
        """
        vae = _vae(self.device)
        meshes_out: List[Meshes] = []

        _placeholder_verts = np.array([[0, 0, 0], [1e-4, 0, 0], [0, 1e-4, 0]], dtype=np.float32)
        _placeholder_faces = np.array([[0, 1, 2]], dtype=np.int64)

        items = self.view(1) if self.ndim == 0 else self.flatten()

        with torch.autocast(device_type="cuda", enabled=False):
            for s in items:
                feats = s.features.unsqueeze(0).to(self.device, dtype=torch.float16)  # [1, 4096, 64]
                decoded = vae.decode(feats)  # [1, 4096, 1024]
                raw = vae.latents2mesh(
                    decoded,
                    bounds=bounds,
                    mc_level=mc_level,
                    num_chunks=num_chunks,
                    octree_resolution=octree_resolution,
                    enable_pbar=False,
                )

                got_mesh = False
                for output in raw:
                    if output is not None and output.mesh_v.shape[0] >= 3:
                        v = (output.mesh_v * (octree_resolution + 1) + bounds) / octree_resolution
                        meshes_out.append(Meshes.from_data(
                            vertices=torch.from_numpy(v.astype(np.float32)) * s.scale.item(),
                            faces=torch.from_numpy(np.asarray(output.mesh_f[:, ::-1].copy())).long(),
                        ))
                        got_mesh = True
                if not got_mesh:
                    meshes_out.append(Meshes.from_data(
                        vertices=torch.from_numpy(_placeholder_verts.copy()),
                        faces=torch.from_numpy(_placeholder_faces.copy()).long(),
                    ))
                torch.cuda.synchronize()
                torch.cuda.empty_cache()

        return Meshes.stack(meshes_out, dim=0).to(self.device)


# ---------------------------------------------------------------------------
# MultiViewVecSet
# ---------------------------------------------------------------------------


@dataclass
class MultiViewVecSet(TensorDataclass):

    """Multi-view images paired with a VecSet target — training sample type."""

    vecset: VecSet = VecSet[...]
    views: PosedViews = PosedViews[...]


    def as_multiview_meshes(self) -> MultiViewMeshes:
        return MultiViewMeshes(
            meshes=self.vecset.as_mesh(),
            views=self.views,
        )
