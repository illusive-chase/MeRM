"""Native chamfer-based mesh metrics with optional camera-based visibility filtering."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
import trimesh
from jaxtyping import Bool, Float
from torch import Tensor

from merm.representations import Cameras, Meshes

from .chamfer import ChamferDistance


def sample_mesh_surface(
    mesh: Meshes,
    num_samples: int,
    *,
    face_mask: Optional[Bool[Tensor, ' F']] = None,
) -> Float[Tensor, 'S 3']:
    """Sample points uniformly on a scalar mesh surface using trimesh (area-weighted).

    Args:
        mesh: Scalar `Meshes` (shape == ()).
        num_samples: Number of points to sample.
        face_mask: Optional [F] boolean mask. Faces where mask is False contribute zero
            weight. If every face is masked out the mask is ignored to avoid empty draws.

    Returns:
        positions: [num_samples, 3] tensor on `mesh.device`.
    """
    assert mesh.shape == (), f'Expected scalar mesh, got shape {mesh.shape}'
    fstart, fend = mesh.face_indices.detach().cpu().flatten().tolist()
    vstart, vend = mesh.vertex_indices.detach().cpu().flatten().tolist()
    verts_np = mesh.vertices[vstart:vend].detach().cpu().numpy()
    faces_np = (mesh.faces[fstart:fend] - vstart).detach().cpu().numpy()

    tm = trimesh.Trimesh(vertices=verts_np, faces=faces_np, process=False)

    face_weight: Optional[np.ndarray] = None
    if face_mask is not None:
        assert face_mask.shape == (fend - fstart,), (face_mask.shape, fend - fstart)
        mask_np = face_mask.detach().cpu().numpy().astype(np.float64)
        weighted = tm.area_faces * mask_np
        if weighted.sum() > 0:
            face_weight = weighted

    points, _ = trimesh.sample.sample_surface(tm, num_samples, face_weight=face_weight)
    return torch.from_numpy(np.asarray(points, dtype=np.float32)).to(mesh.device)


@torch.autocast(device_type="cuda", dtype=torch.float32)
def get_visible_face_mask(
    mesh: Meshes,
    cameras: Cameras,
    *,
    width: int,
    height: int,
) -> Bool[Tensor, ' F']:
    """Render a scalar mesh from V cameras and return [F] mask of faces visible in any view.

    Uses nvdiffrast single-layer rasterization (closest hit per pixel). Face IDs are read
    from the rast triangle-id channel; back-facing triangles that are occluded by front
    faces are not marked visible. Resolution is (height, width).
    """
    import nvdiffrast.torch as dr
    assert mesh.shape == (), f'Expected scalar mesh, got shape {mesh.shape}'
    assert mesh.is_cuda, 'Visibility rendering requires CUDA mesh.'
    assert cameras.is_cuda and cameras.numel() > 0
    cameras_flat = cameras.flatten()  # [V]

    vstart, vend = mesh.vertex_indices.view(2).detach().cpu().tolist()
    fstart, fend = mesh.face_indices.view(2).detach().cpu().tolist()
    nf = fend - fstart
    vertices = mesh.vertices[vstart:vend]  # [Nv, 3]
    indices = (mesh.faces[fstart:fend].int() - vstart).contiguous()  # [Nf, 3]

    homog = torch.cat((vertices, torch.ones_like(vertices[..., :1])), dim=-1)  # [Nv, 4]
    mvs = cameras_flat.get_view_matrix()  # [V, 4, 4]
    mvps = cameras_flat.get_projection_matrix(width=width, height=height) @ mvs  # [V, 4, 4]
    projected = torch.einsum('vij,nj->vni', mvps, homog).contiguous()  # [V, Nv, 4]

    ctx = dr.RasterizeCudaContext(mesh.device)
    rast, _ = dr.rasterize(ctx, projected, indices, resolution=(height, width))
    # rast[..., 3] stores triangle_id + 1 (0 = miss).
    tri_ids = rast[..., 3].flatten().long() - 1
    visible_ids = tri_ids[tri_ids >= 0].unique()
    mask = torch.zeros(nf, dtype=torch.bool, device=mesh.device)
    if visible_ids.numel() > 0:
        mask[visible_ids] = True
    return mask


def chamfer_fscore(
    points_a: Float[Tensor, 'S 3'],
    points_b: Float[Tensor, 'T 3'],
    *,
    threshold: float,
) -> tuple[Float[Tensor, ''], Float[Tensor, '']]:
    """
    (chamfer, F-score) between two point sets.

    Chamfer is the symmetric mean of *squared* nearest-neighbor distances; `threshold` is
    likewise compared against squared distances (repo convention, see `ChamferDistance`).
    """
    dist_ab, dist_ba = ChamferDistance()(points_a, points_b)
    precision_ab = (dist_ab < threshold).float().mean()
    precision_ba = (dist_ba < threshold).float().mean()
    fscore = 2 * precision_ab * precision_ba / (precision_ab + precision_ba).clamp(min=1e-10)
    return dist_ab.mean() + dist_ba.mean(), fscore


def _sample_count(mesh: Meshes, target_num_points: Optional[int]) -> int:
    return max(mesh.num_faces * 10, 100000) if target_num_points is None else target_num_points


def _sample_with_visibility(
    mesh: Meshes,
    *,
    target_num_points: Optional[int],
    cameras: Optional[Cameras],
    visibility_resolution: int,
) -> Float[Tensor, 'S 3']:
    face_mask = None
    if cameras is not None:
        face_mask = get_visible_face_mask(
            mesh, cameras, width=visibility_resolution, height=visibility_resolution,
        )
    return sample_mesh_surface(mesh, _sample_count(mesh, target_num_points), face_mask=face_mask)


@dataclass
class ChamferDistanceMetric:
    """Chamfer distance between two scalar meshes.

    Returns the symmetric mean of squared nearest-neighbor distances.
    """

    target_num_points: Optional[int] = None
    visibility_resolution: int = 512

    def __call__(
        self,
        a: Meshes,
        b: Meshes,
        *,
        a_cameras: Optional[Cameras] = None,
        b_cameras: Optional[Cameras] = None,
    ) -> Float[Tensor, '']:
        """Compute chamfer distance, optionally restricting samples to camera-visible faces."""
        points_a = _sample_with_visibility(
            a, target_num_points=self.target_num_points,
            cameras=a_cameras, visibility_resolution=self.visibility_resolution,
        )
        points_b = _sample_with_visibility(
            b, target_num_points=self.target_num_points,
            cameras=b_cameras, visibility_resolution=self.visibility_resolution,
        )
        dist_ab, dist_ba = ChamferDistance()(points_a, points_b)
        return dist_ab.mean() + dist_ba.mean()


@dataclass
class ChamferDistanceFscoreMetric:
    """Chamfer distance plus F-score at the given squared-distance threshold.

    F-score = 2 * P_ab * P_ba / (P_ab + P_ba), where P_xy is the fraction of nearest-
    neighbor squared distances below `threshold`.
    """

    threshold: float = 0.001
    target_num_points: Optional[int] = None
    visibility_resolution: int = 512

    def __call__(
        self,
        a: Meshes,
        b: Meshes,
        *,
        a_cameras: Optional[Cameras] = None,
        b_cameras: Optional[Cameras] = None,
    ) -> tuple[Float[Tensor, ''], Float[Tensor, '']]:
        """Compute (chamfer, F-score), optionally restricted to camera-visible faces."""
        points_a = _sample_with_visibility(
            a, target_num_points=self.target_num_points,
            cameras=a_cameras, visibility_resolution=self.visibility_resolution,
        )
        points_b = _sample_with_visibility(
            b, target_num_points=self.target_num_points,
            cameras=b_cameras, visibility_resolution=self.visibility_resolution,
        )
        return chamfer_fscore(points_a, points_b, threshold=self.threshold)
