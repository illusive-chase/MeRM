from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import NoReturn, Optional

import numpy as np
import torch
import trimesh
from torch import Tensor

from merm.utils.tensor_dataclass import Float, Size, TensorDataclass


def _mesh2sdf_compute(
    vertices: np.ndarray,
    faces: np.ndarray,
    size: int,
    fix: bool = False,
    level: Optional[float] = None,
    return_mesh: bool = False,
):
    r'''
    Converts a input mesh to signed distance field (SDF).

    Args:
        vertices (np.ndarray): The vertices of the input mesh, the vertices MUST be
            in range [-1, 1].
        faces (np.ndarray): The faces of the input mesh.
        size (int): The resolution of the resulting SDF.
        fix (bool): If the input mesh is not watertight, set :attr:`fix` as True.
        level (float): The value used to extract level sets when :attr:`fix` is True,
            with a default value of 0.015 (as a reference 2/128 = 0.015625). And the
            recommended default value is 2/size.
        return_mesh (bool): If True, also return the fixed mesh.
    '''

    import mesh2sdf.core
    import skimage

    # compute sdf
    if not fix:
        sdf = mesh2sdf.core.compute(vertices, faces, size)
        return (sdf, trimesh.Trimesh(vertices, faces)) if return_mesh else sdf

    sdf = mesh2sdf.core.compute(vertices * (size / (size + 1)), faces, size + 1)
    # NOTE: the negative value is not reliable if the mesh is not watertight
    sdf = np.abs(sdf)
    vertices, faces, _, _ = skimage.measure.marching_cubes(sdf, (1.2 / size) if level is None else level)
    vertices = ((vertices - 0.5) / (size + 1)) * 2 - 1

    # keep the max component of the extracted mesh
    mesh = trimesh.Trimesh(vertices, faces)
    sdf = None
    for component in mesh.split(only_watertight=False):
        # re-compute sdf
        local_sdf = mesh2sdf.core.compute(component.vertices, component.faces, size)
        sdf = (
            np.where(np.abs(local_sdf) < np.abs(sdf), local_sdf, sdf)
            if sdf is not None
            else local_sdf
        )
    return (sdf, mesh) if return_mesh else sdf


@dataclass
class IsoCubes(TensorDataclass):
    resolution: int = Size.Dynamic
    isovalues: Tensor = Float[..., resolution, resolution, resolution]
    min_bounds: Tensor = Float[..., 3]
    max_bounds: Tensor = Float[..., 3]

    @classmethod
    def from_mesh_file(
        cls,
        mesh_file: Path,
        *,
        bound: float = 0.5,
        strict: bool = False,
        resolution: int = 64,
    ) -> IsoCubes:
        assert mesh_file.exists()
        mesh = trimesh.load_mesh(mesh_file, process=False)
        if strict:
            assert not mesh.is_empty
        elif mesh.is_empty:
            warnings.warn(f'Mesh {mesh_file} is empty')
            return IsoCubes(
                isovalues=torch.ones(resolution, resolution, resolution, dtype=torch.float32),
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

        isovalues = _mesh2sdf_compute(
            vertices[..., ::-1] / bound,
            mesh.faces,
            size=resolution,
            fix=True,
        )

        return IsoCubes(
            isovalues=torch.from_numpy(isovalues).float(),
            min_bounds=torch.full((3,), -bound, dtype=torch.float32),
            max_bounds=torch.full((3,), bound, dtype=torch.float32),
        )


