from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn.functional as F
from jaxtyping import Float32
from torch import Tensor

from merm.utils.decorator import cache
from merm.utils.tensor_dataclass import Float, Size, TensorDataclass

from merm.representations.meshes import Meshes
from merm.representations.functional import iter_batch
from . import _vanilla


@cache(maxsize=8)
def _vanilla_flexicubes(device: torch.device) -> _vanilla.FlexiCubes:
    return _vanilla.FlexiCubes(device=device)

@cache(maxsize=8)
def _build_cubes(resolution: int, device: torch.device) -> Tuple[
    Float32[Tensor, "V 3"],
    Float32[Tensor, "F 8"],
    Float32[Tensor, "E 2"],
]:
    flexicubes = _vanilla_flexicubes(device)
    vertices, indices = flexicubes.construct_voxel_grid(resolution)
    assert vertices.shape == ((resolution+1)**3, 3)
    assert indices.shape == (resolution**3, 8)
    all_edges = indices[:, flexicubes.cube_edges].reshape(-1, 2)
    grid_edges = torch.unique(all_edges, dim=0)
    return vertices.flip(-1).contiguous(), indices, grid_edges

@dataclass
class FlexiCubes(TensorDataclass):

    resolution: int = Size.Dynamic
    deforms: Tensor = Float[..., resolution+1, resolution+1, resolution+1, 3]
    isovalues: Tensor = Float[..., resolution+1, resolution+1, resolution+1, 1]
    alphas: Optional[Tensor] = Float[..., resolution, resolution, resolution, 8]
    betas: Optional[Tensor] = Float[..., resolution, resolution, resolution, 12]
    gammas: Optional[Tensor] = Float[..., resolution, resolution, resolution, 1]

    @classmethod
    def from_rand_init(
        cls,
        resolution: int,
        *,
        device: Optional[torch.device] = None,
        sdf_bias: float = 0.4,
    ) -> FlexiCubes:
        return cls(
            resolution=resolution,
            deforms=torch.zeros(resolution+1, resolution+1, resolution+1, 3, device=device),
            isovalues=(
                (torch.rand(resolution+1, resolution+1, resolution+1, 1, device=device) - 0.5 + sdf_bias) *
                (4. / resolution)
            ),
            alphas=torch.zeros(resolution, resolution, resolution, 8, device=device),
            betas=torch.zeros(resolution, resolution, resolution, 12, device=device),
            gammas=torch.zeros(resolution, resolution, resolution, 1, device=device),
        )

    def extract_isosurface(self, *, training: bool = False, bound: float = 0.5) -> Tuple[Meshes, Tensor, Tensor]:
        extractor = _vanilla_flexicubes(self.device)
        cube_verts, cube_inds, grid_edges = _build_cubes(self.resolution, self.device) # [(R+1)^3, 3], [R^3, 8], [E, 2]
        meshes = []
        L_devs = []
        sdf_entropies = []
        for s in iter_batch(self.shape):
            cube_verts = cube_verts + (1 - 1e-8) * bound / self.resolution * self.deforms[s].view(-1, 3).tanh()
            vertices, faces, L_dev = extractor(
                x_nx3=cube_verts,
                s_n=self.isovalues[s].flatten(),
                res=self.resolution,
                cube_fx8=cube_inds,
                beta_fx12=self.betas[s].view(-1, 12),
                alpha_fx8=self.alphas[s].view(-1, 8),
                gamma_f=self.gammas[s].flatten(),
                training=training,
            )
            L_dev = L_dev.mean()
            if training:
                edge_sdfs = self.isovalues[s].flatten()[grid_edges]
                edge_sdfs = edge_sdfs[(edge_sdfs[..., 0]).sign() != (edge_sdfs[..., 1]).sign()]
                sdf_entropy = (
                    F.binary_cross_entropy_with_logits(edge_sdfs[..., 0], (edge_sdfs[..., 1] > 0).float()) +
                    F.binary_cross_entropy_with_logits(edge_sdfs[..., 1], (edge_sdfs[..., 0] > 0).float())
                ).mean()
            else:
                sdf_entropy = torch.zeros_like(L_dev)
            meshes.append(Meshes.from_data(vertices=vertices, faces=faces[..., [0, 2, 1]].contiguous()))
            L_devs.append(L_dev)
            sdf_entropies.append(sdf_entropy)
        return (
            Meshes.stack(meshes, dim=0).view(self.shape),
            torch.stack(L_devs).view(self.shape),
            torch.stack(sdf_entropies).view(self.shape),
        )
