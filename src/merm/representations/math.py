from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F
from jaxtyping import Float32
from torch import Tensor


def get_random_sphere_sample(num: int, *, device: Optional[torch.device] = None) -> Float32[Tensor, "N 3"]:
    z = 2.0 * torch.rand(num, device=device) - 1.0     # Uniformly sampled z-coordinates
    z_ = (1 - z ** 2).sqrt()
    theta = 2 * torch.pi * torch.rand(num, device=device)  # Uniformly sampled azimuthal angles
    return torch.stack((theta.cos() * z_, theta.sin() * z_, z), dim=-1)

def get_even_sphere_sample(num: int, *, device: Optional[torch.device] = None) -> Float32[Tensor, "N 3"]:
    phi = torch.linspace(1 / num - 1, 1 - 1 / num, num, device=device).acos()
    theta = ((num * torch.pi) ** 0.5) * phi
    return torch.stack((theta.cos() * phi.sin(), theta.sin() * phi.sin(), phi.cos()), dim=-1)

def get_rotation_from_axis_angle(
    *,
    axis: Float32[Tensor, "*bs 3"],
    angle: Float32[Tensor, "*bs 1"],
) -> Float32[Tensor, "*bs 3 3"]:
    axis = axis / axis.norm(dim=-1, keepdim=True)
    cos = angle[..., None].cos()               # [..., 1, 1]
    sin = angle[..., None].sin()               # [..., 1, 1]
    skew_mat = get_skew_from_cross(axis)       # [..., 3, 3]
    R = cos * torch.eye(3, device=axis.device) + (1 - cos) * (axis[..., None] @ axis[..., None, :]) + sin * skew_mat
    return R

def get_random_quaternion(
    *size: int,
    device: Optional[torch.device] = None,
) -> Float32[Tensor, "*bs 4"]:
    u = torch.rand(size, device=device)
    v = torch.rand(size, device=device) * (2 * torch.pi)
    w = torch.rand(size, device=device) * (2 * torch.pi)
    return torch.stack([
        torch.sqrt(1 - u) * torch.sin(v),
        torch.sqrt(1 - u) * torch.cos(v),
        torch.sqrt(u) * torch.sin(w),
        torch.sqrt(u) * torch.cos(w),
    ], dim=-1)

def quat2rot(non_unit_quats: Float32[Tensor, "... 4"]) -> Float32[Tensor, "... 3 3"]:
    quats = safe_normalize(non_unit_quats.type(torch.float32))
    i, j, k, r = torch.unbind(quats, -1)
    o = torch.stack((
        1 - 2.0 * (j * j + k * k),
        2.0 * (i * j - k * r),
        2.0 * (i * k + j * r),
        2.0 * (i * j + k * r),
        1 - 2.0 * (i * i + k * k),
        2.0 * (j * k - i * r),
        2.0 * (i * k - j * r),
        2.0 * (j * k + i * r),
        1 - 2.0 * (i * i + j * j),
    ), dim=-1)
    return o.reshape(quats.shape[:-1] + (3, 3)).type(non_unit_quats.dtype)

def rot2quat(rots: Float32[Tensor, "... 3 3"]) -> Float32[Tensor, "... 4"]:
    batch_dim = rots.shape[:-2]
    m00, m01, m02, m10, m11, m12, m20, m21, m22 = torch.unbind(rots.reshape(*batch_dim, 9), dim=-1)

    # See https://www.euclideanspace.com/maths/geometry/rotations/conversions/matrixToQuaternion/
    # The quaternion format is (i, j, k, r), where r is the real part.
    # q stores the squared quaternion components scaled by 4.
    # q = (4r^2, 4i^2, 4j^2, 4k^2)
    q = torch.stack([
        1.0 + m00 + m11 + m22,
        1.0 + m00 - m11 - m22,
        1.0 - m00 + m11 - m22,
        1.0 - m00 - m11 + m22,
    ], dim=-1)

    # Take the square root of q, handling negative values due to numerical errors.
    # q_sqrt = (2|r|, 2|i|, 2|j|, 2|k|)
    q_sqrt = torch.sqrt(F.relu(q))

    # Create four candidate quaternions, each scaled by 4*component.
    # The order of candidates corresponds to the argmax of q: (r, i, j, k).
    quat_candidates_scaled = torch.stack([
        # Case 1: r is largest. Scaled by 4r.
        # (4ri, 4rj, 4rk, 4rr) = (m21-m12, m02-m20, m10-m01, 4r^2)
        torch.stack([m21 - m12, m02 - m20, m10 - m01, q[..., 0]], dim=-1),
        # Case 2: i is largest. Scaled by 4i.
        # (4ii, 4ij, 4ik, 4ir) = (4i^2, m10+m01, m20+m02, m21-m12)
        torch.stack([q[..., 1], m10 + m01, m20 + m02, m21 - m12], dim=-1),
        # Case 3: j is largest. Scaled by 4j.
        # (4ji, 4jj, 4jk, 4jr) = (m10+m01, 4j^2, m21+m12, m02-m20)
        torch.stack([m10 + m01, q[..., 2], m21 + m12, m02 - m20], dim=-1),
        # Case 4: k is largest. Scaled by 4k.
        # (4ki, 4kj, 4kk, 4kr) = (m20+m02, m21+m12, 4k^2, m10-m01)
        torch.stack([m20 + m02, m21 + m12, q[..., 3], m10 - m01], dim=-1),
    ], dim=-2)

    # For each candidate, we divide by its scale factor (4 * component).
    # The denominator is 2 * q_sqrt.
    denominators = (2.0 * q_sqrt[..., None]).clamp_min(1e-6)
    quat_candidates = quat_candidates_scaled / denominators

    # if not for numerical problems, quat_candidates[i] should be same (up to a sign),
    # forall i; we pick the best-conditioned one (with the largest denominator)
    return quat_candidates[F.one_hot(q.argmax(dim=-1), num_classes=4) > 0.5, :].reshape(*batch_dim, 4)

def rotate_vec(q_rot: Float32[Tensor, "... 4"], vec: Float32[Tensor, "... 3"]) -> Float32[Tensor, "... 3"]:
    vec = torch.cat((vec, torch.ones_like(vec[..., :1])), dim=-1) # [..., 4]
    q_rot_conj = torch.cat((-q_rot[..., :3], q_rot[..., 3:]), dim=-1)
    return rotate_quat(rotate_quat(q_rot, vec), q_rot_conj)[..., :3]

def rotate_quat(q_rot: Float32[Tensor, "... 4"], q: Float32[Tensor, "... 4"]) -> Float32[Tensor, "... 4"]:
    x1, y1, z1, w1 = q_rot[..., 0], q_rot[..., 1], q_rot[..., 2], q_rot[..., 3]
    x2, y2, z2, w2 = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    x = w1*x2 + x1*w2 + y1*z2 - z1*y2
    y = w1*y2 - x1*z2 + y1*w2 + z1*x2
    z = w1*z2 + x1*y2 - y1*x2 + z1*w2
    w = w1*w2 - x1*x2 - y1*y2 - z1*z2
    return torch.stack((x, y, z, w), dim=-1)

def safe_normalize(vectors: Float32[Tensor, "... C"], *, eps: float = 1e-6) -> Float32[Tensor, "... C"]:
    dtype = vectors.dtype
    vectors = vectors.type(torch.float32)
    lengths = vectors.norm(dim=-1, keepdim=True) # [..., 1]
    results = torch.where(
        lengths < eps,
        torch.cat((torch.zeros(vectors.shape[-1] - 1), torch.ones(1))).to(vectors),
        vectors / lengths.clamp_min(eps),
    )
    if torch.is_anomaly_enabled():
        assert (results.detach().norm(dim=-1) - 1).abs().max() < eps
    return results.type(dtype)

def get_skew_from_cross(cross: Float32[Tensor, "*bs 3"]) -> Float32[Tensor, "*bs 3 3"]:
    # [0, -v[2], v[1]]
    # [v[2], 0, -v[0]]
    # [-v[1], v[0], 0]

    zeros = torch.zeros_like(cross[..., 0])    # [...]
    return torch.stack((
        zeros, -cross[..., 2], cross[..., 1],
        cross[..., 2], zeros, -cross[..., 0],
        -cross[..., 1], cross[..., 0], zeros
    ), dim=-1).view(*cross.shape, 3)           # [..., 3, 3]

def get_rotation_from_relative_vectors(
    a: Float32[Tensor, "*bs 3"],
    b: Float32[Tensor, "*bs 3"],
    *,
    eps: float = 1e-6,
) -> Float32[Tensor, "*bs 3 3"]:
    """
    Compute the rotation matrix that rotates vector a to vector b.

    Args:
        a: The vector to rotate.
        b: The vector to rotate to.
    Returns:
        The rotation matrix.
    """
    a = a / a.norm(dim=-1, keepdim=True)       # [..., 3]
    b = b / b.norm(dim=-1, keepdim=True)       # [..., 3]
    c = (a * b).sum(-1)                        # [...]
    invalid_mask = c < -1 + eps                # [...]

    # If vectors are exactly opposite, we add a little noise to one of them
    if invalid_mask.any():
        offset = torch.where(invalid_mask[..., None], (torch.rand(a.shape, device=a.device) - 0.5) * 0.01, 0)
        return get_rotation_from_relative_vectors(a + offset, b)

    v = torch.cross(a.expand(*c.shape, 3), b.expand(*c.shape, 3), dim=-1) # [..., 3]
    s = v.norm(dim=-1)                                                    # [...]
    skew_sym_mat = get_skew_from_cross(v)                                 # [..., 3, 3]
    factor = ((1 - c) / (s ** 2 + eps))                                   # [...]
    return torch.eye(3, device=a.device) + skew_sym_mat + skew_sym_mat @ skew_sym_mat * factor[..., None, None]

def least_squares(A: Float32[Tensor, "M N"], b: Optional[Float32[Tensor, "M K"]] = None) -> Float32[Tensor, "N K"]:
    assert A.ndim == 2
    assert A.shape[0] >= A.shape[1], "A.shape[0] must be larger than A.shape[1]."
    if b is None:
        _, _, Vt = torch.linalg.svd(A)
        return Vt[-1].unsqueeze(-1)
    return torch.linalg.lstsq(A, b).solution
