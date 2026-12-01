"""
Sparse cross-attention via ray-voxel intersection.

Restricts cross-attention so that each 3D voxel query only attends to
visual tokens whose rays pass through it, using ``Voxels.query_ray_intersections``
to determine the sparse connectivity.
"""

from __future__ import annotations
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from merm.nn import sparse as sp

from typing import List, NamedTuple, Optional

import torch
from torch import Tensor

from .. import VarLenTensor, config

__all__ = [
    'SparseCrossAttnMap',
    'SparseCrossAttnMask',
    'SparseCrossAttnBlockMap',
    'sparse_cross_scaled_dot_product_attention',
    'sparse_cross_masked_attention',
    'sparse_cross_block_attention',
    'compute_ray_voxel_intersections',
    'build_sparse_cross_attn_map',
    'build_sparse_cross_attn_mask',
    'build_sparse_cross_attn_block_map',
]


class SparseCrossAttnMap(NamedTuple):

    """
    Pre-computed sparse connectivity for cross-attention.

    Stores gathered KV indices and cumulative sequence lengths so that
    ``flash_attn_varlen`` / xformers can run per-voxel variable-length
    cross-attention without materialising the full attention matrix.
    """

    gather_indices: Tensor
    """[T_gathered] indices into the packed KV tensor."""
    cu_seqlens_q: Tensor
    """[T_q + 1] cumulative query lengths (0, 1, 2, …, T_q)."""
    cu_seqlens_kv: Tensor
    """[T_q + 1] cumulative KV lengths per query."""
    max_kv_seqlen: int
    """Maximum KV sequence length across all queries."""


class SparseCrossAttnMask(NamedTuple):

    """
    Dense boolean mask for cross-attention.

    Instead of gathering K/V with indices, stores a ``[T_q, T_kv]`` boolean
    mask that is converted to an additive bias for xformers attention.
    """

    mask: Tensor
    """[T_q, T_kv] bool — True means the query may attend to that KV token."""


class SparseCrossAttnBlockMap(NamedTuple):

    """
    Block-mode sparse cross-attention map.

    Groups nearby voxels into spatial blocks (e.g. 2×2×2), gathers the union
    of KV tokens per block, and uses a dense intra-block bias for exact
    per-voxel masking.  This is a memory/speed trade-off between the
    per-voxel ``SparseCrossAttnMap`` (high KV redundancy) and the global
    ``SparseCrossAttnMask`` (huge dense mask).
    """

    q_indices: Tensor
    """[N_blocks, max_q_per_block] global Q indices per block, -1 for padding."""
    kv_indices: Tensor
    """[N_blocks, max_kv_per_block] global KV indices per block, -1 for padding."""
    attn_bias: Tensor
    """[N_blocks, 1, max_q_per_block, max_kv_padded] float bias (0 / -inf)."""
    q_counts: Tensor
    """[N_blocks] actual Q count per block."""
    q_reorder: Tensor
    """[T_q, 2] maps each original voxel to (block_idx, slot_in_block)."""
    num_heads: int
    """Number of attention heads (for expanding bias)."""


# ---------------------------------------------------------------------------
# Attention kernel (gather-based)
# ---------------------------------------------------------------------------

def sparse_cross_scaled_dot_product_attention(
    q: VarLenTensor,
    k: VarLenTensor,
    v: VarLenTensor,
    attn_map: SparseCrossAttnMap,
) -> VarLenTensor:
    """
    Run cross-attention with sparse voxel-ray connectivity.

    Args:
        q: Query tensor ``[N, *, H, C]`` (sparse voxel tokens).
        k: Key tensor ``[N, *, H, C]`` (packed visual tokens).
        v: Value tensor ``[N, *, H, C]`` (packed visual tokens).
        attn_map: Pre-computed sparse connectivity map.

    Returns:
        Output tensor with the same layout as *q*.
    """
    gathered_k = k.feats[attn_map.gather_indices]  # [T_gathered, H, C]
    gathered_v = v.feats[attn_map.gather_indices]  # [T_gathered, H, C]
    q_feats = q.feats  # [T_q, H, C]

    if config.ATTN == 'xformers':
        import xformers.ops as xops

        T_q = q_feats.shape[0]
        q_seqlen = [1] * T_q
        kv_seqlen = (attn_map.cu_seqlens_kv[1:] - attn_map.cu_seqlens_kv[:-1]).tolist()
        mask = xops.fmha.attn_bias.BlockDiagonalMask.from_seqlens(q_seqlen, kv_seqlen)
        out = xops.memory_efficient_attention(
            q_feats.unsqueeze(0),
            gathered_k.unsqueeze(0),
            gathered_v.unsqueeze(0),
            mask,
        )[0]
    elif config.ATTN == 'flash_attn':
        import flash_attn

        out = flash_attn.flash_attn_varlen_func(
            q_feats, gathered_k, gathered_v,
            attn_map.cu_seqlens_q,
            attn_map.cu_seqlens_kv,
            max_seqlen_q=1,
            max_seqlen_k=attn_map.max_kv_seqlen,
        )
    elif config.ATTN == 'flash_attn_3':
        import flash_attn_interface as flash_attn_3

        out = flash_attn_3.flash_attn_varlen_func(
            q_feats, gathered_k, gathered_v,
            attn_map.cu_seqlens_q,
            attn_map.cu_seqlens_kv,
            1,
            attn_map.max_kv_seqlen,
        )
    else:
        raise ValueError(f'Unknown attention backend: {config.ATTN}')

    return q.replace(out)


# ---------------------------------------------------------------------------
# Ray-voxel intersection (cached per resolution)
# ---------------------------------------------------------------------------

@torch.no_grad()
def compute_ray_voxel_intersections(
    cameras,
    *,
    image_height: int,
    image_width: int,
    patch_size: int,
    voxel_resolution: int,
    bound: float = 0.5,
) -> tuple[Tensor, Tensor]:
    """
    Cast rays from patch centres and find voxel-grid intersections.

    Args:
        cameras: ``Cameras`` with shape ``[B, V]``.
        image_height: Full image height in pixels.
        image_width: Full image width in pixels.
        patch_size: Tokeniser patch size (pixels).
        voxel_resolution: Voxel grid resolution *R*.
        bound: Spatial half-extent of the voxel grid.

    Returns:
        ``(ray_codes, ray_valid)`` each of shape ``[B, V*Nh*Nw, 3R]``.
        ``ray_codes`` contains linearised voxel indices (``x*R² + y*R + z``).
    """
    from merm.representations import Voxels

    R = voxel_resolution
    device = cameras.device

    # Dummy voxels for geometric ray-tracing only (occupancy unused).
    dummy_voxels = Voxels.from_data(
        torch.empty((R, R, R), dtype=torch.bool, device=device),
        bound=bound,
    )

    # Patch-centre pixel coordinates.
    ph = torch.arange(patch_size // 2, image_height, patch_size, device=device)
    pw = torch.arange(patch_size // 2, image_width, patch_size, device=device)

    # Per-pixel rays: cameras.ray_embed('raw', …) → [B, V, 6, H, W]
    raw_rays = cameras.ray_embed('raw', height=image_height, width=image_width)
    # Sample at patch centres → [B, V, 6, Nh, Nw]
    patch_rays = raw_rays[:, :, :, ph][:, :, :, :, pw]
    B, V = patch_rays.shape[:2]
    Nh, Nw = len(ph), len(pw)

    all_codes: list[Tensor] = []
    all_valid: list[Tensor] = []

    for b in range(B):
        # Flatten all views for this batch element → [V*Nh*Nw, 6]
        rays_b = patch_rays[b].permute(0, 2, 3, 1).reshape(V * Nh * Nw, 6)
        ray_o = rays_b[:, :3]
        ray_d = rays_b[:, 3:]
        inds, _nrms, valid = dummy_voxels.query_ray_intersections(ray_o, ray_d)
        # inds: [N_rays, 3R, 3]  valid: [N_rays, 3R]
        codes = inds[..., 0] * (R * R) + inds[..., 1] * R + inds[..., 2]  # [N_rays, 3R]
        all_codes.append(codes)
        all_valid.append(valid)

    return torch.stack(all_codes), torch.stack(all_valid)  # [B, V*Nh*Nw, 3R]


# ---------------------------------------------------------------------------
# Build the sparse attention map
# ---------------------------------------------------------------------------

@torch.no_grad()
def build_sparse_cross_attn_map(
    ray_codes: Tensor,
    ray_valid: Tensor,
    query: 'sp.SparseTensor',
    kv_layout: List[slice],
    masks: Optional[Tensor] = None,
) -> SparseCrossAttnMap:
    """
    Build a :class:`SparseCrossAttnMap` from ray intersection data.

    Args:
        ray_codes: ``[B, N_patches, 3R]`` linearised voxel codes per ray.
        ray_valid: ``[B, N_patches, 3R]`` validity mask per intersection.
        query: Sparse voxel query tensor whose ``.coords`` are ``[T, 4]``
            with columns ``(batch, x, y, z)``.
        kv_layout: Layout of the packed KV ``VarLenTensor`` (list of slices).
        masks: Optional ``[B, N_patches, 1]`` mask used by ``pack_cond``.
            When provided, only masked-in patches are present in the packed KV.

    Returns:
        A :class:`SparseCrossAttnMap` ready for
        :func:`sparse_cross_scaled_dot_product_attention`.
    """
    device = ray_codes.device
    B = ray_codes.shape[0]
    N_patches = ray_codes.shape[1]
    R3 = ray_codes.shape[2]  # 3 * R
    R_cubed = int(ray_codes.max().item()) + 1  # upper bound for lookup table
    coords = query.coords  # [T_q, 4]

    # --- 1. Build dense-to-sparse lookup per batch element ----------------
    # Linearise sparse voxel coords the same way as ray_codes.
    R = round(R3 / 3)
    sparse_codes = coords[:, 1] * (R * R) + coords[:, 2] * R + coords[:, 3]  # [T_q]

    # Compute local (within-batch) sparse indices.
    local_sparse_idx = torch.zeros(coords.shape[0], dtype=torch.long, device=device)
    for b in range(B):
        sl = query.layout[b]
        local_sparse_idx[sl] = torch.arange(sl.stop - sl.start, device=device)

    dense_to_sparse = torch.full((B, max(R_cubed, 1)), -1, dtype=torch.long, device=device)
    batch_ids = coords[:, 0].long()
    dense_to_sparse[batch_ids, sparse_codes] = local_sparse_idx

    # --- 2. Build original-patch → packed-KV index mapping ----------------
    if masks is not None:
        # masks: [B, N_patches, 1]
        mask_flat = masks.squeeze(-1).bool()  # [B, N_patches]
        # cumsum gives packed position; subtract 1 so first valid token → 0
        packed_idx_map = mask_flat.long().cumsum(1) - 1  # [B, N_patches]
    else:
        mask_flat = None
        packed_idx_map = torch.arange(N_patches, device=device).unsqueeze(0).expand(B, -1)

    # --- 3. For each batch, invert ray→voxel to voxel→ray ----------------
    gather_indices_list: list[Tensor] = []
    kv_counts_list: list[Tensor] = []  # per-voxel KV counts

    for b in range(B):
        n_voxels_b = query.layout[b].stop - query.layout[b].start
        kv_offset = kv_layout[b].start

        # Map ray intersection codes to sparse voxel indices.
        hit_sparse = dense_to_sparse[b, ray_codes[b]]  # [N_patches, 3R]
        valid_hit = (hit_sparse >= 0) & ray_valid[b]  # [N_patches, 3R]

        # Patch index grid: which patch does each hit belong to?
        patch_idx = torch.arange(N_patches, device=device).unsqueeze(1).expand_as(hit_sparse)

        # Filter to valid hits.
        voxel_ids = hit_sparse[valid_hit]   # [H]
        patch_ids = patch_idx[valid_hit]    # [H]

        # Filter by mask (only keep patches that survived masking).
        if mask_flat is not None:
            patch_mask_ok = mask_flat[b, patch_ids]
            voxel_ids = voxel_ids[patch_mask_ok]
            patch_ids = patch_ids[patch_mask_ok]

        # Convert patch ids to packed KV indices.
        kv_ids = packed_idx_map[b, patch_ids] + kv_offset  # [H']

        # Deduplicate (voxel, kv) pairs and sort by voxel index.
        if voxel_ids.numel() > 0:
            pair_codes = voxel_ids * (kv_layout[-1].stop + 1) + kv_ids
            unique_pair_codes = pair_codes.unique(sorted=True)
            divisor = kv_layout[-1].stop + 1
            unique_voxel = unique_pair_codes // divisor
            unique_kv = unique_pair_codes % divisor

            sort_idx = unique_voxel.argsort(stable=True)
            sorted_voxel = unique_voxel[sort_idx]
            sorted_kv = unique_kv[sort_idx]

            counts = torch.zeros(n_voxels_b, dtype=torch.long, device=device)
            counts.scatter_add_(0, sorted_voxel, torch.ones_like(sorted_voxel))
        else:
            sorted_kv = torch.empty(0, dtype=torch.long, device=device)
            counts = torch.zeros(n_voxels_b, dtype=torch.long, device=device)

        # Pad voxels with zero hits: add a dummy KV token so flash_attn
        # never sees a zero-length KV sequence.
        zero_voxels = (counts == 0).nonzero(as_tuple=True)[0]
        if zero_voxels.numel() > 0:
            dummy_kvs = torch.full_like(zero_voxels, kv_offset)
            sorted_voxel_padded = torch.cat([
                sorted_voxel if voxel_ids.numel() > 0 else torch.empty(0, dtype=torch.long, device=device),
                zero_voxels,
            ])
            sorted_kv = torch.cat([sorted_kv, dummy_kvs])
            # Re-sort by voxel index to maintain grouping.
            re_sort = sorted_voxel_padded.argsort(stable=True)
            sorted_kv = sorted_kv[re_sort]
            counts[zero_voxels] = 1

        gather_indices_list.append(sorted_kv)
        kv_counts_list.append(counts)

    # --- 4. Assemble final SparseCrossAttnMap ----------------------------
    gather_indices = torch.cat(gather_indices_list)  # [T_gathered]
    kv_counts = torch.cat(kv_counts_list)  # [T_q]
    T_q = kv_counts.shape[0]

    cu_seqlens_q = torch.arange(T_q + 1, dtype=torch.int32, device=device)
    cu_seqlens_kv = torch.cat([
        torch.zeros(1, dtype=torch.int32, device=device),
        kv_counts.cumsum(0).to(torch.int32),
    ])
    max_kv_seqlen = int(kv_counts.max().item()) if T_q > 0 else 1

    return SparseCrossAttnMap(
        gather_indices=gather_indices,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_kv=cu_seqlens_kv,
        max_kv_seqlen=max_kv_seqlen,
    )


# ---------------------------------------------------------------------------
# Mask-based attention kernel
# ---------------------------------------------------------------------------

def sparse_cross_masked_attention(
    q: VarLenTensor,
    k: VarLenTensor,
    v: VarLenTensor,
    attn_mask: SparseCrossAttnMask,
) -> VarLenTensor:
    """
    Run cross-attention using a dense boolean mask instead of gathered K/V.

    This avoids the memory overhead of duplicating K/V entries via gather
    indices, at the cost of a ``[T_q, T_kv]`` dense mask.  Only the xformers
    backend is supported.

    Args:
        q: Query tensor ``[N, *, H, C]`` (sparse voxel tokens).
        k: Key tensor ``[N, *, H, C]`` (packed visual tokens, ungathered).
        v: Value tensor ``[N, *, H, C]`` (packed visual tokens, ungathered).
        attn_mask: Pre-computed dense boolean mask.

    Returns:
        Output tensor with the same layout as *q*.
    """
    if config.ATTN != 'xformers':
        raise NotImplementedError(
            f'sparse_cross_masked_attention only supports the xformers backend, '
            f'got {config.ATTN!r}'
        )

    import xformers.ops as xops

    mask = attn_mask.mask  # [T_q, T_kv]
    # Convert bool mask to float additive bias: 0 where True, -inf where False.
    bias = mask.new_zeros((mask.shape[0] + 7) // 8 * 8, (mask.shape[1] + 7) // 8 * 8, dtype=q.feats.dtype)
    bias[:mask.shape[0], :mask.shape[1]].masked_fill_(~mask, float('-inf'))
    bias = bias.expand(1, q.feats.shape[-2], -1, -1)[..., :mask.shape[0], :mask.shape[1]]  # [1, H, T_q, T_kv]

    out = xops.memory_efficient_attention(
        q.feats.unsqueeze(0),   # [1, T_q, H, C]
        k.feats.unsqueeze(0),   # [1, T_kv, H, C]
        v.feats.unsqueeze(0),   # [1, T_kv, H, C]
        attn_bias=bias,
    )[0]  # [T_q, H, C]

    return q.replace(out)


# ---------------------------------------------------------------------------
# Build the dense attention mask
# ---------------------------------------------------------------------------

@torch.no_grad()
def build_sparse_cross_attn_mask(
    ray_codes: Tensor,
    ray_valid: Tensor,
    query: 'sp.SparseTensor',
    kv_layout: List[slice],
    masks: Optional[Tensor] = None,
) -> SparseCrossAttnMask:
    """
    Build a :class:`SparseCrossAttnMask` from ray intersection data.

    Same inputs as :func:`build_sparse_cross_attn_map`, but produces a dense
    ``[T_q, T_kv]`` boolean mask instead of gather indices.

    Args:
        ray_codes: ``[B, N_patches, 3R]`` linearised voxel codes per ray.
        ray_valid: ``[B, N_patches, 3R]`` validity mask per intersection.
        query: Sparse voxel query tensor whose ``.coords`` are ``[T, 4]``
            with columns ``(batch, x, y, z)``.
        kv_layout: Layout of the packed KV ``VarLenTensor`` (list of slices).
        masks: Optional ``[B, N_patches, 1]`` mask used by ``pack_cond``.
            When provided, only masked-in patches are present in the packed KV.

    Returns:
        A :class:`SparseCrossAttnMask` ready for
        :func:`sparse_cross_masked_attention`.
    """
    device = ray_codes.device
    B = ray_codes.shape[0]
    N_patches = ray_codes.shape[1]
    R3 = ray_codes.shape[2]  # 3 * R
    R_cubed = int(ray_codes.max().item()) + 1
    coords = query.coords  # [T_q, 4]

    T_q = coords.shape[0]
    T_kv = kv_layout[-1].stop

    # --- 1. Build dense-to-sparse lookup per batch element ----------------
    R = round(R3 / 3)
    sparse_codes = coords[:, 1] * (R * R) + coords[:, 2] * R + coords[:, 3]

    # Global sparse index (position in the packed query tensor).
    global_sparse_idx = torch.arange(T_q, dtype=torch.long, device=device)

    dense_to_sparse = torch.full((B, max(R_cubed, 1)), -1, dtype=torch.long, device=device)
    batch_ids = coords[:, 0].long()
    dense_to_sparse[batch_ids, sparse_codes] = global_sparse_idx

    # --- 2. Build original-patch → packed-KV index mapping ----------------
    if masks is not None:
        mask_flat = masks.squeeze(-1).bool()  # [B, N_patches]
        packed_idx_map = mask_flat.long().cumsum(1) - 1  # [B, N_patches]
    else:
        mask_flat = None
        packed_idx_map = torch.arange(N_patches, device=device).unsqueeze(0).expand(B, -1)

    # --- 3. Scatter True into the dense mask ------------------------------
    attn_mask = torch.zeros(T_q, T_kv, dtype=torch.bool, device=device)

    for b in range(B):
        kv_offset = kv_layout[b].start
        n_voxels_b = query.layout[b].stop - query.layout[b].start
        q_offset = query.layout[b].start

        # Map ray intersection codes to global sparse voxel indices.
        hit_sparse = dense_to_sparse[b, ray_codes[b]]  # [N_patches, 3R]
        valid_hit = (hit_sparse >= 0) & ray_valid[b]

        patch_idx = torch.arange(N_patches, device=device).unsqueeze(1).expand_as(hit_sparse)

        voxel_ids = hit_sparse[valid_hit]
        patch_ids = patch_idx[valid_hit]

        if mask_flat is not None:
            patch_mask_ok = mask_flat[b, patch_ids]
            voxel_ids = voxel_ids[patch_mask_ok]
            patch_ids = patch_ids[patch_mask_ok]

        kv_ids = packed_idx_map[b, patch_ids] + kv_offset

        if voxel_ids.numel() > 0:
            attn_mask[voxel_ids, kv_ids] = True

        # Pad voxels with zero hits: set a dummy True at the first KV token
        # of this batch so attention never sees an all-False row.
        q_indices_b = torch.arange(q_offset, q_offset + n_voxels_b, device=device)
        has_any = attn_mask[q_indices_b].any(dim=1)
        zero_hit = q_indices_b[~has_any]
        if zero_hit.numel() > 0:
            attn_mask[zero_hit, kv_offset] = True

    return SparseCrossAttnMask(mask=attn_mask)


# ---------------------------------------------------------------------------
# Block-mode attention kernel
# ---------------------------------------------------------------------------

def sparse_cross_block_attention(
    q: VarLenTensor,
    k: VarLenTensor,
    v: VarLenTensor,
    attn_map: SparseCrossAttnBlockMap,
) -> VarLenTensor:
    """
    Run cross-attention using block-mode sparse connectivity.

    Groups nearby voxels into spatial blocks, gathers the union of KV tokens
    per block, and applies a dense intra-block bias for exact per-voxel
    masking.  Only the xformers backend is supported.

    Args:
        q: Query tensor ``[N, *, H, C]`` (sparse voxel tokens).
        k: Key tensor ``[N, *, H, C]`` (packed visual tokens).
        v: Value tensor ``[N, *, H, C]`` (packed visual tokens).
        attn_map: Pre-computed block-mode attention map.

    Returns:
        Output tensor with the same layout as *q*.
    """
    if config.ATTN != 'xformers':
        raise NotImplementedError(
            f'sparse_cross_block_attention only supports the xformers backend, '
            f'got {config.ATTN!r}'
        )

    import xformers.ops as xops

    # Clamp -1 padding indices to 0 for safe gather; bias masks them out.
    q_idx = attn_map.q_indices.clamp(min=0)   # [N_blocks, max_q]
    kv_idx = attn_map.kv_indices.clamp(min=0)  # [N_blocks, max_kv]

    q_blocked = q.feats[q_idx]    # [N_blocks, max_q, H, C]
    k_blocked = k.feats[kv_idx]   # [N_blocks, max_kv, H, C]
    v_blocked = v.feats[kv_idx]   # [N_blocks, max_kv, H, C]

    # Expand bias from [N_blocks, 1, max_q, max_kv] to [N_blocks, H, max_q, max_kv].
    bias = attn_map.attn_bias.expand(-1, attn_map.num_heads, -1, -1)

    out = xops.memory_efficient_attention(
        q_blocked, k_blocked, v_blocked, attn_bias=bias,
    )  # [N_blocks, max_q, H, C]

    # Scatter back to original voxel order using q_indices.
    result = torch.zeros_like(q.feats)
    # q_indices[b, s] gives the global Q index for block b, slot s.
    # Use valid (non-padding) entries only.
    valid = attn_map.q_indices >= 0  # [N_blocks, max_q]
    src_indices = attn_map.q_indices[valid]  # [N_valid]
    result[src_indices] = out[valid]

    return q.replace(result)


# ---------------------------------------------------------------------------
# Build the block-mode attention map
# ---------------------------------------------------------------------------

@torch.no_grad()
def build_sparse_cross_attn_block_map(
    ray_codes: Tensor,
    ray_valid: Tensor,
    query: 'sp.SparseTensor',
    kv_layout: List[slice],
    masks: Optional[Tensor] = None,
    block_size: int = 2,
) -> SparseCrossAttnBlockMap:
    """
    Build a :class:`SparseCrossAttnBlockMap` from ray intersection data.

    Same inputs as :func:`build_sparse_cross_attn_map`, plus ``block_size``
    which controls the spatial grouping (default 2 → 2×2×2 blocks).

    Args:
        ray_codes: ``[B, N_patches, 3R]`` linearised voxel codes per ray.
        ray_valid: ``[B, N_patches, 3R]`` validity mask per intersection.
        query: Sparse voxel query tensor whose ``.coords`` are ``[T, 4]``
            with columns ``(batch, x, y, z)``.
        kv_layout: Layout of the packed KV ``VarLenTensor`` (list of slices).
        masks: Optional ``[B, N_patches, 1]`` mask used by ``pack_cond``.
        block_size: Spatial block size (uniform across x/y/z).

    Returns:
        A :class:`SparseCrossAttnBlockMap` ready for
        :func:`sparse_cross_block_attention`.
    """
    device = ray_codes.device
    B = ray_codes.shape[0]
    N_patches = ray_codes.shape[1]
    R3 = ray_codes.shape[2]
    R_cubed = int(ray_codes.max().item()) + 1
    coords = query.coords  # [T_q, 4]
    T_q = coords.shape[0]

    R = round(R3 / 3)
    sparse_codes = coords[:, 1] * (R * R) + coords[:, 2] * R + coords[:, 3]

    # --- 1. Build dense-to-sparse lookup (global indices) ------------------
    global_sparse_idx = torch.arange(T_q, dtype=torch.long, device=device)
    dense_to_sparse = torch.full((B, max(R_cubed, 1)), -1, dtype=torch.long, device=device)
    batch_ids = coords[:, 0].long()
    dense_to_sparse[batch_ids, sparse_codes] = global_sparse_idx

    # --- 2. Build original-patch → packed-KV index mapping -----------------
    if masks is not None:
        mask_flat = masks.squeeze(-1).bool()
        packed_idx_map = mask_flat.long().cumsum(1) - 1
    else:
        mask_flat = None
        packed_idx_map = torch.arange(N_patches, device=device).unsqueeze(0).expand(B, -1)

    # --- 3. Build per-voxel KV sets (same logic as build_sparse_cross_attn_mask) ---
    # voxel_kv_sets[global_q_idx] = set of global KV indices
    voxel_kv_sets: List[set] = [set() for _ in range(T_q)]

    for b in range(B):
        kv_offset = kv_layout[b].start
        hit_sparse = dense_to_sparse[b, ray_codes[b]]  # [N_patches, 3R]
        valid_hit = (hit_sparse >= 0) & ray_valid[b]

        patch_idx = torch.arange(N_patches, device=device).unsqueeze(1).expand_as(hit_sparse)
        voxel_ids = hit_sparse[valid_hit]
        patch_ids = patch_idx[valid_hit]

        if mask_flat is not None:
            patch_mask_ok = mask_flat[b, patch_ids]
            voxel_ids = voxel_ids[patch_mask_ok]
            patch_ids = patch_ids[patch_mask_ok]

        kv_ids = packed_idx_map[b, patch_ids] + kv_offset

        # Deduplicate per voxel.
        if voxel_ids.numel() > 0:
            pair_codes = voxel_ids * (kv_layout[-1].stop + 1) + kv_ids
            unique_pairs = pair_codes.unique(sorted=True)
            divisor = kv_layout[-1].stop + 1
            u_voxel = unique_pairs // divisor
            u_kv = unique_pairs % divisor
            for vi, ki in zip(u_voxel.tolist(), u_kv.tolist()):
                voxel_kv_sets[vi].add(ki)

        # Pad voxels with zero hits with a dummy KV token.
        q_offset = query.layout[b].start
        n_voxels_b = query.layout[b].stop - q_offset
        for local_i in range(n_voxels_b):
            gi = q_offset + local_i
            if len(voxel_kv_sets[gi]) == 0:
                voxel_kv_sets[gi].add(kv_offset)

    # --- 4. Assign voxels to blocks ----------------------------------------
    block_coords = coords[:, 1:] // block_size  # [T_q, 3]
    # Linearise block coordinates: need a grid large enough.
    block_max = block_coords.max(0).values + 1  # [3]
    block_lin = (
        block_coords[:, 0] * (block_max[1] * block_max[2])
        + block_coords[:, 1] * block_max[2]
        + block_coords[:, 2]
    )  # [T_q]
    # Include batch dimension to avoid cross-batch blocks.
    batch_block_lin = batch_ids * (block_max[0] * block_max[1] * block_max[2]) + block_lin

    # Sort voxels by block ID.
    sort_order = batch_block_lin.argsort(stable=True)
    sorted_block_ids = batch_block_lin[sort_order]

    # Find block boundaries.
    unique_blocks, block_counts = sorted_block_ids.unique_consecutive(return_counts=True)
    N_blocks = unique_blocks.shape[0]
    max_q_per_block = int(block_counts.max().item())

    # --- 5. Build per-block Q indices and KV union -------------------------
    block_starts = torch.cat([
        torch.zeros(1, dtype=torch.long, device=device),
        block_counts.cumsum(0)[:-1],
    ])

    # Collect per-block data.
    q_indices_list: List[List[int]] = []
    kv_union_list: List[List[int]] = []

    for blk in range(N_blocks):
        start = int(block_starts[blk].item())
        count = int(block_counts[blk].item())
        # Global Q indices in this block.
        blk_q = sort_order[start:start + count].tolist()
        q_indices_list.append(blk_q)
        # Union of KV sets.
        kv_union: set = set()
        for qi in blk_q:
            kv_union.update(voxel_kv_sets[qi])
        kv_union_list.append(sorted(kv_union))

    max_kv_per_block = max(len(s) for s in kv_union_list) if N_blocks > 0 else 1
    # Pad to multiple of 8 for xformers stride alignment.
    max_kv_padded = (max_kv_per_block + 7) // 8 * 8

    # --- 6. Build padded tensors and bias ----------------------------------
    q_indices_t = torch.full((N_blocks, max_q_per_block), -1, dtype=torch.long, device=device)
    kv_indices_t = torch.full((N_blocks, max_kv_padded), -1, dtype=torch.long, device=device)
    q_counts_t = torch.zeros(N_blocks, dtype=torch.long, device=device)
    attn_bias = torch.full(
        (N_blocks, 1, max_q_per_block, max_kv_padded),
        float('-inf'),
        dtype=query.dtype,
        device=device,
    )

    # q_reorder: maps each global Q index to (block_idx, slot).
    q_reorder = torch.zeros(T_q, 2, dtype=torch.long, device=device)

    for blk in range(N_blocks):
        blk_q = q_indices_list[blk]
        blk_kv = kv_union_list[blk]
        nq = len(blk_q)
        nkv = len(blk_kv)

        q_indices_t[blk, :nq] = torch.tensor(blk_q, dtype=torch.long, device=device)
        kv_indices_t[blk, :nkv] = torch.tensor(blk_kv, dtype=torch.long, device=device)
        q_counts_t[blk] = nq

        # Build a local KV lookup: kv_global_idx → slot.
        kv_slot_map = {kv: slot for slot, kv in enumerate(blk_kv)}

        for slot_q, gi in enumerate(blk_q):
            q_reorder[gi, 0] = blk
            q_reorder[gi, 1] = slot_q
            # Set bias to 0 for valid (voxel, kv) pairs.
            for kv_global in voxel_kv_sets[gi]:
                if kv_global in kv_slot_map:
                    attn_bias[blk, 0, slot_q, kv_slot_map[kv_global]] = 0.0

    # --- 7. Fix padding query rows to prevent NaN gradients -------------------
    # Padding query slots (q_indices == -1) have all-inf bias rows. Softmax
    # over all-inf produces NaN, which is harmless in forward (scatter ignores
    # padding) but contaminates K/V gradients in backward. Give each padding
    # row a single valid attention target so softmax yields a finite distribution.
    if N_blocks > 0:
        padding_mask = (
            torch.arange(max_q_per_block, device=device).unsqueeze(0)
            >= q_counts_t.unsqueeze(1)
        )  # [N_blocks, max_q]
        attn_bias[:, 0, :, 0][padding_mask] = 0.0

    return SparseCrossAttnBlockMap(
        q_indices=q_indices_t,
        kv_indices=kv_indices_t,
        attn_bias=attn_bias,
        q_counts=q_counts_t,
        q_reorder=q_reorder,
        num_heads=0,  # Placeholder — set by the attention module at call time.
    )
