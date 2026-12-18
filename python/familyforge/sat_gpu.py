"""Vectorized PyTorch SAT overlap, wall constraints, Verlet neighbor lists, and exact verification.

All batch operations accept layouts `p` of shape `(B, n, 3)` where columns are
`(x, y, angle_rad)` and each unit square has side length 1.0 (half-side 0.5).
"""
from __future__ import annotations

import hashlib
import math
from typing import Tuple

import numpy as np
import torch


SQRT2 = math.sqrt(2.0)


def center_layouts(p: torch.Tensor) -> torch.Tensor:
    """Shift each layout's bounding box center to (0, 0) in-place-safe fashion."""
    x = p[..., 0]
    y = p[..., 1]
    a = p[..., 2]
    h = 0.5 * (torch.abs(torch.cos(a)) + torch.abs(torch.sin(a)))
    cx = 0.5 * ((x + h).amax(dim=1, keepdim=True) + (x - h).amin(dim=1, keepdim=True))
    cy = 0.5 * ((y + h).amax(dim=1, keepdim=True) + (y - h).amin(dim=1, keepdim=True))
    out = p.clone()
    out[..., 0] = x - cx
    out[..., 1] = y - cy
    return out


def bounding_extent(p: torch.Tensor) -> torch.Tensor:
    """Exact translation-invariant bounding square side length L of shape `(B,)`."""
    x = p[..., 0]
    y = p[..., 1]
    a = p[..., 2]
    h = 0.5 * (torch.abs(torch.cos(a)) + torch.abs(torch.sin(a)))
    span_x = (x + h).amax(dim=1) - (x - h).amin(dim=1)
    span_y = (y + h).amax(dim=1) - (y - h).amin(dim=1)
    return torch.maximum(span_x, span_y)


@torch.no_grad()
def build_verlet_neighbors(
    xy: torch.Tensor,
    k_max: int = 32,
    chunk_bytes: int = 256 * 1024 * 1024,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build per-square K-nearest neighbor indices `(B, n, K)` with bounded VRAM.

    For `n <= k_max + 1`, returns the exact complete graph (every `j != i`),
    guaranteeing exact symmetry with zero approximation.
    For larger `n`, uses chunked `torch.cdist` in float32 so peak temporary VRAM
    never exceeds `chunk_bytes` (256 MB default -> safe on 16GB/40GB GPUs).
    Returns `(nbr_idx, kth_dist)` where `kth_dist` has shape `(B,)` and gives
    the minimum across `i` of the distance to the K-th nearest neighbor.
    """
    B, n, _ = xy.shape
    device = xy.device
    if n <= 1:
        empty = torch.empty((B, n, 0), dtype=torch.long, device=device)
        return empty, torch.full((B,), float("inf"), dtype=torch.float32, device=device)

    K = min(k_max, n - 1)
    if n <= k_max + 1:
        # Exact all-other-squares table: shape (n, n-1) broadcast to (B, n, n-1)
        idx = torch.arange(n, device=device)
        mask = idx[:, None] != idx[None, :]
        nbr_single = idx[None, :].expand(n, n)[mask].view(n, n - 1)
        nbr_idx = nbr_single.unsqueeze(0).expand(B, n, n - 1).contiguous()
        kth_dist = torch.full((B,), float("inf"), dtype=torch.float32, device=device)
        return nbr_idx, kth_dist

    xy32 = xy.to(torch.float32)
    # Each chunk allocates ~(C, n, n) float32 = 4*C*n*n bytes
    bytes_per_item = max(1, 4 * n * n)
    chunk_size = max(1, min(B, chunk_bytes // bytes_per_item))

    nbr_idx = torch.empty((B, n, K), dtype=torch.long, device=device)
    kth_dist = torch.empty((B,), dtype=torch.float32, device=device)
    diag = torch.arange(n, device=device)

    for start in range(0, B, chunk_size):
        end = min(B, start + chunk_size)
        sub = xy32[start:end]  # (C, n, 2)
        dist = torch.cdist(sub, sub, p=2)  # (C, n, n)
        dist[:, diag, diag] = float("inf")
        vals, inds = torch.topk(dist, k=K, dim=2, largest=False, sorted=False)
        nbr_idx[start:end] = inds
        kth_dist[start:end] = vals.amax(dim=2).amin(dim=1)

    return nbr_idx, kth_dist


@torch.no_grad()
def carry_pair_multipliers(
    old_nbr: torch.Tensor,
    old_lam: torch.Tensor,
    new_nbr: torch.Tensor,
) -> torch.Tensor:
    """Transfer PHR-ALM pair multipliers `(B, n, K)` across a Verlet list rebuild."""
    # Match new_nbr[b, i, k] == old_nbr[b, i, m]
    B, n, K = new_nbr.shape
    if K == 0 or old_nbr.shape[2] == 0:
        return torch.zeros((B, n, K), dtype=old_lam.dtype, device=old_lam.device)
    # Chunk over B so bool match tensor stays <= 64 MB
    bytes_per_item = max(1, n * K * old_nbr.shape[2])
    chunk = max(1, min(B, (64 * 1024 * 1024) // bytes_per_item))
    new_lam = torch.zeros((B, n, K), dtype=old_lam.dtype, device=old_lam.device)
    for start in range(0, B, chunk):
        end = min(B, start + chunk)
        match = new_nbr[start:end, :, :, None] == old_nbr[start:end, :, None, :]
        # Any match copies old_lam (indices are unique per row)
        new_lam[start:end] = (match.to(old_lam.dtype) * old_lam[start:end, :, None, :]).sum(dim=3)
    return new_lam


@torch.no_grad()
def exact_all_pairs_min_gap(
    p: torch.Tensor,
    chunk_bytes: int = 128 * 1024 * 1024,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact float64 all-pairs SAT gap check (zero missed pairs).

    Returns `(min_gap, max_overlap)` of shape `(B,)` in float64.
    A layout is strictly non-overlapping (touching allowed) iff `min_gap >= 0`.
    """
    p64 = p.to(torch.float64)
    B, n, _ = p64.shape
    device = p64.device
    if n <= 1:
        zeros = torch.zeros((B,), dtype=torch.float64, device=device)
        return zeros, zeros

    x = p64[..., 0]
    y = p64[..., 1]
    a = p64[..., 2]
    C = torch.cos(a)
    S = torch.sin(a)

    min_gap = torch.full((B,), float("inf"), dtype=torch.float64, device=device)
    max_ov = torch.zeros((B,), dtype=torch.float64, device=device)

    # Chunk over B so temporary (C, n, n) float64 dist matrix <= chunk_bytes
    bytes_per_item = max(1, 8 * n * n)
    chunk_size = max(1, min(B, chunk_bytes // bytes_per_item))
    cutoff_sq = (SQRT2 + 1e-5) ** 2

    for start in range(0, B, chunk_size):
        end = min(B, start + chunk_size)
        sub_xy = p64[start:end, :, :2]  # (Cb, n, 2)
        dx = sub_xy[:, :, None, 0] - sub_xy[:, None, :, 0]
        dy = sub_xy[:, :, None, 1] - sub_xy[:, None, :, 1]
        d2 = dx * dx + dy * dy
        # Only upper triangle within circumradius cutoff
        triu = torch.triu(torch.ones((n, n), dtype=torch.bool, device=device), diagonal=1)
        cand = (d2 < cutoff_sq) & triu.unsqueeze(0)
        b_idx, i_idx, j_idx = torch.where(cand)
        if b_idx.numel() == 0:
            min_gap[start:end] = 0.0
            continue

        gb = b_idx + start
        dx_p = x[gb, i_idx] - x[gb, j_idx]
        dy_p = y[gb, i_idx] - y[gb, j_idx]
        ci, si = C[gb, i_idx], S[gb, i_idx]
        cj, sj = C[gb, j_idx], S[gb, j_idx]
        co = ci * cj + si * sj
        so = si * cj - ci * sj
        r = 0.5 * (1.0 + torch.abs(co) + torch.abs(so))
        u = torch.abs(dx_p * ci + dy_p * si)
        v = torch.abs(-dx_p * si + dy_p * ci)
        w = torch.abs(dx_p * cj + dy_p * sj)
        z = torch.abs(-dx_p * sj + dy_p * cj)
        m = torch.maximum(torch.maximum(u, v), torch.maximum(w, z))
        gap = m - r  # < 0 means overlap

        # Scatter-reduce per batch element in this chunk
        sub_min = torch.full((end - start,), float("inf"), dtype=torch.float64, device=device)
        sub_min.scatter_reduce_(0, b_idx, gap, reduce="amin", include_self=True)
        # Replace inf (layouts with no close pairs) with 0.0
        sub_min = torch.where(torch.isfinite(sub_min), sub_min, torch.zeros_like(sub_min))
        min_gap[start:end] = sub_min
        max_ov[start:end] = torch.clamp(-sub_min, min=0.0)

    return min_gap, max_ov


@torch.no_grad()
def inflated_extent(
    p: torch.Tensor,
    safety: float = 1e-12,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact safety-inflated feasible extent `(L_inf, min_gap, p_inf)` in float64.

    Matches exact inflation rule: if `min_gap < 0`, scale centers by
    `(1 + safety) / (1 + min_gap)` to separate overlaps, then measure exact extent.
    """
    p64 = center_layouts(p.to(torch.float64))
    min_gap, _ = exact_all_pairs_min_gap(p64)
    # Only rescale if min_gap < safety (or always apply exact factor when min_gap < 0)
    denom = torch.clamp(1.0 + min_gap, min=1e-6)
    scale = torch.where(min_gap < safety, (1.0 + safety) / denom, torch.ones_like(min_gap))
    p_inf = p64.clone()
    p_inf[..., :2] = p64[..., :2] * scale[:, None, None]
    L_inf = bounding_extent(p_inf)
    # Layouts with huge overlap (min_gap <= -0.5) are not genuinely close to feasible
    L_inf = torch.where(min_gap > -0.5, L_inf, torch.full_like(L_inf, float("inf")))
    return L_inf, min_gap, p_inf


def sat_penalty_val_grad(
    p: torch.Tensor,
    L: torch.Tensor,
    nbr_idx: torch.Tensor,
    eps: float = 1e-8,
    wall_weight: float = 1.0,
    pair_weight: float = 1.0,
    compute_dtype: torch.dtype | None = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Analytic value & gradient of squared SAT overlap + box-wall penalty.

    Zero autograd overhead and zero `scatter_add_` atomics: uses coalesced
    reduction over the symmetric Verlet neighbor table `nbr_idx (B, n, K)`.

    Args:
        p: `(B, n, 3)` layout tensor `(x, y, theta)`.
        L: `(B,)` target side lengths.
        nbr_idx: `(B, n, K)` neighbor indices.
        eps: smoothing epsilon for `|cos|`/`|sin|` corners.
        compute_dtype: optional mixed-precision compute dtype (e.g. `torch.bfloat16`)
            for inner pairwise math while accumulating reductions in `p.dtype`.

    Returns:
        energy: `(B,)` total penalty per layout.
        grad_p: `(B, n, 3)` analytic gradient w.r.t. `(x, y, theta)`.
        grad_L: `(B,)` analytic gradient w.r.t. `L`.
        max_viol: `(B,)` max(wall_viol, pair_overlap) diagnostic.
    """
    out_dtype = p.dtype
    calc_dtype = compute_dtype if compute_dtype is not None else out_dtype
    B, n, _ = p.shape
    K = nbr_idx.shape[2]
    eps2 = eps * eps

    x = p[..., 0]
    y = p[..., 1]
    a = p[..., 2]
    C = torch.cos(a)
    S = torch.sin(a)

    # Smooth half-extent h_i = 0.5*(sqrt(C^2+eps^2) + sqrt(S^2+eps^2))
    sc = torch.sqrt(C * C + eps2)
    ss = torch.sqrt(S * S + eps2)
    h = 0.5 * (sc + ss)
    dh_da = 0.5 * C * S * (1.0 / ss - 1.0 / sc)

    half_L = 0.5 * L[:, None]
    vx = torch.abs(x) + h - half_L
    vy = torch.abs(y) + h - half_L
    wx = torch.clamp(vx, min=0.0)
    wy = torch.clamp(vy, min=0.0)

    e_wall = 0.5 * wall_weight * (wx * wx + wy * wy).sum(dim=1)
    # Sign with 0->0
    gx = wall_weight * torch.sign(x) * wx
    gy = wall_weight * torch.sign(y) * wy
    ga = wall_weight * (wx + wy) * dh_da
    gL = -0.5 * wall_weight * (wx + wy).sum(dim=1)

    max_viol = torch.maximum(wx.amax(dim=1), wy.amax(dim=1))

    if K > 0:
        flat_nbr = nbr_idx.reshape(B, n * K)
        xj = torch.gather(x, 1, flat_nbr).view(B, n, K)
        yj = torch.gather(y, 1, flat_nbr).view(B, n, K)
        cj = torch.gather(C, 1, flat_nbr).view(B, n, K)
        sj = torch.gather(S, 1, flat_nbr).view(B, n, K)

        dx = (x[:, :, None] - xj).to(calc_dtype)
        dy = (y[:, :, None] - yj).to(calc_dtype)
        ci = C[:, :, None].to(calc_dtype)
        si = S[:, :, None].to(calc_dtype)
        cj_c = cj.to(calc_dtype)
        sj_c = sj.to(calc_dtype)

        co = ci * cj_c + si * sj_c
        so = si * cj_c - ci * sj_c
        eps2_c = max(eps2, 1e-12 if calc_dtype == torch.float64 else 1e-10)
        sco = torch.sqrt(co * co + eps2_c)
        sso = torch.sqrt(so * so + eps2_c)
        r = 0.5 * (1.0 + sco + sso)

        u = dx * ci + dy * si
        v = -dx * si + dy * ci
        w = dx * cj_c + dy * sj_c
        z = -dx * sj_c + dy * cj_c

        au = torch.abs(u)
        av = torch.abs(v)
        aw = torch.abs(w)
        az = torch.abs(z)
        m = torch.maximum(torch.maximum(au, av), torch.maximum(aw, az))

        ov = torch.clamp(r - m, min=0.0)
        active = ov > 0.0

        # Symmetry factor 0.25 because every unordered pair appears twice (i->j and j->i)
        ov_out = ov.to(out_dtype)
        e_pair = 0.25 * pair_weight * (ov_out * ov_out).sum(dim=(1, 2))
        max_viol = torch.maximum(max_viol, ov_out.amax(dim=(1, 2)))

        is_u = au >= m
        is_v = (~is_u) & (av >= m)
        is_w = (~is_u) & (~is_v) & (aw >= m)
        is_owner_i = is_u | is_v

        su = torch.where(u >= 0, torch.ones_like(u), -torch.ones_like(u))
        sv = torch.where(v >= 0, torch.ones_like(v), -torch.ones_like(v))
        sw = torch.where(w >= 0, torch.ones_like(w), -torch.ones_like(w))
        sz = torch.where(z >= 0, torch.ones_like(z), -torch.ones_like(z))

        nx = torch.where(
            is_u, ci * su,
            torch.where(is_v, -si * sv, torch.where(is_w, cj_c * sw, -sj_c * sz)),
        )
        ny = torch.where(
            is_u, si * su,
            torch.where(is_v, ci * sv, torch.where(is_w, sj_c * sw, cj_c * sz)),
        )

        # dr / d(theta_i)
        dr_da = 0.5 * co * so * (1.0 / sso - 1.0 / sco)
        # dm / d(theta_i) = 1[owner==i] * (dy * nx - dx * ny)
        dm_da = torch.where(is_owner_i, dy * nx - dx * ny, torch.zeros_like(dx))
        dov_da = dr_da - dm_da

        w_ov = torch.where(active, ov, torch.zeros_like(ov))
        gx = gx - pair_weight * (nx * w_ov).to(out_dtype).sum(dim=2)
        gy = gy - pair_weight * (ny * w_ov).to(out_dtype).sum(dim=2)
        ga = ga + pair_weight * (dov_da * w_ov).to(out_dtype).sum(dim=2)
    else:
        e_pair = torch.zeros((B,), dtype=out_dtype, device=p.device)

    energy = e_wall + e_pair
    grad_p = torch.stack((gx, gy, ga), dim=2)
    return energy, grad_p, gL, max_viol


def phr_alm_val_grad(
    p: torch.Tensor,
    L: torch.Tensor,
    nbr_idx: torch.Tensor,
    lam_wx: torch.Tensor,
    lam_wy: torch.Tensor,
    lam_pair: torch.Tensor,
    rho: torch.Tensor,
    eps: float = 1e-9,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact Birgin-Martinez-Raydan PHR Augmented Lagrangian value & gradient in float64.

    Minimizes `L + PHR_penalty(p, L; lam, rho)` simultaneously over `B` layouts.
    Returns `(obj, grad_p, grad_L, vx, vy, ov_signed)`.
    """
    dtype = p.dtype
    B, n, _ = p.shape
    K = nbr_idx.shape[2]
    eps2 = eps * eps
    rho_n = rho[:, None]  # (B, 1)
    inv_rho = 1.0 / rho  # (B,)

    x = p[..., 0]
    y = p[..., 1]
    a = p[..., 2]
    C = torch.cos(a)
    S = torch.sin(a)

    sc = torch.sqrt(C * C + eps2)
    ss = torch.sqrt(S * S + eps2)
    h = 0.5 * (sc + ss)
    dh_da = 0.5 * C * S * (1.0 / ss - 1.0 / sc)

    half_L = 0.5 * L[:, None]
    vx = torch.abs(x) + h - half_L
    vy = torch.abs(y) + h - half_L

    sx = torch.clamp(lam_wx + rho_n * vx, min=0.0)
    sy = torch.clamp(lam_wy + rho_n * vy, min=0.0)

    e_wall = 0.5 * inv_rho * (sx * sx - lam_wx * lam_wx + sy * sy - lam_wy * lam_wy).sum(dim=1)
    gx = torch.sign(x) * sx
    gy = torch.sign(y) * sy
    ga = (sx + sy) * dh_da
    gL = 1.0 - 0.5 * (sx + sy).sum(dim=1)

    if K > 0:
        flat_nbr = nbr_idx.reshape(B, n * K)
        xj = torch.gather(x, 1, flat_nbr).view(B, n, K)
        yj = torch.gather(y, 1, flat_nbr).view(B, n, K)
        cj = torch.gather(C, 1, flat_nbr).view(B, n, K)
        sj = torch.gather(S, 1, flat_nbr).view(B, n, K)

        dx = x[:, :, None] - xj
        dy = y[:, :, None] - yj
        ci = C[:, :, None]
        si = S[:, :, None]

        co = ci * cj + si * sj
        so = si * cj - ci * sj
        sco = torch.sqrt(co * co + eps2)
        sso = torch.sqrt(so * so + eps2)
        r = 0.5 * (1.0 + sco + sso)

        u = dx * ci + dy * si
        v = -dx * si + dy * ci
        w = dx * cj + dy * sj
        z = -dx * sj + dy * cj

        au, av, aw, az = torch.abs(u), torch.abs(v), torch.abs(w), torch.abs(z)
        m = torch.maximum(torch.maximum(au, av), torch.maximum(aw, az))
        ov_signed = r - m  # positive => overlap, negative => slack

        sp = torch.clamp(lam_pair + rho[:, None, None] * ov_signed, min=0.0)
        # 0.25 factor for undirected symmetry
        e_pair = 0.25 * inv_rho * (sp * sp - lam_pair * lam_pair).sum(dim=(1, 2))

        active = sp > 0.0
        is_u = au >= m
        is_v = (~is_u) & (av >= m)
        is_w = (~is_u) & (~is_v) & (aw >= m)
        is_owner_i = is_u | is_v

        su = torch.where(u >= 0, torch.ones_like(u), -torch.ones_like(u))
        sv = torch.where(v >= 0, torch.ones_like(v), -torch.ones_like(v))
        sw = torch.where(w >= 0, torch.ones_like(w), -torch.ones_like(w))
        sz = torch.where(z >= 0, torch.ones_like(z), -torch.ones_like(z))

        nx = torch.where(
            is_u, ci * su,
            torch.where(is_v, -si * sv, torch.where(is_w, cj * sw, -sj * sz)),
        )
        ny = torch.where(
            is_u, si * su,
            torch.where(is_v, ci * sv, torch.where(is_w, sj * sw, cj * sz)),
        )
        dr_da = 0.5 * co * so * (1.0 / sso - 1.0 / sco)
        dm_da = torch.where(is_owner_i, dy * nx - dx * ny, torch.zeros_like(dx))
        dov_da = dr_da - dm_da

        sp_act = torch.where(active, sp, torch.zeros_like(sp))
        gx = gx - (nx * sp_act).sum(dim=2)
        gy = gy - (ny * sp_act).sum(dim=2)
        ga = ga + (dov_da * sp_act).sum(dim=2)
    else:
        e_pair = torch.zeros((B,), dtype=dtype, device=p.device)
        ov_signed = torch.empty((B, n, 0), dtype=dtype, device=p.device)

    obj = L + e_wall + e_pair
    grad_p = torch.stack((gx, gy, ga), dim=2)
    return obj, grad_p, gL, vx, vy, ov_signed


def layout_basin_hash(p_np: np.ndarray) -> str:
    """Fast D4-invariant structural basin fingerprint for deduplicating basins.

    Collapses all trivial zero-tilt integer-wall grids (where every square is axis-aligned
    inside a `k x k` box, regardless of continuous rattler slack) to a single canonical
    `axis_wall_n{n}_k{k}` hash so CPUs never waste LP time re-closing rattle variants.
    Uses 0.05 radial / 0.02 radian quantization on non-trivial tilted structures so tiny
    ALM/LP jitter maps to the same structural basin.
    """
    arr = np.asarray(p_np, dtype=np.float64)
    if arr.size == 0:
        return "empty"
    n = len(arr)
    a = arr[:, 2]
    h = 0.5 * (np.abs(np.cos(a)) + np.abs(np.sin(a)))
    span_x = float((arr[:, 0] + h).max() - (arr[:, 0] - h).min())
    span_y = float((arr[:, 1] + h).max() - (arr[:, 1] - h).min())
    ext = max(span_x, span_y)
    ang_mod = np.abs(((a + np.pi / 4.0) % (np.pi / 2.0)) - np.pi / 4.0)
    k = int(math.ceil(math.sqrt(n)))
    if float(ang_mod.max()) < 1e-3 and ext >= k - 1e-3 and ext <= k + 0.08:
        return f"axis_wall_n{n:04d}_k{k:02d}"

    cx = 0.5 * ((arr[:, 0] + h).max() + (arr[:, 0] - h).min())
    cy = 0.5 * ((arr[:, 1] + h).max() + (arr[:, 1] - h).min())
    dx = arr[:, 0] - cx
    dy = arr[:, 1] - cy
    r2 = np.sort(np.round(np.hypot(dx, dy) * 20.0) / 20.0)
    ang = np.sort(np.round(ang_mod, 2))
    sig = f"{n}|" + ",".join(f"{v:.2f}" for v in r2) + "|" + ",".join(f"{v:.2f}" for v in ang)
    return hashlib.sha256(sig.encode()).hexdigest()[:20]
