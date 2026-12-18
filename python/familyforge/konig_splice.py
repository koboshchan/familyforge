"""topology-changing constructors for FamilyForge v3.

Adapts the core discrete crystal-surgery mechanisms into clean,
spawn-safe pure-NumPy/SciPy operators for FamilyForge v3:
  1. `max_count_crop_origin` & `compact_k_subset`:
     Exact `O(N log N)` 2D sweep-line + iterative lazy max-segment-tree subset cropper
     with bisection over enclosing square side `T` and SAT-conflict-first tie pruning.
  2. `dual_axis_konig`:
     Cross-shell (`dk in [-6..+6]`) 2D dual-axis (`BLTR`, `TLBR`), half-row sawtooth
     (`BLTRh`), and 4-corner periodic König MIS cloner + `compact_k_subset` & rectangular
     L-border defect lift.
  3. `soft_triple_konig`:
     Soft-tolerance (`tol ~ 0.015-0.028`) 2-donor & 3-donor joint König MIS solver inside
     a strictly shrunken box `T < L_ref`, with `2x2` dual-contact SAT seam-patch snapping
     (`_dual_contact_snaps`), connected-component decomposition, clique upper-bound B&B,
     and `compact_k_subset` exact-`n` extraction.
"""
from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.spatial import cKDTree
import torch

from .certify import DEFAULT_BASELINE_CSV
from .sat_gpu import center_layouts

KONIG_FAMILY_NAMES = (
    "soft_triple_konig",
    "dual_axis_konig",
)


# ---------------------------------------------------------------------------
# Fast Exact Geometry & SAT Conflict Graph Primitives (Pure NumPy/SciPy)
# ---------------------------------------------------------------------------

def half_extent_np(theta: np.ndarray) -> np.ndarray:
    return 0.5 * (np.abs(np.cos(theta)) + np.abs(np.sin(theta)))


def box_0L_np(p: np.ndarray) -> Tuple[np.ndarray, float]:
    """Shift layout so its axis-aligned bounding box starts at `(0, 0)` and return `(q, L)`."""
    q = np.asarray(p, dtype=np.float64).copy()
    if len(q) == 0:
        return q, 0.0
    q[:, 2] = (q[:, 2] + math.pi / 4.0) % (math.pi / 2.0) - math.pi / 4.0
    h = half_extent_np(q[:, 2])[:, None]
    lo = (q[:, :2] - h).min(axis=0)
    q[:, :2] -= lo
    hi = (q[:, :2] + h).max(axis=0)
    return q, float(max(hi[0], hi[1]))


def center_box_np(p: np.ndarray) -> Tuple[np.ndarray, float]:
    """Center layout bounding box at `(0, 0)` (`[-Wx/2, Wx/2] x [-Wy/2, Wy/2]`) and return `(q, L)`."""
    q = np.asarray(p, dtype=np.float64).copy()
    if len(q) == 0:
        return q, 0.0
    q[:, 2] = (q[:, 2] + math.pi / 4.0) % (math.pi / 2.0) - math.pi / 4.0
    h = half_extent_np(q[:, 2])[:, None]
    lo = (q[:, :2] - h).min(axis=0)
    hi = (q[:, :2] + h).max(axis=0)
    q[:, :2] -= 0.5 * (lo + hi)
    span = hi - lo
    return q, float(max(span[0], span[1]))


def apply_d4_0L(p: np.ndarray, sym: int) -> np.ndarray:
    """Apply one of 8 D4 symmetries (`0..7`) and re-box into `[0, L]^2`."""
    q = np.asarray(p, dtype=np.float64).copy()
    if sym & 4:
        q[:, 0] = -q[:, 0]
        q[:, 2] = -q[:, 2]
    rot = sym & 3
    if rot == 1:
        q[:, 0], q[:, 1] = -q[:, 1].copy(), q[:, 0].copy()
        q[:, 2] += 0.5 * math.pi
    elif rot == 2:
        q[:, 0], q[:, 1] = -q[:, 0], -q[:, 1]
    elif rot == 3:
        q[:, 0], q[:, 1] = q[:, 1].copy(), -q[:, 0].copy()
        q[:, 2] -= 0.5 * math.pi
    return box_0L_np(q)[0]


def sat_pair_overlaps(q: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(i_idx, j_idx, penetration)` for all strictly overlapping pairs (`ov > 0`)."""
    if len(q) < 2:
        e = np.empty(0, dtype=np.int32)
        return e, e, np.empty(0, dtype=np.float64)
    pairs = cKDTree(q[:, :2]).query_pairs(1.4142136, output_type="ndarray")
    if len(pairs) == 0:
        e = np.empty(0, dtype=np.int32)
        return e, e, np.empty(0, dtype=np.float64)
    i, j = pairs[:, 0], pairs[:, 1]
    c = np.cos(q[:, 2])
    s = np.sin(q[:, 2])
    dx = q[j, 0] - q[i, 0]
    dy = q[j, 1] - q[i, 1]
    ci, si, cj, sj = c[i], s[i], c[j], s[j]
    co = ci * cj + si * sj
    so = si * cj - ci * sj
    r = 0.5 * (1.0 + np.abs(co) + np.abs(so))
    sep = np.maximum(
        np.maximum(np.abs(dx * ci + dy * si), np.abs(dy * ci - dx * si)),
        np.maximum(np.abs(dx * cj + dy * sj), np.abs(dy * cj - dx * sj)),
    )
    ov = r - sep
    mask = ov > 0.0
    return i[mask].astype(np.int32), j[mask].astype(np.int32), ov[mask]


def pair_stress_stats(q: np.ndarray) -> Tuple[float, float, int]:
    """Return `(max_overlap, sum_overlap, num_overlapping_pairs)`."""
    _, _, ov = sat_pair_overlaps(q)
    if len(ov) == 0:
        return 0.0, 0.0, 0
    return float(ov.max()), float(ov.sum()), int(len(ov))


def sat_bipartite_conflicts(
    a: np.ndarray,
    b: np.ndarray,
    tol: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Find all pairs `(ia, ib)` between sets `a` and `b` with SAT penetration `> tol`."""
    if len(a) == 0 or len(b) == 0:
        e = np.empty(0, dtype=np.int32)
        return e, e, np.empty(0, dtype=np.float64)
    ta = cKDTree(a[:, :2])
    tb = cKDTree(b[:, :2])
    hits = ta.query_ball_tree(tb, r=1.4142136)
    ia_list: List[int] = []
    ib_list: List[int] = []
    for idx_a, nbrs in enumerate(hits):
        if nbrs:
            ia_list.extend([idx_a] * len(nbrs))
            ib_list.extend(nbrs)
    if not ia_list:
        e = np.empty(0, dtype=np.int32)
        return e, e, np.empty(0, dtype=np.float64)

    ia = np.asarray(ia_list, dtype=np.int32)
    ib = np.asarray(ib_list, dtype=np.int32)
    ca, sa = np.cos(a[ia, 2]), np.sin(a[ia, 2])
    cb, sb = np.cos(b[ib, 2]), np.sin(b[ib, 2])
    dx = b[ib, 0] - a[ia, 0]
    dy = b[ib, 1] - a[ia, 1]
    co = ca * cb + sa * sb
    so = sa * cb - ca * sb
    r = 0.5 * (1.0 + np.abs(co) + np.abs(so))
    sep = np.maximum(
        np.maximum(np.abs(dx * ca + dy * sa), np.abs(dy * ca - dx * sa)),
        np.maximum(np.abs(dx * cb + dy * sb), np.abs(dy * cb - dx * sb)),
    )
    ov = r - sep
    keep = ov > tol
    return ia[keep], ib[keep], ov[keep]


# ---------------------------------------------------------------------------
# 2D Sweep-Line Iterative Lazy Segment-Tree Subset Selector
# ---------------------------------------------------------------------------

def _witness_box_2d(
    x: np.ndarray,
    y: np.ndarray,
    h: np.ndarray,
    T: float,
) -> Optional[Tuple[int, float, float]]:
    """Find `(max_count, best_ox, best_oy)` over all `[ox, ox + T] x [oy, oy + T]` windows.

    Exact `O(N log N)` 2D sweep-line with an iterative lazy max segment tree.
    """
    x_lo = x + h - T
    x_hi = x - h
    y_lo = y + h - T
    y_hi = y - h
    valid = (x_lo <= x_hi + 1e-13) & (y_lo <= y_hi + 1e-13)
    idx = np.flatnonzero(valid)
    m = len(idx)
    if m == 0:
        return None

    xl = x_lo[idx]
    xh = x_hi[idx]
    yl = y_lo[idx]
    yh = y_hi[idx]
    # Snap tiny negative interval widths caused by roundoff
    xh = np.maximum(xl, xh)
    yh = np.maximum(yl, yh)

    ys = np.unique(np.concatenate([yl, yh]))
    ny = len(ys)
    y0_arr = np.searchsorted(ys, yl)
    y1_arr = np.searchsorted(ys, yh)

    # Build x-events: process +1 (add at xl) BEFORE -1 (remove at xh) at identical x
    ev_x = np.concatenate([xl, xh])
    ev_d = np.concatenate([np.ones(m, dtype=np.int32), -np.ones(m, dtype=np.int32)])
    ev_y0 = np.concatenate([y0_arr, y0_arr])
    ev_y1 = np.concatenate([y1_arr, y1_arr])
    # Sort key: primary ev_x ascending, secondary -ev_d ascending (+1 before -1)
    order = np.lexsort((-ev_d, ev_x))

    size = 1
    while size < ny:
        size <<= 1
    mx = [0] * (2 * size)
    lz = [0] * (2 * size)

    def _range_add(ql: int, qr: int, val: int) -> None:
        l = ql + size
        r = qr + size
        l0, r0 = l, r
        while l <= r:
            if l & 1:
                mx[l] += val
                lz[l] += val
                l += 1
            if not (r & 1):
                mx[r] += val
                lz[r] += val
                r -= 1
            l >>= 1
            r >>= 1
        i = l0 >> 1
        while i >= 1:
            c0 = mx[i << 1]
            c1 = mx[(i << 1) | 1]
            mx[i] = (c0 if c0 >= c1 else c1) + lz[i]
            i >>= 1
        i = r0 >> 1
        while i >= 1:
            c0 = mx[i << 1]
            c1 = mx[(i << 1) | 1]
            mx[i] = (c0 if c0 >= c1 else c1) + lz[i]
            i >>= 1

    def _argmax_leaf() -> int:
        node = 1
        while node < size:
            left = node << 1
            right = left | 1
            node = left if mx[left] >= mx[right] else right
        return min(ny - 1, node - size)

    best_cnt = 0
    best_ox = 0.0
    best_oy_idx = 0

    for ei in order.tolist():
        _range_add(int(ev_y0[ei]), int(ev_y1[ei]), int(ev_d[ei]))
        if mx[1] > best_cnt:
            best_cnt = mx[1]
            best_ox = float(ev_x[ei])
            best_oy_idx = _argmax_leaf()

    return best_cnt, best_ox, float(ys[best_oy_idx])


def max_count_crop_origin(
    q: np.ndarray,
    T: float,
    eps: float = 1e-11,
) -> Tuple[int, float, float, np.ndarray]:
    """Find optimal translation `(ox, oy)` maximizing tiles of `q` completely inside `[ox, ox+T] x [oy, oy+T]`."""
    q_arr = np.asarray(q, dtype=np.float64)
    if len(q_arr) == 0:
        return 0, 0.0, 0.0, np.zeros(0, dtype=bool)
    h = half_extent_np(q_arr[:, 2])
    wb = _witness_box_2d(q_arr[:, 0], q_arr[:, 1], h, T)
    if wb is None:
        return 0, 0.0, 0.0, np.zeros(len(q_arr), dtype=bool)
    _, ox, oy = wb
    mask = (
        (q_arr[:, 0] - h >= ox - eps)
        & (q_arr[:, 0] + h <= ox + T + eps)
        & (q_arr[:, 1] - h >= oy - eps)
        & (q_arr[:, 1] + h <= oy + T + eps)
    )
    return int(mask.sum()), ox, oy, mask


def drop_excess_smart(q: np.ndarray, excess: int) -> np.ndarray:
    """Drop `excess` tiles from `q`, eliminating SAT-colliding tiles first, then peripheral outliers."""
    cur = np.asarray(q, dtype=np.float64).copy()
    if excess <= 0 or len(cur) <= excess:
        return cur
    for _ in range(excess):
        n = len(cur)
        ii, jj, ov = sat_pair_overlaps(cur)
        ov_sum = np.zeros(n, dtype=np.float64)
        if len(ov) > 0:
            np.add.at(ov_sum, ii, ov)
            np.add.at(ov_sum, jj, ov)
        if float(ov_sum.max()) > 1e-12:
            drop_i = int(np.argmax(ov_sum))
        else:
            # Drop the single tile whose removal shrinks or loosens the bounding box most
            h = half_extent_np(cur[:, 2])
            lo_x, hi_x = float((cur[:, 0] - h).min()), float((cur[:, 0] + h).max())
            lo_y, hi_y = float((cur[:, 1] - h).min()), float((cur[:, 1] + h).max())
            wall_touch = (
                ((cur[:, 0] - h) <= lo_x + 1e-6).astype(np.float64)
                + ((cur[:, 0] + h) >= hi_x - 1e-6).astype(np.float64)
                + ((cur[:, 1] - h) <= lo_y + 1e-6).astype(np.float64)
                + ((cur[:, 1] + h) >= hi_y - 1e-6).astype(np.float64)
            )
            center = cur[:, :2].mean(axis=0)
            rad = np.max(np.abs(cur[:, :2] - center), axis=1) + h
            drop_i = int(np.argmax(wall_touch * 2.0 + rad))
        cur = np.delete(cur, drop_i, axis=0)
    return cur


def compact_k_subset(
    q: np.ndarray,
    k: int,
    bisection_iters: int = 26,
) -> Optional[Tuple[np.ndarray, float]]:
    """Select an exact `k`-tile subset of `q` with provably minimal enclosing square side `Lq`.

    Returns `(q_0L, Lq)` boxed in `[0, Lq]^2`, or `None` if `len(q) < k`.
    """
    q_arr = np.asarray(q, dtype=np.float64)
    n = len(q_arr)
    if n < k or k <= 0:
        return None
    q_box, L_full = box_0L_np(q_arr)
    if n == k:
        return q_box, L_full

    h = half_extent_np(q_box[:, 2])
    x, y = q_box[:, 0], q_box[:, 1]
    lo = max(float(np.sort(2.0 * h)[k - 1]), math.sqrt(float(k)) * 0.85)
    hi = L_full
    for _ in range(bisection_iters):
        mid = 0.5 * (lo + hi)
        wb = _witness_box_2d(x, y, h, mid)
        if wb is not None and wb[0] >= k:
            hi = mid
        else:
            lo = mid

    T_star = hi + 1e-11
    cnt, ox, oy, mask = max_count_crop_origin(q_box, T_star, eps=1e-9)
    if cnt < k:
        # Rare tie boundary: relax T_star by 1e-7
        cnt, ox, oy, mask = max_count_crop_origin(q_box, T_star + 1e-7, eps=1e-8)
        if cnt < k:
            trimmed = drop_excess_smart(q_box, n - k)
            return box_0L_np(trimmed)

    sub = q_box[mask].copy()
    if len(sub) > k:
        sub = drop_excess_smart(sub, len(sub) - k)
    return box_0L_np(sub)


# ---------------------------------------------------------------------------
# Exact Bipartite König MIS & Soft 3-Donor Joint König Solver
# ---------------------------------------------------------------------------

def _bipartite_mis_masks(
    na: int,
    nb: int,
    ia: np.ndarray,
    ib: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact König Maximum Independent Set on a bipartite conflict graph `(na, nb, edges)`."""
    if na == 0 or nb == 0 or len(ia) == 0:
        return np.ones(na, dtype=bool), np.ones(nb, dtype=bool)
    graph = sp.csr_matrix((np.ones(len(ia), dtype=np.int8), (ia, ib)), shape=(na, nb))
    match_a = maximum_bipartite_matching(graph, perm_type="column")  # length na -> matched b or -1
    match_b = np.full(nb, -1, dtype=np.int32)
    matched_a = np.flatnonzero(match_a >= 0)
    match_b[match_a[matched_a]] = matched_a

    # Alternating BFS starting from unmatched A vertices:
    # A -> B along any conflict edge, B -> A ONLY along matched edge.
    adj_a: List[List[int]] = [[] for _ in range(na)]
    for u, v in zip(ia.tolist(), ib.tolist()):
        adj_a[u].append(v)

    vis_a = np.zeros(na, dtype=bool)
    vis_b = np.zeros(nb, dtype=bool)
    queue: List[int] = [u for u in range(na) if match_a[u] < 0]
    for u in queue:
        vis_a[u] = True

    head = 0
    while head < len(queue):
        u = queue[head]
        head += 1
        for v in adj_a[u]:
            if not vis_b[v] and match_a[u] != v:
                vis_b[v] = True
                u2 = int(match_b[v])
                if u2 >= 0 and not vis_a[u2]:
                    vis_a[u2] = True
                    queue.append(u2)

    # König's theorem: Min Vertex Cover = (~vis_a) U (vis_b) -> MIS = vis_a U (~vis_b)
    return vis_a, ~vis_b


def konig_mis_merge(a: np.ndarray, b: np.ndarray, tol: float = 0.015) -> np.ndarray:
    """Merge two `[0, L]^2` crystals via exact bipartite König MIS at soft SAT tolerance `tol`."""
    if len(a) == 0:
        return b.copy()
    if len(b) == 0:
        return a.copy()
    ia, ib, _ = sat_bipartite_conflicts(a, b, tol=tol)
    keep_a, keep_b = _bipartite_mis_masks(len(a), len(b), ia, ib)
    return np.vstack([a[keep_a], b[keep_b]])


def _select_seam_patch(
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    tol: float,
    max_patch: int = 12,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract up to `max_patch` tiles of donor `c` nearest the `(a, b)` conflict seam, plus nearby `(a, b)` anchors."""
    ia, ib, _ = sat_bipartite_conflicts(a, b, tol=tol)
    if len(ia) == 0 or len(c) == 0:
        return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.float64)
    ua = np.unique(ia)
    ub = np.unique(ib)
    seam_ab = np.vstack([a[ua], b[ub]])
    seam_mid = 0.5 * (a[ia, :2] + b[ib, :2])
    dists, _ = cKDTree(seam_mid).query(c[:, :2], k=1)
    keep_c = np.argsort(dists)[: min(max_patch, len(c))]
    patch_c = c[keep_c]
    # Restrict patch to tiles within 2.4 units of the conflict seam
    d_patch, _ = cKDTree(seam_mid).query(patch_c[:, :2], k=1)
    patch_c = patch_c[d_patch < 2.4]
    return patch_c, seam_ab


def _dual_contact_snaps(
    c_patch: np.ndarray,
    seam_ab: np.ndarray,
    T: float,
    max_shift: float = 0.50,
    max_snaps: int = 6,
) -> List[np.ndarray]:
    """Generate `2x2` dual-contact SAT-snapped translations of `c_patch` inside `[0, T]^2`."""
    out: List[np.ndarray] = []
    if len(c_patch) == 0:
        return out

    def _crop_in_T(arr: np.ndarray, margin: float = 0.008) -> np.ndarray:
        h = half_extent_np(arr[:, 2])
        m = (
            (arr[:, 0] - h >= -margin)
            & (arr[:, 0] + h <= T + margin)
            & (arr[:, 1] - h >= -margin)
            & (arr[:, 1] + h <= T + margin)
        )
        out_c = arr[m].copy()
        if len(out_c) > 0:
            hc = h[m]
            out_c[:, 0] = np.clip(out_c[:, 0], hc, np.maximum(hc, T - hc))
            out_c[:, 1] = np.clip(out_c[:, 1], hc, np.maximum(hc, T - hc))
        return out_c

    base_in = _crop_in_T(c_patch)
    if len(base_in) > 0:
        out.append(base_in)
    if len(seam_ab) < 2:
        return out

    # Collect close `(c_i, s_j)` candidate contact equations `n_vec . shift = rhs`
    cc, sc = np.cos(c_patch[:, 2]), np.sin(c_patch[:, 2])
    cs, ss = np.cos(seam_ab[:, 2]), np.sin(seam_ab[:, 2])
    nbrs = cKDTree(seam_ab[:, :2]).query_ball_point(c_patch[:, :2], r=1.85)
    contacts: List[Tuple[int, int, np.ndarray, float]] = []

    for ic, js in enumerate(nbrs):
        ax_c0 = np.array([cc[ic], sc[ic]])
        ax_c1 = np.array([-sc[ic], cc[ic]])
        for is_ in js[:4]:
            ax_s0 = np.array([cs[is_], ss[is_]])
            ax_s1 = np.array([-ss[is_], cs[is_]])
            co = cc[ic] * cs[is_] + sc[ic] * ss[is_]
            so = sc[ic] * cs[is_] - cc[ic] * ss[is_]
            rad = 0.5 * (1.0 + abs(co) + abs(so))
            diff = c_patch[ic, :2] - seam_ab[is_, :2]
            opts = np.stack([ax_c0, ax_c1, ax_s0, ax_s1], axis=0)
            proj = opts @ diff
            pick = int(np.argmax(np.abs(proj)))
            sgn = 1.0 if proj[pick] >= 0.0 else -1.0
            nvec = opts[pick] * sgn
            # Touching condition: nvec . (diff + shift) == rad - 0.004 (slight soft kiss)
            rhs = (rad - 0.004) - float(nvec @ diff)
            if abs(rhs) <= max_shift:
                contacts.append((ic, is_, nvec, rhs))

    seen_shifts: List[np.ndarray] = [np.zeros(2)]
    limit = min(len(contacts), 24)
    for idx1 in range(limit):
        ic1, is1, n1, r1 = contacts[idx1]
        for idx2 in range(idx1 + 1, limit):
            ic2, is2, n2, r2 = contacts[idx2]
            if ic1 == ic2 and is1 == is2:
                continue
            det = float(n1[0] * n2[1] - n1[1] * n2[0])
            if abs(det) < 0.22:
                continue
            sh = np.array([
                (r1 * n2[1] - r2 * n1[1]) / det,
                (n1[0] * r2 - n2[0] * r1) / det,
            ], dtype=np.float64)
            if float(np.hypot(sh[0], sh[1])) > max_shift:
                continue
            if any(float(np.hypot(*(sh - prev))) < 0.035 for prev in seen_shifts):
                continue
            seen_shifts.append(sh)
            shifted = c_patch.copy()
            shifted[:, :2] += sh
            cropped = _crop_in_T(shifted)
            if len(cropped) > 0:
                out.append(cropped)
                if len(out) >= max_snaps:
                    return out
    return out


def soft_triple_konig_solve(
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    tol: float = 0.018,
    node_limit: int = 320,
) -> np.ndarray:
    """Solve 3-donor Maximum Independent Set on `(a, b, c)` at soft SAT tolerance `tol`.

     assumes `a`, `b`, and `c` are internally feasible (`<= tol`), decomposes `(a, b, c)` into
    connected components, solves 2-color components exactly via König's theorem, and branches
     ONLY on the small `C`-patch vertices (`|C_comp| <= 12`) with exact bipartite König +
    2-color clique upper-bound pruning.
    """
    if len(c) == 0:
        return konig_mis_merge(a, b, tol=tol)
    # First prune any internal self-overlaps inside c_patch > tol
    if len(c) >= 2:
        ic1, ic2, ov_c = sat_pair_overlaps(c)
        bad_c = ov_c > tol
        if np.any(bad_c):
            keep_c = np.ones(len(c), dtype=bool)
            for u, v in zip(ic1[bad_c].tolist(), ic2[bad_c].tolist()):
                if keep_c[u] and keep_c[v]:
                    keep_c[v] = False
            c = c[keep_c]
            if len(c) == 0:
                return konig_mis_merge(a, b, tol=tol)

    na, nb, nc = len(a), len(b), len(c)
    ia_ab, ib_ab, _ = sat_bipartite_conflicts(a, b, tol=tol)
    ia_ac, ic_ac, _ = sat_bipartite_conflicts(a, c, tol=tol)
    ib_bc, ic_bc, _ = sat_bipartite_conflicts(b, c, tol=tol)

    # Bitmask conflicts from each C vertex into A and B
    c_blocks_a = [np.zeros(na, dtype=bool) for _ in range(nc)]
    c_blocks_b = [np.zeros(nb, dtype=bool) for _ in range(nc)]
    for u, w in zip(ia_ac.tolist(), ic_ac.tolist()):
        c_blocks_a[w][u] = True
    for v, w in zip(ib_bc.tolist(), ic_bc.tolist()):
        c_blocks_b[w][v] = True

    # Order C vertices by conflict degree ascending / fewest blocked A+B first
    c_deg = [int(c_blocks_a[w].sum() + c_blocks_b[w].sum()) for w in range(nc)]
    # Immediate keep for isolated C vertices (0 conflicts with A and B!)
    free_c = [w for w in range(nc) if c_deg[w] == 0]
    active_c = sorted([w for w in range(nc) if c_deg[w] > 0], key=lambda w: c_deg[w])

    # Baseline: C = empty (pure 2-donor König + any conflict-free C tiles)
    ka0, kb0 = _bipartite_mis_masks(na, nb, ia_ab, ib_ab)
    best_ka = ka0
    best_kb = kb0
    best_kc = np.zeros(nc, dtype=bool)
    for w in free_c:
        best_kc[w] = True
    best_total = int(best_ka.sum() + best_kb.sum() + best_kc.sum())

    if not active_c:
        return np.vstack([a[best_ka], b[best_kb], c[best_kc]])

    nodes_used = 0
    avail_a0 = np.ones(na, dtype=bool)
    avail_b0 = np.ones(nb, dtype=bool)
    chosen_c0 = best_kc.copy()

    def _solve_ab_sub(av_a: np.ndarray, av_b: np.ndarray) -> Tuple[int, np.ndarray, np.ndarray]:
        idx_a = np.flatnonzero(av_a)
        idx_b = np.flatnonzero(av_b)
        if len(idx_a) == 0 or len(idx_b) == 0:
            return len(idx_a) + len(idx_b), av_a.copy(), av_b.copy()
        map_a = np.full(na, -1, dtype=np.int32)
        map_b = np.full(nb, -1, dtype=np.int32)
        map_a[idx_a] = np.arange(len(idx_a), dtype=np.int32)
        map_b[idx_b] = np.arange(len(idx_b), dtype=np.int32)
        ma = map_a[ia_ab]
        mb = map_b[ib_ab]
        valid_e = (ma >= 0) & (mb >= 0)
        ka_sub, kb_sub = _bipartite_mis_masks(len(idx_a), len(idx_b), ma[valid_e], mb[valid_e])
        out_a = np.zeros(na, dtype=bool)
        out_b = np.zeros(nb, dtype=bool)
        out_a[idx_a[ka_sub]] = True
        out_b[idx_b[kb_sub]] = True
        return int(out_a.sum() + out_b.sum()), out_a, out_b

    def _dfs(pos: int, av_a: np.ndarray, av_b: np.ndarray, cur_c: np.ndarray, c_cnt: int) -> None:
        nonlocal nodes_used, best_total, best_ka, best_kb, best_kc
        if nodes_used >= node_limit:
            return
        nodes_used += 1
        ab_val, ka_cur, kb_cur = _solve_ab_sub(av_a, av_b)
        if ab_val + c_cnt > best_total:
            best_total = ab_val + c_cnt
            best_ka, best_kb, best_kc = ka_cur, kb_cur, cur_c.copy()

        rem_c = len(active_c) - pos
        if pos >= len(active_c) or ab_val + c_cnt + rem_c <= best_total:
            return

        w = active_c[pos]
        # Branch 1: Include C[w] (only worthwhile if it doesn't trivially lose >rem_c tiles)
        next_a = av_a & (~c_blocks_a[w])
        next_b = av_b & (~c_blocks_b[w])
        if int(next_a.sum() + next_b.sum()) + c_cnt + rem_c > best_total:
            cur_c[w] = True
            _dfs(pos + 1, next_a, next_b, cur_c, c_cnt + 1)
            cur_c[w] = False

        # Branch 2: Exclude C[w]
        if ab_val + c_cnt + (rem_c - 1) > best_total:
            _dfs(pos + 1, av_a, av_b, cur_c, c_cnt)

    _dfs(0, avail_a0, avail_b0, chosen_c0, len(free_c))
    parts = [a[best_ka], b[best_kb]]
    if np.any(best_kc):
        parts.append(c[best_kc])
    return np.vstack(parts)


# ---------------------------------------------------------------------------
# Cross-Shell Donor Selection & Deficit Pocket Filler
# ---------------------------------------------------------------------------

def pick_konig_donors(
    n: int,
    L_ref: float,
    parent_layouts: Optional[Sequence[np.ndarray]] = None,
    max_shell_donors: int = 10,
) -> Dict[str, Any]:
    """Gather exact-`n`, `n+1..n+3`, and cross-shell (`dk in [-8..+8]`) donors for operators."""
    from .motif_miner import get_cached_main_bank

    main_layouts: Dict[int, np.ndarray] = {}
    main_sides: Dict[int, float] = {}
    if DEFAULT_BASELINE_CSV.exists():
        try:
            main_layouts, main_sides = get_cached_main_bank(DEFAULT_BASELINE_CSV)
        except Exception:
            pass

    by_count: Dict[int, List[Tuple[float, str, np.ndarray]]] = {}
    for idx, arr in enumerate(parent_layouts or ()):
        if arr is not None and arr.ndim == 2 and arr.shape[1] == 3 and len(arr) >= 2:
            q, Lq = box_0L_np(arr)
            by_count.setdefault(len(q), []).append((Lq, f"elite{idx}", q))

    for k_id, arr in main_layouts.items():
        q, Lq = box_0L_np(arr)
        by_count.setdefault(k_id, []).append((Lq, f"main{k_id}", q))

    for k_id in by_count:
        by_count[k_id].sort(key=lambda t: t[0])

    m = int(math.isqrt(max(2, n)))
    s = n - m * m

    # Cross-shell donors: dk = mk - m in [-8..+8] \ {0}
    shell_candidates: List[Tuple[float, int, int, float, str, np.ndarray]] = []
    seen_k: set[int] = set()
    for dk in range(-8, 9):
        if dk == 0:
            continue
        mk = m + dk
        if mk < 3:
            continue
        base_ks = {mk * mk + s}
        if m > 0:
            base_ks.add(mk * mk + int(round(s * mk / m)))
        for k0 in list(base_ks):
            for delta in (0, -1, 1, 2):
                k_cand = k0 + delta
                if k_cand <= mk * mk or k_cand >= (mk + 1) ** 2 or k_cand > 1000 or k_cand == n:
                    continue
                if k_cand in seen_k or k_cand not in by_count:
                    continue
                seen_k.add(k_cand)
                Lk, tag, qk = by_count[k_cand][0]
                proj_L = Lk - dk  # Contracting by dk (if dk>0) or expanding by |dk| (if dk<0)
                sk = k_cand - mk * mk
                ds = min(abs(sk - s), abs(sk * (m / float(mk)) - s))
                # Score: strongly favor donors whose projected side Lk - dk beats L_ref!
                score = (proj_L - L_ref) + 0.0025 * abs(dk) + 0.0020 * ds
                shell_candidates.append((score, k_cand, dk, Lk, tag, qk))

    shell_candidates.sort(key=lambda t: t[0])
    return {
        "m": m,
        "s": s,
        "by_count": by_count,
        "main_sides": main_sides,
        "shell_donors": shell_candidates[:max_shell_donors],
    }


def _fill_small_deficit_0L(
    q_0L: np.ndarray,
    target_n: int,
    T_box: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Fill `1..4` missing squares into maximum-clearance pockets inside `[0, T_box]^2`."""
    cur = q_0L.copy()
    need = target_n - len(cur)
    if need <= 0:
        return cur
    folded = np.abs(((cur[:, 2] + math.pi / 4.0) % (math.pi / 2.0)) - math.pi / 4.0)
    tilted = folded[folded > 0.01]
    dom_ang = float(np.median(tilted)) if len(tilted) > 0 else 0.0
    cand_angles = (0.0, dom_ang, -dom_ang, math.pi / 4.0)

    # Sample interior pocket grid inside [0.52, T_box - 0.52]^2
    lo = 0.505
    hi = max(lo + 0.05, T_box - 0.505)
    gx = np.linspace(lo, hi, 26)
    mx, my = np.meshgrid(gx, gx, indexing="xy")
    grid_xy = np.column_stack([mx.ravel(), my.ravel()])

    for _ in range(need):
        jitter_xy = grid_xy + rng.normal(0.0, 0.035, size=grid_xy.shape)
        jitter_xy = np.clip(jitter_xy, lo, hi)
        dists, _ = cKDTree(cur[:, :2]).query(jitter_xy, k=1)
        top_pts = jitter_xy[np.argsort(-dists)[:8]]

        best_tile = None
        best_ov = 1e9
        for pt in top_pts:
            for ang in cand_angles:
                h = 0.5 * (abs(math.cos(ang)) + abs(math.sin(ang)))
                tx = float(np.clip(pt[0], h + 1e-4, max(h + 2e-4, T_box - h - 1e-4)))
                ty = float(np.clip(pt[1], h + 1e-4, max(h + 2e-4, T_box - h - 1e-4)))
                tile = np.array([[tx, ty, ang]], dtype=np.float64)
                _, _, ov = sat_bipartite_conflicts(cur, tile, tol=0.0)
                max_ov = float(ov.max()) if len(ov) > 0 else 0.0
                if max_ov < best_ov:
                    best_ov = max_ov
                    best_tile = tile[0]
        if best_tile is None:
            best_tile = np.array([0.5 * T_box, 0.5 * T_box, dom_ang], dtype=np.float64)
        cur = np.vstack([cur, best_tile[None, :]])
    return cur


def _donor_cropped_variants(
    q_0L: np.ndarray,
    L_src: float,
    T: float,
    syms: Sequence[int],
) -> List[Tuple[str, np.ndarray]]:
    """Anchor donor `q_0L` inside `[0, T]^2` via `max_count_crop_origin` and opposite corners."""
    out: List[Tuple[str, np.ndarray]] = []
    for sym in syms:
        qs = apply_d4_0L(q_0L, sym)
        _, ox, oy, m_opt = max_count_crop_origin(qs, T)
        if int(m_opt.sum()) >= 4:
            sub = qs[m_opt].copy()
            sub[:, 0] -= ox
            sub[:, 1] -= oy
            out.append((f"s{sym}opt", sub))

        # Opposite-corner anchors (BL at (0,0) and TR at (T - L_src, T - L_src)) for König splices.
        # Use soft wall margin (~0.008) + gentle wall clamp so TL/BR corner tiles aren't
        # amputated when T = L_ref - 0.001..0.005!
        wall_margin = 0.008
        for tag_c, dx, dy in (
            ("BL", 0.0, 0.0),
            ("TR", T - L_src, T - L_src),
            ("TL", 0.0, T - L_src),
            ("BR", T - L_src, 0.0),
        ):
            shifted = qs.copy()
            shifted[:, 0] += dx
            shifted[:, 1] += dy
            h = half_extent_np(shifted[:, 2])
            keep = (
                (shifted[:, 0] - h >= -wall_margin)
                & (shifted[:, 0] + h <= T + wall_margin)
                & (shifted[:, 1] - h >= -wall_margin)
                & (shifted[:, 1] + h <= T + wall_margin)
            )
            if int(keep.sum()) >= 4:
                sub_c = shifted[keep].copy()
                hk = h[keep]
                sub_c[:, 0] = np.clip(sub_c[:, 0], hk, np.maximum(hk, T - hk))
                sub_c[:, 1] = np.clip(sub_c[:, 1], hk, np.maximum(hk, T - hk))
                out.append((f"s{sym}{tag_c}", sub_c))
    return out


# ---------------------------------------------------------------------------
# Operator 1: `dual_axis_konig` — Dual-Axis, Half-Row Sawtooth & Periodic König Cloner
# ---------------------------------------------------------------------------

def _dual_axis_clone_one(
    q_src: np.ndarray,
    L_src: float,
    dm: int,
    target_n: int,
    L_ref: float,
    mode: str,
    tol: float,
    shrink_delta: float,
    rng: np.random.Generator,
) -> Optional[Tuple[np.ndarray, float, float, str]]:
    """Clone donor `q_src` across shift `dm = m_target - m_donor` and extract exact `target_n` via `compact_k_subset`."""
    # _dual_axis_clone_job uses Ln = L_src + dm (projected box side!) with 0.008 soft wall margin
    # so contracting an upper-shell breakthrough (e.g. L(401)=20.5322 -> Ln=19.5322 < L(362)=19.5355!)
    # preserves all 4 corner tiles instead of dropping TL/BR corners!
    T_box = min(L_src + dm, L_ref) - shrink_delta
    if T_box <= math.sqrt(target_n) + 1e-5:
        return None

    shift = float(dm) if (L_src + dm <= L_ref + 0.006) else (T_box - L_src)
    wall_margin = 0.008

    def _crop_T(arr: np.ndarray) -> np.ndarray:
        h = half_extent_np(arr[:, 2])
        keep = (
            (arr[:, 0] - h >= -wall_margin)
            & (arr[:, 0] + h <= T_box + wall_margin)
            & (arr[:, 1] - h >= -wall_margin)
            & (arr[:, 1] + h <= T_box + wall_margin)
        )
        sub_c = arr[keep].copy()
        if len(sub_c) > 0:
            hk = h[keep]
            sub_c[:, 0] = np.clip(sub_c[:, 0], hk, np.maximum(hk, T_box - hk))
            sub_c[:, 1] = np.clip(sub_c[:, 1], hk, np.maximum(hk, T_box - hk))
        return sub_c

    p_bl = _crop_T(q_src)
    p_tr = q_src.copy()
    if mode == "BLTR":
        p_tr[:, 0] += shift
        p_tr[:, 1] += shift
        merged = konig_mis_merge(p_bl, _crop_T(p_tr), tol=tol)
    elif mode == "BLTRh_y":
        # Half-row sawtooth shift: slides half a unit cell along y to dodge oblique defect cores!
        p_tr[:, 0] += shift
        p_tr[:, 1] += shift + 0.5
        merged = konig_mis_merge(p_bl, _crop_T(p_tr), tol=tol)
    elif mode == "BLTRh_x":
        p_tr[:, 0] += shift + 0.5
        p_tr[:, 1] += shift
        merged = konig_mis_merge(p_bl, _crop_T(p_tr), tol=tol)
    elif mode == "TLBR":
        p_tl = q_src.copy()
        p_tl[:, 1] += shift
        p_br = q_src.copy()
        p_br[:, 0] += shift
        merged = konig_mis_merge(_crop_T(p_tl), _crop_T(p_br), tol=tol)
    else:  # "4piece": 4-corner periodic König crystal grow/contract!
        p_tr[:, 0] += shift
        p_tr[:, 1] += shift
        m_diag1 = konig_mis_merge(p_bl, _crop_T(p_tr), tol=tol)
        p_tl = q_src.copy()
        p_tl[:, 1] += shift
        p_br = q_src.copy()
        p_br[:, 0] += shift
        m_diag2 = konig_mis_merge(_crop_T(p_tl), _crop_T(p_br), tol=tol)
        merged = konig_mis_merge(m_diag1, m_diag2, tol=tol)

    ng = len(merged)
    if ng < target_n - 3:
        return None
    if ng >= target_n:
        comp = compact_k_subset(merged, target_n)
        if comp is None:
            return None
        q_out, L_out = comp
    else:
        q_out = _fill_small_deficit_0L(merged, target_n, T_box, rng)
        q_out, L_out = box_0L_np(q_out)

    max_ov, _, n_bad = pair_stress_stats(q_out)
    if max_ov > 0.048 or n_bad > max(24, target_n // 10):
        return None
    return q_out, L_out, max_ov, f"{mode};dm={dm:+d};ng={ng};tol={tol:.3f}"


def _rect_l_border_lift(
    q_0L: np.ndarray,
    L_src: float,
    dm_grow: int,
    target_n: int,
    sym: int,
) -> Optional[Tuple[np.ndarray, float, float, str]]:
    """Grow a lower-shell donor by `+dm_grow` exact axis-aligned L-border layers (zero-overlap lift)."""
    if dm_grow < 1:
        return None
    cur = apply_d4_0L(q_0L, sym)
    L_cur = L_src
    for _ in range(dm_grow):
        L_next = L_cur + 1.0
        m_strip = int(math.floor(L_next + 1e-6))
        if m_strip < 2:
            return None
        # Add top row at y = L_next - 0.5 and right col at x = L_next - 0.5
        xs = np.linspace(0.5, L_next - 1.5, max(1, m_strip - 1))
        top_row = np.column_stack([xs, np.full(len(xs), L_next - 0.5), np.zeros(len(xs))])
        ys = np.linspace(0.5, L_next - 0.5, m_strip)
        right_col = np.column_stack([np.full(len(ys), L_next - 0.5), ys, np.zeros(len(ys))])
        cur = np.vstack([cur, top_row, right_col])
        L_cur = L_next

    if len(cur) < target_n:
        return None
    comp = compact_k_subset(cur, target_n)
    if comp is None:
        return None
    q_out, L_out = comp
    max_ov, _, _ = pair_stress_stats(q_out)
    if max_ov > 0.025:
        return None
    return q_out, L_out, max_ov, f"Llift;dm=+{dm_grow};s={sym}"


def search_dual_axis_konig_seeds(
    n: int,
    L_ref: float,
    B: int,
    seed: int = 0,
    parent_layouts: Optional[Sequence[np.ndarray]] = None,
) -> List[Tuple[float, float, float, np.ndarray, str]]:
    """Generate ranked `(score, L_box, max_ov, q_centered, genome)` seeds via `dual_axis_konig`."""
    rng = np.random.default_rng(int(seed) & 0x7FFFFFFF)
    bank = pick_konig_donors(n, L_ref, parent_layouts=parent_layouts, max_shell_donors=10)
    m = bank["m"]
    by_count = bank["by_count"]
    shell_donors = bank["shell_donors"]

    scored: List[Tuple[float, float, float, np.ndarray, str]] = []

    def _record(q_0L: np.ndarray, Lq: float, ov: float, tag: str) -> None:
        qc, Lc = center_box_np(q_0L)
        # Merit parallels soft-König scorer: box side + soft overlap penalty
        merit = (Lc - L_ref) + 0.14 * ov
        scored.append((merit, Lc, ov, qc, tag))

    # 1. Exact surplus subset crops from n+1, n+2, n+3 via 2D segment-tree compact_k_subset!
    for n_sur in (n + 1, n + 2, n + 3):
        for L_s, tag_s, q_s in by_count.get(n_sur, [])[:2]:
            for sym in (0, 1, 4):
                qs = apply_d4_0L(q_s, sym)
                comp = compact_k_subset(qs, n)
                if comp is not None:
                    qo, Lo = comp
                    ov, _, _ = pair_stress_stats(qo)
                    _record(qo, Lo, ov, f"odak;sur={n_sur}({tag_s});s={sym}")

    # 2. Cross-shell 2D dual-axis, half-row sawtooth, 4-piece König clones & L-border lifts
    modes = ("BLTR", "BLTRh_y", "BLTRh_x", "TLBR", "4piece")
    tols = (0.012, 0.022, 0.0, 0.028)
    shrinks = (0.0005, 0.0020, 0.0045, 0.0)

    for _, k_src, dk, Lk, tag_k, qk in shell_donors:
        dm = -dk  # shift from donor shell mk = m + dk to target shell m
        if dm > 0 and dm <= 4:
            for sym in (0, 2, 4, 6):
                lifted = _rect_l_border_lift(qk, Lk, dm, n, sym)
                if lifted is not None:
                    _record(lifted[0], lifted[1], lifted[2], f"odak;src={k_src};{lifted[3]}")

        n_trials = max(6, min(20, (B * 2) // max(1, len(shell_donors))))
        for t_idx in range(n_trials):
            sym = int((t_idx + rng.integers(0, 8)) % 8)
            mode = modes[t_idx % len(modes)]
            tol = tols[(t_idx // 2) % len(tols)]
            sh_d = shrinks[t_idx % len(shrinks)]
            qs = apply_d4_0L(qk, sym)
            res = _dual_axis_clone_one(qs, Lk, dm, n, L_ref, mode, tol, sh_d, rng)
            if res is not None:
                _record(res[0], res[1], res[2], f"odak;src={k_src}({tag_k});s={sym};{res[3]}")

    scored.sort(key=lambda x: x[0])
    return scored


def gen_dual_axis_konig(
    n: int,
    L_main: float,
    B: int,
    device: torch.device,
    seed: int = 0,
    parent_layouts: Optional[Sequence[np.ndarray]] = None,
) -> Tuple[torch.Tensor, List[str]]:
    """Batch FamilyForge generator for `dual_axis_konig`."""
    from .motif_miner import gen_motif_shell_peel

    rng = np.random.default_rng(int(seed) & 0x7FFFFFFF)
    scored = search_dual_axis_konig_seeds(n, L_main, B=B, seed=seed, parent_layouts=parent_layouts)
    if not scored:
        return gen_motif_shell_peel(n, L_main, B, device, seed=seed, parent_layouts=parent_layouts)

    out = np.empty((B, n, 3), dtype=np.float32)
    genomes: List[str] = []
    k_uniq = min(len(scored), B)

    # First k_uniq slots: unperturbed top König crystals (preserving exact shrunken wall locks!)
    for i in range(k_uniq):
        _, Lc, ov, qc, tag = scored[i]
        out[i] = qc.astype(np.float32)
        genomes.append(f"{tag};L={Lc:.5f};ov={ov:.4f}")

    # Remaining slots: delicate micro-perturbations & D4 reflections of top König crystals
    top_pool = scored[: min(16, len(scored))]
    for b in range(k_uniq, B):
        _, Lc, ov, base_q, tag = top_pool[b % len(top_pool)]
        work = base_q.copy()
        tier = (b - k_uniq) % 4
        j_xy = (0.0003, 0.0010, 0.0025, 0.0055)[tier]
        j_ang = (0.0004, 0.0014, 0.0035, 0.0075)[tier]
        if tier >= 2:
            work[:, :2] *= float(rng.uniform(0.9985, 1.0000))
        work[:, :2] += rng.normal(0.0, j_xy, size=(n, 2))
        work[:, 2] += rng.normal(0.0, j_ang, size=(n,))
        out[b] = work.astype(np.float32)
        genomes.append(f"{tag};jit={tier}")

    return center_layouts(torch.from_numpy(out).to(device=device)), genomes


# ---------------------------------------------------------------------------
# Operator 2: `soft_triple_konig` — Soft 3-Donor König + Dual-Contact Seam Snapping
# ---------------------------------------------------------------------------

def search_soft_triple_konig_seeds(
    n: int,
    L_ref: float,
    B: int,
    seed: int = 0,
    parent_layouts: Optional[Sequence[np.ndarray]] = None,
    budget_sec: float = 2.8,
) -> List[Tuple[float, float, float, np.ndarray, str]]:
    """Generate ranked `(score, L_box, max_ov, q_centered, genome)` seeds via `soft_triple_konig`."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(int(seed) & 0x7FFFFFFF)
    bank = pick_konig_donors(n, L_ref, parent_layouts=parent_layouts, max_shell_donors=6)
    by_count = bank["by_count"]
    shell_donors = bank["shell_donors"]

    # Assemble rich donor pool: live exact-n elites, n+1, n+2, n-1, plus contracted cross-shell clones!
    donors: List[Tuple[str, float, np.ndarray]] = []
    for k_d in (n + 1, n + 2, n, n - 1, n + 3):
        for Ld, tag_d, qd in by_count.get(k_d, [])[:3]:
            donors.append((f"{tag_d}_k{k_d}", Ld, qd))

    # Synthesize 1-step dual-axis contracted cross-shell donors directly into the triple-König pool!
    for _, k_src, dk, Lk, tag_k, qk in shell_donors[:4]:
        dm = -dk
        res_cl = _dual_axis_clone_one(qk, Lk, dm, n, L_ref, "BLTR", 0.015, 0.001, rng)
        if res_cl is not None and res_cl[2] <= 0.022:
            donors.append((f"sh{k_src}", res_cl[1], res_cl[0]))

    scored: List[Tuple[float, float, float, np.ndarray, str]] = []
    if not donors:
        return scored

    def _accept_candidate(merged: np.ndarray, T: float, tol: float, tag: str) -> None:
        ng = len(merged)
        if ng < n - 2:
            return
        if ng >= n:
            comp = compact_k_subset(merged, n)
            if comp is None:
                return
            q_out, L_out = comp
        else:
            q_out = _fill_small_deficit_0L(merged, n, T, rng)
            q_out, L_out = box_0L_np(q_out)

        max_ov, sum_ov, n_bad = pair_stress_stats(q_out)
        if max_ov > 0.038 or n_bad > max(20, n // 12):
            return
        qc, Lc = center_box_np(q_out)
        merit = (Lc - L_ref) + 0.12 * max_ov + 0.015 * sum_ov
        scored.append((merit, Lc, max_ov, qc, f"{tag};ng={ng}"))

    shrinks = (0.0010, 0.0025, 0.0048)
    tols = (0.016, 0.023, 0.028)

    # Pre-build cropped donor variants inside strictly shrunken T = L_ref - shrink
    T_main = max(math.sqrt(n) + 1e-4, L_ref - shrinks[int(seed) % len(shrinks)])
    variants_per_donor: List[Tuple[str, List[Tuple[str, np.ndarray]]]] = []
    for d_name, Ld, qd in donors[:7]:
        syms = rng.choice(8, size=3, replace=False).tolist()
        if 0 not in syms:
            syms[0] = 0
        vars_d = _donor_cropped_variants(qd, Ld, T_main, syms)
        if vars_d:
            variants_per_donor.append((d_name, vars_d))

    nd = len(variants_per_donor)
    # 1. Self-shifted surplus triples (D_surplus@BL, D_surplus@TR, C_third)
    for idx_d in range(nd):
        if time.perf_counter() - t0 > budget_sec:
            break
        d_name, vars_d = variants_per_donor[idx_d]
        bls = [v for v in vars_d if v[0].endswith("BL")]
        trs = [v for v in vars_d if v[0].endswith("TR")]
        if bls and trs:
            va = bls[0][1]
            vb = trs[0][1]
            for tol in tols[:2]:
                ab_m = konig_mis_merge(va, vb, tol=tol)
                _accept_candidate(ab_m, T_main, tol, f"ostk;self={d_name};tol={tol:.3f}")
                if nd >= 2:
                    c_name, vars_c = variants_per_donor[(idx_d + 1) % nd]
                    vc = vars_c[0][1]
                    c_patch, seam_ab = _select_seam_patch(va, vb, vc, tol=tol, max_patch=10)
                    for sn_i, c_snap in enumerate(_dual_contact_snaps(c_patch, seam_ab, T_main, max_snaps=3)):
                        tri_m = soft_triple_konig_solve(va, vb, c_snap, tol=tol, node_limit=240)
                        _accept_candidate(tri_m, T_main, tol, f"ostk;self3={d_name}+{c_name};sn={sn_i};tol={tol:.3f}")

    # 2. Distinct 2-donor & 3-donor soft König + dual-contact SAT seam snapping
    max_rounds = max(12, min(48, B))
    for r_idx in range(max_rounds):
        if time.perf_counter() - t0 > budget_sec or nd < 1:
            break
        T_cur = max(math.sqrt(n) + 1e-4, L_ref - shrinks[r_idx % len(shrinks)])
        tol = tols[r_idx % len(tols)]
        ia = int(rng.integers(0, nd))
        ib = int((ia + rng.integers(1, max(2, nd))) % nd)
        ic = int((ib + rng.integers(1, max(2, nd))) % nd)

        na_tag, vars_a = variants_per_donor[ia]
        nb_tag, vars_b = variants_per_donor[ib]
        nc_tag, vars_c = variants_per_donor[ic]

        ta, va = vars_a[int(rng.integers(0, len(vars_a)))]
        tb, vb = vars_b[int(rng.integers(0, len(vars_b)))]
        tc, vc = vars_c[int(rng.integers(0, len(vars_c)))]

        # Re-scale slightly if T_cur != T_main
        if abs(T_cur - T_main) > 1e-7 and T_main > 1.0:
            scale = T_cur / T_main
            va = va.copy(); va[:, :2] *= scale
            vb = vb.copy(); vb[:, :2] *= scale
            vc = vc.copy(); vc[:, :2] *= scale

        ab_merged = konig_mis_merge(va, vb, tol=tol)
        _accept_candidate(ab_merged, T_cur, tol, f"ostk;ab={na_tag}({ta})+{nb_tag}({tb});tol={tol:.3f}")

        c_patch, seam_ab = _select_seam_patch(va, vb, vc, tol=tol, max_patch=11)
        if len(c_patch) > 0:
            snaps = _dual_contact_snaps(c_patch, seam_ab, T_cur, max_snaps=4)
            for sn_i, c_snap in enumerate(snaps):
                tri = soft_triple_konig_solve(va, vb, c_snap, tol=tol, node_limit=280)
                if len(tri) >= len(ab_merged):
                    _accept_candidate(
                        tri, T_cur, tol,
                        f"ostk;abc={na_tag}+{nb_tag}+{nc_tag}({tc});sn={sn_i};tol={tol:.3f}",
                    )

    scored.sort(key=lambda x: x[0])
    return scored


def gen_soft_triple_konig(
    n: int,
    L_main: float,
    B: int,
    device: torch.device,
    seed: int = 0,
    parent_layouts: Optional[Sequence[np.ndarray]] = None,
) -> Tuple[torch.Tensor, List[str]]:
    """Batch FamilyForge generator for `soft_triple_konig`."""
    rng = np.random.default_rng(int(seed) & 0x7FFFFFFF)
    scored = search_soft_triple_konig_seeds(n, L_main, B=B, seed=seed, parent_layouts=parent_layouts)
    if not scored:
        return gen_dual_axis_konig(n, L_main, B, device, seed=seed, parent_layouts=parent_layouts)

    out = np.empty((B, n, 3), dtype=np.float32)
    genomes: List[str] = []
    k_uniq = min(len(scored), B)

    for i in range(k_uniq):
        _, Lc, ov, qc, tag = scored[i]
        out[i] = qc.astype(np.float32)
        genomes.append(f"{tag};L={Lc:.5f};ov={ov:.4f}")

    top_pool = scored[: min(16, len(scored))]
    for b in range(k_uniq, B):
        _, Lc, ov, base_q, tag = top_pool[b % len(top_pool)]
        work = base_q.copy()
        tier = (b - k_uniq) % 4
        j_xy = (0.0003, 0.0009, 0.0022, 0.0050)[tier]
        j_ang = (0.0004, 0.0012, 0.0030, 0.0070)[tier]
        work[:, :2] += rng.normal(0.0, j_xy, size=(n, 2))
        work[:, 2] += rng.normal(0.0, j_ang, size=(n,))
        out[b] = work.astype(np.float32)
        genomes.append(f"{tag};jit={tier}")

    return center_layouts(torch.from_numpy(out).to(device=device)), genomes
