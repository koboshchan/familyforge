"""Motif extraction, cross-n trend anomaly scoring, and motif-evolution operators on `main`.

Instead of synthesizing packing families from scratch (which land 35-90mm behind `main`),
this module mines `main`'s own 1,000 packings (`baseline.csv`) plus live FamilyForge elites:

1. **Structural Motif Extraction (`extract_packing_motif`)**:
   Decomposes any `(n, 3)` layout into:
   - `axis_mask` vs `tilt_mask` (using folded angle mod pi/2),
   - connected tilted defect/strip clusters (`cKDTree` radius 1.58) with each cluster's
     centroid, bounding span, principal strip axis/width, and dominant/secondary tilt angles,
   - axis-aligned grid column/row histograms (`col_lines`, `row_lines`) and outer-wall flank depths.

2. **Neighbor-Trend Anomaly Scorer (`rank_trend_anomaly_targets`)**:
   Every `n` sits in shell `k = ceil(sqrt(n))` with shell offset `s = n - (k-1)^2` and
   fractional box side `f(k, s) = L(n) - (k-1)`. Scores each `n` on four concrete weaknesses:
   - **Iso-offset upper-shell gain**: `f(k, s) - f(k+m, s)` (`m in {1, 2}`), where donor
     `n_up = (k+m-1)^2 + s` already packs the *same* offset `s` with a strictly tighter
     fractional box (`+24` to `+50 mm` headroom on `n=125, 110, 90, 147, 342, 264, 579, 201...`),
   - **Iso-offset convexity bump**: `f(k, s) - 0.5 * (f(k-1, s) + f(k+1, s))`,
   - **Within-shell concavity spike**: `L(n) - 0.5 * (L(n-1) + L(n+1))`,
   - **Tiny step-up cliff**: small `L(n+1) - L(n)` (`< 12 mm`), where excising 1 square from
     `n+1` (or `n+2`) starts within `0-8 mm` of `L(n)`.

3. **Three Motif-Evolution Family Operators** (plug directly into FamilyForge v3):
   - `motif_shell_peel`: Takes upper/lower iso-offset donors `n_d = (k_d-1)^2 + s` (or `s +- 1`),
     identifies the cleanest axis-aligned column(s) + row(s) avoiding or minimally touching the
     donor's tilted motif, excises them, shifts the halves inward by `1.0` per peeled strip,
     and adjusts exact square count to `n`.
   - `motif_step_surgical`: Takes `main[n+1]`, `main[n+2]`, `main[n-1]`, or live elites for
     `n +- 1..2`, deletes boundary/seam/rattler squares (from `n+1`/`n+2`) with radial/directional
     pull-in, or splits a seam square into a tilted pair (from `n-1`).
   - `motif_param_evolve`: Evolves `main[n]` (or a live elite for `n`) in-place by interpolating
     its tilted cluster angles toward the smooth trend across `{f(k-1,s), f(k+1,s), n-1, n+1}`,
     translating the defect cluster by `(+-1, 0)` / `(0, +-1)` lattice steps while counter-shifting
     displaced axis squares, and breathing strip width / seam phase.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial import cKDTree
import torch

from .certify import DEFAULT_BASELINE_CSV
from .sat_gpu import center_layouts
from .targets import load_main_layouts

MOTIF_FAMILY_NAMES: Tuple[str, ...] = (
    "motif_shell_peel",
    "motif_step_surgical",
    "motif_param_evolve",
)


@dataclass
class ClusterMotif:
    indices: np.ndarray
    size: int
    centroid: Tuple[float, float]
    bbox: Tuple[float, float, float, float]  # xmin, xmax, ymin, ymax
    dominant_folded_rad: float
    mean_sin4a: float
    principal_dir: Tuple[float, float]
    length: float
    width: float


@dataclass
class PackingMotif:
    n: int
    k: int
    s: int
    L: float
    frac: float
    p_centered: np.ndarray
    folded_angles: np.ndarray
    axis_mask: np.ndarray
    tilt_mask: np.ndarray
    n_axis: int
    n_tilt: int
    dominant_tilt_rad: float
    clusters: List[ClusterMotif]
    col_lines: List[Tuple[float, int]]  # (x_coord, axis_count)
    row_lines: List[Tuple[float, int]]  # (y_coord, axis_count)
    flank_counts: Tuple[int, int, int, int]  # left, right, bottom, top


def _fold_angle_rad(a: np.ndarray) -> np.ndarray:
    a_mod = np.mod(a, math.pi * 0.5)
    return np.minimum(a_mod, math.pi * 0.5 - a_mod)


def _center_and_measure_np(p: np.ndarray) -> Tuple[np.ndarray, float]:
    q = np.asarray(p, dtype=np.float64).copy()
    a = q[:, 2]
    h = 0.5 * (np.abs(np.cos(a)) + np.abs(np.sin(a)))
    xmin, xmax = float((q[:, 0] - h).min()), float((q[:, 0] + h).max())
    ymin, ymax = float((q[:, 1] - h).min()), float((q[:, 1] + h).max())
    q[:, 0] -= 0.5 * (xmin + xmax)
    q[:, 1] -= 0.5 * (ymin + ymax)
    return q, max(xmax - xmin, ymax - ymin)


def _apply_d4_np(p: np.ndarray, sym: int) -> np.ndarray:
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
        q[:, 2] += math.pi
    elif rot == 3:
        q[:, 0], q[:, 1] = q[:, 1].copy(), -q[:, 0].copy()
        q[:, 2] += 1.5 * math.pi
    return q


def _cluster_grid_lines(coords_1d: np.ndarray, tol: float = 0.22) -> List[Tuple[float, int]]:
    """Group 1D axis-square centers into discrete column/row grid lines `(center, count)`."""
    if coords_1d.size == 0:
        return []
    xs = np.sort(coords_1d)
    lines: List[Tuple[float, int]] = []
    start = 0
    for i in range(1, len(xs) + 1):
        if i == len(xs) or (xs[i] - xs[i - 1]) > tol:
            seg = xs[start:i]
            lines.append((float(seg.mean()), int(len(seg))))
            start = i
    lines.sort(key=lambda t: t[1], reverse=True)
    return lines


def extract_packing_motif(p: np.ndarray) -> PackingMotif:
    """Extract structural motif parameters (tilted clusters, strip axes, grid lines) from `(n, 3)`."""
    q, L = _center_and_measure_np(p)
    n = len(q)
    k = int(math.ceil(math.sqrt(max(1, n))))
    s = n - (k - 1) ** 2
    frac = L - (k - 1)

    folded = _fold_angle_rad(q[:, 2])
    axis_mask = folded < 0.0045
    tilt_mask = ~axis_mask
    n_axis = int(axis_mask.sum())
    n_tilt = int(tilt_mask.sum())

    clusters: List[ClusterMotif] = []
    tilt_indices = np.flatnonzero(tilt_mask)
    if n_tilt > 0:
        tp = q[tilt_indices, :2]
        pairs = cKDTree(tp).query_pairs(1.58)
        parent = list(range(n_tilt))

        def _find(u: int) -> int:
            while parent[u] != u:
                parent[u] = parent[parent[u]]
                u = parent[u]
            return u

        for u, v in pairs:
            ru, rv = _find(u), _find(v)
            if ru != rv:
                parent[ru] = rv

        comp_map: Dict[int, List[int]] = {}
        for loc_i in range(n_tilt):
            comp_map.setdefault(_find(loc_i), []).append(int(tilt_indices[loc_i]))

        for idxs_list in sorted(comp_map.values(), key=len, reverse=True):
            idxs = np.array(idxs_list, dtype=np.int64)
            sub = q[idxs]
            a_sub = sub[:, 2]
            h_sub = 0.5 * (np.abs(np.cos(a_sub)) + np.abs(np.sin(a_sub)))
            cx, cy = float(sub[:, 0].mean()), float(sub[:, 1].mean())
            bx0 = float((sub[:, 0] - h_sub).min())
            bx1 = float((sub[:, 0] + h_sub).max())
            by0 = float((sub[:, 1] - h_sub).min())
            by1 = float((sub[:, 1] + h_sub).max())
            dom_f = float(np.median(folded[idxs]))

            if len(idxs) >= 2:
                pts = sub[:, :2] - np.array([[cx, cy]])
                cov = (pts.T @ pts) / max(1, len(idxs))
                evals, evecs = np.linalg.eigh(cov)
                v_main = evecs[:, 1]
                v_perp = evecs[:, 0]
                proj_main = pts @ v_main
                proj_perp = pts @ v_perp
                length = float(proj_main.max() - proj_main.min() + 1.0)
                width = float(proj_perp.max() - proj_perp.min() + 1.0)
                pdir = (float(v_main[0]), float(v_main[1]))
            else:
                length, width = 1.0, 1.0
                pdir = (1.0, 0.0)

            clusters.append(
                ClusterMotif(
                    indices=idxs,
                    size=len(idxs),
                    centroid=(cx, cy),
                    bbox=(bx0, bx1, by0, by1),
                    dominant_folded_rad=dom_f,
                    mean_sin4a=float(np.mean(np.sin(4.0 * a_sub))),
                    principal_dir=pdir,
                    length=length,
                    width=width,
                )
            )

    dom_tilt = float(np.median(folded[tilt_mask])) if n_tilt > 0 else 0.0
    col_lines = _cluster_grid_lines(q[axis_mask, 0]) if n_axis > 0 else []
    row_lines = _cluster_grid_lines(q[axis_mask, 1]) if n_axis > 0 else []

    if n_tilt > 0:
        tx0 = min(c.bbox[0] for c in clusters)
        tx1 = max(c.bbox[1] for c in clusters)
        ty0 = min(c.bbox[2] for c in clusters)
        ty1 = max(c.bbox[3] for c in clusters)
        ap = q[axis_mask]
        flanks = (
            int(np.sum(ap[:, 0] < tx0 - 0.10)),
            int(np.sum(ap[:, 0] > tx1 + 0.10)),
            int(np.sum(ap[:, 1] < ty0 - 0.10)),
            int(np.sum(ap[:, 1] > ty1 + 0.10)),
        )
    else:
        flanks = (0, 0, 0, 0)

    return PackingMotif(
        n=n,
        k=k,
        s=s,
        L=L,
        frac=frac,
        p_centered=q,
        folded_angles=folded,
        axis_mask=axis_mask,
        tilt_mask=tilt_mask,
        n_axis=n_axis,
        n_tilt=n_tilt,
        dominant_tilt_rad=dom_tilt,
        clusters=clusters,
        col_lines=col_lines,
        row_lines=row_lines,
        flank_counts=flanks,
    )


def rank_trend_anomaly_targets(
    layouts: Dict[int, np.ndarray],
    sides: Dict[int, float],
    max_targets: int = 100,
    min_n: int = 35,
) -> List[Dict[str, Any]]:
    """Rank `n` targets that look structurally weak relative to their cross-`n` & cross-shell trend."""
    records: List[Dict[str, Any]] = []

    for n in sorted(layouts):
        if n < min_n or n > 1000:
            continue
        k = int(math.ceil(math.sqrt(n)))
        if k * k == n:
            continue  # Exact perfect squares L == sqrt(n) are provably optimal
        km = k - 1
        s = n - km * km
        L = float(sides[n])
        frac = L - km
        is_wall = abs(L - k) < 1e-6

        # 1. Iso-offset upper-shell gain: compare f(k, s) against f(k+1..k+6, s)
        n_up1 = k * k + s
        n_up2 = (k + 1) ** 2 + s
        n_dn1 = (k - 2) ** 2 + s if k >= 4 and s < 2 * (k - 1) - 1 else -1

        iso_up_gain = 0.0
        multi_shell_gain = 0.0
        best_up_donor = None
        for m_step in range(1, 7):
            n_up = (km + m_step) ** 2 + s
            if n_up <= 1000 and n_up in sides and n_up < (km + m_step + 1) ** 2:
                f_up = float(sides[n_up]) - (km + m_step)
                gain = frac - f_up
                if m_step <= 2 and gain > iso_up_gain:
                    iso_up_gain = gain
                    best_up_donor = n_up
                if gain > multi_shell_gain:
                    multi_shell_gain = gain
                    if best_up_donor is None:
                        best_up_donor = n_up

        # Flat-plateau cascade bonus on non-wall crystals: if lower shell had essentially identical
        # fractional excess (e.g. stuck on 0.535534 or 0.707107 plateau) while an upper shell broke below it!
        plateau_cascade = 0.0
        if not is_wall and n_dn1 > 0 and n_dn1 in sides and multi_shell_gain > 0.0025:
            f_dn1 = float(sides[n_dn1]) - (km - 1)
            if abs(f_dn1 - frac) < 0.0012:
                plateau_cascade = min(0.035, multi_shell_gain) * 1.10

        # 2. Iso-offset convexity bump: f(k, s) - 0.5*(f(k-1, s) + f(k+1, s))
        iso_conv_bump = 0.0
        if n_dn1 > 0 and n_dn1 in sides and n_up1 <= 1000 and n_up1 in sides:
            f_dn = float(sides[n_dn1]) - (km - 1)
            f_up = float(sides[n_up1]) - k
            iso_conv_bump = max(0.0, frac - 0.5 * (f_dn + f_up))

        # 3. Within-shell second-difference spike & tiny step-up cliff
        in_shell_d2 = 0.0
        if (n - 1) > km * km and (n + 1) < k * k and (n - 1) in sides and (n + 1) in sides:
            in_shell_d2 = max(0.0, L - 0.5 * (float(sides[n - 1]) + float(sides[n + 1])))

        step_up = (float(sides[n + 1]) - L) if ((n + 1) in sides and (n + 1) <= k * k) else 1.0
        # Tiny non-wall step-up means n+1 barely expanded -> compact_k_subset / soft-Konig starts <= L(n)!
        step_cliff_bonus = 0.0
        if not is_wall and 0.0 <= step_up < 0.014:
            step_cliff_bonus = (0.014 - step_up) * (2.6 if step_up < 0.004 else 1.5)

        # Check angle mismatch vs neighbors
        folded = _fold_angle_rad(layouts[n][:, 2])
        n_tilt = int((folded > 0.0045).sum())

        # Exclude deep high-deficit integer walls unless n_up1 already cracked L < k+1!
        if is_wall and iso_up_gain < 0.003:
            continue

        # Combined trend-weakness score: compare strictly against local convex/interpolated trend
        # plus flat-plateau multi-shell donor breakthroughs!
        asymptotic_decay_1step = max(0.0, frac * (1.0 - float(km) / float(k)))
        excess_iso_up = max(0.0, iso_up_gain - asymptotic_decay_1step * 0.85)
        weakness_mm = (
            iso_conv_bump * 1000.0 * 1.60
            + excess_iso_up * 1000.0 * 1.35
            + plateau_cascade * 1000.0 * 1.35
            + in_shell_d2 * 1000.0 * 1.25
            + step_cliff_bonus * 1000.0 * 1.65
        )
        if weakness_mm < 1.5:
            continue

        # Match recommended König & motif operators to the exact structural weakness!
        rec_fams: List[str] = []
        tier = "motif_trend_outlier"
        if plateau_cascade >= 0.003 or iso_conv_bump >= 0.005 or excess_iso_up >= 0.005 or multi_shell_gain >= 0.008:
            rec_fams.append("dual_axis_konig")
            tier = "iso_shell_lag"
        if step_up < 0.018 or in_shell_d2 >= 0.005 or not is_wall:
            rec_fams.append("soft_triple_konig")
            if tier == "motif_trend_outlier" and (step_up < 0.018 or in_shell_d2 >= 0.006):
                tier = "within_shell_spike"
        for f_ocean in ("soft_triple_konig", "dual_axis_konig"):
            if f_ocean not in rec_fams:
                rec_fams.append(f_ocean)
        if iso_conv_bump >= 0.005 or excess_iso_up >= 0.005:
            rec_fams.append("motif_shell_peel")
        if step_up < 0.018 or in_shell_d2 >= 0.006:
            rec_fams.append("motif_step_surgical")
        rec_fams.append("motif_param_evolve")
        for f_default in MOTIF_FAMILY_NAMES:
            if f_default not in rec_fams:
                rec_fams.append(f_default)

        # Smooth monotone log-scaled priority so top outliers don't all tie at a hard clamp!
        priority = 110.0 + 24.0 * math.log1p(weakness_mm)
        if is_wall:
            priority -= 12.0

        records.append({
            "n": n,
            "k": k,
            "s": s,
            "L_main": round(L, 12),
            "frac": round(frac, 6),
            "ntilt": n_tilt,
            "iso_up_gain_mm": round(iso_up_gain * 1000.0, 3),
            "iso_conv_bump_mm": round(iso_conv_bump * 1000.0, 3),
            "in_shell_d2_mm": round(in_shell_d2 * 1000.0, 3),
            "step_up_mm": round(step_up * 1000.0, 3),
            "best_up_donor": best_up_donor,
            "tier": tier,
            "priority": round(priority, 4),
            "families": rec_fams,
        })

    records.sort(key=lambda r: float(r["priority"]), reverse=True)
    return records[:max_targets]


# ---------------------------------------------------------------------------
# Lazy In-Process Cache of `main` Layouts & Neighbor Trend Angles
# ---------------------------------------------------------------------------

_MAIN_CACHE: Dict[str, Any] = {}


def get_cached_main_bank(merged_csv: Path = DEFAULT_BASELINE_CSV) -> Tuple[Dict[int, np.ndarray], Dict[int, float]]:
    key = str(merged_csv)
    if key not in _MAIN_CACHE:
        layouts, sides = load_main_layouts(merged_csv)
        _MAIN_CACHE[key] = (layouts, sides)
    return _MAIN_CACHE[key]


def _collect_donors_for_n(
    n: int,
    parent_layouts: Optional[Sequence[np.ndarray]],
    main_layouts: Optional[Dict[int, np.ndarray]] = None,
) -> Dict[int, List[np.ndarray]]:
    """Index available donor packings by their exact square count `m` (live elites first, then `main`)."""
    by_m: Dict[int, List[np.ndarray]] = {}
    for arr in parent_layouts or ():
        if arr is not None and arr.ndim == 2 and arr.shape[1] == 3 and len(arr) >= 2:
            q, _ = _center_and_measure_np(arr)
            by_m.setdefault(len(q), []).append(q)

    if main_layouts is None and DEFAULT_BASELINE_CSV.exists():
        try:
            main_layouts, _ = get_cached_main_bank(DEFAULT_BASELINE_CSV)
        except Exception:
            main_layouts = None

    if main_layouts:
        k = int(math.ceil(math.sqrt(max(2, n))))
        km = k - 1
        s = n - km * km
        wanted = {
            n,
            n - 2, n - 1, n + 1, n + 2, n + 3,
            k * k + s, k * k + s - 1, k * k + s + 1,
            (k + 1) ** 2 + s,
            (k - 2) ** 2 + s if k >= 4 else -1,
        }
        for m in wanted:
            if 2 <= m <= 1000 and m in main_layouts:
                q, _ = _center_and_measure_np(main_layouts[m])
                by_m.setdefault(m, []).append(q)
    return by_m


def _adjust_exact_count_np(
    p: np.ndarray,
    target_n: int,
    L_box: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Adjust an arbitrary donor-derived array `(m, 3)` to exact `(target_n, 3)` with minimal disturbance."""
    q = np.asarray(p, dtype=np.float64).copy()
    if len(q) == target_n:
        return q

    if len(q) > target_n:
        # Use exact O(N log N) 2D sweep-line segment-tree minimal enclosing subset selector
        # 75% of the time, keeping 25% randomized overlap-weighted pruning for structural diversity.
        if rng.random() < 0.75:
            from .konig_splice import center_box_np, compact_k_subset

            comp = compact_k_subset(q, target_n)
            if comp is not None:
                return center_box_np(comp[0])[0]

        # Prefer dropping squares that collide hardest with neighbors or stick out closest to the box boundary
        a = q[:, 2]
        h = 0.5 * (np.abs(np.cos(a)) + np.abs(np.sin(a)))
        wall_pen = np.maximum(np.abs(q[:, 0]) + h - 0.5 * L_box, np.abs(q[:, 1]) + h - 0.5 * L_box)
        dmat = cKDTree(q[:, :2]).query(q[:, :2], k=min(len(q), 3))[0]
        nn_dist = dmat[:, 1] if dmat.shape[1] > 1 else np.ones(len(q))
        overlap_pen = np.clip(1.02 - nn_dist, 0.0, 2.0)
        # Mild preference for dropping axis flank squares or overlapping seam squares
        folded = _fold_angle_rad(a)
        is_axis = (folded < 0.005).astype(np.float64)
        remove_score = overlap_pen * 4.0 + wall_pen * 2.5 + is_axis * 0.25 + rng.uniform(0.0, 0.20, size=len(q))
        keep_idx = np.argsort(remove_score)[:target_n]
        return q[np.sort(keep_idx)].copy()

    # Need to insert `add = target_n - len(q)` squares into the largest open voids inside [-L_box/2, L_box/2]^2
    add = target_n - len(q)
    half = max(0.6, 0.5 * L_box - 0.52)
    g_side = max(14, int(math.ceil(L_box * 2.2)))
    gx = np.linspace(-half, half, g_side)
    gy = np.linspace(-half, half, g_side)
    xx, yy = np.meshgrid(gx, gy, indexing="ij")
    cands = np.stack([xx.ravel(), yy.ravel()], axis=1)
    cands += rng.normal(0.0, 0.04, size=cands.shape)

    added_rows = []
    cur_xy = q[:, :2].copy()
    # Pick dominant tilt angle (or 0) for void insertions
    folded = _fold_angle_rad(q[:, 2])
    tilted = q[folded > 0.005, 2]
    base_ang = float(np.median(tilted)) if len(tilted) > 0 and rng.random() < 0.5 else 0.0

    for _ in range(add):
        dists = cKDTree(cur_xy).query(cands, k=1)[0]
        # Only place in candidates with maximum clearance; if tight (<0.92), prefer tilted orientation to minimize SAT overlap
        best_i = int(np.argmax(dists))
        pt = cands[best_i]
        ang = base_ang if (dists[best_i] < 0.95 or rng.random() < 0.6) else 0.0
        added_rows.append([float(pt[0]), float(pt[1]), ang])
        cur_xy = np.vstack([cur_xy, pt[None, :]])

    return np.vstack([q, np.array(added_rows, dtype=np.float64)])


# ---------------------------------------------------------------------------
# Operator 1: `motif_shell_peel` — Cross-Shell Iso-Offset L-Peel & Pad
# ---------------------------------------------------------------------------

def _peel_one_shell_step(p_donor: np.ndarray, rng: np.random.Generator) -> Tuple[np.ndarray, str]:
    """Peel 1 column + 1 row from a `k_d` packing and compress the bounding box by ~1.0 in BOTH axes."""
    motif = extract_packing_motif(p_donor)
    q = motif.p_centered.copy()
    L = motif.L

    # Score candidate x-columns and y-rows: prefer dense axis-aligned lines with minimal tilted squares!
    def _pick_strip_coord(axis_idx: int, lines: List[Tuple[float, int]]) -> float:
        cand_coords = [c for c, cnt in lines[:8] if cnt >= max(2, motif.k // 3)]
        if not cand_coords:
            cand_coords = [float(-0.5 * L + 0.5), float(0.5 * L - 0.5)]
        scores = []
        for coord in cand_coords:
            in_band = np.abs(q[:, axis_idx] - coord) < 0.52
            n_ax = int(np.sum(in_band & motif.axis_mask))
            n_tl = int(np.sum(in_band & motif.tilt_mask))
            wall_bonus = 1.8 if abs(abs(coord) - (0.5 * L - 0.5)) < 0.40 else 0.0
            scores.append(n_ax * 1.3 - n_tl * 2.2 + wall_bonus + float(rng.uniform(0.0, 1.4)))
        return cand_coords[int(np.argmax(scores))]

    x_cut = _pick_strip_coord(0, motif.col_lines)
    y_cut = _pick_strip_coord(1, motif.row_lines)
    band_half = float(rng.uniform(0.47, 0.53))

    # Excise ALL squares inside the peeled strip (both axis and any wall-reaching tilted tip)
    # so the entire packing contracts cleanly by ~1.0 unit without leaving a protruding tilted corner!
    in_col = np.abs(q[:, 0] - x_cut) < band_half
    in_row = np.abs(q[:, 1] - y_cut) < band_half
    kept = q[~(in_col | in_row)].copy()

    shift_mag = float(rng.uniform(0.98, 1.01))
    kept[:, 0] = np.where(
        kept[:, 0] > x_cut,
        kept[:, 0] - 0.5 * shift_mag,
        kept[:, 0] + 0.5 * shift_mag,
    )
    kept[:, 1] = np.where(
        kept[:, 1] > y_cut,
        kept[:, 1] - 0.5 * shift_mag,
        kept[:, 1] + 0.5 * shift_mag,
    )
    kept, _ = _center_and_measure_np(kept)
    # Clamp any un-peeled wall-protruding tilted corner square inside the new (L - 1.0) box!
    L_goal = max(2.0, L - 0.995)
    a_k = kept[:, 2]
    h_k = 0.5 * (np.abs(np.cos(a_k)) + np.abs(np.sin(a_k)))
    max_xy = np.maximum(0.05, 0.5 * L_goal - h_k)
    kept[:, 0] = np.clip(kept[:, 0], -max_xy, max_xy)
    kept[:, 1] = np.clip(kept[:, 1], -max_xy, max_xy)
    kept, _ = _center_and_measure_np(kept)
    return kept, f"xc={x_cut:+.1f};yc={y_cut:+.1f}"


def _pad_one_shell_step(p_donor: np.ndarray, rng: np.random.Generator) -> Tuple[np.ndarray, str]:
    """Pad an L-border (+1 row and +1 col of axis-aligned squares) onto a `k_d` packing to step up to `k_d + 1`."""
    q, L = _center_and_measure_np(p_donor)
    sx = 1 if rng.random() < 0.5 else -1
    sy = 1 if rng.random() < 0.5 else -1
    # Shift existing packing by (-0.5*sx, -0.5*sy) inside new box of side L + 1.0
    L_new = L + 1.0
    q[:, 0] -= 0.5 * sx
    q[:, 1] -= 0.5 * sy

    k_new = int(math.floor(L_new + 1e-4))
    m_strip = max(2, k_new)
    # Place column at x = sx*(L_new/2 - 0.5) and row at y = sy*(L_new/2 - 0.5)
    x_wall = sx * (0.5 * L_new - 0.5)
    y_wall = sy * (0.5 * L_new - 0.5)

    ys_col = np.linspace(-0.5 * L_new + 0.5, 0.5 * L_new - 0.5, m_strip)
    col_pts = np.stack([np.full(m_strip, x_wall), ys_col, np.zeros(m_strip)], axis=1)

    xs_row = np.linspace(-0.5 * L_new + 0.5, 0.5 * L_new - 0.5, m_strip)
    # Exclude corner duplicate overlapping x_wall
    keep_r = np.abs(xs_row - x_wall) > 0.55
    row_pts = np.stack([xs_row[keep_r], np.full(int(keep_r.sum()), y_wall), np.zeros(int(keep_r.sum()))], axis=1)

    padded = np.vstack([q, col_pts, row_pts])
    padded, _ = _center_and_measure_np(padded)
    return padded, f"pad=({sx:+d},{sy:+d})"


def gen_motif_shell_peel(
    n: int,
    L_main: float,
    B: int,
    device: torch.device,
    seed: int = 0,
    parent_layouts: Optional[Sequence[np.ndarray]] = None,
) -> Tuple[torch.Tensor, List[str]]:
    """Transfer tight iso-offset motifs across shells (`k+1 -> k`, `k+2 -> k`, `k-1 -> k`)."""
    rng = np.random.default_rng(int(seed) & 0x7FFFFFFF)
    donors_by_m = _collect_donors_for_n(n, parent_layouts)
    k = int(math.ceil(math.sqrt(max(2, n))))
    km = k - 1
    s = n - km * km

    donor_specs: List[Tuple[int, str, np.ndarray]] = []
    for ds in (0, -1, 1):
        s_try = s + ds
        if s_try < 1:
            continue
        m_up1 = k * k + s_try
        if m_up1 < (k + 1) ** 2:
            for arr in donors_by_m.get(m_up1, [])[:3]:
                donor_specs.append((m_up1, "peel1", arr))
        m_up2 = (k + 1) ** 2 + s_try
        if ds == 0 and m_up2 < (k + 2) ** 2:
            for arr in donors_by_m.get(m_up2, [])[:2]:
                donor_specs.append((m_up2, "peel2", arr))
        if k >= 4:
            m_dn1 = (k - 2) ** 2 + s_try
            if m_dn1 < km * km:
                for arr in donors_by_m.get(m_dn1, [])[:2]:
                    donor_specs.append((m_dn1, "pad1", arr))

    # Fallback if small-n or edge shell has no cross-shell donors
    if not donor_specs:
        return gen_motif_step_surgical(n, L_main, B, device, seed=seed, parent_layouts=parent_layouts)

    out = np.empty((B, n, 3), dtype=np.float32)
    genomes: List[str] = []

    for b in range(B):
        m_src, mode, base_arr = donor_specs[int(rng.integers(0, len(donor_specs)))]
        sym = int(rng.integers(0, 8))
        work = _apply_d4_np(base_arr, sym)

        if mode == "peel1":
            work, tag = _peel_one_shell_step(work, rng)
        elif mode == "peel2":
            work, t1 = _peel_one_shell_step(work, rng)
            work, t2 = _peel_one_shell_step(work, rng)
            tag = f"{t1}/{t2}"
        else:
            work, tag = _pad_one_shell_step(work, rng)

        L_est = min(L_main, max(math.sqrt(n) + 0.05, extract_packing_motif(work).L))
        work = _adjust_exact_count_np(work, n, L_est, rng)
        work, _ = _center_and_measure_np(work)

        # Gentle uniform compression + micro-jitter to unlock contact graph for Stage 1/2
        shrink = float(rng.uniform(0.994, 1.000))
        work[:, :2] *= shrink
        j_xy = float(rng.choice([0.002, 0.006, 0.012]))
        j_ang = float(rng.choice([0.002, 0.008, 0.018]))
        work[:, :2] += rng.normal(0.0, j_xy, size=(n, 2))
        work[:, 2] += rng.normal(0.0, j_ang, size=(n,))

        out[b] = work.astype(np.float32)
        genomes.append(f"msp;src={m_src};op={mode};{tag};sym={sym}")

    return center_layouts(torch.from_numpy(out).to(device=device)), genomes


# ---------------------------------------------------------------------------
# Operator 2: `motif_step_surgical` — Within-Shell `n+1 / n+2 / n-1` Surgery
# ---------------------------------------------------------------------------

def gen_motif_step_surgical(
    n: int,
    L_main: float,
    B: int,
    device: torch.device,
    seed: int = 0,
    parent_layouts: Optional[Sequence[np.ndarray]] = None,
) -> Tuple[torch.Tensor, List[str]]:
    """Surgically excise 1-2 squares from `n+1`/`n+2` packings (or insert 1 into `n-1`) and pull inward."""
    rng = np.random.default_rng(int(seed) & 0x7FFFFFFF)
    donors_by_m = _collect_donors_for_n(n, parent_layouts)

    candidates_src: List[Tuple[int, np.ndarray]] = []
    for m in (n + 1, n + 2, n - 1, n + 3, n):
        for arr in donors_by_m.get(m, [])[:4]:
            candidates_src.append((m, arr))

    if not candidates_src:
        # Last-resort unit grid fallback if no baseline.csv and no parents were passed
        k = int(math.ceil(math.sqrt(n)))
        grid = np.array([[(i % k) - 0.5 * (k - 1), (i // k) - 0.5 * (k - 1), 0.0] for i in range(n)], dtype=np.float64)
        candidates_src.append((n, grid))

    out = np.empty((B, n, 3), dtype=np.float32)
    genomes: List[str] = []

    for b in range(B):
        m_src, base_arr = candidates_src[int(rng.integers(0, len(candidates_src)))]
        sym = int(rng.integers(0, 8))
        work = _apply_d4_np(base_arr, sym)
        motif = extract_packing_motif(work)
        q = motif.p_centered.copy()

        if m_src > n:
            drop_k = m_src - n
            strat = int(rng.integers(0, 4))
            a = q[:, 2]
            h = 0.5 * (np.abs(np.cos(a)) + np.abs(np.sin(a)))

            if strat == 0:
                # Delete outer boundary / corner square touching the bounding box wall!
                wall_dist = np.maximum(np.abs(q[:, 0]) + h, np.abs(q[:, 1]) + h)
                order = np.argsort(-wall_dist - rng.uniform(0.0, 0.25, len(q)))
            elif strat == 1 and motif.n_tilt > 0:
                # Delete interface/seam square right where axis grid meets tilted cluster!
                tp = q[motif.tilt_mask, :2]
                d_to_tilt = cKDTree(tp).query(q[:, :2], k=1)[0]
                seam_score = np.where(motif.axis_mask, -d_to_tilt, -np.abs(d_to_tilt - 1.05) - 0.3)
                order = np.argsort(-seam_score - rng.uniform(0.0, 0.3, len(q)))
            elif strat == 2:
                # Delete loosest rattler (largest nearest-neighbor gap)
                d2 = cKDTree(q[:, :2]).query(q[:, :2], k=min(len(q), 5))[0]
                slack = d2[:, 1:].mean(axis=1) if d2.shape[1] > 1 else np.zeros(len(q))
                order = np.argsort(-slack - rng.uniform(0.0, 0.15, len(q)))
            else:
                # Uniformly random square deletion across entire layout
                order = rng.permutation(len(q))

            del_idx = order[:drop_k]
            holes = q[del_idx, :2].copy()
            keep_mask = np.ones(len(q), dtype=bool)
            keep_mask[del_idx] = False
            kept = q[keep_mask].copy()

            # Pull nearby squares gently toward each deleted hole so Stage 1 collapses the vacancy!
            pull_strength = float(rng.uniform(0.12, 0.42))
            pull_sigma = float(rng.uniform(1.6, 3.8))
            for hx, hy in holes:
                dx = hx - kept[:, 0]
                dy = hy - kept[:, 1]
                r2 = dx * dx + dy * dy
                w = pull_strength * np.exp(-r2 / (2.0 * pull_sigma * pull_sigma))
                kept[:, 0] += w * dx
                kept[:, 1] += w * dy

            work = kept
            op_tag = f"del{drop_k}_s{strat}"
        elif m_src < n:
            # Insert into largest void or split a seam square into two tighter tilted squares
            work = _adjust_exact_count_np(q, n, min(L_main, motif.L + 0.04), rng)
            op_tag = f"ins{n - m_src}"
        else:
            op_tag = "repolish"

        work = _adjust_exact_count_np(work, n, L_main, rng)
        work, _ = _center_and_measure_np(work)
        work[:, :2] *= float(rng.uniform(0.995, 1.000))
        j_xy = float(rng.choice([0.0015, 0.005, 0.011]))
        j_ang = float(rng.choice([0.002, 0.007, 0.016]))
        work[:, :2] += rng.normal(0.0, j_xy, size=(n, 2))
        work[:, 2] += rng.normal(0.0, j_ang, size=(n,))

        out[b] = work.astype(np.float32)
        genomes.append(f"mss;src={m_src};{op_tag};sym={sym}")

    return center_layouts(torch.from_numpy(out).to(device=device)), genomes


# ---------------------------------------------------------------------------
# Operator 3: `motif_param_evolve` — In-Place Motif Angle/Defect/Strip Evolution
# ---------------------------------------------------------------------------

def gen_motif_param_evolve(
    n: int,
    L_main: float,
    B: int,
    device: torch.device,
    seed: int = 0,
    parent_layouts: Optional[Sequence[np.ndarray]] = None,
) -> Tuple[torch.Tensor, List[str]]:
    """Evolve `main[n]` / elite motif parameters: trend-angle retargeting, defect translation, seam breathing."""
    rng = np.random.default_rng(int(seed) & 0x7FFFFFFF)
    donors_by_m = _collect_donors_for_n(n, parent_layouts)
    k = int(math.ceil(math.sqrt(max(2, n))))
    km = k - 1
    s = n - km * km

    exact_bases = donors_by_m.get(n, [])
    if not exact_bases:
        return gen_motif_step_surgical(n, L_main, B, device, seed=seed, parent_layouts=parent_layouts)

    # Harvest neighbor trend tilt angles from {n-1, n+1, iso-s k-1, iso-s k+1}
    trend_angles: List[float] = []
    for m_ref in (k * k + s, (k - 2) ** 2 + s if k >= 4 else -1, n - 1, n + 1, n - 2, n + 2):
        for arr_ref in donors_by_m.get(m_ref, [])[:2]:
            mf_ref = extract_packing_motif(arr_ref)
            if mf_ref.n_tilt > 0 and mf_ref.dominant_tilt_rad > 0.01:
                trend_angles.append(mf_ref.dominant_tilt_rad)
            for cl in mf_ref.clusters[:2]:
                if cl.dominant_folded_rad > 0.01:
                    trend_angles.append(cl.dominant_folded_rad)
    if not trend_angles:
        trend_angles = [math.atan(0.5), math.atan(2.0 / 3.0), math.pi / 4.0, math.atan(1.0 / 3.0)]

    base_motifs = [extract_packing_motif(arr) for arr in exact_bases[:6]]
    out = np.empty((B, n, 3), dtype=np.float32)
    genomes: List[str] = []

    for b in range(B):
        mf = base_motifs[int(rng.integers(0, len(base_motifs)))]
        sym = int(rng.integers(0, 8))
        q = _apply_d4_np(mf.p_centered, sym)
        mf_rot = extract_packing_motif(q)
        q = mf_rot.p_centered.copy()

        mode = int(rng.integers(0, 4))
        tag = f"m{mode}"

        if mf_rot.n_tilt == 0:
            # Pure axis-aligned wall packing: nucleate a localized tilted defect pocket borrowed from neighbor trend!
            target_ang = float(rng.choice(trend_angles))
            pocket_r = float(rng.uniform(1.8, min(4.8, 0.42 * mf_rot.L)))
            px = float(rng.uniform(-0.32 * mf_rot.L, 0.32 * mf_rot.L))
            py = float(rng.uniform(-0.32 * mf_rot.L, 0.32 * mf_rot.L))
            in_p = np.hypot(q[:, 0] - px, q[:, 1] - py) <= pocket_r
            c_rot, s_rot = math.cos(target_ang * 0.25), math.sin(target_ang * 0.25)
            dx = q[in_p, 0] - px
            dy = q[in_p, 1] - py
            q[in_p, 0] = px + 0.97 * (dx * c_rot - dy * s_rot)
            q[in_p, 1] = py + 0.97 * (dx * s_rot + dy * c_rot)
            q[in_p, 2] = target_ang
            tag = f"nuc;a={math.degrees(target_ang):.1f};k={int(in_p.sum())}"

        elif mode == 0:
            # Mode 0: Evolve cluster tilt angle toward neighbor trend angle + affine shear compensation
            cl = mf_rot.clusters[int(rng.integers(0, len(mf_rot.clusters)))]
            tgt_fold = float(rng.choice(trend_angles))
            blend = float(rng.uniform(0.35, 1.05))
            d_fold = blend * (tgt_fold - cl.dominant_folded_rad) + float(rng.normal(0.0, 0.025))

            idxs = cl.indices
            # Preserve each square's local tilt sign within mod pi/2 while shifting its folded magnitude!
            a_cur = q[idxs, 2]
            a_mod = np.mod(a_cur, 0.5 * math.pi)
            sign = np.where(a_mod <= 0.25 * math.pi, 1.0, -1.0)
            q[idxs, 2] = a_cur + sign * d_fold

            # Rigid/anisotropic breathing of cluster centers around its centroid
            cx, cy = cl.centroid
            scale_u = float(rng.uniform(0.975, 1.015))
            scale_v = float(rng.uniform(0.975, 1.015))
            ux, uy = cl.principal_dir
            vx, vy = -uy, ux
            rel_x = q[idxs, 0] - cx
            rel_y = q[idxs, 1] - cy
            pu = (rel_x * ux + rel_y * uy) * scale_u
            pv = (rel_x * vx + rel_y * vy) * scale_v
            q[idxs, 0] = cx + pu * ux + pv * vx
            q[idxs, 1] = cy + pu * uy + pv * vy
            tag = f"ang;df={math.degrees(d_fold):+.1f}"

        elif mode == 1:
            # Mode 1: Defect-cluster lattice translation (+-1 or +-2 grid steps) with counter-shifted axis squares!
            cl = mf_rot.clusters[0]
            step_x = int(rng.choice([-2, -1, 0, 1, 2]))
            step_y = int(rng.choice([-2, -1, 0, 1, 2]))
            if step_x == 0 and step_y == 0:
                step_x = 1
            bx0, bx1, by0, by1 = cl.bbox
            half_L = 0.5 * mf_rot.L
            # Clamp translation so cluster stays inside box
            dx_move = float(np.clip(step_x, -half_L - bx0 + 0.05, half_L - bx1 - 0.05))
            dy_move = float(np.clip(step_y, -half_L - by0 + 0.05, half_L - by1 - 0.05))

            # Any axis squares sitting in the destination swept zone get counter-translated to the vacated side!
            nbx0, nbx1 = bx0 + dx_move, bx1 + dx_move
            nby0, nby1 = by0 + dy_move, by1 + dy_move
            swept_axis = (
                mf_rot.axis_mask
                & (q[:, 0] >= nbx0 - 0.35) & (q[:, 0] <= nbx1 + 0.35)
                & (q[:, 1] >= nby0 - 0.35) & (q[:, 1] <= nby1 + 0.35)
            )
            W_cl = max(1.0, bx1 - bx0)
            H_cl = max(1.0, by1 - by0)
            if abs(dx_move) > 0.2:
                q[swept_axis, 0] -= math.copysign(W_cl, dx_move)
            if abs(dy_move) > 0.2:
                q[swept_axis, 1] -= math.copysign(H_cl, dy_move)
            q[cl.indices, 0] += dx_move
            q[cl.indices, 1] += dy_move
            tag = f"shift=({dx_move:+.1f},{dy_move:+.1f})"

        elif mode == 2:
            # Mode 2: Seam-interface swap — convert 1-4 boundary axis squares into tilted motif squares (or vice versa)
            cl = mf_rot.clusters[0]
            tp = q[cl.indices, :2]
            if mf_rot.n_axis >= 2:
                ax_idx = np.flatnonzero(mf_rot.axis_mask)
                d_ax = cKDTree(tp).query(q[ax_idx, :2], k=1)[0]
                near_seam = ax_idx[np.argsort(d_ax)[: min(len(ax_idx), int(rng.integers(1, 5)))]]
                if rng.random() < 0.65:
                    # Absorb seam axis squares into tilted motif angle
                    q[near_seam, 2] = float(np.median(q[cl.indices, 2])) + rng.normal(0.0, 0.04, len(near_seam))
                    tag = f"grow_tilt={len(near_seam)}"
                else:
                    # Crystallize outer tilted squares back to axis-aligned grid
                    cx, cy = cl.centroid
                    r_cl = np.hypot(q[cl.indices, 0] - cx, q[cl.indices, 1] - cy)
                    outer_tl = cl.indices[np.argsort(-r_cl)[: min(len(cl.indices), int(rng.integers(1, 4)))]]
                    q[outer_tl, 2] = 0.0
                    tag = f"shrink_tilt={len(outer_tl)}"

        else:
            # Mode 3: Longitudinal phase slip + alternating corrugation wave along principal strip axis
            cl = mf_rot.clusters[0]
            idxs = cl.indices
            ux, uy = cl.principal_dir
            vx, vy = -uy, ux
            cx, cy = cl.centroid
            rel_x = q[idxs, 0] - cx
            rel_y = q[idxs, 1] - cy
            pv = rel_x * vx + rel_y * vy
            row_id = np.round(pv)
            parity = (row_id.astype(np.int64) & 1) * 2.0 - 1.0
            slip = float(rng.uniform(-0.14, 0.14))
            corrug = float(rng.uniform(-0.045, 0.045))
            q[idxs, 0] += parity * slip * ux
            q[idxs, 1] += parity * slip * uy
            q[idxs, 2] += parity * corrug
            tag = f"slip={slip:+.2f};c={corrug:+.2f}"

        q, _ = _center_and_measure_np(q)
        q[:, :2] *= float(rng.uniform(0.996, 1.000))
        j_xy = float(rng.choice([0.001, 0.0035, 0.008]))
        j_ang = float(rng.choice([0.001, 0.004, 0.010]))
        q[:, :2] += rng.normal(0.0, j_xy, size=(n, 2))
        q[:, 2] += rng.normal(0.0, j_ang, size=(n,))

        out[b] = q.astype(np.float32)
        genomes.append(f"mpe;{tag};sym={sym}")

    return center_layouts(torch.from_numpy(out).to(device=device)), genomes
