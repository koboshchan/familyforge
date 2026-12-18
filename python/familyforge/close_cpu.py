"""CPU exact closer for FamilyForge v3 (4-corner analytical SQP/LP + Birgin PHR-ALM)."""
from __future__ import annotations

import math
import os
import time
import warnings
from typing import Dict, Optional, Tuple

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
from scipy.optimize import OptimizeWarning, linprog, minimize
import scipy.sparse as sp
from scipy.spatial import cKDTree

warnings.filterwarnings("ignore", category=OptimizeWarning)

_UNIT_CORNERS = np.array(
    [[0.5, 0.5], [-0.5, 0.5], [-0.5, -0.5], [0.5, -0.5]], dtype=np.float64
)


def half_extent(theta: np.ndarray) -> np.ndarray:
    return 0.5 * (np.abs(np.cos(theta)) + np.abs(np.sin(theta)))


def extent(p: np.ndarray) -> float:
    h = half_extent(p[:, 2])
    span_x = float((p[:, 0] + h).max() - (p[:, 0] - h).min())
    span_y = float((p[:, 1] + h).max() - (p[:, 1] - h).min())
    return max(span_x, span_y)


def center_np(p: np.ndarray) -> np.ndarray:
    q = np.array(p, dtype=np.float64, copy=True)
    h = half_extent(q[:, 2])
    cx = 0.5 * float((q[:, 0] + h).max() + (q[:, 0] - h).min())
    cy = 0.5 * float((q[:, 1] + h).max() + (q[:, 1] - h).min())
    q[:, 0] -= cx
    q[:, 1] -= cy
    return q


def sat_max_overlap(p: np.ndarray) -> float:
    """Signed maximum pairwise SAT penetration (`< 0` means strictly separated)."""
    if len(p) < 2:
        return -1.0
    pairs = cKDTree(p[:, :2]).query_pairs(1.415, output_type="ndarray")
    if len(pairs) == 0:
        return -1.0
    i, j = pairs[:, 0], pairs[:, 1]
    c, s = np.cos(p[:, 2]), np.sin(p[:, 2])
    dx = p[j, 0] - p[i, 0]
    dy = p[j, 1] - p[i, 1]
    co = c[i] * c[j] + s[i] * s[j]
    so = s[i] * c[j] - c[i] * s[j]
    r = 0.5 * (1.0 + np.abs(co) + np.abs(so))
    sep = np.maximum(
        np.maximum(np.abs(dx * c[i] + dy * s[i]), np.abs(dy * c[i] - dx * s[i])),
        np.maximum(np.abs(dx * c[j] + dy * s[j]), np.abs(dy * c[j] - dx * s[j])),
    )
    return float((r - sep).max())


def inflated(q: np.ndarray, safety: float = 1e-12) -> Tuple[float, float, np.ndarray]:
    """Uniformly inflate centers around `(0, 0)` to clear any negative SAT gap."""
    t = center_np(q)
    ov = sat_max_overlap(t)
    min_gap = -ov if ov > -0.9 else 0.0
    if min_gap < safety:
        denom = max(1e-6, 1.0 + min_gap)
        t[:, :2] *= (1.0 + safety) / denom
    return extent(t), min_gap, t


def _rotated_corners(theta: np.ndarray) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    return np.stack([
        c[:, None] * _UNIT_CORNERS[None, :, 0] - s[:, None] * _UNIT_CORNERS[None, :, 1],
        s[:, None] * _UNIT_CORNERS[None, :, 0] + c[:, None] * _UNIT_CORNERS[None, :, 1],
    ], axis=-1)


def _assemble_4corner_constraints(
    p: np.ndarray,
    ox: float,
    oy: float,
    side: float,
    gap_cut: float,
) -> Tuple[np.ndarray, sp.csr_matrix, np.ndarray]:
    """Assemble active 4-corner pair & wall gaps `g(z)` and sparse Jacobian `J(z)`."""
    n = len(p)
    nvars = 3 * n + 3
    OX, OY, DF = 3 * n, 3 * n + 1, 3 * n + 2
    th = p[:, 2]
    ct, st = np.cos(th), np.sin(th)
    rk = _rotated_corners(th)

    g_parts, rr_parts, cc_parts, vv_parts, grp_parts = [], [], [], [], []
    row_base = 0
    grp_base = 0

    pairs = cKDTree(p[:, :2]).query_pairs(1.56, output_type="ndarray")
    if len(pairs):
        ii, jj = pairs[:, 0], pairs[:, 1]
        axes_i = np.stack([np.stack([ct[ii], st[ii]], -1), np.stack([-st[ii], ct[ii]], -1)], 1)
        axes_j = np.stack([np.stack([ct[jj], st[jj]], -1), np.stack([-st[jj], ct[jj]], -1)], 1)
        opts = np.concatenate([axes_i, axes_j], axis=1)
        diff = p[jj, :2] - p[ii, :2]
        proj = np.einsum("mka,ma->mk", opts, diff)
        pick = np.argmax(np.abs(proj), axis=1)
        ar = np.arange(len(pairs))
        i_own = pick < 2
        w = np.where(i_own, ii, jj)
        o = np.where(i_own, jj, ii)
        ax = np.where(i_own, pick, pick - 2)
        pval = proj[ar, pick]
        sgn = np.where(i_own, np.where(pval >= 0.0, 1.0, -1.0), np.where(pval >= 0.0, -1.0, 1.0))
        nx = sgn * np.where(ax == 0, ct[w], -st[w])
        ny = sgn * np.where(ax == 0, st[w], ct[w])

        dk = (p[o, None, :2] + rk[o]) - p[w, None, :2]
        g_all = nx[:, None] * dk[:, :, 0] + ny[:, None] * dk[:, :, 1] - 0.5
        m_idx, k_idx = np.nonzero(g_all < gap_cut)
        if len(m_idx):
            wm, om, km = w[m_idx], o[m_idx], k_idx
            nxm, nym = nx[m_idx], ny[m_idx]
            rk_m = rk[om, km]
            dxm = p[om, 0] + rk_m[:, 0] - p[wm, 0]
            dym = p[om, 1] + rk_m[:, 1] - p[wm, 1]
            dth_w = (-nym) * dxm + nxm * dym
            dth_o = nxm * (-rk_m[:, 1]) + nym * rk_m[:, 0]

            rows = row_base + np.arange(len(m_idx), dtype=np.int32)
            g_parts.append(g_all[m_idx, km])
            grp_parts.append(m_idx.astype(np.int32))
            rr_parts.append(np.repeat(rows, 6))
            cc_parts.append(np.column_stack([3 * wm, 3 * wm + 1, 3 * wm + 2, 3 * om, 3 * om + 1, 3 * om + 2]).ravel())
            vv_parts.append(np.column_stack([-nxm, -nym, dth_w, nxm, nym, dth_o]).ravel())
            row_base += len(m_idx)
            grp_base = len(pairs)

    corners = p[:, None, :2] + rk
    for wt, gw in (
        (0, corners[:, :, 0] - ox),
        (1, (ox + side) - corners[:, :, 0]),
        (2, corners[:, :, 1] - oy),
        (3, (oy + side) - corners[:, :, 1]),
    ):
        mi, mk = np.nonzero(gw < gap_cut)
        if len(mi) == 0:
            continue
        rows = row_base + np.arange(len(mi), dtype=np.int32)
        rkw = rk[mi, mk]
        g_parts.append(gw[mi, mk])
        grp_parts.append(grp_base + wt * n + mi.astype(np.int32))
        if wt == 0:
            rr_parts.append(np.repeat(rows, 3))
            cc_parts.append(np.column_stack([3 * mi, 3 * mi + 2, np.full(len(mi), OX)]).ravel())
            vv_parts.append(np.column_stack([np.ones(len(mi)), -rkw[:, 1], -np.ones(len(mi))]).ravel())
        elif wt == 1:
            rr_parts.append(np.repeat(rows, 4))
            cc_parts.append(np.column_stack([3 * mi, 3 * mi + 2, np.full(len(mi), OX), np.full(len(mi), DF)]).ravel())
            vv_parts.append(np.column_stack([-np.ones(len(mi)), rkw[:, 1], np.ones(len(mi)), np.ones(len(mi))]).ravel())
        elif wt == 2:
            rr_parts.append(np.repeat(rows, 3))
            cc_parts.append(np.column_stack([3 * mi + 1, 3 * mi + 2, np.full(len(mi), OY)]).ravel())
            vv_parts.append(np.column_stack([np.ones(len(mi)), rkw[:, 0], -np.ones(len(mi))]).ravel())
        else:
            rr_parts.append(np.repeat(rows, 4))
            cc_parts.append(np.column_stack([3 * mi + 1, 3 * mi + 2, np.full(len(mi), OY), np.full(len(mi), DF)]).ravel())
            vv_parts.append(np.column_stack([-np.ones(len(mi)), -rkw[:, 0], np.ones(len(mi)), np.ones(len(mi))]).ravel())
        row_base += len(mi)

    if row_base == 0:
        return np.empty(0), sp.csr_matrix((0, nvars)), np.empty(0, dtype=np.int32)

    g = np.concatenate(g_parts)
    J = sp.coo_matrix(
        (np.concatenate(vv_parts), (np.concatenate(rr_parts), np.concatenate(cc_parts))),
        shape=(row_base, nvars),
    ).tocsr()
    return g, J, np.concatenate(grp_parts)


def phr_alm_prepolish(
    p_in: np.ndarray,
    L_ref: float,
    outer_iters: int = 8,
    inner_iters: int = 105,
    eps: float = 1e-8,
) -> Optional[np.ndarray]:
    """Birgin-Martínez-Raydan PHR Augmented Lagrangian with L-BFGS-B inner steps."""
    q = center_np(p_in)
    n = len(q)
    if n <= 1:
        return None
    z = np.append(q.ravel(), min(extent(q), float(L_ref)))
    lam_wx = np.zeros(n, dtype=np.float64)
    lam_wy = np.zeros(n, dtype=np.float64)
    pair_lam: Dict[Tuple[int, int], float] = {}
    rho = 400.0
    best_L, _, best_q = inflated(q)

    for _ in range(outer_iters):
        p_cur = z[:-1].reshape(n, 3)
        pairs = cKDTree(p_cur[:, :2]).query_pairs(1.48, output_type="ndarray")
        if len(pairs):
            ii, jj = pairs[:, 0], pairs[:, 1]
            lam_p = np.array([pair_lam.get((int(a), int(b)), 0.0) for a, b in pairs], dtype=np.float64)
        else:
            ii = jj = np.empty(0, dtype=np.int64)
            lam_p = np.empty(0, dtype=np.float64)
        inv_rho = 1.0 / rho

        def fg(zv: np.ndarray):
            Lv = float(zv[-1])
            pv = zv[:-1].reshape(n, 3)
            x, y, a = pv[:, 0], pv[:, 1], pv[:, 2]
            C, S = np.cos(a), np.sin(a)
            ac, as_ = np.abs(C), np.abs(S)
            vx = np.abs(x) + 0.5 * (ac + as_ - Lv)
            vy = np.abs(y) + 0.5 * (ac + as_ - Lv)
            sx = np.maximum(0.0, lam_wx + rho * vx)
            sy = np.maximum(0.0, lam_wy + rho * vy)
            val = Lv + 0.5 * inv_rho * float(np.sum(sx * sx - lam_wx * lam_wx + sy * sy - lam_wy * lam_wy))
            gx = np.sign(x) * sx
            gy = np.sign(y) * sy
            ga = -0.5 * (sx + sy) * ((C / np.maximum(eps, ac)) * S - (S / np.maximum(eps, as_)) * C)
            gL = 1.0 - 0.5 * float(np.sum(sx + sy))

            if len(ii):
                dx, dy = x[ii] - x[jj], y[ii] - y[jj]
                ci, si, cj, sj = C[ii], S[ii], C[jj], S[jj]
                co, so = ci * cj + si * sj, si * cj - ci * sj
                aco, aso = np.abs(co), np.abs(so)
                r = 0.5 * (1.0 + aco + aso)
                u, v = dx * ci + dy * si, dy * ci - dx * si
                w, zz = dx * cj + dy * sj, dy * cj - dx * sj
                au, av, aw, az = np.abs(u), np.abs(v), np.abs(w), np.abs(zz)
                m = np.maximum(np.maximum(au, av), np.maximum(aw, az))
                sp_v = np.maximum(0.0, lam_p + rho * (r - m))
                val += 0.5 * inv_rho * float(np.sum(sp_v * sp_v - lam_p * lam_p))
                act = sp_v > 0.0
                if np.any(act):
                    mi, mj, sp_m = ii[act], jj[act], sp_v[act]
                    is_u = au[act] >= m[act]
                    is_v = (~is_u) & (av[act] >= m[act])
                    is_w = (~is_u) & (~is_v) & (aw[act] >= m[act])
                    nx = np.where(is_u, ci[act] * np.sign(u[act]), np.where(is_v, -si[act] * np.sign(v[act]), np.where(is_w, cj[act] * np.sign(w[act]), -sj[act] * np.sign(zz[act]))))
                    ny = np.where(is_u, si[act] * np.sign(u[act]), np.where(is_v, ci[act] * np.sign(v[act]), np.where(is_w, sj[act] * np.sign(w[act]), cj[act] * np.sign(zz[act]))))
                    own = np.where(is_u | is_v, mi, mj)
                    trq = 0.5 * ((so[act] / np.maximum(eps, aso[act])) * co[act] - (co[act] / np.maximum(eps, aco[act])) * so[act]) * sp_m
                    np.add.at(gx, mi, -nx * sp_m); np.add.at(gy, mi, -ny * sp_m); np.add.at(ga, mi, trq)
                    np.add.at(gx, mj, nx * sp_m);  np.add.at(gy, mj, ny * sp_m);  np.add.at(ga, mj, -trq)
                    np.add.at(ga, own, -(dy[act] * nx - dx[act] * ny) * sp_m)

            grad = np.empty_like(zv)
            grad[:-1] = np.column_stack([gx, gy, ga]).ravel()
            grad[-1] = gL
            return val, grad

        res = minimize(fg, z, jac=True, method="L-BFGS-B", options={"maxiter": inner_iters, "gtol": 1e-10})
        z = res.x
        pv = z[:-1].reshape(n, 3)
        if not np.isfinite(pv).all():
            break
        Lv = float(z[-1])
        h = half_extent(pv[:, 2]) - 0.5 * Lv
        vx, vy = np.abs(pv[:, 0]) + h, np.abs(pv[:, 1]) + h
        lam_wx = np.clip(lam_wx + rho * vx, 0.0, 1e6)
        lam_wy = np.clip(lam_wy + rho * vy, 0.0, 1e6)
        max_v = float(max(0.0, vx.max(), vy.max()))
        next_plam: Dict[Tuple[int, int], float] = {}
        if len(ii):
            C, S = np.cos(pv[:, 2]), np.sin(pv[:, 2])
            dx, dy = pv[ii, 0] - pv[jj, 0], pv[ii, 1] - pv[jj, 1]
            co = C[ii] * C[jj] + S[ii] * S[jj]
            so = S[ii] * C[jj] - C[ii] * S[jj]
            r = 0.5 * (1.0 + np.abs(co) + np.abs(so))
            m = np.maximum(
                np.maximum(np.abs(dx * C[ii] + dy * S[ii]), np.abs(dy * C[ii] - dx * S[ii])),
                np.maximum(np.abs(dx * C[jj] + dy * S[jj]), np.abs(dy * C[jj] - dx * S[jj])),
            )
            ov = r - m
            max_v = max(max_v, float(ov.max()))
            upd = np.clip(lam_p + rho * ov, 0.0, 1e6)
            for idx_k in np.flatnonzero(upd > 1e-10):
                next_plam[(int(ii[idx_k]), int(jj[idx_k]))] = float(upd[idx_k])
        pair_lam = next_plam
        e_c, _, q_c = inflated(pv)
        if e_c < best_L:
            best_L, best_q = e_c, q_c
        if max_v < 1e-10:
            break
        rho = min(5e6, rho * 3.2)
    return best_q


def contact_lp_step(p: np.ndarray, trust: float, time_limit: float = 2.0) -> Optional[np.ndarray]:
    """Trust-region 4-corner linearized LP step via HiGHS."""
    q = center_np(p)
    n = len(q)
    h = half_extent(q[:, 2])
    ox = float((q[:, 0] - h).min())
    oy = float((q[:, 1] - h).min())
    side = extent(q)
    cut = min(0.06, max(0.01, 3.0 * trust))
    g, J, _ = _assemble_4corner_constraints(q, ox, oy, side, gap_cut=cut)
    if len(g) == 0:
        return None
    nvars = 3 * n + 3
    cost = np.zeros(nvars, dtype=np.float64)
    cost[-1] = 1.0
    bounds = [(-trust, trust), (-trust, trust), (-trust / 3.0, trust / 3.0)] * n + [
        (-trust, trust), (-trust, trust), (-0.1, 0.1)
    ]
    sol = linprog(
        cost, A_ub=-J, b_ub=g - 1e-11, bounds=bounds, method="highs-ipm",
        options={"primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9, "run_crossover": "off", "time_limit": time_limit},
    )
    if not sol.success or sol.x is None:
        return None
    return q + sol.x[: 3 * n].reshape(n, 3)


def hybrid_close_candidate(
    p_init: np.ndarray,
    L_main: float,
    trust_init: float = 0.020,
    max_lp_iters: int = 20,
    alm_outer: int = 8,
    alm_inner: int = 105,
    time_budget_sec: float = 32.0,
) -> Dict[str, object]:
    """Close a candidate layout via PHR-ALM + Sequential 4-Corner Trust-Region LP."""
    t0 = time.perf_counter()
    deadline = t0 + time_budget_sec
    p = center_np(p_init)
    best_L, best_gap, best_p = inflated(p)

    if alm_outer > 0 and time.perf_counter() < deadline:
        q_alm = phr_alm_prepolish(p, min(L_main, best_L), outer_iters=alm_outer, inner_iters=alm_inner)
        if q_alm is not None:
            e_a, g_a, t_a = inflated(q_alm)
            if e_a < best_L:
                best_L, best_gap, best_p = e_a, g_a, t_a
            if e_a < extent(p) - 1e-8:
                p = center_np(q_alm)

    trust = float(trust_init)
    last_L = extent(p)
    for _ in range(max_lp_iters):
        rem = deadline - time.perf_counter()
        if rem <= 0.05 or trust < 1e-6:
            break
        q_next = contact_lp_step(p, trust, time_limit=min(2.0, rem))
        if q_next is None:
            trust *= 0.4
            continue
        dp = q_next - p
        accepted = False
        for alpha in (1.0, 0.5, 0.25, 0.1):
            qt = p + alpha * dp
            et, gt, tt = inflated(qt)
            if et < best_L:
                best_L, best_gap, best_p = et, gt, tt
            if et < last_L - 1e-9:
                p = center_np(tt)
                last_L = et
                trust = min(0.025, trust * (1.2 if alpha >= 0.9 else 0.7))
                accepted = True
                break
        if not accepted:
            trust *= 0.35

    return {
        "p_best": center_np(best_p),
        "L_best": float(best_L),
        "min_gap": float(best_gap),
        "beats_raw": bool(best_L < L_main - 1e-10),
        "delta_L": float(L_main - best_L),
        "elapsed_sec": time.perf_counter() - t0,
    }
