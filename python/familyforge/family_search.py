"""CPU structural family search, 2-elite seam crossover/donor splicing, and fast basin pre-screening.

Designed for desktop multi-core CPUs (e.g. Ryzen 9 9950X) and Apple Silicon Macs:
  - Generates diverse structural candidates from the 5 literature families AND a novel
    `cross_elite_graft` operator that splices pairs of live shared elites (exact-`n` and
    neighbor `n +- 1..2`) across oblique half-plane & L-quadrant seams.
  - Runs a lightweight 24-step pre-screen relaxation to untangle seam overlaps and score basins.
  - Deduplicates against both batch peers and the live server `closed_basins` mirror so GPUs
    only spend Stage-1/2 FLOPs on genuinely novel structural basins.
"""
from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch

from .close_cpu import hybrid_close_candidate, inflated
from .families_gpu import FAMILY_NAMES, _apply_d4_batch, generate_family_batch
from .konig_splice import (
    KONIG_FAMILY_NAMES,
    search_dual_axis_konig_seeds,
    search_soft_triple_konig_seeds,
)
from .relax_gpu import stage1_mixed_adam
from .sat_gpu import bounding_extent, center_layouts, layout_basin_hash


def _normalize_parent(arr: np.ndarray) -> np.ndarray:
    q = np.asarray(arr, dtype=np.float32).copy()
    if q.ndim != 2 or q.shape[1] != 3 or len(q) == 0:
        raise ValueError(f"Invalid parent shape {q.shape}")
    a = q[:, 2]
    h = 0.5 * (np.abs(np.cos(a)) + np.abs(np.sin(a)))
    cx = 0.5 * ((q[:, 0] + h).max() + (q[:, 0] - h).min())
    cy = 0.5 * ((q[:, 1] + h).max() + (q[:, 1] - h).min())
    q[:, 0] -= cx
    q[:, 1] -= cy
    return q


def gen_cross_elite_graft(
    n: int,
    L_main: float,
    B: int,
    device: torch.device,
    seed: int = 0,
    parent_layouts: Optional[Sequence[np.ndarray]] = None,
) -> Tuple[torch.Tensor, List[str]]:
    """Splice pairs of shared elites (exact-n and neighbor n+-k) across oblique & L-corner seams."""
    parents = [_normalize_parent(p) for p in (parent_layouts or []) if p is not None and len(p) >= max(4, n - 4)]
    if len(parents) < 2:
        # Fallback to mixed_angle_main_graft when fewer than 2 parents are available
        return generate_family_batch(
            "mixed_angle_main_graft", n=n, L_main=L_main, B=B, device=device, seed=seed, parent_layouts=parent_layouts
        )

    rng = np.random.default_rng(int(seed) & 0x7FFFFFFF)
    out = np.empty((B, n, 3), dtype=np.float32)
    genomes: List[str] = []

    # Precompute D4 transforms on numpy arrays
    def apply_d4_np(p: np.ndarray, sym: int) -> np.ndarray:
        q = p.copy()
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

    num_p = len(parents)
    for b in range(B):
        ia = int(rng.integers(0, num_p))
        ib = int((ia + rng.integers(1, num_p)) % num_p)
        sym_a = int(rng.integers(0, 8))
        sym_b = int(rng.integers(0, 8))
        pa = apply_d4_np(parents[ia], sym_a)
        pb = apply_d4_np(parents[ib], sym_b)

        mode = int(rng.integers(0, 3))  # 0: oblique half-plane, 1: strip sandwich, 2: L-corner quadrant
        phi = float(rng.uniform(-math.pi, math.pi))
        cp, sp = math.cos(phi), math.sin(phi)
        frac = float(rng.uniform(0.30, 0.70))
        cut_off = (frac - 0.5) * L_main * 0.85

        proj_a = pa[:, 0] * cp + pa[:, 1] * sp
        proj_b = pb[:, 0] * cp + pb[:, 1] * sp

        if mode == 0:
            keep_a = pa[proj_a <= cut_off + 0.08]
            cand_b = pb[proj_b > cut_off - 0.25]
            dist_b = proj_b[proj_b > cut_off - 0.25] - cut_off
        elif mode == 1:
            hw = float(rng.uniform(0.18, 0.36)) * L_main
            keep_a = pa[np.abs(proj_a) >= hw - 0.05]
            cand_b = pb[np.abs(proj_b) < hw + 0.25]
            dist_b = (hw + 0.25) - np.abs(proj_b[np.abs(proj_b) < hw + 0.25])
        else:
            cx_cut = float(rng.uniform(-0.15, 0.25)) * L_main
            cy_cut = float(rng.uniform(-0.15, 0.25)) * L_main
            mask_a = ~((pa[:, 0] > cx_cut) & (pa[:, 1] > cy_cut))
            keep_a = pa[mask_a]
            mask_b = (pb[:, 0] > cx_cut - 0.30) & (pb[:, 1] > cy_cut - 0.30)
            cand_b = pb[mask_b]
            dist_b = np.minimum(pb[mask_b, 0] - cx_cut, pb[mask_b, 1] - cy_cut)

        if len(keep_a) >= n:
            idx = np.argsort(rng.uniform(0, 0.02, len(keep_a)))[:n]
            merged = keep_a[idx].copy()
        else:
            need = n - len(keep_a)
            if len(cand_b) > 0 and len(keep_a) > 0:
                # Penalize cand_b squares whose centers collide tightly (<0.78) with kept side-A squares
                dx = cand_b[:, None, 0] - keep_a[None, :, 0]
                dy = cand_b[:, None, 1] - keep_a[None, :, 1]
                min_d2 = (dx * dx + dy * dy).min(axis=1)
                clearance_score = np.where(min_d2 >= 0.88, 6.0, min_d2 * 6.0) + np.clip(dist_b, -0.5, 1.5)
            elif len(cand_b) > 0:
                clearance_score = dist_b
            else:
                clearance_score = np.empty((0,), dtype=np.float32)

            if len(cand_b) >= need:
                pick_b = cand_b[np.argsort(-clearance_score)[:need]]
                merged = np.concatenate([keep_a, pick_b], axis=0) if len(keep_a) > 0 else pick_b.copy()
            else:
                base_pts = np.concatenate([keep_a, cand_b], axis=0) if len(cand_b) > 0 else keep_a
                extra_need = n - len(base_pts)
                # Fill any remaining deficit along the seam with tilted hinge squares
                seam_t = np.linspace(-0.42 * L_main, 0.42 * L_main, max(extra_need, 1), dtype=np.float32)[:extra_need]
                seam_xy = np.stack([
                    cut_off * cp - seam_t * sp + rng.normal(0, 0.04, extra_need).astype(np.float32),
                    cut_off * sp + seam_t * cp + rng.normal(0, 0.04, extra_need).astype(np.float32),
                    np.full(extra_need, phi * 0.5, dtype=np.float32),
                ], axis=1)
                merged = np.concatenate([base_pts, seam_xy], axis=0) if len(base_pts) > 0 else seam_xy

        # Tiny seam jitter to break symmetry locks
        merged[:, :2] += rng.normal(0.0, 0.008, size=(n, 2)).astype(np.float32)
        merged[:, 2] += rng.normal(0.0, 0.010, size=(n,)).astype(np.float32)
        out[b] = merged
        genomes.append(f"xeg;m={mode};pa={ia}:{len(parents[ia])};pb={ib}:{len(parents[ib])};f={frac:.2f};phi={phi:.2f}")

    t_out = center_layouts(torch.from_numpy(out).to(device=device))
    gen = torch.Generator(device=device)
    gen.manual_seed((int(seed) ^ 0x5A5A5A) & 0x7FFFFFFF)
    sym = torch.randint(0, 8, (B,), device=device, generator=gen)
    return _apply_d4_batch(t_out, sym), genomes


@torch.no_grad()
def run_cpu_family_search(
    n: int,
    family: str,
    L_main: float,
    best_L: Optional[float] = None,
    seed: int = 1,
    pack_size: int = 64,
    oversample: int = 3,
    prescreen_steps: int = 24,
    parent_layouts: Optional[Sequence[np.ndarray]] = None,
    known_basins: Optional[Set[str]] = None,
) -> Dict[str, Any]:
    """Generate, fast-prescreen, and D4-deduplicate a structural seed pack on CPU."""
    t0 = time.perf_counter()
    device = torch.device("cpu")
    B_raw = max(pack_size * max(1, oversample), pack_size + 16)
    L_ref = min(L_main, best_L) if (best_L is not None and best_L > 0) else L_main

    parents = list(parent_layouts or [])
    seen: Set[str] = set(known_basins or set())
    skipped_known = 0
    direct_pack_list: List[np.ndarray] = []
    direct_genomes: List[str] = []
    direct_ests: List[float] = []
    direct_closed: List[Dict[str, Any]] = []

    # Fast-path for König topology-changing constructors: preserve top shrunken low-overlap
    # crystals unperturbed at the head of the pack, and run a bounded 3.5s elastic SQP+SOC close
    # on the #1 shrunken König splice!
    if family in KONIG_FAMILY_NAMES:
        raw_ocean = (
            search_soft_triple_konig_seeds(n, L_ref, B=pack_size, seed=seed, parent_layouts=parents)
            if family == "soft_triple_konig"
            else search_dual_axis_konig_seeds(n, L_ref, B=pack_size, seed=seed, parent_layouts=parents)
        )
        max_verbatim = max(4, pack_size // 2)
        tried_sqp = 0
        for _, Lc, ov, qc, tag in raw_ocean:
            if Lc > L_ref + 0.015 or ov > 0.038:
                continue
            h_q = layout_basin_hash(qc)
            if h_q in seen:
                skipped_known += 1
                continue
            # Quick elastic SQP + SuperLU Corner-SOC check on the top 1-2 shrunken König seeds!
            if tried_sqp < 1 and Lc <= L_ref + 0.0025 and ov <= 0.035 and n <= 750:
                tried_sqp += 1
                cl = hybrid_close_candidate(
                    qc,
                    L_main=L_ref,
                    trust_init=0.006,
                    max_lp_iters=8,
                    alm_outer=2,
                    alm_inner=60,
                    time_budget_sec=3.5,
                )
                L_cl = float(cl["L_best"])
                p_cl = cl["p_best"]
                h_cl = layout_basin_hash(p_cl)
                if L_cl <= L_main + 0.020 and h_cl not in seen:
                    seen.add(h_cl)
                    direct_closed.append({
                        "p_best": p_cl,
                        "L_best": L_cl,
                        "min_gap": float(cl["min_gap"]),
                        "genome": f"{tag};sqp_fast",
                        "graph_hash": h_cl,
                    })
                    direct_pack_list.append(p_cl.astype(np.float32))
                    direct_genomes.append(f"{tag};sqp_fast")
                    direct_ests.append(L_cl)
                    if len(direct_pack_list) >= max_verbatim:
                        break
            if h_q not in seen:
                seen.add(h_q)
                est_q = float(Lc / max(0.25, 1.0 - ov))
                direct_pack_list.append(qc.astype(np.float32))
                direct_genomes.append(tag)
                direct_ests.append(est_q)
                if len(direct_pack_list) >= max_verbatim:
                    break

    rem_need = max(4, pack_size - len(direct_pack_list))
    B_prescreen = max(rem_need * max(1, oversample), rem_need + 12) if family in KONIG_FAMILY_NAMES else B_raw

    if family == "cross_elite_graft":
        p_init, genomes = gen_cross_elite_graft(n, L_ref, B_prescreen, device, seed=seed, parent_layouts=parents)
    elif family in KONIG_FAMILY_NAMES:
        p_init, genomes = generate_family_batch(family, n, L_ref, B_prescreen, device, seed=seed + 131, parent_layouts=parents)
    elif len(parents) >= 2 and family in FAMILY_NAMES:
        # Mix 75% requested family + 25% live cross-elite crossover whenever shared elites exist!
        b_x = max(4, B_prescreen // 4)
        b_f = B_prescreen - b_x
        pf, gf = generate_family_batch(family, n, L_ref, b_f, device, seed=seed, parent_layouts=parents)
        px, gx = gen_cross_elite_graft(n, L_ref, b_x, device, seed=seed + 7919, parent_layouts=parents)
        p_init = torch.cat((pf, px), dim=0)
        genomes = gf + gx
    else:
        p_init, genomes = generate_family_batch(family, n, L_ref, B_prescreen, device, seed=seed, parent_layouts=parents)

    # Lightweight untangle pre-screen so seam collisions resolve enough to rank basins accurately
    eff_steps = min(prescreen_steps, 16) if family in KONIG_FAMILY_NAMES else prescreen_steps
    L_tgt = torch.full((B_prescreen,), float(max(math.sqrt(n) + 1e-4, L_ref - 0.0025)), dtype=torch.float32, device=device)
    p_pre, e_pre, mv_pre = stage1_mixed_adam(
        p_init,
        L_tgt,
        steps=eff_steps,
        lr_xy=(0.018 if family in KONIG_FAMILY_NAMES else 0.048),
        lr_ang=(0.024 if family in KONIG_FAMILY_NAMES else 0.065),
        k_neighbors=min(20, max(1, n - 1)),
        rebuild_every=12,
        use_bf16=False,
        shrink_schedule=True,
    )
    ext = bounding_extent(p_pre)
    est_L = (ext / torch.clamp(1.0 - mv_pre, min=0.25)).numpy()
    eng = e_pre.numpy()
    p_np = p_pre.numpy().astype(np.float32)

    # Rank by estimated inflated L (primary) + penalty energy (tie-break)
    order = np.lexsort((eng, est_L))
    chosen_idx: List[int] = []

    for idx in order.tolist():
        if len(direct_pack_list) + len(chosen_idx) >= pack_size:
            break
        if not np.isfinite(est_L[idx]):
            continue
        h = layout_basin_hash(p_np[idx])
        if h in seen:
            skipped_known += 1
            continue
        seen.add(h)
        chosen_idx.append(idx)

    # Guarantee non-empty pack even if all top basins collided with known hashes
    if not direct_pack_list and not chosen_idx:
        chosen_idx = order[: min(pack_size, len(order))].tolist()

    parts = []
    out_genomes: List[str] = []
    all_ests: List[float] = []
    if direct_pack_list:
        parts.append(np.stack(direct_pack_list, axis=0))
        out_genomes.extend(direct_genomes)
        all_ests.extend(direct_ests)
    if chosen_idx:
        parts.append(p_np[chosen_idx])
        out_genomes.extend(genomes[i] for i in chosen_idx)
        all_ests.extend(float(est_L[i]) for i in chosen_idx)

    pack = np.ascontiguousarray(np.concatenate(parts, axis=0)[:pack_size], dtype="<f4")
    best_est = float(min(all_ests)) if all_ests else float("inf")
    elapsed = time.perf_counter() - t0
    total_attempts = int(B_prescreen + len(direct_pack_list))

    return {
        "n": n,
        "family": family,
        "pack": pack,  # (K, n, 3) float32
        "seed_count": int(len(pack)),
        "seed_best_L": best_est,
        "genomes": out_genomes[: len(pack)],
        "direct_closed": direct_closed,
        "attempts": total_attempts,
        "skipped_known_basins": skipped_known,
        "wall_sec": elapsed,
        "throughput": total_attempts / max(elapsed, 1e-6),
    }
