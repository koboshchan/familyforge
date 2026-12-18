"""Literature-driven novel packing family generators running directly on GPU in batches.

Five genuinely fresh structural families (explicitly avoiding already-tried 0-win families):
  1. `interior_grain_junction`    - 2/3/4-grain interior patches (oblique, T, Y, offset-cross)
                                    with independently tilted lattices & bisector seam hinges.
  2. `kinked_corrugated_strip`    - Multi-width corrugated strips with mid-span kinks (dogleg,
                                    chevron, S-bend) and transverse/longitudinal phase slips.
  3. `bui_mcclenagan_trapezoid`   - 2025-2026 O(x^{3/5}) literature adapted to finite n:
                                    Bui (arXiv:2508.04603) right-trapezoid quadrilateral bands
                                    & McClenagan (arXiv:2602.01484) core + dual-inclined stacks.
  4. `mixed_angle_main_graft`     - Macroscopic wall-reaching excisions on `main` & shared
                                    FamilyForge elites, grafted with fresh multi-angle / kinked
                                    / trapezoid structures (and cross-n donor belt splices).
  5. `mitered_twin_band_junction` - Twin orthogonal/oblique tilted bands (L-junction or
                                    interior X/T-junction) joined by a custom rotated miter core.

Every generator returns `(p_batch, genomes)` where `p_batch` has shape `(B, n, 3)` on `device`
and `genomes` is a list of compact serializable recipe strings for FamilyForge server logging.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from .motif_miner import (
    MOTIF_FAMILY_NAMES,
    gen_motif_param_evolve,
    gen_motif_shell_peel,
    gen_motif_step_surgical,
)
from .konig_splice import (
    KONIG_FAMILY_NAMES,
    gen_dual_axis_konig,
    gen_soft_triple_konig,
)
from .sat_gpu import center_layouts

LITERATURE_FAMILY_NAMES = (
    "interior_grain_junction",
    "kinked_corrugated_strip",
    "bui_mcclenagan_trapezoid",
    "mixed_angle_main_graft",
    "mitered_twin_band_junction",
)

# Default active FamilyForge v3 families: König crystal surgery + main motif mining!
DEFAULT_ACTIVE_FAMILIES = KONIG_FAMILY_NAMES + MOTIF_FAMILY_NAMES

# Full registry kept backwards-compatible for existing tests and legacy v2 jobs
FAMILY_NAMES = KONIG_FAMILY_NAMES + MOTIF_FAMILY_NAMES + LITERATURE_FAMILY_NAMES

# Rich library of non-trivial rational-slope & Chung-Graham/McClenagan tilt angles (radians)
_BASE_ANGLES = (
    0.0,
    math.atan(1.0 / 6.0),
    math.atan(1.0 / 5.0),
    math.atan(1.0 / 4.0),
    math.atan(1.0 / 3.0),
    math.atan(2.0 / 5.0),
    math.atan(1.0 / 2.0),
    math.atan(3.0 / 5.0),
    math.atan(2.0 / 3.0),
    math.atan(3.0 / 4.0),
    math.pi / 4.0,
)


def _rotated_lattice_points(
    B: int,
    L_gen: float,
    angles: torch.Tensor,
    px: torch.Tensor,
    py: torch.Tensor,
    spacing_u: float | torch.Tensor = 1.002,
    spacing_v: float | torch.Tensor = 1.002,
    corrug_amp: Optional[torch.Tensor] = None,
    stagger: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate a rotated `(B, M)` lattice covering `[-L_gen/2, L_gen/2]^2` on GPU.

    Supports optional alternating row corrugation (`corrug_amp`) and row stagger (`stagger`).
    """
    device = angles.device
    # Half-grid extent large enough to cover rotated bounding box [-L/2, L/2]^2
    rad = int(math.ceil(0.75 * L_gen)) + 2
    g = torch.arange(-rad, rad + 1, dtype=torch.float32, device=device)
    iu, iv = torch.meshgrid(g, g, indexing="ij")
    iu_f = iu.reshape(1, -1)  # (1, M)
    iv_f = iv.reshape(1, -1)  # (1, M)

    su = spacing_u[:, None] if isinstance(spacing_u, torch.Tensor) else spacing_u
    sv = spacing_v[:, None] if isinstance(spacing_v, torch.Tensor) else spacing_v

    u = (iu_f + px[:, None]) * su
    if stagger is not None:
        parity = (iv_f.to(torch.int64) & 1).to(torch.float32)
        u = u + parity * stagger[:, None]
    v = (iv_f + py[:, None]) * sv

    c = torch.cos(angles)[:, None]
    s = torch.sin(angles)[:, None]
    x = u * c - v * s
    y = u * s + v * c

    a = angles[:, None].expand_as(x)
    if corrug_amp is not None:
        alt = ((iv_f.to(torch.int64) & 1).to(torch.float32) * 2.0 - 1.0)
        a = a + alt * corrug_amp[:, None]
    return x, y, a


def _box_margin(x: torch.Tensor, y: torch.Tensor, a: torch.Tensor, L: float) -> torch.Tensor:
    """Signed inward clearance from box `[-L/2, L/2]^2` (`>= 0` means strictly inside)."""
    h = 0.5 * (torch.abs(torch.cos(a)) + torch.abs(torch.sin(a)))
    mx = 0.5 * L - (torch.abs(x) + h)
    my = 0.5 * L - (torch.abs(y) + h)
    return torch.minimum(mx, my)


def _select_exact_n(
    cand_x: torch.Tensor,
    cand_y: torch.Tensor,
    cand_a: torch.Tensor,
    score: torch.Tensor,
    n: int,
    jitter_xy: float = 0.012,
    jitter_ang: float = 0.012,
    gen: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Pick exact top-`n` candidates per batch element and add tiny symmetry-breaking jitter."""
    B, M = score.shape
    if M < n:
        raise ValueError(f"Candidate pool M={M} < n={n}")
    idx = torch.topk(score, k=n, dim=1, largest=True, sorted=False).indices
    px = torch.gather(cand_x, 1, idx)
    py = torch.gather(cand_y, 1, idx)
    pa = torch.gather(cand_a, 1, idx)
    p = torch.stack((px, py, pa), dim=2)
    if jitter_xy > 0.0:
        p[..., :2] = p[..., :2] + torch.randn(p[..., :2].shape, device=p.device, dtype=p.dtype, generator=gen) * jitter_xy
    if jitter_ang > 0.0:
        p[..., 2] = p[..., 2] + torch.randn(p[..., 2].shape, device=p.device, dtype=p.dtype, generator=gen) * jitter_ang
    return center_layouts(p)


def _sample_angles(B: int, device: torch.device, gen: torch.Generator, allow_zero: bool = True) -> torch.Tensor:
    """Mix structured rational-slope angles with continuous angles in [0, pi/2)."""
    lib = torch.tensor(_BASE_ANGLES if allow_zero else _BASE_ANGLES[1:], dtype=torch.float32, device=device)
    idx = torch.randint(0, len(lib), (B,), device=device, generator=gen)
    base = lib[idx]
    cont = torch.rand((B,), device=device, generator=gen) * (math.pi / 2.0)
    use_cont = torch.rand((B,), device=device, generator=gen) < 0.45
    ang = torch.where(use_cont, cont, base)
    # Random sign / quadrant reflection
    sign = torch.where(torch.rand((B,), device=device, generator=gen) < 0.5, 1.0, -1.0)
    return (ang * sign) % (math.pi / 2.0)


def _apply_d4_batch(p: torch.Tensor, sym: torch.Tensor) -> torch.Tensor:
    """Apply dihedral D4 symmetry index `sym in 0..7` per layout `(B, n, 3)`."""
    x = p[..., 0]
    y = p[..., 1]
    a = p[..., 2]
    rot = sym % 4
    flip = sym >= 4

    # Optional x-mirror first
    x = torch.where(flip[:, None], -x, x)
    a = torch.where(flip[:, None], -a, a)

    # Rotate by rot * 90 deg
    r1 = rot == 1
    r2 = rot == 2
    r3 = rot == 3
    nx = torch.where(r1[:, None], -y, torch.where(r2[:, None], -x, torch.where(r3[:, None], y, x)))
    ny = torch.where(r1[:, None], x, torch.where(r2[:, None], -y, torch.where(r3[:, None], -x, y)))
    na = a + rot[:, None].to(a.dtype) * (math.pi / 2.0)
    return torch.stack((nx, ny, na), dim=2)


# ---------------------------------------------------------------------------
# Family 1: Interior Junctions of Differently Tilted Patches (2/3/4 grains)
# ---------------------------------------------------------------------------

@torch.no_grad()
def gen_interior_grain_junction(
    n: int,
    L_main: float,
    B: int,
    device: torch.device,
    seed: int = 0,
) -> Tuple[torch.Tensor, List[str]]:
    """Generate B layouts with 2-patch oblique, 3-patch T/Y, or 4-patch interior grain junctions."""
    gen = torch.Generator(device=device).manual_seed(seed)
    L_gen = L_main * 1.015

    # Junction topology per batch item: 0=oblique_2, 1=T_3, 2=Y_3, 3=offset_cross_4
    jtype = torch.randint(0, 4, (B,), device=device, generator=gen)
    # Interior junction vertex (x0, y0)
    x0 = (torch.rand((B,), device=device, generator=gen) - 0.5) * (0.55 * L_main)
    y0 = (torch.rand((B,), device=device, generator=gen) - 0.5) * (0.55 * L_main)
    psi = torch.rand((B,), device=device, generator=gen) * math.pi  # primary seam angle

    # Independent lattice angles for up to 4 grains (enforce distinctness between grain 0 and 1)
    th0 = _sample_angles(B, device, gen, allow_zero=True)
    th1 = _sample_angles(B, device, gen, allow_zero=False)
    same = torch.abs(((th0 - th1 + math.pi / 4.0) % (math.pi / 2.0)) - math.pi / 4.0) < 0.12
    th1 = torch.where(same, (th0 + 0.35) % (math.pi / 2.0), th1)
    th2 = _sample_angles(B, device, gen, allow_zero=True)
    th3 = _sample_angles(B, device, gen, allow_zero=False)

    seam_buf = 0.42 + torch.rand((B,), device=device, generator=gen) * 0.18
    c_psi = torch.cos(psi)[:, None]
    s_psi = torch.sin(psi)[:, None]

    xs, ys, as_, scores = [], [], [], []
    thetas = (th0, th1, th2, th3)

    for g_id, th in enumerate(thetas):
        px = torch.rand((B,), device=device, generator=gen)
        py = torch.rand((B,), device=device, generator=gen)
        gx, gy, ga = _rotated_lattice_points(B, L_gen, th, px, py, spacing_u=1.003, spacing_v=1.003)

        # Signed coordinates relative to junction (x0, y0) rotated by psi
        rx = gx - x0[:, None]
        ry = gy - y0[:, None]
        u = rx * c_psi + ry * s_psi
        v = -rx * s_psi + ry * c_psi
        phi = torch.atan2(v, u)  # [-pi, pi]

        # Domain signed clearance `dom_d > 0` means inside grain g_id
        # Mode 0 (oblique 2-patch): grain 0 is u >= 0, grain 1 is u < 0 (grains 2,3 unused)
        if g_id == 0:
            d0 = u
            d1 = u  # T-junction: grain 0 is u >= 0
            d2 = torch.minimum(phi + math.pi / 3.0, math.pi / 3.0 - phi) * torch.hypot(rx, ry)  # Y sector 0
            d3 = torch.minimum(u, v)  # Quadrant ++
        elif g_id == 1:
            d0 = -u
            d1 = torch.minimum(-u, v)  # T-junction upper-left
            # Y sector 1: [pi/3, pi]
            ang_c = (phi - 2.0 * math.pi / 3.0 + math.pi) % (2.0 * math.pi) - math.pi
            d2 = (math.pi / 3.0 - torch.abs(ang_c)) * torch.hypot(rx, ry)
            d3 = torch.minimum(-u, v)  # Quadrant -+
        elif g_id == 2:
            d0 = torch.full_like(u, -1e3)
            d1 = torch.minimum(-u, -v)  # T-junction lower-left
            ang_c = (phi + 2.0 * math.pi / 3.0 + math.pi) % (2.0 * math.pi) - math.pi
            d2 = (math.pi / 3.0 - torch.abs(ang_c)) * torch.hypot(rx, ry)
            d3 = torch.minimum(-u, -v)  # Quadrant --
        else:
            d0 = torch.full_like(u, -1e3)
            d1 = torch.full_like(u, -1e3)
            d2 = torch.full_like(u, -1e3)
            d3 = torch.minimum(u, -v)  # Quadrant +-

        jt = jtype[:, None]
        dom_d = torch.where(jt == 0, d0, torch.where(jt == 1, d1, torch.where(jt == 2, d2, d3)))
        box_m = _box_margin(gx, gy, ga, L_gen)

        # Valid interior points get high score; seam-buffer points fall off cleanly
        seam_clear = dom_d - seam_buf[:, None]
        sc = torch.where(
            (box_m >= -0.02) & (seam_clear >= 0.0),
            10.0 + torch.clamp(box_m, max=1.5) + torch.clamp(seam_clear, max=2.0),
            torch.where(
                (box_m >= -0.25) & (dom_d >= -0.05),
                box_m * 4.0 + seam_clear * 6.0,
                -100.0 + box_m + dom_d,
            ),
        )
        xs.append(gx)
        ys.append(gy)
        as_.append(ga)
        scores.append(sc)

    # Add explicit seam-hinge candidate line along primary boundary u = 0 at bisector angle
    n_hinge = max(8, int(math.ceil(L_gen * 1.35)))
    t_line = torch.linspace(-0.72 * L_gen, 0.72 * L_gen, n_hinge, device=device)[None, :]
    hx = x0[:, None] - t_line * s_psi
    hy = y0[:, None] + t_line * c_psi
    ha = (0.5 * (th0 + th1))[:, None].expand_as(hx)
    h_box = _box_margin(hx, hy, ha, L_gen)
    # Hinges rank below deep interior squares (+10) but above out-of-box squares (-100),
    # so they automatically fill the exact residual slots along the grain boundary!
    h_sc = torch.where(h_box >= -0.05, 2.0 + h_box, -90.0 + h_box)
    xs.append(hx)
    ys.append(hy)
    as_.append(ha)
    scores.append(h_sc)

    p = _select_exact_n(
        torch.cat(xs, dim=1),
        torch.cat(ys, dim=1),
        torch.cat(as_, dim=1),
        torch.cat(scores, dim=1),
        n=n,
        jitter_xy=0.015,
        jitter_ang=0.015,
        gen=gen,
    )
    genomes = [
        f"igj;t={int(jtype[b])};psi={float(psi[b]):.2f};a0={float(th0[b]):.2f};a1={float(th1[b]):.2f};a2={float(th2[b]):.2f}"
        for b in range(B)
    ]
    return p, genomes


# ---------------------------------------------------------------------------
# Family 2: Corrugated Strips with Kinks, Doglegs, Chevrons & Phase Slips
# ---------------------------------------------------------------------------

@torch.no_grad()
def gen_kinked_corrugated_strip(
    n: int,
    L_main: float,
    B: int,
    device: torch.device,
    seed: int = 0,
) -> Tuple[torch.Tensor, List[str]]:
    """Generate B layouts with piecewise-kinked / phase-slipped multi-width corrugated strips."""
    gen = torch.Generator(device=device).manual_seed(seed)
    L_gen = L_main * 1.015

    # Kink mode: 0=dogleg (angle1->angle2), 1=chevron (theta->-theta), 2=S-phase-slip (offset jump)
    kmode = torch.randint(0, 3, (B,), device=device, generator=gen)
    # Strip half-width in units: covers width 2..5 squares
    half_w = 0.85 + torch.rand((B,), device=device, generator=gen) * 1.85
    # Spine orientation (around diagonal 45 deg +/- 25 deg, or oblique)
    psi1 = math.pi / 4.0 + (torch.rand((B,), device=device, generator=gen) - 0.5) * 0.70
    delta_psi = (torch.rand((B,), device=device, generator=gen) - 0.5) * 0.55
    psi2 = torch.where(kmode == 1, math.pi / 2.0 - psi1, torch.where(kmode == 2, psi1, psi1 + delta_psi))

    # Kink point (x_k, y_k) inside box
    xk = (torch.rand((B,), device=device, generator=gen) - 0.5) * (0.45 * L_main)
    yk = (torch.rand((B,), device=device, generator=gen) - 0.5) * (0.45 * L_main)
    # Explicit transverse phase slip across the kink for mode 2 (and mild slip for 0/1)
    slip_perp = (torch.rand((B,), device=device, generator=gen) - 0.5) * torch.where(kmode == 2, 1.4, 0.45)

    # Corrugated strip tilt angles + alternating micro-corrugation amplitude
    th_s1 = (psi1 + (torch.rand((B,), device=device, generator=gen) - 0.5) * 0.25) % (math.pi / 2.0)
    th_s2 = (psi2 + (torch.rand((B,), device=device, generator=gen) - 0.5) * 0.25) % (math.pi / 2.0)
    corrug_amp = torch.rand((B,), device=device, generator=gen) * 0.16  # up to ~9 deg alternating corrugation
    stagger = torch.where(torch.rand((B,), device=device, generator=gen) < 0.5, 0.0, 0.5)

    # Background domain angles: usually 0 deg, sometimes tiny tilt (0..10 deg)
    bg_tilt = torch.where(
        torch.rand((B,), device=device, generator=gen) < 0.75,
        torch.zeros((B,), device=device),
        torch.rand((B,), device=device, generator=gen) * 0.18,
    )

    c1, s1 = torch.cos(psi1)[:, None], torch.sin(psi1)[:, None]
    c2, s2 = torch.cos(psi2)[:, None], torch.sin(psi2)[:, None]

    # Segment 1 corrugated strip (longitudinal coordinate s <= 0 from kink)
    px1 = torch.rand((B,), device=device, generator=gen)
    py1 = torch.rand((B,), device=device, generator=gen)
    sx1, sy1, sa1 = _rotated_lattice_points(
        B, L_gen, th_s1, px1, py1, spacing_u=1.005, spacing_v=1.015, corrug_amp=corrug_amp, stagger=stagger
    )
    rx1, ry1 = sx1 - xk[:, None], sy1 - yk[:, None]
    along1 = rx1 * c1 + ry1 * s1
    perp1 = -rx1 * s1 + ry1 * c1
    in_s1 = (along1 <= 0.15) & (torch.abs(perp1) <= half_w[:, None])
    bm1 = _box_margin(sx1, sy1, sa1, L_gen)
    sc1 = torch.where(in_s1 & (bm1 >= -0.02), 11.0 + bm1 - 0.1 * torch.abs(perp1), -100.0 + bm1)

    # Segment 2 corrugated strip (along2 > 0 from kink, shifted transversely by slip_perp!)
    px2 = torch.rand((B,), device=device, generator=gen)
    py2 = torch.rand((B,), device=device, generator=gen)
    sx2, sy2, sa2 = _rotated_lattice_points(
        B, L_gen, th_s2, px2, py2, spacing_u=1.005, spacing_v=1.015, corrug_amp=corrug_amp, stagger=stagger
    )
    rx2, ry2 = sx2 - xk[:, None], sy2 - yk[:, None]
    along2 = rx2 * c2 + ry2 * s2
    perp2 = -rx2 * s2 + ry2 * c2 - slip_perp[:, None]
    in_s2 = (along2 >= 0.35) & (torch.abs(perp2) <= half_w[:, None])
    bm2 = _box_margin(sx2, sy2, sa2, L_gen)
    sc2 = torch.where(in_s2 & (bm2 >= -0.02), 11.0 + bm2 - 0.1 * torch.abs(perp2), -100.0 + bm2)

    # Background flank A (positive side of kinked strip, independent phase!)
    bpx_a = torch.rand((B,), device=device, generator=gen)
    bpy_a = torch.rand((B,), device=device, generator=gen)
    bx_a, by_a, ba_a = _rotated_lattice_points(B, L_gen, bg_tilt, bpx_a, bpy_a, spacing_u=1.001, spacing_v=1.001)
    rxa, rya = bx_a - xk[:, None], by_a - yk[:, None]
    al_a1 = rxa * c1 + rya * s1
    pp_a1 = -rxa * s1 + rya * c1
    pp_a2 = -rxa * s2 + rya * c2 - slip_perp[:, None]
    signed_p_a = torch.where(al_a1 <= 0.0, pp_a1, pp_a2)
    clear_a = signed_p_a - (half_w[:, None] + 0.55)
    bma = _box_margin(bx_a, by_a, ba_a, L_gen)
    sca = torch.where(
        (clear_a >= 0.0) & (bma >= -0.02),
        10.0 + torch.clamp(bma, max=1.5) + torch.clamp(clear_a, max=2.0),
        torch.where((clear_a >= -0.45) & (bma >= -0.15), 2.5 + clear_a * 4.0 + bma * 3.0, -100.0 + bma),
    )

    # Background flank B (negative side of kinked strip, INDEPENDENT phase!)
    bpx_b = torch.rand((B,), device=device, generator=gen)
    bpy_b = torch.rand((B,), device=device, generator=gen)
    bx_b, by_b, ba_b = _rotated_lattice_points(B, L_gen, bg_tilt, bpx_b, bpy_b, spacing_u=1.001, spacing_v=1.001)
    rxb, ryb = bx_b - xk[:, None], by_b - yk[:, None]
    al_b1 = rxb * c1 + ryb * s1
    pp_b1 = -rxb * s1 + ryb * c1
    pp_b2 = -rxb * s2 + ryb * c2 - slip_perp[:, None]
    signed_p_b = torch.where(al_b1 <= 0.0, pp_b1, pp_b2)
    clear_b = -signed_p_b - (half_w[:, None] + 0.55)
    bmb = _box_margin(bx_b, by_b, ba_b, L_gen)
    scb = torch.where(
        (clear_b >= 0.0) & (bmb >= -0.02),
        10.0 + torch.clamp(bmb, max=1.5) + torch.clamp(clear_b, max=2.0),
        torch.where((clear_b >= -0.45) & (bmb >= -0.15), 2.5 + clear_b * 4.0 + bmb * 3.0, -100.0 + bmb),
    )

    p = _select_exact_n(
        torch.cat((sx1, sx2, bx_a, bx_b), dim=1),
        torch.cat((sy1, sy2, by_a, by_b), dim=1),
        torch.cat((sa1, sa2, ba_a, ba_b), dim=1),
        torch.cat((sc1, sc2, sca, scb), dim=1),
        n=n,
        jitter_xy=0.014,
        jitter_ang=0.015,
        gen=gen,
    )
    # Random D4 symmetry so kinks hit all 4 quadrants/diagonals
    sym = torch.randint(0, 8, (B,), device=device, generator=gen)
    p = _apply_d4_batch(p, sym)
    genomes = [
        f"kcs;m={int(kmode[b])};hw={float(half_w[b]):.2f};p1={float(psi1[b]):.2f};p2={float(psi2[b]):.2f};sl={float(slip_perp[b]):.2f};ca={float(corrug_amp[b]):.2f}"
        for b in range(B)
    ]
    return p, genomes


# ---------------------------------------------------------------------------
# Family 3: Bui (2025/2026) & McClenagan (2026) Right-Trapezoid Dual-Inclined Stacks
# ---------------------------------------------------------------------------

@torch.no_grad()
def gen_bui_mcclenagan_trapezoid(
    n: int,
    L_main: float,
    B: int,
    device: torch.device,
    seed: int = 0,
) -> Tuple[torch.Tensor, List[str]]:
    """Finite-n GPU-batched realization of 2025-2026 O(x^{3/5}) trapezoid constructions.

    Packs an axis-aligned (or slightly rotated) central core leaving two adjacent right-trapezoid
    boundary strips (top & right), then packs those trapezoids with:
      - Mode 0 (McClenagan 2026): dual inclined horizontal + vertical stacks at free small angles
        (theta_H, theta_V) ~ 1/sqrt(h) plus a mitered corner cluster.
      - Mode 1 (Bui 2025/2026): sheared alternating-tilt quadrilateral primitive filling the
        slanted right-trapezoid interfaces with opposite tilt angles (+/- alpha).
    """
    gen = torch.Generator(device=device).manual_seed(seed)
    L_gen = L_main * 1.015
    half_L = 0.5 * L_gen

    mode = torch.randint(0, 2, (B,), device=device, generator=gen)
    # Right-trapezoid depths along right wall (w_R) and top wall (w_T): search variables!
    max_belt = min(0.48 * L_main, max(2.2, 1.3 * math.sqrt(L_main)))
    w_right = 1.35 + torch.rand((B,), device=device, generator=gen) * (max_belt - 1.35)
    w_top = 1.35 + torch.rand((B,), device=device, generator=gen) * (max_belt - 1.35)
    # Trapezoid taper slopes (making right-trapezoids rather than pure rectangles!)
    slope_r = (torch.rand((B,), device=device, generator=gen) - 0.5) * 0.28
    slope_t = (torch.rand((B,), device=device, generator=gen) - 0.5) * 0.28

    # McClenagan / Bui small-to-moderate tilt angles (typically 4 deg .. 34 deg)
    th_r = 0.07 + torch.rand((B,), device=device, generator=gen) * 0.52
    th_t = 0.07 + torch.rand((B,), device=device, generator=gen) * 0.52
    # In Bui mode, alternate +/- tilt inside each trapezoid band!
    bui_alt = torch.where(mode == 1, 0.08 + torch.rand((B,), device=device, generator=gen) * 0.16, torch.zeros((B,), device=device))
    bui_stag = torch.where(mode == 1, 0.35 + torch.rand((B,), device=device, generator=gen) * 0.30, torch.zeros((B,), device=device))

    # 1. Core axis-aligned grid anchored at bottom-left corner (-half_L, -half_L)
    k_core = int(math.ceil(L_gen)) + 1
    g = torch.arange(k_core, dtype=torch.float32, device=device)
    ix, iy = torch.meshgrid(g, g, indexing="ij")
    cx = (-half_L + 0.501) + ix.reshape(1, -1).expand(B, -1)
    cy = (-half_L + 0.501) + iy.reshape(1, -1).expand(B, -1)
    ca = torch.zeros_like(cx)

    # Slanted right-trapezoid interfaces:
    # Right interface: x = half_L - w_right + slope_r * y
    # Top interface:   y = half_L - w_top   + slope_t * x
    x_bound_r = half_L - w_right[:, None] + slope_r[:, None] * cy
    y_bound_t = half_L - w_top[:, None] + slope_t[:, None] * cx
    in_core = (cx + 0.5 <= x_bound_r) & (cy + 0.5 <= y_bound_t)
    bm_c = _box_margin(cx, cy, ca, L_gen)
    sc_c = torch.where(in_core & (bm_c >= -0.02), 11.5 + torch.clamp(bm_c, max=1.5), -100.0 + bm_c)

    # 2. Right trapezoid band: x > half_L - w_right + slope_r * y, y <= half_L - w_top + slope_t * x
    px_r = torch.rand((B,), device=device, generator=gen)
    py_r = torch.rand((B,), device=device, generator=gen)
    rx, ry, ra = _rotated_lattice_points(
        B, L_gen, th_r, px_r, py_r, spacing_u=1.004, spacing_v=1.008, corrug_amp=bui_alt, stagger=bui_stag
    )
    xr_lo = half_L - w_right[:, None] + slope_r[:, None] * ry + 0.45
    yt_hi = half_L - w_top[:, None] + slope_t[:, None] * rx - 0.15
    in_r = (rx >= xr_lo) & (ry <= yt_hi)
    bm_r = _box_margin(rx, ry, ra, L_gen)
    sc_r = torch.where(
        in_r & (bm_r >= -0.02),
        10.5 + torch.clamp(bm_r, max=1.5),
        torch.where((rx >= xr_lo - 0.45) & (ry <= yt_hi + 0.45) & (bm_r >= -0.15), 2.0 + bm_r * 3.0, -100.0 + bm_r),
    )

    # 3. Top trapezoid band: y > half_L - w_top + slope_t * x, x <= half_L - w_right + slope_r * y
    px_t = torch.rand((B,), device=device, generator=gen)
    py_t = torch.rand((B,), device=device, generator=gen)
    tx, ty, ta = _rotated_lattice_points(
        B, L_gen, (math.pi / 2.0 - th_t) % (math.pi / 2.0), px_t, py_t,
        spacing_u=1.004, spacing_v=1.008, corrug_amp=bui_alt, stagger=bui_stag
    )
    yt_lo = half_L - w_top[:, None] + slope_t[:, None] * tx + 0.45
    xr_hi = half_L - w_right[:, None] + slope_r[:, None] * ty - 0.15
    in_t = (ty >= yt_lo) & (tx <= xr_hi)
    bm_t = _box_margin(tx, ty, ta, L_gen)
    sc_t = torch.where(
        in_t & (bm_t >= -0.02),
        10.5 + torch.clamp(bm_t, max=1.5),
        torch.where((ty >= yt_lo - 0.45) & (tx <= xr_hi + 0.45) & (bm_t >= -0.15), 2.0 + bm_t * 3.0, -100.0 + bm_t),
    )

    # 4. Top-right mitered corner grain at angle th_corner = 0.5*(th_r + (pi/2 - th_t)) or pi/4
    th_k = torch.where(
        torch.rand((B,), device=device, generator=gen) < 0.5,
        0.5 * (th_r + th_t),
        torch.full((B,), math.pi / 4.0, device=device),
    )
    px_k = torch.rand((B,), device=device, generator=gen)
    py_k = torch.rand((B,), device=device, generator=gen)
    kx, ky, ka = _rotated_lattice_points(B, L_gen, th_k, px_k, py_k, spacing_u=1.005, spacing_v=1.005)
    xk_lo = half_L - w_right[:, None] + slope_r[:, None] * ky + 0.35
    yk_lo = half_L - w_top[:, None] + slope_t[:, None] * kx + 0.35
    in_k = (kx >= xk_lo) & (ky >= yk_lo)
    bm_k = _box_margin(kx, ky, ka, L_gen)
    sc_k = torch.where(
        in_k & (bm_k >= -0.02),
        9.8 + torch.clamp(bm_k, max=1.5),
        torch.where((kx >= xk_lo - 0.4) & (ky >= yk_lo - 0.4) & (bm_k >= -0.15), 1.5 + bm_k * 3.0, -100.0 + bm_k),
    )

    p = _select_exact_n(
        torch.cat((cx, rx, tx, kx), dim=1),
        torch.cat((cy, ry, ty, ky), dim=1),
        torch.cat((ca, ra, ta, ka), dim=1),
        torch.cat((sc_c, sc_r, sc_t, sc_k), dim=1),
        n=n,
        jitter_xy=0.012,
        jitter_ang=0.012,
        gen=gen,
    )
    sym = torch.randint(0, 8, (B,), device=device, generator=gen)
    p = _apply_d4_batch(p, sym)
    genomes = [
        f"bmt;m={int(mode[b])};wr={float(w_right[b]):.2f};wt={float(w_top[b]):.2f};sr={float(slope_r[b]):.2f};tr={float(th_r[b]):.2f};tt={float(th_t[b]):.2f}"
        for b in range(B)
    ]
    return p, genomes


# ---------------------------------------------------------------------------
# Family 4: Mixed-Angle Hybrids Grafted onto Main & Shared Server Elites
# ---------------------------------------------------------------------------

@torch.no_grad()
def _vectorized_graft_subbatch(
    base_pool: torch.Tensor,
    n_target: int,
    L_main: float,
    B: int,
    n_keep: int,
    device: torch.device,
    gen: torch.Generator,
    mode_tag: str,
) -> Tuple[torch.Tensor, List[str]]:
    """100% vectorized GPU graft for a sub-batch with constant `(n_parent, n_keep)`.

    Zero Python per-layout loops and zero host-device `.item()` syncs!
    """
    L_gen = L_main * 1.01
    half_L = 0.5 * L_gen
    P, n_parent, _ = base_pool.shape
    n_keep = max(1, min(n_parent, n_target - 1, n_keep))
    n_need = n_target - n_keep

    pid = torch.randint(0, P, (B,), device=device, generator=gen)
    syms = torch.randint(0, 8, (B,), device=device, generator=gen)
    base = _apply_d4_batch(base_pool[pid], syms)  # (B, n_parent, 3)

    # 3 macroscopic wall-reaching excision modes vectorized across B:
    # 0 = oblique wall-to-wall corridor, 1 = adjacent-wall L-belt, 2 = half-plane/wedge
    modes = torch.randint(0, 3, (B,), device=device, generator=gen)
    psi = torch.rand((B,), device=device, generator=gen) * math.pi
    offset = (torch.rand((B,), device=device, generator=gen) - 0.5) * (0.45 * L_main)
    cp = torch.cos(psi)[:, None]
    sp = torch.sin(psi)[:, None]

    bx, by = base[..., 0], base[..., 1]
    proj = bx * cp + by * sp
    # Higher excise_score => excised first; we KEEP the lowest `n_keep` excise_score squares!
    sc_corridor = -torch.abs(proj - offset[:, None])
    sc_lbelt = torch.maximum(bx, by)
    sc_wedge = proj
    m_col = modes[:, None]
    excise_score = torch.where(m_col == 0, sc_corridor, torch.where(m_col == 1, sc_lbelt, sc_wedge))

    # Keep `n_keep` squares with SMALLEST excise_score (1 single batched GPU topk!)
    keep_idx = torch.topk(excise_score, k=n_keep, dim=1, largest=False, sorted=False).indices  # (B, n_keep)
    kept = torch.gather(base, 1, keep_idx.unsqueeze(2).expand(B, n_keep, 3))  # (B, n_keep, 3)

    # Generate 2 fresh-angle candidate graft lattices across the entire sub-batch
    th1 = _sample_angles(B, device, gen, allow_zero=False)
    th2 = _sample_angles(B, device, gen, allow_zero=True)
    corrug = torch.rand((B,), device=device, generator=gen) * 0.14
    gx1, gy1, ga1 = _rotated_lattice_points(
        B, L_gen, th1,
        torch.rand((B,), device=device, generator=gen),
        torch.rand((B,), device=device, generator=gen),
        spacing_u=1.003, spacing_v=1.006, corrug_amp=corrug,
    )
    gx2, gy2, ga2 = _rotated_lattice_points(
        B, L_gen, th2,
        torch.rand((B,), device=device, generator=gen),
        torch.rand((B,), device=device, generator=gen),
        spacing_u=1.003, spacing_v=1.003,
    )

    # Domain preference per mode (pure vectorized):
    # Mode 0 (corridor): prefer lattice 1; Mode 1 (L-belt): lattice 1 right, lattice 2 top;
    # Mode 2 (wedge): 2-grain junction split along perpendicular seam!
    perp1 = -gx1 * sp + gy1 * cp
    perp2 = -gx2 * sp + gy2 * cp
    dom1 = torch.where(m_col == 0, torch.ones_like(gx1), torch.where(m_col == 1, (gx1 >= gy1 - 0.2).to(gx1.dtype), (perp1 >= -0.1).to(gx1.dtype)))
    dom2 = torch.where(m_col == 0, torch.zeros_like(gx2), torch.where(m_col == 1, (gy2 > gx2 - 0.2).to(gx2.dtype), (perp2 < 0.1).to(gx2.dtype)))

    cx = torch.cat((gx1, gx2), dim=1)  # (B, 2*M)
    cy = torch.cat((gy1, gy2), dim=1)
    ca = torch.cat((ga1, ga2), dim=1)
    dom_bonus = torch.cat((dom1, dom2), dim=1) * 2.5

    bm = _box_margin(cx, cy, ca, L_gen)  # (B, 2*M)
    # Pre-select top M_cand in-box candidates before batched cdist so temp VRAM stays tiny!
    M_total = cx.shape[1]
    M_cand = min(M_total, max(n_need * 3 + 32, int(n_target * 1.4) + 32))
    pre_idx = torch.topk(bm + 0.15 * dom_bonus, k=M_cand, dim=1, largest=True, sorted=False).indices
    sub_x = torch.gather(cx, 1, pre_idx)
    sub_y = torch.gather(cy, 1, pre_idx)
    sub_a = torch.gather(ca, 1, pre_idx)
    sub_bm = torch.gather(bm, 1, pre_idx)
    sub_dom = torch.gather(dom_bonus, 1, pre_idx)

    # Chunked batched GPU cdist: (chunk, M_cand, n_keep) <= 128 MB
    sub_xy = torch.stack((sub_x, sub_y), dim=2)  # (B, M_cand, 2)
    kept_xy = kept[..., :2]  # (B, n_keep, 2)
    d_kept = torch.empty((B, M_cand), dtype=torch.float32, device=device)
    bytes_per = max(1, 4 * M_cand * n_keep)
    c_sz = max(1, min(B, (128 * 1024 * 1024) // bytes_per))
    for s in range(0, B, c_sz):
        e = min(B, s + c_sz)
        d_kept[s:e] = torch.cdist(sub_xy[s:e], kept_xy[s:e], p=2).amin(dim=2)

    sc = torch.where(
        (d_kept >= 0.96) & (sub_bm >= -0.02),
        10.0 + sub_dom + torch.clamp(d_kept - 0.96, max=1.5) + torch.clamp(sub_bm, max=1.0),
        d_kept * 6.0 + sub_bm * 4.0 + 0.5 * sub_dom,
    )
    pick_idx = torch.topk(sc, k=n_need, dim=1, largest=True, sorted=False).indices
    grafted = torch.stack((
        torch.gather(sub_x, 1, pick_idx),
        torch.gather(sub_y, 1, pick_idx),
        torch.gather(sub_a, 1, pick_idx),
    ), dim=2)

    grafted[..., :2] = grafted[..., :2] + torch.randn(grafted[..., :2].shape, device=device, generator=gen) * 0.015
    grafted[..., 2] = grafted[..., 2] + torch.randn(grafted[..., 2].shape, device=device, generator=gen) * 0.015
    kept_j = kept.clone()
    kept_j[..., :2] = kept_j[..., :2] + torch.randn(kept_j[..., :2].shape, device=device, generator=gen) * 0.003

    out = center_layouts(torch.cat((kept_j, grafted), dim=1))
    # Compact CPU metadata (single bulk transfer of tiny 1D vectors)
    m_cpu = modes.cpu().tolist()
    a1_cpu = th1.cpu().tolist()
    a2_cpu = th2.cpu().tolist()
    genomes = [
        f"mg;src={mode_tag};m={m_cpu[b]};nb={n_parent};keep={n_keep};a1={a1_cpu[b]:.2f};a2={a2_cpu[b]:.2f}"
        for b in range(B)
    ]
    return out, genomes


@torch.no_grad()
def gen_mixed_angle_main_graft(
    n: int,
    L_main: float,
    B: int,
    device: torch.device,
    seed: int = 0,
    parent_layouts: Optional[Sequence[np.ndarray]] = None,
) -> Tuple[torch.Tensor, List[str]]:
    """Fully vectorized GPU macroscopic wall-reaching excisions on `main` + shared elites.

    Splits the batch into 4 macroscopic excision-fraction buckets (22%, 32%, 42%, 52%)
    plus grouped cross-n donor belt splices so EVERY graft runs as pure batched GPU ops
    with zero Python per-layout loops and zero CUDA sync stalls.
    """
    if not parent_layouts:
        return gen_interior_grain_junction(n, L_main, B, device, seed=seed)

    gen = torch.Generator(device=device).manual_seed(seed)

    # Group parent layouts by their exact square count `len(arr)`
    by_n: Dict[int, List[torch.Tensor]] = {}
    for arr in parent_layouts:
        m = len(arr)
        if m == n or (abs(m - n) <= 5 and m >= 3):
            t = center_layouts(torch.tensor(arr, dtype=torch.float32, device=device).unsqueeze(0))[0]
            by_n.setdefault(m, []).append(t)

    if not by_n:
        return gen_interior_grain_junction(n, L_main, B, device, seed=seed)

    same_pool = torch.stack(by_n[n], dim=0) if n in by_n else None
    cross_pools = [(m, torch.stack(lst, dim=0)) for m, lst in sorted(by_n.items()) if m != n]

    parts_p: List[torch.Tensor] = []
    parts_g: List[str] = []

    # Allocate 75% to exact-n macroscopic grafts (4 excision fractions) and 25% to cross-n splices
    B_cross = (B // 4) if (cross_pools and same_pool is not None) else (B if same_pool is None else 0)
    B_same = B - B_cross

    if B_same > 0 and same_pool is not None:
        fracs = (0.22, 0.32, 0.42, 0.52)
        rem = B_same
        for i, fr in enumerate(fracs):
            cb = rem if i == len(fracs) - 1 else max(1, B_same // len(fracs))
            if cb <= 0 or rem <= 0:
                break
            cb = min(cb, rem)
            n_keep = max(1, min(n - max(2, min(8, n // 6)), int(round((1.0 - fr) * n))))
            pb, gb = _vectorized_graft_subbatch(same_pool, n, L_main, cb, n_keep, device, gen, mode_tag="same")
            parts_p.append(pb)
            parts_g.extend(gb)
            rem -= cb

    if B_cross > 0 and cross_pools:
        rem = B_cross
        for i, (m_donor, cpool) in enumerate(cross_pools):
            cb = rem if i == len(cross_pools) - 1 else max(1, B_cross // len(cross_pools))
            if cb <= 0 or rem <= 0:
                break
            cb = min(cb, rem)
            n_keep = max(1, min(m_donor - 1, n - max(2, min(10, n // 5)), int(round(0.68 * min(m_donor, n)))))
            pb, gb = _vectorized_graft_subbatch(cpool, n, L_main, cb, n_keep, device, gen, mode_tag=f"xn{m_donor}")
            parts_p.append(pb)
            parts_g.extend(gb)
            rem -= cb

    return torch.cat(parts_p, dim=0), parts_g


# ---------------------------------------------------------------------------
# Family 5: Mitered Twin-Band Interior Junctions (L-Band & Cross-Band with Miter Core)
# ---------------------------------------------------------------------------

@torch.no_grad()
def gen_mitered_twin_band_junction(
    n: int,
    L_main: float,
    B: int,
    device: torch.device,
    seed: int = 0,
) -> Tuple[torch.Tensor, List[str]]:
    """Two tilted bands (L-junction or interior X/T cross) joined by a rotated miter core.

    Built specifically to crack near-integer walls (`L == k`) and `k^2 + 1` excess bumps where
    single-band packings lock along one axis.
    """
    gen = torch.Generator(device=device).manual_seed(seed)
    L_gen = L_main * 1.015

    # Mode 0: L-band along two adjacent walls; Mode 1: interior cross of two orthogonal bands
    mode = torch.randint(0, 2, (B,), device=device, generator=gen)
    # Band centers (u1 for vertical band x~u1, u2 for horizontal band y~u2)
    u1 = torch.where(
        mode == 0,
        0.5 * L_gen - (1.0 + torch.rand((B,), device=device, generator=gen) * min(2.8, 0.25 * L_main)),
        (torch.rand((B,), device=device, generator=gen) - 0.5) * (0.5 * L_main),
    )
    u2 = torch.where(
        mode == 0,
        0.5 * L_gen - (1.0 + torch.rand((B,), device=device, generator=gen) * min(2.8, 0.25 * L_main)),
        (torch.rand((B,), device=device, generator=gen) - 0.5) * (0.5 * L_main),
    )
    w1 = 0.75 + torch.rand((B,), device=device, generator=gen) * min(1.8, 0.16 * L_main)
    w2 = 0.75 + torch.rand((B,), device=device, generator=gen) * min(1.8, 0.16 * L_main)

    th1 = _sample_angles(B, device, gen, allow_zero=False)
    th2 = _sample_angles(B, device, gen, allow_zero=False)
    th_miter = (0.5 * (th1 + th2) + torch.where(torch.rand((B,), device=device, generator=gen) < 0.5, 0.0, math.pi / 4.0)) % (math.pi / 2.0)

    # 1. Vertical tilted band (|x - u1| <= w1, outside miter box |y - u2| > w2)
    bx1, by1, ba1 = _rotated_lattice_points(
        B, L_gen, th1,
        torch.rand((B,), device=device, generator=gen),
        torch.rand((B,), device=device, generator=gen),
        spacing_u=1.004, spacing_v=1.006,
    )
    in_b1 = (torch.abs(bx1 - u1[:, None]) <= w1[:, None]) & (torch.abs(by1 - u2[:, None]) > w2[:, None] + 0.25)
    bm1 = _box_margin(bx1, by1, ba1, L_gen)
    sc1 = torch.where(in_b1 & (bm1 >= -0.02), 11.0 + bm1, -100.0 + bm1)

    # 2. Horizontal tilted band (|y - u2| <= w2, outside miter box |x - u1| > w1)
    bx2, by2, ba2 = _rotated_lattice_points(
        B, L_gen, th2,
        torch.rand((B,), device=device, generator=gen),
        torch.rand((B,), device=device, generator=gen),
        spacing_u=1.004, spacing_v=1.006,
    )
    in_b2 = (torch.abs(by2 - u2[:, None]) <= w2[:, None]) & (torch.abs(bx2 - u1[:, None]) > w1[:, None] + 0.25)
    bm2 = _box_margin(bx2, by2, ba2, L_gen)
    sc2 = torch.where(in_b2 & (bm2 >= -0.02), 11.0 + bm2, -100.0 + bm2)

    # 3. Custom rotated miter core right at the band intersection (|x-u1|<=w1+0.2, |y-u2|<=w2+0.2)
    mx, my, ma = _rotated_lattice_points(
        B, L_gen, th_miter,
        torch.rand((B,), device=device, generator=gen),
        torch.rand((B,), device=device, generator=gen),
        spacing_u=1.005, spacing_v=1.005,
    )
    in_m = (torch.abs(mx - u1[:, None]) <= w1[:, None] + 0.15) & (torch.abs(my - u2[:, None]) <= w2[:, None] + 0.15)
    bm_m = _box_margin(mx, my, ma, L_gen)
    sc_m = torch.where(in_m & (bm_m >= -0.02), 11.5 + bm_m, -100.0 + bm_m)

    # 4. Axis-aligned background quadrants outside both bands (with independent quadrant phases!)
    qx, qy, qa = _rotated_lattice_points(
        B, L_gen, torch.zeros((B,), device=device),
        torch.rand((B,), device=device, generator=gen),
        torch.rand((B,), device=device, generator=gen),
        spacing_u=1.001, spacing_v=1.001,
    )
    clear_x = torch.abs(qx - u1[:, None]) - (w1[:, None] + 0.52)
    clear_y = torch.abs(qy - u2[:, None]) - (w2[:, None] + 0.52)
    in_q = (clear_x >= 0.0) & (clear_y >= 0.0)
    bm_q = _box_margin(qx, qy, qa, L_gen)
    sc_q = torch.where(
        in_q & (bm_q >= -0.02),
        10.0 + torch.clamp(bm_q, max=1.5) + torch.clamp(torch.minimum(clear_x, clear_y), max=1.5),
        torch.where((clear_x >= -0.45) & (clear_y >= -0.45) & (bm_q >= -0.15), 2.0 + torch.minimum(clear_x, clear_y) * 4.0 + bm_q * 3.0, -100.0 + bm_q),
    )

    p = _select_exact_n(
        torch.cat((bx1, bx2, mx, qx), dim=1),
        torch.cat((by1, by2, my, qy), dim=1),
        torch.cat((ba1, ba2, ma, qa), dim=1),
        torch.cat((sc1, sc2, sc_m, sc_q), dim=1),
        n=n,
        jitter_xy=0.013,
        jitter_ang=0.015,
        gen=gen,
    )
    sym = torch.randint(0, 8, (B,), device=device, generator=gen)
    p = _apply_d4_batch(p, sym)
    genomes = [
        f"mtb;m={int(mode[b])};w1={float(w1[b]):.2f};w2={float(w2[b]):.2f};a1={float(th1[b]):.2f};a2={float(th2[b]):.2f};am={float(th_miter[b]):.2f}"
        for b in range(B)
    ]
    return p, genomes


def generate_family_batch(
    family: str,
    n: int,
    L_main: float,
    B: int,
    device: torch.device,
    seed: int = 0,
    parent_layouts: Optional[Sequence[np.ndarray]] = None,
) -> Tuple[torch.Tensor, List[str]]:
    """Unified dispatcher for König + motif-mined + legacy literature families (plus `'mixed_all'`)."""
    if family == "soft_triple_konig":
        return gen_soft_triple_konig(n, L_main, B, device, seed=seed, parent_layouts=parent_layouts)
    if family == "dual_axis_konig":
        return gen_dual_axis_konig(n, L_main, B, device, seed=seed, parent_layouts=parent_layouts)
    if family == "motif_shell_peel":
        return gen_motif_shell_peel(n, L_main, B, device, seed=seed, parent_layouts=parent_layouts)
    if family == "motif_step_surgical":
        return gen_motif_step_surgical(n, L_main, B, device, seed=seed, parent_layouts=parent_layouts)
    if family == "motif_param_evolve":
        return gen_motif_param_evolve(n, L_main, B, device, seed=seed, parent_layouts=parent_layouts)
    if family == "interior_grain_junction":
        return gen_interior_grain_junction(n, L_main, B, device, seed=seed)
    if family == "kinked_corrugated_strip":
        return gen_kinked_corrugated_strip(n, L_main, B, device, seed=seed)
    if family == "bui_mcclenagan_trapezoid":
        return gen_bui_mcclenagan_trapezoid(n, L_main, B, device, seed=seed)
    if family == "mixed_angle_main_graft":
        return gen_mixed_angle_main_graft(n, L_main, B, device, seed=seed, parent_layouts=parent_layouts)
    if family == "mitered_twin_band_junction":
        return gen_mitered_twin_band_junction(n, L_main, B, device, seed=seed)
    if family in ("mixed_motif", "mixed_all"):
        pool_names = DEFAULT_ACTIVE_FAMILIES if family == "mixed_motif" else FAMILY_NAMES
        per = max(1, B // len(pool_names))
        parts_p, parts_g = [], []
        rem = B
        for i, fname in enumerate(pool_names):
            cnt = rem if i == len(pool_names) - 1 else min(per, rem)
            if cnt <= 0:
                break
            pb, gb = generate_family_batch(fname, n, L_main, cnt, device, seed=seed + 10007 * (i + 1), parent_layouts=parent_layouts)
            parts_p.append(pb)
            parts_g.extend(gb)
            rem -= cnt
        return torch.cat(parts_p, dim=0), parts_g
    raise ValueError(f"Unknown family: {family!r}. Choose from {FAMILY_NAMES + ('mixed_motif', 'mixed_all')}")
