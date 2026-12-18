"""Two-stage batched GPU relaxer (Mixed-Precision Adam + Zero-Sync Float64 PHR-ALM / Batched L-BFGS).

Engineered for high GPU utilization on Google Colab A100 (40GB VRAM, standard system RAM):
  - Auto-scales batches to ~4-16 GB VRAM on A100 40GB (`B1 = 2048..8192`, `B2 = 128..384`).
  - Zero host-device `.item()`/`.any()`/`.all()` CUDA sync stalls inside inner loops.
  - Optional automatic `torch.compile` on CUDA Ampere+ (Triton kernel fusion) with clean eager fallback.
  - Stage 2 combines zero-sync Float64 Adam-ALM (early outer iters) + branchless 2-step Batched Two-Loop
    L-BFGS (final outer iters), followed by ONE exact float64 all-pairs verification at the end.
"""
from __future__ import annotations

from dataclasses import dataclass
import importlib.util
import math
import os
import time
from typing import Callable, Dict, Optional, Tuple

import torch

from .sat_gpu import (
    bounding_extent,
    build_verlet_neighbors,
    carry_pair_multipliers,
    center_layouts,
    inflated_extent,
    phr_alm_val_grad,
    sat_penalty_val_grad,
)

_COMPILED_CACHE: Dict[str, Callable] = {}


def _has_working_triton() -> bool:
    if os.name == "nt":
        return False
    return importlib.util.find_spec("triton") is not None


def _get_kernels(device: torch.device):
    """Return `(sat_fn, alm_fn)`, using `torch.compile` on Linux CUDA Ampere+ with Triton when enabled."""
    use_compile = (
        device.type == "cuda"
        and os.environ.get("LIT_HYBRID_NO_COMPILE", "0") != "1"
        and hasattr(torch, "compile")
        and _has_working_triton()
        and torch.cuda.get_device_properties(0).major >= 8
    )
    if not use_compile:
        return sat_penalty_val_grad, phr_alm_val_grad
    if "sat" not in _COMPILED_CACHE:
        try:
            _COMPILED_CACHE["sat"] = torch.compile(sat_penalty_val_grad, dynamic=True)
            _COMPILED_CACHE["alm"] = torch.compile(phr_alm_val_grad, dynamic=True)
        except Exception:
            _COMPILED_CACHE["sat"] = sat_penalty_val_grad
            _COMPILED_CACHE["alm"] = phr_alm_val_grad
    return _COMPILED_CACHE["sat"], _COMPILED_CACHE["alm"]


@dataclass
class GPUProfile:
    name: str
    device: str
    vram_gb: float
    use_bf16: bool
    k_neighbors: int
    stage1_batch: int
    stage2_batch: int
    stage1_steps: int
    stage2_alm_outer: int
    stage2_lbfgs_iters: int
    fp64_tflops: float = 0.1
    fp32_tflops: float = 1.0
    supports_fp64: bool = True
    backend: str = "cpu"


def _estimate_cuda_tflops(name: str, cc_major: int, cc_minor: int) -> Tuple[float, float]:
    up = name.upper()
    if "H100" in up or "H200" in up or cc_major >= 9:
        return 34.0, 67.0
    if "A100" in up or (cc_major == 8 and cc_minor == 0):
        return 9.7, 19.5
    if "V100" in up or (cc_major == 7 and cc_minor == 0):
        return 7.8, 15.7
    if "L40" in up:
        return 0.71, 90.5
    if "L4" in up:
        return 0.38, 24.2
    if "T4" in up:
        return 0.25, 8.1
    if "4090" in up:
        return 1.29, 82.6
    if "4080" in up:
        return 0.76, 48.7
    if "4070" in up:
        return 0.55, 35.5
    if "3090" in up:
        return 0.56, 35.6
    return (0.50, 20.0) if cc_major >= 8 else (0.25, 8.0)


def detect_gpu_profile(n: int, device: Optional[str] = None, enable_mps: bool = False) -> GPUProfile:
    """Select high-utilization, memory-safe batch sizes for A100 / L4 / RTX 4070S / T4 / MPS / CPU."""
    mps_avail = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    if device is None:
        if torch.cuda.is_available():
            device = "cuda"
        elif enable_mps and mps_avail:
            device = "mps"
        else:
            device = "cpu"

    if device == "mps" and mps_avail:
        b1 = 1024 if n <= 150 else (512 if n <= 500 else 256)
        return GPUProfile(
            name="Apple_MPS",
            device="mps",
            vram_gb=16.0,
            use_bf16=False,
            k_neighbors=min(28, max(1, n - 1)),
            stage1_batch=b1,
            stage2_batch=min(32, b1),
            stage1_steps=250,
            stage2_alm_outer=6,
            stage2_lbfgs_iters=24,
            fp64_tflops=0.0,
            fp32_tflops=10.0,
            supports_fp64=False,
            backend="mps",
        )

    if device == "cpu" or not torch.cuda.is_available():
        b1 = 64 if n <= 60 else (32 if n <= 200 else 16)
        b2 = min(12, b1)
        return GPUProfile(
            name="CPU",
            device="cpu",
            vram_gb=0.0,
            use_bf16=False,
            k_neighbors=min(28, max(1, n - 1)),
            stage1_batch=b1,
            stage2_batch=b2,
            stage1_steps=200,
            stage2_alm_outer=6,
            stage2_lbfgs_iters=28,
            fp64_tflops=0.15,
            fp32_tflops=0.6,
            supports_fp64=True,
            backend="cpu",
        )

    props = torch.cuda.get_device_properties(0)
    vram_gb = props.total_memory / (1024 ** 3)
    cc_major, cc_minor = props.major, props.minor
    use_bf16 = cc_major >= 8  # Ampere / Ada / Hopper (A100, L4, RTX 30/40, H100)
    fp64_tf, fp32_tf = _estimate_cuda_tflops(props.name, cc_major, cc_minor)

    # Size for Colab A100 40GB (~4-16 GB peak VRAM, <4 GB host RAM, saturating SMs!)
    if vram_gb >= 36.0:
        if n <= 120:
            b1, b2, k = 8192, 384, min(28, max(1, n - 1))
        elif n <= 300:
            b1, b2, k = 4096, 256, min(28, max(1, n - 1))
        elif n <= 600:
            b1, b2, k = 3072, 192, 32
        else:
            b1, b2, k = 2048, 128, 32
        steps1, outer2, iters2 = 300, 7, 30
    elif vram_gb >= 20.0:  # L4 24GB / RTX 3090/4090 24GB
        if n <= 150:
            b1, b2, k = 4096, 192, min(28, max(1, n - 1))
        elif n <= 500:
            b1, b2, k = 2048, 128, 32
        else:
            b1, b2, k = 1024, 96, 32
        steps1, outer2, iters2 = 280, 7, 28
    elif use_bf16 and vram_gb >= 11.0:  # Desktop Ada/Ampere 12-16GB (e.g. RTX 4070 SUPER 12GB)
        if n <= 150:
            b1, b2, k = 3072, 96, min(28, max(1, n - 1))
        elif n <= 500:
            b1, b2, k = 1536, 64, 32
        else:
            b1, b2, k = 768, 48, 32
        steps1, outer2, iters2 = 280, 6, 24
    else:  # T4 16GB / smaller GPUs
        if n <= 150:
            b1, b2, k = 2048, 128, min(28, max(1, n - 1))
        elif n <= 500:
            b1, b2, k = 1024, 96, 32
        else:
            b1, b2, k = 512, 64, 32
        steps1, outer2, iters2 = 260, 6, 24

    return GPUProfile(
        name=props.name,
        device="cuda",
        vram_gb=round(vram_gb, 1),
        use_bf16=use_bf16,
        k_neighbors=k,
        stage1_batch=b1,
        stage2_batch=b2,
        stage1_steps=steps1,
        stage2_alm_outer=outer2,
        stage2_lbfgs_iters=iters2,
        fp64_tflops=fp64_tf,
        fp32_tflops=fp32_tf,
        supports_fp64=True,
        backend="cuda",
    )


@torch.no_grad()
def stage1_mixed_adam(
    p_init: torch.Tensor,
    L_target: torch.Tensor,
    steps: int = 300,
    lr_xy: float = 0.048,
    lr_ang: float = 0.065,
    k_neighbors: int = 28,
    rebuild_every: int = 20,
    use_bf16: bool = False,
    shrink_schedule: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Stage 1 broad exploration: zero-sync vectorized batched Adam with Verlet rebuilds."""
    p = center_layouts(p_init.to(torch.float32)).clone()
    B, n, _ = p.shape
    device = p.device
    L_tgt = L_target.to(device=device, dtype=torch.float32)
    sat_fn, _ = _get_kernels(device)

    if shrink_schedule:
        ext0 = bounding_extent(p)
        # Preserve shrunken wall locks on compact König / motif seeds (ext0 <= L_tgt * 1.003)
        # instead of inflating L_start by +1.5% and blowing open contact seams!
        L_start = torch.where(
            ext0 <= L_tgt * 1.003,
            torch.maximum(L_tgt, ext0),
            torch.maximum(L_tgt * 1.015, ext0 * 0.995),
        )
    else:
        L_start = L_tgt
    ramp_steps = max(1, int(0.45 * steps))

    m1 = torch.zeros_like(p)
    v2 = torch.zeros_like(p)
    beta1, beta2, adam_eps = 0.88, 0.99, 1e-8
    lr_scale = torch.tensor([lr_xy, lr_xy, lr_ang], dtype=torch.float32, device=device).view(1, 1, 3)

    compute_dtype = torch.bfloat16 if (use_bf16 and device.type == "cuda") else torch.float32
    nbr_idx, _ = build_verlet_neighbors(p[..., :2], k_max=k_neighbors)

    energy = torch.zeros((B,), dtype=torch.float32, device=device)
    max_viol = torch.zeros((B,), dtype=torch.float32, device=device)
    f32_switch = int(0.75 * steps)

    for t in range(1, steps + 1):
        if t > 1 and (t - 1) % rebuild_every == 0:
            nbr_idx, _ = build_verlet_neighbors(p[..., :2], k_max=k_neighbors)

        if shrink_schedule and t <= ramp_steps:
            frac = t / ramp_steps
            L_cur = L_start + (L_tgt - L_start) * frac
        else:
            L_cur = L_tgt

        step_cdtype = compute_dtype if t <= f32_switch else torch.float32
        energy, grad_p, _, max_viol = sat_fn(
            p, L_cur, nbr_idx, 1e-7, 1.0, 1.0, step_cdtype
        )
        grad_p = torch.clamp(grad_p, -10.0, 10.0)

        m1.mul_(beta1).add_(grad_p, alpha=1.0 - beta1)
        v2.mul_(beta2).addcmul_(grad_p, grad_p, value=1.0 - beta2)
        bc1 = 1.0 - beta1 ** t
        bc2 = 1.0 - beta2 ** t

        cos_mult = 0.06 + 0.94 * 0.5 * (1.0 + math.cos(math.pi * (t - 1) / max(1, steps - 1)))
        step_size = (cos_mult / bc1) * lr_scale
        denom = (v2 / bc2).sqrt_().add_(adam_eps)
        p.sub_(step_size * (m1 / denom))

        if t % 64 == 0:
            p = center_layouts(p)

    nbr_idx, _ = build_verlet_neighbors(p[..., :2], k_max=k_neighbors)
    energy, _, _, max_viol = sat_fn(p, L_tgt, nbr_idx, 1e-8, 1.0, 1.0, torch.float32)
    return center_layouts(p), energy, max_viol


@torch.no_grad()
def _batched_adam_alm_inner(
    z: torch.Tensor,
    nbr_idx: torch.Tensor,
    lam_wx: torch.Tensor,
    lam_wy: torch.Tensor,
    lam_pair: torch.Tensor,
    rho: torch.Tensor,
    alm_fn: Callable,
    steps: int = 32,
    lr_xy: float = 0.008,
    lr_ang: float = 0.012,
    lr_L: float = 0.004,
) -> torch.Tensor:
    """Zero-sync Float64 Batched Adam for early outer ALM iterations (1 eval/step, no line search)."""
    B, D = z.shape
    n = (D - 1) // 3
    device = z.device
    dtype = z.dtype

    m1 = torch.zeros_like(z)
    v2 = torch.zeros_like(z)
    lr_vec = torch.empty((1, D), dtype=dtype, device=device)
    lr_vec[0, 0 : 3 * n : 3] = lr_xy
    lr_vec[0, 1 : 3 * n : 3] = lr_xy
    lr_vec[0, 2 : 3 * n : 3] = lr_ang
    lr_vec[0, -1] = lr_L

    beta1, beta2, eps = 0.85, 0.98, 1e-12
    for t in range(1, steps + 1):
        pv = z[:, :-1].view(B, n, 3)
        Lv = z[:, -1]
        _, gp, gL, _, _, _ = alm_fn(pv, Lv, nbr_idx, lam_wx, lam_wy, lam_pair, rho)
        g = torch.cat((gp.reshape(B, 3 * n), gL[:, None]), dim=1)
        g = torch.clamp(g, -200.0, 200.0)
        m1.mul_(beta1).add_(g, alpha=1.0 - beta1)
        v2.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
        bc1 = 1.0 - beta1 ** t
        bc2 = 1.0 - beta2 ** t
        cos_m = 0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * (t - 1) / max(1, steps - 1)))
        denom = (v2 / bc2).sqrt_().add_(eps)
        z = z - (cos_m / bc1) * lr_vec * (m1 / denom)
    return z


@torch.no_grad()
def _batched_lbfgs_alm_inner(
    z: torch.Tensor,
    nbr_idx: torch.Tensor,
    lam_wx: torch.Tensor,
    lam_wy: torch.Tensor,
    lam_pair: torch.Tensor,
    rho: torch.Tensor,
    alm_fn: Callable,
    max_iters: int = 30,
    history_size: int = 8,
) -> torch.Tensor:
    """Zero-sync per-layout batched two-loop L-BFGS with branchless 2-step Armijo backtracking.

    ZERO `.item()`, `.any()`, or `.all()` host-device sync calls inside the loop so an A100
    executes the entire L-BFGS solve asynchronously at full SM utilization!
    """
    B, D = z.shape
    n = (D - 1) // 3
    device = z.device
    dtype = z.dtype

    def eval_fn(zv: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        pv = zv[:, :-1].view(B, n, 3)
        Lv = zv[:, -1]
        obj, gp, gL, _, _, _ = alm_fn(pv, Lv, nbr_idx, lam_wx, lam_wy, lam_pair, rho)
        gv = torch.cat((gp.reshape(B, 3 * n), gL[:, None]), dim=1)
        return obj, gv

    f, g = eval_fn(z)
    S = torch.zeros((B, history_size, D), dtype=dtype, device=device)
    Y = torch.zeros((B, history_size, D), dtype=dtype, device=device)
    R = torch.zeros((B, history_size), dtype=dtype, device=device)
    count = 0
    head = 0

    for _ in range(max_iters):
        gnorm = torch.linalg.vector_norm(g, dim=1)

        # Two-loop recursion batched over B
        q = g.clone()
        m_cur = min(count, history_size)
        alphas = []
        order = [(head - 1 - k) % history_size for k in range(m_cur)]

        for slot in order:
            s_k = S[:, slot, :]
            y_k = Y[:, slot, :]
            r_k = R[:, slot]
            a_k = r_k * (s_k * q).sum(dim=1)
            alphas.append(a_k)
            q = q - a_k[:, None] * y_k

        if m_cur > 0:
            last = order[0]
            sy = (S[:, last, :] * Y[:, last, :]).sum(dim=1)
            yy = (Y[:, last, :] * Y[:, last, :]).sum(dim=1)
            gamma = torch.where(
                yy > 1e-30,
                torch.clamp(sy / torch.clamp(yy, min=1e-30), 1e-6, 1e3),
                torch.ones_like(yy),
            )
            r_vec = gamma[:, None] * q
        else:
            r_vec = (0.05 / torch.clamp(gnorm, min=1.0))[:, None] * q

        for slot, a_k in zip(reversed(order), reversed(alphas)):
            s_k = S[:, slot, :]
            y_k = Y[:, slot, :]
            r_k = R[:, slot]
            b_k = r_k * (y_k * r_vec).sum(dim=1)
            r_vec = r_vec + (a_k - b_k)[:, None] * s_k

        direction = -r_vec
        dg = (direction * g).sum(dim=1)
        bad_dir = dg >= -1e-20
        sd = -g / torch.clamp(gnorm[:, None], min=1.0)
        direction = torch.where(bad_dir[:, None], sd, direction)
        dg = (direction * g).sum(dim=1)

        # Cap single-step displacement per coordinate to stay within Verlet skin
        max_comp = direction[:, :-1].abs().amax(dim=1)
        cap = torch.where(max_comp > 0.20, 0.20 / torch.clamp(max_comp, min=1e-12), torch.ones_like(max_comp))
        direction = direction * cap[:, None]
        dg = dg * cap

        # Branchless 2-point Armijo backtracking (alpha = 1.0, then 0.25) -> ZERO host syncs!
        z1 = z + direction
        f1, g1 = eval_fn(z1)
        ok1 = torch.isfinite(f1) & (f1 <= f + 1e-4 * dg)

        z2 = z + 0.25 * direction
        f2, g2 = eval_fn(z2)
        ok2 = (~ok1) & torch.isfinite(f2) & (f2 <= f + 2.5e-5 * dg)

        # Pick z1 if ok1, else z2 if ok2, else hold z (no regression)
        z_new = torch.where(ok1[:, None], z1, torch.where(ok2[:, None], z2, z))
        f_new = torch.where(ok1, f1, torch.where(ok2, f2, f))
        g_new = torch.where(ok1[:, None], g1, torch.where(ok2[:, None], g2, g))
        accepted = ok1 | ok2

        s_vec = z_new - z
        y_vec = g_new - g
        sy = (s_vec * y_vec).sum(dim=1)
        valid_curv = accepted & (sy > 1e-18)

        S[:, head, :] = torch.where(valid_curv[:, None], s_vec, torch.zeros_like(s_vec))
        Y[:, head, :] = torch.where(valid_curv[:, None], y_vec, torch.zeros_like(y_vec))
        R[:, head] = torch.where(valid_curv, 1.0 / torch.clamp(sy, min=1e-30), torch.zeros_like(sy))
        head = (head + 1) % history_size
        count += 1

        z, f, g = z_new, f_new, g_new

    return z


@torch.no_grad()
def stage2_float64_alm(
    p_init: torch.Tensor,
    L_ref: float,
    outer_iters: int = 7,
    inner_lbfgs_iters: int = 30,
    k_neighbors: int = 28,
    rho_init: float = 350.0,
    rho_mult: float = 3.5,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Stage 2 Float64 PHR-ALM: fast zero-sync Adam-ALM early + branchless L-BFGS-ALM late.

    Runs exact float64 all-pairs `inflated_extent` ONCE at completion (on both the tracked
    best Verlet-inflated state and the final state), eliminating inner-loop `torch.where` syncs.
    """
    p = center_layouts(p_init.to(torch.float64)).clone()
    B, n, _ = p.shape
    device = p.device
    _, alm_fn = _get_kernels(device)

    L_cur = torch.minimum(bounding_extent(p), torch.full((B,), float(L_ref), dtype=torch.float64, device=device))
    z = torch.cat((p.reshape(B, 3 * n), L_cur[:, None]), dim=1)

    nbr_idx, _ = build_verlet_neighbors(p[..., :2], k_max=k_neighbors)
    K = nbr_idx.shape[2]
    lam_wx = torch.zeros((B, n), dtype=torch.float64, device=device)
    lam_wy = torch.zeros((B, n), dtype=torch.float64, device=device)
    lam_pair = torch.zeros((B, n, K), dtype=torch.float64, device=device)
    rho = torch.full((B,), float(rho_init), dtype=torch.float64, device=device)

    # Track initial Verlet-inflated quality BEFORE step 1 so Stage 2 never degrades a tight König/Stage-1 seed,
    # and use pure L-BFGS (skipping 8mm Adam kicks) whenever initial max_ov is already < 0.025!
    _, _, _, _, _, ov0 = alm_fn(p, L_cur, nbr_idx, lam_wx, lam_wy, lam_pair, rho)
    max_ov0 = torch.clamp(ov0.amax(dim=(1, 2)), min=0.0) if K > 0 else torch.zeros((B,), dtype=torch.float64, device=device)
    ext0 = bounding_extent(p)
    best_v_L = torch.where(
        max_ov0 < 0.4,
        ext0 * (1.0 + 1e-12) / torch.clamp(1.0 - max_ov0, min=0.2),
        torch.full_like(ext0, float("inf")),
    )
    best_v_p = p.clone()
    need_adam_warmup = bool((max_ov0 > 0.025).any().item()) if B > 0 else False
    adam_outers = max(1, outer_iters // 3) if need_adam_warmup else 0

    for outer in range(outer_iters):
        if outer < adam_outers:
            z = _batched_adam_alm_inner(
                z, nbr_idx, lam_wx, lam_wy, lam_pair, rho, alm_fn,
                steps=max(24, inner_lbfgs_iters),
            )
        else:
            z = _batched_lbfgs_alm_inner(
                z, nbr_idx, lam_wx, lam_wy, lam_pair, rho, alm_fn,
                max_iters=inner_lbfgs_iters, history_size=8,
            )

        p_cur = z[:, :-1].view(B, n, 3)
        L_v = z[:, -1]

        _, _, _, vx, vy, ov_signed = alm_fn(p_cur, L_v, nbr_idx, lam_wx, lam_wy, lam_pair, rho)
        lam_wx = torch.clamp(lam_wx + rho[:, None] * vx, 0.0, 1e6)
        lam_wy = torch.clamp(lam_wy + rho[:, None] * vy, 0.0, 1e6)
        if K > 0:
            lam_pair = torch.clamp(lam_pair + rho[:, None, None] * ov_signed, 0.0, 1e6)
            max_ov = torch.clamp(ov_signed.amax(dim=(1, 2)), min=0.0)
        else:
            max_ov = torch.zeros((B,), dtype=torch.float64, device=device)

        # Zero-sync Verlet-inflated tracking inside outer loop
        ext_cur = bounding_extent(p_cur)
        est_L = torch.where(max_ov < 0.4, ext_cur * (1.0 + 1e-12) / torch.clamp(1.0 - max_ov, min=0.2), torch.full_like(ext_cur, float("inf")))
        better = est_L < best_v_L
        best_v_L = torch.where(better, est_L, best_v_L)
        best_v_p = torch.where(better[:, None, None], p_cur, best_v_p)

        p_centered = center_layouts(p_cur)
        z = torch.cat((p_centered.reshape(B, 3 * n), L_v[:, None]), dim=1)
        if outer + 1 < outer_iters:
            new_nbr, _ = build_verlet_neighbors(p_centered[..., :2], k_max=k_neighbors)
            lam_pair = carry_pair_multipliers(nbr_idx, lam_pair, new_nbr)
            nbr_idx = new_nbr
            rho = torch.clamp(rho * rho_mult, max=5e6)

    # Exact float64 all-pairs verification ONCE on both tracked-best and final states!
    L_a, gap_a, p_a = inflated_extent(best_v_p)
    L_b, gap_b, p_b = inflated_extent(z[:, :-1].view(B, n, 3))
    pick_b = L_b < L_a
    best_L = torch.where(pick_b, L_b, L_a)
    best_gap = torch.where(pick_b, gap_b, gap_a)
    best_p = torch.where(pick_b[:, None, None], p_b, p_a)
    return best_p, best_L, best_gap


@torch.no_grad()
def relax_batch_two_stage(
    p_batch: torch.Tensor,
    L_main: float,
    profile: Optional[GPUProfile] = None,
    target_deltas: Tuple[float, ...] = (0.0005, 0.002, 0.006, 0.015, 0.03),
    top_k_stage2: Optional[int] = None,
) -> Dict[str, object]:
    """Full GPU two-stage relaxation pipeline on a batch `(B, n, 3)` of candidates."""
    t0 = time.perf_counter()
    B, n, _ = p_batch.shape
    if profile is None:
        profile = detect_gpu_profile(n, device=str(p_batch.device))
    device = torch.device(profile.device)
    p_dev = p_batch.to(device=device, dtype=torch.float32)

    deltas = torch.tensor(target_deltas, dtype=torch.float32, device=device)
    L_lb = math.sqrt(n) + 1e-5
    L_targets = torch.clamp(L_main - deltas[torch.arange(B, device=device) % len(deltas)], min=L_lb)

    t_s1 = time.perf_counter()
    p_s1, e_s1, mv_s1 = stage1_mixed_adam(
        p_dev,
        L_targets,
        steps=profile.stage1_steps,
        k_neighbors=profile.k_neighbors,
        use_bf16=profile.use_bf16,
        shrink_schedule=True,
    )
    if device.type == "cuda":
        torch.cuda.synchronize()
    s1_sec = time.perf_counter() - t_s1

    ext_s1 = bounding_extent(p_s1)
    est_inf = ext_s1 / torch.clamp(1.0 - mv_s1, min=0.2)
    b2 = min(B, top_k_stage2 if top_k_stage2 is not None else profile.stage2_batch)
    half = max(1, b2 // 2)
    idx_inf = torch.argsort(est_inf)[:half]
    idx_eng = torch.argsort(e_s1)[:b2]
    seen = set()
    pick_list = []
    for idx in torch.cat((idx_inf, idx_eng)).tolist():
        if idx not in seen:
            seen.add(idx)
            pick_list.append(idx)
            if len(pick_list) >= b2:
                break
    pick = torch.tensor(pick_list, dtype=torch.long, device=device)

    t_s2 = time.perf_counter()
    p_s2, L_s2, gap_s2 = stage2_float64_alm(
        p_s1[pick],
        L_ref=L_main,
        outer_iters=profile.stage2_alm_outer,
        inner_lbfgs_iters=profile.stage2_lbfgs_iters,
        k_neighbors=profile.k_neighbors,
    )
    if device.type == "cuda":
        torch.cuda.synchronize()
    s2_sec = time.perf_counter() - t_s2

    order = torch.argsort(L_s2)
    p_sorted = p_s2[order]
    L_sorted = L_s2[order]
    gap_sorted = gap_s2[order]
    orig_indices = pick[order]

    total_sec = time.perf_counter() - t0
    return {
        "p_top": p_sorted.cpu().numpy(),
        "L_top": L_sorted.cpu().numpy(),
        "gap_top": gap_sorted.cpu().numpy(),
        "orig_indices": orig_indices.cpu().numpy(),
        "stage1_min_viol": float(mv_s1.min().item()),
        "stage1_min_energy": float(e_s1.min().item()),
        "stage1_sec": s1_sec,
        "stage2_sec": s2_sec,
        "gpu_sec": s1_sec + s2_sec,
        "total_sec": total_sec,
        "batch_size": B,
        "stage2_size": int(len(pick)),
        "gpu_layouts_per_sec": B / max(s1_sec + s2_sec, 1e-6),
        "throughput_layouts_per_sec": B / max(total_sec, 1e-6),
    }


@torch.no_grad()
def fanout_seed_pack(
    seed_pack: "torch.Tensor | object",
    target_B: int,
    device: torch.device,
    seed: int = 0,
) -> torch.Tensor:
    """Expand a `(K, n, 3)` CPU structural seed pack into `(target_B, n, 3)` on GPU/MPS/CPU.

    Preserves the first `min(K, target_B)` unperturbed layouts verbatim, then tiles the pack
    with multi-scale coordinate/angle perturbations and D4 symmetries so Stage 1 explores
    around high-value structural basins at full SM utilization.
    """
    import numpy as np

    if isinstance(seed_pack, np.ndarray):
        base = torch.from_numpy(np.ascontiguousarray(seed_pack, dtype=np.float32)).to(device=device)
    else:
        base = seed_pack.to(device=device, dtype=torch.float32)

    if base.ndim == 2:
        base = base.unsqueeze(0)
    K, n, _ = base.shape
    if target_B <= K:
        return center_layouts(base[:target_B].clone())

    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed) & 0x7FFFFFFF)

    rem = target_B - K
    idx = torch.arange(rem, device=device) % K
    tiled = base[idx].clone()

    # Multi-scale perturbation tiers across replicas (tier 0-1 preserve delicate König contact seams)
    tier = (torch.arange(rem, device=device) // max(1, K)) % 4
    sig_xy = torch.tensor([0.0006, 0.0025, 0.0080, 0.0180], dtype=torch.float32, device=device)[tier].view(rem, 1, 1)
    sig_ang = torch.tensor([0.0008, 0.0032, 0.0100, 0.0240], dtype=torch.float32, device=device)[tier].view(rem, 1, 1)

    noise_xy = torch.randn((rem, n, 2), dtype=torch.float32, device=device, generator=gen) * sig_xy
    noise_a = torch.randn((rem, n, 1), dtype=torch.float32, device=device, generator=gen) * sig_ang
    tiled[..., :2].add_(noise_xy)
    tiled[..., 2:3].add_(noise_a)

    # Random D4 reflections/rotations
    flip_x = (torch.randint(0, 2, (rem, 1), device=device, generator=gen) * 2 - 1).to(torch.float32)
    tiled[..., 0].mul_(flip_x)
    tiled[..., 2] = torch.where(flip_x < 0, -tiled[..., 2], tiled[..., 2])
    rot90 = torch.randint(0, 2, (rem,), device=device, generator=gen) == 1
    if rot90.any():
        x_old = tiled[..., 0].clone()
        y_old = tiled[..., 1].clone()
        tiled[..., 0] = torch.where(rot90[:, None], -y_old, x_old)
        tiled[..., 1] = torch.where(rot90[:, None], x_old, y_old)
        tiled[..., 2] = torch.where(rot90[:, None], tiled[..., 2] + (math.pi * 0.5), tiled[..., 2])

    return center_layouts(torch.cat((base, tiled), dim=0))


@torch.no_grad()
def relax_stage1_only(
    p_batch: torch.Tensor,
    L_ref: float,
    profile: Optional[GPUProfile] = None,
    top_k: Optional[int] = None,
    target_deltas: Tuple[float, ...] = (0.0005, 0.002, 0.006, 0.015, 0.03),
) -> Dict[str, object]:
    """Run ONLY Stage 1 (BF16/FP32) batched relaxation + exact float64 inflation on top_k survivors."""
    B, n, _ = p_batch.shape
    if profile is None:
        profile = detect_gpu_profile(n, device=str(p_batch.device))
    device = torch.device(profile.device)
    p_dev = p_batch.to(device=device, dtype=torch.float32)

    deltas = torch.tensor(target_deltas, dtype=torch.float32, device=device)
    L_lb = math.sqrt(n) + 1e-5
    L_targets = torch.clamp(float(L_ref) - deltas[torch.arange(B, device=device) % len(deltas)], min=L_lb)

    t_s1 = time.perf_counter()
    p_s1, e_s1, mv_s1 = stage1_mixed_adam(
        p_dev,
        L_targets,
        steps=profile.stage1_steps,
        k_neighbors=profile.k_neighbors,
        use_bf16=profile.use_bf16,
        shrink_schedule=True,
    )
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps" and hasattr(torch, "mps"):
        torch.mps.synchronize()
    s1_sec = time.perf_counter() - t_s1

    ext_s1 = bounding_extent(p_s1)
    est_inf = ext_s1 / torch.clamp(1.0 - mv_s1, min=0.2)
    k_out = min(B, top_k if top_k is not None else max(32, min(96, profile.stage2_batch)))
    half = max(1, k_out // 2)
    idx_inf = torch.argsort(est_inf)[:half]
    idx_eng = torch.argsort(e_s1)[:k_out]
    seen = set()
    pick_list = []
    for idx in torch.cat((idx_inf, idx_eng)).tolist():
        if idx not in seen:
            seen.add(idx)
            pick_list.append(idx)
            if len(pick_list) >= k_out:
                break
    pick = torch.tensor(pick_list, dtype=torch.long, device=device)

    # Exact float64 all-pairs verification on top_k (run on CPU if MPS since MPS lacks float64)
    p_sel = p_s1[pick]
    if device.type == "mps":
        p_sel_f64 = p_sel.cpu().to(torch.float64)
    else:
        p_sel_f64 = p_sel.to(torch.float64)
    L_inf, gap_inf, p_inf = inflated_extent(p_sel_f64)
    # Keep uninflated Stage-1 coordinates when residual overlap is localized/soft (gap >= -0.045)
    # so downstream Stage-2 PHR-ALM resolves seam contacts locally without +1..4% radial blowup,
    # while still ranking and reporting the honest zero-overlap upper bound `L_inf`!
    p_centered_f64 = center_layouts(p_sel_f64)
    keep_tight = (gap_inf >= -0.045)[:, None, None]
    p_for_stage2 = torch.where(keep_tight, p_centered_f64, p_inf)
    order = torch.argsort(L_inf)

    return {
        "p_top": p_for_stage2[order].cpu().numpy(),
        "L_top": L_inf[order].cpu().numpy(),
        "gap_top": gap_inf[order].cpu().numpy(),
        "orig_indices": pick.cpu()[order.cpu()].numpy(),
        "stage1_sec": s1_sec,
        "batch_size": B,
        "top_k": int(len(pick)),
        "gpu_layouts_per_sec": B / max(s1_sec, 1e-6),
    }


@torch.no_grad()
def relax_stage2_only(
    p_candidates: torch.Tensor,
    L_ref: float,
    profile: Optional[GPUProfile] = None,
) -> Dict[str, object]:
    """Run ONLY Stage 2 Float64 PHR-ALM + batched L-BFGS on aggregated Stage-1 survivors."""
    B, n, _ = p_candidates.shape
    if profile is None:
        profile = detect_gpu_profile(n, device=str(p_candidates.device))
    # Never attempt float64 on MPS; run on CUDA or CPU
    target_dev = "cpu" if profile.device == "mps" else profile.device
    device = torch.device(target_dev)

    t_s2 = time.perf_counter()
    p_s2, L_s2, gap_s2 = stage2_float64_alm(
        p_candidates.to(device=device, dtype=torch.float64),
        L_ref=float(L_ref),
        outer_iters=profile.stage2_alm_outer,
        inner_lbfgs_iters=profile.stage2_lbfgs_iters,
        k_neighbors=min(profile.k_neighbors, max(1, n - 1)),
    )
    if device.type == "cuda":
        torch.cuda.synchronize()
    s2_sec = time.perf_counter() - t_s2

    order = torch.argsort(L_s2)
    return {
        "p_top": p_s2[order].cpu().numpy(),
        "L_top": L_s2[order].cpu().numpy(),
        "gap_top": gap_s2[order].cpu().numpy(),
        "orig_indices": order.cpu().numpy(),
        "stage2_sec": s2_sec,
        "batch_size": B,
        "gpu_layouts_per_sec": B / max(s2_sec, 1e-6),
    }
