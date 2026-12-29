"""Unified FamilyForge v3 heterogeneous worker CLI (Colab GPUs, Desktop GPU+CPU, Macs).

Matches every machine's hardware to its highest-leverage solver stages with zero wasted work:
  - High-FP64 GPUs (A100/V100/H100): `squeeze_refine` (Stage 2 FP64 PHR-ALM/L-BFGS) + `squeeze_broad`
  - FP32/BF16 GPUs (L4, T4, RTX 4070S): `squeeze_broad` (Stage 1 Adam/Verlet) + automatic FP64 fallback
  - Multi-core CPUs (Desktop Ryzen 9950X, Apple Silicon Macs): `close_certify` (ALM + HiGHS LP +
    official dual-transport certification) + `family_search` (5 families + 2-elite seam crossover)
  - Optional Mac MPS (`--enable-mps`): adds FP32 `squeeze_broad` alongside the CPU worker pool.

Features:
  - Continuous background `/api/v3/sync` mirror (live `best_L[n]`, shared elites, global closed basins)
  - Verified gzip transfers and in-memory reuse of current elite parents
  - Double-buffered GPU prefetch & async upload so GPUs stay ~95-100% utilized
  - GIL-free `spawn` ProcessPoolExecutor (`OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`) for CPU cores
  - Graceful `SIGINT`/`SIGTERM` lease release (`/api/v3/release`) for instant <100ms requeue on stop
"""
from __future__ import annotations

import argparse
from concurrent.futures import Future, ProcessPoolExecutor, ThreadPoolExecutor
import hashlib
import math
import multiprocessing as mp_proc
import os
from pathlib import Path
import platform
import signal
import socket
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np

from .certify import DEFAULT_BASELINE_CSV, certify_single_candidate, measure_main_limits
from .checkpoint import CheckpointManager
from .close_cpu import hybrid_close_candidate
from .forge_v3_client import (
    FamilyForgeV3Client,
    V3LeaseHeartbeater,
    decode_f32_pack,
    decode_f64_layout,
    encode_f32_pack,
    encode_f64_layout,
)
from .motif_miner import MOTIF_FAMILY_NAMES, rank_trend_anomaly_targets
from .konig_splice import KONIG_FAMILY_NAMES
from .targets import load_main_layouts, rank_structural_targets

STAGE_FAMILY_SEARCH = "family_search"
STAGE_SQUEEZE_BROAD = "squeeze_broad"
STAGE_SQUEEZE_REFINE = "squeeze_refine"
STAGE_CLOSE_CERTIFY = "close_certify"
ALL_STAGES = (STAGE_FAMILY_SEARCH, STAGE_SQUEEZE_BROAD, STAGE_SQUEEZE_REFINE, STAGE_CLOSE_CERTIFY)


def layout_basin_hash_np(p_np: np.ndarray) -> str:
    """Pure-NumPy D4-invariant fingerprint (bit-identical to `sat_gpu.layout_basin_hash`)."""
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


def _has_torch() -> bool:
    try:
        import torch  # noqa: F401
        return True
    except Exception:
        return False


def _init_cpu_subproc() -> None:
    """Initializer for spawned CPU worker processes: force single-threaded BLAS/OpenMP/PyTorch."""
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    try:
        import torch
        torch.set_num_threads(1)
    except Exception:
        pass


def _cpu_exec_close_one(
    n: int,
    p_cand: np.ndarray,
    L_ref: float,
    L_main: float,
    merged_csv_str: str,
    budget_sec: float,
) -> Dict[str, Any]:
    """Subprocess entrypoint: run exact CPU PHR-ALM + HiGHS-LP close + official dual-certify."""
    cl = hybrid_close_candidate(p_cand, L_main=L_ref, time_budget_sec=budget_sec)
    p_best = cl["p_best"]
    L_best = float(cl["L_best"])
    h_best = layout_basin_hash_np(p_best)

    cert_rep = None
    merged_path = Path(merged_csv_str) if merged_csv_str else None
    if merged_path is not None and merged_path.exists() and L_best < L_main - 1e-10:
        try:
            limits = measure_main_limits(n, merged_path)
            cert_rep = certify_single_candidate(n, p_best, merged_csv=merged_path, main_limits=limits)
        except Exception as exc:
            cert_rep = {"certified": False, "beats_main": False, "error": str(exc)}

    return {
        "p_best": p_best,
        "L_best": L_best,
        "min_gap": float(cl["min_gap"]),
        "graph_hash": h_best,
        "elapsed_sec": float(cl["elapsed_sec"]),
        "certified_report": cert_rep,
    }


def _cpu_exec_family_search(
    n: int,
    family: str,
    L_main: float,
    best_L: float,
    seed: int,
    pack_size: int,
    parents: List[np.ndarray],
    known_basins: Set[str],
) -> Dict[str, Any]:
    """Subprocess entrypoint: CPU structural family generation + crossover + fast pre-screen."""
    from .family_search import run_cpu_family_search

    return run_cpu_family_search(
        n=n,
        family=family,
        L_main=L_main,
        best_L=(best_L if best_L > 0 else None),
        seed=seed,
        pack_size=pack_size,
        parent_layouts=parents,
        known_basins=known_basins,
    )


def resolve_worker_plan(
    role_arg: str = "auto",
    device_override: Optional[str] = None,
    cpu_workers_arg: Optional[int] = None,
    enable_mps: bool = False,
) -> Dict[str, Any]:
    """Determine optimal GPU capabilities and CPU worker pool size for this machine."""
    cores = os.cpu_count() or 2
    torch_ok = _has_torch()
    gpu_prof = None
    gpu_roles: List[str] = []
    cpu_roles: List[str] = []

    if torch_ok:
        from .relax_gpu import detect_gpu_profile
        prof = detect_gpu_profile(200, device=device_override, enable_mps=enable_mps)
        if prof.backend in ("cuda", "mps"):
            gpu_prof = prof

    role_norm = role_arg.strip().lower()
    explicit_stages = [s.strip() for s in role_norm.split(",") if s.strip() in ALL_STAGES]

    if explicit_stages:
        for st in explicit_stages:
            if st in (STAGE_SQUEEZE_BROAD, STAGE_SQUEEZE_REFINE):
                if st == STAGE_SQUEEZE_REFINE and gpu_prof is not None and not gpu_prof.supports_fp64:
                    continue
                gpu_roles.append(st)
            else:
                if st == STAGE_FAMILY_SEARCH and not torch_ok:
                    continue
                cpu_roles.append(st)
        if gpu_roles and gpu_prof is None and torch_ok:
            from .relax_gpu import detect_gpu_profile
            gpu_prof = detect_gpu_profile(200, device="cpu")
    elif role_norm == "gpu":
        if gpu_prof is None:
            raise RuntimeError("--role gpu requested, but no CUDA (or --enable-mps) GPU detected.")
        if gpu_prof.backend == "mps":
            gpu_roles = [STAGE_SQUEEZE_BROAD]
        elif gpu_prof.fp64_tflops >= 2.5:
            gpu_roles = [STAGE_SQUEEZE_REFINE, STAGE_SQUEEZE_BROAD]
        else:
            gpu_roles = [STAGE_SQUEEZE_BROAD, STAGE_SQUEEZE_REFINE]
    elif role_norm == "cpu":
        gpu_prof = None
        cpu_roles = [STAGE_CLOSE_CERTIFY, STAGE_FAMILY_SEARCH] if torch_ok else [STAGE_CLOSE_CERTIFY]
    elif role_norm == "hybrid":
        if gpu_prof is None:
            raise RuntimeError(
                "--role hybrid requested, but active Python has no CUDA (or --enable-mps) GPU "
                "(check `python -c 'import torch; print(torch.__version__, torch.cuda.is_available())'`). "
                "Use a CUDA PyTorch environment, or pass --role cpu / --role auto."
            )
        if gpu_prof.backend == "mps":
            gpu_roles = [STAGE_SQUEEZE_BROAD]
        elif gpu_prof.fp64_tflops >= 2.5:
            gpu_roles = [STAGE_SQUEEZE_REFINE, STAGE_SQUEEZE_BROAD]
        else:
            gpu_roles = [STAGE_SQUEEZE_BROAD, STAGE_SQUEEZE_REFINE]
        cpu_roles = [STAGE_CLOSE_CERTIFY, STAGE_FAMILY_SEARCH] if torch_ok else [STAGE_CLOSE_CERTIFY]
    else:  # "auto"
        if gpu_prof is not None:
            if gpu_prof.backend == "mps":
                gpu_roles = [STAGE_SQUEEZE_BROAD]
            elif gpu_prof.fp64_tflops >= 2.5:
                gpu_roles = [STAGE_SQUEEZE_REFINE, STAGE_SQUEEZE_BROAD]
            else:
                gpu_roles = [STAGE_SQUEEZE_BROAD, STAGE_SQUEEZE_REFINE]
        cpu_roles = [STAGE_CLOSE_CERTIFY, STAGE_FAMILY_SEARCH] if torch_ok else [STAGE_CLOSE_CERTIFY]

    if cpu_workers_arg is not None:
        n_cpu = max(0, int(cpu_workers_arg))
    elif not cpu_roles:
        n_cpu = 0
    elif gpu_roles:
        # Hybrid machine: reserve 2-4 threads for GPU driver/prefetch; use remaining cores on desktops!
        if cores >= 12:
            n_cpu = max(2, cores - 4)
        elif cores >= 4:
            n_cpu = max(1, min(2, cores // 2))
        else:
            n_cpu = 1
    else:
        # Dedicated CPU / Mac machine
        n_cpu = max(1, cores - 2) if cores >= 6 else max(1, cores)

    if n_cpu == 0:
        cpu_roles = []

    dev_label = (
        gpu_prof.name.replace(" ", "_")
        if gpu_prof is not None
        else f"{platform.system()}_{platform.machine()}_{cores}c"
    )

    gpu_caps = None
    if gpu_roles and gpu_prof is not None:
        gpu_caps = {
            "roles": gpu_roles,
            "backend": gpu_prof.backend,
            "device_name": gpu_prof.name,
            "vram_gb": gpu_prof.vram_gb,
            "fp64_tflops": gpu_prof.fp64_tflops,
            "fp32_tflops": gpu_prof.fp32_tflops,
            "supports_fp64": gpu_prof.supports_fp64,
            "cpu_cores": cores,
            "min_n": 1,
            "max_n": 1000,
            "preferred_batch": {
                STAGE_SQUEEZE_BROAD: gpu_prof.stage1_batch,
                STAGE_SQUEEZE_REFINE: gpu_prof.stage2_batch,
            },
        }

    cpu_caps = None
    if cpu_roles and n_cpu > 0:
        cpu_caps = {
            "roles": cpu_roles,
            "backend": "cpu",
            "device_name": f"CPU_{cores}t",
            "vram_gb": 0.0,
            "fp64_tflops": 0.15,
            "fp32_tflops": 0.6,
            "supports_fp64": True,
            "cpu_cores": n_cpu,
            "min_n": 1,
            "max_n": 1000,
            "preferred_batch": {STAGE_FAMILY_SEARCH: 64},
        }

    return {
        "device_label": dev_label,
        "gpu_profile": gpu_prof,
        "gpu_roles": gpu_roles,
        "gpu_caps": gpu_caps,
        "cpu_roles": cpu_roles,
        "cpu_caps": cpu_caps,
        "cpu_workers": n_cpu,
        "total_cores": cores,
    }


def _seed_server_targets_if_needed(
    client: FamilyForgeV3Client,
    merged_csv: Path,
    max_targets: int = 90,
    force_refresh: bool = False,
) -> None:
    if not merged_csv.exists():
        return
    st = client.get_stats()
    has_targets = int(st.get("queues", {}).get("total_targets") or 0) > 0
    op_fams = set((st.get("operator_stats") or {}).keys())
    has_ocean_ops = any(f in op_fams for f in KONIG_FAMILY_NAMES)
    if has_targets and has_ocean_ops and not force_refresh:
        return

    layouts, sides = load_main_layouts(merged_csv)
    ranked = rank_trend_anomaly_targets(layouts, sides, max_targets=max_targets)
    targets = [
        {
            "n": int(r["n"]),
            "main_L": float(r["L_main"]),
            "tier": str(r["tier"]),
            "priority": float(r["priority"]),
            "families": list(r["families"]),
        }
        for r in ranked
    ]
    res = client.seed_targets(
        targets=targets,
        enable_auto_wave=True,
        replace_targets=True,
    )
    print(
        f"[v3-worker] Synced {res['targets_upserted']} König-splice & motif trend targets on server "
        f"(top n={[t['n'] for t in targets[:6]]}).",
        flush=True,
    )


class HeterogeneousWorkerRunner:
    """Coordinates concurrent GPU squeeze loop + multi-process CPU search/close pool."""

    def __init__(
        self,
        client: FamilyForgeV3Client,
        ckpt: CheckpointManager,
        plan: Dict[str, Any],
        merged_csv: Path = DEFAULT_BASELINE_CSV,
        families: Optional[Sequence[str]] = None,
        batch_size_override: Optional[int] = None,
        lease_ttl_sec: int = 600,
        cpu_close_budget_sec: float = 32.0,
        max_jobs: int = 0,  # 0 = run continuously until stopped or queue empty
        allow_auto_wave: bool = True,
        enable_mps: bool = False,
    ) -> None:
        self.client = client
        self.ckpt = ckpt
        self.plan = plan
        self.merged_csv = merged_csv
        self.families = list(families) if families else []
        self.batch_size_override = batch_size_override
        self.lease_ttl_sec = lease_ttl_sec
        self.cpu_close_budget_sec = cpu_close_budget_sec
        self.max_jobs = max_jobs
        self.allow_auto_wave = allow_auto_wave
        self.enable_mps = enable_mps

        self.main_layouts: Dict[int, np.ndarray] = {}
        self.main_sides: Dict[int, float] = {}
        if merged_csv.exists():
            self.main_layouts, self.main_sides = load_main_layouts(merged_csv)

        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._active_leases: Set[str] = set()
        self._claimed_jobs = 0
        self.completed_jobs = 0
        self.gpu_jobs = 0
        self.cpu_jobs = 0
        self.certified_wins = 0

    def _try_claim_job_slot(self) -> bool:
        if self._stop.is_set():
            return False
        with self._lock:
            if self.max_jobs > 0 and self._claimed_jobs >= self.max_jobs:
                return False
            self._claimed_jobs += 1
            return True

    def _refund_job_slot(self) -> None:
        with self._lock:
            if self._claimed_jobs > 0:
                self._claimed_jobs -= 1

    def _track_lease(self, lease_id: Optional[str]) -> None:
        if lease_id:
            with self._lock:
                self._active_leases.add(lease_id)

    def _untrack_lease(self, lease_id: Optional[str]) -> None:
        if lease_id:
            with self._lock:
                self._active_leases.discard(lease_id)

    def _should_continue(self) -> bool:
        if self._stop.is_set():
            return False
        if self.max_jobs > 0:
            with self._lock:
                if self.completed_jobs >= self.max_jobs:
                    return False
        return True

    def _record_done(self, is_gpu: bool, wins: int = 0) -> int:
        with self._lock:
            self.completed_jobs += 1
            if is_gpu:
                self.gpu_jobs += 1
            else:
                self.cpu_jobs += 1
            self.certified_wins += wins
            if self.max_jobs > 0 and self.completed_jobs >= self.max_jobs:
                self._stop.set()
            return self.completed_jobs

    def _gather_parents(self, n: int, lease_resp: Dict[str, Any]) -> List[np.ndarray]:
        parents: List[np.ndarray] = []
        # Live shared server elites FIRST so fresh fleet discoveries get highest weight!
        parents.extend(self.client.fetch_parent_arrays(n, lease_resp=lease_resp, max_parents=8))
        parents.extend(self.ckpt.load_elites(n, radius=2)[:6])
        m = int(math.isqrt(max(2, n)))
        s = n - m * m
        donor_ns: List[int] = [
            n,
            n + 1, n - 1, n + 2, n - 2, n + 3,
        ]
        # Cross-shell iso-offset and proportional-offset König donors (dk in -6..+6)
        for dk in (1, 2, -1, 3, 4, -2, 5, 6, -3, -4):
            mk = m + dk
            if mk < 3:
                continue
            for k_cand in (mk * mk + s, mk * mk + int(round(s * mk / max(1, m)))):
                if mk * mk < k_cand < (mk + 1) ** 2 and k_cand <= 1000:
                    donor_ns.append(k_cand)

        seen_m: Set[int] = set()
        for k_id in donor_ns:
            if k_id >= 2 and k_id not in seen_m and k_id in self.main_layouts:
                seen_m.add(k_id)
                parents.append(self.main_layouts[k_id])
                if len(parents) >= 24:
                    break
        return parents

    # ------------------------------------------------------------------
    # GPU Loop (squeeze_broad + squeeze_refine with double-buffered IO)
    # ------------------------------------------------------------------

    def _prefetch_gpu_lease(self) -> Optional[Tuple[Dict[str, Any], Dict[str, Any]]]:
        if not self._try_claim_job_slot():
            return None
        try:
            resp = self.client.lease_job(
                capabilities=self.plan["gpu_caps"],
                families=self.families,
                lease_ttl_sec=self.lease_ttl_sec,
                allow_auto_wave=self.allow_auto_wave,
            )
        except Exception:
            self._refund_job_slot()
            raise
        job = resp.get("job")
        if job is None:
            self._refund_job_slot()
            return None
        lease_id = str(resp["lease_id"])
        self._track_lease(lease_id)

        n = int(job["n"])
        stage = str(job["stage"])
        prep: Dict[str, Any] = {}
        try:
            if stage == STAGE_SQUEEZE_REFINE:
                items = job.get("input_items") or []
                arrs = [decode_f64_layout(self.client.get_blob(it["blob_hash"]), n) for it in items]
                prep["input_arrays"] = np.stack(arrs, axis=0) if arrs else np.empty((0, n, 3), dtype=np.float64)
                prep["input_items"] = items
            else:
                seed_bh = str(job.get("seed_blob_hash") or "")
                if seed_bh:
                    prep["seed_pack"] = decode_f32_pack(self.client.get_blob(seed_bh), n)
                else:
                    prep["parents"] = self._gather_parents(n, resp)
        except Exception:
            self.client.release_lease(lease_id)
            self._untrack_lease(lease_id)
            self._refund_job_slot()
            raise
        return resp, prep

    def _run_gpu_loop(self) -> None:
        import torch
        from .families_gpu import generate_family_batch
        from .relax_gpu import detect_gpu_profile, fanout_seed_pack, relax_stage1_only, relax_stage2_only

        gpu_base_prof = self.plan["gpu_profile"]
        io_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="gpu-io")
        pending_upload: Optional[Future] = None
        next_future: Optional[Future] = None

        try:
            while not self._stop.is_set():
                if next_future is not None:
                    fetched = next_future.result()
                    next_future = None
                else:
                    fetched = self._prefetch_gpu_lease()

                if fetched is None:
                    with self._lock:
                        if self.max_jobs > 0 and self._claimed_jobs >= self.max_jobs:
                            break
                    if not self.allow_auto_wave and self.max_jobs > 0:
                        break
                    if self._stop.wait(2.5):
                        break
                    continue

                resp, prep = fetched
                job = resp["job"]
                lease_id = str(resp["lease_id"])
                n = int(job["n"])
                fam = str(job.get("family") or "mixed_all")
                stage = str(job["stage"])
                seed = int(job.get("seed") or 1)
                L_main = float(job.get("main_L") or self.main_sides.get(n, math.ceil(math.sqrt(n))))
                L_ref = self.client.mirror.get_best_L(n, L_main)

                # Kick off async prefetch of NEXT GPU lease while GPU executes current batch!
                with self._lock:
                    can_prefetch = self.max_jobs == 0 or (self._claimed_jobs < self.max_jobs)
                if can_prefetch and not self._stop.is_set():
                    next_future = io_pool.submit(self._prefetch_gpu_lease)

                prof = detect_gpu_profile(n, device=gpu_base_prof.device, enable_mps=self.enable_mps)
                device = torch.device(prof.device)
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)
                t0 = time.perf_counter()
                src_note = ""

                with V3LeaseHeartbeater(
                    self.client, lease_id, n=n,
                    interval_sec=min(60.0, max(20.0, self.lease_ttl_sec / 4.0)),
                    extend_sec=self.lease_ttl_sec,
                ) as hb:
                    if stage == STAGE_SQUEEZE_REFINE:
                        inp_np = prep["input_arrays"]
                        inp_items = prep["input_items"]
                        if len(inp_np) == 0:
                            self.client.release_lease(lease_id)
                            self._untrack_lease(lease_id)
                            self._refund_job_slot()
                            continue
                        rel = relax_stage2_only(torch.from_numpy(inp_np), L_ref=L_ref, profile=prof)
                        p_top = rel["p_top"]
                        L_top = rel["L_top"]
                        gap_top = rel["gap_top"]
                        orig_idx = rel["orig_indices"]
                        attempts = len(inp_np)
                        s2_cnt = attempts
                        genomes = [str(inp_items[i].get("genome") or "") for i in range(len(inp_items))]
                        fams = [str(inp_items[i].get("family") or fam) for i in range(len(inp_items))]
                        max_emit = min(12, len(L_top))
                        src_note = f"agg_items={attempts}"
                    else:
                        B = int(self.batch_size_override or int(job.get("batch_size") or 0) or prof.stage1_batch)
                        for oom_try in range(3):
                            try:
                                if "seed_pack" in prep:
                                    pack_np = prep["seed_pack"]
                                    p_init = fanout_seed_pack(pack_np, target_B=B, device=device, seed=seed)
                                    genomes = [f"pack;{fam};i={i % len(pack_np)}" for i in range(B)]
                                    src_note = f"seed_pack={str(job.get('seed_blob_hash',''))[:10]}({len(pack_np)}->{B})"
                                else:
                                    gen_fam = fam if fam != "cross_elite_graft" else "motif_param_evolve"
                                    remote_cnt = len(resp.get("elites") or []) + len(resp.get("neighbor_elites") or [])
                                    p_init, genomes = generate_family_batch(
                                        family=gen_fam,
                                        n=n,
                                        L_main=L_ref,
                                        B=B,
                                        device=device,
                                        seed=seed,
                                        parent_layouts=prep.get("parents"),
                                    )
                                    src_note = f"parents={len(prep.get('parents') or [])}(remote={remote_cnt})"
                                rel = relax_stage1_only(p_init, L_ref=L_ref, profile=prof)
                                break
                            except torch.cuda.OutOfMemoryError:
                                torch.cuda.empty_cache()
                                if oom_try == 2 or B <= 128:
                                    raise
                                B = max(128, B // 2)
                                print(f"[gpu:oom-guard] Shared GPU VRAM tight on n={n}; halved batch to B={B}", flush=True)
                        p_top = rel["p_top"]
                        L_top = rel["L_top"]
                        gap_top = rel["gap_top"]
                        orig_idx = rel["orig_indices"]
                        attempts = B
                        s2_cnt = 0
                        fams = [fam] * B
                        max_emit = 16

                    wall_sec = time.perf_counter() - t0
                    peak_vram_gb = (torch.cuda.max_memory_allocated(device) / (1024 ** 3)) if device.type == "cuda" else 0.0
                    expired_or_canceled = hb.expired or hb.canceled

                if expired_or_canceled:
                    self._untrack_lease(lease_id)
                    self._refund_job_slot()
                    continue

                # Deduplicate survivors against live global closed_basins before uploading blobs!
                seen_local: Set[str] = set()
                survivors_to_send: List[Tuple[np.ndarray, Dict[str, Any]]] = []
                local_dedup_skip = 0

                for rank_i in range(len(L_top)):
                    Lv = float(L_top[rank_i])
                    if not np.isfinite(Lv):
                        continue
                    arr = p_top[rank_i]
                    gh = layout_basin_hash_np(arr)
                    closed = self.client.mirror.is_closed(n, gh)
                    if gh in seen_local or closed:
                        if closed:
                            local_dedup_skip += 1
                        continue
                    seen_local.add(gh)
                    oi = int(orig_idx[rank_i])
                    survivors_to_send.append((
                        arr,
                        {
                            "n": n,
                            "L": Lv,
                            "raw_L": Lv,
                            "min_gap": float(gap_top[rank_i]),
                            "family": fams[oi] if oi < len(fams) else fam,
                            "genome": genomes[oi] if oi < len(genomes) else "",
                            "graph_hash": gh,
                            "stage": stage,
                            "closed": False,
                        },
                    ))
                    if len(survivors_to_send) >= max_emit:
                        break

                best_L = float(L_top[0]) if len(L_top) > 0 and np.isfinite(L_top[0]) else float("inf")
                feas_cnt = int(np.sum(np.isfinite(L_top) & (L_top < L_main * 1.05)))
                stats = {
                    "attempts": attempts,
                    "stage2_count": s2_cnt,
                    "cpu_closed": 0,
                    "feasible_count": feas_cnt,
                    "wall_sec": wall_sec,
                    "throughput": attempts / max(wall_sec, 1e-6),
                    "best_L": best_L if np.isfinite(best_L) else 0.0,
                    "best_delta_L": (L_main - best_L) if np.isfinite(best_L) else -999.0,
                }

                if stage == STAGE_SQUEEZE_REFINE and survivors_to_send:
                    self.ckpt.save_elites(
                        n,
                        [t[0] for t in survivors_to_send[:6]],
                        [t[1]["L"] for t in survivors_to_send[:6]],
                    )

                if pending_upload is not None:
                    pending_upload.result()

                def _upload_and_report(
                    lid: str,
                    jn: int,
                    jfam: str,
                    jstg: str,
                    jmain: float,
                    jnote: str,
                    jdedup: int,
                    jvram: float,
                    items: List[Tuple[np.ndarray, Dict[str, Any]]],
                    st_dict: Dict[str, Any],
                ) -> None:
                    try:
                        cands_payload = []
                        for arr_i, meta_i in items:
                            bh = self.client.upload_blob(encode_f64_layout(arr_i), n=jn, dtype="f64", compress=True)
                            meta_i["blob_hash"] = bh
                            cands_payload.append(meta_i)
                        rep = self.client.report_job(
                            lease_id=lid,
                            n=jn,
                            family=jfam,
                            stage=jstg,
                            candidates=cands_payload,
                            stats=st_dict,
                            complete=True,
                        )
                        print(
                            f"[gpu:{jstg}] n={jn} fam={jfam} B={st_dict['attempts']} ({jnote}) "
                            f"best_L={st_dict['best_L']:.6f} (vs {jmain:.6f}) "
                            f"| {st_dict['throughput']:.0f}/s in {st_dict['wall_sec']:.2f}s "
                            f"vram={jvram:.2f}GB sync_dedup={jdedup} -> downstream={rep.get('enqueued_downstream', 0)}",
                            flush=True,
                        )
                    finally:
                        self._untrack_lease(lid)
                        self._record_done(is_gpu=True, wins=0)

                pending_upload = io_pool.submit(
                    _upload_and_report, lease_id, n, fam, stage, L_main, src_note, local_dedup_skip, peak_vram_gb, survivors_to_send, stats
                )

            if pending_upload is not None:
                pending_upload.result()
        finally:
            if next_future is not None:
                try:
                    pref = next_future.result(timeout=3.0)
                    if pref is not None:
                        lid = str(pref[0].get("lease_id") or "")
                        self.client.release_lease(lid)
                        self._untrack_lease(lid)
                except Exception:
                    pass
            io_pool.shutdown(wait=True)

    # ------------------------------------------------------------------
    # CPU Slot Loop (close_certify + family_search across ProcessPool)
    # ------------------------------------------------------------------

    def _run_cpu_slot(self, slot_id: int, proc_pool: ProcessPoolExecutor) -> None:
        merged_str = str(self.merged_csv) if self.merged_csv.exists() else ""
        while not self._stop.is_set():
            if not self._try_claim_job_slot():
                break
            try:
                resp = self.client.lease_job(
                    capabilities=self.plan["cpu_caps"],
                    families=self.families,
                    lease_ttl_sec=self.lease_ttl_sec,
                    allow_auto_wave=self.allow_auto_wave,
                )
            except Exception as exc:
                self._refund_job_slot()
                if self._stop.wait(3.0):
                    break
                print(f"[cpu-{slot_id}] lease retry ({exc})", flush=True)
                continue

            job = resp.get("job")
            if job is None:
                self._refund_job_slot()
                if not self.allow_auto_wave and self.max_jobs > 0:
                    break
                if self._stop.wait(2.0):
                    break
                continue

            lease_id = str(resp["lease_id"])
            self._track_lease(lease_id)
            n = int(job["n"])
            fam = str(job.get("family") or "mixed_all")
            stage = str(job["stage"])
            seed = int(job.get("seed") or 1)
            L_main = float(job.get("main_L") or self.main_sides.get(n, math.ceil(math.sqrt(n))))
            t0 = time.perf_counter()

            pending = []
            try:
                with V3LeaseHeartbeater(
                    self.client, lease_id, n=n,
                    interval_sec=max(25.0, self.lease_ttl_sec / 4.0),
                    extend_sec=self.lease_ttl_sec,
                ) as hb:
                    if stage == STAGE_CLOSE_CERTIFY:
                        items = job.get("input_items") or []
                        cands_out: List[Dict[str, Any]] = []
                        job_wins = 0
                        best_L = float("inf")

                        for it in items:
                            if self._stop.is_set() or hb.canceled or hb.expired:
                                break
                            in_hash = str(it.get("graph_hash") or "")
                            if self.client.mirror.is_closed(n, in_hash):
                                continue
                            raw_b = self.client.get_blob(str(it["blob_hash"]))
                            if self.client.mirror.is_closed(n, in_hash):
                                continue
                            p_cand = decode_f64_layout(raw_b, n)
                            L_ref = self.client.mirror.get_best_L(n, L_main)

                            fut = proc_pool.submit(
                                _cpu_exec_close_one,
                                n,
                                p_cand,
                                L_ref,
                                L_main,
                                merged_str,
                                self.cpu_close_budget_sec,
                            )
                            res_cl = fut.result()
                            p_best = res_cl["p_best"]
                            L_best = float(res_cl["L_best"])
                            best_L = min(best_L, L_best)
                            bh_out = self.client.upload_blob(encode_f64_layout(p_best), n=n, dtype="f64", compress=True)
                            cr = res_cl.get("certified_report") or {}
                            beats = bool(cr.get("certified") and cr.get("beats_main"))

                            cand_entry = {
                                "n": n,
                                "L": L_best,
                                "raw_L": float(it.get("L") or L_best),
                                "min_gap": float(res_cl["min_gap"]),
                                "family": str(it.get("family") or fam),
                                "genome": str(it.get("genome") or ""),
                                "graph_hash": str(res_cl["graph_hash"]),
                                "blob_hash": bh_out,
                                "stage": STAGE_CLOSE_CERTIFY,
                                "closed": True,
                                "certified_literal": cr.get("L_literal", "") if cr.get("certified") else "",
                                "certified_pandas": cr.get("L_pandas", "") if cr.get("certified") else "",
                                "beats_main": beats,
                                "delta_mm": float(cr.get("delta_mm") or 0.0),
                                "csv_text": cr.get("csv_text", "") if beats else "",
                            }
                            cands_out.append(cand_entry)
                            self.client.mirror.add_pending(n, in_hash, pending)
                            self.client.mirror.add_pending(n, cand_entry["graph_hash"], pending)
                            self.ckpt.save_elites(n, [p_best], [L_best])

                            if beats:
                                if self.ckpt.record_certified_win(n, cr, cand_entry["family"]):
                                    job_wins += 1
                                print(
                                    f"  *** [cpu-{slot_id}] CERTIFIED STRICT WIN n={n} ({cand_entry['family']}): "
                                    f"L_lit={cr['L_literal'][:14]} delta={cr['delta_mm']:.4f}mm ***",
                                    flush=True,
                                )
                                # Immediately broadcast certified win mid-job!
                                self.client.stream_candidates(lease_id, n, fam, STAGE_CLOSE_CERTIFY, [cand_entry])

                        if hb.expired:
                            self._untrack_lease(lease_id)
                            self._refund_job_slot()
                            continue
                        if hb.canceled and not cands_out:
                            self.client.release_lease(lease_id)
                            self._untrack_lease(lease_id)
                            self._refund_job_slot()
                            continue

                        wall_sec = time.perf_counter() - t0
                        stats = {
                            "attempts": len(items),
                            "stage2_count": 0,
                            "cpu_closed": len(cands_out),
                            "feasible_count": len(cands_out),
                            "wall_sec": wall_sec,
                            "throughput": max(1, len(cands_out)) / max(wall_sec, 1e-6),
                            "best_L": best_L if np.isfinite(best_L) else 0.0,
                            "best_delta_L": (L_main - best_L) if np.isfinite(best_L) else -999.0,
                        }
                        self.client.report_job(
                            lease_id=lease_id,
                            n=n,
                            family=fam,
                            stage=STAGE_CLOSE_CERTIFY,
                            candidates=cands_out,
                            stats=stats,
                            complete=True,
                        )
                        print(
                            f"[cpu-{slot_id}:close] n={n} closed={len(cands_out)} "
                            f"best_L={best_L:.6f} (dL={L_main - best_L:+.6f}) in {wall_sec:.2f}s",
                            flush=True,
                        )
                        self._untrack_lease(lease_id)
                        self._record_done(is_gpu=False, wins=job_wins)

                    elif stage == STAGE_FAMILY_SEARCH:
                        pack_sz = int(job.get("batch_size") or 64)
                        if pack_sz <= 0 or pack_sz > 256:
                            pack_sz = 64
                        parents = self._gather_parents(n, resp)
                        known = self.client.mirror.get_closed_basins(n)
                        best_L_live = self.client.mirror.get_best_L(n, L_main)

                        fut = proc_pool.submit(
                            _cpu_exec_family_search,
                            n,
                            fam,
                            L_main,
                            best_L_live,
                            seed,
                            pack_sz,
                            parents,
                            known,
                        )
                        res_fs = fut.result()
                        if hb.expired or hb.canceled or self._stop.is_set():
                            if not hb.expired:
                                self.client.release_lease(lease_id)
                            self._untrack_lease(lease_id)
                            self._refund_job_slot()
                            continue

                        pack_bytes = encode_f32_pack(res_fs["pack"])
                        pack_hash = self.client.upload_blob(pack_bytes, n=n, dtype="f32", compress=True)

                        # Upload any fast-SQP-closed König elites (and dual-certify if beating main!)
                        fs_cands: List[Dict[str, Any]] = []
                        fs_wins = 0
                        for dc in res_fs.get("direct_closed") or []:
                            p_dc = dc["p_best"]
                            L_dc = float(dc["L_best"])
                            bh_dc = self.client.upload_blob(encode_f64_layout(p_dc), n=n, dtype="f64", compress=True)
                            cr_dc: Dict[str, Any] = {}
                            beats_dc = False
                            if self.merged_csv.exists() and L_dc < L_main - 1e-10:
                                try:
                                    lim_dc = measure_main_limits(n, self.merged_csv)
                                    cr_dc = certify_single_candidate(n, p_dc, merged_csv=self.merged_csv, main_limits=lim_dc)
                                    beats_dc = bool(cr_dc.get("certified") and cr_dc.get("beats_main"))
                                except Exception:
                                    cr_dc = {}
                            entry_dc = {
                                "n": n,
                                "L": L_dc,
                                "raw_L": L_dc,
                                "min_gap": float(dc["min_gap"]),
                                "family": fam,
                                "genome": str(dc.get("genome") or ""),
                                "graph_hash": str(dc["graph_hash"]),
                                "blob_hash": bh_dc,
                                "stage": STAGE_FAMILY_SEARCH,
                                "closed": True,
                                "certified_literal": cr_dc.get("L_literal", "") if cr_dc.get("certified") else "",
                                "certified_pandas": cr_dc.get("L_pandas", "") if cr_dc.get("certified") else "",
                                "beats_main": beats_dc,
                                "delta_mm": float(cr_dc.get("delta_mm") or 0.0),
                                "csv_text": cr_dc.get("csv_text", "") if beats_dc else "",
                            }
                            fs_cands.append(entry_dc)
                            self.client.mirror.add_pending(n, entry_dc["graph_hash"], pending)
                            self.ckpt.save_elites(n, [p_dc], [L_dc])
                            if beats_dc:
                                if self.ckpt.record_certified_win(n, cr_dc, fam):
                                    fs_wins += 1
                                print(
                                    f"  *** [cpu-{slot_id}] CERTIFIED STRICT WIN (direct König+SQP) n={n} ({fam}): "
                                    f"L_lit={cr_dc['L_literal'][:14]} delta={cr_dc['delta_mm']:.4f}mm ***",
                                    flush=True,
                                )

                        wall_sec = time.perf_counter() - t0
                        stats = {
                            "attempts": int(res_fs["attempts"]),
                            "stage2_count": 0,
                            "cpu_closed": len(fs_cands),
                            "feasible_count": int(res_fs["seed_count"]),
                            "wall_sec": wall_sec,
                            "throughput": float(res_fs["attempts"]) / max(wall_sec, 1e-6),
                            "best_L": float(res_fs["seed_best_L"]),
                            "best_delta_L": L_main - float(res_fs["seed_best_L"]),
                        }
                        self.client.report_job(
                            lease_id=lease_id,
                            n=n,
                            family=fam,
                            stage=STAGE_FAMILY_SEARCH,
                            candidates=fs_cands,
                            stats=stats,
                            complete=True,
                            seed_blob_hash=pack_hash,
                            seed_count=int(res_fs["seed_count"]),
                            seed_best_L=float(res_fs["seed_best_L"]),
                        )
                        sqp_note = f" direct_sqp={len(fs_cands)}" if fs_cands else ""
                        print(
                            f"[cpu-{slot_id}:family] n={n} fam={fam} seeds={res_fs['seed_count']}{sqp_note} "
                            f"(dedup_skip={res_fs['skipped_known_basins']}) est_L={res_fs['seed_best_L']:.4f} "
                            f"in {wall_sec:.2f}s -> queued GPU pack",
                            flush=True,
                        )
                        self._untrack_lease(lease_id)
                        self._record_done(is_gpu=False, wins=fs_wins)
            except Exception as exc:
                self.client.mirror.invalidate(n)
                print(f"[cpu-{slot_id}] job error on n={n} ({stage}): {exc}", flush=True)
                self.client.release_lease(lease_id)
                self._untrack_lease(lease_id)
                self._refund_job_slot()
            finally:
                self.client.mirror.clear_pending(pending)

    def run(self) -> Dict[str, Any]:
        prev_int = signal.getsignal(signal.SIGINT)
        prev_term = signal.getsignal(signal.SIGTERM)

        def _on_sig(signum: int, _frame: Any) -> None:
            print(f"\n[v3-worker] Signal {signum} received; stopping cleanly & releasing active leases...", flush=True)
            self._stop.set()

        if threading.current_thread() is threading.main_thread():
            signal.signal(signal.SIGINT, _on_sig)
            signal.signal(signal.SIGTERM, _on_sig)

        self.client.start_background_sync(wait_sec=12)
        threads: List[threading.Thread] = []
        proc_pool: Optional[ProcessPoolExecutor] = None

        try:
            if self.plan["gpu_roles"]:
                t_gpu = threading.Thread(target=self._run_gpu_loop, name="gpu-squeeze", daemon=True)
                t_gpu.start()
                threads.append(t_gpu)

            n_cpu = int(self.plan["cpu_workers"])
            if self.plan["cpu_roles"] and n_cpu > 0:
                ctx = mp_proc.get_context("spawn")
                proc_pool = ProcessPoolExecutor(
                    max_workers=n_cpu,
                    mp_context=ctx,
                    initializer=_init_cpu_subproc,
                )
                for slot in range(n_cpu):
                    t_cpu = threading.Thread(
                        target=self._run_cpu_slot,
                        args=(slot, proc_pool),
                        name=f"cpu-slot-{slot}",
                        daemon=True,
                    )
                    t_cpu.start()
                    threads.append(t_cpu)

            while any(t.is_alive() for t in threads):
                for t in threads:
                    t.join(timeout=0.5)
                if self._stop.is_set():
                    break
        finally:
            self._stop.set()
            for t in threads:
                t.join(timeout=3.0)
            if proc_pool is not None:
                proc_pool.shutdown(wait=False, cancel_futures=True)

            # Release every uncompleted lease so peers pick them up in <100ms!
            with self._lock:
                remaining = list(self._active_leases)
                self._active_leases.clear()
            for lid in remaining:
                self.client.release_lease(lid)
            self.client.stop_background_sync()

            if threading.current_thread() is threading.main_thread():
                signal.signal(signal.SIGINT, prev_int)
                signal.signal(signal.SIGTERM, prev_term)

        return {
            "completed_jobs": self.completed_jobs,
            "gpu_jobs": self.gpu_jobs,
            "cpu_jobs": self.cpu_jobs,
            "certified_wins": self.certified_wins,
            "final_csv": str(self.ckpt.final_csv_path),
        }


def run_v3_worker(
    server_url: str,
    auth_token: str,
    checkpoint_dir: Path,
    worker_id: Optional[str] = None,
    role: str = "auto",
    cpu_workers: Optional[int] = None,
    enable_mps: bool = False,
    device_str: Optional[str] = None,
    merged_csv: Path = DEFAULT_BASELINE_CSV,
    hf_repo_id: Optional[str] = None,
    hf_token: Optional[str] = None,
    families: Optional[Sequence[str]] = None,
    batch_size: Optional[int] = None,
    lease_ttl_sec: int = 600,
    cpu_close_budget_sec: float = 32.0,
    max_jobs: int = 0,
    seed_targets_if_empty: bool = True,
    allow_auto_wave: bool = True,
    offline: bool = False,
) -> Dict[str, Any]:
    """Programmatic entrypoint for Colab notebooks, CLI workers, and integration tests."""
    ckpt = CheckpointManager(checkpoint_dir, hf_repo_id=hf_repo_id, hf_token=hf_token)
    plan = resolve_worker_plan(
        role_arg=role,
        device_override=device_str,
        cpu_workers_arg=cpu_workers,
        enable_mps=enable_mps,
    )
    suffix = "offline" if offline else str(int(time.time()) % 100000)
    wid = worker_id or f"{socket.gethostname()}-{plan['device_label'][:18]}-{suffix}"

    primary_caps = plan["gpu_caps"] or plan["cpu_caps"] or {}
    client = FamilyForgeV3Client(
        server_url=server_url,
        auth_token=auth_token,
        cache_dir=Path(checkpoint_dir),
        worker_id=wid,
        device_type=plan["device_label"],
        capabilities=primary_caps,
    )
    if offline:
        from .offline import OfflineCache
        client.offline = OfflineCache(Path(checkpoint_dir), client.base_url, wid, auth_token)
    try:
        connected = client.health()
    except RuntimeError as exc:
        from urllib.error import HTTPError
        if not offline or not isinstance(exc.__cause__, OSError) or isinstance(exc.__cause__, HTTPError):
            raise
        if not client.offline.warm():
            raise RuntimeError("Offline mode requires a warm, unexpired cache. Run --offline while connected first.") from exc
        client._recovering.set()
        connected = False
    if offline and connected:
        client.sync_once()
        client.offline.replay(client._request_raw)
    if not connected and not offline:
        raise RuntimeError(f"FamilyForge v3 server health check failed: {server_url}")

    if connected and seed_targets_if_empty:
        _seed_server_targets_if_needed(client, merged_csv=merged_csv)

    print(
        f"[v3-worker] {'Connected to' if connected else 'Waiting for'} {server_url} as {wid}\n"
        f"            GPU roles={plan['gpu_roles']} ({plan['device_label']}) | "
        f"CPU roles={plan['cpu_roles']} ({plan['cpu_workers']} processes / {plan['total_cores']} cores)",
        flush=True,
    )

    runner = HeterogeneousWorkerRunner(
        client=client,
        ckpt=ckpt,
        plan=plan,
        merged_csv=merged_csv,
        families=families,
        batch_size_override=batch_size,
        lease_ttl_sec=lease_ttl_sec,
        cpu_close_budget_sec=cpu_close_budget_sec,
        max_jobs=max_jobs,
        allow_auto_wave=allow_auto_wave,
        enable_mps=enable_mps,
    )
    return runner.run()


def main() -> None:
    ap = argparse.ArgumentParser(description="FamilyForge v3 heterogeneous distributed solver worker")
    ap.add_argument("--server-url", type=str, default=os.environ.get("FAMILYFORGE_URL", "http://127.0.0.1:18379"))
    ap.add_argument("--auth-token", type=str, default=os.environ.get("FAMILYFORGE_TOKEN") or os.environ.get("AUTH_TOKEN", ""))
    ap.add_argument("--checkpoint-dir", type=Path, default=Path("./forge_ckpt"))
    ap.add_argument("--worker-id", type=str, default=None)
    ap.add_argument("--role", type=str, default="auto", help="auto | gpu | cpu | hybrid | comma-separated stages")
    ap.add_argument("--cpu-workers", type=int, default=None, help="Number of spawned CPU worker processes (default: auto)")
    ap.add_argument("--enable-mps", action="store_true", help="Opt-in Apple Silicon MPS FP32 Stage-1 squeezing on macOS")
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument("--merged-csv", type=Path, default=DEFAULT_BASELINE_CSV)
    ap.add_argument("--hf-repo-id", type=str, default=None)
    ap.add_argument("--hf-token", type=str, default=None)
    ap.add_argument("--families", type=str, default="")
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--lease-ttl", type=int, default=600)
    ap.add_argument("--cpu-close-budget", type=float, default=32.0)
    ap.add_argument("--max-jobs", type=int, default=0, help="0 = run continuously; >0 = stop after N jobs")
    ap.add_argument("--no-auto-wave", action="store_true", help="Disable UCB auto-wave job synthesis when queue is empty")
    ap.add_argument("--offline", action="store_true", help="Warm standby CPU searches and run them during outages")
    args = ap.parse_args()

    if not args.auth_token.strip():
        ap.error("--auth-token (or env FAMILYFORGE_TOKEN / AUTH_TOKEN) is required.")

    fams = [f.strip() for f in args.families.split(",") if f.strip()] or None
    summary = run_v3_worker(
        server_url=args.server_url,
        auth_token=args.auth_token.strip(),
        checkpoint_dir=args.checkpoint_dir,
        worker_id=args.worker_id,
        role=args.role,
        cpu_workers=args.cpu_workers,
        enable_mps=args.enable_mps,
        device_str=args.device,
        merged_csv=args.merged_csv,
        hf_repo_id=args.hf_repo_id,
        hf_token=args.hf_token,
        families=fams,
        batch_size=args.batch_size,
        lease_ttl_sec=args.lease_ttl,
        cpu_close_budget_sec=args.cpu_close_budget,
        max_jobs=args.max_jobs,
        allow_auto_wave=not args.no_auto_wave,
        offline=args.offline,
    )
    print("[v3-worker] Summary:", summary, flush=True)


if __name__ == "__main__":
    main()
