"""Resilient Drive / Local / Hugging Face Hub checkpoint manager for Colab disconnects.

All writes are atomic (write `.tmp` + flush + `os.replace`) so a sudden Colab
disconnect never corrupts state, elites, or certified `final.csv`.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
import threading
import time
from typing import Any, Dict, List, Optional

import numpy as np


def atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix="." + path.name + ".")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)


def atomic_write_json(path: Path, payload: Any) -> None:
    atomic_write_bytes(path, json.dumps(payload, indent=2, sort_keys=True).encode("utf-8"))


class CheckpointManager:
    """Manages local/Drive checkpoints and optional Hugging Face Hub backup/resume."""

    def __init__(
        self,
        checkpoint_dir: Path,
        hf_repo_id: Optional[str] = None,
        hf_token: Optional[str] = None,
        hf_repo_type: str = "dataset",
    ) -> None:
        self.root = Path(checkpoint_dir)
        self.root.mkdir(parents=True, exist_ok=True)
        self.elites_dir = self.root / "elites"
        self.cert_dir = self.root / "certified"
        self.elites_dir.mkdir(exist_ok=True)
        self.cert_dir.mkdir(exist_ok=True)
        self.state_path = self.root / "state.json"
        self.final_csv_path = self.root / "final.csv"
        self.events_path = self.root / "events.jsonl"
        self._lock = threading.Lock()

        self.hf_repo_id = (hf_repo_id or "").strip() or None
        self.hf_token = (hf_token or "").strip() or None
        self.hf_repo_type = hf_repo_type
        self._hf_api = None
        if self.hf_repo_id and self.hf_token:
            try:
                from huggingface_hub import HfApi  # type: ignore

                self._hf_api = HfApi(token=self.hf_token)
                self._hf_api.create_repo(
                    repo_id=self.hf_repo_id,
                    repo_type=self.hf_repo_type,
                    private=True,
                    exist_ok=True,
                )
            except Exception as exc:
                print(f"[checkpoint] HF Hub init skipped ({exc}); continuing with local/Drive only.", flush=True)
                self._hf_api = None

        self.state: Dict[str, Any] = self._load_or_init_state()

    def _load_or_init_state(self) -> Dict[str, Any]:
        # Restore full checkpoint snapshot (state.json, final.csv, certified/*, elites/*) from HF Hub if present
        if not self.state_path.exists() and self._hf_api is not None and self.hf_repo_id:
            try:
                from huggingface_hub import hf_hub_download  # type: ignore

                remote_files = list(
                    self._hf_api.list_repo_files(repo_id=self.hf_repo_id, repo_type=self.hf_repo_type)
                )
                restored = 0
                for rf in remote_files:
                    if rf in ("state.json", "final.csv") or rf.startswith(("certified/", "elites/")):
                        dst = self.root / rf
                        if not dst.exists():
                            dl = hf_hub_download(
                                repo_id=self.hf_repo_id,
                                filename=rf,
                                repo_type=self.hf_repo_type,
                                token=self.hf_token,
                            )
                            atomic_write_bytes(dst, Path(dl).read_bytes())
                            restored += 1
                if restored:
                    print(f"[checkpoint] Restored {restored} file(s) from HF Hub {self.hf_repo_id}", flush=True)
            except Exception as exc:
                print(f"[checkpoint] HF restore skipped ({exc}); starting fresh local checkpoint.", flush=True)
        if self.state_path.exists():
            try:
                return json.loads(self.state_path.read_text(encoding="utf-8"))
            except Exception:
                pass
        return {
            "completed_jobs": [],
            "wins": {},
            "operator_stats": {},
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }

    def is_job_done(self, job_key: str) -> bool:
        return job_key in set(self.state.get("completed_jobs", []))

    def mark_job_done(self, job_key: str, family: str, stats: Dict[str, Any]) -> None:
        done = self.state.setdefault("completed_jobs", [])
        if job_key not in done:
            done.append(job_key)
        ops = self.state.setdefault("operator_stats", {})
        rec = ops.setdefault(family, {"jobs": 0, "attempts": 0, "feasible": 0, "wall_sec": 0.0, "wins": 0})
        rec["jobs"] += 1
        rec["attempts"] += int(stats.get("attempts", 0))
        rec["feasible"] += int(stats.get("feasible_count", 0))
        rec["wall_sec"] += float(stats.get("wall_sec", 0.0))
        self.state["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        atomic_write_json(self.state_path, self.state)
        self._sync_hf(self.state_path, "state.json")

    def save_elites(self, n: int, elites_p: List[np.ndarray], elites_L: List[float], max_keep: int = 8) -> None:
        if not elites_p:
            return
        with self._lock:
            path = self.elites_dir / f"n{n:04d}.npz"
            prev_p: List[np.ndarray] = []
            prev_L: List[float] = []
            if path.exists():
                try:
                    with np.load(path) as z:
                        prev_p = [z["p"][i].copy() for i in range(len(z["L"]))]
                        prev_L = [float(v) for v in z["L"]]
                except Exception:
                    pass
            merged = sorted(zip(prev_L + list(elites_L), prev_p + list(elites_p)), key=lambda t: t[0])[:max_keep]
            p_arr = np.stack([t[1] for t in merged], axis=0).astype(np.float64)
            L_arr = np.array([t[0] for t in merged], dtype=np.float64)
            tmp = self.elites_dir / f".n{n:04d}.{threading.get_ident()}.tmp.npz"
            np.savez_compressed(tmp, p=p_arr, L=L_arr)
            os.replace(tmp, path)
        self._sync_hf(path, f"elites/n{n:04d}.npz")

    def load_elites(self, n: int, radius: int = 2) -> List[np.ndarray]:
        out: List[np.ndarray] = []
        with self._lock:
            for dn in range(-radius, radius + 1):
                m = n + dn
                if m < 1:
                    continue
                path = self.elites_dir / f"n{m:04d}.npz"
                if path.exists():
                    try:
                        with np.load(path) as z:
                            k_take = 4 if dn == 0 else 1
                            for i in range(min(k_take, len(z["L"]))):
                                out.append(z["p"][i].astype(np.float64))
                    except Exception:
                        continue
        return out

    def record_certified_win(self, n: int, cert_report: Dict[str, Any], family: str) -> bool:
        """Persist a dual-certified strict win and atomically rebuild `final.csv`."""
        if not (cert_report.get("certified") and cert_report.get("beats_main")):
            return False
        wins = self.state.setdefault("wins", {})
        key = str(n)
        new_L = max(float(cert_report["L_literal"]), float(cert_report["L_pandas"]))
        if key in wins and new_L >= float(wins[key]["L_worst"]) - 1e-13:
            return False

        csv_txt = str(cert_report["csv_text"])
        per_n = self.cert_dir / f"n{n:04d}.csv"
        atomic_write_bytes(per_n, csv_txt.encode("utf-8"))

        wins[key] = {
            "n": n,
            "L_literal": cert_report["L_literal"],
            "L_pandas": cert_report["L_pandas"],
            "L_worst": new_L,
            "delta_mm": cert_report.get("delta_mm"),
            "is_dust": cert_report.get("is_dust"),
            "family": family,
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        ops = self.state.setdefault("operator_stats", {})
        rec = ops.setdefault(family, {"jobs": 0, "attempts": 0, "feasible": 0, "wall_sec": 0.0, "wins": 0})
        rec["wins"] += 1
        atomic_write_json(self.state_path, self.state)
        self.rebuild_final_csv()
        self._sync_hf(per_n, f"certified/n{n:04d}.csv")
        self._sync_hf(self.final_csv_path, "final.csv")
        self._sync_hf(self.state_path, "state.json")
        return True

    def rebuild_final_csv(self) -> Path:
        """Combine all certified per-n CSVs into one canonical `id,x,y,deg` `final.csv`."""
        lines = ["id,x,y,deg\n"]
        for p in sorted(self.cert_dir.glob("n*.csv")):
            txt = p.read_text(encoding="utf-8")
            for idx, line in enumerate(txt.splitlines()):
                if idx == 0 and line.strip() == "id,x,y,deg":
                    continue
                if line.strip():
                    lines.append(line.strip() + "\n")
        atomic_write_bytes(self.final_csv_path, "".join(lines).encode("utf-8"))
        return self.final_csv_path

    def log_event(self, event: Dict[str, Any]) -> None:
        event = dict(event, ts=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        with self.events_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(event) + "\n")
            f.flush()

    def _sync_hf(self, local_path: Path, remote_path: str) -> None:
        if self._hf_api is None or not self.hf_repo_id or not local_path.exists():
            return
        try:
            self._hf_api.upload_file(
                path_or_fileobj=str(local_path),
                path_in_repo=remote_path,
                repo_id=self.hf_repo_id,
                repo_type=self.hf_repo_type,
            )
        except Exception as exc:
            print(f"[checkpoint] HF upload warning ({remote_path}): {exc}", flush=True)
