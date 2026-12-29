"""FamilyForge v3 client: staged leasing, verified blob transfers, and live state sync.

Zero non-stdlib HTTP dependencies (`urllib`, `gzip`, `hashlib`). Works cleanly behind
Cloudflare and HTTP/1.1 or HTTP/2 reverse proxies (normal browser-compatible User-Agent,
short-bounded 15s long-poll `/api/v3/sync`, transparent gzip blob compression).
"""
from __future__ import annotations

import gzip
import hashlib
import json
import random
import os
from pathlib import Path
import socket
import threading
import time
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple
from urllib import error as urlerror
from urllib import parse as urlparse
from urllib import request as urlrequest

import numpy as np

DEFAULT_USER_AGENT = "Mozilla/5.0 (compatible; familyforge-client/3.0)"

V3_USER_AGENT = DEFAULT_USER_AGENT.replace("familyforge-client/2.0", "familyforge-client/3.0")


def encode_f64_layout(p: np.ndarray) -> bytes:
    arr = np.ascontiguousarray(p, dtype="<f8")
    return arr.tobytes()


def decode_f64_layout(raw: bytes, n: int) -> np.ndarray:
    arr = np.frombuffer(raw, dtype="<f8")
    if arr.size != n * 3:
        raise ValueError(f"Expected {n * 3} float64s ({n * 24}B), got {arr.size} ({len(raw)}B)")
    return arr.reshape(n, 3).copy()


def encode_f32_pack(pack: np.ndarray) -> bytes:
    arr = np.ascontiguousarray(pack, dtype="<f4")
    return arr.tobytes()


def decode_f32_pack(raw: bytes, n: int) -> np.ndarray:
    arr = np.frombuffer(raw, dtype="<f4")
    if arr.size == 0 or arr.size % (n * 3) != 0:
        raise ValueError(f"Invalid f32 pack size {len(raw)}B for n={n}")
    k = arr.size // (n * 3)
    return arr.reshape(k, n, 3).copy()


class LiveStateMirror:
    """Thread-safe local mirror of global best_L, shared elite metadata, and closed basin hashes."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.seq: int = 0
        self.best_L: Dict[int, float] = {}
        self.elites_meta: Dict[int, List[Dict[str, Any]]] = {}
        self.closed_basins: Dict[int, Set[str]] = {}
        self.wins_count: int = 0
        self.epoch = self.generation = 0
        self.watch = {}
        self.hints = {}
        self.touched = {}
        self.pending = {}
        self._parents: Dict[int, Dict[str, bytes]] = {}

    def _replace_elites(self, n: int, elites: List[Dict[str, Any]]) -> None:
        self.elites_meta[n] = elites
        if n in self._parents:
            live = {e.get("blob_hash") for e in elites}
            self._parents[n] = {h: b for h, b in self._parents[n].items() if h in live}
            if not self._parents[n]:
                del self._parents[n]

    def elite_parent(self, n: int, h: str) -> Optional[bytes]:
        with self._lock:
            return self._parents.get(n, {}).get(h)

    def remember_parent(self, n: int, h: str, raw: bytes) -> None:
        with self._lock:
            if any(e.get("blob_hash") == h for e in self.elites_meta.get(n, [])):
                self._parents.setdefault(n, {})[h] = raw

    def apply_lease_context(
        self,
        n: int,
        best_L: float,
        elites: Optional[List[Dict[str, Any]]],
        neighbor_elites: Optional[List[Dict[str, Any]]],
        closed_basins: Optional[Iterable[str]],
        server_seq: int = 0,
        reply=None,
    ) -> None:
        with self._lock:
            scoped = reply and "sync_epoch" in reply
            if scoped:
                epoch, generation = reply["sync_epoch"], reply.get("generation", 0)
                if self.epoch and (epoch, generation) != (self.epoch, self.generation):
                    return
                self.epoch, self.generation = epoch, generation
                rev = self.watch.pop(n, -1)
                self.watch[n] = rev
                self.touched[n] = time.monotonic()
                if len(self.watch) > 32:
                    oldest = next(iter(self.watch))
                    self.touched.pop(oldest, None)
                    self.watch.pop(oldest)
                    self.hints.pop(oldest, None)
                    self.closed_basins.pop(oldest, None)
                if server_seq < max(rev, self.hints.get(n, -1)):
                    return
                self.hints[n] = server_seq
                if reply.get("replace_size"):
                    self.closed_basins[n] = set()
                    self.watch[n] = server_seq
                elif reply.get("inputs_checked"):
                    for item in reply["job"].get("input_items") or []:
                        self.closed_basins.get(n, set()).discard(item.get("graph_hash"))
            if best_L and best_L > 0:
                cur = self.best_L.get(n)
                if cur is None or best_L < cur:
                    self.best_L[n] = float(best_L)
            if elites is not None:
                self._replace_elites(n, list(elites))
            for item in neighbor_elites or []:
                en = int(item.get("n") or 0)
                if en > 0 and en not in self.elites_meta:
                    self.elites_meta[en] = [item]
            # A lease covers one size. Only sync advances the global cursor.
            if closed_basins and (scoped or server_seq >= self.seq):
                self.closed_basins.setdefault(n, set()).update(closed_basins)

    def apply_sync_payload(self, payload: Dict[str, Any]) -> int:
        applied = 0
        with self._lock:
            full = payload.get("full_resync")
            compact = "sync_epoch" in payload
            scoped = payload.get("sync_version") == 2
            epoch, generation = payload.get("sync_epoch", 0), payload.get("generation", 0)
            seq = payload.get("server_seq", 0)
            if scoped and not full and ((epoch, generation) != (self.epoch, self.generation) or seq < self.seq):
                return 0
            if full and compact:
                self.epoch, self.generation = epoch, generation
                self.watch = dict.fromkeys(self.watch, -1)
                self.hints.clear()
                self.best_L.clear()
                self.closed_basins.clear()
            covered = set()
            if scoped:
                self.wins_count = payload.get("win_total", 0)
                for n in payload.get("covered") or []:
                    if n not in self.watch or self.watch[n] > seq:
                        continue
                    replace = (payload.get("replace") or {}).get(str(n))
                    if replace is not None:
                        self.closed_basins[n] = set(replace)
                    elif self.watch[n] < 0:
                        continue
                    self.watch[n] = seq
                    covered.add(n)
            elif compact:
                self.wins_count += int(payload.get("wins", 0))
            if full or compact:
                for k, v in (payload.get("best_L") or {}).items():
                    n = int(k)
                    fv = float(v)
                    if fv > 0:
                        self.best_L[n] = min(fv, self.best_L.get(n, fv))
                if full:
                    self._parents.clear()
                    self.elites_meta.clear()
                for k, pool in (payload.get("top_elites") or {}).items():
                    if pool:
                        self.elites_meta[int(k)] = list(pool)
                for k, hashes in (payload.get("reopened_basins") or {}).items():
                    if scoped and int(k) not in covered:
                        continue
                    self.closed_basins.get(int(k), set()).difference_update(hashes)
                for k, hashes in (payload.get("closed_basins") or {}).items():
                    if scoped and int(k) not in covered:
                        continue
                    if hashes:
                        self.closed_basins.setdefault(int(k), set()).update(hashes)

            for ev in payload.get("events") or []:
                applied += 1
                kind = ev.get("kind", "")
                n = int(ev.get("n") or 0)
                data = ev.get("data") or {}
                if kind == "best_updated" and n > 0:
                    bl = float(data.get("best_L") or 0.0)
                    if bl > 0:
                        self.best_L[n] = min(bl, self.best_L.get(n, bl))
                elif kind == "elite_improved" and n > 0:
                    bl = float(data.get("L") or 0.0)
                    if bl > 0:
                        self.best_L[n] = min(bl, self.best_L.get(n, bl))
                    if data.get("blob_hash"):
                        cur_list = [x for x in self.elites_meta.get(n, []) if x.get("graph_hash") != data.get("graph_hash")]
                        cur_list.append({
                            "n": n,
                            "L": bl,
                            "family": data.get("family", ""),
                            "graph_hash": data.get("graph_hash", ""),
                            "blob_hash": data.get("blob_hash", ""),
                            "closed": bool(data.get("closed", False)),
                        })
                        cur_list.sort(key=lambda x: float(x.get("L") or 1e9))
                        self._replace_elites(n, cur_list[:12])
                    if data.get("closed") and data.get("graph_hash"):
                        self.closed_basins.setdefault(n, set()).add(str(data["graph_hash"]))
                elif kind in ("basin_reopened", "basin_removed") and n > 0:
                    self.closed_basins.get(n, set()).discard(data.get("graph_hash"))
                elif kind == "basin_closed" and n > 0:
                    gh = data.get("graph_hash")
                    if gh:
                        self.closed_basins.setdefault(n, set()).add(str(gh))
                elif kind == "baseline_updated":
                    self._parents.clear()
                    self.elites_meta.clear()
                elif kind == "win_certified":
                    self.wins_count += 1
                    gh = data.get("graph_hash")
                    if n > 0 and gh:
                        self.closed_basins.setdefault(n, set()).add(str(gh))

            sseq = int(payload.get("server_seq") or 0)
            if full or sseq > self.seq:
                self.seq = sseq
        return applied

    def get_best_L(self, n: int, fallback: float) -> float:
        with self._lock:
            bl = self.best_L.get(n)
            if bl is not None and bl > 0:
                return min(float(fallback), bl)
            return float(fallback)

    def update_best_L(self, n: int, val: float) -> None:
        if val <= 0:
            return
        with self._lock:
            cur = self.best_L.get(n)
            if cur is None or val < cur:
                self.best_L[n] = float(val)

    def watched(self):
        with self._lock:
            cutoff = time.monotonic() - 120
            for n in list(self.watch):
                if self.touched.get(n, 0) < cutoff:
                    self.watch.pop(n)
                    self.closed_basins.pop(n, None)
                    self.hints.pop(n, None)
                    self.touched.pop(n, None)
            return dict(self.watch)

    def is_closed(self, n, graph):
        with self._lock:
            return graph in self.closed_basins.get(n, ()) or (n, graph) in self.pending

    def add_pending(self, n, graph, tracked):
        if graph:
            with self._lock:
                tracked.append((n, graph))
                self.pending[n, graph] = self.pending.get((n, graph), 0) + 1

    def clear_pending(self, tracked):
        with self._lock:
            for key in tracked:
                self.pending[key] -= 1
                if not self.pending[key]:
                    del self.pending[key]

    def invalidate(self, n):
        with self._lock:
            self.closed_basins.pop(n, None)
            if n in self.watch:
                self.watch[n] = -1

    def get_closed_basins(self, n: int) -> Set[str]:
        with self._lock:
            return set(self.closed_basins.get(n, ())) | {h for size, h in self.pending if size == n}

    def mark_basin_closed(self, n: int, graph_hash: str) -> None:
        if not graph_hash:
            return
        with self._lock:
            self.closed_basins.setdefault(n, set()).add(graph_hash)

    def get_elite_metas(self, n: int, radius: int = 2, limit: int = 10) -> List[Dict[str, Any]]:
        with self._lock:
            out = list(self.elites_meta.get(n, []))[:limit]
            for dn in range(-radius, radius + 1):
                if dn == 0 or len(out) >= limit:
                    break
                nbr = self.elites_meta.get(n + dn)
                if nbr:
                    out.append(nbr[0])
            return out


class FamilyForgeV3Client:
    """Thread-safe REST + blob + live-sync client for FamilyForge v3 server."""

    def __init__(
        self,
        server_url: str,
        auth_token: str,
        cache_dir: Path,
        worker_id: Optional[str] = None,
        device_type: str = "cpu",
        capabilities: Optional[Dict[str, Any]] = None,
        timeout: float = 30.0,
        max_retries: int = 4,
        user_agent: str = V3_USER_AGENT,
    ) -> None:
        self.base_url = server_url.rstrip("/")
        self.auth_token = auth_token
        self.worker_id = worker_id or f"{socket.gethostname()}-{int(time.time()) % 100000}"
        self.device_type = device_type
        self.capabilities = capabilities or {}
        self.timeout = timeout
        self.max_retries = max_retries
        self.user_agent = user_agent

        self.offline = None
        self._recovering = threading.Event()
        self.mirror = LiveStateMirror()
        self._sync_lock = threading.Lock()
        self._sync_epoch = 0
        self._sync_stop = threading.Event()
        self._sync_thread: Optional[threading.Thread] = None

    def _headers(self, content_type: Optional[str] = "application/json", extra: Optional[Dict[str, str]] = None) -> Dict[str, str]:
        h = {
            "User-Agent": self.user_agent,
            "Accept": "application/json, application/octet-stream, text/plain, */*",
            "Authorization": f"Bearer {self.auth_token}",
            "X-Worker-ID": self.worker_id,
        }
        if content_type:
            h["Content-Type"] = content_type
        if extra:
            h.update(extra)
        return h

    def _request_raw(
        self,
        method: str,
        path: str,
        body: Optional[bytes] = None,
        content_type: Optional[str] = "application/json",
        extra_headers: Optional[Dict[str, str]] = None,
        timeout: Optional[float] = None,
    ) -> Tuple[bytes, Dict[str, str]]:
        url = self.base_url + path
        req_timeout = timeout or self.timeout
        last_err: Optional[Exception] = None
        attempts = 1 if self.offline and path.startswith(("/api/v3/sync", "/health")) else self.max_retries
        for attempt in range(attempts):
            req = urlrequest.Request(
                url,
                data=body,
                headers=self._headers(content_type if body is not None else None, extra_headers),
                method=method,
            )
            try:
                with urlrequest.urlopen(req, timeout=req_timeout) as resp:
                    raw = resp.read()
                    hdrs = {k.lower(): v for k, v in resp.headers.items()}
                    return raw, hdrs
            except urlerror.HTTPError as exc:
                if 400 <= exc.code < 500:
                    err_body = exc.read().decode("utf-8", errors="replace")
                    raise RuntimeError(f"HTTP {exc.code} {method} {path}: {err_body}") from exc
                last_err = exc
            except Exception as exc:
                last_err = exc
            if attempt + 1 < attempts:
                time.sleep(min(6.0, 0.8 * (1.6 ** attempt)))
        raise RuntimeError(f"FamilyForge v3 request failed ({method} {path}): {last_err}") from last_err

    def _request_json(self, method: str, path: str, payload: Optional[dict] = None, timeout: Optional[float] = None) -> Any:
        body = json.dumps(payload).encode("utf-8") if payload is not None else None
        raw, headers = self._request_raw(method, path, body=body, content_type="application/json",
                                         timeout=timeout, extra_headers={"Accept-Encoding": "gzip"})
        if headers.get("content-encoding") == "gzip":
            raw = gzip.decompress(raw)
        return json.loads(raw.decode("utf-8"))

    def health(self) -> bool:
        raw, _ = self._request_raw("GET", "/health", content_type=None)
        return raw.decode("utf-8", errors="replace").strip() == "ok"

    def seed_targets(
        self,
        targets: List[Dict[str, Any]],
        jobs: Optional[List[Dict[str, Any]]] = None,
        enable_auto_wave: Optional[bool] = True,
        replace_targets: bool = False,
        replace_jobs: bool = False,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "targets": targets,
            "jobs": jobs or [],
            "replace_targets": replace_targets,
            "replace_jobs": replace_jobs,
        }
        if enable_auto_wave is not None:
            payload["enable_auto_wave"] = enable_auto_wave
        return self._request_json("POST", "/api/v3/targets/seed", payload)

    def lease_job(
        self,
        capabilities: Optional[Dict[str, Any]] = None,
        families: Optional[List[str]] = None,
        lease_ttl_sec: int = 600,
        elite_radius: int = 2,
        elite_limit: int = 8,
        allow_auto_wave: bool = True,
    ) -> Dict[str, Any]:
        if self._recovering.is_set():
            raise RuntimeError("waiting for offline synchronization")
        resp = self._request_json("POST", "/api/v3/lease", {
            "worker_id": self.worker_id,
            "device_type": self.device_type,
            "version": "v3-python-blob2",
            "sync_version": 2,
            "lean_context": True,
            "watch": [n for n, rev in self.mirror.watched().items() if rev >= 0],
            "offline": bool(self.offline and self.offline.needs_work()),
            "build": 17,
            "capabilities": capabilities or self.capabilities,
            "families": families or [],
            "lease_ttl_sec": lease_ttl_sec,
            "elite_radius": elite_radius,
            "elite_limit": elite_limit,
            "allow_auto_wave": allow_auto_wave,
        })
        job = resp.get("job")
        if job is not None:
            self.mirror.apply_lease_context(
                n=int(job["n"]),
                best_L=float(resp.get("best_L") or 0.0),
                elites=resp.get("elites"),
                neighbor_elites=resp.get("neighbor_elites"),
                closed_basins=resp.get("closed_basins"),
                server_seq=int(resp.get("server_seq") or 0),
                reply=resp,
            )
            if self.offline and resp.get("standby") and self.offline.needs_work():
                plan = resp["standby"]
                try:
                    self.offline.install(plan, self.get_blob(plan["parent"]))
                    print(f"[offline] cache warmed for n={plan['n']}", flush=True)
                except Exception as exc:
                    print(f"[offline] could not warm cache: {exc}", flush=True)
        return resp

    def heartbeat(self, lease_id: str, extend_sec: int = 600) -> Dict[str, Any]:
        return self._request_json("POST", "/api/v3/heartbeat", {
            "lease_id": lease_id,
            "worker_id": self.worker_id,
            "extend_sec": extend_sec,
        })

    def release_lease(self, lease_id: Optional[str]) -> bool:
        if not lease_id:
            return False
        try:
            resp = self._request_json("POST", "/api/v3/release", {
                "lease_id": lease_id,
                "worker_id": self.worker_id,
            }, timeout=5.0)
            return bool(resp.get("released", False))
        except Exception:
            return False

    def upload_blob(self, raw: bytes, n: int, dtype: str = "f64", compress: bool = True) -> str:
        blob_hash = hashlib.sha256(raw).hexdigest()
        use_gzip = raw.startswith(b"\x1f\x8b") or (compress and len(raw) >= 512)
        payload = gzip.compress(raw, compresslevel=1) if use_gzip else raw
        qs = urlparse.urlencode({"n": n, "dtype": dtype, "format": 2,
                                 "encoding": "gzip" if use_gzip else "raw", "sha256": blob_hash})
        extra = {"Content-Encoding": "gzip"} if payload is not raw else {}
        resp_raw, _ = self._request_raw(
            "POST",
            f"/api/v3/blobs?{qs}",
            body=payload,
            content_type="application/octet-stream",
            extra_headers=extra,
        )
        out = json.loads(resp_raw.decode("utf-8"))
        srv_hash = str(out["blob_hash"])
        if srv_hash != blob_hash:
            raise ValueError("Upload SHA-256 mismatch")
        return srv_hash

    def get_blob(self, blob_hash: str) -> bytes:
        raw, hdrs = self._request_raw(
            "GET",
            f"/api/v3/blobs/{blob_hash}",
            content_type=None,
            extra_headers={"Accept-Encoding": "gzip"},
        )
        if hdrs.get("content-encoding") == "gzip":
            raw = gzip.decompress(raw)
        got_hash = hashlib.sha256(raw).hexdigest()
        if got_hash != blob_hash.lower():
            raise ValueError(f"Blob SHA-256 mismatch: expected {blob_hash}, got {got_hash}")
        return raw

    def fetch_parent_arrays(self, n: int, lease_resp: Optional[Dict[str, Any]] = None, max_parents: int = 10) -> List[np.ndarray]:
        metas: List[Dict[str, Any]] = []
        if lease_resp is not None:
            metas.extend(lease_resp.get("elites") or [])
            metas.extend(lease_resp.get("neighbor_elites") or [])
        # Supplement with live mirror elites discovered mid-job!
        seen_bh: Set[str] = set()
        merged_metas: List[Dict[str, Any]] = []
        for item in metas + self.mirror.get_elite_metas(n, radius=2, limit=max_parents):
            bh = str(item.get("blob_hash") or "")
            if bh and bh not in seen_bh:
                seen_bh.add(bh)
                merged_metas.append(item)

        arrays: List[np.ndarray] = []
        for item in merged_metas[:max_parents]:
            bh = str(item.get("blob_hash") or "")
            en = int(item.get("n") or 0)
            if not bh or en <= 0:
                continue
            try:
                raw = self.mirror.elite_parent(en, bh)
                if raw is None:
                    raw = self.get_blob(bh)
                    parent = decode_f64_layout(raw, en)
                    self.mirror.remember_parent(en, bh, raw)
                else:
                    parent = decode_f64_layout(raw, en)
                arrays.append(parent)
            except Exception:
                continue
        return arrays

    def stream_candidates(
        self,
        lease_id: str,
        n: int,
        family: str,
        stage: str,
        candidates: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        return self._request_json("POST", "/api/v3/candidates", {
            "lease_id": lease_id,
            "worker_id": self.worker_id,
            "n": n,
            "family": family,
            "stage": stage,
            "candidates": candidates,
        })

    def report_job(
        self,
        lease_id: str,
        n: int,
        family: str,
        stage: str,
        candidates: List[Dict[str, Any]],
        stats: Dict[str, Any],
        complete: bool = True,
        seed_blob_hash: str = "",
        seed_count: int = 0,
        seed_best_L: float = 0.0,
    ) -> Dict[str, Any]:
        return self._request_json("POST", "/api/v3/report", {
            "lease_id": lease_id,
            "worker_id": self.worker_id,
            "n": n,
            "family": family,
            "stage": stage,
            "complete": complete,
            "seed_blob_hash": seed_blob_hash,
            "seed_count": seed_count,
            "seed_best_L": seed_best_L,
            "candidates": candidates,
            "stats": stats,
        })

    def sync_once(self, wait_sec: int = 0) -> Dict[str, Any]:
        with self._sync_lock:
            qs = urlparse.urlencode({
                "since": self.mirror.seq, "wait": max(0, min(20, wait_sec)),
                "compact": 1, "epoch": self._sync_epoch, "v": 2,
                "watch": ",".join(f"{n}.{rev}" for n, rev in self.mirror.watched().items()),
            })
            payload = self._request_json("GET", f"/api/v3/sync?{qs}", timeout=max(self.timeout, wait_sec + 10.0))
            self.mirror.apply_sync_payload(payload)
            self._sync_epoch = int(payload.get("sync_epoch", 0))
            if self.offline and payload.get("full_resync") and payload.get("sync_version") == 2:
                self.offline.reconcile(payload.get("baseline_sha", ""))
            return payload

    def start_background_sync(self, wait_sec: int = 12) -> None:
        if self._sync_thread is not None:
            return
        self._sync_stop.clear()

        def _loop() -> None:
            refresh = True
            while not self._sync_stop.is_set():
                try:
                    self.sync_once(wait_sec=0 if refresh else wait_sec)
                    refresh = False
                except Exception as exc:
                    refresh = True
                    if self.offline:
                        self._recovering.set()
                    if self.offline and isinstance(exc.__cause__, (urlerror.URLError, OSError)) and not isinstance(exc.__cause__, urlerror.HTTPError):
                        try:
                            self.offline.compute()
                        except Exception as err:
                            print(f"[offline] {err}", flush=True)
                    self._sync_stop.wait(random.uniform(1.8, 3.0))
                    continue
                if self.offline:
                    try:
                        self.offline.replay(self._request_raw)
                    except Exception as exc:
                        print(f"[offline] replay pending: {exc}", flush=True)
                    self._recovering.clear()

        self._sync_thread = threading.Thread(target=_loop, name="ff-v3-sync", daemon=True)
        self._sync_thread.start()

    def stop_background_sync(self) -> None:
        self._sync_stop.set()
        if self._sync_thread is not None:
            self._sync_thread.join(timeout=1.5)
            self._sync_thread = None

    def get_stats(self) -> Dict[str, Any]:
        return self._request_json("GET", "/api/v3/stats")

    def export_final_csv(self) -> str:
        raw, _ = self._request_raw("GET", "/api/v3/export/final.csv", content_type=None)
        return raw.decode("utf-8")


class V3LeaseHeartbeater:
    """Background daemon keeping a v3 lease alive and propagating server cancel / best_L signals."""

    def __init__(
        self,
        client: Optional[FamilyForgeV3Client],
        lease_id: Optional[str],
        n: int,
        interval_sec: float = 45.0,
        extend_sec: int = 600,
    ) -> None:
        self.client = client
        self.lease_id = lease_id
        self.n = n
        self.interval_sec = interval_sec
        self.extend_sec = extend_sec
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.expired = False
        self.canceled = False
        self.cancel_reason = ""

    def __enter__(self) -> "V3LeaseHeartbeater":
        if self.client is not None and self.lease_id:
            self._thread = threading.Thread(target=self._run, name="ff-v3-hb", daemon=True)
            self._thread.start()
        return self

    def _run(self) -> None:
        while not self._stop.wait(self.interval_sec):
            try:
                assert self.client is not None and self.lease_id is not None
                resp = self.client.heartbeat(self.lease_id, extend_sec=self.extend_sec)
                bl = float(resp.get("best_L") or 0.0)
                if bl > 0:
                    self.client.mirror.update_best_L(self.n, bl)
                if resp.get("cancel"):
                    self.canceled = True
                    self.cancel_reason = str(resp.get("cancel_reason") or "superseded")
                    return
            except Exception as exc:
                if "HTTP 409" in str(exc):
                    self.expired = True
                    return

    def __exit__(self, *args: object) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
