"""Durable, bounded standby assignments shared with the native CLI."""
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3
import time
from urllib.parse import urlencode

import numpy as np


def digest(data):
    return hashlib.sha256(data).hexdigest()


class OfflineCache:
    def __init__(self, directory: Path, url: str, worker: str, token: str):
        directory.mkdir(parents=True, exist_ok=True)
        key = digest(f"{url}\n{worker}\n{token}".encode())
        self.path = directory / f"standby-{key}.sqlite3"
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS work(
                id TEXT PRIMARY KEY,n INTEGER,seed INTEGER,main REAL,expires INTEGER,
                parent BLOB,digest TEXT,pack BLOB,checksum TEXT,baseline TEXT)""")

    def reconcile(self, baseline):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("DELETE FROM work WHERE pack IS NULL AND baseline<>?", (baseline,))

    def needs_work(self):
        with closing(sqlite3.connect(self.path)) as db:
            return not db.execute("SELECT 1 FROM work WHERE pack IS NOT NULL OR expires>? LIMIT 1",
                                  (time.time(),)).fetchone()

    def install(self, plan, raw):
        n = int(plan["n"])
        if not 2 <= n <= 1000 or digest(raw) != plan["parent"] or len(plan["tickets"]) > 8:
            raise ValueError("Invalid standby assignment")
        if plan.get("fp32"):
            raw = np.frombuffer(raw, dtype="<f4").reshape(-1, n, 3)[0].astype("<f8").tobytes()
        if len(raw) != n * 24 or not np.isfinite(np.frombuffer(raw, dtype="<f8")).all():
            raise ValueError("Invalid standby parent")
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("DELETE FROM work WHERE pack IS NULL AND expires<=?", (time.time(),))
            db.executemany("""INSERT OR IGNORE INTO work(id,n,seed,main,expires,parent,digest,baseline)
                              VALUES(?,?,?,?,?,?,?,?)""",
                           [(t["id"], n, t["seed"], plan["main_L"], t["expires"], raw, digest(raw), plan.get("baseline_sha", ""))
                            for t in plan["tickets"]])

    def ready(self):
        with closing(sqlite3.connect(self.path)) as db:
            row = db.execute("""SELECT id,n,seed,main,parent,digest FROM work
                                WHERE pack IS NULL AND expires>? ORDER BY id LIMIT 1""",
                             (time.time(),)).fetchone()
        if row:
            ticket, n, seed, main, raw, checksum = row
            if 2 <= n <= 1000 and len(raw) == n * 24 and digest(raw) == checksum and 0 < main < float("inf"):
                parent = np.frombuffer(raw, dtype="<f8").reshape(n, 3)
                if np.isfinite(parent).all():
                    return ticket, n, seed, main, parent.copy()
        return None

    def warm(self):
        if self.ready():
            return True
        with closing(sqlite3.connect(self.path)) as db:
            row = db.execute("SELECT pack, checksum FROM work WHERE pack IS NOT NULL LIMIT 1").fetchone()
            return bool(row and digest(row[0]) == row[1])

    def compute(self):
        ready = self.ready()
        if not ready:
            return
        from .family_search import run_cpu_family_search
        ticket, n, seed, main, parent = ready
        result = run_cpu_family_search(n, "mixed_all", main, main, seed, 64, parent_layouts=[parent])
        pack = np.asarray(result["pack"], dtype="<f4")
        if not 1 <= len(pack) <= 64 or pack.shape[1:] != (n, 3) or not np.isfinite(pack).all():
            raise ValueError("Invalid offline result")
        raw = pack.tobytes()
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("UPDATE work SET pack=?,checksum=? WHERE id=? AND pack IS NULL",
                       (raw, digest(raw), ticket))
        print(f"[offline] saved {len(pack)} seeds for n={n}", flush=True)

    def replay(self, request):
        with closing(sqlite3.connect(self.path)) as db:
            for ticket, raw, checksum in db.execute(
                    "SELECT id,pack,checksum FROM work WHERE pack IS NOT NULL ORDER BY id").fetchall():
                if digest(raw) != checksum:
                    raise ValueError("Damaged offline pack")
                query = urlencode({"id": ticket, "sha256": checksum})
                try:
                    body, _ = request("POST", "/api/v3/offline-report?" + query, raw, "application/octet-stream")
                    ack = json.loads(body)
                    if not ack.get("accepted") or ack.get("id") != ticket or ack.get("sha256") != checksum:
                        raise ValueError("Mismatched offline acknowledgement")
                    print(f"[offline] synchronized {ticket}", flush=True)
                except RuntimeError as exc:
                    if not str(exc).startswith(("HTTP 410 ", "HTTP 409 ")):
                        raise
                    print(f"[offline] retiring stale or conflicting assignment {ticket}", flush=True)
                with db:
                    db.execute("DELETE FROM work WHERE id=? AND checksum=?", (ticket, checksum))
