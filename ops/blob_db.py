"""Offline legacy import, online SQLite snapshots, and offline restores."""
import argparse
import hashlib
from pathlib import Path
import os
import shutil
import sqlite3
import tempfile
from contextlib import closing


def migrate(source, db, worker):
    extra = "" if worker else ", touched INTEGER NOT NULL"
    db.execute(f"CREATE TABLE IF NOT EXISTS blobs(hash TEXT PRIMARY KEY,data BLOB NOT NULL{extra})")
    count = 0
    batch = []
    sql = "INSERT OR IGNORE INTO blobs VALUES(?,?" + ("" if worker else ",?") + ")"
    for path in source.glob("*/*.bin"):
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if not raw or digest != path.stem or path.parent.name != digest[:2]:
            raise ValueError(f"invalid legacy blob {path}")
        batch.append((digest, raw) if worker else (digest, raw, path.stat().st_mtime_ns))
        count += 1
        if len(batch) == 128:
            with db:
                db.executemany(sql, batch)
            batch.clear()
    with db:
        db.executemany(sql, batch)
    if not count or count != db.execute("SELECT count(*) FROM blobs").fetchone()[0]:
        raise ValueError("empty or changed source, check source and partial import")
    for h, data in db.execute("SELECT hash,data FROM blobs"):
        if hashlib.sha256(data).hexdigest() != h:
            raise ValueError(f"corrupt imported row {h}")


def run(action, source, dest):
    worker = action == "worker"
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_name(dest.name + "." + action + ".partial")
    for suffix in ("", "-wal", "-shm", "-journal"):
        if Path(str(dest) + suffix).exists():
            raise FileExistsError(dest)
    with closing(sqlite3.connect(partial)) as db:
        if action in ("server", "worker"):
            # Resume only against the same offline, immutable source tree.
            if db.execute("PRAGMA journal_mode=WAL").fetchone()[0] != "wal":
                raise RuntimeError("WAL unavailable")
            migrate(source, db, worker)
        else:
            with closing(sqlite3.connect(source.resolve().as_uri() + "?mode=ro", uri=True)) as src:
                # Keep one WAL snapshot across backup steps. With no read
                # transaction each concurrent upload can restart the copy.
                src.execute("BEGIN")
                src.execute("SELECT hash FROM blobs LIMIT 1").fetchone()
                src.backup(db, pages=1024)
            db.execute("SELECT hash,data,touched FROM blobs LIMIT 1")
        if db.execute("PRAGMA integrity_check").fetchall() != [("ok",)]:
            raise ValueError("SQLite integrity check failed")
        if db.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0]:
            raise RuntimeError("checkpoint busy")
        db.execute("PRAGMA journal_mode=DELETE" if action == "backup" else "PRAGMA journal_mode=WAL")
        count = db.execute("SELECT count(*) FROM blobs").fetchone()[0]
    partial.rename(dest)
    print(f"{action} verified {count} blobs in {dest}")


def export(source, dest):
    """Finish the SQLite snapshot on Linux before streaming to a Windows bind."""
    if dest.exists():
        raise FileExistsError(dest)
    with tempfile.TemporaryDirectory() as scratch:
        if shutil.disk_usage(scratch).free < source.stat().st_size + 2**30:
            raise OSError("Insufficient Docker space for snapshot")
        local = Path(scratch) / "snapshot.sqlite3"
        run("backup", source, local)
        partial = dest.with_name(dest.name + ".backup.partial")
        expected = hashlib.sha256()
        with local.open("rb") as src, partial.open("xb") as dst:
            while chunk := src.read(4 * 1024 * 1024):
                expected.update(chunk)
                dst.write(chunk)
            dst.flush()
            os.fsync(dst.fileno())
        actual = hashlib.sha256()
        with partial.open("rb") as check:
            while chunk := check.read(4 * 1024 * 1024):
                actual.update(chunk)
        if expected.digest() != actual.digest():
            raise ValueError("Export checksum mismatch")
        if dest.exists():
            raise FileExistsError(dest)
        partial.rename(dest)
        print(f"published {dest} SHA256 {actual.hexdigest()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("server", "worker", "backup", "restore", "export"))
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    if args.action == "export":
        export(args.source, args.dest)
    else:
        run(args.action, args.source, args.dest)
