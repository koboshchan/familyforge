"""Compare legacy sharded files and SQLite on disposable directories."""
import argparse
import hashlib
from pathlib import Path
import sqlite3
import tempfile
import time

parser = argparse.ArgumentParser()
parser.add_argument("directory", type=Path)
parser.add_argument("--count", type=int, default=1024)
args = parser.parse_args()
payloads = [i.to_bytes(8, "little") * 1500 for i in range(args.count)]
pairs = [(hashlib.sha256(data).hexdigest(), data) for data in payloads]
for mode in ("files", "sqlite"):
    with tempfile.TemporaryDirectory(dir=args.directory) as directory:
        root = Path(directory)
        start = time.perf_counter()
        if mode == "files":
            for h, data in pairs:
                path = root / h[:2] / (h + ".bin")
                path.parent.mkdir(exist_ok=True)
                tmp = path.with_suffix(".tmp")
                tmp.write_bytes(data)
                tmp.replace(path)
        else:
            db = sqlite3.connect(root / "cache.sqlite3")
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("PRAGMA synchronous=NORMAL")
            db.execute("CREATE TABLE blobs(hash TEXT PRIMARY KEY,data BLOB NOT NULL)")
            for i in range(0, len(pairs), 64):
                with db:
                    db.executemany("INSERT OR REPLACE INTO blobs VALUES(?,?)", pairs[i:i+64])
                    db.execute("DELETE FROM blobs WHERE rowid <= (SELECT max(rowid)-32768 FROM blobs)")
            db.close()
        elapsed = time.perf_counter() - start
        print(mode, len(pairs), "layouts", round(elapsed, 3), "s",
              round(len(pairs) / elapsed), "layouts/s", flush=True)
