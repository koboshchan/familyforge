import hashlib
from pathlib import Path
import sqlite3
from contextlib import closing
import tempfile
import unittest

from blob_db import run


class BlobMigration(unittest.TestCase):
    def test_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "old"
            expected = {}
            for i in range(130):
                data = str(i).encode()
                h = hashlib.sha256(data).hexdigest()
                path = source / h[:2] / (h + ".bin")
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
                expected[h] = data
            path.write_bytes(b"bad")
            with self.assertRaises(ValueError):
                run("server", source, root / "server")
            self.assertFalse((root / "server").exists())
            path.write_bytes(data)
            run("server", source, root / "server")
            run("worker", source, root / "worker")
            run("backup", root / "server", root / "backup")
            run("restore", root / "backup", root / "restore")
            with self.assertRaises(FileExistsError):
                run("restore", root / "backup", root / "restore")
            for name in ("worker", "server", "restore"):
                with closing(sqlite3.connect(root / name)) as db:
                    self.assertEqual(db.execute("PRAGMA journal_mode").fetchone()[0], "wal")
                    self.assertEqual(dict(db.execute("SELECT hash,data FROM blobs")), expected)
