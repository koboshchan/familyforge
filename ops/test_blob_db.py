import hashlib
from pathlib import Path
import sqlite3
from contextlib import closing
import tempfile
import unittest
from unittest.mock import patch

from blob_db import export, run


class BlobMigration(unittest.TestCase):
    def test_export_keeps_one_snapshot_across_steps(self):
        connect = sqlite3.connect
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "blobs.sqlite3"
            dest = Path(tmp) / "export.sqlite3"
            with closing(connect(source)) as writer:
                writer.executescript("""
                    PRAGMA journal_mode=WAL;
                    CREATE TABLE blobs(hash TEXT PRIMARY KEY, data BLOB, touched INTEGER);
                    INSERT INTO blobs VALUES('before', zeroblob(65536), 1);
                """)

                class SteppedReader(sqlite3.Connection):
                    def backup(self, target, *, pages):
                        def commit_once(status, remaining, total):
                            if remaining and writer.total_changes == 1:
                                with writer:
                                    writer.execute("INSERT INTO blobs VALUES('after', X'01', 2)")
                        super().backup(target, pages=1, progress=commit_once)

                def stepped_connect(*args, **kwargs):
                    return connect(*args, factory=SteppedReader, **kwargs)

                with patch("blob_db.sqlite3.connect", stepped_connect):
                    export(source, dest)
                self.assertEqual(writer.execute("SELECT count(*) FROM blobs").fetchone()[0], 2)
            with closing(connect(dest)) as reader:
                self.assertEqual(reader.execute("SELECT hash FROM blobs").fetchall(), [("before",)])
                self.assertEqual(reader.execute("PRAGMA integrity_check").fetchone(), ("ok",))

    def test_online_export_includes_committed_wal_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "blobs.sqlite3"
            backup = root / "export.sqlite3"
            with closing(sqlite3.connect(source)) as writer:
                writer.execute("PRAGMA journal_mode=WAL")
                writer.execute("PRAGMA wal_autocheckpoint=0")
                writer.execute("CREATE TABLE blobs(hash TEXT PRIMARY KEY,data BLOB,touched INTEGER)")
                writer.execute("INSERT INTO blobs VALUES('a',X'01',1)")
                writer.commit()
                writer.execute("INSERT INTO blobs VALUES('b',X'02',2)")
                run("backup", source, backup)
                writer.rollback()
            with closing(sqlite3.connect(backup)) as reader:
                self.assertEqual(reader.execute("SELECT hash FROM blobs").fetchall(), [("a",)])
                self.assertEqual(reader.execute("PRAGMA journal_mode").fetchone()[0], "delete")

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
