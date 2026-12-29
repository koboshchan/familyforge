import hashlib
import json
from pathlib import Path
import sqlite3
import tempfile
import time
import unittest
from urllib.parse import parse_qs, urlsplit

import numpy as np

from familyforge.forge_v3_client import LiveStateMirror
from familyforge.offline import OfflineCache


class StandbyTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name)
        self.raw = np.asarray([(i % 7, i // 7, 0) for i in range(39)], dtype="<f8").tobytes()
        self.plan = {"n": 39, "main_L": 7, "parent": hashlib.sha256(self.raw).hexdigest(),
                     "tickets": [{"id": "standby_test", "seed": 123, "expires": int(time.time()) + 300}]}

    def cache(self, token="test"):
        return OfflineCache(self.path, "http://localhost", "a", token)

    def test_cold_expired_and_damaged(self):
        cache = self.cache()
        self.assertIsNone(cache.ready())
        with self.assertRaises(ValueError):
            cache.install(self.plan, b"broken")
        self.plan["tickets"][0]["expires"] = 1
        cache.install(self.plan, self.raw)
        self.assertIsNone(cache.ready())
        self.plan["tickets"][0]["expires"] = int(time.time()) + 300
        cache.install(self.plan, self.raw)
        self.assertTrue(cache.ready())
        self.assertIsNone(self.cache("another").ready())
        db = sqlite3.connect(cache.path)
        db.execute("UPDATE work SET parent=?", (b"corrupt",))
        db.commit()
        db.close()
        self.assertIsNone(cache.ready())

    def test_replay_after_process_restart_and_lost_ack(self):
        cache = self.cache()
        cache.install(self.plan, self.raw)
        cache.compute()
        self.assertIsNone(cache.ready())
        seen = {}

        def submit(method, path, data, content_type):
            query = parse_qs(urlsplit(path).query)
            ident, checksum = query["id"][0], query["sha256"][0]
            self.assertEqual(hashlib.sha256(data).hexdigest(), checksum)
            self.assertGreater(len(data), 0)
            self.assertEqual(len(data) % (39 * 12), 0)
            if ident not in seen:
                seen[ident] = data
                raise TimeoutError("ack lost")
            self.assertEqual(seen[ident], data)
            return json.dumps(dict(accepted=True, id=ident, sha256=checksum)).encode(), {}

        with self.assertRaises(TimeoutError):
            cache.replay(submit)
        self.assertFalse(self.cache().needs_work())
        self.cache().replay(submit)
        self.assertTrue(self.cache().needs_work())
        self.assertEqual(len(seen), 1)


class ScopeTests(unittest.TestCase):
    def test_revisions_restart_and_pending(self):
        mirror = LiveStateMirror()
        mirror.apply_sync_payload(dict(sync_version=2, sync_epoch=1, server_seq=2, full_resync=True))
        meta = dict(sync_epoch=1, generation=0, replace_size=True)
        mirror.apply_lease_context(39, 7, [], [], ["old"], 4, meta)
        mirror.apply_lease_context(39, 6, [], [], ["stale"], 3, meta)
        self.assertEqual(mirror.best_L[39], 7)
        self.assertEqual(mirror.watched(), {39: 4})
        update = dict(sync_version=2, sync_epoch=1, server_seq=6, covered=[39], win_total=1,
                      closed_basins={"39": ["new"]}, reopened_basins={"39": ["old"]})
        mirror.apply_sync_payload(update)
        mirror.apply_sync_payload(update)
        self.assertEqual(mirror.wins_count, 1)
        self.assertEqual(mirror.get_closed_basins(39), {"new"})
        pending = []
        mirror.add_pending(39, "temp", pending)
        self.assertTrue(mirror.is_closed(39, "temp"))
        mirror.clear_pending(pending)
        self.assertFalse(mirror.is_closed(39, "temp"))
        mirror.apply_sync_payload(dict(sync_version=2, sync_epoch=2, server_seq=0, full_resync=True,
                                       covered=[39], replace={"39": []}))
        mirror.apply_lease_context(39, 6, [], [], ["stale"], 9, meta)
        self.assertFalse(mirror.get_closed_basins(39))
        self.assertNotIn(39, mirror.best_L)
