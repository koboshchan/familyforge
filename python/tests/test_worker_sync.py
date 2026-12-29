import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

from familyforge.forge_v3_client import FamilyForgeV3Client


class WorkerSyncTest(unittest.TestCase):
    def test_lease_does_not_skip_other_sizes(self):
        client = FamilyForgeV3Client("http://localhost", "test", Path("."))
        mirror = client.mirror
        replies = [
            {"full_resync": True, "sync_epoch": 123, "server_seq": 4},
            {"sync_epoch": 123, "server_seq": 10, "best_L": {"39": 6.9},
             "closed_basins": {"39": ["done"]}, "wins": 1},
            {"sync_epoch": 123, "server_seq": 11, "reopened_basins": {"39": ["done"]}},
            {"full_resync": True, "sync_epoch": 124, "server_seq": 1, "best_L": {"39": 7.5}},
        ]
        with patch.object(client, "_request_json", side_effect=replies) as request:
            client.sync_once()
            mirror.apply_lease_context(26, 7.0, [{"blob_hash": "p"}], [], [], server_seq=9)
            mirror.remember_parent(26, "p", b"layout")
            client.sync_once()
            query = parse_qs(urlsplit(request.call_args.args[1]).query)
            self.assertEqual(query["since"], ["4"])
            self.assertEqual(query["epoch"], ["123"])
            self.assertEqual(mirror.best_L, {26: 7.0, 39: 6.9})
            self.assertEqual(mirror.closed_basins[39], {"done"})
            self.assertEqual(mirror.wins_count, 1)
            self.assertEqual(mirror.elite_parent(26, "p"), b"layout")
            client.sync_once()
            mirror.apply_lease_context(39, 0, None, [], ["done"], server_seq=10)
            self.assertFalse(mirror.closed_basins[39])
            client.sync_once()
            self.assertEqual(mirror.seq, 1)
            self.assertEqual(mirror.best_L, {39: 7.5})
            self.assertFalse(mirror.closed_basins)

    def test_legacy_events(self):
        client = FamilyForgeV3Client("http://localhost", "test", Path("."))
        payload = {"server_seq": 5, "events": [
            {"kind": "basin_closed", "n": 39, "data": {"graph_hash": "old"}}
        ]}
        self.assertEqual(client.mirror.apply_sync_payload(payload), 1)
        self.assertEqual(client.mirror.closed_basins[39], {"old"})
