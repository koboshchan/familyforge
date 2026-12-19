"""Generated test data only, no private packing inputs."""
import importlib.util
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import unittest
from unittest.mock import patch
import native_backend as backend
from fuzz import generate

ROOT = Path(__file__).resolve().parent

def raw(value):
    return json.dumps(value, separators=(",", ":")).encode()

class NativeTests(unittest.TestCase):
    def test_generated_single(self):
        rows = [dict(square_id="0", x="0", y="0", angle="0")]
        self.assertEqual(backend.native([(1, rows)]),
                         [[1, 0.0, "1."+"0"*50, "ok"]])

    def test_empty(self):
        self.assertEqual(backend.native([]), [])

    def test_determinism(self):
        tasks = [(n, rows) for _, n, rows in generate()]
        self.assertEqual(raw(backend.native(tasks, 1)),
                         raw(backend.native(tasks, 3)))

    def test_invalid_wire(self):
        for data in (b"", struct.pack("<I", 100001),
                     struct.pack("<III", 1, 0, 0),
                     struct.pack("<III", 1, 1, 2001)):
            with self.subTest(data=data):
                result = subprocess.run([str(ROOT/"checker"), "1"], input=data,
                                        capture_output=True, timeout=10)
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(result.stdout, b"")

    def test_bad_threads(self):
        result = subprocess.run([str(ROOT/"checker"), "0"],
                                input=struct.pack("<I", 0), capture_output=True,
                                timeout=10)
        self.assertNotEqual(result.returncode, 0)

    def test_explicit_python_fallback(self):
        class Metric:
            @staticmethod
            def _evaluate_puzzle_worker(task):
                return (task[0], 0.0, "official-result", "ok")
        with patch.object(sys, "argv", ["test", "--python"]):
            with patch.object(backend, "native", side_effect=AssertionError("native called")):
                self.assertEqual(backend.evaluate(1, [], Metric),
                                 (1, 0.0, "official-result", "ok"))

    def test_native_failure_does_not_become_certification(self):
        with patch.object(sys, "argv", ["test"]):
            with patch.object(backend, "native", side_effect=RuntimeError("native failed")):
                with self.assertRaisesRegex(RuntimeError, "native failed"):
                    backend.evaluate(1, [], None)

    @unittest.skipUnless(os.environ.get("OFFICIAL_METRIC"),
                         "set OFFICIAL_METRIC to unchanged Python reference")
    def test_916_reference_cases(self):
        spec = importlib.util.spec_from_file_location(
            "native_test_official", os.environ["OFFICIAL_METRIC"])
        metric = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = metric
        spec.loader.exec_module(metric)
        tasks = [(n, rows) for _, n, rows in generate()]
        self.assertEqual(len(tasks), 916)
        expected = [metric._evaluate_puzzle_worker(task) for task in tasks]
        self.assertEqual(raw(expected), raw(backend.native(tasks, 3)))

if __name__ == "__main__":
    unittest.main()
