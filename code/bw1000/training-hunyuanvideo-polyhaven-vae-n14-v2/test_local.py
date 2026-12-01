"""Offline tests for exact predecessor and terminal boundaries in the M39 owner."""

from base64 import b64decode
from pathlib import Path
import json
import tempfile
import unittest

import gates
import render


REQUEST = "f" * 32


def observation():
    return json.loads(render.OBSERVATION.read_bytes())["response"]


class Handoff(unittest.TestCase):
    def setUp(self):
        self.history = observation()["gpu_history_6738_and_newer"]

    def closed_fixture(self):
        for row in self.history:
            if row[0] == gates.LATEST_STEP:
                row[2:4] = ["COMPLETED", "0:0"]
                row[8] = "2026-12-01T22:45:15"
                return row
        self.fail("missing known n14 accounting")

    def test_live_current_holder_beats_completed_older_holders(self):
        with self.assertRaisesRegex(ValueError, "NATURAL_TERMINAL_REQUIRED"):
            gates.standby_terminal(self.history, lambda host: host == gates.TARGET_NODE)

    def test_graceful_early_stop_is_not_a_full_window(self):
        self.assertTrue(gates.full_worker_window(10590, 1, 10591.25))
        self.assertFalse(gates.full_worker_window(10590, 1, 3000))
        self.assertFalse(gates.full_worker_window(10590, 1, float("inf")))

    def test_expired_claim_is_rejected_even_if_newer_gpu_is_already_terminal(self):
        holder = self.closed_fixture()
        self.assertEqual(gates.standby_terminal(self.history, lambda host: host == gates.TARGET_NODE), holder)
        later = holder.copy()
        later[0] = "1103606.9000"
        with self.assertRaisesRegex(ValueError, "SUPERSEDED_RECONCILE_CURRENT"):
            gates.standby_terminal(self.history + [later], lambda host: host == gates.TARGET_NODE)

    def test_terminal_gpu_distinguishes_failure_and_unknown(self):
        label = "m39-case-gpu"
        row = ["1103606.7000", label, "RUNNING", "0:0", "12", gates.TARGET_NODE,
               "cpu=8,gres/dcu=1,mem=128000M,node=1", "2026-12-01T22:50:15", "Unknown"]
        self.assertIsNone(gates.exact_gpu_terminal([], label))
        self.assertIsNone(gates.exact_gpu_terminal([row], label))
        row[2:4] = ["FAILED", "2:0"]
        row[-1] = "2026-12-01T22:50:27"
        self.assertIs(gates.exact_gpu_terminal([row], label), row)
        with self.assertRaisesRegex(ValueError, "AMBIGUOUS"):
            gates.exact_gpu_terminal([row, row], label)
        row[6] = "cpu=8,gres/dcu=2,mem=128000M,node=1"
        with self.assertRaisesRegex(ValueError, "RESOURCE_MISMATCH"):
            gates.exact_gpu_terminal([row], label)

    def test_gpu_deadline_shrinks_in_whole_minutes(self):
        self.assertEqual(gates.gpu_minutes(600, 20), 8)
        self.assertEqual(gates.gpu_minutes(600, 475), 1)
        with self.assertRaisesRegex(ValueError, "POST_BUDGET"):
            gates.gpu_minutes(600, 476)

    def test_new_source_preserves_artifact_and_device_worker(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "derived"
            recorded = render.render(output, REQUEST)
            self.assertFalse(recorded["submitted"])
            self.assertEqual(recorded["prior"], "1103606.6921")
            for name in ("contract.py", "encode_placement.py", "worker.py"):
                self.assertEqual((output/name).read_bytes(), (render.OLD/name).read_bytes())
            self.assertEqual((output/"readback.py").read_bytes(), render.READBACK.read_bytes())
            host = (output/"encode_controller.py").read_bytes()
            namespace = {"__name__": "fixture"}
            exec(compile(host, "<controlled fixture>", "exec"), namespace)
            host_text = host.decode()
            self.assertIn('if terminal is not None and time.time() < epoch + 570:', host_text)
            self.assertIn('need(pre_witness["node"] == NODE and pre_witness["pci"] == custody["pci"]', host_text)
            with self.assertRaisesRegex(ValueError, "EXACT_NEW_SCOPE"):
                namespace["exact_stage_claim"](dict(request=gates.OLD_M39, publication="f"*40,
                                                   ordinary_exclusion_until_post=True))
            stdin = Path(temp) / "wire.json"
            result = render.wire(output, "c"*40, stdin)
            self.assertFalse(result["submitted"])
            payload = json.loads(stdin.read_bytes())
            self.assertEqual(payload["request"], REQUEST)
            self.assertEqual(b64decode(payload["sources"]["worker.py"]), (render.OLD/"worker.py").read_bytes())
            carrier = stdin.with_suffix(".carrier.py")
            compile(carrier.read_bytes(), str(carrier), "exec")
            with self.assertRaises(FileExistsError):
                render.render(output, REQUEST)


if __name__ == "__main__":
    unittest.main()
