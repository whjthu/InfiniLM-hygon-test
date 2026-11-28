"""Real RSS-v2 classifier and same-dirfd sequence fixtures."""
from importlib.util import spec_from_file_location, module_from_spec
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
RSS = HERE.parent / "training-gemma-usgs72-resume20to25-supervisor-v1/rss_monitor.py"
spec = spec_from_file_location("owned_probe_fixture", HERE / "probe.py")
probe = module_from_spec(spec)
spec.loader.exec_module(probe)


class RSSFixtures(unittest.TestCase):
    def test_actual_v2_reader_is_frozen(self):
        module = probe.rss_module(RSS)
        self.assertEqual(module.RSS_SOFT_BYTES, 256 * 1024**3)
        self.assertEqual(probe.sha(RSS.read_bytes()), probe.PIN)
        with tempfile.TemporaryDirectory() as dirname:
            path = Path(dirname).resolve() / "tampered.py"
            path.write_bytes(RSS.read_bytes() + b"\n")
            with self.assertRaisesRegex(ValueError, "EXACT_STABLE_SOURCE_PIN"):
                probe.rss_module(path)

    def test_bounded_stat_flags_and_seven_exact_scalars(self):
        values = ["R"] + ["0"] * 19
        values[1], values[6], values[19] = "17", "4194304", "16383333"
        raw = ("5 (test with ) and spaces) " + " ".join(values)).encode()
        stat = probe.parse_stat(raw)
        self.assertEqual(stat, dict(PID=5, PPID=17, flags=4194304, state="R", startticks=16383333))
        self.assertEqual(probe.parse_statm(b"123 12 5 1 0 21 0\n")["pages"]["resident"], 12)
        self.assertEqual(probe.parse_statm(b"0 0 0 0 0 0 0\n")["pages"]["resident"], 0)
        for bad in (b"0 0\n", b"5 -1 0 0 0 0 0\n", b"1 1 1 1 1 1 1\n0 0 0 0 0 0 0\n"):
            with self.assertRaisesRegex(ValueError, "EXACT_SEVEN_STATM_SCALARS"):
                probe.parse_statm(bad)

    def test_same_fd_missing_vm_rss_is_never_imputed(self):
        module = probe.rss_module(RSS)
        active = dict(PID=101, PPID=5, flags=117, state="R", startticks=98765)
        terminal = dict(active, state="Z", flags=246)
        args = dict(PID=101, startticks=98765)
        logs = []

        def stub(fd, leaf, size):
            logs.append((fd, leaf, size))
            return b"State:\tR (running)\n" if leaf == "status" else b"100 4 2 1 0 9 0\n"

        with patch.object(probe, "read_dirfd", side_effect=stub), patch.object(probe, "state", side_effect=[active, active]):
            row = probe.observation_pair(module, 27, args, release=lambda: logs.append(("release",)))
        self.assertEqual(row["rss_original_classifier"]["classification"], "LIVE_MISSING_RSS")
        self.assertIsNone(row["rss_original_classifier"]["RSS_bytes"])
        self.assertEqual(row["statm_at_status"]["pages"]["resident"], 4)
        self.assertEqual(logs[1], ("release",))
        self.assertTrue(all(item[0] == 27 for item in logs if len(item) > 1))
        with patch.object(probe, "read_dirfd", side_effect=stub), patch.object(probe, "state", side_effect=[active, terminal]):
            row = probe.observation_pair(module, 27, args, ready=lambda: {"ready": True})
        self.assertEqual(row["rss_original_classifier"]["classification"], "EXITED_DURING_SAMPLE")
        self.assertEqual(row["stat_after"]["flags"], 246)

    @unittest.skipUnless(sys.platform == "linux", "Linux procfs/pidfd contract required")
    def test_real_owned_subprocess_controls(self):
        original = probe.rss_module(RSS)
        deadline = time.monotonic() + 20
        cases = [probe.run_child(original, label, code, deadline) for label, code in
                 (("resident", 0), ("normal_exit", 0), ("nonzero_exit", 7), ("immediate_race", 0))]
        check = probe.inspect_cases(cases)
        self.assertTrue(check["resident_control_passed"])
        self.assertTrue(check["exit_controls_waited_expected"])
        self.assertTrue(check["deterministic_exit_in_stat_status_bracket"])
        self.assertFalse(check["unknown_imputed_as_zero"])


if __name__ == "__main__":
    unittest.main()
