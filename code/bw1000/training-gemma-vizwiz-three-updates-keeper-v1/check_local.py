import importlib.util
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

here = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("keeper", here / "keeper.py")
k = importlib.util.module_from_spec(spec)
spec.loader.exec_module(k)
# Windows reports different creation timestamps for a path and its FD.
# The production Linux code continues requiring all five stat fields.
def local_stamp(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns

with patch.object(k, "stamp", local_stamp):
    base = k.base_modules()
REQUEST, WAVE, SIGN = "a"*32, "b"*32, "c"*64
OWNER = "training80-dcu-standby-" + WAVE[:12] + "-" + k.NODE
START, END = "2026-11-30T11:10:00", "2026-11-30T11:12:05"
HOLDER = [k.PARENT + ".6055", OWNER, "COMPLETED", "0:0", "125", k.NODE,
          "cpu=8,gres/dcu=8,mem=16G,node=1", START, END]
PCI = [f"0000:{i:02x}:00.0" for i in range(8)]
BEGIN = k.utc(START)
NOW = k.utc("2026-11-30T12:40:10")


class TestKeeper(unittest.TestCase):
    def receipt(self):
        release = dict(request=REQUEST, parent=k.PARENT, node=k.NODE, independent_observer=True,
                       standby_request=WAVE, holder_row=list(HOLDER), kind="EMPTY_AFTER_NATURAL_TERMINAL",
                       no_incumbent_signal=True,
                       original_standby_SHA256={n: SIGN for n in ("submission", "expected", "worker", "terminal")})
        data = {
            "submission-receipt.json": {"request": WAVE, "synthetic": True, "submit_records": [
                {"node": k.NODE, "parent": k.PARENT, "label": OWNER, "worker_seconds": 120}]},
            "expected.json": dict(request=WAVE, parent=k.PARENT, node=k.NODE, label=OWNER, seconds=120, pci=PCI),
            "worker.json": dict(node=k.NODE, step=HOLDER[0], synthetic=True, worker_pid=19, epoch=BEGIN + 1, pci=PCI),
            "terminal.json": dict(node=k.NODE, step=HOLDER[0], state="WORKER_RETURNED", epoch=BEGIN + 121)
        }
        return release, data

    def test_exact_standby_original_chain(self):
        release, data = self.receipt()
        read = lambda path, signature: data[path.name]
        term = base.slurm_accounting.is_terminal
        self.assertEqual(k.handoff(release, REQUEST, term, NOW, read), (HOLDER, PCI))
        data["terminal.json"]["epoch"] -= 1
        with self.assertRaisesRegex(ValueError, "EXACT_FULL_NATURAL_STANDBY_BUDGET"):
            k.handoff(release, REQUEST, term, NOW, read)
        release.update(kind="OBSERVED_OWNED_SYNTHETIC_RELEASE", signal=dict(
            authenticated_observer=True, exclusive_once=True, outcome_SHA256=SIGN, live_witness_SHA256=SIGN,
            step=HOLDER[0], worker_PID=19, worker_SHA256=SIGN, signal="TERM", returncode=0, epoch=BEGIN + 110))
        self.assertEqual(k.handoff(release, REQUEST, term, NOW, read), (HOLDER, PCI))
        release["signal"]["worker_PID"] = 20
        with self.assertRaisesRegex(ValueError, "EXACT_PREVIOUS_AUTHENTICATED_OWNED_SIGNAL_CHAIN"):
            k.handoff(release, REQUEST, term, NOW, read)
        release["holder_row"][2] = "RUNNING"
        with self.assertRaisesRegex(ValueError, "EXACT_NUMBERED_TERMINAL"):
            k.handoff(release, REQUEST, term, NOW, read)

    def test_grant_is_current_and_pin_complete(self):
        grant = dict(request=REQUEST, parent=k.PARENT, node=k.NODE, label=k.label(REQUEST), input_binding_SHA256=k.INPUT_SHA,
                     compute_manifest_SHA256=k.COMPUTE_SHA, preflight_result_SHA256=k.PREFLIGHT_SHA,
                     independent_preflight_SHA256=k.INDEPENDENT_PREFLIGHT_SHA, holder_release_SHA256=SIGN,
                     keeper_manifest_SHA256=SIGN, source_publication="d"*40, root_GO=True, ordinary_excluded=True,
                     single_gpu_attempt=True, port=49341, issued_epoch=NOW-5, valid_until=NOW+2450)
        self.assertEqual(k.grant_gate(grant, SIGN, SIGN, NOW), REQUEST)
        for delta in (dict(issued_epoch=NOW-66), dict(valid_until=NOW+2399),
                      dict(port=29932), dict(ordinary_excluded=False), dict(keeper_manifest_SHA256="f"*64)):
            with self.subTest(delta=delta), self.assertRaisesRegex(ValueError, "EXACT_CURRENT_ROOT_AUTHORITY"):
                k.grant_gate(dict(grant, **delta), SIGN, SIGN, NOW)

    def test_controller_reuse_and_both_live_views(self):
        controller = k.configure_controller(base, REQUEST)
        actual = controller.step_argv("gpu", ["frozen-worker"], 2100)
        self.assertEqual(actual[-1], "frozen-worker")
        for bit in ("--jobid=1103606", "--exact", "--immediate=5", "--threads=1", "--kill-on-bad-exit=1",
                    "--gres=dcu:8", "--mem=224000M", "-c64", "--job-name="+k.label(REQUEST)+"-gpu"):
            self.assertIn(bit, actual)
        self.assertIn("--gres=none", controller.step_argv("post", ["physical"], 90))
        row = [k.PARENT, "selection", "RUNNING", "0:0", "100", k.NODE, "cpu=640,node=40", START, "Unknown"]
        class Clock:
            def left(self, *_):
                return 120
        def fake(argv, _):
            if argv[:3] == ["scontrol", "show", "job"]:
                return f"JobId={k.PARENT} JobState=RUNNING UserId=example({k.UID}) NodeList={k.NODE} EndTime=2030-11-30T23:30:00"
            if argv[0] == "squeue":
                return queue
            if argv[:3] == ["scontrol", "show", "step"]:
                return control
            if argv[0] == "sacct":
                return "\n".join("|".join(a) for a in [row, HOLDER, k.PREFLIGHT_ROW, *extra])
            raise AssertionError(argv)
        queue, control, extra = "", "", []
        with patch.object(k.time, "time", return_value=NOW):
            k.census(Clock(), base, REQUEST, HOLDER, command=fake)
            queue = f"1103606.6129|{k.NODE}"
            with self.assertRaisesRegex(ValueError, "LIVE_SQUEUE"):
                k.census(Clock(), base, REQUEST, HOLDER, command=fake)
            queue = ""
            control = f"StepId=1103606.6129 State=RUNNING NodeList={k.NODE}"
            with self.assertRaisesRegex(ValueError, "LIVE_SCONTROL"):
                k.census(Clock(), base, REQUEST, HOLDER, command=fake)
            control = ""
            later = list(HOLDER)
            later[:2] = ["1103606.6129", "new-holder"]
            extra.append(later)
            with self.assertRaisesRegex(ValueError, "LATER_GPU"):
                k.census(Clock(), base, REQUEST, HOLDER, command=fake)

    def test_source_closure_exact(self):
        raw = (here / "SOURCE_FILES.json").read_bytes()
        with patch.object(k, "stamp", local_stamp):
            k.verify_keeper(k.sha256(raw).hexdigest())
            with self.assertRaisesRegex(ValueError, "EXACT_FILE_IDENTITY_AND_SHA"):
                k.verify_keeper("0"*64)


if __name__ == "__main__":
    unittest.main()
