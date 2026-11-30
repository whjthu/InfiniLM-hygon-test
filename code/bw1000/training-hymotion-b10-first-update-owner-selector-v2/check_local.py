import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import render


class B10ExactSelector(unittest.TestCase):
    def setUp(self):
        self.files = render.render()
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.stage = Path(work.name).resolve()
        for name, raw in self.files.items():
            (self.stage / name).write_bytes(raw)
        sys.path.insert(0, str(self.stage))
        self.addCleanup(sys.path.pop, 0)
        namespace = {"__file__": str(self.stage / "owner.py"), "__name__": "exact_b10_owner"}
        exec(compile(self.files["owner.py"], str(self.stage / "owner.py"), "exec"), namespace)
        self.namespace = namespace

    def call(self, rows):
        n = self.namespace
        with patch.dict(n, {"query": lambda *args: rows, "in_step": lambda *_: True}), patch.object(
                n["os"], "geteuid", return_value=n["UID"], create=True), patch.object(
                n["socket"], "gethostname", return_value=n["NODE"]), patch.object(
                Path, "cwd", return_value=Path("/")), patch.dict(n["os"].environ,
                {"SLURM_JOB_ID": "1103606", "SLURM_STEP_ID": "99999", "SLURM_CPUS_PER_TASK": "2",
                 "SLURM_STEP_GPUS": "", "SLURM_GPUS_ON_NODE": "0"}):
            return n["site"]("c"*32, "pre")

    def test_exact_live_match_with_parent_siblings(self):
        candidate = "StepId=1103606.99999 State=RUNNING NodeList=f13r1n14 " + (
            "Name=hymotion-b10-first-update-cccccccccccc-pre TRES=cpu=2,mem=4G,node=1")
        rows = [f"StepId=1103606.{index} State=RUNNING NodeList=f13r1n12 Name=other TRES=cpu=1,mem=256M,node=1"
                for index in range(46)]
        self.assertEqual(self.call([*rows[:20], candidate, *rows[20:]]), "1103606.99999")
        for wrong in (rows, [*rows, candidate, candidate],
                      [*rows, candidate.replace("NodeList=f13r1n14", "NodeList=f13r1n12")],
                      [*rows, candidate.replace("Name=hymotion", "Name=other")],
                      [*rows, candidate.replace("State=RUNNING", "State=COMPLETED")],
                      [*rows, candidate.replace("mem=4G", "mem=8G")],
                      [*rows, candidate + ",gres/dcu=1"]):
            with self.assertRaisesRegex(ValueError, "EXACT_RUNNING_NUMBERED_STEP_LABEL_AND_TRES"):
                self.call(wrong)

    def test_exact_causal_receipt_and_unchanged_seven_members(self):
        repo = render.HERE.parents[2]
        raw = (repo / f"local-only/hymotion-6212-exact-slurm-selector-behavior-{render.SELECTOR_PROOF}.json").read_bytes()
        self.assertEqual(render.pin(raw)["SHA256"], render.SELECTOR_PROOF_SHA)
        control = json.loads(raw)["response"]["queries"]
        self.assertEqual([len(control[step]["exact"]) for step in ("1103606.6146","1103606.6212","1103606.987654")],
                         [1, 0, 0])
        for member, data in self.files.items():
            if member not in {"owner.py", "SOURCE_FILES.json"}:
                self.assertEqual(data, (render.BASE / member).read_bytes())
        self.assertEqual(self.files["owner.py"].replace(render.NEW, render.OLD, 1),
                         (render.BASE / "owner.py").read_bytes())
        cli = subprocess.run([sys.executable, "-I", "-S", "-B", str(self.stage/"owner.py"), "start", "--help"],
                             check=True, capture_output=True, text=True)
        self.assertIn("--release-sha", cli.stdout)


if __name__ == "__main__":
    unittest.main()
