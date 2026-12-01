import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from training_pipeline import advance, initialize, resolve_root, status, write_once
from training_pipeline_assets import prepare_asset
from training_pipeline_contracts import STAGES, need_shared_storage, sha_file, spec_contract, verify_result
from training_pipeline_stage_adapter import launch as launch_adapter

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "tools/training_pipeline.py"
WORKER = REPO / "tools/training_pipeline_smoke_worker.py"


def smoke_spec():
    return {
        "schema": 1, "profile": "smoke", "case": "smoke.cpu", "run_id": "cpu-smoke",
        "plan": {"updates": 8, "resume_step": 4, "evaluation_examples": 2, "numeric_tolerance": 0,
                 "evaluation_metrics": {"mse": "lower"}},
        "stages": {stage: {"script": WORKER.relative_to(REPO).as_posix(), "sha256": sha_file(WORKER),
                           "mode": "host", "args": [], "timeout_seconds": 25}
                   for stage in STAGES},
    }


class TrainingPipelineTests(unittest.TestCase):
    def test_accepts_both_shared_filesystems_and_rejects_local_disks(self):
        with tempfile.TemporaryDirectory() as target:
            root = Path(target)
            for filesystem in ("afs", "openafs", "nfs", "nfs4", "ext4", "overlayfs"):
                result = subprocess.CompletedProcess([], 0, stdout=filesystem+"\n")
                with self.subTest(filesystem=filesystem), patch("subprocess.run", return_value=result):
                    if filesystem in ("ext4", "overlayfs"):
                        with self.assertRaisesRegex(ValueError, "shared AFS or NFS"):
                            need_shared_storage(root)
                    else:
                        self.assertEqual(filesystem, need_shared_storage(root))

    def test_rejects_download_larger_than_available_shared_storage(self):
        from collections import namedtuple
        usage = namedtuple("Usage", "total used free")(100, 99, 1)
        with tempfile.TemporaryDirectory() as target:
            root = Path(target)
            record = dict(path="weights.bin", sha256="a"*64, bytes=2, url="https://example.invalid/weights.bin")
            with patch("training_pipeline_assets.need_shared_storage", return_value="nfs"), \
                 patch("training_pipeline_assets.disk_usage", return_value=usage), \
                 patch("training_pipeline_assets.urlopen") as download:
                with self.assertRaisesRegex(ValueError, "Insufficient shared storage"):
                    prepare_asset(root, record, True)
                download.assert_not_called()

    def test_full_subprocess_pipeline_and_distinct_restore(self):
        with tempfile.TemporaryDirectory() as target:
            root = Path(target)
            spec = smoke_spec()
            specpath = root / "spec.json"
            write_once(specpath, spec)

            def invoke(action):
                command = [sys.executable, "-B", str(SCRIPT), action, "--smoke",
                           "--spec", str(specpath), "--afs-root", target]
                return json.loads(subprocess.check_output(command, timeout=40))

            self.assertEqual("READY", invoke("status")["stages"][0]["state"])
            self.assertFalse((root / spec["run_id"]).exists())
            for i in range(len(STAGES)):
                report = invoke("advance")
                self.assertEqual(["PASSED"] * (i + 1), [row["state"] for row in report["stages"][:i+1]])
            self.assertTrue(report["delivered"])
            self.assertTrue(invoke("advance")["delivered"])
            run = root / spec["run_id"]
            result = lambda stage: json.loads((run/stage/"0001"/"accepted.json").read_bytes())["result"]
            self.assertEqual(8, result("train")["metrics"]["updates"])
            self.assertEqual(4, result("resume")["metrics"]["updates"])
            self.assertNotEqual(result("train")["metrics"]["process_id"], result("resume")["metrics"]["process_id"])
            score = result("evaluate")["metrics"]["scores"]["mse"]
            self.assertLess(score["target"], score["reference"])
            self.assertEqual(3, len(result("performance")["metrics"]["target"]))

    def test_failed_command_can_only_retry_with_a_fix(self):
        with tempfile.TemporaryDirectory() as target:
            root = Path(target)
            spec = smoke_spec()
            run = initialize(root, spec)
            failed = subprocess.CompletedProcess(["worker"], 4)
            with patch("training_pipeline.subprocess.run", return_value=failed) as command:
                self.assertEqual("FAILED", advance(run, root, REPO, spec)["stages"][0]["state"])
                self.assertEqual("FAILED", advance(run, root, REPO, spec)["stages"][0]["state"])
                self.assertEqual(1, command.call_count)
                self.assertEqual(2, advance(run, root, REPO, spec, retry="dependency repaired")["stages"][0]["attempt"])
                self.assertEqual(2, command.call_count)

    def test_known_pending_and_unknown_submission_do_not_relaunch(self):
        with tempfile.TemporaryDirectory() as target:
            root = Path(target)
            spec = smoke_spec()
            run = initialize(root, spec)
            attempt = run / "prepare/0001"
            attempt.mkdir(parents=True)
            claimed = {"run_id": spec["run_id"], "stage": "prepare"}
            write_once(attempt / "intent.json", {"identity": claimed, "mode": "slurm"})

            def observe(submission):
                self.assertEqual("100.4", submission["job_id"])
                return {"state": "QUEUED"}

            with patch("training_pipeline.subprocess.run") as command:
                self.assertEqual("RECONCILE", advance(run, root, REPO, spec, lookup=observe)["stages"][0]["state"])
                with self.assertRaises(ValueError):
                    advance(run, root, REPO, spec, retry="guessing")
                write_once(attempt / "submitted.json", {"identity": claimed, "owner": "worker", "job_id": "100.4",
                                                       "job_name": "pipeline-case"})
                output = advance(run, root, REPO, spec, lookup=observe)["stages"][0]
                self.assertEqual(("QUEUED", "100.4", 1), (output["state"], output["job_id"], output["attempt"]))
                still = advance(run, root, REPO, spec, lookup=lambda _: {"state": "RECONCILE"})["stages"][0]
                self.assertEqual("RECONCILE", still["state"])
                command.assert_not_called()

    def test_restart_rejects_a_different_frozen_plan_and_wrong_storage_mode(self):
        with tempfile.TemporaryDirectory() as target:
            root = Path(target)
            spec = smoke_spec()
            initialize(root, spec)
            spec["plan"]["updates"] += 1
            with self.assertRaises(ValueError):
                initialize(root, spec)
            with self.assertRaises(ValueError):
                resolve_root(root, spec, smoke=False)
            spec["stages"]["train"]["mode"] = "slurm"
            with self.assertRaises(ValueError):
                spec_contract(spec)

    def test_split_and_artifact_integrity_are_independent_gates(self):
        with tempfile.TemporaryDirectory() as target:
            root = Path(target)
            spec = smoke_spec()
            run = initialize(root, spec)
            output = advance(run, root, REPO, spec)
            self.assertEqual("PASSED", output["stages"][0]["state"])
            data = json.loads((run/"prepare/0001/accepted.json").read_bytes())["result"]
            record = data["artifacts"]["splits"]
            split_path = run / record["path"]
            splits = json.loads(split_path.read_bytes())
            splits["holdout"] = [splits["train"][0]]
            split_path.write_text(json.dumps(splits), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Artifact (size|SHA)"):
                verify_result("prepare", data, spec, {}, run, workspace=root)
            record.update(sha256=sha_file(split_path), bytes=split_path.stat().st_size)
            with self.assertRaisesRegex(ValueError, "overlapping"):
                verify_result("prepare", data, spec, {}, run, workspace=root)

    def test_existing_launcher_bridge_preserves_the_exact_returned_handle(self):
        with tempfile.TemporaryDirectory() as target:
            root = Path(target).resolve()
            spec = smoke_spec()
            run = initialize(root, spec)
            attempt = run / "prepare/0001"
            attempt.mkdir(parents=True)
            launcher = root / "fake_guard.py"
            launcher.write_text(
                "import os,json\n"
                "from pathlib import Path\n"
                "Path(os.environ['HYGON_PIPELINE_RESPONSE']).write_text(json.dumps("
                "{'job_id':'100.4','job_name':'case-one','owner':'worker'}))\n", encoding="utf-8")
            descriptor = root / "descriptor.json"
            write_once(descriptor, dict(entry=launcher.name, sha256=sha_file(launcher), argv=[],
                                        response_file="original-receipt.json"))
            current = {"stage": "prepare", "attempt": 1}
            launch_adapter(dict(identity=current, run_root=str(run), attempt_root=str(attempt), mode="slurm"),
                           descriptor, sha_file(descriptor), root)
            output = json.loads((attempt/"submitted.json").read_bytes())
            self.assertEqual(dict(identity=current, job_id="100.4", job_name="case-one", owner="worker"), output)


if __name__ == "__main__":
    unittest.main()
