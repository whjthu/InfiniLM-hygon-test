"""Local checks of the actual bound plan and guarded role interfaces."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import worker


class WorkerChecks(unittest.TestCase):
    def test_original_native_plan_is_rebound_only_at_declared_positions(self):
        plan, _ = worker.load(worker.HERE / "continuous-plan.json", 16384, worker.PLAN_SHA)
        train = Path("/private/train")
        actual, env = worker.rebind(plan, train, 49339)
        old = plan["command"]
        changed = [i for i, (a, b) in enumerate(zip(actual, old)) if a != b]
        self.assertEqual(changed, [0] + [old.index(key) + 1 for key in
                                        ("--dataset", "--output_dir", "--external_plugins", "--callbacks")])
        self.assertEqual(actual[1], "sft")
        for key, value in {"--max_steps": "25", "--warmup_ratio": "0.03", "--optim": "adamw_torch",
                           "--gradient_accumulation_steps": "4", "--dataloader_num_workers": "4",
                           "--per_device_train_batch_size": "1", "--torch_dtype": "bfloat16"}.items():
            self.assertEqual(actual[actual.index(key) + 1], value)
        self.assertEqual(env["NPROC_PER_NODE"], "8")
        self.assertEqual(env["MASTER_PORT"], "49339")
        self.assertEqual(env["OUTPUT_DIR"], train.as_posix())
        self.assertEqual(env["PYTHONPATH"], worker.PYTHONPATH)
        self.assertNotIn("--resume_from_checkpoint", actual)
        plan["command"] += ["--dataset", str(worker.VIEW)]
        with self.assertRaisesRegex(ValueError, "EXACT_UNIQUE_ORIGINAL_SWIFT_ARGUMENT"):
            worker.rebind(plan, train, 49339)

    def test_scope_and_pre_reject_replay_stale_wrong_boot_incomplete_inventory(self):
        request, sha, second = "b"*32, "a"*64, "c"*64
        root = worker.R / "results" / ("training-gemma-vizwiz-native-three-" + request)
        pci = [f"0000:{i:02x}:00.0" for i in range(8)]
        run = dict(request=request, parent=worker.PARENT, node=worker.NODE, root=str(root), root_GO=True,
                   ordinary_excluded=True, input_binding_SHA256=worker.INPUT_SHA, source_manifest_SHA256=sha,
                   pre_SHA256=second, holder_release_SHA256=second, port=49339, epoch=100,
                   native_deadline=2250, deadline=2490, boot_id="boot", pci=pci)
        pre = dict(request_id=request, phase="pre", node=worker.NODE, boot_id="boot", step="1103606.1",
                   kfd_holder_count=0, full_fd_inventory_performed=True, master_port=49339,
                   master_port_available=True, monotonic_ns=1_000_000_000, pci=pci)
        args = ("1103606.2", 101, 3_000_000_000, second, sha)
        self.assertEqual(worker.approved(run, pre, *args), root)
        for part, edits in ((run, dict(root_GO=False)), (run, dict(native_deadline=2400)),
                            (run, dict(input_binding_SHA256=sha)), (pre, dict(step="1103606.2")),
                            (pre, dict(request_id="c"*32)), (pre, dict(full_fd_inventory_performed=False)),
                            (pre, dict(boot_id="foreign")), (pre, dict(master_port_available=False))):
            with self.subTest(edits=edits), self.assertRaises(ValueError):
                worker.approved(dict(run, **edits) if part is run else run,
                                dict(pre, **edits) if part is pre else pre, *args)
        with self.assertRaisesRegex(ValueError, "EXACT_FRESH_ZERO_GRES"):
            worker.approved(run, pre, "1103606.2", 101, 46_000_000_001, second, sha)

    def test_source_and_cli(self):
        path = worker.HERE / worker.MANIFEST_NAME
        raw = path.read_bytes()
        signature = sha256(raw).hexdigest()
        with patch.object(worker, "readonly") as readonly:
            self.assertEqual(worker.source_manifest(signature), signature)
            readonly.assert_called_once_with(worker.HERE)
            with self.assertRaisesRegex(ValueError, "EXACT_STABLE_BOUND_WITNESS_BYTES"):
                worker.source_manifest("0"*64)
        self.assertEqual(set(json.loads(raw)), worker.FILES)
        cli = [sys.executable, "-I", "-S", "-B", str(worker.HERE / "worker.py")]
        for mode in ("verify-source", "run"):
            proc = subprocess.run([*cli, mode, "--help"], capture_output=True, text=True, check=True)
            self.assertIn("--manifest-sha", proc.stdout)
        import os
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="0", HIP_VISIBLE_DEVICES="-1", ROCR_VISIBLE_DEVICES="-1")
        bad = subprocess.run([*cli, "verify-source", "--manifest-sha", signature], env=env, capture_output=True)
        self.assertNotEqual(bad.returncode, 0)
        self.assertIn(b"EXACT_ZERO_VISIBLE_DEVICE_SOURCE_PREFLIGHT", bad.stderr)
        self.assertFalse({"torch", "swift", "transformers"}.intersection(sys.modules))


if __name__ == "__main__":
    unittest.main()
