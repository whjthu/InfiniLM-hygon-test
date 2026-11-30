"""Real source render and bounded receipt regression without accelerator calls."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from hashlib import sha256

from pair_contract import ARTIFACTS, CACHE, ORIGINAL_BACKEND, SAMPLE, compare, digest
from paired_worker import instrument
from render import HERE, render


class Pair(unittest.TestCase):
    def test_frozen_backend_and_owner(self):
        path = HERE.parent / "training-hymotion-A100-transformer-meta-CPU-v1/hy_motion_training.py"
        raw = path.read_bytes().replace(b"        pipeline.load_in_demo(str(checkpoint_path), build_text_encoder=False)",
                                       b"        load_publisher_pipeline(pipeline, checkpoint_path, torch)")
        self.assertEqual(sha256(raw).hexdigest(), ORIGINAL_BACKEND)
        observed = instrument(raw)
        self.assertEqual(observed.count(b"            optimizer.step()"), 1)
        self.assertEqual(observed.count(b'"AdamW_optimizer_step_returned": True'), 1)
        compile(observed, str(path), "exec")
        with self.assertRaisesRegex(ValueError, "EXACT_ORIGINAL_SEALED_6219_PROJECTION"):
            instrument(raw + b"\n")
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "build"
            self.assertEqual(render(out)["SHA256"], digest((out / "SOURCE_FILES.json").resolve()))
            self.assertIn(b'/owner-code/paired_worker.py", "pair"', (out / "guest_guard.py").read_bytes())
            subprocess.run([sys.executable, "-I", "-S", "-B", str(out / "owner.py"), "--help"],
                           capture_output=True, check=True)
            with self.assertRaises(FileExistsError):
                render(out)

    def test_pair_identifies_replay_wrong_bind_and_step2_differences(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            step = "1103606.9000"

            def row(idx, first, last):
                return dict(global_step=idx, sample_id=SAMPLE, epoch=idx - 1, cursor=0, applied_lr=1e-4,
                            AdamW_optimizer_step_returned=True, loss=1.0, grad_norm=0.1, operand_SHA256="f" * 64,
                            adapter_before=first * 64, adapter_after=last * 64)

            def cp(idx):
                return dict(global_step=idx, next_global_step=idx+1, next_data_epoch=idx, next_data_cursor=0,
                            contract_SHA256="c" * 64, **{name: str(idx) * 64 for name in
                            ("adapter_SHA256", "optimizer_SHA256", "RNG_SHA256", "integrity_SHA256")})

            def create(kind, pid, rows, checkpoints, restore):
                out = root / kind
                out.mkdir(exist_ok=True)
                for key in ARTIFACTS[kind] - {"steps.ndjson"}:
                    path = out / key
                    path.parent.mkdir(exist_ok=True)
                    path.write_text(kind + key, encoding="utf-8")
                (out / "steps.ndjson").write_text("".join(json.dumps(item) + "\n" for item in rows), encoding="utf-8")
                files = {name: digest(out / name) for name in ARTIFACTS[kind]}
                (out / "arm.json").write_text(json.dumps(dict(arm=kind, step=step, pid=pid, planned_updates=len(rows),
                    actual_updates=len(rows), records=rows, checkpoints=checkpoints, files=files,
                    source_base_SHA256=ORIGINAL_BACKEND, effective_backend_SHA256="0" * 64,
                    training_manifest_SHA256=CACHE, frames=128, feature_dim=201, restored=restore,
                    initial_adapter_SHA256=rows[0]["adapter_before"])), encoding="utf-8")
                return files

            second = row(2, "1", "2")
            c = create("continuous", 101, [row(1, "0", "1"), second], {"1": cp(1), "2": cp(2)}, None)
            restored = dict(cp(1), checkpoint_SHA256=c["checkpoint-1/state.pt"], native_restored_state_and_RNG_exact=True)
            create("resume", 102, [second], {"2": cp(2)}, restored)
            result = compare(root, step)
            self.assertTrue(result["recovered_exactly"])
            self.assertFalse(result["CP2_wire_equal"])
            self.assertEqual(result["actual_updates"], 3)
            create("resume", 102, [dict(second, loss=1.5)], {"2": cp(2)}, restored)
            self.assertFalse(compare(root, step)["recovered_exactly"])
            create("resume", 102, [second], {"2": cp(2)}, dict(restored, checkpoint_SHA256="a" * 64))
            with self.assertRaisesRegex(ValueError, "EXACT_NEW_PROCESS"):
                compare(root, step)
            create("resume", 101, [second], {"2": cp(2)}, restored)
            with self.assertRaisesRegex(ValueError, "EXACT_NEW_PROCESS"):
                compare(root, step)


if __name__ == "__main__":
    unittest.main()
