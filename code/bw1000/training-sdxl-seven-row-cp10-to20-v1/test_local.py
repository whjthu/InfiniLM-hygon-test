import ast
from hashlib import sha256
import json
from pathlib import Path
import tarfile
import unittest

import compare_cp20 as cp
import render
import stop_at_20 as stop

REPO = Path(__file__).resolve().parents[3]
OLD = REPO / "local-only/training-sdxl-style18-public-candidate-cli-v1-original"
ARCHIVE = REPO / "results/bw1000/2026-11-30/specialized-sdxl-seven-5780-native-25-and-cp20-recovery.json"


class Tests(unittest.TestCase):
    def test_native_exact_providers_and_normal_finalization_anchors(self):
        bundle = render.sources()
        ns = {"__name__": "fixture_derive"}
        exec(compile(bundle["derive.py"], "derive.py", "exec"), ns)
        stock = (OLD/"candidate-source-root/examples/text_to_image/train_text_to_image_lora_sdxl.py").read_bytes()
        backend = (OLD/"sdxl_training_196501.py").read_bytes()
        with tarfile.open(REPO/"code/bw1000/training-framework-bd24ec3-v1/FRAMEWORK.tar.gz") as tar:
            helper = tar.extractfile("framework/generation/src/genmlu/sdxl_training_resume_checkpoint.py").read()
        pair = {"train_text_to_image_lora_sdxl.py": ns["trainer_source"](stock),
                "sdxl_hip_common.py": ns["backend_source"](backend),
                "sdxl_hip_checkpoint.py": ns["helper_source"](helper)}
        doc = cp.original_archive(ARCHIVE)
        self.assertEqual({k: sha256(v).hexdigest() for k,v in pair.items()}, doc["native_result"]["source_SHA256"])
        p = stop.trainer_patch(pair["train_text_to_image_lora_sdxl.py"])
        self.assertEqual(p.count(b"if global_step == 20:"), 2)
        self.assertLess(p.index(b"genmlu_session.save_checkpoint(Path(save_path)"), p.index(b"if global_step == 20:"))
        self.assertLess(p.index(b"handle.write(json.dumps(record"), p.index(b"if global_step == 20:"))
        self.assertLess(p.index(b"if global_step == 20:"), p.index(b"accelerator.wait_for_everyone()",p.index(b"if global_step == 20:")))
        b = stop.backend_patch(pair["sdxl_hip_common.py"])
        self.assertIn(b'"--max_train_steps",\n        str(max_steps)', b)
        self.assertIn(b"range(resume_step + 1, terminal_step + 1)", b)
        self.assertIn(b'command.insert(1, config[\'stop_bootstrap\'])', b)
        self.assertIn(b"--gencuda_external_resume_from_checkpoint", b)
        ast.parse(p)
        ast.parse(b)
        with self.assertRaisesRegex(ValueError, "trainer bytes differ"):
            stop.trainer_patch(pair["train_text_to_image_lora_sdxl.py"] + b" ")

    def test_continuous_exact_updates_and_first_difference(self):
        orig = [dict(global_step=i, sample_witness={"noise": str(i)}, loss=float(i), grad_norm=1.0) for i in range(1,26)]
        new = [dict(row) for row in orig[10:20]]
        self.assertEqual(cp.compare_updates(orig, new), {})
        new[2]["sample_witness"] = {"noise": "other"}
        new[2]["loss"] = 0.0
        self.assertEqual(cp.compare_updates(orig, new), {"13": ["sample_witness","loss"]})
        with self.assertRaisesRegex(ValueError, "COMPLETE_EXACT_10"):
            cp.compare_updates(orig, new[:-1])

    def test_new_owner_label_assets_and_sole_resume_arm(self):
        files = render.sources()
        text = files["run.py"]
        self.assertEqual(text.count(b'namespace["run_sdxl_training"]('), 1)
        self.assertIn(b'cp.original_path(args.original, archive, 10)', text)
        self.assertIn(b'resume, 11, 20, records', text)
        self.assertIn(b'sdxl-seven-row-native-cp10-to20-', files["owner.py"])
        self.assertIn(b'(original, original.as_posix(), "ro")', files["owner.py"])
        self.assertEqual(json.loads(files["archive.json"])["training_ledgers"]["continuous"]["visible_rows"], 25)
        self.assertIn(b'native["input_rows"] == 7', files["owner.py"])
        self.assertIn(b'**result, input_rows=len(records)', text)


if __name__ == "__main__":
    unittest.main()
