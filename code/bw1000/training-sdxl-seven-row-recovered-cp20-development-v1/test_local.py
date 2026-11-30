"""Check frozen .6046 lineage and six-slot CP20 development comparison locally."""
from copy import deepcopy
import importlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import render

with tempfile.TemporaryDirectory() as directory:
    stage = Path(directory) / "one"
    stage.mkdir()
    for name, raw in render.members().items():
        (stage / name).write_bytes(raw)
    sys.path.insert(0, str(stage))
    checkpoint = importlib.import_module("checkpoint")
    plan = importlib.import_module("plan")
    comparison = importlib.import_module("comparison")
    import compare_dev
    sys.path.pop(0)


TRAINING = json.loads((render.REPO / render.PROOF).read_bytes())
READBACK = render.REPO / "local-only/sdxl-cp20-native-weight-identity-and-original-review-receipts-fe89a34e21b645139d2969c050b1e02c.json"
SCORE = render.REPO / "results/bw1000/2026-11-30/specialized-sdxl-seven-5785-six-pair-clip-development-comparison.json"


def manifest():
    rows = [dict(id=index) for index in range(7)]
    value = dict(schema="sdxl-native-lora-full-step-hip-v1", step=20, next_step=21,
                 boundary="after-complete-optimizer-scheduler-update", state_sha256=checkpoint.STATE_SHA,
                 contract=dict(hip=True, plan=dict(max_train_steps=25),
                               data=dict(records=rows, tree_sha256=checkpoint.TREE_SHA,
                                         ordered_sha256=plan.digest(plan.wire(rows).rstrip(b"\n")))),
                 files={checkpoint.MEMBER: dict(bytes=checkpoint.ADAPTER_BYTES, sha256=checkpoint.ADAPTER_SHA)})
    value["integrity_sha256"] = plan.digest(plan.wire(value).rstrip(b"\n"))
    return value


class Tests(unittest.TestCase):
    def test_actual_public_training_qualification_and_adapter_readback(self):
        raw = READBACK.read_bytes()
        self.assertEqual(render.digest(raw), "dbabd1b0091e3fa506ebbdfa47f718e02680f4f4d5b20f0adbe5f6d21c03058a")
        body = json.loads(raw)["response"]
        self.assertEqual(body["comparison_SHA256"], checkpoint.COMPARE_SHA)
        self.assertEqual(body["adapter"]["recovered"][checkpoint.MANIFEST],
                         {"bytes": checkpoint.MANIFEST_BYTES, "SHA256": checkpoint.CHECKPOINT_SHA})
        self.assertEqual(body["adapter"]["recovered"][checkpoint.MEMBER],
                         {"bytes": checkpoint.ADAPTER_BYTES, "SHA256": checkpoint.ADAPTER_SHA})
        fake = manifest()
        with patch.object(checkpoint, "ORDER_SHA", fake["contract"]["data"]["ordered_sha256"]):
            checkpoint.verify(TRAINING, fake)
            for field, value in (("step", 25), ("state_sha256", "0" * 64)):
                wrong = {**fake, field: value}
                with self.assertRaisesRegex(ValueError, "NATIVE_MANIFEST"):
                    checkpoint.verify(TRAINING, wrong)
            bad = deepcopy(TRAINING)
            bad["actual_accounting"]["training"][2] = "FAILED"
            with self.assertRaisesRegex(ValueError, "NATIVE_TERMINAL"):
                checkpoint.verify(bad, fake)

    def test_deployed_plan_and_runtime_are_same_exact_capsule(self):
        files = render.members()
        self.assertEqual(render.digest(files["PLAN.json"]),
                         "b4287b48cff81e86c740d446fa6314514f4102bad86f323dee6d83d679299dc4")
        self.assertIn(b'job == "1103606"', files["native.py"])
        self.assertIn(b'sdxl-seven-recovered-cp20-six-', files["owner.py"])
        self.assertIn(b'CP20_COMPARE, "/cp20-independent.json", "ro"', files["owner.py"])
        self.assertNotIn(b"5787", files["native.py"])
        self.assertIn(b"GPU_GO\": false", files["SOURCE_FILES.json"])

    def test_paired_mismatch_and_failure_denominator(self):
        fields = {name: "a" * 64 for name in ("raw_latent_SHA256", "prepared_latent_SHA256", "timesteps_SHA256")}
        baseline = {("base", i): fields.copy() for i in range(6)}
        prior = {("seven_row_cp25", i): fields.copy() for i in range(6)}
        new = [{**fields, "outcome": "completed"} for _ in range(5)] + [{"outcome": "error"}]
        facts = dict(adapter_manifest_SHA256=checkpoint.CHECKPOINT_SHA, adapter_SHA256=checkpoint.ADAPTER_SHA,
                     latent_manifest_SHA256=comparison.OLD_LATENTS, model_loads=1,
                     live_adapter=dict(active=comparison.NEW_ARM, strength=1., tensors=1120, SHA256=checkpoint.ADAPTER_SHA))
        doc = dict(only_new_arm=comparison.NEW_ARM, original_result_SHA256=comparison.OLD_RESULT, passed=False,
                   facts=facts, counts={"completed": 5, "error": 1, "missing": 0})
        old = {"facts": {"effective_scheduler_config_SHA256": "a" * 64}}
        with patch.object(compare_dev, "verify_bridge"):
            self.assertEqual(compare_dev.paired(old, baseline, prior, doc, new), doc["counts"])
            new[0]["prepared_latent_SHA256"] = "b" * 64
            with self.assertRaisesRegex(ValueError, "MATCHED_NOISE"):
                compare_dev.paired(old, baseline, prior, doc, new)

    def test_actual_pinned_cp25_score_and_incomplete_cohort(self):
        raw = SCORE.read_bytes()
        self.assertEqual(render.digest(raw), compare_dev.CP25_SCORE)
        rows = json.loads(raw)["result"]["results"]
        self.assertEqual(len(rows), 6)
        modified = [dict(row, recovered_cp20=row["seven_row_cp25"]) for row in rows]
        self.assertEqual(compare_dev.summarize(modified)["equal_family_delta"]["seven_row_cp25"], 0.)
        modified[0]["status"] = "missing"
        self.assertIsNone(compare_dev.summarize(modified)["equal_family_delta"]["seven_row_cp25"])


if __name__ == "__main__":
    sys.argv = [str(Path(__file__))]
    unittest.main()
