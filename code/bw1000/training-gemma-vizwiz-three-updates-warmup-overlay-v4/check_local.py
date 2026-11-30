import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import ModuleType
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import render

FILES, MF_COMPUTE, MF = render.package()
keeper = ModuleType("keeper_v4")
keeper.__file__ = str(render.HERE / "keeper.py")
exec(compile(FILES["keeper.py"], "keeper.py", "exec"), keeper.__dict__)
REQ, PROBE, D = "a"*32, "b"*32, "c"*64
ROW = ["1103606.6160", "vizwiz-warmup-overlay-preflight-" + PROBE[:12], "COMPLETED", "0:0",
       "2", keeper.NODE, "cpu=2,mem=8G,node=1", "2026-11-30T14:20:00", "2026-11-30T14:20:02"]


class OverlayV4(unittest.TestCase):
    def test_source_replaces_one_observer_and_keeps_baseline_framework(self):
        prior = render.load(render.V3, render.V3_SOURCE).render()[0]
        different = {key for key in prior if FILES[key] != prior[key]}
        self.assertEqual(different, {"SOURCE_FILES.json", "keeper.py", "compute/SOURCE_FILES.json", "compute/worker.py"})
        self.assertEqual(set(FILES) - set(prior), {"overlay/" + render.OBSERVER})
        self.assertEqual(render.tag(FILES["overlay/" + render.OBSERVER])["SHA256"], render.OBS_SHA)
        self.assertEqual(render.tag(FILES["compute/SOURCE_FILES.json"])["SHA256"], MF_COMPUTE)

    def test_original_6155_raw_result_contract_and_active_epoch(self):
        repo = render.HERE.parents[2]
        receipt = repo / "local-only/training-6155-6156-independent-terminal-and-hour-freshness-483f68494e454faaab95d0ca274dc3e8.json"
        raw = receipt.read_bytes()
        self.assertEqual(render.tag(raw)["SHA256"], render.WARM_INDEPENDENT_SHA)
        value = json.loads(raw)["response"]
        self.assertEqual(value["accounting"][0], render.WARM_ROW)
        with patch.object(keeper, "document", return_value=value["gemma"]) as doc:
            keeper.warmup_actual()
            path, cap, pin = doc.call_args.args
            self.assertTrue(path.as_posix().endswith(f"/worker-{render.WARM_REQUEST}/result.json"))
            self.assertEqual((cap, pin), (16384, render.WARM_WORKER))
            value["gemma"]["scheduler"]["optimizer_step_calls"] = 1
            with self.assertRaisesRegex(ValueError, "EXACT_ACTUAL_ZERO_UPDATED"):
                keeper.warmup_actual()

    def test_effective_ro_bind_and_zero_card_mask_preview(self):
        fake = {"config_fields": {"vizwiz_native_arrow": "/test/arrow", "vizwiz_native_index": "/test/index"}}
        with patch.object(keeper, "document", return_value=fake), patch.object(Path, "exists", return_value=True), \
             patch.object(Path, "resolve", autospec=True, side_effect=lambda path, **_: path):
            gpu = keeper.mount_args(PROBE, D, "d"*64)
            cpu = keeper.overlay_argv(PROBE, D, "d"*64)
        expected = f"{keeper.OBSERVER}:/vizwiz-framework/vlm/runtime/{render.OBSERVER}:ro"
        self.assertIn(expected, gpu)
        self.assertIn(expected, cpu)
        self.assertIn("--rocm", gpu)
        self.assertNotIn("--rocm", cpu)
        self.assertIn("verify-authority-mount", cpu[-1])
        self.assertIn("HIP_VISIBLE_DEVICES=-1", cpu[-1])
        self.assertIn(str(keeper.STAGE / "framework") + ":/vizwiz-framework:ro", cpu)

    def test_new_scoped_proof_and_original_older_holder_rejections(self):
        worker = dict(passed=True, probe_request=PROBE, authority_alias=str(keeper.AUTHORITY_ALIAS),
                      disjoint_authority_readonly=True, output_writable=True, source_manifest_SHA256=MF_COMPUTE,
                      input_binding_SHA256=keeper.INPUT_SHA, observer_SHA256=render.OBS_SHA, verified_overlays=5,
                      actual_model_loads=0, actual_optimizer_updates=0, GPU_GO=False)
        proof = dict(worker=worker, row=ROW, stdout_SHA256=D)
        now = keeper.utc("2026-11-30T14:22:00")
        with patch.object(keeper.time,"time",return_value=now), patch.object(
                keeper, "read", return_value=json.dumps(worker).encode()) as read:
            self.assertEqual(keeper.qualify_overlay(proof,REQ), ROW)
            self.assertTrue(read.call_args.args[0].as_posix().endswith(f"{PROBE}/overlay-preflight.stdout"))
            read.return_value = b"{}"
            with self.assertRaisesRegex(ValueError, "EXACT_OVERLAY_ORIGINAL_STDOUT_WORKER"):
                keeper.qualify_overlay(proof,REQ)
            with self.assertRaisesRegex(ValueError, "EXACT_FUTURE_INDEPENDENT_OVERLAY"):
                keeper.qualify_overlay(proof,PROBE)
        end = keeper.utc(ROW[8])
        with patch.object(keeper, "handoff", return_value=(["1103606.6146"], ["pci"])) as holder:
            release = dict(kind="OBSERVED_OWNED_SYNTHETIC_RELEASE", signal={"epoch":end})
            keeper.holder_after_overlay(release,REQ,None,ROW,now)
            release["signal"]["epoch"] -= 1
            with self.assertRaisesRegex(ValueError, "QUALIFIED_OVERLAY_BEFORE"):
                keeper.holder_after_overlay(release,REQ,None,ROW,now)
            holder.return_value = (["1103606.6145"], ["pci"])
            with self.assertRaisesRegex(ValueError, "EXACT_CURRENT_6146"):
                keeper.holder_after_overlay(release,REQ,None,ROW,now)

    def test_rendered_keeper_cli(self):
        with tempfile.TemporaryDirectory() as scratch:
            script = Path(scratch)/"keeper.py"
            script.write_bytes(FILES["keeper.py"])
            proc = subprocess.run([sys.executable,"-I","-S","-B",str(script),"preview-overlay","--help"],
                                  capture_output=True,text=True,check=True)
            self.assertIn("--fixture-authority-sha",proc.stdout)


if __name__ == "__main__":
    unittest.main()
