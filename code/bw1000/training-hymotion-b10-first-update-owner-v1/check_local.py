import json
import math
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import owner as o


REQUEST = "a"*32
NOW = o.utc("2026-11-30T15:00:00")
ROW = ["1103606.6158", o.label(REQUEST, "gpu"), "COMPLETED", "0:0", "1", o.NODE, "cpu=8,gres/dcu=1,mem=62.50G,node=1",
       "2026-11-30T14:30:00", "2026-11-30T14:30:01"]


class B10Tests(unittest.TestCase):
    def test_frozen_package_and_cli(self):
        raw = (o.HERE / "SOURCE_FILES.json").read_bytes()
        manifest = json.loads(raw)
        self.assertEqual(len(manifest), 8)
        for member, record in manifest.items():
            data = (o.HERE / member).read_bytes()
            self.assertEqual(record, {"bytes":len(data), "SHA256":o.sha256(data).hexdigest()})
        self.assertEqual(len(json.loads((o.HERE / "DEPENDENCIES.json").read_bytes())["members"]), 22)
        help = subprocess.run([sys.executable, "-I", "-S", "-B", str(o.HERE / "owner.py"), "start", "--help"],
                              capture_output=True, text=True, check=True)
        self.assertIn("--grant-sha", help.stdout)
        self.assertIn("--release-sha", help.stdout)

    def test_srun_admission_is_bounded_and_card_exact(self):
        for role in o.ROLES:
            cmd = o.step_argv(REQUEST, role, "d"*64)
            self.assertIn("--chdir=/", cmd)
            self.assertIn("--exact", cmd)
            self.assertIn("--immediate=5", cmd)
            self.assertIn("--nodelist=f13r1n14", cmd)
            self.assertIn("--gres=" + ("dcu:1" if role=="gpu" else "none"), cmd)
            self.assertIn("--time=" + ("00:08:00" if role=="gpu" else "00:01:00"), cmd)
        self.assertTrue(o.resources(ROW[6], "gpu"))
        self.assertFalse(o.resources(ROW[6].replace("dcu=1", "dcu=2"), "gpu"))
        with self.assertRaisesRegex(ValueError, "EXACT_NONREPEATING"):
            o.resources(ROW[6] + ",gres/dcu=1", "gpu")
        self.assertFalse(o.resources(ROW[6], "post"))

    def test_original_proof_fresh_grant_and_no_prior_scope(self):
        results = o.HERE.parents[2] / "results/bw1000/2026-11-30"
        data = (results / "training-hymotion-6156-full-native-pipeline-bf16-cpu.json").read_bytes()
        self.assertEqual(o.sha256(data).hexdigest(), o.CPU_ARCHIVE)
        authority = json.loads(data)
        self.assertEqual(authority["accounting_UTC"], o.CPU_ROW)
        self.assertEqual(authority["actual"]["projected_backend_SHA256"], o.BACKEND)
        signature = "c"*64
        grant = dict(request=REQUEST, parent=o.PARENT, node=o.NODE, root_GO=True, ordinary_excluded=True,
                     single_gpu_attempt=True, release_SHA256=signature, owner_manifest_SHA256=signature,
                     qualified_CPU_result_SHA256=o.CPU_RESULT, qualified_CPU_accounting_SHA256=o.CPU_INDEPENDENT,
                     source_publication="d"*40, port=49341, issued_epoch=NOW-3, valid_until=NOW+800)
        o.grant_gate(grant, REQUEST, signature, signature, NOW)
        with self.assertRaisesRegex(ValueError, "EXACT_FRESH_ONE_CARD"):
            o.grant_gate(grant, REQUEST, signature, signature, NOW+66)
        with self.assertRaisesRegex(ValueError, "EXACT_FRESH_B10"):
            o.scope(o.CPU_REQUEST)
        with self.assertRaisesRegex(ValueError, "EXACT_BOUND_TERMINAL"):
            o.closed([*ROW[:2],"RUNNING",*ROW[3:]], NOW)

    def test_guest_reuses_worker_and_providers(self):
        with patch.object(Path, "is_dir", return_value=True), patch.object(Path, "resolve", autospec=True,
                                                                         side_effect=lambda path, **_:path):
            argv=o.guest_argv(o.scope(REQUEST),Path("/tmp/hmb10-private"),"c"*64,"d"*64)
        self.assertIn("--rocm",argv)
        self.assertIn("home,cwd",argv)
        self.assertIn(str(o.STAGE/"bundle")+":/bundle:ro",argv)
        self.assertIn(str(o.STAGE/"python-dependencies")+":/project-dependencies:ro",argv)
        self.assertIn(str(o.DATA)+":/data:ro",argv)
        self.assertIn("PYTHONPATH=/project-dependencies:/training-runtime/site",argv[-4])

    def test_positive_native_ledger_and_unchanged_artifact_negative(self):
        result = dict(step=ROW[0], sample="accad-female1-b10-128", case="native_flow_matching_first_update",
                      frames=128, dimensions=201, backend_projection_SHA256=o.BACKEND, training_data_manifest_SHA256=o.TRAIN_DATA,
                      completed_optimizer_updates=1, learning_rate=1e-4, loss=2.0, grad_norm=1.0,
                      adapter_before="a"*64, adapter_after="b"*64, formal_case_qualified=False, domain_effect_qualified=False,
                      artifact_file_SHA256={"checkpoint-1/state.pt":"d"*64,"adapter-final.safetensors":"e"*64})
        journal = dict(global_step=1, sample_id=result["sample"], loss=result["loss"], grad_norm=result["grad_norm"])
        pci=[f"0000:{i:02x}:00.0" for i in range(8)]
        guard=dict(step=ROW[0], visible_device_count=1, assigned_PCI=pci[0], physical_PCI=pci)
        log=lambda path, *args, **kwargs: (("setup\n"+json.dumps(result)+"\nlate-log\n").encode(), 1) if path.name=="native.log" else ("digest",45)
        def file(path, *args, **kwargs):
            return guard if path.name=="device.json" else journal
        with patch.object(o,"read",side_effect=log), patch.object(o,"doc",side_effect=file):
            self.assertEqual(o.science(o.scope(REQUEST),ROW),result)
            result["adapter_after"]=result["adapter_before"]
            with self.assertRaisesRegex(ValueError,"EXACT_REAL_FINITE_POSITIVE_LR"):
                o.science(o.scope(REQUEST),ROW)


if __name__ == "__main__":
    unittest.main()
