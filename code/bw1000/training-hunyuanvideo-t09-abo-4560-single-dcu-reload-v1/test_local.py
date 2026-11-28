"""Local regression for the source delta and the singleton allocation gate."""
import ast
import os
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase, main, mock
import stat

import device
import render

REQUEST = "45b0459a79124efd98ff195208af9b69"


class Scope(TestCase):
    def setUp(self):
        self.row = {"StepId": "1103606.7000", "Name": "scope", "NodeList": device.NODE,
                    "State": "RUNNING", "TRES": "cpu=8,gres/dcu=1,mem=62.50G,node=1"}
        self.env = {"SLURM_JOB_ID": device.PARENT, "SLURM_STEP_ID": "7000", "SLURM_GPUS_ON_NODE": "1",
                    "SLURM_STEP_GPUS": "3", "CUDA_VISIBLE_DEVICES": "0"}
        self.cgroup = "0::/slurm/job_1103606/step_7000/task_0"
        self.scope = {"label": "scope", "request": REQUEST}
        self.proof = {"request": REQUEST, "step": self.row["StepId"], "node": device.NODE, "boot_id": "boot",
                      "index": "3", "pci": "0000:c1:00.0", "render": "renderD131",
                      "kernel_device_rules_verified": True, "configured_gres_binding_verified": True,
                      "independent_evidence_SHA256": "a" * 64, "observed_epoch": 100.0}

    def bound(self):
        return device.live_binding(self.row, self.env, self.cgroup, "boot", self.scope, self.proof, 102.0)

    def test_actual_roles_and_singleton(self):
        gate = self.bound()
        device.guest_gate(gate, self.env, "boot", 104)
        device.check_runtime_pci(gate, "0000:c1:00.0")
        with self.assertRaisesRegex(ValueError, "HIP_PCI_DIFFERS"):
            device.check_runtime_pci(gate, "0000:c2:00.0")
        with self.assertRaisesRegex(ValueError, "DEVICE_GATE"):
            device.guest_gate(gate, {**self.env, "CUDA_VISIBLE_DEVICES": "3"}, "boot", 104)
        self.cgroup = self.cgroup.replace("7000", "7001")
        with self.assertRaisesRegex(ValueError, "NUMERIC_CGROUP"):
            self.bound()

    def test_zero_duplicate_two_and_synthetic_receipt_fail(self):
        for value in ("cpu=8,mem=62.50G,node=1", "cpu=8,mem=62.50G,node=1,gres/dcu=2",
                      "cpu=8,mem=62.50G,node=1,gres/dcu=1,gres/dcu=1"):
            self.row["TRES"] = value
            with self.assertRaisesRegex(ValueError, "LIVE_ONE_DCU"):
                self.bound()
        self.row["TRES"] = "cpu=8,mem=64000M,node=1,gres/dcu=1"
        self.proof["index"] = "2"
        with self.assertRaisesRegex(ValueError, "ASSIGNED_INDEX_PCI"):
            self.bound()
        self.proof["index"] = "3"
        self.proof["kernel_device_rules_verified"] = False
        with self.assertRaisesRegex(ValueError, "ASSIGNED_INDEX_PCI"):
            self.bound()

    def test_descriptor_without_optional_inode_and_wrong_render(self):
        gate = self.bound()
        entry = mock.Mock(name="descriptor")
        entry.name = "6"
        entry.stat.return_value = SimpleNamespace(st_dev=1, st_rdev=8128, st_ino=601, st_mode=stat.S_IFCHR)
        proc = mock.MagicMock()
        proc.__truediv__.return_value.iterdir.return_value = [entry]
        proc.__truediv__.return_value.__truediv__.return_value.read_text.return_value = "mnt_id:\t50\nflags:\t2\n"
        with mock.patch.object(os, "readlink", return_value="/dev/kfd"), \
                mock.patch.object(os, "major", return_value=508, create=True), \
                mock.patch.object(os, "minor", return_value=0, create=True):
            self.assertEqual(device.fd_receipt(gate, (8128, 8192), proc=proc)["kfd"], 1)
            with self.assertRaisesRegex(ValueError, "BEFORE_ADMISSION"):
                device.fd_receipt(gate, (8128, 8192), proc=proc, initially=True)
        with mock.patch.object(os, "readlink", return_value="/dev/dri/renderD137"), \
                mock.patch.object(os, "major", return_value=226, create=True), \
                mock.patch.object(os, "minor", return_value=137, create=True):
            with self.assertRaisesRegex(ValueError, "UNASSIGNED_DRM"):
                device.fd_receipt(gate, (8128, 8192), proc=proc)

    def test_original_inventory_and_values_functions_unchanged(self):
        raw = render.render()
        before = ast.parse(render.source(render.OLD / "worker.py"))
        after = ast.parse(raw["worker.py"])
        def functions(part):
            return {n.name: ast.dump(n) for n in part.body if isinstance(n, ast.FunctionDef)}
        fun0, fun1 = functions(before), functions(after)
        self.assertEqual({k for k in fun0 if fun1.get(k) != fun0[k]}, {"run", "ensure_zero"})
        self.assertFalse(device.request_ok("dbd7055c8ad247c0b0f59e95167be435"))
        self.assertIn(b"ASSIGNED_INDEX_PCI_MISSING", raw["device.py"])


if __name__ == "__main__":
    main()
