"""Verify that only the exact n17 placement binding is changed."""
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from unittest import TestCase, main, mock

from render import CHANGE, HERE, MEMBERS, NODE, OLD_NODE, PARENT, render


V1 = HERE.parents[2] / "local-only/hymotion-b10-two-update-resume-owner-v1-frozen"
REQUEST = "f" * 32
BOOT = "f" * 36
PCI = [f"0000:{idx:02x}:00.0" for idx in range(1, 9)]


def load(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


class Placement(TestCase):
    def test_real_bundle_and_host_gates(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "new"
            render(V1, output)
            changed = {name for name in MEMBERS if (output / name).read_bytes() != (V1 / name).read_bytes()}
            self.assertEqual(changed, CHANGE)
            subprocess.run([sys.executable, "-I", "-S", "-B", str(output / "owner.py"), "--help"],
                           check=True, capture_output=True)
            with mock.patch.object(sys, "path", [str(output), *sys.path]):
                owner = load(output / "owner.py")
                worker = load(output / "paired_worker.py")
            self.assertEqual(owner.CPU_ROW[5], OLD_NODE)
            self.assertEqual(owner.NODE, NODE)
            self.assertIn("v2-n17", owner.scope(REQUEST).name)
            self.assertIn("--nodelist=" + NODE, owner.step_argv(REQUEST, "gpu", "1" * 64))
            self.assertIn("--gres=dcu:1", owner.step_argv(REQUEST, "gpu", "1" * 64))
            self.assertIn("--gres=none", owner.step_argv(REQUEST, "post", "1" * 64))
            self.assertRaisesRegex(ValueError, "EXACT_1103606_N17", render, V1, output, PARENT, OLD_NODE)
            self.assertRaisesRegex(ValueError, "EXACT_1103606_N17", render, V1, output, "1194900", NODE)
            self.assertRaisesRegex(ValueError, "EXACT_1103606_N17", render, V1, output, PARENT, "f13r1n99")
            self.assertRaises(FileExistsError, render, V1, output)
            guest = (output / "guest_guard.py").read_text(encoding="utf-8")
            self.assertIn('== pre["node"] == owner.NODE', guest)
            self.assertIn('node=owner.NODE, step=step', guest)
            self.assertIn('guard["node"] == NODE', (output / "owner.py").read_text(encoding="utf-8"))

            stamp = "2026-11-30T15:41:58"
            release = dict(request=REQUEST, parent=PARENT, node=NODE, worker_returned=True,
                           independent_physical_clean=True, source_SHA256="1" * 64, pci=PCI, boot=BOOT,
                           holder=["1103606.7000", f"training80-dcu-standby-525252525252-{NODE}", "COMPLETED",
                                   "0:0", "0", NODE, "cpu=8,gres/dcu=8,mem=16G,node=1", stamp, stamp])
            self.assertIs(owner.holder_release(release, REQUEST)[0], release["holder"])
            with self.assertRaisesRegex(ValueError, "EXACT_ROOT_AUTHENTICATED"):
                owner.holder_release(dict(release, node=OLD_NODE), REQUEST)
            now = time.time()
            grant = dict(request=REQUEST, parent=PARENT, node=NODE, root_GO=True, ordinary_excluded=True,
                         single_gpu_attempt=True, release_SHA256="a" * 64, owner_manifest_SHA256="b" * 64,
                         qualified_CPU_result_SHA256=owner.CPU_RESULT, qualified_CPU_accounting_SHA256=owner.CPU_INDEPENDENT,
                         source_publication="c" * 40, port=43000, issued_epoch=now, valid_until=now + 800)
            owner.grant_gate(grant, REQUEST, "a" * 64, "b" * 64, now)
            with self.assertRaisesRegex(ValueError, "EXACT_FRESH_ONE_CARD"):
                owner.grant_gate(dict(grant, node=OLD_NODE), REQUEST, "a" * 64, "b" * 64, now)
            shape = dict(request=REQUEST, port=43000, boot=BOOT, pci=PCI)
            with mock.patch.object(owner.socket, "socket"), mock.patch.object(owner.snapshot, "snapshot") as snap:
                snap.return_value = dict(node=NODE, step="1103606.7001", boot_id=BOOT, pci=PCI, kfd_holder_count=0,
                                         full_fd_inventory_performed=True)
                self.assertEqual(owner.physical(shape, "1103606.7001")["node"], NODE)
                snap.return_value["node"] = OLD_NODE
                with self.assertRaisesRegex(ValueError, "EXACT_CURRENT_BOOT"):
                    owner.physical(shape, "1103606.7001")
            env = dict(SLURM_JOB_ID=PARENT, SLURM_STEP_ID="7002", SLURM_GPUS_ON_NODE="1", SLURM_STEP_GPUS="0")
            with mock.patch.dict(os.environ, env, clear=True), mock.patch.object(Path, "read_text",
                    return_value=f"0::/slurm/job_{PARENT}/step_7002"), mock.patch.object(worker.socket, "gethostname") as host:
                host.return_value = NODE
                self.assertEqual(worker.assigned_step(), f"{PARENT}.7002")
                host.return_value = OLD_NODE
                with self.assertRaisesRegex(ValueError, "EXACT_HY_MOTION_NODE_AND_STEP"):
                    worker.assigned_step()


if __name__ == "__main__":
    main()
