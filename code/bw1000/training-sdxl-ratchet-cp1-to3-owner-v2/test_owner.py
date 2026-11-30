"""Offline checks for the actual renderer, admission parser and terminal reader."""
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import reader
import render


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
SCIENCE = REPO / "local-only/sdxl-ratchet-cp1-to3-render-1bef2b14ca9e4944a3cd6ab33b2b8ef6"
REQUEST = "e" * 32
NODE = "f13r3n03"


class Site:
    controls = []
    queue = []
    rows = []

    @staticmethod
    def fields(line):
        return dict(item.split("=", 1) for item in line.split())

    def query(self, command):
        if command[:3] == ["scontrol", "show", "job"]:
            return ["JobId=1194900 JobState=RUNNING UserId=user(154459) AllocTRES=gres/dcu=320 NodeList=" + NODE]
        if command[:3] == ["scontrol", "show", "step"]:
            return self.controls
        if command[:2] == ["squeue", "--steps"]:
            return self.queue
        assert command[0] == "squeue"
        return ["1194900|RUNNING|" + NODE]

    def account(self):
        return self.rows

    @staticmethod
    def on_node(nodes):
        return NODE in nodes.split(",")

    @staticmethod
    def tres(value, gpu, cpus, mem):
        return value == "cpu=8,gres/dcu=1,mem=64000M,node=1" and (gpu, cpus, mem) == (1, 8, 64000)


class Owner(unittest.TestCase):
    def test_exact_real_renderer_and_admission(self):
        with tempfile.TemporaryDirectory() as work:
            out = Path(work).resolve() / "out"
            pin = render.render(SCIENCE, out, "1194900", NODE)
            self.assertEqual(pin, sha256((out / "SOURCE_FILES.json").read_bytes()).hexdigest())
            spec = importlib.util.spec_from_file_location("test_rendered_host", out / "host.py")
            host = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(host)
            for member in render.MEMBERS - {"device.py"}:
                self.assertEqual((out / member).read_bytes(), (SCIENCE / member).read_bytes())
            subprocess.run([sys.executable, "-I", "-S", "-B", str(out / "host.py"), "--help"],
                           check=True, capture_output=True)
            with self.assertRaisesRegex(ValueError, "PERMITTED_EXPLICIT_PARENT_NODE"):
                render.render(SCIENCE, out.parent / "blocked", "1194900", "f12r3n03")
            with self.assertRaises(FileExistsError):
                render.render(SCIENCE, out, "1194900", NODE)
            cmd = host.guest(out, out, out, REQUEST, "f" * 64)
            self.assertIn(str(host.ORIGINAL.as_posix()) + ":/original-state:ro", cmd)
            self.assertIn("--rocm", cmd)
            self.assertIn("--no-mount", cmd)
            self.assertIn("/scope/device.py", cmd)
            device = (out / "device.py").read_text(encoding="utf-8")
            self.assertIn(f'== owner["node"] == "{NODE}"', device)
            self.assertIn('job == owner["parent"] == "1194900"', device)
            for role, gres in (("pre", "none"), ("gpu", "dcu:1"), ("post", "none")):
                step = host.step_spec(out, out, REQUEST, role, "9" * 64)
                self.assertIn("--gres=" + gres, step)
                self.assertIn("--nodelist=" + NODE, step)
            site = Site()
            host.scheduler_guard(out, site)
            site.controls = ["StepId=1194900.188 Name=historical State=TIMEOUT NodeList=f12r3n03"]
            site.rows = [["1194900.188", "historical", "RUNNING", "0:0", "0", "f12r3n03", "", "", ""]]
            host.scheduler_guard(out, site)
            site.queue = ["1194900.999|other|" + NODE]
            with self.assertRaisesRegex(ValueError, "OTHER_NUMBERED_QUEUE_STEP"):
                host.scheduler_guard(out, site)
            site.queue = []
            site.rows[0][5] = NODE
            with self.assertRaisesRegex(ValueError, "UNATTESTED_NUMBERED_ACCOUNTING"):
                host.scheduler_guard(out, site)
            site.rows = []
            site.controls += [f"StepId=1194900.999 Name=own State=RUNNING NodeList={NODE} "
                              "TRES=cpu=8,gres/dcu=1,mem=64000M,node=1"]
            with self.assertRaisesRegex(ValueError, "OTHER_NUMBERED_CONTROLLER_STEP"):
                host.scheduler_guard(out, site)
            host.scheduler_guard(out, site, ("1194900.999", "own"))
            site.controls += site.controls[-1:]
            with self.assertRaisesRegex(ValueError, "EXACT_NODE_SINGLETON_ROWS"):
                host.scheduler_guard(out, site, ("1194900.999", "own"))
            auth = dict(request=REQUEST, parent="1194900", node=NODE, stage_SHA256="a" * 64,
                        epoch=1700000000, deadline=1700002000, port=48373, boot="f" * 36,
                        pci=[f"0000:{idx:02x}:00.0" for idx in range(1, 9)],
                        root_GO=True, ordinary_excluded=True, fresh_physical_SHA256="b" * 64)
            self.assertIs(host.scope(auth, REQUEST), auth)
            with self.assertRaisesRegex(ValueError, "EXACT_FRESH_ROOT_AUTHORITY"):
                host.scope(dict(auth, node="f12r3n03"), REQUEST)
            with self.assertRaisesRegex(ValueError, "EXACT_FRESH_ROOT_AUTHORITY"):
                host.scope(dict(auth, ordinary_excluded=False), REQUEST)

    def test_terminal_review(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            native = root / "native"
            native.mkdir()

            def dump(path, obj):
                path.write_text(json.dumps(obj), encoding="utf-8")

            restore = dict(global_step=1, scheduler_last_epoch=1, applied_lr=1e-4,
                           adapter_SHA256=reader.RESTORED, adamw_slot_count=1120)
            dump(native / "cp1-restore.json", restore)
            checkpoints, records, previous = {}, [], reader.RESTORED
            for step in (2, 3):
                ckpt = native / f"checkpoint-{step}"
                ckpt.mkdir()
                for member in reader.FILES:
                    (ckpt / member).write_bytes((str(step) + member).encode())
                checkpoints[str(step)] = reader.inventory(ckpt)
                role = f"view-0{step - 2}-rgb.png"
                record = dict(global_step=step, before_SHA256=previous, after_SHA256=str(step) * 64,
                              applied_lr=1e-4, planned_scheduler_steps=25, skipped=False,
                              changed_tensors=1, consumed_role=role)
                previous = record["after_SHA256"]
                records.append(record)
                dump(native / f"before-forward-{step}.json", {"role": role})
                dump(native / f"adamw-{step}.json", record)
            result = root / "result.json"
            dump(result, dict(request=REQUEST, state="NATIVE_RATCHET_CP3_PASS", actual_optimizer_updates=2,
                              planned_updates=2, nominal_steps=25, restore=restore, updates=records,
                              checkpoint_members=checkpoints))
            pin = sha256(result.read_bytes()).hexdigest()
            self.assertEqual(reader.review(root, pin, REQUEST, tensors=False), checkpoints)
            with self.assertRaisesRegex(ValueError, "EXACT_NATIVE_CP3_SCOPE"):
                reader.review(root, pin, "3" * 32, tensors=False)
            (native / "checkpoint-3" / "optimizer.bin").write_bytes(b"tampered")
            with self.assertRaisesRegex(ValueError, "EXACT_NATIVE_OUTPUT_MEMBER_PINS"):
                reader.review(root, pin, REQUEST, tensors=False)


if __name__ == "__main__":
    unittest.main()
