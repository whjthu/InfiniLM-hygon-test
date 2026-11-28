"""The original zero-card rule is a negative fixture, never a grant."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main, mock
from types import SimpleNamespace
import json
import subprocess

import observe as obs


class RulesTest(TestCase):
    def setUp(self):
        self.devices = [((226, 128 + j), name, obs.PCI[j]) for j, name in enumerate(obs.RENDERS)]
        self.devices += [((226, j), f"card{j}", obs.PCI[j]) for j in range(8)]
        self.kfd = (508, 0)
        self.only = b"c 508:0 rw\nc 226:131 rwm\nc 1:* rwm\nb *:* rwm\n"

    def test_real_zero_card_is_negative(self):
        with self.assertRaisesRegex(ValueError, "UNBOUNDED"):
            obs.allowed_gpu(b"a *:* rwm\n", self.devices, self.kfd, obs.PCI[3])
        with self.assertRaisesRegex(ValueError, "UNBOUNDED"):
            obs.allowed_gpu(self.only + b"c 226:* r\n", self.devices, self.kfd, obs.PCI[3])

    def test_other_card_partial_permissions_and_kfd_required(self):
        obs.allowed_gpu(self.only, self.devices, self.kfd, obs.PCI[3])
        for extra in (b"c 226:137 m\n", b"c 226:129 r\n", b"c 226:4 w\n", b"c *:4 m\n"):
            devices = self.devices + [((226, 137), "renderD137", "0000:00:02.0")]
            with self.assertRaisesRegex(ValueError, "ANOTHER_PHYSICAL_GPU"):
                obs.allowed_gpu(self.only + extra, devices, self.kfd, obs.PCI[3])
        with self.assertRaisesRegex(ValueError, "KFD_RW"):
            obs.allowed_gpu(self.only.replace(b"508:0 rw", b"508:0 r"), self.devices, self.kfd, obs.PCI[3])
        with self.assertRaisesRegex(ValueError, "ASSIGNED_RENDER"):
            obs.allowed_gpu(self.only, self.devices, self.kfd, obs.PCI[4])

    def test_gres_hostlist_sequence_and_conf(self):
        fixture = ("AutoDetect=off\nNodeName=f13r3n15 Name=dcu Type=Hygon File=/dev/dri/renderD244\n" +
                   "".join(f"NodeName=f13r3n[13-14] Name=dcu Type=Hygon File=/dev/dri/{name} Cores={cores}\n"
                           for name, cores in zip(obs.RENDERS, obs.RENDER_CORES))).encode()
        covers = lambda spec: spec == "f13r3n[13-14]"
        files = obs.gres_files(fixture, covers)
        obs.verify_topology(self.devices, files)
        self.assertEqual(obs.assignments("ConstrainDevices=yes # bound\n", "constraindevices"), ["yes"])
        self.assertEqual(obs.assignments("ConstrainDevices=yes\nConstrainDevices=no", "ConstrainDevices"),
                         ["yes", "no"])
        for bad in (fixture.replace(b"renderD135", b"renderD134"),
                    fixture.replace(b"renderD135", b"renderD135 Count=1"),
                    fixture.replace(b" Cores=80-95", b""),
                    fixture.replace(b"Cores=80-95", b"Cores=80-96"),
                    fixture.replace(b"Cores=80-95", b"Cores=0-15")):
            with self.assertRaises(ValueError):
                obs.gres_files(bad, covers)
        with self.assertRaisesRegex(ValueError, "FROZEN_N14"):
            obs.verify_topology(self.devices[:-1] + [((227, 135), "renderD135", obs.PCI[-1])], files)

    def test_real_mount_root_projection_and_wrong_job(self):
        good = "11:devices:/slurm/uid_100/job_1103606/step_7000/tasks\n"
        mount = "746 21 0:144 /slurm /sys/fs/cgroup/devices rw - cgroup cgroup rw,devices\n"
        group = obs.devices_group(good, "7000")
        path, mount_id = obs.rule_path(mount, group)
        self.assertIn("uid_100/job_1103606/step_7000/tasks/devices.list", path.as_posix())
        self.assertEqual(mount_id, 746)
        with self.assertRaisesRegex(ValueError, "NUMBERED_STEP"):
            obs.devices_group(good, "7001")
        with self.assertRaisesRegex(ValueError, "AMBIGUOUS"):
            obs.rule_path(mount + mount, group)

    def test_full_observation_writes_expected_pin_last(self):
        with TemporaryDirectory() as tmp:
            here = Path(tmp)
            request = "1" * 32
            intent_sha = "a" * 64
            args = SimpleNamespace(request=request, intent_sha=intent_sha)
            cgroup = "11:devices:/slurm/uid_100/job_1103606/step_7000/tasks\n"
            marker = {"request": request, "step": "1103606.7000", "node": obs.NODE,
                      "intent_SHA256": intent_sha, "slurm_index": "3"}
            (here / "awaiting-assignment.json").write_bytes(obs.encode(marker))
            writes = []
            def write(path, raw, **kwargs):
                writes.append((path.name, raw))
                if kwargs.get("hold_link"):
                    return here / ".parked"
                return obs.digest(raw)
            def read_file(path, *ignored, **kw):
                return (here / path.name).read_bytes()
            def trace_read_text(path):
                return cgroup if path.name == "cgroup" else "boot"
            fake_stat = SimpleNamespace(st_mode=0o020000, st_rdev=508)
            call = lambda: obs.observe(mock.Mock(pid=37), here, args, {"issued_epoch": 100, "preflight_SHA256": "b" * 64},
                                       obs.RENDERS, self.devices, "boot", 3, "7000", 1000)
            with mock.patch.object(obs, "numeric_child", return_value=(37, 9000, cgroup)) as process, \
                    mock.patch.object(obs, "opened_bytes", side_effect=read_file), \
                    mock.patch.object(obs, "rule_path", return_value=(here / "devices.list", 746)), \
                    mock.patch.object(obs, "read_rules", return_value=self.only) as rules, \
                    mock.patch.object(obs, "controller", return_value={"TRES": "cpu=8,gres/dcu=1,mem=64000M,node=1"}), \
                    mock.patch.object(obs, "install_exclusive", side_effect=write), \
                    mock.patch.object(Path, "read_text", trace_read_text), \
                    mock.patch.object(Path, "lstat", return_value=fake_stat), \
                    mock.patch.object(obs.os, "major", return_value=508, create=True), \
                    mock.patch.object(obs.os, "minor", return_value=0, create=True), \
                    mock.patch.object(obs.time, "time", return_value=102), \
                    mock.patch.object(obs.time, "monotonic", return_value=500):
                pin, parked = call()
                self.assertEqual(parked, here / ".parked")
                self.assertEqual([n for n, _ in writes], list(obs.TARGET_FILES))
                grant = json.loads(writes[1][1])
                self.assertEqual(pin, obs.digest(writes[1][1]))
                self.assertEqual(grant["independent_evidence_SHA256"], obs.digest(writes[0][1]))
                self.assertEqual(grant["pci"], obs.PCI[3])
                writes.clear()
                rules.return_value = b"a *:* rwm\n"
                with self.assertRaisesRegex(ValueError, "UNBOUNDED"):
                    call()
                self.assertEqual(writes, [])
                rules.return_value = self.only
                process.side_effect = [(37, 9000, cgroup), (37, 9001, cgroup)]
                with self.assertRaisesRegex(ValueError, "IDENTITY_OR_EXPIRY"):
                    call()
                self.assertEqual(writes, [])


if __name__ == "__main__":
    main()
