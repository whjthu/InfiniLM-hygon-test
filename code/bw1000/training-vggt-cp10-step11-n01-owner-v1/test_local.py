"""Offline check of actual rendered sources and the new accounting boundaries."""
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch
import unittest

import host
import render


REQUEST = "a" * 32
ROSTER = [f"0000:{item:02x}:00.0" for item in range(1, 9)]


class Owner(unittest.TestCase):
    def test_render_real_ancestor_and_scoped_slurm_argv(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp).resolve() / "runtime"
            digest = render.render(out)
            self.assertEqual(digest, sha256((out / "SOURCE_FILES.json").read_bytes()).hexdigest())
            self.assertEqual(set(host.source(out, digest)), host.MEMBERS)
            self.assertEqual((out / "pair/worker.py").read_bytes(), (render.PAIR / "worker.py").read_bytes())
            self.assertEqual((out / "src/owner.py").read_bytes(), (render.ANCESTOR / "owner.py").read_bytes())
            subprocess.run([sys.executable, "-I", "-S", "-B", str(out / "host.py"), "--help"],
                           check=True, capture_output=True)
            # The deployment owner uses fcntl on Linux. This fixture invokes only
            # argv rendering and resource parsing on the local desktop.
            with patch.dict(sys.modules, {"fcntl": SimpleNamespace()}):
                prior = host.ancestor(out, REQUEST)
                import launch
                launch_argv = launch.srun_command("gpu", ["test"], "00:20:00")
            self.assertEqual(prior.NODE, "f13r1n01")
            self.assertTrue(prior.resources([None] * 6 + ["cpu=4,gres/dcu=1,mem=64G,node=1"], "gpu"))
            self.assertEqual(launch_argv[launch_argv.index("-w") + 1], "f13r1n01")
            self.assertIn("--gres=dcu:1", launch_argv)
            self.assertIn("--chdir=/", launch_argv)
            container = host.container(out, ["/step11-source/worker.py"])
            self.assertIn(f"{host.OLD.as_posix()}/arms/continuous:/reference:ro", container)
            self.assertIn("source /opt/dtk/env.sh >&2", container[-1])

    def test_holder_and_authority(self):
        grant = dict(request=REQUEST, node=host.NODE, parent=host.PARENT, root_GO=True,
                     ordinary_exclusion_until_post=True, port=30000, issued_epoch=100, valid_through_epoch=600)
        prior = ["1103606.6342", "training80-dcu-standby-f" + "e"*11 + "-f13r1n01", "COMPLETED", "0:0",
                 "230", host.NODE, "cpu=8,gres/dcu=8,mem=16G,node=1", "2026-12-01T00:00:00", "2026-12-01T00:03:50"]
        release = dict(request=REQUEST, node=host.NODE, parent=host.PARENT, row=prior, pci=ROSTER,
                       source_SHA256="b"*64, boot="abababab-abab-abab-abab-abababababab",
                       independent_clean_post=True, owned_worker_returned=True)
        host.placed(grant, release, REQUEST, 130)
        with self.assertRaisesRegex(ValueError, "EXACT_6342"):
            host.placed(grant, dict(release, row=[*prior[:2], "RUNNING", *prior[3:]]), REQUEST, 130)
        with self.assertRaisesRegex(ValueError, "EXACT_6342"):
            host.placed(dict(grant, node="f13r4n09"), release, REQUEST, 130)
        with self.assertRaisesRegex(ValueError, "EXACT_FRESH_N01"):
            host.placed(grant, release, REQUEST, 163)

    def test_reader_command_binds_independent_terminal_and_one_zero_gres(self):
        a = SimpleNamespace(request=REQUEST, cpu_request="f" * 32)
        verified = dict(exact_clean_post=True, pair_result_SHA256="d" * 64, request=REQUEST)
        previous = host.q
        host.q = lambda *_: []
        try:
            argv = host.reader_command(Path("/new"), verified, a)["argv"]
            self.assertIn("--gres=none", argv)
            self.assertIn("--nodelist=f13r1n01", argv)
            self.assertIn(f"{host.result_root(REQUEST).as_posix()}:/readback:ro", argv)
            self.assertIn("ROCR_VISIBLE_DEVICES=''", argv[-1])
            with self.assertRaisesRegex(ValueError, "EXACT_CLEAN_PAIR"):
                host.reader_command(Path("/new"), dict(verified, exact_clean_post=False), a)
        finally:
            host.q = previous


if __name__ == "__main__":
    unittest.main()
