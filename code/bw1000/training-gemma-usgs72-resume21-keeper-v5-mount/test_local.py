import copy
from hashlib import sha256
import json
from pathlib import Path
import runpy
from types import SimpleNamespace
import unittest

import render


HERE = Path(__file__).resolve().parent
MOUNT_GEOMETRY = runpy.run_path(str(HERE / "mount.inc.py"))["mount_geometry"]


class TestMountGeometry(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        owner_path = HERE.with_name("training-gemma-usgs72-resume21-owner-v2") / "owner.py"
        pins = json.loads((owner_path.parent / "SOURCE_FILES.json").read_bytes())
        assert sha256(owner_path.read_bytes()).hexdigest() == pins["owner.py"]["SHA256"]
        owner = runpy.run_path(str(owner_path))
        original = owner["render_mounts"]
        # Supply synthetic host stat results. The pinned original still renders its real argv.
        original.__globals__.update(canonical=lambda *args: None, hyhal_binding=lambda *args: {})
        args = SimpleNamespace(request="0" * 32, authority=Path("/sample/authority/run.json"),
                               authority_sha="1" * 64, pre=Path("/sample/authority/pre.json"), pre_sha="2" * 64)
        cls.original, cls.bindings, _ = original(args, Path("/sample"), preview=True)

    def test_verified_original_transform_preserves_geometry_and_mounts(self):
        result = MOUNT_GEOMETRY(self.original)
        self.assertEqual(len(self.bindings), 15)
        self.assertEqual(result["exec_argv"][1:7], ["exec", "--rocm", "--no-mount", "home,cwd", "--pwd", "/"])
        self.assertEqual(result["exec_argv"][7:], self.original["exec_argv"][6:])
        self.assertEqual(result["gpus"], self.original["gpus"])

    def test_reject_duplicate_flag_and_wrong_prefix(self):
        argv = self.original["exec_argv"]
        for invalid in (argv + ["--no-home"], argv + ["--no-mount"],
                        ["/other/apptainer", *argv[1:]], [argv[0], "exec", *argv[3:]]):
            with self.assertRaises(ValueError):
                MOUNT_GEOMETRY({"exec_argv": invalid})

    def test_comparison_preserves_mount_mismatch(self):
        modified = copy.deepcopy(self.original)
        modified["exec_argv"][7] += "-changed"
        self.assertNotEqual(MOUNT_GEOMETRY(self.original), MOUNT_GEOMETRY(modified))

    def test_emitted_keeper_derives_both_calls_and_complete_manifest(self):
        result = render.deployment()
        expected = json.loads(result.pop("SOURCE_FILES.json"))
        self.assertEqual(set(expected), {"keeper.py", "prepare.py", "test_local.py", "HANDOFF.md"})
        for name, raw in result.items():
            self.assertEqual(expected[name], {"bytes": len(raw), "SHA256": sha256(raw).hexdigest()})
        keeper = result["keeper.py"]
        self.assertEqual(keeper.count(b"mount_geometry(owner.gpu_argv("), 2)
        self.assertIn(b"return mount_geometry(result)", keeper)
        self.assertIn(b"geometry == finalized_preview", keeper)
        self.assertIn(b"geometry == command_file", keeper)


if __name__ == "__main__":
    unittest.main()
