import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import render


def module(name, path, source):
    value = ModuleType(name)
    value.__file__ = str(path)
    exec(compile(source, str(path), "exec"), value.__dict__)
    return value


class TestAlias(unittest.TestCase):
    def setUp(self):
        self.files, self.compute, self.manifest = render.render()

    def test_manifest_and_frozen_science(self):
        prior = render.original(render.WORKER_DIR, render.WORKER_MF)
        active = json.loads(self.files["compute/SOURCE_FILES.json"])
        for name, source in prior.items():
            self.assertEqual(active[name], render.tag(self.files["compute/" + name]))
            self.assertEqual(source == self.files["compute/" + name], name != "worker.py")
        old = render.original(render.KEEPER_DIR, render.KEEPER_MF)
        for name in old:
            if name != "keeper.py":
                self.assertEqual(self.files[name], old[name])
        self.assertEqual(render.tag(self.files["SOURCE_FILES.json"])["SHA256"], self.manifest)

    def test_actual_keeper_mount_argv_and_replay_guard(self):
        k = module("v2_keeper", render.HERE / "keeper.py", self.files["keeper.py"])
        request = "aa"*16
        authority, run = k.authority_root(request), k.scope(request)
        self.assertEqual(authority.parent, run.parent)
        self.assertEqual(authority.name, run.name + "-authority")
        docs = {"config_fields": {"vizwiz_native_arrow": "/proof/arrow", "vizwiz_native_index": "/proof/index"}}
        with patch.object(k, "document", return_value=docs), patch.object(Path, "exists", return_value=True), \
             patch.object(Path, "resolve", autospec=True, side_effect=lambda path, **_: path):
            argv = k.mount_args(request, "c"*64, "a"*64)
        self.assertIn(f"{authority}:{k.AUTHORITY_ALIAS}:ro", argv)
        self.assertIn(f"{run}:{run}:rw", argv)
        self.assertFalse(any(f"{run / 'authority'}:" in item for item in argv))
        self.assertIn(str(k.AUTHORITY_ALIAS / "authority.json"), argv[-1])
        self.assertIn(str(k.AUTHORITY_ALIAS / "pre.json"), argv[-1])
        with self.assertRaisesRegex(ValueError, "EXACT_FRESH_V2"):
            k.scope(render.OLD_SCOPE)

    def test_worker_alias_guards_and_real_cli_import(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            for name, source in self.files.items():
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(source)
            script = root / "compute/worker.py"
            proc = subprocess.run([sys.executable, "-I", "-S", "-B", str(script), "verify-authority-mount", "--help"],
                                  capture_output=True, text=True, check=True)
            self.assertIn("--probe-request", proc.stdout)
            sys.path.insert(0, str(script.parent))
            try:
                w = module("v2_worker", script, self.files["compute/worker.py"])
            finally:
                sys.path.pop(0)
            out, alias = root / "train-output", root / "guest-mount"
            out.mkdir()
            alias.mkdir()
            auth, pre = alias / "authority.json", alias / "pre.json"
            for path in (auth, pre):
                path.touch()
            logical = w.logical_authority(out)
            with patch.object(w, "AUTHORITY_ALIAS", alias), patch.object(os, "ST_RDONLY", 1, create=True), patch.object(os, "statvfs", create=True,
                        return_value=SimpleNamespace(f_flag=0)), patch.object(w, "readonly") as guard:
                w.authority_mount(out, logical, auth, pre)
                self.assertEqual([call.args[0] for call in guard.call_args_list], [alias, auth, pre])
                with self.assertRaisesRegex(ValueError, "EXACT_DISJOINT"):
                    w.authority_mount(out, logical, auth, out / "pre.json")
                logical.mkdir()
                for name in ("authority.json", "pre.json"):
                    (logical / name).touch()
                with self.assertRaisesRegex(ValueError, "EXACT_VISIBLE_AUTHORITY_ALIAS_INODE"):
                    w.authority_mount(out, logical, auth, pre)
                (out / "authority").mkdir()
                with self.assertRaisesRegex(ValueError, "EXACT_DISJOINT"):
                    w.authority_mount(out, logical, auth, pre)

    def test_zero_gres_probe_cannot_authorize_same_scope(self):
        k = module("v2_keeper", render.HERE / "keeper.py", self.files["keeper.py"])
        probe = "ab"*16
        value = dict(worker=dict(passed=True, probe_request=probe, authority_alias=str(k.AUTHORITY_ALIAS),
                                 disjoint_authority_readonly=True, output_writable=True,
                                 source_manifest_SHA256=k.COMPUTE_SHA, input_binding_SHA256=k.INPUT_SHA,
                                 verified_overlays=5, actual_model_loads=0, actual_optimizer_updates=0, GPU_GO=False),
                     row=["1103606.6138", "gemma-vizwiz-authority-alias-probe-" + probe[:12], "COMPLETED", "0:0",
                          "4", k.NODE, "cpu=2,mem=4G,node=1", "2026-11-30T12:51:01", "2026-11-30T12:51:05"])
        with patch.object(k.time, "time", return_value=k.utc("2026-11-30T12:52:00")):
            self.assertEqual(k.alias_proof(value, "ac"*16), value["row"])
            with self.assertRaisesRegex(ValueError, "EXACT_INDEPENDENT_ZERO_GRES"):
                k.alias_proof(value, probe)
            value["row"][6] += ",gres/dcu=8"
            with self.assertRaisesRegex(ValueError, "EXACT_INDEPENDENT_ZERO_GRES"):
                k.alias_proof(value, "ac"*16)


if __name__ == "__main__":
    unittest.main()
