"""Replay the exact sanitized .6041 version projection against the V3 predicates."""
from copy import deepcopy
from pathlib import Path, PurePosixPath
from types import SimpleNamespace
import importlib.util
import json
import sys
import tempfile
import unittest
from unittest.mock import patch

import render

with tempfile.TemporaryDirectory() as scratch:
    base = Path(scratch)
    package = base / "V3"
    assert render.render(package) == render.render(base / "repeat")
    sys.path.insert(0, str(package))
    spec = importlib.util.spec_from_file_location("vizwiz_v3_probe", package / "probe.py")
    probe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe)
    sys.path.pop(0)


REPO = Path(__file__).resolve().parents[3]
WITNESS = REPO / "local-only/vizwiz-provider-identity-two-original-stdout-and-accounting-6208b472cb1549b8b8053b0dcbedfdbb.json"


def readback():
    raw = WITNESS.read_bytes()
    assert render.digest(raw) == render.PROVIDER_WITNESS
    value = json.loads(raw)
    observed = value["response"]
    assert value["authority_verified"] is True and value["remote_received"] is True and value["rc"] == 0
    assert observed["stdout_sha"] == probe.PROVIDER_STDOUT_SHA256
    assert observed["accounting"][0][0] == probe.PROVIDER_STEP
    assert observed["accounting"][0][2:4] == ["COMPLETED", "0:0"]
    return observed["rows"]


def check(projected):
    fake = SimpleNamespace(__version__=projected["torch_module"],
                           version=SimpleNamespace(hip=projected["hip"], cuda=projected["cuda"]),
                           cuda=SimpleNamespace(is_initialized=lambda: projected["cuda_initialized"]))
    probe.check_runtime_versions(fake, lambda name: projected["distributions"][name]["version"])


class Canonical(PurePosixPath):
    def resolve(self, *, strict):
        assert strict is True
        return self


class ProviderChecks(unittest.TestCase):
    def test_original_same_image_both_versions_and_pins(self):
        rows = readback()
        self.assertEqual([row["case"] for row in rows], ["absolute", "path"])
        for row in rows:
            check(row)
            self.assertEqual(row["torch_module_SHA256"], probe.TORCH_INIT_SHA256)
            self.assertEqual(row["distributions"]["torch"]["SHA256"], probe.TORCH_INIT_SHA256)
            self.assertEqual(row["distributions"]["transformers"]["SHA256"], probe.MOUNTED_PROVIDER_INIT["transformers"][1])
            self.assertEqual(row["distributions"]["ms-swift"]["SHA256"], probe.MOUNTED_PROVIDER_INIT["swift"][1])

    def test_dist_and_module_values_not_interchangeable(self):
        row = deepcopy(readback()[0])
        row["torch_module"] = row["distributions"]["torch"]["version"]
        with self.assertRaisesRegex(ValueError, "IMPORTED_MODULE_VERSION"):
            check(row)
        row = deepcopy(readback()[0])
        row["distributions"]["torch"]["version"] = row["torch_module"]
        with self.assertRaisesRegex(ValueError, "TORCH_DISTRIBUTION_VERSION"):
            check(row)

    def test_device_and_swift_transformers_gates_still_strict(self):
        for key, value in (("cuda", "12.6"), ("hip", "6.3"), ("cuda_initialized", True)):
            row = deepcopy(readback()[0])
            row[key] = value
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "MASKED_HIP"):
                check(row)
        for dist, code in (("transformers", "TRANSFORMERS_DISTRIBUTION"), ("ms-swift", "SWIFT_DISTRIBUTION")):
            row = deepcopy(readback()[0])
            row["distributions"][dist]["version"] = "0"
            with self.subTest(dist=dist), self.assertRaisesRegex(ValueError, code):
                check(row)

    def test_exact_source_boundaries_including_bad_mount_and_hash(self):
        seen = []
        torch = SimpleNamespace(__file__="/usr/local/lib/python3.10/dist-packages/torch/__init__.py")

        def fake_provider(name):
            return SimpleNamespace(__file__=probe.MOUNTED_PROVIDER_INIT[name][0])

        with patch.object(probe, "Path", Canonical):
            probe.check_runtime_files(torch, fake_provider, lambda *args, **kw: seen.append((args, kw)))
            self.assertEqual(len(seen), 3)
            self.assertEqual(seen[0][0][1:], (107368, probe.TORCH_INIT_SHA256))
            with self.assertRaisesRegex(ValueError, "MOUNTED_PROVIDER_ORIGIN"):
                probe.check_runtime_files(torch, lambda _: SimpleNamespace(__file__="/wrong/__init__.py"),
                                          lambda *args, **kwargs: None)
            def reject(_path, _size, _pin, **_options):
                raise ValueError("TEST_SOURCE_HASH_REJECTED")
            with self.assertRaisesRegex(ValueError, "SOURCE_HASH_REJECTED"):
                probe.check_runtime_files(torch, fake_provider, reject)

    def test_only_probe_member_changes_and_replay_requests_refused(self):
        current = render.members()
        original = render.previous_members()
        self.assertEqual(set(current), set(original))
        self.assertEqual({name for name in current if current[name] != original[name]},
                         {"probe.py", "SOURCE_FILES.json"})
        self.assertIn(b"ROW_SCHEMA_REQUEST, *FAILED_REQUESTS, REJECTED_V2_REQUEST, *PROVIDER_REQUESTS", current["probe.py"])
        self.assertEqual(probe.REJECTED_V2_REQUEST, "a4c2a479bb754a90868b0e6956be8b5d")


if __name__ == "__main__":
    unittest.main()
