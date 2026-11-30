"""Check the exact published guard, role identity and owner CLI offline."""
import json
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import handoff as h

HERE = Path(__file__).resolve().parent
GUARD = HERE.parent / "training-sdxl-ratchet-cp1-to3-owner-v3/handoff.py"
OWNER = HERE.parent / "training-vggt-cp10-step11-n01-owner-v1"
PUBLICATION = "1" * 40


def claim():
    return dict(request=h.REQUEST, parent=h.PARENT, node=h.NODE, standby_request=h.STANDBY,
                standby_step=h.STEP, stage_SHA256=h.STAGE_SHA, runtime_manifest_SHA256=h.MANIFEST,
                stage_row=h.STAGE_ROW.copy(), ordinary_excluded_until_post=True, owner_GO=True,
                port=h.PORT, release_mode="OWNED_TERM_ALLOWED", holder_SHA256=h.HOLDER_PINS)


class Handoff(unittest.TestCase):
    def test_published_guard_and_claim_only_cli(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root).resolve() / "claim.json"
            raw = json.dumps(claim()).encode()
            path.write_bytes(raw)
            out = subprocess.run([sys.executable, "-I", "-S", "-B", str(HERE / "handoff.py"),
                                  "verify-claim", "--claim", str(path), "--claim-sha",
                                  h.sha256(raw).hexdigest(), "--publication", PUBLICATION,
                                  "--guard", str(GUARD)], capture_output=True, check=True)
            self.assertFalse(json.loads(out.stdout)["scheduler_or_signal_called"])
            wrong = claim()
            wrong["stage_row"][6] = "cpu=2,mem=4G,node=1,gres/dcu=1"
            with self.assertRaisesRegex(ValueError, "EXACT_PUBLISHED_N01_CLAIM"):
                h.validate_claim(wrong, PUBLICATION)

    def test_only_exact_holder_can_be_released(self):
        row = [h.STEP, h.HOLDER_LABEL, "RUNNING", "0:0", "10", h.NODE,
               "cpu=8,gres/dcu=8,mem=16G,node=1", "2026-11-30T22:10:00", "Unknown"]
        guard = h.guard_namespace(GUARD)
        guard.update(verify_holder=lambda _: (h.HOLDER_LABEL, Path("fixture"), {}, list(range(8))),
                     accounting=lambda _: [row],
                     current=lambda: ({h.STEP: (h.HOLDER_LABEL, "RUNNING")}, {}))
        with patch.object(h, "pinned", return_value=b""):
            self.assertEqual(h.join_holder(claim(), guard)[-1], "RUNNING")
            natural = dict(claim(), release_mode="NATURAL_ONLY")
            with self.assertRaisesRegex(ValueError, "EXACT_EXCLUSIVE_PUBLISHED_TERM_PERMISSION"):
                h.join_holder(natural, guard)
            row[6] += ",cpu=8"
            with self.assertRaisesRegex(ValueError, "EXACT_TERMINAL_EMPTY_N01"):
                h.join_holder(claim(), guard)
            row[6] = "cpu=8,gres/dcu=8,mem=16G,node=1"
            guard["current"] = lambda: ({h.STEP: (h.HOLDER_LABEL, "RUNNING"), "1103606.9999": ("other", "RUNNING")}, {})
            with self.assertRaisesRegex(ValueError, "EXACT_EXCLUSIVE_PUBLISHED_TERM_PERMISSION"):
                h.join_holder(claim(), guard)

    def test_exact_render_and_start_argv(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp).resolve() / "runtime"
            self.assertEqual(runpy.run_path(str(OWNER / "render.py"))["render"](dest), h.MANIFEST)
            argv = h.owner_argv(Path("/release"), "a" * 64, Path("/authority"), "b" * 64)
            out = subprocess.run([sys.executable, "-I", "-S", "-B", str(dest / "host.py"),
                                  argv[5], "--help"], capture_output=True, check=True)
            self.assertEqual(argv[6:14], ["--request", h.REQUEST, "--manifest-sha", h.MANIFEST,
                                         "--stage-sha", h.STAGE_SHA, "--authority", str(Path("/authority"))])
            self.assertTrue(all(argument.encode() in out.stdout for argument in (
                "--authority-sha", "--release", "--release-sha", "--stage-sha")))


if __name__ == "__main__":
    unittest.main()
