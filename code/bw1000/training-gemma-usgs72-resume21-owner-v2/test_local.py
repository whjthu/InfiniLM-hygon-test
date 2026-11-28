"""Filesystem and argv tests for the host bind before compute admission."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import os
import stat
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
spec = spec_from_file_location("resume21_owner_v2", HERE / "owner.py")
owner = module_from_spec(spec)
spec.loader.exec_module(owner)
REQUEST = "63fa6f326cce41cfbe3d562409e3ec7a"


class MountChecks(unittest.TestCase):
    def test_new_uuid(self):
        with self.assertRaisesRegex(ValueError, "EXACT_NEW_REQUEST"):
            owner.scope(owner.PREDECESSOR_REQUEST)
        self.assertTrue(owner.label(REQUEST).endswith(REQUEST[:12]))

    def test_real_symlink_identity_and_wrong_target(self):
        with TemporaryDirectory() as tmp:
            directory = Path(tmp).resolve()
            real, alias, wrong = (directory / name for name in ("real", "alias", "wrong"))
            real.mkdir()
            wrong.mkdir()
            try:
                alias.symlink_to(real, target_is_directory=True)
            except OSError as exc:
                self.skipTest("platform refused symlink fixture: " + type(exc).__name__)
            stamp = owner.hyhal_binding(real, alias)
            self.assertEqual(stamp["target_inode"], real.stat().st_ino)
            self.assertEqual(stamp["target_device"], alias.stat().st_dev)
            alias.unlink()
            alias.symlink_to(wrong, target_is_directory=True)
            with self.assertRaisesRegex(ValueError, "EXACT_APPROVED_HOST_HYHAL_SYMLINK"):
                owner.hyhal_binding(real, alias)
            alias.unlink()
            alias.mkdir()
            with self.assertRaisesRegex(ValueError, "EXACT_APPROVED_HOST_HYHAL_SYMLINK"):
                owner.hyhal_binding(real, alias)

    def test_alias_inode_mismatch(self):
        source = SimpleNamespace(st_dev=6, st_ino=8)
        target = SimpleNamespace(st_dev=6, st_ino=9)
        guest = SimpleNamespace(lstat=lambda: SimpleNamespace(st_mode=stat.S_IFLNK), stat=lambda: target,
                                resolve=lambda **_: owner.HYHAL_HOST)
        with patch.object(owner, "canonical", return_value=source), patch.object(
                owner.os, "readlink", return_value=str(owner.HYHAL_HOST)):
            with self.assertRaisesRegex(ValueError, "STABLE_HOST_HYHAL_ALIAS_OBJECT"):
                owner.hyhal_binding(owner.HYHAL_HOST, guest)

    def test_preview_matches_native_payload_except_exclusive_future_digests(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            authority = root / "authority/run.json"
            pre = root / "authority/pre.json"
            args = SimpleNamespace(request=REQUEST, authority=authority, pre=pre,
                                   authority_sha="<FUTURE_AUTHORITY_SHA256>", pre_sha="<FUTURE_PRE_SHA256>")
            seen = []
            with patch.object(owner, "hyhal_binding", return_value={"symlink": True}), patch.object(
                    owner, "canonical", side_effect=lambda path, mode: seen.append(path)):
                preview, projection, _ = owner.render_mounts(args, root, preview=True)
                self.assertNotIn(root / "authority", seen)
                self.assertEqual([entry["mode"] for entry in projection].count("rw"), 1)
                self.assertEqual(projection[-1]["source"], str(owner.HYHAL_HOST))
                self.assertEqual(projection[-1]["target"], str(owner.HYHAL_GUEST))
                self.assertIn(f"{owner.HYHAL_HOST}:{owner.HYHAL_GUEST}:ro", preview["exec_argv"])
                with patch.object(owner, "live_documents", return_value=(
                        dict(epoch=2, native_deadline=4), root, {}, {})), patch.object(owner.time, "time", return_value=3):
                    native = owner.gpu_argv(SimpleNamespace(request=REQUEST, authority=authority, pre=pre,
                                                            authority_sha="a" * 64, pre_sha="b" * 64))
                self.assertIn(root / "authority", seen)
                native = dict(native, exec_argv=[item.replace("a" * 64, "<FUTURE_AUTHORITY_SHA256>").replace(
                    "b" * 64, "<FUTURE_PRE_SHA256>") for item in native["exec_argv"]])
                expected = dict(preview, exec_argv=[item.replace("'<FUTURE_AUTHORITY_SHA256>'",
                    "<FUTURE_AUTHORITY_SHA256>").replace("'<FUTURE_PRE_SHA256>'", "<FUTURE_PRE_SHA256>")
                    for item in preview["exec_argv"]])
                self.assertEqual(native, expected)

    def test_login_only(self):
        with patch.object(owner.sys, "platform", "linux"), patch.object(
                os, "geteuid", return_value=owner.UID, create=True), patch.dict(os.environ, {"SLURM_STEP_ID": "42"}):
            with self.assertRaisesRegex(ValueError, "LOGIN_ONLY_STATIC_MOUNT_PREFLIGHT"):
                owner.mount_preflight(SimpleNamespace())


if __name__ == "__main__":
    unittest.main()
