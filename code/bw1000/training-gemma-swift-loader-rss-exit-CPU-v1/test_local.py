"""Offline checks of the exact production classifier and held-scope glue."""
from contextlib import ExitStack
import importlib
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
from unittest import TestCase, main, mock, skipUnless

import bundle


class Witness(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.sources = bundle.sources()
        for name, raw in self.sources.items():
            path = self.root / name
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(raw)
            if "/" not in name:
                self.addCleanup(sys.modules.pop, name.removesuffix(".py"), None)
        sys.path.insert(0, temp.name)
        self.addCleanup(sys.path.remove, temp.name)
        self.obs = importlib.import_module("observe")

    def test_frozen_source_and_single_child_release_syntax(self):
        self.assertEqual(len(self.sources), 13)
        self.assertEqual(self.obs.ident.sha(self.sources["rss_monitor.py"]), self.obs.ident.PIN)
        self.assertEqual(self.obs.ident.sha(self.sources["cold/SOURCE_FILES.json"]), self.obs.COLD_SHA)
        compile(self.obs.BOOTSTRAP, "held", "exec")
        self.assertEqual(self.obs.INTERVAL, .25)

    def test_live_missing_then_rejection_uses_original_group_policy(self):
        obs = self.obs
        saved = dict(PID=23, startticks=122, state="R", PPID=1, flags=4)
        resources = dict(samples=0,sampled_group_peak_RSS_bytes=0,soft_limit_exceeded=False)
        reader = obs.Reader(self.root, resources)
        raw = b"Name:\tpython\nState:\tR (running)\n"
        with ExitStack() as stack:
            for name in ("O_DIRECTORY", "O_NOFOLLOW"):
                stack.enter_context(mock.patch.object(os, name, 0, create=True))
            scope = dict(open=mock.DEFAULT, close=mock.DEFAULT, fstat=mock.DEFAULT, getuid=mock.DEFAULT)
            system = stack.enter_context(mock.patch.multiple(os, **scope, create=True))
            system["open"].return_value = 9
            system["fstat"].return_value = SimpleNamespace(st_uid=8)
            system["getuid"].return_value = 8
            stack.enter_context(mock.patch.object(obs.ident, "state", return_value=saved.copy()))
            stack.enter_context(mock.patch.object(obs.ident, "read_dirfd", return_value=raw))
            stack.enter_context(mock.patch.object(obs.ident, "statm", return_value={"status": "OBSERVED", "pages": {"resident": 0}}))
            stack.enter_context(mock.patch.object(obs.ident,"make_pidfd", return_value=(None, {"status": "API_ABSENT"})))
            obs.rss.sample_group_rss({23: saved}, resources, reader=reader)
            self.assertIsNone(resources["last_sample"]["group_RSS_bytes"])
            self.assertEqual(resources["last_sample"]["classifications"], {"LIVE_MISSING_RSS": 1})
            self.assertEqual(reader.first_live_missing["status_SHA256"], obs.ident.sha(raw))
            self.assertTrue(reader.first_live_missing["same_proc_dirfd"])
            self.assertEqual(reader.first_live_missing["stat_before"]["flags"], 4)
            self.assertFalse(reader.first_live_missing["statm_substituted_for_VmRSS"])
            with self.assertRaisesRegex(ValueError, "OWNED_RSS_SCHEMA_OR_PERSISTENT_MISSING"):
                obs.rss.sample_group_rss({23: saved}, resources, reader=reader)
        self.assertEqual(resources["RSS_last_failure"]["classification"], "LIVE_MISSING_RSS_PERSISTENT")
        self.assertTrue((self.root / "first-live-missing.json").is_file())

    def test_after_status_missing_identity_disappearance_stays_typed(self):
        obs = self.obs
        saved = dict(PID=23, startticks=122, state="R", PPID=1, flags=4)
        reader = obs.Reader(self.root, {"samples": 0})
        with ExitStack() as stack:
            for name in ("O_DIRECTORY", "O_NOFOLLOW"):
                stack.enter_context(mock.patch.object(os, name, 0, create=True))
            mocks = stack.enter_context(mock.patch.multiple(os, open=mock.DEFAULT, fstat=mock.DEFAULT,
                                                          close=mock.DEFAULT, getuid=mock.DEFAULT, create=True))
            mocks["open"].return_value = 6
            mocks["fstat"].return_value = SimpleNamespace(st_uid=8)
            mocks["getuid"].return_value = 8
            stack.enter_context(mock.patch.object(obs.ident, "state", side_effect=[saved, FileNotFoundError()]))
            stack.enter_context(mock.patch.object(obs.ident, "read_dirfd", return_value=b"State: R\n"))
            stack.enter_context(mock.patch.object(obs.ident, "statm", return_value={"status": "OBSERVED", "pages": {"resident": 0}}))
            stack.enter_context(mock.patch.object(obs.ident, "make_pidfd", return_value=(None, {"status": "API_ABSENT"})))
            row = reader(saved)
        self.assertEqual(row["classification"], "ABSENT_DURING_SAMPLE")
        self.assertIsNone(reader.first_live_missing)
        self.assertEqual(reader.first["projection"]["classification"], "ABSENT_DURING_SAMPLE")
        self.assertFalse(reader.first["pidfd_identity_verified"])

    @skipUnless(sys.platform == "linux", "requires Linux procfs and waitid")
    def test_real_held_subprocess_identity_without_replaying_old_controls(self):
        obs = self.obs
        command = [sys.executable, "-c", "import sys; sys.stdin.buffer.read()"]
        child = subprocess.Popen(command, stdin=subprocess.PIPE, start_new_session=True)
        try:
            row = obs.Session(child.pid, self.root).snapshot()[child.pid]
            self.assertEqual((row["PPID"], row["SID"]), (os.getpid(), child.pid))
            self.assertIsNone(obs.reap_evidence(child))
            child.stdin.close()
            until = time.monotonic()+1.5
            terminal = obs.reap_evidence(child)
            while terminal is None and time.monotonic() < until:
                time.sleep(.025)
                terminal = obs.reap_evidence(child)
            self.assertEqual(terminal["status"], 0)
            self.assertEqual(child.wait(timeout=1), 0)
        finally:
            if not child.stdin.closed:
                child.stdin.close()
            child.wait(timeout=2)


if __name__ == "__main__":
    main()
