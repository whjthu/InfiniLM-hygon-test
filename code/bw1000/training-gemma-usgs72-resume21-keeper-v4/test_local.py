"""Run the rendered compute loop locally using the frozen real RSS classifier."""
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

V3 = Path(__file__).resolve().parents[1] / "training-gemma-usgs72-resume21-keeper-v3"
SUPERVISOR = V3.parent / "training-gemma-usgs72-resume20to25-supervisor-v1"


def exercise(keeper, rss, root, written, fail_sidecar):
    request = "1" * 32
    identity = dict(PID=55, PPID=44, PGID=55, startticks=33, state="R")
    clock = SimpleNamespace(now=0)
    calls = []

    def ticks():
        clock.now += 1
        return clock.now

    class Child:
        pid, returncode, stdin = 55, None, io.BytesIO()

        def poll(self):
            calls.append("poll")
            return None

    class Owner:
        @staticmethod
        def document(path, *args, **kwargs):
            return {"run.json": run, "pre.json": {}, "guest-argv.json": geometry, "gpu-once.json": once}[path.name]

        @staticmethod
        def nofollow(path, cap):
            if path.parent.name != "rank-03":
                raise FileNotFoundError()
            wire = json.dumps(dict(rank=3, local_rank=3, PID=55, startticks=33)).encode()
            return wire, {"SHA256": hashlib.sha256(wire).hexdigest()}

        @staticmethod
        def put(path, data):
            name = path.name
            calls.append(name)
            if name == "rss-original-classifier.json" and fail_sidecar:
                raise OSError("synthetic disk failure")
            raw = json.dumps(data, sort_keys=True).encode()
            written[name] = json.loads(raw)
            path.write_bytes(raw)
            return hashlib.sha256(raw).hexdigest()

        gpu_argv = staticmethod(lambda _: geometry)
        physical = staticmethod(lambda *a, **k: None)

    run = dict(epoch=1000, pre_SHA256="p", request=request, boot_id="boot", keeper_manifest_SHA256="m",
               dispatch_SHA256="d")
    for key, global_name in (("original_accounting_correction_SHA256", "CORRECTION_SHA"),
                             ("original_gate_SHA256", "GATE_SHA"), ("cold_cache_5358_SHA256", "CACHE_RESULT_SHA"),
                             ("stage_SHA256", "STAGE_SHA"), ("preflight_SHA256", "PREFLIGHT_SHA"),
                             ("scope_SHA256", "SCOPE_SHA")):
        if global_name not in keeper:
            keeper[global_name] = global_name
        run[key] = keeper[global_name]
    geometry = dict(exec_argv=[])
    once = dict(request=request, native_authority_SHA256="r", native_argv_SHA256="a", dispatch_SHA256="d")

    def held(*args):
        assert calls.count("poll") == 2
        calls.append("held")
        return dict(reaped=True)

    def cleanup(*args, **kwargs):
        calls.append("owned")
        return dict(owned_processes_remaining=0)

    snapshot = {44: {"startticks": 22}, 55: identity}
    base = SimpleNamespace(contract=SimpleNamespace(Clock=lambda _: SimpleNamespace(left=lambda _: 3)),
                           rss_monitor=SimpleNamespace(RSS_SOFT_BYTES=rss["RSS_SOFT_BYTES"],
                               sample_group_rss=lambda r, m: rss["sample_group_rss"](r, m, reader=lambda row:
                                   rss["checked_owned_rss"](row, identity, lambda: b"State:\tR\n", lambda: identity))),
                           owned_processes=SimpleNamespace(native_command=None, snapshot=lambda: snapshot,
                               refresh=lambda *x: None, cleanup=cleanup),
                           held_child=SimpleNamespace(cleanup_held=held))

    class SourcePath:
        def read_text(self):
            return "boot"

    keeper.update(ROOT=root, REQUEST=request, on_step=lambda _: "1103606.99999", pid_group=lambda *x: True,
                  os=SimpleNamespace(getpid=lambda: 44), Path=lambda _: SourcePath(),
                  time=SimpleNamespace(monotonic_ns=ticks, time=lambda: 1000, sleep=lambda _: None),
                  subprocess=SimpleNamespace(Popen=lambda *a, **kw: Child(), PIPE=-1),
                  signal=SimpleNamespace(SIGTERM=15, SIG_IGN=1, getsignal=lambda _: 0, signal=lambda *a: None))
    outcome = keeper["compute_gpu"](SimpleNamespace(run_sha="r", argv_sha="a", manifest_sha="m"), Owner(), base)
    return outcome, calls


def load(path):
    scope = {"__name__": "fixture", "__file__": str(path)}
    exec(compile(path.read_bytes(), str(path), "exec"), scope)
    return scope


class Tests(unittest.TestCase):
    def test_original_twice_then_reject_and_private_sidecar_error(self):
        if (Path(__file__).resolve().parent / "render.py").is_file():
            render = load(Path(__file__).resolve().parent / "render.py")
            source = render["keeper_bytes"]()
        else:
            source = (Path(__file__).resolve().parent / "keeper.py").read_bytes()
        rss = load(SUPERVISOR / "rss_monitor.py")
        for fail in (False, True):
            with self.subTest(fail=fail), tempfile.TemporaryDirectory() as tmp:
                kept = {"__name__": "fixture", "__file__": "keeper.py"}
                exec(compile(source, "keeper.py", "exec"), kept)
                written = {}
                outcome, calls = exercise(kept, rss, Path(tmp), written, fail)
                obs = outcome["rss_original_classifier"]
                self.assertEqual(outcome["failure"]["reason_code"], "OWNED_RSS_SCHEMA_OR_PERSISTENT_MISSING")
                self.assertEqual(obs["failure"], outcome["failure"])
                self.assertEqual(obs["first_live_missing"]["classification"], "LIVE_MISSING_RSS")
                self.assertEqual(obs["rss_guard_rejection"]["classification"], "LIVE_MISSING_RSS_PERSISTENT")
                self.assertEqual(obs["rss_guard_rejection"]["rank_binding"]["rank"], 3)
                self.assertEqual(obs["last_original_poll"]["PID"], obs["held_child_before_cleanup"]["identity"]["PID"])
                self.assertIsNone(obs["held_child_before_cleanup"]["cached_returncode"])
                self.assertLess(obs["first_live_missing"]["captured_monotonic_ns"],
                                obs["rss_guard_rejection"]["captured_monotonic_ns"])
                self.assertLess(obs["held_child_before_cleanup"]["observed_monotonic_ns"], obs["cleanup_started_monotonic_ns"])
                self.assertLess(obs["cleanup_started_monotonic_ns"], obs["rank_owner_read_after_cleanup_monotonic_ns"])
                self.assertEqual(calls[-4:], ["held", "owned", "rss-original-classifier.json", "native-outcome.json"])
                self.assertTrue(outcome["cleanup_complete"])
                if fail:
                    self.assertEqual(outcome["rss_original_classifier_sidecar"]["error"]["type"], "OSError")
                else:
                    self.assertEqual(written["rss-original-classifier.json"], obs)


if __name__ == "__main__":
    unittest.main()
