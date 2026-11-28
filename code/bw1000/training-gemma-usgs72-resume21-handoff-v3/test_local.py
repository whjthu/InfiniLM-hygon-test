"""Run the extracted V2 closure and targeted custody/schema guards on CPU fixtures."""
import ast
from importlib.util import spec_from_file_location, module_from_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]


def load(name, path):
    spec = spec_from_file_location(name, path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


adapter = load("v3_adapter_fixture", HERE / "adapter.py")
keeper = load("v3_keeper_fixture", HERE.parent / "training-gemma-usgs72-resume21-keeper-v3/keeper.py")
V2 = HERE.parent / "training-gemma-usgs72-resume21-keeper-v2/handoff.py"
LEGACY = REPO / "tools/llava_clevr_orderly_handoff.py"
CLAIM = dict(standby_request="ee25521c7f1ab7fa2fa909751b57e79c", holder="1103606.5353", port=49331,
             request="1c123334123443d3b1cd1234eead6766", observation="b421252291034674a1ed18fe1af62585",
             worker_SHA256="a"*64, expected_SHA256="b"*64, submission_SHA256="c"*64)


class Fixtures(unittest.TestCase):
    def test_actual_readonly_v2_closure_and_standby_reader(self):
        with TemporaryDirectory() as directory:
            parent = Path(directory).resolve()
            with patch.object(adapter, "RESULTS", parent):
                funcs, evidence = adapter.original_compute(V2, LEGACY, parent / "base", CLAIM)
                target, receipt = adapter.holder_paths(CLAIM)
                self.assertEqual(receipt.name, "submission-receipt.json")
                target.mkdir(parents=True)
                pci = [f"0000:{i:02x}:00.0" for i in range(8)]
                expected = dict(request=CLAIM["standby_request"], parent=adapter.PARENT,
                                node=adapter.NODE, label=adapter.holder_label(CLAIM), pci=pci)
                worker = dict(node=adapter.NODE, step=CLAIM["holder"], synthetic=True, pci=pci, worker_pid=87)
                stamps = [adapter.write(target / (name + ".json"), row) for name, row in (
                    ("expected", expected), ("worker", worker))]
                self.assertEqual(evidence(), (*stamps, worker))
        self.assertTrue(any(isinstance(item, str) and "step_5353" in item for item in funcs["compute"].__code__.co_consts))
        self.assertNotIn("start", funcs)
        self.assertNotIn("account_observer", funcs)
        self.assertNotIn("release_holder", evidence.__globals__)
        self.assertNotIn("query", evidence.__globals__)

    def test_rows_capture_to_terminal_and_independent_post(self):
        when = lambda suffix: "2026-11-28T16:" + suffix
        now = keeper.utc(when("45:20"))
        running = [CLAIM["holder"], adapter.holder_label(CLAIM), "RUNNING", "0:0", "295", adapter.NODE,
                   adapter.TRES, when("40:00"), "Unknown"]
        holder = [*running[:2], "COMPLETED", "0:0", "300", *running[5:8], when("45:00")]
        label = "gemma-resume21-holder-"
        usage = "cpu=2,mem=2G,node=1"
        cap = ["1103606.5600", label + "capture-" + CLAIM["request"][:12], "COMPLETED", "0:0", "1",
               adapter.NODE, usage, when("44:55"), when("44:56")]
        post = ["1103606.5601", label + "post-" + CLAIM["request"][:12], "COMPLETED", "0:0", "1",
                adapter.NODE, usage, when("45:05"), when("45:06")]
        stable = dict(boot_id="b", pci=[str(i) for i in range(8)])
        capture = dict(step=cap[0], boot=stable["boot_id"], pci=stable["pci"], observed_epoch=keeper.utc(when("44:56")))
        physical = dict(step=post[0], **stable)
        rows = dict(holder_running=running, capture=cap, holder_terminal=holder, post=post, controller_after={},
                    queue_after=[], checked_epoch=now-1)
        term = lambda row: row[2] == "COMPLETED"
        self.assertEqual(adapter.qualify_rows(rows, CLAIM, capture, physical, keeper, term, now), (running, holder, post))
        for update in (dict(queue_after=["1103606.5633"]), dict(checked_epoch=now-31), dict(controller_after={"new": {}})):
            with self.assertRaisesRegex(ValueError, "EXACT_FRESH_BOTH_SCHEDULER"):
                adapter.qualify_rows(dict(rows, **update), CLAIM, capture, physical, keeper, term, now)
        with self.assertRaisesRegex(ValueError, "ORIGINAL_RUNNING_CAPTURE_TERMINAL_POST"):
            adapter.qualify_rows(rows, CLAIM, capture, dict(physical, boot_id="other"), keeper, term, now)

    def test_source_has_no_scheduler_or_signal_or_process_start(self):
        tree = ast.parse((HERE / "adapter.py").read_bytes())
        names = {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
        self.assertFalse({"Popen", "system", "execv", "kill", "killpg"} & names)
        self.assertNotIn("subprocess", (HERE / "adapter.py").read_text().splitlines()[:30])


if __name__ == "__main__":
    unittest.main()
