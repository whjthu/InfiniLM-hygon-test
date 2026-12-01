"""Offline checks against the original failed accounting and the generated HOST."""

from datetime import datetime, timezone
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import policy
import render


REPO = Path(__file__).resolve().parents[3]
EXISTING = REPO / "local-only/vggt-cp10-step11-n01-runtime-4883bbfb172f47688fd9f7bdf1f15897"
FAILED_RECEIPT = REPO / "local-only/vggt-native6379-original-terminal-and-component-diagnosis-511ec969cd1246eb9d76585e7d8b9954.json"
REQUEST = "a" * 32
EPOCH = datetime(2026, 12, 2, 0, 1, tzinfo=timezone.utc).timestamp()


def old_records():
    raw = FAILED_RECEIPT.read_bytes()
    assert sha256(raw).hexdigest() == "5bf9dfbfefea6ea820cb42202cbbd0cd1cd0f05d4f3050908cade187bc46e668"
    return list(json.loads(raw)["response"]["readback"]["accounted"].values())


def target(spec):
    return spec in (policy.DIAG_NODE, "f13r1n[01-02]")


def make_row(number, label, state="COMPLETED", code="0:0", *, role="gpu"):
    resources = "cpu=4,gres/dcu=1,mem=64G,node=1" if role == "gpu" else "cpu=2,mem=2G,node=1"
    return ["1103606." + str(number), label, state, code, "0", policy.DIAG_NODE, resources,
            "2026-12-02T00:01:15", "2026-12-02T00:01:15"]


class SourceAndPolicy(unittest.TestCase):
    def test_original_accounting_present_and_immutable(self):
        rows = old_records()
        original = dict(kind="original_clean_post", row=policy.POST_ROW)
        self.assertEqual(policy.check_current_release(rows, original, target), (policy.FAILED_ROW, policy.POST_ROW))
        with self.assertRaisesRegex(ValueError, "CLOSURE_NOT_OBSERVED"):
            policy.check_current_release(rows[:-2], original, target)
        rows[0][8] = "2026-11-30T22:55:48"
        with self.assertRaisesRegex(ValueError, "ACCOUNTING_CHANGED"):
            policy.check_current_release(rows, original, target)

    def test_live_or_another_later_gpu_reject_old_release(self):
        archive = old_records()
        current = make_row(7000, "training80-dcu-standby-0123456789ab-f13r1n01")
        current[6] = "cpu=8,mem=16G,gres/dcu=8,node=1"
        newest = dict(kind="owned_standby_terminal", row=current)
        self.assertEqual(policy.check_current_release([*archive, current], newest, target),
                         (policy.FAILED_ROW, policy.POST_ROW))
        live = make_row(7001, "owned", "RUNNING")
        live[5] = "f13r1n[01-02]"
        with self.assertRaisesRegex(ValueError, "LIVE_OR_UNKNOWN"):
            policy.check_current_release([*archive, current, live], newest, target)
        live[2] = "COMPLETED"
        with self.assertRaisesRegex(ValueError, "LATEST_GPU_RELEASE"):
            policy.check_current_release([*archive, current, live], newest, target)
        with self.assertRaisesRegex(ValueError, "RELEASE_SUPERSEDED"):
            policy.check_current_release([*archive, current], dict(kind="original_clean_post", row=policy.POST_ROW), target)

    def test_no_terminal_for_running_missing_or_wrong_gpu(self):
        row = make_row(7001, "exact-gpu", "FAILED", "2:0")
        is_gpu = lambda r, role: role == "gpu" and "gres/dcu=1" in r[6]
        self.assertTrue(policy.exact_terminal_gpu(row, "exact-gpu", is_gpu))
        self.assertFalse(policy.exact_terminal_gpu(None, "exact-gpu", is_gpu))
        self.assertFalse(policy.exact_terminal_gpu(row, "wrong-gpu", is_gpu))
        row[2] = "RUNNING"
        self.assertFalse(policy.exact_terminal_gpu(row, "exact-gpu", is_gpu))

    def test_guest_status_and_invalid_witness(self):
        base = dict(request=REQUEST, assigned_PCI="pci", step="step",
                    planned_convolutions=1, planned_optimizer_updates=0, optimizer_calls=0, no_replay=True,
                    status="failed", conv_call_entered=True, conv_call_returned=False,
                    conv_intent_exists=True, miopen_status_unknown_reported=True)
        self.assertEqual(policy.guest_status(dict(base, failure_phase="original_conv"), REQUEST, "step", "pci"),
                         "MIOPEN_STATUS_UNKNOWN")
        self.assertEqual(policy.guest_status(dict(base, conv_call_returned=True, failure_phase="sync"),
                                             REQUEST, "step", "pci"), "SYNC_FAILED")
        with self.assertRaisesRegex(ValueError, "INCONSISTENT_CONV_PHASE"):
            policy.guest_status(dict(base, failure_phase="before_conv"), REQUEST, "step", "pci")
        with self.assertRaisesRegex(ValueError, "MISSING_SYNCHRONIZED_GUEST"):
            policy.guest_status(dict(base, status="synchronized"), REQUEST, "step", "pci")

    def test_render_and_reducer_keeps_failed_and_unknown_separate(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve() / "out"
            pin = render.render(EXISTING, root)
            spec = spec_from_file_location("rendered_vggt_single_conv_host", root / "host.py")
            host = module_from_spec(spec)
            spec.loader.exec_module(host)
            package = host.source(root, pin)
            self.assertEqual(len(package), 19)
            for name in ("src/owner.py", "pair/worker.py", "probe.py"):
                self.assertEqual(package[name], (EXISTING / name).read_bytes())
            self.assertEqual(host.label(REQUEST), "vggt-cp10-cursor2-conv-n01-aaaaaaaaaaaa")
            with self.assertRaisesRegex(ValueError, "EXACT_NEW_STEP11_REQUEST"):
                host.label("4883bbfb172f47688fd9f7bdf1f15897")
            call = (root / "host.py").read_text()
            self.assertIn('["/vggt-conv-diagnostic/guest.py", "run", "--request", request', call)
            self.assertNotIn('"--arm", "pair"', call)
            self.assertIn('check_current_release(rows(q), release, contains_node)', call)
            self.assertIn('UNKNOWN_GPU_NO_REPLAY', call)
            host.RESULTS = root
            self.check_independent(host, root)

    def check_independent(self, host, root):
        n = policy.DIAG_NODE
        pre = make_row(7001, host.label(REQUEST, "pre"), role="pre")
        gpu = make_row(7002, host.label(REQUEST, "gpu"), "FAILED", "2:0")
        post = make_row(7003, host.label(REQUEST, "post"), role="post")
        roster = ["pci"] + [str(i) for i in range(7)]
        roster.sort()
        snapshot = dict(request=REQUEST,node=n,pci=roster,boot_id="boot",port_clear=True,kfd_holder_count=0,
                        full_fd_inventory_performed=True)
        witness = dict(request=REQUEST, step=gpu[0], assigned_PCI="pci", boot_id="boot", batch_cursor=2,
                       global_optimizer_step=11, planned_convolutions=1, planned_optimizer_updates=0)
        guest = dict(witness,status="failed", optimizer_calls=0, no_replay=True,conv_intent_exists=True,
                     conv_call_entered=True,conv_call_returned=False, failure_phase="original_conv",
                     miopen_status_unknown_reported=True)
        outcome = dict(request=REQUEST, planned_updates=0, GPU_attempted=True, stages={"pre":dict(row=pre[:7])},
                       conv_result_SHA256="guest",conv_intent_SHA256="intent")
        docs = {"outcome.json":outcome,
                "intent.json":dict(request=REQUEST,epoch=EPOCH,deadline=EPOCH+1200,boot="boot",roster=roster),
                "before.json":dict(snapshot,step=pre[0]),
                "after.json":dict(snapshot,step=post[0],GPU_step=gpu[0]),
                "device.json":dict(request=REQUEST,step=gpu[0],pci="pci")}
        accounting = {r[0]: [r] for r in (pre,gpu,post)}
        old = SimpleNamespace(resources=lambda r, role: (role=="gpu")==("gres/dcu=1" in r[6]))
        args = SimpleNamespace(outcome_sha="outcome",request=REQUEST)
        with patch.object(host,"doc",side_effect=lambda p,*_:docs[p.name]), \
             patch.object(host,"rows",side_effect=lambda q,s:accounting[s]), \
             patch.object(host,"read",side_effect=lambda p,*_,**__:json.dumps(
                guest if p.name=="conv-result.json" else witness).encode()):
            absent = host.independent(root,old,args)
            self.assertEqual(absent["status"],"GPU_UNKNOWN")
            self.assertFalse(absent["exact_clean_post"])
            outcome["stages"].update(gpu=dict(row=gpu[:7]),post=dict(row=post[:7]))
            failed = host.independent(root,old,args)
            self.assertEqual(failed["status"],"MIOPEN_STATUS_UNKNOWN")
            self.assertTrue(failed["exact_clean_post"])
            self.assertEqual(failed["planned_updates"],0)
            outcome["conv_result_SHA256"] = None
            missing = host.independent(root,old,args)
            self.assertEqual(missing["status"],"NO_GUEST_TERMINAL_RESULT")
            self.assertTrue(missing["exact_clean_post"])


if __name__ == "__main__":
    unittest.main()
