"""Exercise the actual rendered stage and inherited launch.prepare without transport."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from render import APPROVED, FLAGS, HERE, render, scope, wire
from stage import pack, verify, wire_packet


REPO = HERE.parents[2]
LOCAL = REPO / "local-only"
BASE = LOCAL / "training-hunyuanvideo-t09-cp21-pair-5fa3146bb23d-approved-nfs54"
GUEST = LOCAL / "hunyuanvideo-t09-cp22-paired-v1-rendered"
CPU = LOCAL / "hunyuanvideo-t09-cp22-paired-v1-ancestry/original-6311-stdout-byte-identical.json"
REQUEST = "67b414818fe14ee7bd55c337caa067d7"
PUBLICATION = "1" * 40


class CP22Owner(unittest.TestCase):
    def test_guest_and_real_controller_launch_surface(self):
        review = render(REQUEST, BASE, GUEST, CPU)
        prior = json.loads(review["CLAIM.json"])
        self.assertFalse(prior["GPU_GO"])
        self.assertEqual(prior["checkpoint_steps"], [22])
        approved = wire(dict(prior, state=APPROVED, **{key: True for key in FLAGS}))
        files = render(REQUEST, BASE, GUEST, CPU, approved)
        self.assertEqual(len(files), 39)
        self.assertEqual(files["commands.py"], (BASE / "commands.py").read_bytes())
        self.assertEqual(files["launch.py"], (BASE / "launch.py").read_bytes())
        self.assertEqual(files["controller.py"], (BASE / "controller.py").read_bytes())
        self.assertIn(b"derived_step22_body.py", files["production_scope.py"])
        self.assertIn(b"production-second-forward.json", files["production_scope.py"])
        self.assertIn(b"physical_post_evidence", files["read_terminal.py"])
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder).resolve()
            for name, body in files.items():
                (out / name).write_bytes(body)
            packet = pack(out, REQUEST, PUBLICATION)
            transport = wire_packet(out, REQUEST, PUBLICATION, "9" * 32, out / "wire")
            self.assertLessEqual(transport["wire_bytes"], 560000)
            self.assertEqual(transport["transport_request"], "9" * 32)
            self.assertEqual(json.loads((out / "wire/data.json").read_bytes()), packet)
            label, expected = verify(packet, REQUEST, packet["manifest_SHA256"], packet["claim_SHA256"], PUBLICATION)
            self.assertEqual(label, scope(REQUEST))
            self.assertEqual(expected, files)
            packet["source"]["original-6311-stdout.json"] = packet["source"]["CLAIM.json"]
            with self.assertRaisesRegex(ValueError, "EXACT_CLOSED_CP22_STAGE_INVENTORY"):
                verify(packet, REQUEST, packet["manifest_SHA256"], packet["claim_SHA256"], PUBLICATION)
            script = '''
import json, sys, time
from pathlib import Path
root, request, publication, manifest = sys.argv[1:]
sys.path.insert(0, root)
from launch import prepare
from paired_review import native
now, ns = time.time(), time.monotonic_ns()
pin = "2" * 64
rl = dict(remote_observed_epoch=now, authenticated_receipt_SHA256=pin,
          local_freshness=dict(monotonic_before_ns=ns-100000000, monotonic_after_ns=ns,
                              elapsed_ns=100000000, caller_receive_wall_epoch=now))
stub = dict(publication=publication, request_id=request, parent="1103606", node="f13r3n13",
            scope_is_new=True, manifest_SHA256=manifest, preflight_SHA256=pin, authority_SHA256=pin,
            route_SHA256=pin, epoch=now, windows_roundtrip=rl)
_, source, context = prepare(publication, stub, Path(root))
assert source and context["request_id"] == request
base = Path(root) / "fixture"
empty = native(base)
assert empty["planned_updates"] == empty["missing_updates"] == 2 and not empty["native_evidence_complete"]
folder = base / "step22-paired/native_rate"
folder.mkdir(parents=True)
path = folder / "optimizer-intent.json"
path.write_text(json.dumps(dict(global_step=22, arm="native_rate", factor=1., applied_lr=[1e-5])))
partial = native(base)
assert partial["update_completion_uncertain"] and partial["completed_updates"] == 0
(folder / "optimizer-returned.json").write_bytes(path.read_bytes())
assert native(base)["completed_updates"] == 1
print(json.dumps(context, sort_keys=True))
'''
            result = subprocess.run([sys.executable, "-I", "-S", "-B", "-c", script, str(out),
                                     REQUEST, PUBLICATION, packet["manifest_SHA256"]],
                                    capture_output=True, check=True)
            self.assertIn((scope(REQUEST) + "/src/controller.py").encode(), result.stdout)

    def test_refuse_reused_scope_and_wrong_approval(self):
        with self.assertRaisesRegex(ValueError, "EXACT_NEW_CP22_BUSINESS_SCOPE"):
            render("5fa3146bb23d492db044073fafedc0a2", BASE, GUEST, CPU)
        with self.assertRaisesRegex(ValueError, "EXACT_FRESH_SEPARATELY_ADOPTED_CP22_OWNER_CLAIM"):
            render(REQUEST, BASE, GUEST, CPU, b'{"GPU_GO":true}')


if __name__ == "__main__":
    unittest.main()
