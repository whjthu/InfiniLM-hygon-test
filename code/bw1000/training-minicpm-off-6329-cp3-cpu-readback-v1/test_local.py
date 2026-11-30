"""Tests for actual archived history, new CPU-only admission and receipt framing."""
import json
from pathlib import Path
from types import SimpleNamespace
import unittest

from contract import CP, historical, rank_state, SCOPE
from host import AUTHORIZED_NODE, claim_gate, command, extract_result, site, verify_history
from reader import checkpoint_open_denied, optimizer_and_schedule, rng_payload


ROOT = Path(__file__).resolve().parents[3]
ARCHIVE = ROOT / "results/bw1000/2026-12-01/training-reserve-minicpm-v2-original6329-real-update-terminal.json"
REQ = "a" * 32
NODE = AUTHORIZED_NODE


class Gates(unittest.TestCase):
    def test_audit_accepts_only_the_exact_ancillary_bin(self):
        self.assertFalse(checkpoint_open_denied(str(CP / "training_args.bin")))
        self.assertFalse(checkpoint_open_denied(str(CP / "adapter_model.safetensors")))
        self.assertTrue(checkpoint_open_denied(str(CP.parent / "training_args.bin")))
        self.assertTrue(checkpoint_open_denied(str(CP / "pytorch_model.bin")))
        self.assertTrue(checkpoint_open_denied("/dev/kfd"))

    def test_actual_archive_uses_failed_gpu_clean_post(self):
        actual = historical(ARCHIVE)
        def q(*cmd):
            gpu = cmd[2].endswith(".6329")
            row = actual["actual_gpu" if gpu else "actual_post"]
            times = ["2026-11-30T21:01:30", "2026-11-30T21:03:27"] if gpu else ["2026-11-30T21:03:30"] * 2
            return ["|".join([*row[:7], *times])]
        verify_history(q, actual)
        with self.assertRaisesRegex(ValueError, "EXACT_LIVE_READ"):
            verify_history(q, dict(actual, actual_gpu=[*actual["actual_gpu"][:2], "COMPLETED", *actual["actual_gpu"][3:]]))
        self.assertTrue(actual["repeat_original"] is False)

    def test_alternate_node_only_and_no_gpu_command(self):
        grant = dict(request=REQ, parent="1103606", node=NODE, authorized_node=True, issued_epoch=20,
                     inventory_SHA256="1"*64, source_manifest_SHA256="2"*64, CPU=4, memory_MiB=8192,
                     DCU=0, GPU_GO=False, training_GO=False)
        claim_gate(grant, REQ, "2"*64, 30)
        with self.assertRaisesRegex(ValueError, "EXACT_FRESH_EMPTY|EXACT_FRESH_IDLE"):
            claim_gate(dict(grant, node="f13r1n19"), REQ, "2"*64, 30)
        with self.assertRaises(ValueError):
            claim_gate(dict(grant, DCU=1), REQ, "2"*64, 30)
        other = []
        def q(*cmd):
            if cmd[:3] == ("scontrol", "show", "job"):
                return [f"JobId=1103606 JobState=RUNNING UserId=owner(154459) NodeList={NODE} EndTime=2099-12-01T20:00:00"]
            if cmd[:3] == ("scontrol", "show", "step"):
                return ["StepId=1103606.6333 NodeList=f13r1n19", *other]
            if cmd[:2] == ("squeue", "--steps"):
                return []
            if cmd[0] == "squeue":
                return ["1103606|RUNNING|" + NODE]
            return []
        site(q, NODE, "new")
        other.append("StepId=1103606.7000 NodeList=" + NODE)
        with self.assertRaisesRegex(ValueError, "OTHER_NODE_CONTROLLER"):
            site(q, NODE, "new")
        argv = command(Path("/candidate"), REQ, NODE, "new", "1"*64)
        self.assertIn("--gres=none", argv)
        self.assertIn("--nodelist=" + NODE, argv)
        self.assertIn("source /opt/dtk/env.sh >&2", argv[-1])

    def test_rank_and_reader_framing(self):
        evidence = {"SHA256": "a"*64}
        rank = dict(rank=0, world_size=8, completed_global_step=3, diagnostic_stop_step=3,
                    diagnostic_stop_requested=True, native_resume_window_complete=False,
                    declared_observation_window_complete=True, saved_checkpoints=[3], inputs=[0]*4, outputs=[0]*4,
                    steps=[dict(global_step=3, state={k:evidence for k in ("adapter", "optimizer", "scheduler")})],
                    RNG_loads=[{"saved_equal": True}])
        self.assertEqual(rank_state(0, rank)["optimizer"], evidence)
        with self.assertRaises(ValueError):
            rank_state(0, dict(rank, saved_checkpoints=[]))
        marker = b"MINICPM_6329_CP3_CPU "
        value, prefix = extract_result(b"controlled environment output\n" + marker + json.dumps({"scope": SCOPE}).encode() + b"\n")
        self.assertEqual(value["scope"], SCOPE)
        self.assertEqual(prefix["line_count"], 1)
        with self.assertRaisesRegex(ValueError, "EXACT_ONE_BOUNDED"):
            extract_result(marker + b"{}\n" + marker + b"{}\n")

    def test_native_optimizer_and_rng_structural_projection(self):
        class Scalar:
            device = SimpleNamespace(type="cpu")
            dtype = "uint8"
            ndim = 1
            def item(self):
                return 3
            def numel(self):
                return 1
        torch = SimpleNamespace(is_tensor=lambda value: isinstance(value, Scalar), uint8="uint8")
        group = dict(params=list(range(372)), initial_lr=1e-4, lr=6e-5)
        opt = dict(param_groups=[group], state={i: {"step": Scalar()} for i in range(372)})
        schedule = dict(last_epoch=3, _step_count=4, base_lrs=[1e-4], _last_lr=[6e-5])
        self.assertEqual(optimizer_and_schedule(torch, opt, schedule)["adamw_slots"], 372)
        with self.assertRaisesRegex(ValueError, "EXACT_NATIVE_CP3_SCHEDULER"):
            optimizer_and_schedule(torch, opt, dict(schedule, last_epoch=2))
        raw = dict(python=(0,0,0), numpy=(0,0,0,0,0), cpu=Scalar(), cuda=[Scalar()])
        digest = {"SHA256": "a"*64}
        projected = rng_payload(torch, raw, lambda v: digest, digest)
        self.assertIsNone(projected["matched_live_at_save"])
        self.assertFalse(projected["applied_to_device"])


if __name__ == "__main__":
    unittest.main()
