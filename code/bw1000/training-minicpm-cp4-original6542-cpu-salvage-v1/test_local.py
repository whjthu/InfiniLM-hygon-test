"""Verify original receipts and the actual stale predicate without executing the worker."""
import ast
from hashlib import sha256
from pathlib import Path
import sys
import unittest

import future_gate
import salvage


HERE = Path(__file__).resolve().parent
ROOT = next(path for path in HERE.parents if (path / "code/bw1000").is_dir())
SOURCE = ROOT / "code/bw1000"
RECEIPTS = {
    "accounting": "minicpm-cp4-original6542-second-accounting-ccf8068206214142893c7c3b23128bf2.json",
    "update": "minicpm-cp4-6542-actual-optimizer-and-arm-error-9283ba3217d5414d816eace977fcc00e.json",
    "rank": "minicpm-cp4-6542-local-source-comparison-rank-scalars-698c8d76747f4d098f9e9cf2b21194dd.json",
}


def fixture(rank):
    return dict(rank=rank, world_size=8, completed_global_step=4, diagnostic_stop_step=4,
                diagnostic_stop_requested=True, declared_observation_window_complete=True,
                native_resume_window_complete=False, steps=[{"global_step": 4}], saved_checkpoints=[4],
                inputs=[None] * 4, outputs=[None] * 4)


class TestSalvage(unittest.TestCase):
    def test_authentic_historical_receipts(self):
        bound = salvage.contract(SOURCE / "training-minicpm-off-6329-cp3-cpu-readback-v1/contract.py")
        docs = salvage.authenticate({key: ROOT / "local-only" / name for key, name in RECEIPTS.items()}, bound.doc, False)
        self.assertEqual(docs["accounting"]["accounting"][1][2:4], ["FAILED", "1:0"])
        self.assertEqual(len(docs["update"]["checkpoint_members_stat"]), 17)
        self.assertEqual({item["return_sha"] for item in docs["update"]["rank_result_projection"]},
                         {"c01ef97a03a0394f5544cb0d6f0733e9b3f04223311525946badbdc7ea94a314"})
        self.assertEqual(docs["rank"]["stage_worker_sha"], future_gate.ORIGINAL)

    def test_real_worker_reconstruction_and_only_gate_delta(self):
        candidate = SOURCE / "training-minicpm-off-half-cp3-native-cp4-v1"
        sys.path.insert(0, str(candidate))
        try:
            from resume_render import worker
        finally:
            sys.path.remove(str(candidate))
        stock = SOURCE / "training-minicpm-usgs-exposure25-resume20-target-v2/worker.py"
        raw = worker(stock.read_bytes(), dict(request=salvage.REQUEST, label=salvage.RUN.name, port=30019,
                                               parent="1103606", node="f13r1n19"), salvage.SOURCE_STAGE)
        self.assertEqual(sha256(raw).hexdigest(), future_gate.ORIGINAL)
        fixed = future_gate.rank_metadata_only(raw)
        previous = fixed.replace(future_gate.BOUNDED, future_gate.LEGACY, 1)
        self.assertEqual(ast.parse(fixed).body[0].name, "rank_metadata")
        host = raw.decode()
        self.assertIn(previous, host)
        self.assertNotIn(future_gate.LEGACY, fixed)

        class FakePath:
            def __init__(self, name=""):
                self.name = name

            def __truediv__(self, path):
                return FakePath(self.name + "/" + path)

            def is_file(self):
                return self.name.endswith("/result.json")

        values = [fixture(rank) for rank in range(8)]

        def read(p):
            return values[int(p.name.split("rank-")[1].split("/")[0])]

        def gate(source):
            ns = dict(read=read, file_pin=lambda *args: {"SHA256": "a" * 64})
            exec(compile(source, "<isolated rank gate>", "exec"), ns)
            return ns["rank_metadata"]("resumed", FakePath())

        self.assertTrue(all(row["complete"] is False for row in gate(previous)))
        self.assertTrue(all(row["complete"] is True for row in gate(fixed)))
        for update in ({"diagnostic_stop_requested": False}, {"diagnostic_stop_step": 3},
                       {"native_resume_window_complete": True}, {"declared_observation_window_complete": False},
                       {"saved_checkpoints": []}, {"outputs": []}, {"rank": 6}):
            values[7] = fixture(7) | update
            verdicts = gate(fixed)
            self.assertTrue(all(row["complete"] for row in verdicts[:7]))
            self.assertFalse(verdicts[7]["complete"])
            self.assertFalse(future_gate.bounded_result(values[7], 7))

    def test_deny_wrong_6542_source(self):
        with self.assertRaisesRegex(ValueError, "EXACT_ORIGINAL_6542_TARGET_WORKER"):
            future_gate.rank_metadata_only(b"changed")
        with self.assertRaisesRegex(ValueError, "EXACT_NEW_NUMBERED"):
            salvage.cpu_context("a" * 32, "f13r1n05")


if __name__ == "__main__":
    unittest.main()
