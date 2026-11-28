"""Focused fixture for the new ordering proof and frozen producer/reader render."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import bundle
import ordered_optimizer as w


class Tensor:
    dtype, shape = "torch.float32", (1, 2)

    def __init__(self, bytes_):
        self.bytes = bytes_

    def is_floating_point(self):
        return True

    def detach(self):
        return self

    def to(self, *, device):
        assert device == "cpu"
        return self

    def contiguous(self):
        return self

    def view(self, dtype):
        assert dtype == "torch.uint8"
        return self

    def numpy(self):
        return self

    def tobytes(self):
        return self.bytes


class Param:
    requires_grad, dtype, shape = True, "torch.float32", (1, 2)


class Tests(unittest.TestCase):
    def setUp(self):
        self.group_patch = patch.object(w, "COUNTS", [2])
        self.group_patch.start()
        self.addCleanup(self.group_patch.stop)
        self.a, self.b = Param(), Param()
        self.rows = [("base.layer.lora_A.default.weight", self.a), ("base.layer.lora_B.default.weight", self.b)]
        self.states = {id: {"step": 2, "exp_avg": Tensor(b"a"+bytes([id])),
                            "exp_avg_sq": Tensor(b"b"+bytes([id]))} for id in (3, 8)}
        self.optimizer = SimpleNamespace(param_groups=[{"params": [self.b, self.a]}],
            state={self.b: self.states[3], self.a: self.states[8]},
            state_dict=lambda: {"param_groups": [{"params": [3, 8]}], "state": self.states})
        self.model = SimpleNamespace(named_parameters=lambda *, remove_duplicate: iter(self.rows))
        self.torch = SimpleNamespace(Tensor=Tensor, uint8="torch.uint8",
                                     isfinite=lambda _: SimpleNamespace(all=lambda: True))

    def test_exact_live_binding_then_saved_readback(self):
        slots = w.layout(self.optimizer, self.model, self.optimizer.state_dict())
        self.assertEqual([slot["name"] for slot in slots[0]], [self.rows[1][0], self.rows[0][0]])
        moments = w.capture_final(self.optimizer, self.model, slots, self.torch)
        adapter = {"base.layer.lora_A.weight": self.a, "base.layer.lora_B.weight": self.b}
        w.verify_checkpoint(self.optimizer.state_dict(), slots, moments, adapter, self.torch)
        aliased = dict(self.states[3])
        aliased["exp_avg"] = Tensor(aliased["exp_avg"].bytes)
        self.optimizer.state[self.b] = aliased
        with self.assertRaisesRegex(ValueError, "DIRECTLY_BOUND"):
            w.capture_final(self.optimizer, self.model, slots, self.torch)
        self.states[3]["exp_avg"] = Tensor(b"changed")
        with self.assertRaisesRegex(ValueError, "MOMENTS_EXACT"):
            w.verify_checkpoint(self.optimizer.state_dict(), slots, moments, adapter, self.torch)
        self.rows.append(("alias", self.a))
        with self.assertRaisesRegex(ValueError, "UNALIASED"):
            w.layout(self.optimizer, self.model, self.optimizer.state_dict())

    def test_exact_eight_rank_denominator_and_new_namespace(self):
        slots = w.layout(self.optimizer, self.model, self.optimizer.state_dict())
        moments = w.capture_final(self.optimizer, self.model, slots, self.torch)
        request = "e"*32
        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp).resolve() / ("training-minicpm-off-order2-" + request[:12])
            for rank in range(8):
                path = run / "continuous/train/minicpm-usgs-witness" / f"rank-{rank:02d}"
                path.mkdir(parents=True)
                w.durable(path / w.BEGIN, dict(schema=w.SCHEMA, request=request, rank=rank, step=0, groups=slots))
                w.durable(path / w.FINAL, dict(schema=w.SCHEMA, request=request, rank=rank, step=2,
                                              groups_SHA256=w.pin(slots), moments=moments))
            pin = {"files": {"optimizer.pt": {"bytes": 3, "SHA256": "a"*64}}}
            summary, _, _ = w.read_rank_proof(run, request, pin)
            self.assertEqual(len(summary["ranks"]), 8)
            path = run / "continuous/train/minicpm-usgs-witness/rank-07" / w.FINAL
            bad = json.loads(path.read_bytes())
            bad["moments"][0]["step"] = 1
            path.write_bytes(w.wire(bad))
            with self.assertRaisesRegex(ValueError, "EIGHT_RANK_LAYOUT_AND_MOMENT_AGREEMENT"):
                w.read_rank_proof(run, request, pin)
            with self.assertRaisesRegex(ValueError, "FRESH_ONLY_NAMESPACE"):
                w.read_rank_proof(run.with_name("training-minicpm-off-native2-c6dab1cb2089"), request, pin)

    def test_render_closes_stage_and_reload_sources(self):
        output = bundle.render()
        self.assertIn(b'"ordered_optimizer.py"', output["stage.py"])
        self.assertEqual(output["render_worker.py"].count(b"'ordered_optimizer.py'"), 2)
        self.assertIn(b"read_rank_proof", output["render_worker.py"])
        self.assertIn(b"verify_checkpoint", output["reload_cp2.py"])


if __name__ == "__main__":
    unittest.main()
