"""Portable tests of causal optimizer-group comparisons and exact source packaging."""
import importlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, main
import sys

import bundle
import mapping


class FakeTensor:
    """The small shape fixture does not represent PyTorch execution."""
    def __init__(self, shape, scalar=None):
        self.shape = shape
        self.scalar = scalar
        self.device = SimpleNamespace(type="cpu")
        self.requires_grad = True

    def item(self):
        return self.scalar

    def numel(self):
        result = 1
        for extent in self.shape:
            result *= extent
        return result


class Checks(TestCase):
    def case(self):
        a = FakeTensor((2, 3))
        b = FakeTensor((2, 3))
        groups = [{"params": [1, 2], "weight_decay": .1}, {"params": [], "weight_decay": 0.0}]
        state = {idx: {"step": FakeTensor((), 2), "exp_avg": FakeTensor((2, 3)),
                       "exp_avg_sq": FakeTensor((2, 3))} for idx in (1, 2)}
        saved, shapes = mapping.saved_groups({"state": state, "param_groups": groups},
                                            SimpleNamespace(Tensor=FakeTensor))
        live = [{"params": [a, b], "weight_decay": .1}, {"params": [], "weight_decay": 0.0}]
        named = [("z", a), ("a", b)]
        return saved, shapes, live, named

    def test_empty_second_group_and_sorted_name_diff_remain_separate(self):
        saved, shapes, live, named = self.case()
        actual = mapping.project(saved, shapes, live, named, ["a", "z"])
        self.assertEqual(actual["saved_parameter_counts"], [2, 0])
        self.assertEqual(actual["native_parameter_counts"], [2, 0])
        self.assertIsNone(actual["first_diff_group_size"])
        self.assertEqual(actual["first_diff_optimizer_vs_sorted_names"], 0)
        self.assertIsNone(actual["first_diff_optimizer_vs_model_traversal"])
        self.assertEqual(actual["shared_shape_saved_slot_count"], 2)
        self.assertFalse(actual["serialized_names_confirmed"])
        self.assertIsNotNone(actual["shape_compatible_current_position_mapping_SHA256"])
        self.assertIsNone(actual["saved_named_group_SHA256"])

    def test_explicit_names_and_first_diff_are_proven_separately(self):
        saved, shapes, live, named = self.case()
        saved[0]["param_names"] = ["z", "a"]
        saved[1]["param_names"] = []
        self.assertTrue(mapping.project(saved, shapes, live, named, ["a", "z"])["serialized_names_confirmed"])
        saved[0]["param_names"] = ["a", "z"]
        actual = mapping.project(saved, shapes, live, named, ["a", "z"])
        self.assertEqual(actual["first_diff_saved_names_by_group"], [0, None])
        self.assertFalse(actual["serialized_names_confirmed"])
        live[0]["params"] = [named[0][1], named[0][1]]
        with self.assertRaisesRegex(ValueError, "OBJECT_BIJECTION"):
            mapping.project(saved, shapes, live, named, ["a", "z"])

    def test_bad_state_counter_or_shape_fails(self):
        values = {"state": {3: {"step": 1.0, "exp_avg": FakeTensor((2, 3)), "exp_avg_sq": FakeTensor((2, 3))}},
                  "param_groups": [{"params": [3]}]}
        with self.assertRaisesRegex(ValueError, "COUNTER_IS_TWO"):
            mapping.saved_groups(values, SimpleNamespace(Tensor=FakeTensor))
        values["state"][3]["step"] = 2.0
        values["state"][3]["exp_avg_sq"] = FakeTensor((6,))
        with self.assertRaisesRegex(ValueError, "MOMENT_SHAPES"):
            mapping.saved_groups(values, SimpleNamespace(Tensor=FakeTensor))

    def test_actual_pack_and_header_without_payload_materialization(self):
        with TemporaryDirectory() as name:
            for member, raw in bundle.sources().items():
                (Path(name) / member).write_bytes(raw)
            sys.path.insert(0, name)
            try:
                module = importlib.import_module("probe")
                header = {"sample.lora_A.weight": {"dtype": "F32", "shape": [2, 3], "data_offsets": [0, 24]}}
                raw = json.dumps(header).encode()
                image = len(raw).to_bytes(8, "little") + raw + b"\x00"*24
                self.assertEqual(module.adapter_shapes(image), {"sample.lora_A.weight": (2, 3)})
                for source in bundle.sources().values():
                    compile(source, "<emitted member>", "exec")
            finally:
                sys.path.remove(name)
                for member in ("probe", "order", "providers"):
                    sys.modules.pop(member, None)


if __name__ == "__main__":
    main()
