"""Check ordered boundary evidence and finite tensor hashing on CPU."""

from hashlib import sha256
from importlib.util import find_spec
import struct
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import patch
import unittest

from qwen235b_layer_moe_boundary_trace import (
    BOUNDARIES, BoundaryTrace, compare_boundaries, fingerprint_tensor, raw_sha, trace_moe,
    verify_combine_edge,
)


def synthetic_fingerprint(contribution):
    body = struct.pack("<" + "i" * len(contribution), *contribution)
    digest = raw_sha(body)
    return {"dtype": "int32", "shape": [len(contribution)], "bytes": len(body),
            "raw_sha256": digest, "numeric_sha256": digest}


def fixture(changed=None):
    trace = BoundaryTrace(synthetic_fingerprint)
    for stage in BOUNDARIES:
        trace.record(stage, [1, 5, -3] if stage == changed else [1, -3, 5])
    return trace.completed()


class Integration(unittest.TestCase):
    def test_reorder_changes_sha_for_same_contributors(self):
        actual = synthetic_fingerprint([1, -3, 5])
        self.assertEqual(actual["raw_sha256"], sha256(struct.pack("<3i", 1, -3, 5)).hexdigest())
        self.assertNotEqual(actual, synthetic_fingerprint([1, 5, -3]))

    def test_all_earliest_boundary_outcomes(self):
        for candidate in BOUNDARIES:
            with self.subTest(candidate=candidate):
                result = compare_boundaries(fixture(), fixture(candidate))
                self.assertEqual(result["first_numeric_difference"], candidate)
                self.assertEqual(result["isolates_unpermute"], candidate == "unpermute_output")
        self.assertIsNone(compare_boundaries(fixture(), fixture())["first_numeric_difference"])

    def test_reject_out_of_order_duplicate_and_missing(self):
        trace = BoundaryTrace(synthetic_fingerprint)
        with self.assertRaisesRegex(ValueError, "out-of-order"):
            trace.record(BOUNDARIES[1], [6])
        trace.record(BOUNDARIES[0], [1])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            trace.record(BOUNDARIES[0], [6])
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            trace.completed()

    def test_reject_nonidentical_combine_edge(self):
        h = synthetic_fingerprint([1, 3])
        events = {"reverse_all_to_all": h, "unpermute_input": {"permuted_tokens": h}}
        verify_combine_edge(events)
        events["unpermute_input"]["permuted_tokens"] = synthetic_fingerprint([3, 1])
        with self.assertRaisesRegex(ValueError, "Reverse all-to-all"):
            verify_combine_edge(events)


@unittest.skipUnless(find_spec("torch"), "target DTK CPU Torch required")
class TorchCpu(unittest.TestCase):
    def test_hash_signed_zero_and_reject_nan(self):
        import torch

        a = fingerprint_tensor(torch.tensor([0.0, 1.0], dtype=torch.bfloat16))
        b = fingerprint_tensor(torch.tensor([-0.0, 1.0], dtype=torch.bfloat16))
        self.assertNotEqual(a["raw_sha256"], b["raw_sha256"])
        self.assertEqual(a["numeric_sha256"], b["numeric_sha256"])
        with self.assertRaisesRegex(ValueError, "non-finite"):
            fingerprint_tensor(torch.tensor([float("nan")]))
        self.assertEqual(fingerprint_tensor(torch.tensor(7).reshape(()))["shape"], [])

    def test_real_cpu_hooks_preserve_exact_graph_and_return_values(self):
        import torch
        from torch import nn

        class Expert(nn.Module):
            def forward(self, hidden, batch_counts, probs):
                return hidden * probs, None

        class Dispatcher:
            def token_combine(self, hidden):
                return hidden.flip(0)

        def unpermute(permuted_tokens, sorted_indices, restore_shape):
            return torch.zeros(restore_shape, dtype=permuted_tokens.dtype).index_add(0, sorted_indices, permuted_tokens)

        Dispatcher.__module__ = "cpu_fixture_dispatcher"
        module = ModuleType(Dispatcher.__module__)
        module.unpermute = unpermute
        dispatcher = Dispatcher()
        experts = Expert()
        layer = SimpleNamespace(mlp=SimpleNamespace(experts=experts, token_dispatcher=dispatcher))
        x = torch.tensor([[1.0], [2.0]], dtype=torch.bfloat16, requires_grad=True)
        y = torch.tensor([[2.0], [3.0]], dtype=x.dtype)
        count = torch.tensor([2])

        def forward():
            t, _ = experts(x, count, y)
            a = dispatcher.token_combine(t)
            return module.unpermute(a, torch.tensor([0, 0]), (1, 1))

        with patch.dict(sys.modules, {module.__name__: module}):
            base = forward()
            trace = BoundaryTrace()
            with trace_moe(layer, trace):
                actual = forward()
        self.assertTrue(torch.equal(actual, base))
        self.assertIs(module.unpermute, unpermute)
        self.assertNotIn("token_combine", vars(dispatcher))
        final = trace.completed()
        self.assertEqual(tuple(final), BOUNDARIES)
        verify_combine_edge(final)
        actual.sum().backward()
        self.assertTrue(torch.equal(x.grad, y))


if __name__ == "__main__":
    unittest.main(verbosity=2)
