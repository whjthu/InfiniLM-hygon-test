import ast
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import unittest

from eos_contract import CAP, NativeStopTrace, summarize
from run_once import derive, IMAGE, NATIVE, pair_bindings


FROZEN = Path(__file__).resolve().parent.with_name("training-llava-clevr-original5000-val16-native-v4")


class Scalar:
    def __init__(self, value):
        self.value = value

    def detach(self):
        return self

    def clone(self):
        return Scalar(self.value)


class Tensor:
    device = "test"
    dtype = "bool"

    def __init__(self, width, value):
        self.shape = (1, width) if width else (1,)
        self.scalar = Scalar(value)

    def __getitem__(self, index):
        if index not in (0, (0, -1)):
            raise AssertionError(index)
        return self.scalar


class Eos:
    eos_token_id = [9]


class Limit:
    max_length = 227 + CAP


class Criteria(list):
    def __init__(self, iterable):
        super().__init__(iterable)
        self.calls = []

    def __call__(self, ids, scores, **kwargs):
        result = Tensor(None, ids[0, -1].value == 9)
        self.calls.append((ids, scores, kwargs, result))
        return result


class TestRuntimeTrace(unittest.TestCase):
    def test_exact_frozen_native_source_is_used_with_one_exposed_slot(self):
        from hashlib import sha256

        for name, expected in NATIVE.items():
            self.assertEqual(sha256((FROZEN / name).read_bytes()).hexdigest(), expected)
        original = (FROZEN / "native.py").read_bytes()
        patch = derive(original)
        original_defs = {node.name: ast.dump(node) for node in ast.parse(original).body if isinstance(node, ast.FunctionDef)}
        changed_defs = {node.name: ast.dump(node) for node in ast.parse(patch).body if isinstance(node, ast.FunctionDef)}
        self.assertEqual([name for name, node in original_defs.items() if node != changed_defs[name]], ["native"])
        self.assertIn("need(input_pairs.get(current", patch)
        self.assertIn("get_peft_model_state_dict(engine.model, adapter_name=ADAPTER)", patch)
        self.assertIn("with install(model, native_class, torch, dynamic_cache, generation_mixin)", patch)
        self.assertNotIn("choice.message.content", changed_defs["native"])
        self.assertNotIn("requests.jsonl", changed_defs["native"])
        self.assertNotIn('args.input / "images"', patch)
        with self.assertRaisesRegex(ValueError, "EXACT_FROZEN_NATIVE_V4"):
            derive(original + b"\n")

    def test_exact_pair_binding_uses_original_prompt_and_exposed_image(self):
        spec = importlib.util.spec_from_file_location("bound_contract_test", FROZEN / "contract.py")
        contract = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(contract)
        row, request_hash, image_hash = pair_bindings(contract)
        self.assertEqual(row, {"slot": 0, "images": [IMAGE["name"]],
                               "messages": [{"role": "user", "content": contract.PROMPT}]})
        self.assertEqual(request_hash, contract.sha(contract.wire(row)))
        self.assertEqual(image_hash, contract.sha(contract.wire(IMAGE)))

    def test_no_eos_cap_distinguishes_selection_from_stop(self):
        ids = [2] * CAP
        state = summarize(ids, [False] * (CAP - 1) + [True], {9}, ids, "length")
        self.assertEqual(state["outcome"], "CAP_WITHOUT_EOS")
        self.assertEqual(state["native_stop_positions"], [CAP])
        self.assertEqual(state["eos_positions"], [])

    def test_ignored_eos_and_continued_after_stop(self):
        ids = [2, 9, 2]
        self.assertEqual(summarize(ids, [False, False, True], {9}, ids, "stop")["outcome"],
                         "EOS_SELECTED_WITHOUT_STOP")
        self.assertEqual(summarize(ids, [False, True, True], {9}, ids, "stop")["outcome"],
                         "CONTINUED_AFTER_NATIVE_STOP")
        self.assertEqual(summarize(ids[:2], [False, True], {9}, ids[:2], "length")["outcome"],
                         "EOS_FINISH_REASON_MISMATCH")

    def test_original_list_called_once_and_unchanged_stop_returned(self):
        torch = SimpleNamespace(bool="bool", stack=lambda values: SimpleNamespace(
            cpu=lambda: SimpleNamespace(tolist=lambda: [s.value for s in values])))
        trace = NativeStopTrace(torch)
        original = Criteria([Eos(), Limit()])
        config = SimpleNamespace(eos_token_id=[9], _eos_token_tensor=[9], do_sample=False,
                                 num_beams=1, max_new_tokens=CAP)
        wrapped = trace.wrap(original, Criteria, Eos, Limit, config)
        self.assertEqual(list(wrapped), list(original))
        first = Tensor(228, 949292)
        first_result = wrapped(first, None, flag="original")
        self.assertIs(first_result, original.calls[0][3])
        self.assertEqual(original.calls[0][2], {"flag": "original"})
        first.scalar.value = 42
        first_result.scalar.value = True
        wrapped(Tensor(229, 9), None)
        self.assertEqual(len(original.calls), 2)
        actual = trace.finish([949292, 9], "stop")
        self.assertEqual(actual["outcome"], "EOS_STOP_CONFIRMED")
        self.assertEqual(actual["eos_positions"], [2])
        self.assertNotIn("949292", json.dumps(actual))
        self.assertEqual(trace.finish([42, 9], "stop")["outcome"], "CONTINUATION_DIFFERS_FROM_NATIVE_STEPS")
        with self.assertRaisesRegex(ValueError, "SEQUENTIAL_NATIVE_STOP_INPUT"):
            wrapped(Tensor(233, 9), None)


if __name__ == "__main__":
    unittest.main()
