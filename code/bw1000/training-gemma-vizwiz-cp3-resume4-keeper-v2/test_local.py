"""Exercise CP4 scope derivation and exact two-level MRO selection."""
from hashlib import sha256
import inspect
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType
import unittest
from unittest.mock import patch

import derive_binding
from render import HERE, RNG_EXPECTED, derive, render


BASE = HERE.parents[2] / "local-only/vizwiz-cp3-resume4-keeper-v1-rendered"


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def rng_functions(verify):
    scope = dict(Path=Path, inspect=inspect, warmup_need=need, bound_source=verify,
                 TRAINER_PATH=Path("/minicpm-transformers/transformers/trainer.py"),
                 TRAINER_SHA=RNG_EXPECTED["delegate"]["SHA256"])
    exec(compile((HERE / "rng_chain.inc.py").read_bytes(), "rng_chain.inc.py", "exec"), scope)
    return scope


def types_for_test():
    modules = {}
    for name in ("swift", "swift.trainers", "swift.trainers.mixin", "swift.trainers.seq2seq_trainer",
                 "transformers", "transformers.trainer"):
        modules[name] = ModuleType(name)
    mixin = modules["swift.trainers.mixin"]
    exec("\n" * 275 + "class SwiftMixin:\n    def _load_rng_state(self, checkpoint):\n"
         "        self.calls += 1\n        return super()._load_rng_state(\n            checkpoint)\n", mixin.__dict__)
    trainer = modules["transformers.trainer"]
    exec("\n" * 3540 + "class Trainer:\n    def _load_rng_state(self, checkpoint):\n"
         + "        self.calls += 1\n" * 42 + "        return checkpoint\n", trainer.__dict__)
    seq = modules["swift.trainers.seq2seq_trainer"]
    seq.SwiftMixin, seq.Trainer = mixin.SwiftMixin, trainer.Trainer
    exec("class Seq2SeqTrainer(SwiftMixin, Trainer):\n    pass\n", seq.__dict__)
    modules["swift.trainers"].Seq2SeqTrainer = seq.Seq2SeqTrainer
    return modules, seq.Seq2SeqTrainer, mixin.SwiftMixin, trainer.Trainer


class CP4(unittest.TestCase):
    def test_authentic_renderer_and_zero_card_gate_wiring(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / "runtime"
            report = render(BASE, out)
            self.assertEqual(report["members"], 28)
            self.assertFalse(report["GPU_GO"])
            self.assertEqual(report["manifest_SHA256"], sha256((out / "SOURCE_FILES.json").read_bytes()).hexdigest())
            package = derive(BASE)
            self.assertIn(b'qualify_rng_chain()', package["compute/worker.py"])
            self.assertIn(b'gpu', package["keeper.py"])
            self.assertIn(b'EXACT_INDEPENDENT_RNG_CHAIN_CERTIFICATE', package["read_cp4.py"])
            self.assertEqual(package["base/controller.py"], (BASE / "base/controller.py").read_bytes())
            self.assertEqual(package["overlay/vizwiz_cp4_resume_runtime.py"],
                             (BASE / "overlay/vizwiz_cp4_resume_runtime.py").read_bytes())

    def test_exact_binding_derivation_with_fixture_parent(self):
        base = dict(request=derive_binding.CP4_FAILED_REQUEST, original_request="a" * 32,
                    schema="vizwiz-native-cp3-resume4-inputs-v1", nominal_steps=25, training_READY=False,
                    planned_actual_updates=1, skipped_per_rank=12, new_per_rank=4,
                    files={str(i): True for i in range(17)}, first16_by_rank=[list(range(16))] * 8,
                    expected_rank_state=[{}] * 8, logical_to_physical=list(range(800)))
        raw = derive_binding.wire(base)
        digest = sha256(raw).hexdigest()
        with patch.object(derive_binding, "CP4_PARENT_BINDING_SHA", digest):
            self.assertEqual(json.loads(derive_binding.derive(raw, "b" * 32)),
                             dict(base, request="b" * 32, parent_binding_SHA256=digest))
            with self.assertRaisesRegex(ValueError, "EXACT_SUCCESSOR_REQUEST"):
                derive_binding.derive(raw, base["request"])
            with self.assertRaisesRegex(ValueError, "EXACT_ORIGINAL_FROZEN_CP4_INPUT_BYTES"):
                derive_binding.derive(raw + b" ", "b" * 32)

    def test_instance_override_intermediate_override_and_provider_change(self):
        modules, seq, mixin, trainer = types_for_test()
        owner = object.__new__(seq)
        owner.calls = 0

        def source_extent(value):
            lines = 4 if value.__qualname__.startswith("SwiftMixin.") else 44
            return ["fixture\n"] * lines, value.__code__.co_firstlineno
        gate = rng_functions(lambda *_args: None)
        with patch.dict(sys.modules, modules), patch.object(inspect, "getsourcelines", side_effect=source_extent):
            bound, cert = gate["qualify_rng_chain"](owner)
            self.assertIs(bound.__self__, owner)
            self.assertEqual(cert, RNG_EXPECTED)
            self.assertEqual(owner.calls, 0)
            owner._load_rng_state = lambda _: None
            with self.assertRaisesRegex(ValueError, "EXACT_NO_INITIAL_INSTANCE_RNG_OVERRIDE"):
                gate["qualify_rng_chain"](owner)
            gate["qualify_rng_chain"](owner, expected_hook=owner._load_rng_state)
            del owner._load_rng_state

            class Intermediate(trainer):
                def _load_rng_state(self, checkpoint):
                    return checkpoint

            class Unexpected(mixin, Intermediate):
                pass

            with self.assertRaisesRegex(ValueError, "EXACT_SWIFT_RNG_SUPER_RESOLUTION"):
                gate["select_rng_chain"](Unexpected, Unexpected, mixin, trainer)

            def reject_changed_provider(value, path, digest, limit, extent=None):
                if value is trainer._load_rng_state:
                    need(path == Path("/minicpm-transformers/transformers/trainer.py")
                         and digest == RNG_EXPECTED["delegate"]["SHA256"] and extent == 217203,
                         "EXPECTED_STRICT_HF_PROVIDER_PIN")
                    raise ValueError("EXACT_READONLY_TRANSFORMERS_CALLABLE_BYTES")

            with self.assertRaisesRegex(ValueError, "EXACT_READONLY_TRANSFORMERS_CALLABLE_BYTES"):
                rng_functions(reject_changed_provider)["qualify_rng_chain"](owner)
            self.assertEqual(bound("checkpoint"), "checkpoint")
            self.assertEqual(owner.calls, 43)


if __name__ == "__main__":
    unittest.main()
