import ast
from types import SimpleNamespace
import unittest

import bundle
from callback_registration import register_default


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


class NativeCallbackFixture:
    def __init__(self, args, trainer):
        trainer.events.append(("construct", args is trainer.args))
        self.trainer = trainer

    def create_optimizer(self):
        self.trainer.events.append(("delegate", self.trainer.optimizer))
        return self.trainer.optimizer


class Tests(unittest.TestCase):
    def test_single_native_default_construction_then_dispatch(self):
        args = SimpleNamespace(optimizer=None, optim_args=None, optim="adamw_torch")
        optimizer = object()
        trainer = SimpleNamespace(args=args, events=[], optimizer=optimizer)
        registry = {"default": NativeCallbackFixture}
        cb = register_default(trainer, args, registry, NativeCallbackFixture, need)
        self.assertIs(trainer.optimizer_callback, cb)
        self.assertIs(trainer.optimizer_callback.create_optimizer(), optimizer)
        self.assertEqual(trainer.events, [("construct", True), ("delegate", optimizer)])
        with self.assertRaisesRegex(ValueError, "EXACT_ORIGINAL_DEFAULT_SWIFT_ADAMW_CALLBACK_SELECTION"):
            register_default(trainer, args, registry, NativeCallbackFixture, need)

    def test_selection_drift_denies_before_construction(self):
        for opts, constructor in (({"optimizer": "lorap"}, NativeCallbackFixture),
                                  ({"optim_args": "betas=..."}, NativeCallbackFixture),
                                  ({"optim": "adamw_fused"}, NativeCallbackFixture),
                                  ({}, object)):
            data = {"optimizer": None, "optim_args": None, "optim": "adamw_torch"}
            args = SimpleNamespace(**(data | opts))
            trainer = SimpleNamespace(args=args, events=[])
            with self.subTest(opts=opts, constructor=constructor), self.assertRaises(ValueError):
                register_default(trainer, args, {"default": constructor}, NativeCallbackFixture, need)
            self.assertEqual(trainer.events, [])

    def test_only_new_callback_statement_in_optimizer(self):
        baseline, _, _ = bundle.frozen()
        current, _ = bundle.sources()
        self.assertEqual(set(current) - set(baseline), {"callback_registration.py"})
        self.assertEqual({n for n in baseline if current[n] != baseline[n]}, {"probe.py"})

        def optimizer(raw):
            return next(node for node in ast.parse(raw).body
                        if isinstance(node, ast.FunctionDef) and node.name == "cpu_optimizer")

        old_fn, new_fn = optimizer(baseline["probe.py"]), optimizer(current["probe.py"])
        i = next(i for i, e in enumerate(new_fn.body) if "callback_registration.install" in ast.unparse(e))
        self.assertEqual(ast.unparse(new_fn.body[i + 1]), "created = trainer.create_optimizer()")
        del new_fn.body[i]
        self.assertEqual(ast.dump(old_fn), ast.dump(new_fn))


if __name__ == "__main__":
    unittest.main()
