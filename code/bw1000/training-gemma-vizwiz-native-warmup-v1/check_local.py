import ast
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import textwrap
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import render
import warmup


class ExactWarmup(unittest.TestCase):
    def klass(self):
        receipt = render.REPO / "local-only/vizwiz-6150-read-exact-warmup-provider-971eb7d3637b4cbbb11db29fa918baf2.json"
        raw = json.loads(render.exact(receipt, render.SOURCE_READ_SHA))
        args = raw["response"]["exact_native_source"]["training_args.py"][0]["source"]
        ns = {"math": math}
        exec(compile(textwrap.dedent("\n".join(args)), "actual_get_warmup_steps", "exec"), ns)
        return type("ExactDisclosedTrainingArgs", (), {"get_warmup_steps": ns["get_warmup_steps"]})

    def test_exact_disclosed_native_ratio_and_explicit_integer_rejection(self):
        actual = self.klass()
        args = actual()
        args.max_steps, args.warmup_ratio, args.warmup_steps = 25, .03, .03
        flags = ["--warmup_ratio", "0.03"]
        observed = []
        def resolved(*fields):
            observed.append(fields)
        result = warmup.migrated_ratio(args, flags, actual, resolved)
        self.assertEqual(result["effective_warmup_steps"], 1)
        self.assertEqual(observed, [(actual.get_warmup_steps, warmup.ARGS_PATH, warmup.ARGS_SHA, 141713, 141713)])
        for flag in ("--warmup_steps", "--warmup-steps=1"):
            with self.assertRaisesRegex(ValueError, "NO_EXPLICIT_STEP_OVERRIDE"):
                warmup.migrated_ratio(args, flags+[flag, "1"], actual, resolved)
        args.warmup_steps = 1
        with self.assertRaisesRegex(ValueError, "EXACT_ORIGINAL_VIZWIZ_MIGRATED_FLOAT_RATIO"):
            warmup.migrated_ratio(args, flags, actual, resolved)
        args.warmup_steps = .03
        args.get_warmup_steps = lambda _: 1
        with self.assertRaisesRegex(ValueError, "EXACT_LIVE_TRANSFORMERS"):
            warmup.migrated_ratio(args, flags, actual, resolved)

    def test_observer_only_erases_legacy_boolean_and_binds_new_native_method(self):
        def guard(raw):
            nodes = ast.parse(raw)
            return next(ast.unparse(node) for node in ast.walk(nodes) if isinstance(node, ast.Call)
                        and isinstance(node.func, ast.Name) and node.func.id == "need" and len(node.args) == 2
                        and getattr(node.args[1], "value", None) == "EXACT_LIVE_VIZWIZ_SWIFT_8X1_GA4_NOMINAL25")
        old = guard(render.exact(render.BASE, render.BASE_SHA))
        successor = render.overlay()
        self.assertEqual(old.replace(" and (not args.warmup_steps)", "").replace(" and not args.warmup_steps", ""),
                         guard(successor))
        self.assertIn(b'migrated_ratio(args, sys.argv[1:], TrainingArguments)', successor)

    def test_real_render_and_probe_help_plus_honest_local_provider_boundary(self):
        files = render.cpu()
        self.assertEqual(len(files), 7)
        with tempfile.TemporaryDirectory() as work:
            target = Path(work) / "fresh"
            render.write(target, files)
            proc = subprocess.run([sys.executable, "-B", str(target/"probe.py"), "--help"],
                                  capture_output=True, text=True, check=True)
            self.assertIn("--manifest-sha", proc.stdout)
        source = files["probe.py"].decode()
        environment = {}
        for item in ast.parse(source).body:
            if getattr(item, "targets", None) and any(getattr(t, "id", None) == "EXPECTED_LR" for t in item.targets):
                environment["rates"] = ast.literal_eval(item.value)
        self.assertEqual(environment["rates"], (0.0, .0001, .0001*.5*(1+math.cos(math.pi/24))))
        self.assertNotIn("optimizer.step()", source)
        self.assertNotIn("opt.step()", source)


if __name__ == "__main__":
    unittest.main()
