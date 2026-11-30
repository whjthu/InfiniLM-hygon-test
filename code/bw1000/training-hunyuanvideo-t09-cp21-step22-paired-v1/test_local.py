"""Exercise the exact published T09 backend, arm derivation and reject paths."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from render import HERE, render


REPO = HERE.parents[2]
NATIVE = REPO / ("local-only/common-training-hunyuanvideo-dp2-first-flow-replay-v1-verified/"
                 "framework/generation/src/gencuda")
ARCHIVE = REPO / "results/bw1000/2026-12-01/training-hunyuanvideo-6309-cp21-real-muon-pair-and-independent-cpu-read.json"


class TestCP22(unittest.TestCase):
    def test_actual_native_derivation_and_artifact_lineage(self):
        with TemporaryDirectory() as folder:
            out = Path(folder).resolve() / "runtime"
            receipt = render(out)
            self.assertEqual(receipt["members"], 4)
            self.assertFalse(receipt["GPU_GO"])
            sys.path.insert(0, str(out))
            try:
                import guest
                import promotion as p
                import read_cp22 as reader
            finally:
                sys.path.pop(0)
            backend = (NATIVE / "backends/hunyuanvideo_training_walltime.py").read_bytes()
            body = guest.derive(backend)
            compile(body, "derived_step22_body.py", "exec")
            self.assertLess(body.index(b'before_sampling_RNG_SHA256'), body.index(b'noise = torch.randn_like'))
            self.assertLess(body.index(b'after_sampling_RNG_SHA256'), body.index(b'prediction = transformer'))
            self.assertEqual(body.count(b'_promotion.next_step22('), 1)
            self.assertNotIn(b'for global_step in range', body)
            with self.assertRaisesRegex(ValueError, "EXACT_ORIGINAL_T09_BACKEND"):
                guest.derive(backend + b" ")
            raw = ARCHIVE.read_bytes()
            self.assertEqual(sha256(raw).hexdigest(), "8dca7449f3a3626caad9eb0c5ec9664902ea660f8885a054c74a354ed4a20769")
            prior = json.loads(raw)
            self.assertEqual(p.PRIOR_TERMINAL_PIN, prior["result_refs"]["independent_terminal_SHA256"])
            self.assertEqual(p.PRIOR_CPU_PIN, prior["CP21_cpu_reader"]["readback_stdout_SHA256"])
            for arm, pin in p.ARM_PINS.items():
                actual = prior["CP21_cpu_reader"]["readback"]["arms"][arm]
                self.assertEqual(pin, (actual["checkpoint_bytes"], actual["checkpoint_SHA256"]))
            class Hashing:
                @staticmethod
                def json_sha256(value):
                    return sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()
            base = {"identity": {"dependencies": "a" * 64}}
            inputs = [p.input_contract(Hashing, base, {"request": p.PRIOR_REQUEST}, arm) for arm in p.ARM_PINS]
            self.assertNotEqual(*inputs)
            result = [p.output_contract(Hashing, base, contract, {"request": "1" * 32}, arm)
                      for arm, contract in zip(p.ARM_PINS, inputs)]
            self.assertNotEqual(*result)
            same = dict(coordinate=p.NEXT, cache_SHA256=p.CACHE_SHA, applied_lr=[p.LR],
                        ending_adapter_SHA256="q", model_operands_SHA256="m", timestep_SHA256="t",
                        noise_SHA256="n", before_sampling_RNG_SHA256="before",
                        after_sampling_RNG_SHA256="after", ending_RNG_SHA256="ending")
            a = dict(same, starting_adapter_SHA256="a")
            b = dict(same, starting_adapter_SHA256="b")
            self.assertFalse(p.join(dict(native_rate=a, half_rate=b)))
            b["ending_adapter_SHA256"] = "another"
            self.assertTrue(p.join(dict(native_rate=a, half_rate=b)))
            b["noise_SHA256"] = "different"
            with self.assertRaisesRegex(ValueError, "SAME_STEP22"):
                p.join(dict(native_rate=a, half_rate=b))
            trace = dict(b, arm="half_rate", journal=out, prior_arm=a)
            with self.assertRaisesRegex(ValueError, "EXACT_STEP22_INPUTS_BEFORE_SECOND_UPDATE"):
                p.next_step22(None, trace, None)
            self.assertFalse((out / "optimizer-intent.json").exists())
            label = "training-hunyuanvideo-t09-cp22-pair-111111111111"
            row = ["1103606.7000", label + "-gpu", "COMPLETED", "0:0", "1",
                   p.NODE, "cpu=8,gres/dcu=1,mem=125G,node=1", "2026-12-01T00:00:00", "2026-12-01T00:00:01"]
            reader.exact_role(row, label, "gpu")
            row[6] += ",gres/dcu=1"
            with self.assertRaisesRegex(ValueError, "EXACT_NEW_INDEPENDENT"):
                reader.exact_role(row, label, "gpu")
            help_result = subprocess.run([sys.executable, "-B", str(out / "read_cp22.py"), "--help"],
                                         capture_output=True, check=True)
            self.assertIn(b"--original-cpu-stdout", help_result.stdout)


if __name__ == "__main__":
    unittest.main()
