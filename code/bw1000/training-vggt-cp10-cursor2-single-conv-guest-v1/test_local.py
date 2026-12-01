"""Exercise the actual source cut and the one-use convolution witness."""
import ast
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import guest
from provider import mount_rows


ROOT = Path(__file__).resolve().parents[3]
NATIVE = ROOT / "local-only/training-vggt-domain-eight-pairs25-v1/delta/backends/vggt_training.py"


class Probe(unittest.TestCase):
    def test_exact_6379_source_rederivation_and_no_adamw(self):
        source = NATIVE.read_bytes()
        result = guest.instrument(source)
        compile(result, "<vggt-single-conv>", "exec")
        body, = (node for node in ast.parse(result).body if isinstance(node, ast.FunctionDef)
                 and node.name == "run_vggt_training")
        text = ast.get_source_segment(result.decode(), body)
        self.assertIn('predictions = model(batch["images"])', text)
        self.assertIn("with autocast_bf16():", text)
        self.assertIn("batches[(global_optimizer_step - 1) % len(batches)]", text)
        for missing in ("optimizer.step", "optimizer.zero_grad", "loss.backward", "training_started ="):
            self.assertNotIn(missing, text)
        with self.assertRaisesRegex(ValueError, "EXACT_6379_VGGT_BACKEND"):
            guest.instrument(source + b"\n")

    def test_durable_intent_exact_object_then_sync_and_exit(self):
        events = []
        inp, weight = object(), object()
        torch = SimpleNamespace(
            is_autocast_enabled=lambda _: True, get_autocast_dtype=lambda _: "torch.bfloat16",
            is_grad_enabled=lambda: True, cuda=SimpleNamespace(synchronize=lambda: events.append("sync")))
        worker = SimpleNamespace(write=lambda path, result: events.append(("saved", path.name, result["batch_cursor"])))
        probe = guest.Probe(worker, torch, None, Path("."), dict(request="a", step="b", pci="c", boot="d"), {})
        probe.batch_sha, probe.conv_source = "e", {"provider": 1}
        module = SimpleNamespace(weight=weight, bias=None, kernel_size=(14, 14), stride=(14, 14),
                                 padding=(0, 0), dilation=(1, 1), groups=1, padding_mode="zeros")
        def original(value):
            self.assertIs(value, inp)
            self.assertIs(module.weight, weight)
            events.append("conv")
            return "result"

        wrapped = probe.wrap(module, "test.proj", None, None, original)
        with patch.object(guest, "module_forward_is_direct", return_value=True), \
             patch.object(guest, "tensor", return_value={"shape": [1]}), \
             patch.object(guest.provider, "capture", return_value={}), \
             patch.object(Path, "read_text", return_value="0 (test) R " + " ".join(["0"] * 19)):
            with self.assertRaises(guest.StoppedAfterConvolution):
                wrapped(inp)
            with self.assertRaisesRegex(ValueError, "EXACT_ONE_ACTUAL_PATCH_CONV_OPERAND_CALL"):
                wrapped(inp)
        self.assertTrue(probe.returned)
        self.assertEqual(events, [("saved", "conv-intent.json", 2), "conv", "sync"])

    def test_mount_projection_keeps_flags_and_hides_raw_export(self):
        raw = b"4 3 0:1 /path\\040with\\040space /visible ro,noexec - nfs host:/external ro,some=/private\n"
        row, = mount_rows(raw)
        self.assertEqual(row["mountpoint"], Path("/visible"))
        self.assertEqual(row["options"], ["ro", "noexec"])
        self.assertEqual(row["super_flags"], ["ro"])
        self.assertNotIn("external", str(row))
        self.assertNotIn("private", str(row))


if __name__ == "__main__":
    unittest.main()
