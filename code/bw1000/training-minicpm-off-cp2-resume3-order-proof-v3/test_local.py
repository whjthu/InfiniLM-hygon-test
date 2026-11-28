"""Local production-recipe render, resume boundary and repeated-occurrence regressions."""
import importlib.util
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

HERE = Path(__file__).resolve().parent


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


probe = load("probe_minicpm_order", HERE / "probe.py")


class ProbeTests(unittest.TestCase):
    def test_genuine_original_recipe(self):
        previous = HERE.parent / "training-minicpm-off-native-two-updates-v1"
        sys.path.insert(0, str(previous))
        try:
            render = load("render_worker_for_off_cursor", previous / "render_worker.py")
            core = HERE.parent / "training-minicpm-usgs-exposure25-resume20-hip-v1"
            plan = load("original_minicpm_recipe", core / "minicpm_domain_recipe.py")
            trans = HERE.parent / "training-qwen-native-update-contract-v1/deltas/tools/hygon_vlm_recipe.py"
            body = (core / "original-launch.json").read_bytes()
            self.assertEqual(probe.digest(body), probe.ORIGINAL_A100)
            command = render.command_plan(plan, trans, body, str(probe.RUN).replace("\\", "/"),
                                          probe.VIEW_PIN, 35588)["command"]
        finally:
            sys.path.pop(0)
        # Target constants are POSIX. Windows Python's Path is used only for these tests.
        if sys.platform == "win32":
            command = [arg.replace("/", "\\") if arg.startswith("/public/") else arg for arg in command]
        with TemporaryDirectory() as tmp:
            cpu = probe.cpu_args(command, Path(tmp))
        self.assertEqual(cpu[-2:], ["--use_cpu", "true"])
        self.assertEqual(cpu[cpu.index("--model")+1], str(probe.PROCESSOR))
        for key in ("--dataset", "--seed", "--data_seed", "--dataset_shuffle", "--max_steps",
                    "--warmup_steps", "--gradient_accumulation_steps", "--dataloader_num_workers"):
            self.assertEqual(cpu[cpu.index(key)+1], command[command.index(key)+1])
        self.assertNotIn("--external_plugins", cpu)

    def test_actual_cp2_cursor_formula(self):
        state = dict(global_step=2, max_steps=25, epoch=.08)
        args = dict(gradient_accumulation_steps=4, per_device_train_batch_size=1, max_steps=25,
                    warmup_steps=5.0, ignore_data_skip=False)
        self.assertEqual(probe.cursor(state, args, 100), dict(global_step=2, epoch_index=0,
                         microbatches_to_skip=8, full_loader_batches=100, updates_per_epoch=25))
        for change in (dict(ignore_data_skip=True), dict(gradient_accumulation_steps=8), dict(max_steps=2)):
            with self.assertRaisesRegex(ValueError, "EXACT_ORIGINAL_CP2_NATIVE_CURSOR"):
                probe.cursor(state, dict(args, **change), 100)

    def test_repeated_source_hash_is_not_physical_identity(self):
        order = list(reversed(range(800)))
        typed = [str(row % 6) for row in range(800)]
        n = 12
        source = list(range(100))
        retained = [dict(logical=i, physical=order[i], typed_SHA256=typed[order[i]]) for i in source[8:n]]
        observed = probe.verify_slots(source[:8], retained, source[8:n+1], source, order, typed)
        self.assertEqual(len(observed), 12)
        self.assertEqual(observed[0]["typed_SHA256"], observed[6]["typed_SHA256"])
        self.assertNotEqual(observed[0]["physical"], observed[6]["physical"])
        with self.assertRaisesRegex(ValueError, "NATIVE_SKIP_WITHOUT_SKIPPED_ROW_FETCH"):
            probe.verify_slots(source[:8], retained, source[7:n], source, order, typed)
        spoofed = [dict(row) for row in retained]
        spoofed[0]["physical"] -= 6
        with self.assertRaisesRegex(ValueError, "EXACT_FIRST_FOUR_REAL_RESUMED_LOADER_ROWS"):
            probe.verify_slots(source[:8], spoofed, source[8:n], source, order, typed)

    def test_reject_media_embedded_bytes(self):
        value = dict(messages=[{"role": "user", "content": "stub"}, {"role": "assistant", "content": "stub"}],
                     images=[{"path": "/example.jpg", "bytes": None}])
        self.assertEqual(probe.projected(value)["images"], ["/example.jpg"])
        value["images"][0]["bytes"] = b"image"
        with self.assertRaisesRegex(ValueError, "PATH_ONLY_ARROW_MEDIA"):
            probe.projected(value)


class ReloadEnvelopeTest(unittest.TestCase):
    def test_exact_serialized_cp2_training_args(self):
        evidence = json.loads((HERE / "RELOAD_ENVELOPE_SCALARS.json").read_text(encoding="utf-8"))
        fields = evidence["original_CP2"]
        state = {key: value for key, (value, _) in fields["trainer_state.json"].items()}
        args = {key: value for key, (value, _) in fields["args.json"].items()}
        self.assertEqual(probe.cursor(state, args, 100)["microbatches_to_skip"], 8)
        with self.assertRaisesRegex(ValueError, "EXACT_ORIGINAL_CP2_NATIVE_CURSOR"):
            probe.cursor(state, dict(args, warmup_steps=6.0), 100)

    def test_real_shape_and_missing_zero_gres_veto(self):
        evidence = json.loads((HERE / "RELOAD_ENVELOPE_SCALARS.json").read_text(encoding="utf-8"))
        original = dict(evidence["reload_envelope"], result=evidence["nested_fields"])
        probe.verify_original_reload(original)
        with self.assertRaisesRegex(ValueError, "NUMBERED_RELOAD_ENVELOPE"):
            probe.verify_original_reload(dict(original, zero_GRES_verified=False))
        with self.assertRaisesRegex(ValueError, "CP2_RELOAD_BINDING"):
            probe.verify_original_reload(dict(original, result=dict(original["result"], checkpoint_members=13)))


if __name__ == "__main__":
    unittest.main()
