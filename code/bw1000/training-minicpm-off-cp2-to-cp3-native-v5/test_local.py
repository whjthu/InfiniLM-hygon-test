"""Offline tests for frozen renderer, native argv and 32-slot scope."""
import importlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase, main, mock

import bundle

REQUEST = "d253417dc2b84bc0990c0a7be4245a3e"


class Checks(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.sources = bundle.contents()
        for file, raw in self.sources.items():
            (self.root / file).write_bytes(raw)
            self.addCleanup(sys.modules.pop, file.removesuffix(".py"), None)
        sys.path.insert(0, str(self.root))
        self.addCleanup(sys.path.remove, str(self.root))
        self.stage = importlib.import_module("stage")
        self.ct = self.stage.contract
        self.scope = dict(request=REQUEST, label=self.ct.LABEL + REQUEST[:12], parent="1103606",
                          node="f13r1n19", port=48763, publication="1"*40, source_manifest_SHA256="2"*64,
                          stage_GO=True, GPU_GO=False, training_GO=False)

    def command(self):
        ct = self.ct
        args = {"--output_dir": str(ct.WORK / "continuous/train"),
                "--external_plugins": str(ct.WORK / "src/off_callback.py"),
                "--callbacks": "minicpm_off_two_updates", "--max_steps": "25", "--warmup_steps": "5",
                "--dataset": str(ct.order.VIEW), "--dataloader_num_workers": "4", "--attn_impl": "sdpa",
                "--per_device_train_batch_size": "1", "--gradient_accumulation_steps": "4"}
        argv = [str(ct.WORK / "framework/vlm/runtime/swift_entry.py"), "sft"]
        argv.extend([item for pair in args.items() for item in pair])
        return argv

    def test_exact_actual_owner_and_worker_render(self):
        worker, owner = self.stage.render(self.scope, "5"*64, self.sources["base-worker.py"],
                                           self.sources["base-owner.py"])
        self.assertIn(b"planned_total_optimizer_updates=1,planned_native_forwards=32", worker)
        self.assertIn(b"checkpoint_inventory(RUN,arm,3,budget)", worker)
        self.assertIn(b"audit_run", worker)
        self.assertIn(b"CP3_ACTUAL_NUMERIC_GPU_CGROUP", worker)
        self.assertIn(self.ct.order.RUN.as_posix().encode(), owner)
        self.assertIn(b"planned_native_forwards=32, planned_updates=1", owner)
        self.assertIn(b"self", self.sources["cp3_callback.py"])
        self.assertIn(b"control.should_training_stop = True", self.sources["cp3_callback.py"])
        self.assertIn(b"(RUN/'native-scratch/tmp', '/tmp', 'rw')", owner)
        self.assertIn(b"(RUN/'native-scratch/var-tmp', '/var/tmp', 'rw')", owner)
        self.assertIn(b"TMPDIR=/tmp TMP=/tmp TEMP=/tmp", owner)
        self.assertIn(b"HF_DATASETS_CACHE=/tmp/cp3-cache/datasets", owner)
        self.assertIn(b"HF_HOME=/tmp/cp3-cache/hf", owner)
        self.assertIn(b"HF_DATASETS_OFFLINE=1", owner)
        self.assertNotIn(b"scancel", owner)
        compile(worker, "worker.py", "exec")
        compile(owner, "owner.py", "exec")

    def test_old_recipe_and_no_new_sampler(self):
        ct = self.ct
        env = {"environment_overrides": {"NPROC_PER_NODE": "8", "CUDA_VISIBLE_DEVICES": "0,1,2,3,4,5,6,7",
                                         "MASTER_PORT": "29929", "BASELINE": "preserved"}}
        old = self.command()
        plan = ct.command_plan(old, self.root, 48763, env)
        actual = plan["command"]
        self.assertEqual(actual[actual.index("--resume_from_checkpoint")+1], str(ct.order.CP2))
        self.assertEqual(actual[actual.index("--max_steps")+1], "25")
        self.assertEqual(actual[actual.index("--dataloader_num_workers")+1], "4")
        self.assertEqual(plan["environment_overrides"]["BASELINE"], "preserved")
        old[old.index("--warmup_steps")+1] = "0"
        with self.assertRaisesRegex(ValueError, "UNCHANGED_RECIPE"):
            ct.command_plan(old, self.root, 48763, env)
        with self.assertRaisesRegex(ValueError, "POSITIVE_LR"):
            ct.positive_rates([0.0], [0.0])
        with self.assertRaisesRegex(ValueError, "POSITIVE_LR"):
            ct.positive_rates([1e-5], [2e-5])

    def test_native_prefix_cannot_borrow_or_repeat_physical_occurrence(self):
        ranks, rows = [], []
        for rank in range(8):
            slots = []
            for i in range(12):
                physical = rank*12 + i
                source = physical % 6 + 1
                pin = format(source, "x")*64
                slots.append(dict(source_ordinal=source, physical=physical, logical=799-physical, typed_SHA256="f"*64))
                present = dict(input_length=260+source, shifted_supervised=4+source, effective_positions_SHA256=pin)
                if i < 8:
                    rows.append(dict(rank=rank, micro=i+1, physical=physical, source_ordinal=source, state="observed",
                        encode=present, collate=present, trainer=dict(present, logits_to_keep_effective=False,
                        original_coordinate_positions_SHA256=pin, original_positions_preserved=True,
                        causal_targets_preserved=True), historic_GPU=dict(length=260+source, shifted_supervised=4+source,
                        effective_positions_SHA256=None)))
            ranks.append(dict(rank=rank, slots=slots))
        plan = self.ct.assemble(ranks, rows)
        self.assertEqual([len(rank) for rank in plan], [4]*8)
        ranks[7]["slots"][11] = ranks[0]["slots"][0]
        with self.assertRaisesRegex(ValueError, "PHYSICAL_OCCURRENCE"):
            self.ct.assemble(ranks, rows)

    def test_only_source_stage_fails_before_material_reads_on_GPU_authority(self):
        bad = self.root / "scope.json"
        bad.write_text(json.dumps(dict(self.scope, GPU_GO=True)), encoding="utf-8")
        with mock.patch.object(self.stage, "pack") as package:
            with self.assertRaisesRegex(ValueError, "SOURCE_STAGE_ONLY"):
                self.stage.stage(bad, "1"*40, "2"*64)
            package.assert_not_called()


if __name__ == "__main__":
    main()
