"""Regression tests for isolated scheduler, save and reader boundaries."""
import ast
from copy import deepcopy
import json
import math
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import read_cp3
import render


class Checks(unittest.TestCase):
    def test_exact_render_inherits_two_ro_binds_and_native_save(self):
        files = render.package()
        expected = json.loads(files["SOURCE_FILES.json"])
        self.assertEqual(len(expected), 19)
        self.assertEqual(expected, {name: render.pin(body) for name, body in files.items() if name != "SOURCE_FILES.json"})
        callback = files["overlay/" + render.CALLBACK]
        self.assertIn(b"control.should_save = True", callback)
        self.assertIn(b"control.should_training_stop = True", callback)
        self.assertIn(b"or self.saved != [3]", callback)
        self.assertIn(b'"saved_checkpoints": [3]', files["compute/reduce.py"])
        self.assertIn(b'(CALLBACK, "/vizwiz-framework/vlm/runtime/gemma_vizwiz_three_updates.py", "ro")', files["keeper.py"])
        self.assertIn(b'(authority_root(request), str(AUTHORITY_ALIAS), "ro")', files["keeper.py"])
        self.assertIn(b'--chdir=/', files["keeper.py"])

    def test_padding_policy_checks_the_live_swift_template_and_trainer(self):
        tree = ast.parse(render.package()["overlay/" + render.OBSERVER])
        observer = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "Observer")
        init = next(node for node in observer.body if isinstance(node, ast.FunctionDef) and node.name == "__init__")
        gate = next(node for node in ast.walk(init) if isinstance(node, ast.Call)
                    and any(isinstance(arg, ast.Constant) and arg.value == "EXACT_LIVE_VIZWIZ_SWIFT_8X1_GA4_NOMINAL25"
                            for arg in node.args))
        condition = gate.args[0]
        self.assertFalse(any(ast.unparse(node) == "args.padding_free" for node in ast.walk(condition)))
        padding = next(term for term in condition.values if ast.unparse(term).startswith("self.trainer.padding_free"))
        check = compile(ast.Expression(body=padding), "<Swift padding policy>", "eval")
        for trainer, template, allowed in ((False, False, True), (False, True, False), (True, False, False), (0, False, False)):
            live = SimpleNamespace(trainer=SimpleNamespace(padding_free=trainer, template=SimpleNamespace(padding_free=template)))
            self.assertIs(eval(check, {"self": live}), allowed)

    def test_host_preflight_accepts_only_the_two_frozen_compute_changes(self):
        files = render.package()
        old_manifest = json.loads(render.exact(render.BASE / "compute/SOURCE_FILES.json", render.OLD_COMPUTE))
        new_manifest = json.loads(files["compute/SOURCE_FILES.json"])
        tree = ast.parse(files["keeper.py"])
        preflight = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "preflight")
        stage, package = Path("/existing"), Path("/new")
        pin = "frozen"
        worker = dict(passed=True, GPU_GO=False, actual_model_loads=0, actual_optimizer_updates=0,
                      input_binding_SHA256=pin, source_manifest_SHA256=pin,
                      verified_overlays=5, verified_source_media=12, verified_train_rows=800)
        documents = {stage / "result.json": dict(request="4430f687e9fe495e86344586876b966c", label=pin,
                     rc=0, worker=worker), stage / "framework-projection.json": dict(base_files=396, plugin_files=5, total=401),
                     stage / "package/SOURCE_FILES.json": old_manifest, package / "SOURCE_FILES.json": new_manifest}
        ns = dict(STAGE=stage, PACKAGE=package, PREFLIGHT_SHA=pin, PREFLIGHT_ROW=[None,pin], INPUT_SHA=pin,
                  ORIGINAL_COMPUTE_SHA=pin, PROJECTION_SHA=pin, COMPUTE_SHA=pin, warmup_actual=lambda: None,
                  need=read_cp3.need, document=lambda path, signature: documents[path],
                  read=lambda path, size, digest: bytes(size))
        exec(compile(ast.Module(body=[preflight], type_ignores=[]), "<host-preflight>", "exec"), ns)
        ns["preflight"]()
        new_manifest["continuous-plan.json"] = {}
        with self.assertRaisesRegex(ValueError, "EXACT_V5_NATIVE_COMPANIONS"):
            ns["preflight"]()

    def test_scheduler_same_owner_position_and_lr(self):
        observer = ast.parse(render.package()["overlay/" + render.OBSERVER])
        names = ("EXPECTED_STEP_RATES", "EXPECTED_NEXT_RATE")
        nodes = [node for node in observer.body if isinstance(node, ast.ClassDef) and node.name == "NativeSchedulerOwner"
                 or isinstance(node, ast.Assign) and node.targets[0].id in names]
        namespace = {"math": math, "need": read_cp3.need, "fingerprint": lambda state: state, "cpu": lambda state: state}
        exec(compile(ast.Module(body=nodes, type_ignores=[]), "<native schedule observer>", "exec"), namespace)
        owner = object.__new__(namespace["NativeSchedulerOwner"])
        owner.initial_count = 1
        group = {"lr": 0.0, "initial_lr": 1e-4}
        owner.optimizer = owner.wrapper = SimpleNamespace(param_groups=[group])
        state = {"last_epoch": 0, "_step_count": 1, "base_lrs": [1e-4], "_last_lr": [0.0]}
        owner.scheduler = SimpleNamespace(state_dict=lambda: state, get_last_lr=lambda: state["_last_lr"])
        owner.trainer = SimpleNamespace(lr_scheduler=owner.scheduler, optimizer=owner.wrapper,
                                        state=SimpleNamespace(global_step=0))
        for step, lr in enumerate((*read_cp3.EXPECTED, 9.829629131445342e-05)):
            state.update(last_epoch=step, _step_count=step + 1, _last_lr=[lr])
            owner.trainer.state.global_step = step
            group["lr"] = lr
            self.assertEqual(owner.observe(step)["rates"], [lr])
        owner.trainer.lr_scheduler = SimpleNamespace(**vars(owner.scheduler))
        with self.assertRaisesRegex(ValueError, "EXACT_TRAINER_SCHEDULER"):
            owner.observe(3)
        owner.trainer.lr_scheduler = owner.scheduler
        state["_step_count"] += 1
        with self.assertRaisesRegex(ValueError, "EXACT_TRAINER_SCHEDULER"):
            owner.observe(3)

    def test_nonwriter_checks_own_rng_without_rank_zero_race(self):
        callback = ast.parse(render.callback_source()[1])
        native_class = next(node for node in callback.body if isinstance(node, ast.ClassDef))
        save = next(node for node in native_class.body if isinstance(node, ast.FunctionDef) and node.name == "on_save")
        ns = dict(UPDATES=3, Path=Path, need=read_cp3.need, optimizer_fingerprint=lambda value: value,
                  rng_fingerprint=lambda value: value, rng_values=lambda fn: fn(),
                  torch=SimpleNamespace(cuda=SimpleNamespace(get_rng_state_all=lambda: "device-rng")))
        exec(compile(ast.Module(body=[save], type_ignores=[]), "<native callback>", "exec"), ns)
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp).resolve()
            cp = model / "checkpoint-3"
            cp.mkdir()
            (cp / "rng_state_1.pth").touch()
            scheduler = {"state": {"SHA256": "fixture"}}
            observer = SimpleNamespace(scheduler_owner=SimpleNamespace(observe=lambda _: scheduler),
                                       optimizer=SimpleNamespace(state_dict=lambda: "optimizer"))
            written = {}
            cb = SimpleNamespace(rank=1, request="a"*32, steps=[{}, {}, {"native_scheduler": scheduler}],
                                 saved=[], inputs=[None]*12, outputs=[None]*12, check_time=lambda: None,
                                 write=written.__setitem__, adapter=lambda: "adapter", progress=lambda: None,
                                 observer=observer)
            args = SimpleNamespace(output_dir=model, should_save=False, save_only_model=False)
            ns["on_save"](cb, args, SimpleNamespace(global_step=3), object())
            self.assertEqual(written["checkpoint-3-state.json"]["RNG"], "device-rng")
            self.assertEqual(cb.saved, [3])
            with self.assertRaisesRegex(ValueError, "EXACT_ONE_NATIVE_FULL"):
                ns["on_save"](cb, args, SimpleNamespace(global_step=3), object())

    def test_independent_state_join_rejects_swapped_rng_and_optimizer(self):
        request = "7" * 32
        shared = {key: {"SHA256": key * 2} for key in ("adapter", "optimizer", "scheduler")}
        loaded = dict(state={"global_step": 3, "max_steps": 25}, RNG={rank: rank for rank in range(8)}, **shared)
        saved = [dict(request=request, rank=rank, global_step=3, RNG=rank, **shared) for rank in range(8)]
        rank_results = [dict(rank=rank, saved_checkpoints=[3], inputs=[None]*12, outputs=[None]*12,
                             changing_steps_with_nonzero_rate=[2, 3], steps=[
                                 dict(global_step=i, learning_rates=[lr], adapter_after_SHA256=shared["adapter"]["SHA256"],
                                      native_scheduler={"state": shared["scheduler"]})
                                 for i, lr in enumerate(read_cp3.EXPECTED, 1)]) for rank in range(8)]
        read_cp3.finish_join(loaded, saved, rank_results, request)
        for key, wrong in (("RNG", 7), ("optimizer", {"SHA256": "bad"})):
            broken = deepcopy(saved)
            broken[0][key] = wrong
            with self.assertRaisesRegex(ValueError, "EXACT_CP3_ALL_RANK"):
                read_cp3.finish_join(loaded, broken, rank_results, request)


if __name__ == "__main__":
    unittest.main()
