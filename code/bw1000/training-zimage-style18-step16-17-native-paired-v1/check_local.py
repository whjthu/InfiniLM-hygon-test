"""Exercise pinned native boundary metadata and the rendered observer without GPUs."""
import ast
from hashlib import sha256
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare
import render


class Checks(unittest.TestCase):
    def test_rendered_production_anchors_and_original_checkpoint_cadence(self):
        files = render.render()
        loop = files["training_loop.py"].decode()
        manifest = json.loads(files["SOURCE_FILES.json"])
        self.assertEqual({name: render.pin(files[name]) for name in manifest["files"]}, manifest["files"])
        self.assertLess(loop.index('observe_boundary(boundary,"before17"'), loop.index("data=sample(dataset,rows,ordinal)"))
        self.assertLess(loop.index("progress=common.advance_optimizer_progress"), loop.index('observe_boundary(boundary,"after16"'))
        self.assertLess(loop.index("observe_step17(boundary"), loop.index('event="optimizer_intent"'))
        self.assertIn('claim["checkpoint_steps"]==[10,20,25]', loop)
        self.assertIn('if step in claim["checkpoint_steps"]:', loop)
        self.assertIn("resume.assert_restored_boundary(payload", loop)

    def test_real_provider_schema_with_boundary_state_fixture(self):
        base = render.REPO / "local-only/common-training-zimage-native-recovery-v1/worktree/generation/src/gencuda"
        digest = lambda value: sha256(render.wire(value)).hexdigest()
        parent = ModuleType("isolated_pin")
        parent.hy_resume_checkpoint = SimpleNamespace(
            cpu_tree=lambda value:value, tree_sha256=digest,
            capture_model_state=lambda _model,_optimizer,progress: dict(
                trainable={"adapter": 18}, optimizer={"moment": 7}, optimizer_progress=progress,
                buffers={"b": 3}, modes={"m": True}),
            capture_rng=lambda device:{"device":device,"value":4},
            validate_model_state=lambda *_: None, validate_rng=lambda *_,**__: True,
            save_atomic=lambda path, data:path.write_bytes(render.wire(data)))
        sys.modules[parent.__name__] = parent
        try:
            provider = ModuleType(parent.__name__ + ".zimage_training_resume_checkpoint")
            provider.__package__ = parent.__name__
            body = render.read(base/"zimage_training_resume_checkpoint.py",
                               "8a394d733970ed558ca0a3c85f27dbbf955849ce6fb8746d35abb9c0d2d6a5c5")
            render.read(base/"hy_resume_checkpoint.py",
                        "aeb21195bb7bfb64f36ea4299e52b359a695d986d4556a70f0b1c5c3915de8d7")
            exec(compile(body,"<pinned native provider>","exec"),vars(provider))
        finally:
            del sys.modules[parent.__name__]
        contract = provider.build_contract(identity={k:"a"*64 for k in provider.IDENTITY_FIELDS},
                   seed=20260911,max_steps=25,sample_order=[f"{i:064x}" for i in range(12)],device_ids=[0])
        loop = ast.parse(render.render()["training_loop.py"])
        nodes = [node for node in loop.body if isinstance(node,ast.FunctionDef) and
                 node.name in ("need","actual_rates","observe_boundary")]
        ns = {"write":lambda path,value:path.write_bytes(render.wire(value)),
              "checkpoint_sha":lambda path:render.pin(path.read_bytes())["SHA256"]}
        exec(compile(ast.Module(body=nodes,type_ignores=[]),"<rendered native observer>","exec"),ns)
        with tempfile.TemporaryDirectory() as out:
            path = Path(out)
            args = (object(),SimpleNamespace(param_groups=[{"lr":1e-4}]),{"adapter":16},
                    SimpleNamespace(timestep=4),{"timestep":4},contract,parent.hy_resume_checkpoint,
                    provider,{"adapter":SimpleNamespace(grad=1)},lambda:None)
            for mark in ("after16","before17"):
                ns["observe_boundary"](path,mark,*args)
            first,second = (json.loads((path/(mark+".json")).read_bytes()) for mark in ("after16","before17"))
            self.assertEqual(first["next_data_cursor"],4)
            self.assertEqual(first["full_state_SHA256"],second["full_state_SHA256"])
            native = json.loads((path/"after16.private.pt").read_bytes())
            self.assertEqual(provider.next_coordinate(native["metadata"])["step_seed"],20260928)
            with self.assertRaisesRegex(RuntimeError, "EXACT_FIRST_PRIVATE_CAPTURE_FOR_MARK"):
                ns["observe_boundary"](path,"after16",*args)

    def test_state_mismatch_disposition_does_not_infer_cause(self):
        state = {name:"same" for name in compare.STATE}
        baseline = {"after16":dict(state),"before17":dict(state)}
        branch = {"after16":dict(state),"before17":dict(state)}
        cp10 = dict.fromkeys(compare.START,True)
        self.assertIsNone(compare.boundary_pair(baseline,branch,cp10)["isolated_cause"])
        branch["after16"]["optimizer_SHA256"] = "different"
        report = compare.boundary_pair(baseline,branch,cp10)
        self.assertEqual(report["boundary_disposition"],"STATE_ALREADY_DIFFERS_AFTER_STEP16")
        self.assertFalse(report["captured_within_each_arm"]["resume10"]["optimizer_SHA256"])
        cp10["optimizer_SHA256"] = False
        self.assertEqual(compare.boundary_pair(baseline,branch,cp10)["boundary_disposition"],
                         "CONTINUOUS_CP10_DIFFERS_FROM_ORIGINAL")


if __name__ == "__main__":
    unittest.main()
