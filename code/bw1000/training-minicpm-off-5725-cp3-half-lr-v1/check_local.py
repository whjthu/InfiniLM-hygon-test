import json
from base64 import b64encode
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
import render
import carriers
from half_lr import CANDIDATE_LR, CONTROL_LR, HalfLRStep


class Scheduler:
    def __init__(self, group):
        self.group = group
        self.epoch = 2
        self.count = 3
        self.rates = [CONTROL_LR]

    def state_dict(self):
        return {"base_lrs":[1e-4], "last_epoch":self.epoch, "_step_count":self.count, "_last_lr":list(self.rates)}

    def get_last_lr(self):
        return self.rates

    def step(self):
        self.epoch += 1
        self.count += 1
        self.rates = [6e-5]
        self.group["lr"] = self.rates[0]


class RawAdamWFixture:
    def __init__(self, fail=False):
        self.param_groups=[{"params":[object() for _ in range(372)],"lr":CONTROL_LR,
                            "initial_lr":1e-4,"eps":1e-8,"beta":(.9,.95)}]
        self.fail, self.used = fail, []
        self.scheduler=Scheduler(self.param_groups[0])
        self.control=HalfLRStep(self,self.scheduler)

    def step(self):
        self.control.arm(self,2)
        self.used.append(self.param_groups[0]["lr"])
        if self.fail:
            raise RuntimeError("injected post-arm failure")
        self.control.raw_return(self,3)
        return "native return"


class TestHalfLR(unittest.TestCase):
    def test_one_applied_rate_and_unchanged_scheduler(self):
        x=RawAdamWFixture()
        self.assertEqual(x.step(),"native return")
        self.assertEqual(x.used,[CANDIDATE_LR])
        self.assertEqual(x.param_groups[0]["lr"],CONTROL_LR)
        self.assertEqual(x.scheduler.get_last_lr(),[CONTROL_LR])
        x.scheduler.step()
        self.assertEqual(x.control.scheduler_return(3)["scheduler_next_lr"],6e-5)
        with self.assertRaisesRegex(ValueError,"EXACT_SINGLE_BOUNDED"):
            x.step()
        x.control.close()
        self.assertNotIn("step",vars(x))

    def test_raw_failure_restores_lr_and_changes_no_scheduler_state(self):
        x=RawAdamWFixture(fail=True)
        original=x.scheduler.state_dict()
        with self.assertRaisesRegex(RuntimeError,"injected"):
            x.step()
        self.assertEqual(x.used,[CANDIDATE_LR])
        self.assertEqual(x.param_groups[0]["lr"],CONTROL_LR)
        self.assertEqual(x.scheduler.state_dict(),original)
        self.assertFalse(x.control.completed)
        with self.assertRaisesRegex(ValueError,"EXACT_NATIVE_SCHEDULER_ADVANCE"):
            x.control.scheduler_return(3)
        with self.assertRaisesRegex(ValueError,"EXACT_SINGLE_BOUNDED"):
            x.step()
        self.assertEqual(x.used,[CANDIDATE_LR])

    def test_bad_control_rate_and_changed_scheduler_fail(self):
        x=RawAdamWFixture()
        x.param_groups[0]["lr"]=2e-5
        with self.assertRaisesRegex(ValueError,"EXACT_RESTORED_CONTROL_LR"):
            x.step()
        self.assertEqual(x.used,[])
        y=RawAdamWFixture()
        y.step()
        y.scheduler.step()
        y.scheduler.count+=1
        with self.assertRaisesRegex(ValueError,"EXACT_NATIVE_SCHEDULER_ADVANCE"):
            y.control.scheduler_return(3)

    def test_actual_native_worker_owner_render_without_side_effect(self):
        files=render.render()
        self.assertEqual(len(files),18)
        test_rule={"request":"a"*32,"label":"training-minicpm-off-order2-miopen-"+"a"*12,
                   "parent":"1103606","node":"f13r1n19","port":49361}
        with tempfile.TemporaryDirectory() as temp:
            tmp=Path(temp)
            for name,raw in files.items():
                (tmp/name).write_bytes(raw)
            (tmp/"reload_resume.py").write_bytes(render.reader())
            sys.path.insert(0,temp)
            try:
                import resume_render
            finally:
                sys.path.pop(0)
            worker=render.REPO/"code/bw1000/training-minicpm-usgs-exposure25-resume20-target-v2/worker.py"
            owner=render.REPO/"tools/control_minicpm_usgs_pair_target_v3.py"
            launch=resume_render.worker(worker.read_bytes(),test_rule,"b"*64)
            keeper=resume_render.owner(owner.read_bytes(),test_rule,"b"*64)
            self.assertIn(b"steps==[3]",launch)
            self.assertIn(b"checkpoint_inventory(RUN,arm,3,budget)",launch)
            self.assertIn(b"planned_native_forwards=32, planned_updates=1",keeper)
            self.assertIn(b"off-cp3-half-lr.json",keeper)
            (tmp/"target-worker.py").write_bytes(launch)
            (tmp/"owner.py").write_bytes(keeper)
            cli=subprocess.run([sys.executable,"-B",str(tmp/"stage.py"),"--help"],capture_output=True,text=True,check=True)
            self.assertIn("--scope",cli.stdout)
        self.assertIn(b'resume_only_model", "false"',files["resume_binding.py"])
        self.assertIn(b'"--max_steps": "25"',files["resume_binding.py"])
        self.assertIn(b'restored-ordered-adamw.json',files["resume_callback.py"])
        self.assertIn(b'for checkpoint_step in (3,):',render.reader())

    def test_existing_host_stage_and_gpu_carrier_derivations(self):
        stage = carriers.stage("a" * 40)
        target, target_source = stage["load_target"]()
        scope = target.scope_doc("c" * 32, 49361)
        claim = target.claim_doc(scope, "d" * 32)
        self.assertEqual(scope["source_manifest_SHA256"], carriers.MANIFEST)
        self.assertEqual(claim["schema"], "minicpm-off-5725-cp3-half-lr-host-stage-claim.v1")
        prepare = stage["load_prepare"](target, target_source)
        with tempfile.TemporaryDirectory() as tmp:
            staged = Path(tmp)
            for name, body in render.render().items():
                (staged / name).write_bytes(body)
            body = target.wire(claim)
            packet = prepare["pack"](target.wire(scope), body, target.digest(body), "d" * 32, "b" * 40, staged)
            plan = json.loads(packet["PACK.json"])
            self.assertEqual(plan["source_file_count"], 40)
            self.assertLessEqual(plan["bound_base64_wire_bytes"], plan["packet_cap"])
            self.assertIs(plan["GPU_GO"], False)
        for request in render.BLOCKED:
            with self.assertRaises(ValueError):
                target.scope_doc(request, 49361)
        launch = carriers.gpu_launcher()["render"]()
        self.assertIn("claim['planned_native_forwards'] == 32", launch)
        self.assertIn("claim['planned_optimizer_updates'] == 1", launch)
        self.assertIn(carriers.MANIFEST, launch)

    def test_gpu_carrier_honors_released_and_active_holds(self):
        launcher = carriers.gpu_launcher()
        historical = "coordination/tasks/training-minicpm-off-5725-resume25-owner-5be85fdaad2d.json"
        claim = json.loads((launcher["REPO"] / historical).read_bytes())
        claim.update(schema=carriers.SCHEMA, scope="c" * 32, transport_request="d" * 32,
                     source_manifest_SHA256=carriers.MANIFEST, planned_optimizer_updates=1,
                     planned_native_forwards=32, launcher_SHA256=launcher["digest"](launcher["render"]().encode()))
        members = {key: (launcher["REPO"] / path).read_bytes() for key, path in launcher["FILES"].items()}
        for key, body in members.items():
            claim[key + "_SHA256"] = launcher["digest"](body)
        launcher["packet"](json.dumps(claim).encode(), "b" * 40)

        scope = {"__name__": "gpu_carrier_test"}
        exec(compile(launcher["render"](), "gpu-carrier-test", "exec"), scope)
        for key, state in (("user_hold", "HELD_BY_USER"), ("infiniops_hold", "HELD_FOR_INFINIOPS")):
            held = dict(json.loads(members[key]), state=state, nodes=[claim["node"]])
            held_raw = json.dumps(held).encode()
            held_claim = dict(claim, **{key + "_SHA256": launcher["digest"](held_raw)})
            raw_claim = json.dumps(held_claim).encode()
            records = dict(members, **{key: held_raw, "claim": raw_claim})
            data = json.dumps({name: b64encode(body).decode() for name, body in records.items()}).encode()
            with self.assertRaisesRegex(ValueError, "excluded by a current handover"):
                scope["authenticate"](data, claim["transport_request"], launcher["digest"](raw_claim), "b" * 40)


if __name__ == "__main__":
    unittest.main()
