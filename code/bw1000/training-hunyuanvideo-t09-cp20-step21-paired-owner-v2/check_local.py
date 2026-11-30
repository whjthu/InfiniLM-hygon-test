"""Exercise the real derived owner entry and paired failure/readback contracts."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import render


RECEIPT=render.REPO/("local-only/zimage-continuous-current-admission-and-hunyuan-original-pins-"
                     "374cf6bcd9454532b8cfcd8165ab3c80.json")
REQUEST="a4"*16


class Checks(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name).resolve()
        files=render.render(REQUEST,RECEIPT)
        claim=json.loads(files["CLAIM.json"])
        self.assertIs(claim["GPU_GO"],False)
        chosen=dict(claim,GPU_GO=True,root_GO=True,training_GO=True,state="SOLE_ROOT_AFTER_FRESH_N13_CP21_PAIR_PLACEMENT")
        self.files=render.render(REQUEST,RECEIPT,render.wire(chosen))
        for name,raw in self.files.items():
            (self.root/name).write_bytes(raw)

    def child(self,code):
        result=subprocess.run([sys.executable,"-I","-S","-B","-c",
            "import os,sys;sys.path.insert(0,"+repr(str(self.root))+");import contract;"
            "contract.stamp=(lambda s:[s.st_size,s.st_mtime_ns]) if os.name=='nt' else contract.stamp;"+code],
            capture_output=True,text=True,check=False,timeout=10)
        self.assertEqual(result.returncode,0,result.stderr)
        return result

    def test_actual_stage_manifest_and_original_resource_argv(self):
        signature=render.pin(self.files["SOURCE_FILES.json"])["SHA256"]
        result=self.child("import json,commands,contract;from pathlib import Path;"
            f"contract.verify_package(Path({str(self.root)!r}),{signature!r});"
            "print(json.dumps([commands.argv(role,30,1234,'a'*64,'b'*64) for role in ('pre','gpu','post')]))")
        pre,gpu,post=json.loads(result.stdout)
        self.assertIn("--gres=none",pre)
        self.assertIn("--gres=none",post)
        self.assertIn("--gres=dcu:1",gpu)
        self.assertIn("--cpus-per-task=8",gpu)
        self.assertIn("--mem=128000M",gpu)
        self.assertIn("--nodelist=f13r3n13",gpu)
        self.assertTrue(any("/opt/dtk/lib/libMIOpen.so.1.0:ro" in word for word in gpu))

    def test_actual_native_render_step21_journal_and_cp20_instead_of_replay(self):
        backend=render.REPO/("local-only/common-training-zimage-native-recovery-v1/worktree/generation/src/"
                             "gencuda/backends/hunyuanvideo_training_walltime.py")
        result=self.child("from pathlib import Path;from pair_derive import derive;"
                          f"print(derive(Path({str(backend)!r}).read_bytes()).decode())").stdout.encode()
        self.assertIn(b"optimizer-intent.json",result)
        self.assertLess(result.index(b"trace[\"applied_lr\"]"),result.index(b"optimizer-returned.json"))
        self.assertIn(b"completed_global_step == 20",result)
        self.assertNotIn(b"for global_step in range",result)
        self.assertIn(b"run_pair(cli_argv,ctx)",self.files["production_scope.py"])
        self.assertIn(b'forward[\'global_step\']==21',self.files["production_scope.py"])
        self.assertIn(b'"--resume-from-checkpoint", str(CP20)',self.files["native_worker.py"])

    def test_partial_update_before_sync_keeps_original_two_denominator(self):
        path=self.root/"step21-paired/native_rate"
        path.mkdir(parents=True)
        (path/"optimizer-intent.json").write_bytes(render.wire(dict(global_step=21,arm="native_rate")))
        result=self.child(f"import json;from paired_review import native;print(json.dumps(native({str(self.root)!r})))")
        value=json.loads(result.stdout)
        self.assertEqual((value["planned_updates"],value["completed_updates"],value["missing_updates"]),(2,0,2))
        self.assertIs(value["update_completion_uncertain"],True)
        (path/"optimizer-returned.json").write_bytes((path/"optimizer-intent.json").read_bytes())
        value=json.loads(self.child(f"import json;from paired_review import native;print(json.dumps(native({str(self.root)!r})))").stdout)
        self.assertEqual(value["completed_updates"],1)
        self.assertIs(value["native_evidence_complete"],False)

    def test_prior_scope_or_unproven_claim_rejected(self):
        with self.assertRaises(ValueError):
            render.render(render.BASE_REQUEST,RECEIPT)
        disabled=render.render(REQUEST,RECEIPT)["CLAIM.json"]
        with self.assertRaises(ValueError):
            render.render(REQUEST,RECEIPT,disabled)

    def test_independent_cp21_state_reader_shape_and_moment_binding(self):
        sys.path.insert(0,str(self.root))
        try:
            source=(self.root/"read_cp21.py").read_bytes()
            ns={"__name__":"local_cp21_reader"}
            exec(compile(source,str(self.root/"read_cp21.py"),"exec"),ns)
        finally:
            sys.path.remove(str(self.root))
            for name in ("contract","pair","placement"):
                sys.modules.pop(name,None)
        digest=lambda obj:sha256(render.wire(obj)).hexdigest()
        provider=SimpleNamespace(json_sha256=digest,tree_sha256=digest,
             boundary_metadata=lambda contract,step:dict(contract=contract,global_optimizer_step=step))
        implementation={"runtime":"fixture"}
        state=dict(trainable={"param":1},optimizer={"param_groups":[{"lr":1e-5}],"state":{"0":2}},
                   optimizer_parameter_names=[["param"]])
        metadata=dict(contract={"identity":{"dependencies":"base"}},global_optimizer_step=20)
        original=dict(state=state,rng={"initial":1},metadata=metadata,adapter_sha256=digest(state["trainable"]))
        cp=deepcopy(original)
        cp["metadata"]["global_optimizer_step"]=21
        cp["metadata"]["contract"]["identity"]["dependencies"]=digest(dict(original="base",diagnostic=implementation,
                                                                            arm="half_rate",factor=.5))
        cp["state"]["trainable"]["param"]=2
        cp["adapter_sha256"]=digest(cp["state"]["trainable"])
        cp["integrity_sha256"]=digest(cp)
        record=dict(ending_adapter_SHA256=cp["adapter_sha256"],ending_RNG_SHA256=digest(cp["rng"]),
                    starting_state_SHA256=digest(original["state"]),starting_RNG_SHA256=digest(original["rng"]),
                    starting_adapter_SHA256=original["adapter_sha256"],applied_lr=[5e-6])
        self.assertEqual(ns["check_payload"](cp,original,record,implementation,"half_rate",provider)["global_step"],21)
        with self.assertRaisesRegex(ValueError,"EXACT_EXPERIMENTAL_CP21"):
            ns["check_payload"](cp,original,record,implementation,"native_rate",provider)
        with self.assertRaisesRegex(ValueError,"EXACT_SAVED_MUON"):
            ns["check_payload"](cp,original,dict(record,applied_lr=[1e-5]),implementation,"half_rate",provider)


if __name__=="__main__":
    unittest.main()
