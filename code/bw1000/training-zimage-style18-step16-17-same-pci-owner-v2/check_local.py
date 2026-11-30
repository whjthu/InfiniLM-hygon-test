"""Exercise the actual renderer and first-terminal/assigned-PCI boundary."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys
import tempfile
import unittest

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"training-zimage-style18-step16-17-pair-owner-v1"))
sys.path.insert(0,str(HERE))
from affinity import observe, peer_certificate
import render
from terminal_guard import terminal, utc


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.arms, cls.base=render.derive(render.REPO/"local-only/zimage-style18-step16-17-native-paired-v1-final",
            "6"*32,dict(continuous="7"*32,resume10="8"*32))

    def test_real_manifest_mount_and_pretraining_order(self):
        _,files=self.arms["resume10"]
        code=files["device_entry.py"].decode()
        worker=files["worker.py"].decode()
        self.assertLess(code.index("private_state.check_environment"),code.index("match=observe_affinity"))
        self.assertLess(code.index("match=observe_affinity"),code.index("    return gate"))
        self.assertLess(worker.index("gate=current_worker()"),worker.index("        import torch"))
        self.assertLess(worker.index('EXACT_PRETRAINING_AND_NATIVE_PCI'),
                        worker.index('phase = "native_full_pipeline_fusion"'))
        self.assertIn("validate_affinity(a,p['boot_id_SHA256'],p['PCIs'])",code)
        with tempfile.TemporaryDirectory() as temp:
            dest=Path(temp).resolve()
            for name,data in files.items():
                (dest/name).write_bytes(data)
            namespace=dict(__file__=str(dest/"device_entry.py"),__name__="checked")
            exec(compile(files["device_entry.py"],namespace["__file__"],"exec"),namespace)
            digest=sha256(files["SOURCE_FILES.json"]).hexdigest()
            self.assertEqual(namespace["manifest"](dest,digest)["SHA256"],digest)
            self.assertTrue(namespace["image_argv"](dest,dest/"work")[-1].endswith("worker.py resume10"))

    def fixture(self):
        selected,first=self.arms["continuous"]
        following,later=self.arms["resume10"]
        first_sha=sha256(first["SOURCE_FILES.json"]).hexdigest()
        source=sha256(later["SOURCE_FILES.json"]).hexdigest()
        split="2026-12-01T01:23:"
        gpu=["1103606.7001",selected["label"]+"-gpu","COMPLETED","0:0","1","f13r2n07",
             "cpu=8,gres/dcu=1,mem=96G,node=1",split+"00",split+"01"]
        post=["1103606.7002",selected["label"]+"-post","COMPLETED","0:0","1","f13r2n07",
              "cpu=2,mem=4G,node=1",split+"02",split+"03"]
        expected=dict(selected,source_manifest_SHA256=first_sha)
        inventory=[f"0000:{idx:02x}:00.0" for idx in range(8)]
        site=dict(parent="1103606",node="f13r2n07",PCIs=inventory,boot_id_SHA256="f"*64)
        admission=dict(expected,**site,actual_1DCU=True,actual_step=gpu[0],epoch=utc(split+"00"),
                       execution_deadline=utc(split+"59"))
        zero=dict(expected,**site,phase="post",step=post[0],accounting=post,kfd_process_count=0,own_device_fd_process_count=0)
        updates=list(range(1,26))
        worker=dict(request=selected["request"],arm="continuous",step=gpu[0],planned_optimizer_updates=25,
                    actual_optimizer_updates=25,optimizer_intended_steps=updates,optimizer_returned_steps=updates,
                    optimizer_completion_uncertain=False,physical_PCI=inventory[0],passed=True)
        resources=lambda value,is_gpu:value==(gpu if is_gpu else post)[6]
        states={"COMPLETED"}
        receipt=terminal(admission,zero,[gpu,post],expected,selected["label"],worker,resources,states)
        body=lambda value:json.dumps(value).encode()
        proof={"work-once/admission.json":body(admission),"post.json":body(zero),
               "work-once/continuous/worker-result.json":body(worker),"SOURCE_FILES.json":first["SOURCE_FILES.json"]}
        digest=lambda name:sha256(proof[name]).hexdigest()
        receipt.update(admission_SHA256=digest("work-once/admission.json"),post_SHA256=digest("post.json"),
                       worker_result_SHA256=digest("work-once/continuous/worker-result.json"))
        proof["work-once/independent-terminal.json"]=body(receipt)
        later_grant=dict(following,**site,actual_step="1103606.7011",source_manifest_SHA256=source,
                         first_source_manifest_SHA256=first_sha,first_independent_terminal_SHA256=
                         digest("work-once/independent-terminal.json"))
        def read(path, cap, pin):
            key=path.relative_to(Path(selected["label"])).as_posix()
            raw=proof[key]
            if len(raw)>cap or sha256(raw).hexdigest()!=pin:
                raise ValueError("FIXTURE_EXACT_ARTIFACT_PIN")
            return raw
        rows=lambda *_:["|".join(gpu),"|".join(post)]
        return later_grant, (Path(),later_grant,utc(split+"06"),rows,read,resources,states)

    def test_first_certificate_reopens_exact_terminal_and_current_accounting(self):
        grant,args=self.fixture()
        cert=peer_certificate(*args)
        self.assertEqual(cert["first_gpu_step"],"1103606.7001")
        self.assertEqual(cert["physical_PCI"],grant["PCIs"][0])
        with self.assertRaises(ValueError):
            peer_certificate(*args[:3],lambda *_:args[3]()[0:1],*args[4:])
        wrong=deepcopy(grant)
        wrong["pair_id"]="4"*32
        with self.assertRaises(ValueError):
            peer_certificate(args[0],wrong,*args[2:])

    def test_only_matching_current_assigned_card_can_enter_training(self):
        grant,args=self.fixture()
        cert=peer_certificate(*args)
        grant["first_arm_PCI_certificate"]=cert
        boot,pcis=grant["boot_id_SHA256"],grant["PCIs"]
        self.assertEqual(observe(grant,boot,pcis,lambda:pcis[0])["status"],"matched")
        self.assertEqual(observe(grant,boot,pcis,lambda:pcis[1])["status"],"wrong_pci")
        for wrong_boot,wrong_inventory,step in (("a"*64,pcis,grant["actual_step"]),
            (boot,pcis[1:],grant["actual_step"]),(boot,pcis,cert["first_gpu_step"])):
            changed=dict(grant,actual_step=step)
            with self.assertRaises(ValueError):
                observe(changed,wrong_boot,wrong_inventory,lambda:self.fail("invalid admission must precede HIP"))
        def absent():
            raise RuntimeError("unobserved")
        self.assertEqual(observe(grant,boot,pcis,absent)["status"],"provider_unverified")


if __name__=="__main__":
    unittest.main()
