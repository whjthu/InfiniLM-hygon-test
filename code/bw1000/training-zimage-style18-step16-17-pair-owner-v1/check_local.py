"""Exercise rendered guest bindings and authentic arm/post rejection offline."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
import join
import render
from terminal_guard import terminal,utc


REQUESTS=dict(continuous="2"*32,resume10="3"*32)
PAIR="1"*32
SCIENCE=render.REPO/"local-only/zimage-style18-step16-17-native-paired-v1-final"


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pack=render.package(SCIENCE,PAIR,REQUESTS)

    def test_actual_rendered_guest_manifest_arm_and_mounts(self):
        for arm,(scope,files) in self.pack.items():
            with tempfile.TemporaryDirectory() as tmp:
                folder=Path(tmp).resolve()
                for name,raw in files.items():
                    (folder/name).write_bytes(raw)
                space={"__file__":str(folder/"device_entry.py"),"__name__":"fixture_v2_device"}
                exec(compile(files["device_entry.py"],space["__file__"],"exec"),space)
                signature=render.tag(files["SOURCE_FILES.json"])["SHA256"]
                self.assertEqual(space["manifest"](folder,signature)["SHA256"],signature)
                args=space["image_argv"](folder,folder/"work-once")
                self.assertTrue(args[-1].endswith("worker.py "+arm))
                self.assertIn("MIOPEN_USER_DB_PATH=/resume10-work/private-state/home/.config/miopen/user-db",args[-1])
                self.assertIn(f"{folder}:/resume10-src:ro",args)
                self.assertIn(f"{folder/'work-once'}:/resume10-work:rw",args)
                with self.assertRaises(ValueError):
                    space["manifest"](folder,"f"*64)
                for module in ("resume10_policy","private_state"):
                    sys.modules.pop(module,None)
                sys.path.remove(str(folder))

    def test_old_or_colliding_requests_rejected(self):
        for bad in ("b90028e67ec347cd8c3beb72fc0c4aa1",REQUESTS["resume10"],"2"*31,"2"*12+"a"*20):
            request=dict(REQUESTS)
            request["continuous"]=bad
            with self.assertRaises(ValueError):
                render.scope(PAIR,request,"resume10" if bad!="2"*12+"a"*20 else "unknown")
        with self.assertRaises(ValueError):
            render.scope(PAIR,dict(continuous="1"*12+"e"*20,resume10="3"*32),"continuous")

    def observed(self,arm,start):
        scope,files=self.pack[arm]
        expected=dict(scope,source_manifest_SHA256=render.tag(files["SOURCE_FILES.json"])["SHA256"])
        prefix=f"2026-12-01T01:{start:02d}:"
        base="1103606."+str(7000+start)
        gpu=[base,scope["label"]+"-gpu","COMPLETED","0:0","2","f13r2n07","cpu=8,gres/dcu=1,mem=96G,node=1",
             prefix+"01",prefix+"03"]
        post=[base+"9",scope["label"]+"-post","COMPLETED","0:0","1","f13r2n07","cpu=2,mem=4G,node=1",
              prefix+"04",prefix+"05"]
        site=dict(parent="1103606",node="f13r2n07",boot_id_SHA256="f"*64,PCIs=list("abcdefgh"))
        admission=dict(expected,**site,actual_1DCU=True,actual_step=gpu[0],
                       epoch=utc(prefix+"00"),execution_deadline=utc(prefix+"59"))
        cleared=dict(expected,**site,phase="post",step=post[0],accounting=post,kfd_process_count=0,
                     own_device_fd_process_count=0)
        first=1 if arm=="continuous" else 11
        series=list(range(first,26))
        worker=dict(request=scope["request"],arm=arm,step=gpu[0],planned_optimizer_updates=len(series),
                    actual_optimizer_updates=len(series),optimizer_intended_steps=series,optimizer_returned_steps=series,
                    optimizer_completion_uncertain=False,physical_PCI="a",passed=True)
        resources=lambda text,is_gpu: text==((gpu if is_gpu else post)[6])
        return admission,cleared,[gpu,post],expected,scope["label"],worker,resources,{"COMPLETED","FAILED"}

    def test_terminal_rejects_source_arm_post_and_retains_failure(self):
        args=self.observed("continuous",0)
        self.assertTrue(terminal(*args)["passed"])
        def modified(index, key, value):
            altered=list(deepcopy(args))
            altered[index][key]=value
            return altered
        for change in ((5,"arm","resume10"),(1,"source_manifest_SHA256","c"*64),
                       (1,"step",args[0]["actual_step"]),(1,"boot_id_SHA256","1"*64),
                       (1,"accounting",self.observed("resume10",1)[2][1])):
            with self.assertRaises(ValueError):
                terminal(*modified(*change))
        missing=list(args)
        missing[5]=None
        outcome=terminal(*missing)
        self.assertFalse(outcome["passed"])
        self.assertTrue(outcome["post_clean"])
        self.assertIsNone(outcome["completed_updates"])
        self.assertEqual(outcome["planned_updates"],25)

    def test_pair_join_rejects_other_arm_post_and_physical_pci(self):
        plan=dict(pair_id=PAIR, arms={arm:dict(meta,manifest=render.tag(files["SOURCE_FILES.json"]))
                                    for arm,(meta,files) in self.pack.items()})
        proofs={arm:terminal(*self.observed(arm,start)) for arm,start in (("continuous",0),("resume10",1))}
        self.assertTrue(join.same_pair(plan,proofs))
        for key,value in (("pair_arm","continuous"),("actual_post_step",proofs["continuous"]["actual_post_step"]),
                          ("physical_PCI","b"),("boot_id_SHA256","1"*64)):
            invalid=deepcopy(proofs)
            invalid["resume10"][key]=value
            with self.assertRaises(ValueError):
                join.same_pair(plan,invalid)


if __name__=="__main__":
    unittest.main()
