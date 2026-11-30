import importlib.util
import json
from pathlib import Path
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location("render_v3", Path(__file__).resolve().with_name("render.py"))
render = importlib.util.module_from_spec(spec)
spec.loader.exec_module(render)
FILES, COMPUTE, MANIFEST = render.render()
keeper = ModuleType("rendered_keeper")
keeper.__file__ = str(render.HERE / "keeper.py")
exec(compile(FILES["keeper.py"], "keeper.py", "exec"), keeper.__dict__)
REQ = "c"*32
NOW = keeper.utc("2026-11-30T13:30:00")


class NeutralCwd(unittest.TestCase):
    def test_only_gpu_wrapper_argv_gains_neutral_cwd(self):
        original = ModuleType("original_contract")
        original.__file__ = str(render.HERE / "base/contract.py")
        exec(compile(FILES["base/contract.py"], original.__file__, "exec"), original.__dict__)
        ctrl = keeper.configure_controller(SimpleNamespace(controller=SimpleNamespace(), contract=original), REQ)
        for step, cap in (("pre", 60), ("gpu", 2100), ("post", 90)):
            actual = ctrl.step_argv(step, ["frozen-command"], cap)
            self.assertEqual(actual.count("--chdir=/"), int(step == "gpu"))
            self.assertEqual(actual[-1], "frozen-command")
            self.assertIn(("--gres=dcu:8" if step == "gpu" else "--gres=none"), actual)
        self.assertEqual(COMPUTE, render.COMPUTE_SHA)
        with self.assertRaisesRegex(ValueError, "EXACT_ACTUAL_NEUTRAL_HOST_STEP_CWD"):
            keeper.compute(SimpleNamespace(), SimpleNamespace())

    def test_actual_independent_alias_wrapper_and_raw_target_join(self):
        path = render.REPO / "local-only/train-vizwiz-neutral-host-cwd-6139-independent-terminal-33feac552be740a08a8e762117eb911a.json"
        proof = json.loads(render.exact(path, render.PROOF_WRAPPER_SHA))
        with patch.object(keeper.time, "time", return_value=NOW):
            self.assertEqual(keeper.alias_proof(proof, REQ)[0], "1103606.6139")
            proof["response"]["exact_worker"]["disjoint_authority_readonly"] = False
            with self.assertRaisesRegex(ValueError, "EXACT_INDEPENDENT_6139"):
                keeper.alias_proof(proof, REQ)
        with patch.object(keeper, "read", return_value=b"observed") as read:
            keeper.actual_alias_result()
        path, limit, pin = read.call_args.args
        self.assertEqual(path.parent.name, "training-gemma-vizwiz-native-three-" + keeper.NEUTRAL_REQUEST)
        self.assertEqual(pin, "8e6ac39ba83e44687f767d9d2576294c4085a6ac19d4a51e40eb50c5945513be")
        self.assertEqual(limit, 65536)

    def test_clean_followup_checks_all_original_stamps_and_accounting(self):
        old = keeper.OLD_SCOPE
        rows = keeper.OLD_ROWS
        files = {
            "dispatch-terminal.json": dict(request=old, roles={k:{"terminal":{"row":v}} for k,v in rows.items()},
                GPU_terminal=rows["gpu"], GPU_attempted=True, independent_post_clear=True),
            "keeper-outcome.json": dict(request=old, GPU_terminal=rows["gpu"], GPU_attempted=True,
                independent_post_clear=True, passed=False, ranks_planned=8, forwards_planned=96, updates_planned=3,
                evidence={"owned_tree_reaped":True,"reduction":{"attempted":False,"GPU_witness_entry_absent":True}}),
            "compute-outcome.json": dict(request=old, step=rows["gpu"][0], boot_id="oldboot",
                                         cleanup_complete=True,native_returncode=1),
        }
        pci = [f"0000:{i:02x}:00.0" for i in range(8)]
        for index, phase in enumerate(("pre", "post")):
            files[f"authority/{phase}.json"] = dict(request_id=old, phase=phase, step=rows[phase][0],
                node=keeper.NODE, master_port=49341, master_port_available=True, pci=pci, boot_id="oldboot",
                full_fd_inventory_performed=True, kfd_holder_count=0, monotonic_ns=index,
                prior_terminal_step=rows["gpu"][0], prior_terminal_live_PIDs=[], owned_registry_live_PIDs=[],
                owned_tree_reaped=True)
        release = dict(request=REQ,parent=keeper.PARENT,node=keeper.NODE,kind=keeper.FOLLOWUP,
                       independent_observer=True,original_request=old,original_terminal_SHA256=keeper.ORIGINAL_TERMINAL_SHA)

        def reader(path, signature, private):
            normalized = path.as_posix().split(old + "/")[1]
            self.assertTrue(private)
            self.assertEqual(signature, keeper.OLD_PINS[normalized])
            return files[normalized]

        self.assertEqual(keeper.qualified_followup(release, REQ, lambda row: row[2] in ("COMPLETED","FAILED"), NOW, reader),
                         (rows["gpu"], pci, "oldboot"))
        files["authority/post.json"]["prior_terminal_live_PIDs"] = [1]
        with self.assertRaisesRegex(ValueError, "EXACT_ORIGINAL_INDEPENDENT_POST"):
            keeper.qualified_followup(release, REQ, lambda _: True, NOW, reader)
        both = (rows["gpu"], rows["post"])
        with patch.object(keeper, "accounting", return_value=[rows["post"], rows["gpu"]]) as account:
            keeper.check_followup_accounting("clock", both)
            account.assert_called_once_with("clock", ["1103606.6133", "1103606.6134"])
            account.return_value = [rows["gpu"]]
            with self.assertRaisesRegex(ValueError, "EXACT_CURRENT_ORIGINAL"):
                keeper.check_followup_accounting("clock", both)

    def test_old_and_probe_namespaces_rejected(self):
        for request in (keeper.OLD_SCOPE, keeper.NEUTRAL_REQUEST):
            with self.assertRaisesRegex(ValueError, "EXACT_FRESH_V3"):
                keeper.scope(request)


if __name__ == "__main__":
    unittest.main()
