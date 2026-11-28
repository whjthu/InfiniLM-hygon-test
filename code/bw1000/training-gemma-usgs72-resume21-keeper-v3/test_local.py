"""Isolated ordinary-placement and actual original execute_step composition tests."""
import copy
import json
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import time
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
spec = spec_from_file_location("gemma_keeper", HERE / "keeper.py")
keeper = module_from_spec(spec)
spec.loader.exec_module(keeper)
prepare_spec = spec_from_file_location("gemma_v3_prepare", HERE / "prepare.py")
prepare = module_from_spec(prepare_spec)
prepare_spec.loader.exec_module(prepare)


class KeeperTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        parent = HERE.parent
        manifest = keeper.sha256((HERE / "SOURCE_FILES.json").read_bytes()).hexdigest()
        cls.request = "1cbe3d300f234970bca7233aeffb6db6"
        cls.stage = ["1103606.6030", "gemma-usgs72-resume21-" + cls.request[:12] + "-stage",
                     "COMPLETED", "0:0", "1", keeper.NODE, "cpu=2,mem=8G,node=1",
                     "2026-11-28T16:16:01", "2026-11-28T16:16:02"]
        cls.scope = dict(request=cls.request, port=35371, stage_SHA256="a" * 64,
                         stage_row=cls.stage, preflight_SHA256="b" * 64)
        with TemporaryDirectory() as tmp:
            p = Path(tmp).resolve() / "scope.json"
            body = json.dumps(cls.scope).encode()
            p.write_bytes(body)
            keeper.configure(p, keeper.sha256(body).hexdigest())
        folder = TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        scope_worker = Path(folder.name).resolve() / "owner"
        self_pin = prepare.worker_output(scope_worker)
        assert self_pin["source_manifest_SHA256"] == keeper.WORKER_SHA
        cls.owner, cls.base = keeper.load_sources(parent / "training-gemma-usgs72-resume20to25-supervisor-v1",
                                                  manifest, scope_worker)

    def test_preflight_and_scope_are_not_substitutable(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp).resolve() / "scope.json"
            for change in (dict(request=keeper.PREDECESSOR), dict(request=keeper.FAILED_V2),
                           dict(request=keeper.CACHE_CPU_REQUEST), dict(port=29932),
                           dict(stage_row=["1103606.5283", *self.stage[1:]]), dict(preflight_SHA256="none")):
                raw = json.dumps(dict(self.scope, **change)).encode()
                p.write_bytes(raw)
                with self.assertRaisesRegex(ValueError, "EXACT_FRESH_V3_NAMESPACE_PORT_AND_ZERO_GRES_STAGE"):
                    keeper.configure(p, keeper.sha256(raw).hexdigest())
        preview = dict(non_runnable_preview=dict(exec_argv=["apptainer", "--bind", "/usr/local/hyhal:/opt/hyhal:ro",
                        "exec runtime --authority-sha '<FUTURE_AUTHORITY_SHA256>' --pre-sha '<FUTURE_PRE_SHA256>'"]))
        a, b = "d" * 64, "e" * 64
        actual = keeper.finalized_preview(preview, a, b)
        self.assertIn("/usr/local/hyhal:/opt/hyhal:ro", actual["exec_argv"])
        self.assertEqual(actual["exec_argv"][-1], f"exec runtime --authority-sha {a} --pre-sha {b}")
        with self.assertRaisesRegex(ValueError, "EXACT_PREVIEW_FUTURE_DIGEST_TOKEN"):
            keeper.finalized_preview(preview, a, "bad")

    def test_5358_cache_scope_metadata_and_request_plan(self):
        proof = dict(request=keeper.CACHE_CPU_REQUEST, step=keeper.CACHE_CPU_ROW[0],
                     source_manifest_SHA256=keeper.CACHE_CPU_MANIFEST, previous_step="1103606.5349",
                     input_extent_SHA256=dict(bytes=602794, SHA256=keeper.VIEW_SHA), passed=True,
                     pass_native=True, private_scratch_removed=True, prior_replay=False, training_ready=False,
                     planned_rows=800, actual_native_rows=800, GPU=0, model_loads=0, actual_optimizer_updates=0,
                     alternate_routes=0, cache_rewrites=0)
        keeper.validate_cache_proof(proof)
        for override in (dict(actual_native_rows=799), dict(cache_rewrites=1), dict(previous_step="1103606.5293"),
                         dict(GPU=1), dict(private_scratch_removed=False)):
            with self.assertRaisesRegex(ValueError, "EXACT_REAL_5358_NATIVE_800"):
                keeper.validate_cache_proof(dict(proof, **override))
        plan = prepare.plan(self.request, self.scope["port"], PurePosixPath("/pinned/light"), PurePosixPath("/pinned/context.py"))
        self.assertEqual(plan["stage_argv"][-2:], ["--budget", "150"])
        self.assertIn("<ACTUAL_NEW_STAGE_SHA256>", plan["static_argv"])
        self.assertIsNone(plan["actual_holder_worker_SHA256"])
        self.assertIs(plan["GPU_GO"], False)

    def test_exact_incumbent_current_original_provenance(self):
        row = [keeper.LAST_OBSERVED_HOLDER, keeper.LAST_OBSERVED_LABEL, "COMPLETED", "0:0", "300",
               keeper.NODE, "cpu=8,gres/dcu=8,mem=16G,node=1", "2026-11-28T16:00:00", "2026-11-28T16:05:00"]
        running = [*row[:2], "RUNNING", "0:0", "295", *row[5:8], "Unknown"]
        granted = dict(bound_holder_step=row[0], holder_owner_SHA256="a" * 64,
                       holder_worker_SHA256="b" * 64, holder_live_witness_SHA256="c" * 64)
        release = dict(**granted, holder_row=row, holder_observed_running_row=running,
                       holder_observed_epoch=keeper.utc("2026-11-28T16:04:56"))
        now = keeper.utc("2026-11-28T16:05:20")
        keeper.verify_holder_witness(release, granted, now)
        for override in (dict(holder_worker_SHA256="d" * 64), dict(holder_observed_epoch=now-301),
                         dict(holder_observed_running_row=["1103606.5291", *running[1:]]),
                         dict(holder_observed_running_row=[*running[:8], row[-1]])):
            with self.assertRaisesRegex(ValueError, "EXACT_RECENT_5353"):
                keeper.verify_holder_witness(dict(release, **override), granted, now)

    def test_correction_and_stage_exact(self):
        rows = [*copy.deepcopy(keeper.HISTORY), keeper.STAGE_ROW.copy()]
        proof = keeper.expected_correction()
        keeper.verify_correction(proof, rows)
        for replace in (dict(original_step_actual="1194900.851"), dict(prior_bytes_independently_cached=358258231),
                        dict(validated_same_current_inode_and_exact_bytes_unchanged=13),
                        dict(underlying_original_gate_SHA256="a" * 64)):
            with self.assertRaisesRegex(ValueError, "EXACT_ORIGINAL_CP20_ACCOUNTING_CORRECTION"):
                keeper.verify_correction(dict(proof, **replace), rows)
        for row in rows:
            with self.assertRaisesRegex(ValueError, "EXACT_LIVE_HISTORIC_AND_STAGE_ROWS"):
                keeper.verify_correction(proof, rows + [row])
        rows[-1][6] = "cpu=2,mem=4G,node=1"
        with self.assertRaisesRegex(ValueError, "EXACT_LIVE_HISTORIC_AND_STAGE_ROWS"):
            keeper.verify_correction(proof, rows)

    def test_release_original_scope_and_new_binding(self):
        holder, post = copy.deepcopy(keeper.HISTORY[:2])
        pci = [f"0000:{i:02x}:00.0" for i in range(8)]
        request = "f" * 32
        actual_post = dict(step=post[0], request_id=request, phase="post", node=keeper.NODE, boot_id="boot",
                           monotonic_ns=200, master_port=38517, master_port_available=True, pci=pci,
                           kfd_holder_count=0, full_fd_inventory_performed=True, held_reaped=True,
                           owned_registry_present=True, owned_processes_remaining=[])
        proof = dict(holder_row=holder, post_row=post, post_physical=actual_post,
                     observation_request=request, authenticated_original_holder=True,
                     independent_observer=True, holder_owner_SHA256="a" * 64)
        bound = keeper.verify_release(proof, self.owner, 38517, self.base.slurm_accounting.is_terminal, time.time())
        self.assertEqual(bound[2]["request"], keeper.REQUEST)
        self.assertEqual(actual_post["request_id"], request)
        for invalid in (dict(full_fd_inventory_performed=False), dict(owned_processes_remaining=[1]),
                        dict(master_port_available=False)):
            with self.assertRaises(ValueError):
                keeper.verify_release(dict(proof, post_physical=dict(actual_post, **invalid)), self.owner, 38517,
                                      self.base.slurm_accounting.is_terminal, time.time())

    def test_actual_legacy_execute_step_genuine_trace_and_exact_argv(self):
        with TemporaryDirectory() as folder, patch.object(keeper, "ROOT", Path(folder)):
            controller = keeper.setup_controller(self.base, lambda *_: "")
            launched = []

            class FakeChild:
                pid = 44
                returncode = None

                def wait(self, timeout):
                    self.returncode = 0

            def invoke(argv, **kwargs):
                launched.append((argv, kwargs))
                return FakeChild()

            before = ["1103606.6002", keeper.LABEL + "-pre", "COMPLETED", "0:0", "0", keeper.NODE,
                      "cpu=2,mem=8G,node=1", "2026-11-28T00:00:00", "2026-11-28T00:00:00"]
            clock = self.base.contract.Clock(time.time())
            observed = iter((None, before))
            initial = self.base.controller.one_row
            try:
                controller.one_row = lambda *_: next(observed)
                with (patch.object(controller.subprocess, "Popen", side_effect=invoke),
                      patch.object(Path, "read_text", return_value="(synthetic) " + "0 " * 30),
                      patch.object(controller, "cleanup_held", return_value={"reaped": True, "termination_needed": False})):
                    result = controller.execute_step("pre", ["/exact/zero"], clock)
            finally:
                controller.one_row = initial
            self.assertEqual(keeper.valid_phase(result, "pre", self.base.slurm_accounting.is_terminal), before)
            self.assertEqual(len(launched), 1)
            self.assertTrue(launched[0][1]["start_new_session"])
            self.assertIn("--mem=8192M", launched[0][0])
            self.assertIn("--gres=none", launched[0][0])
            gpu = controller.step_argv("gpu", ["/exact/guest"], 1980)
            self.assertTrue(all(item in gpu for item in ("-c64", "--mem=224000M", "--gres=dcu:8",
                                                         "--job-name=" + keeper.LABEL + "-gpu")))

    def test_check_site_refuses_both_sviews_and_latest_later_gpu(self):
        holder, post = copy.deepcopy(keeper.HISTORY[:2])
        active = [["1103606", "parent", "RUNNING", "0:0", "500", keeper.NODE, "cpu=64,mem=8G,node=1", "", ""]]
        base = self.base
        original = base.controller.rows
        observations = dict(queue="", steps="StepId=1103606.7000 State=RUNNING NodeList=f13r1n09")

        def query(argv, _):
            if argv[:3] == ["scontrol", "show", "job"]:
                return ("JobId=1103606 JobState=RUNNING UserId=test(154459) NodeList=f13r1n12 "
                        "EndTime=2099-01-01T00:00:00")
            if argv[0] == "squeue":
                return observations["queue"]
            if argv[:3] == ["scontrol", "show", "step"]:
                return observations["steps"]
            raise AssertionError(argv)

        try:
            base.controller.rows = lambda _: [*active, holder, post]
            clock = base.contract.Clock(time.time())
            keeper.check_site(clock, base.controller, base, holder, post, None, query)
            observations["queue"] = "1103606.7000|f13r1n12"
            with self.assertRaisesRegex(ValueError, "LIVE_SQUEUE_NODE_OCCUPIED"):
                keeper.check_site(clock, base.controller, base, holder, post, None, query)
            observations["queue"] = ""
            observations["steps"] = "StepId=1103606.7000 State=RUNNING NodeList=f13r1n12"
            with self.assertRaisesRegex(ValueError, "LIVE_SCONTROL_NODE_OCCUPIED"):
                keeper.check_site(clock, base.controller, base, holder, post, None, query)
            observations["steps"] = "StepId=1103606.7000 State=RUNNING NodeList=f13r1n09"
            active.append(["1103606.7004", "later", *holder[2:]])
            with self.assertRaisesRegex(ValueError, "LATER_EIGHT_CARD_HOLDER_REQUIRES_OWN_RELEASE"):
                keeper.check_site(clock, base.controller, base, holder, post, None, query)
        finally:
            base.controller.rows = original


if __name__ == "__main__":
    unittest.main()
