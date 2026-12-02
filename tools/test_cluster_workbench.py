"""Regression checks for evidence boundaries shared by the cluster workbench."""
import json
import tempfile
import unittest
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import build_cluster_workbench as builder
from cluster_workbench_core import blocker_state, changed_history, evidence, point, render, timestamp, write_atomic
from cluster_step_evidence import classify
from collect_cluster_workbench_slurm import collect, step_deadline
from cluster_workbench_tasks import pending_tasks
from standby_rollover_watch import shortlist
import run_cluster_workbench_cycle as cycle_runner


class WorkbenchEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.now = datetime(2026, 12, 2, 0, 0, tzinfo=timezone(timedelta(hours=8)))

    def test_attempts_preserve_failed_zero_update_and_unmeasured_values(self):
        items = [
            dict(id="failed", case="Case one", kind="training", state="terminal", min_updates=2,
                 completed_optimizer_updates=0, slurm_step="100.1", handle="100.1"),
            dict(id="live", case="Case two", kind="training", state="running", slurm_step="100.2"),
            dict(id="plan", case="Case plan", kind="training", state="planned", min_updates=2),
        ]
        rows = builder.experiment_attempts(items, {})
        self.assertEqual(["failed", "live"], [row["id"] for row in rows])
        self.assertEqual((["100.1"], 0), (rows[0]["handles"], rows[0]["completed"]))
        self.assertIsNone(rows[1]["completed"])

    def test_attempts_keep_archived_runs_and_only_claim_explicit_terminal_state(self):
        source = {"href": "attempt.json", "label": "试验原件"}
        previous = dict(area="训练", date="2026-12-01", title="失败对照", detail="卷积失败",
                        source=source, featured=True, analysis="排布无影响", attempt={
                            "state": "terminal", "handles": ["1.2"], "completed": 0, "planned": 0,
                        })
        current = dict(area="训练", date="2026-12-02", title="准备数据", detail="核验 24 张",
                       source={"href": "storage.json", "label": "试验原件"})
        queue = [dict(id="vg", case="VGGT", kind="training", slurm_step="1.3", state="running")]
        rows = builder.experiment_attempts(queue, {}, [previous, current])
        self.assertEqual(["失败对照", "VGGT", "准备数据"], [row["title"] for row in rows])
        self.assertEqual((["1.2"], 0, "排布无影响"), (rows[0]["handles"], rows[0]["completed"], rows[0]["note"]))
        self.assertIsNone(rows[2]["state"])

    def test_resource_gaps_show_only_nodes_without_running_gpu_steps(self):
        running_step = dict(id="1.2", cards=8, standby=False, state="RUNNING")
        queued_step = dict(id="1.3", cards=8, standby=False, state="PENDING")
        snapshot = {"utc": self.now.isoformat(), "parents": {"1": {
            "members": ["f12r3n01", "f12r3n02", "f12r3n03"], "cards": 24,
            "gpu_steps_by_node": {"f12r3n01": [running_step], "f12r3n03": [queued_step]},
            "pending_gpu_steps": [queued_step],
        }}}
        config = {"resource_audit": {"directory": ".", "glob": "audit-*.json", "limit": 1}}
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            (root / "audit-1.json").write_text(json.dumps(dict(
                rc=0, remote_outcome="RESPONSE_OBSERVED", response=snapshot)), encoding="utf-8")
            with patch.object(builder, "ROOT", root), patch.object(builder, "user_held_nodes", return_value={"f12r3n02"}):
                resource = builder.resource_audit(config)
        self.assertEqual(2, resource["uncovered"])
        self.assertEqual([
            {"node": "f12r3n02", "parent": "1", "held": True},
            {"node": "f12r3n03", "parent": "1", "held": False},
        ], resource["uncoveredRows"])
        self.assertEqual([queued_step], resource["pendingRows"])

    def test_recency_requires_observed_time(self):
        self.assertIn("缺少", blocker_state({}, self.now, 24))
        self.assertEqual("近 24 小时有新证据", blocker_state(
            {"last_verified_at": "2026-11-30T16:00:00Z"}, self.now, 24))
        self.assertEqual("未见近 24 小时的新证据", blocker_state(
            {"last_verified_at": "2026-11-30T15:59:59Z"}, self.now, 24))
        with self.assertRaises(ValueError):
            blocker_state({"last_verified_at": "2026-12-02T00:01:00+08:00"}, self.now, 24)

    def test_rejects_time_with_no_offset(self):
        with self.assertRaises(ValueError):
            timestamp("2026-12-02T00:00:00")

    def test_identical_values_do_not_append_history(self):
        rows = changed_history([], {"ready": 0}, self.now)
        self.assertIs(rows, changed_history(rows, {"ready": 0}, self.now+timedelta(hours=1)))
        self.assertEqual(2, len(changed_history(rows, {"ready": 1}, self.now+timedelta(hours=1))))

    def test_numeric_bounds_and_unknown(self):
        self.assertEqual(0, point("2026-12-01", 0, 640, None)["value"])
        for bad in (None, True, -1, 641, float("nan")):
            with self.subTest(value=bad), self.assertRaises(ValueError):
                point("2026-12-01", bad, 640, None)

    def test_real_links_and_path_boundary(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            (root / "核对.json").write_text("{}", encoding="utf-8")
            self.assertIn("%", evidence(root, "核对.json")["href"])
            self.assertIsNone(evidence(root, "missing.json"))
            with self.assertRaises(ValueError):
                evidence(root, "../escape.json")

    def test_embedded_payload_cannot_close_data_element(self):
        value = render('<script type="application/json">@@WORKBENCH_DATA@@</script>',
                       {"label": "</script><b>unsafe</b>"})
        self.assertEqual(1, value.count("</script>"))
        self.assertIn(r"\u003c/script>", value)

    def test_idempotent_file_update(self):
        with tempfile.TemporaryDirectory() as temp:
            file = Path(temp) / "output.txt"
            self.assertTrue(write_atomic(file, "第一次\n"))
            original = file.stat().st_mtime_ns
            self.assertFalse(write_atomic(file, "第一次\n"))
            self.assertEqual(original, file.stat().st_mtime_ns)
            self.assertTrue(write_atomic(file, "第二次\n"))
            self.assertEqual("第二次\n", file.read_text(encoding="utf-8"))

    def test_identifies_cpu_and_dcu_timeout_conflicts_without_claiming_terminal(self):
        handle, label, node, start = "1.2", "admit-test", "test-node", "2026-12-01T00:00:00"
        for resources, prefix in [("cpu=1,node=1", "CPU"), ("cpu=1,gres/dcu=8,node=1", "DCU")]:
            control = dict(Name=label, NodeList=node, State="TIMEOUT", StartTime=start, TRES=resources)
            record = [handle, label, "RUNNING", "0:0", node, resources, start, "Unknown"]
            self.assertEqual(prefix + "_TIMEOUT_ACCOUNTING_OPEN", classify(handle, control, [record]))
            self.assertEqual("ACCOUNTING_IDENTITY_UNRESOLVED", classify(handle, control, [record, record]))
            stale = [*record[:6], "2026-11-01T00:00:00", "Unknown"]
            self.assertEqual("ACCOUNTING_IDENTITY_UNRESOLVED", classify(handle, control, [stale]))

    def test_owned_slurm_snapshot_and_cpu_exclusion(self):
        rows = {
            ("scontrol", "show", "job", "-o", "1"): ["JobId=1 UserId=test(42) NodeList=n[01-02] JobState=RUNNING AllocTRES=gres/dcu=16"],
            ("scontrol", "show", "hostnames", "n[01-02]"): ["n01", "n02"],
            ("scontrol", "show", "step", "-o", "1"): [
                "StepId=1.2 Name=sentinel-1 State=RUNNING NodeList=n[01-02] TRES=cpu=4,gres/dcu=16",
                "StepId=1.3 Name=admit State=TIMEOUT NodeList=n01 TRES=cpu=1"],
        }
        query = lambda *args: rows[args]
        parent = collect("request", ["1"], "gres/dcu", "sentinel-", query=query, observer_uid=42)["parents"]["1"]
        self.assertEqual({"n01", "n02"}, set(parent["gpu_steps_by_node"]))
        self.assertEqual(["1.2"], [item["id"] for item in parent["gpu_steps_by_node"]["n01"]])
        self.assertTrue(parent["gpu_steps_by_node"]["n02"][0]["standby"])
        with self.assertRaises(ValueError):
            collect("request", ["1"], "gres/dcu", "sentinel-", query=query, observer_uid=43)

    def test_routine_cycle_does_not_escalate_success_and_does_preserve_missing_data(self):
        with tempfile.TemporaryDirectory() as directory:
            store = Path(directory)
            scheduled = store / "runtime"
            latest = scheduled / "observation.json"
            absent = {"ok": False, "reason": "COMMAND_FAILED"}
            ok = {"ok": True, "output": None}
            monitor = {"ok": True, "output": {"registered": 1, "observed_active": 1, "events": []}}
            with patch.multiple(cycle_runner, CYCLE=scheduled, LATEST=latest), \
                 patch.object(cycle_runner, "recent_receipt", return_value=None), \
                 patch.object(cycle_runner, "invoke", side_effect=[absent, monitor, ok, ok]):
                result = cycle_runner.cycle(max_age=300, reuse_only=False)
                self.assertEqual("DEGRADED", result["status"])
                self.assertEqual([], result["monitor"]["events"])
                self.assertTrue(result["workbench_verified"])
                self.assertTrue(latest.is_file())

    def test_serialized_cycle_skips_when_another_run_holds_lock(self):
        with tempfile.TemporaryDirectory() as directory:
            store = Path(directory)
            with closing(cycle_runner.sqlite3.connect(store / "cycle-lock.sqlite3")) as lock, lock:
                lock.execute("BEGIN EXCLUSIVE")
                with patch.object(cycle_runner, "CYCLE", store), patch.object(cycle_runner, "invoke") as run:
                    self.assertEqual({"status": "ALREADY_RUNNING"}, cycle_runner.cycle(max_age=300, reuse_only=True))
                    run.assert_not_called()

    def test_only_evidenced_incident_is_preventing_progress(self):
        jobs = [{"id": "one", "state": "ready"}, {"id": "two", "state": "blocked"},
                {"id": "three", "state": "reconcile"}]
        old_blocker = {"id": "one", "phase": "blocked", "reason": "old",
                       "action": "old repair", "source": "x.json"}
        current = {"id": "three", "phase": "blocked", "reason": "exact failure",
                   "action": "inspect original input", "source": "x.json", "user_action": "confirm file"}
        material = pending_tasks(jobs, [old_blocker, current], lambda path: path)
        states = {row["id"]: row["phase"] for row in material}
        self.assertEqual({"one": "queue", "two": "prepare", "three": "blocked"}, states)
        self.assertEqual("three", material[0]["id"])
        with self.assertRaises(ValueError):
            pending_tasks(jobs, [current], lambda _: None)

    def test_scheduler_deadline_uses_parent_end_and_rejects_unknown(self):
        self.assertEqual("2026-12-01T18:00:00+00:00", step_deadline(
            "2026-12-01T16:00:00", "03:20:00", "2026-12-01T18:00:00"))
        self.assertIsNone(step_deadline("2026-12-01T16:00:00", "UNLIMITED", "Unknown"))

    def test_rollover_observation_preserves_occupied_and_held_nodes(self):
        def step(i, standby=True):
            return dict(id=f"1.{i}", label="registered", state="RUNNING", standby=standby,
                        deadline="2026-12-01T18:10:00+00:00")

        members = ["n1", "n2", "n3", "n4"]
        original = {"n1": [step(1)], "n2": [step(2)], "n3": [step(3)], "n4": [step(4)]}
        latest = {"n3": [step(5, standby=False)], "n4": [step(4)]}
        data = lambda at, rows: {"utc": at, "parents": {"1": {"members": members, "gpu_steps_by_node": rows}}}
        prior = data("2026-12-01T17:50:00+00:00", original)
        current = data("2026-12-01T18:00:00+00:00", latest)
        report = shortlist(current, prior, {"n2"})
        self.assertEqual(["n1"], [r["node"] for r in report["needs_original"]])
        self.assertEqual(["n4"], [r["node"] for r in report["upcoming"]])
        self.assertEqual([], shortlist(data("2026-12-01T18:30:00+00:00", latest), prior, set())["needs_original"])

    def test_rollover_retains_original_across_empty_observations(self):
        def review(at, rows):
            return {"utc": at, "parents": {"1": {"members": ["n1", "n2", "n3"], "gpu_steps_by_node": rows}}}

        def step(identifier, standby):
            return [dict(id=identifier, label="registered", state="RUNNING", standby=standby)]

        original = review("2026-12-01T17:50:00+00:00", {
            "n1": step("1.1", True), "n2": step("1.2", True), "n3": step("1.3", True),
        })
        replaced = review("2026-12-01T17:55:00+00:00", {"n2": step("1.4", False)})
        previous = review("2026-12-01T18:00:00+00:00", {})
        current = review("2026-12-01T18:05:00+00:00", {})
        report = shortlist(current, previous, {"n3"}, earlier=(replaced, original))
        self.assertEqual([("n1", "1.1")], [(row["node"], row["id"]) for row in report["needs_original"]])


if __name__ == "__main__":
    unittest.main()
