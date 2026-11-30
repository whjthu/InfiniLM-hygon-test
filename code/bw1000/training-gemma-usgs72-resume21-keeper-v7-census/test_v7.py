"""Exercise rendered V7 custody and census gates with the real archived rows."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import render


source = render.files()
k = {"__file__": str(Path(__file__).resolve()), "__name__": "checked_v7_keeper"}
exec(compile(source["keeper.py"], "keeper.py", "exec"), k)

NODE = k["NODE"]
PARENT = k["PARENT"]
MONITOR, PRIOR = render.historical_rows()
HOLDER = ["1103606.5856", "training80-dcu-standby-d79f546d01e4-f13r1n12", "COMPLETED", "0:0", "10811",
          NODE, "cpu=8,gres/dcu=8,mem=16G,node=1", "2026-11-30T02:41:35", "2026-11-30T05:41:46"]
FRESH = ["1103606.6046", "gemma-resume21-vacancy-cccccccccccc", "COMPLETED", "0:0", "0",
         NODE, "cpu=2,mem=2G,node=1", "2026-11-30T09:25:00", "2026-11-30T09:25:00"]
PRE = ["1103606.6047", "gemma-usgs72-resume21-14e39eff7c60-pre", "COMPLETED", "0:0", "0",
       NODE, "cpu=2,mem=8G,node=1", "2026-11-30T09:25:01", "2026-11-30T09:25:01"]
FUTURE_CLOCK = k["utc"]("2026-11-30T09:25:10")
ALLOCATION = [PARENT, "alloc", "RUNNING", "0:0", "0", NODE, "", "", ""]


class V7(unittest.TestCase):
    def setUp(self):
        self.release = {"previous_V6_pre_intent_failure": deepcopy(k["V7_PRE_INTENT_FAILURE"]),
                        "known_zero_GRES_rows": deepcopy([MONITOR, PRIOR]), "observation_request": "c" * 32}
        self.grant = {"previous_V6_pre_intent_failure": deepcopy(k["V7_PRE_INTENT_FAILURE"]),
                      "dispatch_request": "d" * 32}
        self.rows = deepcopy([ALLOCATION, HOLDER, MONITOR, PRIOR, FRESH])
        self.controller = SimpleNamespace(rows=lambda clock: self.rows)
        self.base = SimpleNamespace(contract=SimpleNamespace(parse_step_membership=lambda raw: [r.split("|") for r in raw.splitlines()],
            allocated=lambda raw: int(k["tres"](raw).get("gres/dcu", 0))),
            slurm_accounting=SimpleNamespace(TERMINAL={"COMPLETED", "FAILED"},
                                    is_terminal=lambda row: row[2] in {"COMPLETED", "FAILED"}))
        self.clock = SimpleNamespace(left=lambda *args: 40)
        self.members = [NODE, *(f"f13r2n{i:02d}" for i in range(1, 39))]
        self.control = []
        self.queue = []
        k["LABEL"] = "gemma-usgs72-resume21-14e39eff7c60"

    def query(self, argv, clock):
        if argv[:3] == ["scontrol", "show", "job"]:
            return f"JobId={PARENT} JobState=RUNNING UserId=owner({k['UID']}) NodeList={NODE} EndTime=2099-01-01T00:00:00"
        if argv[:3] == ["scontrol", "show", "step"]:
            return "\n".join(self.control)
        if argv[:3] == ["scontrol", "show", "hostnames"]:
            return "\n".join(self.members)
        if argv[0] == "squeue":
            return "\n".join(self.queue)
        raise AssertionError(argv)

    def site(self, pre=None):
        with patch.object(k["time"], "time", return_value=FUTURE_CLOCK):
            return k["admission_site"](self.clock, self.controller, self.base, HOLDER, FRESH, pre, self.query,
                                       self.release, {"custody_kind": k["EMPTY"]})

    def test_actual_whitelist_and_original_manifest_unchanged(self):
        self.assertEqual(k["V7_MONITOR"], MONITOR)
        self.assertEqual(k["V7_PRIOR_VACANCY"], PRIOR)
        self.assertEqual(MONITOR[6], "cpu=39,mem=9984M,node=39")
        self.assertEqual(PRIOR[1], "gemma-resume21-vacancy-2b065189fc82")
        self.assertFalse(k["v7_known_role"](MONITOR[:6]+["cpu=39,mem=9985M,node=39"]+MONITOR[7:]))
        self.assertFalse(k["v7_known_role"](PRIOR[:1]+["unrelated"]+PRIOR[2:]))
        self.assertEqual(source["prepare.py"], render.previous_files()["prepare.py"])

    def test_exact_census_two_passes_and_late_alien_step(self):
        self.site()
        self.rows.append(PRE.copy())
        self.site(PRE)
        self.rows[2][6] = "cpu=39,mem=9985M,node=39"
        with self.assertRaisesRegex(ValueError, "ONLY_ORIGINAL"):
            self.site(PRE)
        self.rows[2] = MONITOR.copy()
        self.rows.append(["1103606.6048", "unrelated", *MONITOR[2:]])
        with self.assertRaisesRegex(ValueError, "ONLY_ORIGINAL"):
            self.site(PRE)

    def test_missing_prior_vacancy_wrong_partition_and_running_rejected(self):
        self.rows.pop(3)
        with self.assertRaisesRegex(ValueError, "ATTESTED_ROWS_PRESENT"):
            self.site()
        self.rows.insert(3, PRIOR.copy())
        self.members.pop()
        with self.assertRaisesRegex(ValueError, "ONLY_ORIGINAL"):
            self.site()
        self.members.append("f13r2n38")
        self.queue.append(f"{MONITOR[0]}|{MONITOR[5]}")
        with self.assertRaisesRegex(ValueError, "SQUEUE"):
            self.site()

    def test_controller_retained_only_exact_terminal_observer(self):
        self.control.append(f"StepId={MONITOR[0]} Name={MONITOR[1]} State=COMPLETED NodeList={MONITOR[5]} TRES={MONITOR[6]}")
        self.site()
        self.control[0] = self.control[0].replace("mem=9984M", "mem=9985M")
        with self.assertRaisesRegex(ValueError, "TERMINAL_39_NODE_CONTROLLER"):
            self.site()

    def test_new_observation_and_pre_failure_provenance_required(self):
        k["v7_predecessor"](self.release, self.grant, FRESH)
        with self.assertRaisesRegex(ValueError, "V6_PRE_INTENT"):
            k["v7_predecessor"](self.release, self.grant, PRIOR)
        self.grant["dispatch_request"] = k["V7_PRIOR_V6_ATTEMPT"]
        with self.assertRaisesRegex(ValueError, "V6_PRE_INTENT"):
            k["v7_predecessor"](self.release, self.grant, FRESH)
        self.grant["dispatch_request"] = "d" * 32
        self.release["previous_V6_pre_intent_failure"]["failed_before_authority"] = False
        with self.assertRaisesRegex(ValueError, "V6_PRE_INTENT"):
            k["v7_predecessor"](self.release, self.grant, FRESH)

    def test_no_existing_gpu_trial_artifact(self):
        with tempfile.TemporaryDirectory() as temp, patch.dict(k, ROOT=Path(temp)):
            value = {"custody_kind": k["EMPTY"]}
            k["v7_unused_gpu_scope"](value)
            (Path(temp) / "authority").mkdir()
            with self.assertRaisesRegex(ValueError, "WITHOUT_PRIOR_NATIVE_ATTEMPT"):
                k["v7_unused_gpu_scope"](value)


if __name__ == "__main__":
    unittest.main()
