"""Test the rendered keeper against exact authority and scheduler-role boundaries."""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace as NS
import json
import stat
import unittest
from unittest.mock import patch

import render

package = render.files()
k = NS()
scope = {"__file__": str(Path(__file__).resolve()), "__name__": "rendered_v6_keeper"}
exec(compile(package["keeper.py"], "keeper.py", "exec"), scope)
k = scope

WAVE = "b" * 32
REQUEST = k["V6_SCOPE"]
POST_REQUEST = "c" * 32
NODE, PARENT, PORT = k["NODE"], k["PARENT"], 49353
STAGE = k["V6_STAGE_ROW"]
PIN = {key: sha256(key.encode()).hexdigest() for key in ("expected", "worker", "terminal", "submission", "ticket")}
LABEL = f"training80-dcu-standby-{WAVE[:12]}-{NODE}"
HOLDER = ["1103606.5975", LABEL, "COMPLETED", "0:0", "120", NODE,
          "cpu=8,gres/dcu=8,mem=16G,node=1", "2026-11-30T06:49:00", "2026-11-30T06:51:00"]
POST = ["1103606.5981", "gemma-independent-release", "COMPLETED", "0:0", "2", NODE,
        "cpu=2,mem=8G,node=1", "2026-11-30T06:52:00", "2026-11-30T06:52:02"]
PRE = ["1103606.5982", "gemma-usgs72-resume21-14e39eff7c60-pre", "COMPLETED", "0:0", "1", NODE,
       "cpu=2,mem=8G,node=1", "2026-11-30T06:52:03", "2026-11-30T06:52:04"]
NOW = k["utc"]("2026-11-30T06:52:10")
EMPTY = k["EMPTY"]
PCI = [f"0000:{index:02x}:00.0" for index in range(8)]


def phase_terminal(row):
    return row[2] in ("COMPLETED", "FAILED")


class FakeOwner:
    def __init__(self):
        start, end = k["utc"](HOLDER[7]), k["utc"](HOLDER[8])
        self.receipts = {
            "submission-receipt.json": ("submission", {"request": WAVE, "synthetic": True,
                "submit_records": [{"node": NODE, "parent": PARENT, "label": LABEL, "worker_seconds": 120}]}),
            "expected.json": ("expected", dict(request=WAVE, node=NODE, parent=PARENT, label=LABEL, seconds=120, pci=PCI)),
            "worker.json": ("worker", dict(node=NODE, step=HOLDER[0], synthetic=True, worker_pid=42, epoch=start, pci=PCI)),
            "terminal.json": ("terminal", dict(node=NODE, step=HOLDER[0], state="WORKER_RETURNED", epoch=end)),
        }

    def canonical(self, path, mode):
        assert mode(stat.S_IFREG | 0o600)
        return NS(st_mode=stat.S_IFREG | 0o600, st_uid=k["UID"])

    def document(self, path, pin, cap):
        key, value = self.receipts[path.name]
        if pin != PIN[key]:
            raise ValueError("FIXTURE_WRONG_BYTE_PIN")
        return value

    @staticmethod
    def physical(value, shape, phase):
        k["need"](value["request_id"] == shape["request"] and phase == value["phase"] and
                  value["pci"] == shape["pci"] and value["master_port"] == shape["port"] and
                  value["kfd_holder_count"] == 0 and value["full_fd_inventory_performed"] is True,
                  "FIXTURE_PHYSICAL_REJECTED")
        return value["step"]


class Checks(unittest.TestCase):
    def setUp(self):
        k.update(REQUEST=REQUEST, STAGE_SHA=k["V6_STAGE"], STAGE_ROW=STAGE, PREFLIGHT_SHA=k["V6_PREVIEW"], PORT=PORT,
                 LABEL="gemma-usgs72-resume21-14e39eff7c60")
        self.owner = FakeOwner()
        self.release = dict(custody_kind=EMPTY, request=REQUEST, node=NODE, parent=PARENT, standby_request=WAVE,
                            holder_row=HOLDER, post_row=POST, holder_owner_SHA256=PIN["expected"], known_zero_GRES_rows=[STAGE],
                            post_physical=dict(request_id=POST_REQUEST, phase="post", step=POST[0], boot_id="actual-boot",
                                               pci=PCI, master_port=PORT, kfd_holder_count=0, full_fd_inventory_performed=True),
                            stage_SHA256=k["V6_STAGE"], preflight_SHA256=k["V6_PREVIEW"], no_incumbent_signal=True,
                            authenticated_original_holder=True, independent_observer=True, observation_request=POST_REQUEST,
                            original_standby_SHA256={key: value for key, value in PIN.items() if key != "ticket"})
        self.grant = dict(custody_kind=EMPTY, bound_holder_step=HOLDER[0], holder_owner_SHA256=PIN["expected"],
                          holder_worker_SHA256=PIN["worker"], holder_terminal_SHA256=PIN["terminal"],
                          holder_release_SHA256=PIN["ticket"])
        self.static = {"installed_epoch": k["utc"](STAGE[8]) + 2}
        self.parent = [PARENT, "alloc", "RUNNING", "0:0", "0", NODE, "", "", ""]
        self.accounting = [self.parent, HOLDER, STAGE, POST]
        self.control, self.queue = [], []
        self.base = NS(contract=NS(parse_step_membership=lambda raw: [line.split("|") for line in raw.splitlines()],
                                   allocated=lambda raw: int(k["tres"](raw).get("gres/dcu", "0"))),
                       slurm_accounting=NS(TERMINAL={"COMPLETED"}, is_terminal=phase_terminal))
        self.controller = NS(rows=lambda clock: self.accounting)
        self.clock = NS(left=lambda *args: 150)

    def select(self, now=NOW):
        return k["select_release"](self.release, self.grant, self.owner, PORT, phase_terminal, now, self.static)

    def query(self, argv, _clock):
        if argv[:3] == ["scontrol", "show", "job"]:
            return f"JobId={PARENT} JobState=RUNNING UserId=owner({k['UID']}) NodeList={NODE} EndTime=2099-01-01T00:00:00"
        if argv[:3] == ["scontrol", "show", "step"]:
            return "\n".join(self.control)
        if argv[0] == "squeue":
            return "\n".join(self.queue)
        raise AssertionError(argv)

    def site(self, allowed=None):
        return k["admission_site"](self.clock, self.controller, self.base, HOLDER, POST, allowed, self.query,
                                   self.release, {"custody_kind": EMPTY})

    def test_natural_original_files_and_both_censuses(self):
        holder, post, shape, provenance = self.select()
        self.assertEqual([holder, post], [HOLDER, POST])
        self.assertEqual(shape["request"], REQUEST)
        self.assertEqual(provenance, dict(custody_kind=EMPTY, holder_terminal_SHA256=PIN["terminal"]))
        self.site()
        self.accounting.append(PRE)
        self.site(PRE)

    def test_vacancy_evidence_without_fake_reaping(self):
        row = POST.copy()
        row[1] = "gemma-resume21-vacancy-" + POST_REQUEST[:12]
        row[6] = "cpu=2,mem=2G,node=1"
        self.release["post_row"] = row
        native = self.release["post_physical"]
        native.update(phase="pre", custody_observation_kind="EMPTY_NODE_AFTER_ORIGINAL_TERMINAL",
                      original_holder_step=HOLDER[0], original_holder_live_PIDs=[],
                      original_holder_terminal_SHA256=PIN["terminal"])
        self.assertEqual(self.select()[1], row)
        native["original_holder_live_PIDs"] = [42]
        with self.assertRaisesRegex(ValueError, "FORMER_SCOPE"):
            self.select()
        native["original_holder_live_PIDs"] = []
        native["held_reaped"] = True
        with self.assertRaisesRegex(ValueError, "FORMER_SCOPE"):
            self.select()
    def test_wrong_worker_pin_or_early_return(self):
        self.grant["holder_worker_SHA256"] = "a" * 64
        with self.assertRaisesRegex(ValueError, "GRANT"):
            self.select()
        self.grant["holder_worker_SHA256"] = PIN["worker"]
        self.owner.receipts["terminal.json"][1]["epoch"] -= 1
        with self.assertRaisesRegex(ValueError, "WORKER_DEADLINE"):
            self.select()

    def test_live_or_signal_does_not_pass_natural_type(self):
        self.release["holder_observed_running_row"] = HOLDER
        with self.assertRaisesRegex(ValueError, "NO_SIGNAL"):
            self.select()
        del self.release["holder_observed_running_row"]
        self.release["no_incumbent_signal"] = False
        with self.assertRaisesRegex(ValueError, "NO_SIGNAL"):
            self.select()

    def test_missing_known_stage_and_stale_post_rejected(self):
        self.release["known_zero_GRES_rows"] = []
        with self.assertRaisesRegex(ValueError, "RECENT_INDEPENDENT_POST"):
            self.select()
        self.release["known_zero_GRES_rows"] = [STAGE]
        with self.assertRaisesRegex(ValueError, "RECENT_INDEPENDENT_POST"):
            self.select(NOW + 301)

    def test_archived_5976_failed_zero_row_preserved_but_other_failed_refused(self):
        old = STAGE.copy()
        old[0:4] = ["1103606.5976", "historical-stage-failure", "FAILED", "2:0"]
        self.release["known_zero_GRES_rows"].append(old)
        self.assertEqual(self.select()[0], HOLDER)
        self.accounting.append(old)
        self.site()
        old[0] = "1103606.5977"
        with self.assertRaisesRegex(ValueError, "ATTESTED"):
            self.select()
    def test_new_even_terminal_and_changed_tres_rejected(self):
        self.accounting.append(PRE.copy())
        with self.assertRaises(ValueError):
            self.site()
        self.accounting.pop()
        later = PRE.copy()
        later[1] = "another-cpu-step"
        self.accounting.append(later)
        with self.assertRaisesRegex(ValueError, "UNATTESTED"):
            self.site()
        self.accounting.pop()
        self.accounting[2] = STAGE[:6] + ["cpu=1,mem=8G,node=1", *STAGE[7:]]
        with self.assertRaisesRegex(ValueError, "UNATTESTED"):
            self.site()

    def test_squeue_and_controller_are_independent(self):
        self.queue.append(f"{PARENT}.5983|{NODE}")
        with self.assertRaisesRegex(ValueError, "SQUEUE"):
            self.site()
        self.queue.clear()
        self.control.append(f"StepId={PARENT}.5983 NodeList={NODE} State=COMPLETED")
        with self.assertRaisesRegex(ValueError, "CONTROLLER_NO_NEW"):
            self.site()

    def test_frozen_v5_preparation_and_legacy_path_are_retained(self):
        v5 = render.import_original().deployment()
        self.assertEqual(package["prepare.py"], v5["prepare.py"])
        self.assertEqual(package["HANDOFF.md"], v5["HANDOFF.md"])
        self.release.pop("custody_kind")
        live = dict(holder_live_witness_SHA256="d" * 64)
        self.static["installed_epoch"] = k["utc"](HOLDER[8])
        with patch.dict(k, verify_holder_witness=lambda *args: None):
            _, _, _, proof = k["select_release"](self.release, live, self.owner, PORT, phase_terminal, NOW, self.static)
        self.assertEqual(proof["custody_kind"], k["LIVE"])

    def test_independent_terminal_reopens_exact_typed_ticket(self):
        self.owner.receipts["empty-custody.json"] = ("ticket", self.release)
        data = {**self.grant, "epoch": NOW}
        run = {**data, "boot_id": "actual-boot", "pci": PCI, "port": PORT}
        with patch.dict(k, static_proof=lambda _owner: self.static,
                        accounting=lambda *args, **kwargs: [HOLDER, STAGE, POST]):
            self.assertEqual(k["read_custody"](data, run, Path("."), self.owner, self.clock, self.base, None), EMPTY)
            run["holder_terminal_SHA256"] = "e" * 64
            with self.assertRaisesRegex(ValueError, "PROVENANCE"):
                k["read_custody"](data, run, Path("."), self.owner, self.clock, self.base, None)


if __name__ == "__main__":
    unittest.main()
