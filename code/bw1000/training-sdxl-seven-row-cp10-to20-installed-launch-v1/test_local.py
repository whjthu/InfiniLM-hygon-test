"""Verify the installed owner handoff contract without any scheduler calls."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import launch_from_stage as bridge
import pack

ROOT = pack.CHECKOUT
CARRIER = ROOT / "local-only/reserve-sdxl-gemma-current-slurm-and-original-bindings-93d380aa31d24e838737de4e11ec0a3f.json"
NOW = bridge.epoch("2026-11-30T09:11:30")
REQUEST, WIRE, PUB = "1" * 32, "2" * 32, "3" * 40


class Checks(unittest.TestCase):
    def setUp(self):
        raw = CARRIER.read_bytes()
        self.assertEqual(sha256(raw).hexdigest(), "b90fe91463de136190f1b1959f13c2776e8ccdea5611c250ef685e088ff7ccd9")
        doc = json.loads(raw)
        self.assertTrue(doc["authority_verified"])
        self.assertEqual(doc["response"]["latest"][bridge.NODE][-1], bridge.VACANT_HOLDER)
        self.bound = [bridge.ORIGINAL_GPU, bridge.VACANT_HOLDER]
        self.accounting = [*self.bound, bridge.OBSERVER.copy()]
        self.queue = []
        self.control = []

    def scheduler(self, cmd):
        if cmd[:3] == ["scontrol", "show", "job"]:
            return (f"JobId={cmd[3]} JobState=RUNNING UserId=owner(154459) NumNodes=40 "
                    f"NodeList={'n-alpha' if cmd[3] == '1103606' else 'n-beta'} EndTime=2099-01-01T00:00:00")
        if cmd[:3] == ["scontrol", "show", "hostnames"]:
            if cmd[3] == "n-alpha":
                return "\n".join(["f13r1n19", *(f"f13r1n{i}" for i in range(20, 59))])
            if cmd[3] == "n-beta":
                return "\n".join(f"f13r2n{i}" for i in range(20, 60))
            if cmd[3] == bridge.OBSERVER[5]:
                return "\n".join(["f13r1n19", *(f"f13r1n{i}" for i in range(20, 58))])
        if cmd[:3] == ["scontrol", "show", "step"]:
            return "\n".join(self.control)
        if cmd[0] == "squeue":
            return "\n".join(self.queue)
        if cmd[0] == "sacct":
            source = self.bound if "," in cmd[3] else self.accounting
            return "\n".join("|".join(row) for row in source)
        raise AssertionError(cmd)

    def live(self):
        return bridge.live(REQUEST, lambda: NOW, self.scheduler)

    def test_actual_old_claim_and_native_owner_abi(self):
        original = pack.OLD.read_bytes()
        self.assertEqual(bridge.hash_bytes(original), bridge.OLD_CLAIM)
        self.assertEqual(bridge.ROSTERS["ordinary_roster"], bridge.hash_bytes(pack.ORDINARY.read_bytes()))
        ticket = bridge.owner_ticket(json.loads(original), {"request": REQUEST, "transport_request": WIRE},
                                     {key: "f" * 64 for key in bridge.SOURCE})
        self.assertEqual((ticket["parent"], ticket["node"], ticket["planned_updates"], ticket["resume_from"]),
                         ("1103606", "f13r1n19", 10, 10))
        self.assertEqual(ticket["resources"], bridge.RESOURCES)
        self.assertEqual(ticket["root_pre_post"], bridge.PRE_POST)
        self.assertEqual(ticket["transport"], WIRE)

    def test_initial_live_controller_and_both_scheduler_views(self):
        self.assertTrue(self.live()["measured_empty"])
        self.queue.append("1103606.6061|" + bridge.NODE)
        with self.assertRaisesRegex(ValueError, "TARGET_SQUEUE"):
            self.live()
        self.queue.clear()
        self.control.append(f"StepId=1103606.6061 NodeList={bridge.NODE} State=RUNNING")
        with self.assertRaisesRegex(ValueError, "TARGET_CONTROLLER"):
            self.live()

    def test_later_gpu_and_phase_replay_rejected(self):
        later = ["1103606.6061", "later", "COMPLETED", "0:0", "1", bridge.NODE,
                 "cpu=8,gres/dcu=1,mem=64000M,node=1", "2026-11-30T09:03:00", "2026-11-30T09:03:01"]
        self.accounting.append(later)
        with self.assertRaisesRegex(ValueError, "LATER_GPU"):
            self.live()
        later[6] = "cpu=2,mem=2G,node=1"
        self.assertTrue(self.live()["measured_empty"])
        later[1] = "sdxl-seven-cp10to20-" + REQUEST[:12] + "-rootpre"
        with self.assertRaisesRegex(ValueError, "EXISTING_TRAINING"):
            self.live()

    def test_reject_changed_or_unaccounted_fleet_observer(self):
        self.accounting[-1][6] = "cpu=39,gres/dcu=1,mem=9984M,node=39"
        with self.assertRaisesRegex(ValueError, "EXACT_CLOSED_ORIGINAL_ZERO_GRES_FLEET_OBSERVER"):
            self.live()
        self.accounting.pop()
        with self.assertRaisesRegex(ValueError, "EXACT_CLOSED_ORIGINAL_ZERO_GRES_FLEET_OBSERVER"):
            self.live()

    def test_unknown_late_location_and_wrong_former_terminal_reject(self):
        later = ["1103606.6061", "later", "COMPLETED", "0:0", "1", "Unknown",
                 "cpu=2,mem=2G,node=1", "2026-11-30T09:03:00", "2026-11-30T09:03:01"]
        self.accounting.append(later)
        with self.assertRaisesRegex(ValueError, "NUMBERED_NODE"):
            self.live()
        self.accounting.pop()
        self.bound.pop()
        with self.assertRaisesRegex(ValueError, "NATURAL_TERMINAL"):
            self.live()

    def test_pack_rejects_before_approval(self):
        with self.assertRaisesRegex(ValueError, "AUTHORIZATION"):
            pack.make(REQUEST, WIRE, PUB, b"", b"", authorized=False, now=lambda: NOW)

    def test_authenticated_grant_expiry_scope_and_rosters(self):
        user = (ROOT / "coordination/training/user-slurm-node-holds.json").read_bytes()
        infiniops = (ROOT / "coordination/training/infiniops-slurm-node-hold.json").read_bytes()
        payload = pack.make(REQUEST, WIRE, PUB, user, infiniops, authorized=True, now=lambda: NOW)
        old, grant = bridge.claim_inputs(payload, NOW)
        self.assertTrue(grant["no_signal"])
        ticket = bridge.owner_ticket(old, grant, {})
        self.assertEqual(ticket["user_hold"], bridge.hash_bytes(user))
        self.assertNotEqual(ticket["user_hold"], old["user_hold"])
        with self.assertRaisesRegex(ValueError, "NATURAL_VACANCY"):
            bridge.claim_inputs(payload, NOW + 66)
        replay = deepcopy(payload)
        replay["user_hold"] = replay["infiniops_hold"]
        with self.assertRaisesRegex(ValueError, "PROTECTION_ROSTER"):
            bridge.claim_inputs(replay, NOW)


if __name__ == "__main__":
    unittest.main()
