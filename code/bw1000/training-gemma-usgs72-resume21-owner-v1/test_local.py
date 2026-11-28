"""Isolated local tests for original source and scope contracts."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

HERE = Path(__file__).resolve().parent
spec = spec_from_file_location("resume21_owner_test", HERE / "owner.py")
owner = module_from_spec(spec)
spec.loader.exec_module(owner)
REQUEST = "1cbe3d300f234970bca7233aeffb6db6"
PCIS = [f"0000:{bus:02x}:00.0" for bus in range(8)]


def original_plan():
    old = HERE.parent / "training-gemma-usgs72-fresh-initial-domain25-v1"
    light = owner.load_light(HERE.parent / "training-gemma-usgs72-resume21-light-witness-v1")
    return light.plan(old / "resumed-plan.json", REQUEST, 32592)


class TestLocal(unittest.TestCase):
    def test_frozen_real_plan(self):
        value = original_plan()
        self.assertEqual((value["native_skip"], value["world_size"], value["nominal_max_steps"],
                          value["stop_after_update"], value["forwards_per_rank_planned"]), (80, 8, 25, 21, 4))
        self.assertEqual(value["environment_overrides"]["MASTER_PORT"], "32592")
        self.assertEqual(value["framework"], "/" + (owner.scope(REQUEST) / "framework").as_posix().lstrip("/"))
        self.assertEqual(value["command"][value["command"].index("--resume_only_model") + 1], "false")

    def test_live_guard(self):
        run = dict(request=REQUEST, boot_id="boot", port=32592, pci=PCIS)
        pre = dict(request_id=REQUEST, phase="pre", node=owner.NODE, step="1103606.7000", pci=PCIS,
                   monotonic_ns=100, kfd_holder_count=0, full_fd_inventory_performed=True,
                   boot_id="boot", master_port=32592, master_port_available=True)
        self.assertEqual(owner.physical(pre, run, "pre", now_ns=120), pre["step"])
        for change in (dict(step="1194900.7000"), dict(boot_id="other"), dict(master_port_available=False),
                       dict(kfd_holder_count=1), dict(full_fd_inventory_performed=False), dict(monotonic_ns=130)):
            with self.assertRaises(ValueError):
                owner.physical(dict(pre, **change), run, "pre", now_ns=120)
        with self.assertRaises(ValueError):
            owner.physical(pre, run, "pre", now_ns=owner.ADMISSION_NS + 101)

    def test_accounting(self):
        resources = "cpu=2,mem=8G,node=1"
        roles = ["stage", "pre", "gpu", "post"]
        raw_gpu = "cpu=64,gres/dcu=8,mem=224000M,node=1"
        rows = [[f"1103606.{7000 + i}", role, "COMPLETED", "0:0", "1", owner.NODE,
                 raw_gpu if role == "gpu" else resources, f"2026-11-28T00:00:{2*i:02d}",
                 f"2026-11-28T00:00:{2*i+1:02d}"] for i, role in enumerate(roles)]
        roles = [(row[1], row[0], [dict(part.split("=") for part in row[6].split(","))]) for row in rows]
        owner.accounting(rows, roles[1:], roles[0])
        forged = [list(row) for row in rows]
        forged[2][6] = raw_gpu.replace("gres/dcu=8", "gres/dcu=7")
        with self.assertRaisesRegex(ValueError, "EXACT_TERMINAL_AND_PHASE_TRES"):
            owner.accounting(forged, roles[1:], roles[0])
        duplicated = [list(row) for row in rows]
        duplicated[3][6] += ",node=1"
        with self.assertRaisesRegex(ValueError, "EXACT_TERMINAL_AND_PHASE_TRES"):
            owner.accounting(duplicated, roles[1:], roles[0])

    def test_exact_file_and_frozen_original_gate_rules(self):
        with TemporaryDirectory() as tmp:
            member = Path(tmp).resolve() / "allowed"
            member.write_bytes(b"")
            owner.match_file(member, dict(bytes=0, SHA256=owner.digest(b"")))
            expected = dict(bytes=3, SHA256=owner.digest(b"abc"))
            member.write_bytes(b"abc")
            owner.match_file(member, expected, keep=False)
            member.write_bytes(b"abd")
            with self.assertRaisesRegex(ValueError, "EXACT_SOURCE_LENGTH_HASH_IDENTITY"):
                owner.match_file(member, expected, keep=False)
        gate = dict(request_id=owner.ORIGINAL_TRAINING, passed=True, independent_passed=True,
                    accounting_C0=True, owned_cleanup_passed=True, arm="continuous", actual_updates=25,
                    ranks_completed=8, microbatches_per_rank=100, checkpoint20_files=dict.fromkeys(owner.CP20_NAMES))
        self.assertEqual(len(owner.checkpoint_gate(gate)), 14)
        for key, value in dict(actual_updates=24, ranks_completed=7, owned_cleanup_passed=False,
                               checkpoint20_files={"adapter_config.json": None}).items():
            with self.assertRaises(ValueError):
                owner.checkpoint_gate(dict(gate, **{key: value}))

    def test_derived_framework_real_deltas(self):
        old = HERE.parent / "training-gemma-usgs72-fresh-initial-domain25-v1"
        light = owner.load_light(HERE.parent / "training-gemma-usgs72-resume21-light-witness-v1")
        candidates = list((HERE.parent / "training-minicpm-forward-entry-state-CPU-v1").rglob("forward_context_state.py"))
        self.assertEqual(len(candidates), 1)
        context = candidates[0]
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "overlay"
            pins = light.overlay(old / "overlay", context, out)
            self.assertEqual(set(pins), owner.OVERLAY)
            native = (out / light.RESUME).read_text(encoding="utf-8")
            self.assertIn("diagnostic_stop_step=21, lightweight_first_tail=True", native)
            self.assertIn("expected_batches_to_skip_in_resumed_epoch", native)


if __name__ == "__main__":
    unittest.main()
