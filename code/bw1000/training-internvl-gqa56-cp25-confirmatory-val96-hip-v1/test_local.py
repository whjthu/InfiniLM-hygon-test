"""Offline coverage for rendered admission and failed-output denominators."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main, mock
import importlib
import json
import os
import sys

import render

REQUEST = "505b264084ba4fb8a44fed0b44fd9425"


class SourceTests(TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        sources = render.render(REQUEST)
        for name, raw in sources.items():
            (self.root / name).write_bytes(raw)
        sys.path.insert(0, str(self.root))
        self.addCleanup(sys.path.remove, str(self.root))
        for name in sources:
            self.addCleanup(sys.modules.pop, name.removesuffix(".py"), None)
        self.run = importlib.import_module("internvl_gqa_val96_run")
        self.native = self.run.native

    def test_new_render_and_prior_replay(self):
        self.assertEqual(self.run.REQUEST, REQUEST)
        self.assertNotIn("scancel", Path(self.run.__file__).read_text(encoding="utf-8"))
        self.assertEqual(len({slot for rank in range(8) for slot in self.native.rank_slots(rank, 8)}), 96)
        self.assertEqual(self.run.CPU_ROW[0], "1103606.5378")
        self.assertEqual(self.native.INPUT_SHA, "b28894645f035dda3ccaeb27e6cfa606c7dfc3bbcbaf657d4c79d0f5f93eba38")
        with self.assertRaisesRegex(ValueError, "Fresh request"):
            render.render("8a65a847659c47c497ebd8e1508a958b")

    def test_actual_schema_and_inventory_pin_is_required(self):
        adapter = {name: {"bytes": 20, "SHA256": "a" * 64}
                   for name in ("adapter_config.json", "adapter_model.safetensors")}
        names = {**adapter, **{str(num): {} for num in range(15)}}
        raw = json.dumps({"step": 25, "native_schedule_steps": 25, "files": names}).encode()
        path = self.root / "inventory.json"
        path.write_bytes(raw)
        with mock.patch.object(os, "statvfs", create=True) as statvfs, mock.patch.object(
                os, "ST_RDONLY", 1, create=True), mock.patch.object(
                self.native, "INVENTORY_SHA", sha256(raw).hexdigest()):
            statvfs.return_value.f_flag = 1
            self.assertEqual(set(self.native.adapter_pins(path)), set(adapter))
            path.write_bytes(raw + b" ")
            with self.assertRaisesRegex(ValueError, "Hash differs"):
                self.native.adapter_pins(path)
            statvfs.return_value.f_flag = 0
            with self.assertRaisesRegex(ValueError, "read-only"):
                self.native.adapter_pins(path)

    def test_partial_and_wrong_rank_denom(self):
        data = self.run.data
        step = "1103606.1122"
        with mock.patch.object(self.run, "WORK", self.root):
            d0 = self.root / "rank-0"
            d0.mkdir()
            data.write(d0 / "device.json", data.encode({"request": REQUEST, "step": step, "rank": 0}))
            data.write(d0 / "base-001.json", data.encode({"slot": 1, "status": "eos", "text": "private"}))
            d1 = self.root / "rank-1"
            d1.mkdir()
            data.write(d1 / "device.json", data.encode({"request": REQUEST, "step": "1103606.1123", "rank": 1}))
            data.write(d1 / "domain25-002.json", data.encode({"slot": 2, "status": "cap"}))
            result = self.run.prediction_denominator(step, None, None)
        self.assertEqual(result["counts"], {"base": {"eos": 1, "missing": 95}, "domain25": {"missing": 96}})
        self.assertNotIn("private", repr(result))

    def test_post_prepared_exact_owner_receipt(self):
        run = self.run
        run.WORK = self.root / run.LABEL
        run.R = self.root
        run.WORK.mkdir()
        run.HERE = self.root
        (run.HERE / "SOURCE.json").write_bytes(b"mock source manifest")
        pci = [str(x) for x in range(8)]
        old = "1" * 32
        label = f"training80-dcu-standby-{old[:12]}-{run.NODE}"
        holder_step = "1103606.5295"
        prepare_step = "1103606.6408"
        epoch = 1795890000.0
        holder_row = [holder_step, label, "COMPLETED", "0:0", "13", run.NODE,
                      "cpu=8,gres/dcu=8,mem=16G,node=1", "2026-11-28T01:00:00",
                      run.datetime.fromtimestamp(epoch - 5, run.timezone.utc).isoformat().removesuffix("+00:00")]
        prepare_row = [prepare_step, run.LABEL + "-prepare", "COMPLETED", "0:0", "2", run.NODE,
                       "cpu=2,mem=4G,node=1", "2026-11-28T00:58:00", "2026-11-28T00:58:02"]
        prepared = {"step": prepare_step, "node": run.NODE, "pci": pci, "boot_id": "boot",
                    "cpu_sha": self.native.PROCESSED_INPUT_SHA, "model_views": 20, "mount_members": 18}
        prepared_pin = run.save("prepare-devices.json", prepared)
        complete_pin = run.save("prepare-complete.json", {"request": REQUEST, "step": prepare_step,
                                 "observed_epoch": epoch - 12, "prepare_SHA256": prepared_pin})
        directory = self.root / ("training80-dcu-standby-" + old) / run.NODE
        directory.mkdir(parents=True)
        def write(path, value):
            raw = run.data.encode(value)
            path.write_bytes(raw)
            return sha256(raw).hexdigest()
        expected = write(directory / "expected.json", {"node": run.NODE, "pci": pci, "parent": run.PARENT,
                                                        "label": label})
        worker = write(directory / "worker.json", {"node": run.NODE, "pci": pci, "step": holder_step,
                                                    "synthetic": True})
        grant = {"request": REQUEST, "issued_epoch": epoch - 3, "prepare_complete_SHA256": complete_pin,
                 "standby_step": holder_step, "standby_request": old, "standby_expected_sha": expected,
                 "standby_worker_sha": worker, "standby_terminal_row": holder_row}
        handoff = write(run.WORK / "handoff.json", grant)
        write(run.WORK / "original-claim.json", {"request": REQUEST, "experiment": run.LABEL,
              "root_GPU_GO": True, "formal_domain_delivery": False, "private_deployment_SHA256": handoff,
              "source_manifest_SHA256": sha256(b"mock source manifest").hexdigest(),
              "resources": {"CPU": 48, "memory_MiB": 224000, "DCUs": 8}})
        def account(handle, name=None):
            return {holder_step: [holder_row], prepare_step: [prepare_row]}.get(handle, [])
        with mock.patch.object(run, "account", side_effect=account), mock.patch.object(run, "prior_evidence"), \
                mock.patch.object(run, "placement", return_value=({}, set())) as placement, \
                mock.patch.object(run.time, "time", return_value=epoch):
            self.assertEqual(run.root_released(epoch), prepared)
            placement.return_value = ({holder_step: (label, "RUNNING")}, set())
            with self.assertRaisesRegex(ValueError, "live placement"):
                run.root_released(epoch)
            holder_row[2] = "RUNNING"
            with self.assertRaisesRegex(ValueError, "must be completed"):
                run.root_released(epoch)


if __name__ == "__main__":
    main()
