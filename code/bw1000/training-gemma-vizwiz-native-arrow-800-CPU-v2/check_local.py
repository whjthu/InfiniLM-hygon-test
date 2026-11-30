"""Regression tests for raw VizWiz roles and the unchanged Arrow order contract."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import render


with TemporaryDirectory() as tmp:
    rendered = Path(tmp) / "one"
    pin = render.render(rendered)
    assert pin == render.render(Path(tmp) / "two")
    sys.path.insert(0, str(rendered))
    spec = importlib.util.spec_from_file_location("vizwiz_v2_probe", rendered / "probe.py")
    probe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe)
    sys.path.pop(0)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training-gemma-vizwiz-three-updates-native-v2"))
from contract import physical_proof
sys.path.pop(0)


def source_row(index):
    name = f"VizWiz_train_{index:08d}.jpg"
    parent = probe.FIVE_ROOT if index < 5 else probe.SEVEN_ROOT
    return {"group": probe.lineage.digest(name.encode()), "id": f"id-{index}",
            "source": "VizWiz-VQA", "split": "train", "images": [(parent / name).as_posix()],
            "messages": [{"role": "user", "content": f"<image>\nquestion-{index}"},
                         {"role": "assistant", "content": f"answer-{index}"}]}


def freeze(rows):
    encode = probe.lineage.encode
    lines = [encode(row) for row in rows]
    raw = b"".join(lines[index % 12] for index in range(800))
    return raw, probe.lineage.digest(raw), len(raw), tuple(probe.lineage.digest(line) for line in lines)


class Checks(unittest.TestCase):
    def setUp(self):
        self.rows = [source_row(index) for index in range(12)]

    def test_six_fields_keep_raw_byte_hash_and_project_only_for_comparison(self):
        raw, pin, size, first12 = freeze(self.rows)
        expected, hashes = probe.view_rows(raw, pin, size, first12)
        self.assertEqual(len(expected), len(hashes))
        self.assertEqual(len(hashes), 800)
        self.assertEqual(hashes[:12], list(first12))
        self.assertEqual(hashes[0], hashes[12])
        self.assertEqual(set(expected[0][0]), {"messages", "images"})
        self.assertNotEqual(probe.lineage.digest(probe.lineage.encode(expected[0][0])), hashes[0])
        self.assertEqual(json.loads(raw.splitlines()[0])["split"], "train")

    def test_wrong_role_or_metadata_rejected_even_with_new_fixture_digest(self):
        changes = (("split", "validation", "TRAIN_PROVENANCE"), ("source", "other", "TRAIN_PROVENANCE"),
                   ("group", "a" * 64, "IMAGE_GROUP"), ("id", 3, "SIX_TYPED_FIELDS"),
                   ("messages", [{}, {}], "MESSAGES_VALUE_TYPE"), ("messages", ["{}","{}"], "MESSAGE_AND_IMAGE_TYPES"),
                   ("extra", True, "SIX_TYPED_FIELDS"))
        for key, value, reason in changes:
            with self.subTest(key=key, reason=reason):
                rows = deepcopy(self.rows)
                rows[0][key] = value
                with self.assertRaisesRegex(ValueError, reason):
                    probe.view_rows(*freeze(rows))

    def test_swapped_stage_order_and_same_projection_different_metadata_rejected(self):
        rows = deepcopy(self.rows)
        rows[0]["images"] = [(probe.SEVEN_ROOT / "VizWiz_train_00000000.jpg").as_posix()]
        with self.assertRaisesRegex(ValueError, "IMAGE_GROUP_AND_SOURCE_STAGE"):
            probe.view_rows(*freeze(rows))
        _, _, _, original = freeze(self.rows)
        rows = deepcopy(self.rows)
        rows[0]["id"] = "edited"
        raw, pin, count, _ = freeze(rows)
        with self.assertRaisesRegex(ValueError, "FROZEN_TWELVE"):
            probe.view_rows(raw, pin, count, original)

    def test_physical_independence_and_existing_callback_parser(self):
        values, hashes = probe.view_rows(*freeze(self.rows))
        order = list(reversed(range(800)))
        logical = [list(range(rank, 800, 8)) for rank in range(8)]
        typed = [probe.lineage.digest(probe.lineage.encode(values[i][0])) for i in range(800)]
        reports = [{"rank": rank, "order": order, "typed": typed,
                    "observed": [{"logical": i, "physical": order[i], "typed_row_SHA256": typed[order[i]]} for i in row]}
                   for rank, row in enumerate(logical)]
        proof = probe.assemble(reports, logical, values, hashes)
        for rank in range(8):
            source_lineage = {"view_SHA256": probe.VIEW_SHA, "ordered_source_line_SHA256": hashes}
            self.assertEqual(physical_proof(proof, source_lineage, rank)[2], logical[rank][:12])
        self.assertEqual(len(set(i for row in proof["first12_logical_by_rank"] for i in row)), 96)
        bad = reports[0]["observed"][0]
        before = bad["physical"]
        self.assertEqual(typed[before], typed[before - 12])
        bad["physical"] -= 12
        with self.assertRaisesRegex(ValueError, "OCCURRENCE"):
            probe.assemble(reports, logical, values, hashes)

    def test_deployed_native_members_retain_exact_original_hashes(self):
        members = render.members()
        manifest = json.loads(members["SOURCE_FILES.json"])
        self.assertEqual(manifest["derived_from_manifest_SHA256"], render.V1_DEPLOYMENT)
        self.assertEqual(manifest["original_failed_step"], "1103606.6039")
        self.assertEqual(manifest["files"]["lineage.py"]["SHA256"],
                         "b2379226008eec46611337d185a6538b691eaaf4ab63ac983d10cbfa25b3d253")
        self.assertEqual(manifest["files"]["native_route.py"]["SHA256"],
                         "49dd87e048a3e258d0223a5cea5abf6640f10c75e7ca6fce875be0db1dbbb1c1")
        with self.assertRaisesRegex(ValueError, "VIEW_BYTES"):
            probe.view_rows(freeze(self.rows)[0])


if __name__ == "__main__":
    unittest.main()
