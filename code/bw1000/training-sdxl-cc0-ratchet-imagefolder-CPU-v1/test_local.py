import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from PIL import Image

import probe as p

REPO = Path(__file__).resolve().parents[3]
CAT = REPO / "results/bw1000/2026-11-29/specialized-cc0-ratchet-three-fixed-views-and-two-pbr-atlases.json"
OLD = REPO / "results/bw1000/2026-11-28/specialized-sdxl-2766-train-only-two-families-four-native-imagefolder-rows.json"
PLAN = REPO / "code/bw1000/training-sdxl-cc0-cp25-three-family-native-fp32-vae-v2/PLAN.json"


class Feature:
    def __init__(self, decode=True):
        self.decode = decode


class Dataset:
    column_names, split, features = ["text", "image"], "train", {"image": Feature()}

    def __init__(self, root, names=p.VIEWS, encoded=False):
        self.root, self.names, self.encoded = root, names, encoded

    def cast_column(self, name, feature):
        assert name == "image" and not feature.decode
        return Dataset(self.root, self.names, encoded=True)

    def __len__(self):
        return 3

    def __getitem__(self, index):
        path = self.root / self.names[index]
        return {"image": {"path": str(path), "bytes": None} if self.encoded else Image.open(path),
                "text": p.CAPTION}


class Tests(unittest.TestCase):
    def test_original_frozen_contract(self):
        pins, metadata = p.contract(SimpleNamespace(catalogue=CAT, original_2766=OLD, holdout_plan=PLAN))
        self.assertEqual(tuple(pins), p.VIEWS)
        self.assertEqual([pin["bytes"] for pin in pins.values()], [4372, 4762, 4335])
        self.assertEqual(metadata.count(p.CAPTION.encode()), 3)
        self.assertEqual(sum(metadata.find(name.encode()) >= 0 for name in p.VIEWS), 3)

    def test_exact_native_row_projection_and_input_rejections(self):
        _, metadata = p.contract(SimpleNamespace(catalogue=CAT, original_2766=OLD, holdout_plan=PLAN))
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            pins = {}
            for i, name in enumerate(p.VIEWS):
                stream = io.BytesIO()
                with Image.new("RGB", (256, 256), (i, 0, 0)) as image:
                    image.save(stream, format="PNG")
                payload = stream.getvalue()
                (root / name).write_bytes(payload)
                pins[name] = {"SHA256": p.digest(payload), "bytes": len(payload)}
            cap = root / "metadata.jsonl"
            cap.write_bytes(metadata)
            values = p.verify_input(root, pins, metadata)
            self.assertEqual([row["name"] for row in p.native_rows(Dataset(root), Feature, root, values)], list(p.VIEWS))
            with self.assertRaisesRegex(ValueError, "EXACT_NATIVE_ROW_ORDER_FILE_AND_CAPTION"):
                p.native_rows(Dataset(root, tuple(reversed(p.VIEWS))), Feature, root, values)
            cap.write_bytes(b"".join(reversed(metadata.splitlines(keepends=True))))
            with self.assertRaisesRegex(ValueError, "EXACT_ORDERED_NATIVE_CAPTION_METADATA"):
                p.verify_input(root, pins, metadata)
            cap.write_bytes(metadata)
            (root / p.VIEWS[0]).write_bytes(b"wrong")
            with self.assertRaisesRegex(ValueError, "EXACT_STABLE_INPUT"):
                p.verify_input(root, pins, metadata)


if __name__ == "__main__":
    unittest.main()
