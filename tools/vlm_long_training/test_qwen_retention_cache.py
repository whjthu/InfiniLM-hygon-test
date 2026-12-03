from math import log
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from qwen_retention_cache import (
    IDENTITY_FIELDS, OCR, VQA, canonical, combine_loss, digest, encode_binding,
    freeze_plan, load_record, sha_bytes, visual_sha,
)


class TeacherCacheTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.image = "0123456789abcdee.jpg"
        self.write("mixed/" + self.image, b"picture")
        self.identity = self.write("identity.json", canonical({
            name: self.pin(self.write("assets/" + name, name.encode())) for name in IDENTITY_FIELDS
        }))
        vqa = self.write("source-vqa/train.jsonl", self.row("read the sign", "book", "vqa"))
        ocr = self.write("source-ocr/train.jsonl", self.row("transcribe the left region", "text", "ocr"))
        self.spec = self.write("spec.json", canonical(dict(schema=1, seed=261203, train_rows_per_task=1,
            sources=[self.source(VQA, vqa), self.source(OCR, ocr)])))
        self.mixed_vqa = self.row("read the sign", "book", "mixed")
        self.mixed_ocr = self.row("transcribe the left region", "text", "mixed")
        self.train = self.write("mixed/train.jsonl", self.mixed_ocr + self.mixed_vqa)
        self.dev = self.write("mixed/dev.jsonl", self.row("development only", "audit", "mixed"))
        self.mixture = self.write("mixed/data.json", canonical(dict(
            contract="balanced-two-image-tasks-v1", seed=261203, rows=dict(train=2, dev=1),
            jsonl_sha256=dict(train=digest(self.train), dev=digest(self.dev)),
            source_receipts={source["task"]: source["sha256"] for source in (self.source(VQA, vqa), self.source(OCR, ocr))},
            tasks={name: {"train": {"selected": 1}} for name in (VQA, OCR)}
        )))
        self.args = (self.root, self.mixture, digest(self.mixture), self.spec, digest(self.spec),
                     self.identity, digest(self.identity))
        self.plan = freeze_plan(*self.args)
        self.plan_sha = sha_bytes(canonical(self.plan))
        self.photo = digest(self.root / "mixed" / self.image)
        self.vision = visual_sha(bytes(8), (1, 2), "float32-le", ((1, 1, 1),))

    def write(self, name, data):
        path = self.root / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(data)
        return path

    def pin(self, path):
        return dict(path=path.relative_to(self.root).as_posix(), sha256=digest(path))

    def source(self, task, train):
        receipt = self.write(str(train.parent.relative_to(self.root) / "data.json"), canonical(
            dict(rows=dict(train=1), jsonl_sha256=dict(train=digest(train)))))
        return dict(task=task, receipt=self.pin(receipt)["path"], sha256=digest(receipt),
                    manifests=dict(train=self.pin(train)["path"]))

    def row(self, question, answer, subdir):
        return canonical(dict(images=[subdir + "/" + self.image], messages=[
            dict(role="user", content="<image>\n" + question), dict(role="assistant", content=answer)]))

    def binding(self, *, labels=(-100, -100, 3), vision=None, raw=None):
        entry, = self.plan["rows"]
        return encode_binding(self.plan_sha, entry, raw if raw is not None else self.mixed_vqa, self.photo,
                              vision if vision is not None else self.vision, (0, 2, 3), labels, 8)

    def record(self, binding, masses=(0.6, 0.3, 0.1), ids=(1, 6)):
        return self.write("record.json", canonical(dict(schema=1, binding=binding,
            buckets=[dict(token_ids=list(ids), log_mass=[log(x) for x in masses])])))

    def test_deterministic_train_only_membership(self):
        self.assertEqual(self.plan, freeze_plan(*self.args))
        self.assertEqual(self.plan["task_counts"], {VQA: 1, OCR: 1})
        self.assertEqual(self.plan["rows"], [dict(ordinal=1, row_sha256=sha_bytes(self.mixed_vqa),
                                                   image_sha256=self.photo)])
        self.assertEqual(self.plan["row_order_sha256"], sha_bytes(canonical([1, sha_bytes(self.mixed_vqa)])))

    def test_changed_identity_or_split_rejected(self):
        for path in (self.dev, self.train, self.root / "assets/adapter_weights", self.root / "assets/tokenizer"):
            old = path.read_bytes()
            with self.subTest(path=path.name):
                try:
                    path.write_bytes(old + b"change")
                    with self.assertRaisesRegex(ValueError, "changed"):
                        freeze_plan(*self.args)
                finally:
                    path.write_bytes(old)

    def test_foreign_ocr_row_or_changed_photo_rejected(self):
        with self.assertRaisesRegex(ValueError, "row or photo"):
            self.binding(raw=self.mixed_ocr)
        with self.assertRaisesRegex(ValueError, "row or photo"):
            encode_binding(self.plan_sha, self.plan["rows"][0], self.mixed_vqa, sha_bytes(b"other photo"),
                           self.vision, (0, 2, 3), (-100, -100, 3), 8)

    def test_binds_causal_shift_ignore_mask_and_exact_vision_tensor(self):
        original = self.binding()
        self.assertEqual(original["positions"], [1])
        record = self.record(original)
        self.assertEqual(load_record(record, digest(record), original, 2)[0]["token_ids"], [1, 6])
        altered_vision = visual_sha(b'7' + bytes(7), (1, 2), "float32-le", ((1, 1, 1),))
        for changed in (self.binding(labels=(-100, 2, 3)), self.binding(vision=altered_vision)):
            with self.assertRaisesRegex(ValueError, "exact encoded"):
                load_record(record, digest(record), changed, 2)
        with self.assertRaisesRegex(ValueError, "causal"):
            self.binding(labels=(0, -100, 3))

    def test_rejects_changed_log_mass_non_normalized_and_duplicate_ids(self):
        original = self.binding()
        record = self.record(original)
        saved_pin = digest(record)
        self.record(original, masses=(0.3, 0.3, 0.1))
        with self.assertRaisesRegex(ValueError, "bytes"):
            load_record(record, saved_pin, original, 2)
        with self.assertRaisesRegex(ValueError, "normalize"):
            load_record(record, digest(record), original, 2)
        self.record(original, ids=(6, 6))
        with self.assertRaisesRegex(ValueError, "Duplicated"):
            load_record(record, digest(record), original, 2)

    def test_zero_weight_preserves_object_and_skips_teacher(self):
        base_loss = object()

        def cache_should_not_open():
            self.fail("zero-weight control touched teacher cache")

        self.assertIs(combine_loss(base_loss, 0, cache_should_not_open), base_loss)
        self.assertEqual(combine_loss(3.0, 0.5, lambda: 2.0), 4.0)
        for bad in (-1, float("nan"), float("inf"), True):
            with self.assertRaisesRegex(ValueError, "Invalid"):
                combine_loss(base_loss, bad, cache_should_not_open)


if __name__ == "__main__":
    unittest.main()
