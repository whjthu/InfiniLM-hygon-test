"""Prepare and score an independent native Gemma VizWiz CP5 evaluation."""

from argparse import ArgumentParser
from collections import Counter
from io import BytesIO
import json
import os
from pathlib import Path
import re
import sys
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from collect_vizwiz_vqa_pilot import ANNOTATIONS, ANNOTATION_ZIP_SHA256, RangeSource
from prepare_m01_textvqa import file_hash, shared
from textvqa_effect import official_evaluator, score_answer
from training_pipeline_contracts import need, relative_file
from vlm_long_training import gqa_predict, launch, score_gqa


VAL_IMAGES = ("images/val.zip", 3488913457, '"cff49831-59b08b3044b40"')
VAL_LABELS_SHA = "f96a6a42da56fa067d023ec25a841df840d6c5989b1b0e7b0e6f0d269c617ab7"
TRAIN_VIEW = "incoming/gemma-vizwiz-train-only-800-v1/train800-swift.jsonl"
TRAIN_VIEW_SHA = "cebeecad13db010a06f2ae7ef48260c6b26cc5ad42ea4993f6b8a60849ce1ad4"
MODEL_PIN = "coordination/training/gemma-target-original-model16-v1.json"
CP5 = "results/training-gemma-vizwiz-cp5-resume5-2dbb8b337920415c87249f7a045df4b4/native/train/checkpoint-5"
CP5_INVENTORY_SHA = "48e3114c9e3cb528dad1ac83eaf9272c552980e638113d03630bb0a367e858db"
CP5_MEMBERS = {"trainer_state.json", "args.json", "adapter_config.json", "adapter_model.safetensors", "optimizer.pt",
               "scheduler.pt", "README.md", "additional_config.json", "training_args.bin",
               *(f"rng_state_{rank}.pth" for rank in range(8))}
PRIOR_INTENT_SHA = "0d605f43988183b3957d48a6026e309368ced988a4efdfe1743482a0c7771610"
VAL_NAME = re.compile(r"VizWiz_val_[0-9]{8}\.jpg")
VOTE_METRIC = "vizwiz_vqa_vote_v1"
AUTH_SOURCE = "https://vizwiz.org/tasks-and-datasets/vqa/"


class BudgetRange(RangeSource):
    """Extend the earlier six-image range helper to a bounded 64-image acquisition."""

    def __init__(self, entry, budget):
        super().__init__(entry)
        self.entry = entry
        self.budget = budget

    def read(self, count=-1):
        count = self.size - self.position if count < 0 else min(count, self.size - self.position)
        need(self.network_bytes + count <= self.budget, "VizWiz aggregate range budget exceeded")
        one = RangeSource(self.entry)
        one.seek(self.position)
        raw = one.read(count)
        self.requests += one.requests
        self.network_bytes += len(raw)
        self.position += len(raw)
        return raw


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def stable_pin(path):
    first = path.stat()
    need(path == path.resolve(strict=True) and not path.is_symlink() and 0 < first.st_size <= 256 << 20,
         "The independently read CP5 member identity is not canonical")
    digest = file_hash(path)
    last = path.stat()
    need((first.st_size, first.st_mtime_ns, first.st_ino, first.st_dev) == (last.st_size, last.st_mtime_ns, last.st_ino, last.st_dev),
         "An original checkpoint member changed")
    return {"bytes": last.st_size, "SHA256": digest}


def known_cp5(project):
    path = relative_file(project, CP5)
    need({member.name for member in path.iterdir()} == CP5_MEMBERS, "The original checkpoint is no longer the exact 17-member CP5")
    pins = {member: stable_pin(path / member) for member in sorted(CP5_MEMBERS)}
    need(score_gqa.digest(canonical(pins)) == CP5_INVENTORY_SHA, "CP5 differs from the independently observed 7141 inventory")
    need(launch.read(path / "trainer_state.json")["global_step"] == 5, "Expected the original CP5")
    return {"path": CP5, "members": {name: pins[name]["SHA256"] for name in gqa_predict.CHECKPOINT_FILES}}


def val_annotations(annotation_blob):
    need(score_gqa.digest(annotation_blob) == ANNOTATION_ZIP_SHA256, "VizWiz official annotation ZIP bytes changed")
    with ZipFile(BytesIO(annotation_blob)) as archive:
        members = [item for item in archive.infolist() if Path(item.filename).name == "val.json"
                   and not item.filename.startswith("__MACOSX/")]
        need(len(members) == 1 and members[0].file_size == 4476209, "Publisher val.json member differs")
        raw = archive.read(members[0])
    need(score_gqa.digest(raw) == VAL_LABELS_SHA, "Publisher val.json bytes changed")
    rows = json.loads(raw)
    by_image = {row["image"]: row for row in rows}
    need(len(rows) == len(by_image) == 4319 and all(VAL_NAME.fullmatch(name) for name in by_image),
         "The published validation denominator or split identity differs")
    return by_image


def reviewed_exclusion(path):
    need(file_hash(path) == PRIOR_INTENT_SHA, "Use the exact original 72-row prior range intent")
    source = launch.read(path)
    excluded = {row["image"] for row in source["bounds"] if row["source_split"] == "val"}
    need(len(excluded) == 24 and all(VAL_NAME.fullmatch(name) for name in excluded), "The prior calibration scope is not exact")
    return excluded


def perceptual(image):
    from PIL import Image, ImageOps

    upright = ImageOps.exif_transpose(image).convert("L")
    outputs = []
    for degrees in (0, 90, 180, 270):
        pixels = list(upright.rotate(degrees, expand=True).resize((9, 8), Image.Resampling.LANCZOS).getdata())
        outputs.append(sum(int(pixels[row*9+col] < pixels[row*9+col+1]) << (row*8+col)
                           for row in range(8) for col in range(8)))
    return outputs


def image_hashes(project):
    from PIL import Image

    raw = score_gqa.exact(project, {"path": TRAIN_VIEW, "sha256": TRAIN_VIEW_SHA})
    rows = [json.loads(line) for line in raw.splitlines()]
    need(len(rows) == 800, "The original train-only view does not contain all frozen rows")
    files = {Path(image).resolve(strict=True) for row in rows for image in row["images"]}
    need(files and all(path.is_relative_to(project) and re.fullmatch(r"VizWiz_train_[0-9]{8}\.jpg", path.name) for path in files),
         "The frozen train input points outside the original authorized JPEGs")
    fingerprints = []
    for path in files:
        with Image.open(path) as image:
            fingerprints.extend(perceptual(image))
    return {file_hash(path) for path in files}, fingerprints


def eligible(rows, excluded):
    chosen = (name for name, row in rows.items() if name not in excluded and type(row.get("answerable")) is int
              and row["answerable"] in (0, 1) and isinstance(row.get("question"), str) and row["question"].strip()
              and "<image>" not in row["question"])
    return sorted(chosen, key=lambda name: score_gqa.digest(("vizwiz-cp5-heldout64-v1\0" + name).encode()))


def build_scope(project, out, prior_intent, per_class=32):
    from PIL import Image

    excluded = reviewed_exclusion(prior_intent)
    known_train, similarity = image_hashes(project)
    labels_source = BudgetRange(ANNOTATIONS, 2 << 20)
    rows = val_annotations(labels_source.read())
    source = BudgetRange(VAL_IMAGES, 48 << 20)
    counters = Counter()
    kept_digests = set()
    prompts, answers, samples = [], {}, []
    out.mkdir(mode=0o700)
    media_dir = out / "media"
    media_dir.mkdir(mode=0o700)
    with ZipFile(source) as archive:
        members = {Path(item.filename).name: item for item in archive.infolist() if VAL_NAME.fullmatch(Path(item.filename).name)}
        need(len(members) == 4319 and set(members) == set(rows), "Official validation annotation and image archive differ")
        for key in eligible(rows, excluded):
            row = rows[key]
            kind = row["answerable"]
            if counters[kind] >= per_class:
                continue
            member = members[key]
            if not 0 < member.file_size <= 384 << 10 or member.compress_size > 384 << 10:
                continue
            blob = archive.read(member)
            digest = score_gqa.digest(blob)
            if digest in known_train or digest in kept_digests:
                continue
            with Image.open(BytesIO(blob)) as image:
                need(image.format == "JPEG" and all(0 < value <= 6000 for value in image.size), "Unexpected VizWiz validation JPEG")
                perceptual_hashes = perceptual(image)
            if any((left ^ right).bit_count() <= 8 for left in perceptual_hashes for right in similarity):
                continue
            votes = [vote["answer"] for vote in row["answers"]]
            need(len(votes) == 10 and all(isinstance(value, str) and value.strip() for value in votes), "Expected ten original votes")
            path = media_dir / key
            with path.open("xb") as file:
                file.write(blob)
            media = {"path": path.relative_to(project).as_posix(), "sha256": digest}
            kept_digests.add(digest)
            prompts.append({"question_id": key, "question": row["question"], "media": media})
            samples.append({"question_id": key, "media": media})
            answers[key] = {"answerable": kind, "answers": votes}
            counters[kind] += 1
            similarity.extend(perceptual_hashes)
            if len(samples) == per_class * 2:
                break
    need(counters == {0: per_class, 1: per_class}, "Could not acquire the frozen balanced validation subset")
    gold = out / "labels.private.json"
    gqa_predict.emit(gold, answers)
    plan_path = out / "score-plan.json"
    gqa_predict.emit(plan_path, {"schema": 1, "metric": VOTE_METRIC, "split": "official_val_balanced_subset", "samples": samples,
                         "gold": gqa_predict.binding(project, gold.relative_to(project).as_posix()),
                         "validation_sha256": VAL_LABELS_SHA, "prior_exclusion_sha256": PRIOR_INTENT_SHA,
                         "training_view_sha256": TRAIN_VIEW_SHA, "prior_calibration_rows_excluded": len(excluded),
                         "training_image_hash_count": len(known_train), "rotation_dhash_threshold": 8, "publisher": AUTH_SOURCE})
    prompt_path = out / "prompts.json"
    gqa_predict.emit(prompt_path, {"schema": 1, "model": "gemma", "plan_sha256": file_hash(plan_path), "prompts": prompts})
    return {"score_plan_sha256": file_hash(plan_path), "prompt_sha256": file_hash(prompt_path), "rows": len(samples),
            "annotation_range_bytes": labels_source.network_bytes, "image_archive_range_bytes": source.network_bytes}


def score_arm(raw, checkpoint, plan_sha, labels, evaluator):
    results = {}
    for line in raw.splitlines():
        item = json.loads(line)
        key = item["question_id"]
        need(key in labels and key not in results and item["checkpoint_sha256"] == checkpoint
             and item["plan_sha256"] == plan_sha, "Unfrozen VizWiz prediction identity")
        status = item["status"]
        need(status in {"ok", "failed", "cap", "rejected"}, "Unrecognized prediction outcome")
        content = item.get("answer")
        if status == "ok":
            need(isinstance(content, str), "Expected native text")
        typed = status == "ok" and content.strip()
        is_refusal = bool(typed and evaluator.answer_processor(content) == "unanswerable")
        credit = score_answer(evaluator, content, labels[key]["answers"], "raw") if typed else 0
        results[key] = {"status": status if typed or status != "ok" else "failed", "credit_x30": credit,
                        "refusal": is_refusal, "prediction_sha256": score_gqa.digest(line)}
    return {key: results.get(key, {"status": "missing", "credit_x30": 0, "refusal": False}) for key in labels}


def confirm_native_release(project, plan, binding, training_view_sha256):
    release = json.loads(score_gqa.exact(project, binding))
    need(plan.get("source_receipt_sha256") == binding["sha256"]
         and score_gqa.is_sha(training_view_sha256)
         and plan.get("training_view_sha256") == training_view_sha256
         and release["official_labels_sha256"] == plan["validation_sha256"] == VAL_LABELS_SHA
         and release["official_split"] == "val" and release["evaluation_only"] is True
         and release["official_votes_per_image"] == 10
         and release["counts"]["test"]["groups"] == len(plan["samples"]) == 256,
         "The frozen native VizWiz export is not bound to its release and training scope")
    return release


def score_scope(project, plan_raw, predictions_raw, evaluator, *, native_release=None, training_view_sha256=None):
    plan, predictions = json.loads(plan_raw), json.loads(predictions_raw)
    plan_sha = score_gqa.digest(plan_raw)
    need(plan["metric"] == VOTE_METRIC and plan["split"] == "official_val_balanced_subset"
         and predictions["schema"] == 1 and predictions["plan_sha256"] == plan_sha, "Mismatched exact VizWiz plan")
    gold = score_gqa.exact(project, plan["gold"])
    if plan["schema"] == 1:
        if native_release is None:
            need(plan["validation_sha256"] == VAL_LABELS_SHA and plan["training_view_sha256"] == TRAIN_VIEW_SHA,
                 "Original VizWiz source changed")
        else:
            confirm_native_release(project, plan, native_release, training_view_sha256)
        labels = json.loads(gold)
        need(all(type(row["answerable"]) is int and row["answerable"] in (0, 1)
                 and len(row["answers"]) == 10
                 and all(isinstance(vote, str) and vote.strip() for vote in row["answers"])
                 for row in labels.values()), "Every native VizWiz item must have all ten official answers")
    else:
        release = json.loads(score_gqa.exact(project, plan["release"]))
        rows = [json.loads(line) for line in gold.splitlines()]
        need(plan["schema"] == 2 and release["evaluation_only"] is True and release["official_votes_per_image"] == 10
             and release["counts"]["test"]["groups"] == 256
             and all(len(row["answers"]) == 10 for row in rows), "Unsupported frozen VizWiz release or vote count")
        original = {row["question_id"]: {"answerable": row["answerable"],
                                          "answers": [vote["answer"] for vote in row["answers"]]} for row in rows}
        release_ids = {sample["release_id"] for sample in plan["samples"]}
        need(original.keys() == release_ids and len(original) == len(rows) == 256,
             "Frozen gold includes missing or repeated image IDs")
        labels = {sample["question_id"]: original[sample["release_id"]] for sample in plan["samples"]}
    for row in plan["samples"]:
        need(VAL_NAME.fullmatch(row["question_id"]), "Expected official validation JPEG ID")
        score_gqa.exact(project, row["media"])
    ordered = [sample["question_id"] for sample in plan["samples"]]
    need(len(ordered) == len(set(ordered)) == len(labels) and set(ordered) == labels.keys()
         and sum(row["answerable"] for row in labels.values()) * 2 == len(labels) > 0, "Exact balanced denominators required")
    arms = predictions["arms"]
    need(set(arms) in ({"baseline", "candidate"}, set(score_gqa.ARMS)), "Expected base and CP5, plus optional matched control")
    records, summaries, unique = {}, {}, set()
    for arm, item in arms.items():
        checkpoint = item["checkpoint_sha256"]
        need(score_gqa.is_sha(checkpoint) and checkpoint not in unique, "Exact distinct checkpoint identity required")
        unique.add(checkpoint)
        rows = score_arm(score_gqa.exact(project, item["prediction"]), checkpoint, plan_sha, labels, evaluator)
        records[arm] = rows
        summaries[arm] = {"accuracy": sum(row["credit_x30"] for row in rows.values()) / (30 * len(rows)),
                          "outcomes": dict(Counter(row["status"] for row in rows.values())),
                          "unanswerable_refusal": sum(rows[k]["refusal"] for k in ordered if not labels[k]["answerable"]) / (len(rows) / 2),
                          "answerable_false_refusal": sum(rows[k]["refusal"] for k in ordered if labels[k]["answerable"]) / (len(rows) / 2),
                          "checkpoint_sha256": checkpoint}
    deltas = {key: summaries["candidate"]["accuracy"] - summaries[key]["accuracy"] for key in arms if key != "candidate"}
    by_image = {key: {"group_id": key} for key in ordered}
    credits = {arm: {key: {"correct": value["credit_x30"] / 30.0} for key, value in rows.items()}
               for arm, rows in records.items()}
    intervals = {key: score_gqa.paired_interval(by_image, credits["candidate"], credits[key]) for key in deltas}
    return {"schema": 1, "metric": VOTE_METRIC, "planned": len(labels), "plan_sha256": plan_sha,
            "predictions_manifest_sha256": score_gqa.digest(predictions_raw), "arms": summaries, "candidate_accuracy_delta": deltas,
            "paired_image_bootstrap_95_ci": intervals,
            "actual_full_validation_evaluation": False, "answers_exported": False, "samples": records}


def build_release_scope(project, release, output):
    """Convert pinned answer-free JSONL to the original Gemma predictor request format."""
    meta = json.loads(score_gqa.exact(project, release["receipt"]))
    need(meta["evaluation_only"] is True and meta["official_split"] == "val"
         and meta["counts"]["test"]["groups"] == 256 and meta["official_votes_per_image"] == 10,
         "Expected the frozen balanced official validation release")
    raw = score_gqa.exact(project, release["inputs"])
    samples, prompts = [], []
    seen = set()
    original_ids = set()
    for line in raw.splitlines():
        row = json.loads(line)
        qid = row["question_id"]
        [img], [message] = row["images"], row["messages"]
        media = Path(img).resolve(strict=True)
        need(qid == row["group_id"] and qid not in original_ids and media.name not in seen
             and media.is_relative_to(project) and VAL_NAME.fullmatch(media.name)
             and message["role"] == "user" and message["content"].startswith("<image>\n"),
             "The blind release carries a repeated image or changed native prompt structure")
        seen.add(media.name)
        original_ids.add(qid)
        image = {"path": media.relative_to(project).as_posix(), "sha256": row["media_sha256"]}
        score_gqa.exact(project, image)
        samples.append({"question_id": media.name, "release_id": qid, "media": image})
        question = message["content"].removeprefix("<image>\n")
        need(bool(question.strip()), "An official prompt is empty")
        prompts.append({"question_id": media.name, "question": question, "media": image})
    need(len(samples) == 256, "The native representation must preserve all 256 questions")
    output.mkdir(mode=0o700)
    plan = output / "score-plan.json"
    prompt_file = output / "prompts.json"
    gqa_predict.emit(plan, {"schema": 2, "metric": VOTE_METRIC, "split": "official_val_balanced_subset",
                            "release": release["receipt"], "gold": release["gold"], "samples": samples})
    gqa_predict.emit(prompt_file, {"schema": 1, "plan_sha256": file_hash(plan), "prompts": prompts, "model": "gemma"})
    return {"plan_sha256": file_hash(plan), "prompts_sha256": file_hash(prompt_file), "gold_read": False, "images": len(samples)}


def runtime_spec(project, requested, apptainer):
    file = launch.REPO / MODEL_PIN
    manifest = launch.read(file)
    model = Path(manifest["target_model_directory"])
    need(model.is_relative_to(project), "Use the exact established shared project root")
    results = project / "results"
    swift = results / "training-vlm-swift-offline-runtime-v1"
    processor = results / "training-minicpm-hygon-processor-r2/cpu/runtime-site"
    framework = results / "training-gemma-usgs72-continuous25-supervisor-v2/framework"
    canonical_entry = Path(launch.read(launch.REPO / "coordination/training/vlm-swift-runtime-v1.json")["swift_script"])
    pins = {str(model / name): identity["SHA256"] for name, identity in manifest["files"].items()}
    entry_digest = file_hash(canonical_entry)
    need(entry_digest == requested, "Expected an independently approved exact Swift entry pin")
    pins[str(canonical_entry)] = requested
    return {"schema": 1, "model": str(model), "container": str(project / "containers/dtk26-sandbox-r1"),
            "apptainer": str(apptainer), "swift_entry": str(canonical_entry),
            "pythonpath": ["/minicpm-transformers", "/swift-runtime/site", str(framework)],
            "bind_ro": {str(swift): "/swift-runtime", str(processor): "/minicpm-transformers"}, "pins": pins}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    sub = parser.add_subparsers(dest="action", required=True)
    for action, fields in {"prepare": ("prior-intent", "output"), "bind-cp5": ("entry-sha256", "output"),
                           "predict": ("runtime", "adapters", "prompts", "prompts-sha256", "run", "parent"),
                           "score": ("plan", "plan-sha256", "predictions", "predictions-sha256", "framework", "output")}.items():
        command = sub.add_parser(action)
        for name in fields:
            command.add_argument("--" + name, required=True)
    sub.choices["bind-cp5"].add_argument("--apptainer", type=Path, default=Path("/public/software/apps/apptainer/1.3.4/bin/apptainer"))
    sub.choices["predict"].add_argument("--nodes", nargs="+", required=True)
    sub.choices["predict"].add_argument("--minutes", type=int, default=45)
    sub.choices["predict"].add_argument("--execute", action="store_true")
    sub.choices["score"].add_argument("--native-release")
    sub.choices["score"].add_argument("--native-release-sha256")
    sub.choices["score"].add_argument("--native-training-view-sha256")
    args = parser.parse_args()
    project = args.project.resolve(strict=True)
    os.umask(0o077)
    if args.action == "predict":
        run = relative_file(project, args.run, exists=False)
        need(len(args.nodes) in {1, 8, 16} and len(set(args.nodes)) == len(args.nodes) and all(launch.NODE.fullmatch(n) for n in args.nodes)
             and re.fullmatch(r"\d+", args.parent) and 1 <= args.minutes <= 1440 and re.fullmatch(r"[A-Za-z0-9-]{1,48}", run.name)
             and score_gqa.is_sha(args.prompts_sha256), "Expected safe nodes, parent, run and frozen prompts")
        if not args.execute:
            print(json.dumps({"nodes": args.nodes, "ranks": len(args.nodes) * 8, "checkpoint": CP5, "submitted": False}))
            return
        shared(project)
        return gqa_predict.controller(project, relative_file(project, args.runtime), relative_file(project, args.adapters),
                                  args.prompts, args.prompts_sha256, run, args.parent, args.nodes, args.minutes, "gemma")
    shared(project)
    output = relative_file(project, args.output, exists=False)
    if args.action == "prepare":
        print(json.dumps(build_scope(project, output, relative_file(project, args.prior_intent))))
    elif args.action == "bind-cp5":
        runtime = runtime_spec(project, args.entry_sha256, args.apptainer)
        base_pin = gqa_predict.base_identity({**runtime, "model": Path(runtime["model"])})
        candidate = known_cp5(project)
        output.mkdir(mode=0o700)
        gqa_predict.emit(output / "runtime.json", runtime)
        gqa_predict.emit(output / "adapters.json", {"schema": 1, "base_checkpoint_sha256": base_pin,
                         "adapters": {"candidate": candidate}})
    else:
        native = (args.native_release, args.native_release_sha256, args.native_training_view_sha256)
        need(all(native) or not any(native), "Provide all three exact native release bindings")
        plan = score_gqa.exact(project, {"path": args.plan, "sha256": args.plan_sha256})
        predictions = score_gqa.exact(project, {"path": args.predictions, "sha256": args.predictions_sha256})
        result = score_scope(project, plan, predictions, official_evaluator(relative_file(project, args.framework)),
                             native_release={"path": native[0], "sha256": native[1]} if all(native) else None,
                             training_view_sha256=native[2])
        gqa_predict.emit(output, result)
        print(json.dumps({name: value for name, value in result.items() if name != "samples"}))


if __name__ == "__main__":
    main()
