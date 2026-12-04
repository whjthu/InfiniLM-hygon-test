"""Freeze a copy-free InternVL model view and audit matched, isolated table SFT inputs."""

from argparse import ArgumentParser
from hashlib import sha256
from itertools import zip_longest
import json
import os
from pathlib import Path
import stat

SCOPE = "internvl-table-path-paired-8dcu-v1"
ARMS = ("candidate", "control")
GROUPS = {"train": 48000, "dev": 3200}
RELEASE = "results/internvl-merged-table-header-path-1024-v1/release"
RELEASE_SHA = "1401fdc7e1f02e724495d6764e3ae83ac885e670cede18bee62164e934d6944b"
EXTERNAL = "datasets/multimodal-releases/internvl-table-path-external-confirmation-v1"
EXTERNAL_SHA = "aa659e55b82682c21ad7263d9dc0324125b845ac78f3a3a57ea555387c83873f"
MODEL_PLAN = "results/training-internvl-T03-container-mount-57be7c22d24d4edd972a792a17db8fac/localized-plan.json"
MODEL_SHA = "6e7f8430006e8b3f1934e3dc7f15cea8a6101ee6ebf1453efc1e7530eb047913"
SWIFT = "results/training-vlm-canonical-swift-entry-CPU-v1/source/framework/vlm/runtime/swift_entry.py"
SWIFT_SHA = "8f72975bdfe86477b95da8d51ed34f755aff9012f05f33072ae128bc6c6829cb"
RUNTIME_SITE = "results/training-vlm-swift-offline-runtime-v1/site"
FRAMEWORK = "results/training-qwen-a68952c-swift-initial-CPU-v1/framework"
APP = "/public/software/apps/apptainer/1.3.4/bin/apptainer"
MODEL_BYTES = 17072712250
NODE = "f13r4n16"
PARENT = "1194900"
HORIZON, WORLD, ACCUMULATION = 1024, 8, 16


def digest(path):
    h = sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def pin(path, expected):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError(f"Frozen metadata changed: {path.name}")
    return json.loads(raw)


def save(path, value):
    payload = (json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n").encode()
    with path.open("xb") as f:
        f.write(payload)
    return sha256(payload).hexdigest()


def verify_model(project, aggregate=None):
    source = pin(project / MODEL_PLAN, MODEL_SHA)
    entries = source["members"]
    if len(entries) != 17 or sum(m["bytes"] for m in entries.values()) != MODEL_BYTES:
        raise ValueError("Wrong InternVL model inventory")
    for name, pin_ in entries.items():
        origin = Path(pin_["source"])
        prop = origin.stat()
        if (Path(name).name != name or not origin.is_relative_to(project) or origin.resolve(strict=True) != origin
                or not stat.S_ISREG(prop.st_mode) or prop.st_size != pin_["bytes"]
                or prop.st_ino != pin_["stamp"]["st_ino"] or prop.st_mtime_ns != pin_["stamp"]["st_mtime_ns"]):
            raise ValueError(f"Original model member changed: {name}")
        if not name.endswith(".safetensors") and digest(origin) != pin_["SHA256"]:
            raise ValueError(f"Original small model metadata changed: {name}")
        if aggregate is not None and (aggregate / name).resolve(strict=True) != origin:
            raise ValueError(f"Aggregate view does not select the original member: {name}")
    index = pin(Path(entries["model.safetensors.index.json"]["source"]), entries["model.safetensors.index.json"]["SHA256"])
    expected_shards = {f"model-{i:05d}-of-00004.safetensors" for i in range(1, 5)}
    if set(index["weight_map"].values()) != expected_shards:
        raise ValueError("Model index does not cover the exact four original shards")
    if aggregate is not None and {p.name for p in aggregate.iterdir()} != set(entries):
        raise ValueError("The aggregated model view is not the exact original leaf set")
    return entries


def contains(left, right):
    return left.is_relative_to(right) or right.is_relative_to(left)


def deny_roots(project):
    return ((project / RELEASE / "evaluation").resolve(strict=True),
            (project / EXTERNAL).resolve(strict=True))


def training_media(project):
    return (project / RELEASE / "training-media").resolve(strict=True)


def inspect_pair(project):
    release = project / RELEASE
    external = project / EXTERNAL
    frozen = pin(release / "receipt.json", RELEASE_SHA)
    outside = pin(external / "receipt.json", EXTERNAL_SHA)
    configs = {arm: pin(release / arm / "data/data.json", frozen["training_manifest_sha256"][arm]) for arm in ARMS}
    if any(c["model_key"] != "internvl" or c["rows"] != GROUPS for c in configs.values()):
        raise ValueError("The original paired row denominator changed")
    left, right = [configs[k] for k in ARMS]
    if (left["jsonl_sha256"]["train"] == right["jsonl_sha256"]["train"]
            or left["jsonl_sha256"]["dev"] != right["jsonl_sha256"]["dev"]
            or left["media_sha256"] != right["media_sha256"]):
        raise ValueError("The train objective or common train/dev media boundary changed")
    media = pin(release / "candidate/data/media.json", left["media_sha256"])
    pin(release / "control/data/media.json", right["media_sha256"])
    if len(media) != 25600:
        raise ValueError("Paired training media denominator differs")
    media_set = set()
    media_root = training_media(project)
    for name, item in media.items():
        path = Path(name).resolve(strict=True)
        if (not path.is_relative_to(media_root) or path.parent.name != item["split"]
                or path.suffix != ".png" or not path.is_file()):
            raise ValueError("Training media escaped the allowed split root")
        media_set.add(item["sha256"])
    public_eval_media = pin(release / "evaluation/public/media.json", frozen["evaluation_media_sha256"])
    ext_media = external / "public/media.jsonl"
    if digest(ext_media) != outside["media_sha256"]:
        raise ValueError("External media manifest changed")
    ext = [json.loads(line) for line in ext_media.read_bytes().splitlines()]
    ext_sha = {item["sha256"] for item in ext}
    private_blind_sha = {item["sha256"] for item in public_eval_media.values()}
    if (media_set & ext_sha or media_set & private_blind_sha or private_blind_sha & ext_sha
            or len(ext_sha) != 128 or len(private_blind_sha) != 1600):
        raise ValueError("Image overlap or denominator mismatch between the three data boundaries")
    paired = {}
    all_ids = set()
    for split, count in GROUPS.items():
        order_hash = sha256()
        changed = 0
        paths = [release / arm / "data" / f"{split}.jsonl" for arm in ARMS]
        for arm, path in zip(ARMS, paths, strict=True):
            if digest(path) != configs[arm]["jsonl_sha256"][split]:
                raise ValueError("One frozen Swift dataset changed")
        n=0
        with paths[0].open(encoding="utf-8") as lf, paths[1].open(encoding="utf-8") as rf:
            for line1,line2 in zip_longest(lf,rf):
                a,b=json.loads(line1),json.loads(line2)
                identifier=a["id"]
                if identifier!=b["id"] or identifier in all_ids or a["images"]!=b["images"] or len(a["images"])!=1:
                    raise ValueError("Arms select different images or duplicate one original row")
                image,=a["images"]
                if media[image]["split"] != split:
                    raise ValueError("Image split is not preserved")
                roles = ([x["role"] for x in a["messages"]], [x["role"] for x in b["messages"]])
                if roles != (["user","assistant"],["user","assistant"]):
                    raise ValueError("Native paired format does not preserve train roles")
                order_hash.update(json.dumps([identifier,image,media[image]["sha256"]],separators=(",",":")).encode()+b"\n")
                changed += a["messages"]!=b["messages"]
                all_ids.add(identifier)
                n+=1
        if n!=count or (split=="dev" and changed!=0) or (split=="train" and changed!=count):
            raise ValueError("Paired training objective or common development rows are incomplete")
        paired[split]={"rows":n,"row_id_image_sha256":order_hash.hexdigest(),"different_messages":changed}
    return {"paired":paired,"release_sha256":RELEASE_SHA,"external_sha256":EXTERNAL_SHA,
        "manifest_sha256":frozen["training_manifest_sha256"],"shared_images":25600,
        "blind_media_counts":[1600,128],"combined_cross_split_image_overlap":0,
        "formal_training_authorized_by_release":frozen["formal_training_authorized"]}


def prepare(project, stage, suite):
    model = verify_model(project)
    suite.mkdir(mode=0o700)
    aggregate=stage/"model"/"InternVL3_5-8B-HF"
    aggregate.mkdir(parents=True,mode=0o700)
    for name, item in model.items():
        (aggregate/name).symlink_to(item["source"])
    verify_model(project,aggregate)
    sw=project/SWIFT
    if digest(sw)!=SWIFT_SHA:
        raise ValueError("The canonical Swift command entry changed")
    pins={str(aggregate/name):item["SHA256"] for name,item in model.items()}
    pins[str(sw)]=SWIFT_SHA
    volumes={item["source"]:item["source"] for item in model.values()}
    volumes.update({str(project/RUNTIME_SITE):"/swift-runtime/site",
                    str(project/FRAMEWORK):str(project/FRAMEWORK)})
    denied=deny_roots(project)
    if any(contains(Path(path), block) for path in (str(aggregate),str(sw),*volumes,*volumes.values()) for block in denied):
        raise ValueError("The model or runtime ancestry overlaps independent evaluation assets")
    config={"schema":1,"model":str(aggregate),"container":str(project/"containers/dtk26-sandbox-r1"),
        "apptainer":APP,"swift_entry":str(sw),"pythonpath":["/swift-runtime/site",str(project/FRAMEWORK)],
        "bind_ro":volumes,"pins":pins,"isolated_training_view":{
            "media":str(training_media(project)),"evaluation":str(denied[0])},"external_blind_root":str(denied[1])}
    sha=save(suite/"runtime.json",config)
    for arm in ARMS:
        here=suite/arm/"data"
        here.mkdir(parents=True,mode=0o700)
        for leaf in ("train.jsonl","dev.jsonl","data.json","media.json"):
            os.link(project/RELEASE/arm/"data"/leaf,here/leaf)
    report={"data":inspect_pair(project),"model_member_count":17,"model_shards":4,
        "model_logical_bytes":MODEL_BYTES,"large_model_payload_bytes_read":0,"runtime_sha256":sha,
        "effective_batch":WORLD*ACCUMULATION,"horizon":HORIZON,"technical_updates_per_arm":2}
    save(suite/"preflight-host.json",report)
    return report


if __name__=="__main__":
    ap=ArgumentParser(description=__doc__)
    for n in ("project","stage","suite"):
        ap.add_argument("--"+n,type=Path,required=True)
    a=ap.parse_args()
    print(json.dumps(prepare(a.project.resolve(strict=True),a.stage,a.suite),sort_keys=True))
