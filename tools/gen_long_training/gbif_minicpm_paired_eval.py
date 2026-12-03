"""Evaluate the frozen GBIF CP256 and bare MiniCPM on identical blind image requests."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
from random import Random
import re
import shlex
import shutil
import statistics
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

import dataset


ARMS = ("base", "cp256")
HEX = re.compile(r"[0-9a-f]{64}", re.ASCII)
BINOMIAL = re.compile(r"[A-Z][a-z]+ [a-z]+", re.ASCII)
THINK = re.compile(r"\s*<think>(.*?)</think>\s*(.*?)\s*", re.DOTALL)
ROWS, GROUPS, SPECIES, CAP = 293, 71, 32, 128
ORIGINAL_PROMPT = "<image>\nWhat is the scientific species name of the pictured organism?"


def read(path):
    return json.loads(path.read_bytes())


def wire(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")) + "\n"


def write(path, value):
    with path.open("x", encoding="utf8", newline="\n") as stream:
        stream.write(wire(value))


def pinned(path, expected):
    if not isinstance(expected, str) or not HEX.fullmatch(expected) or dataset.file_hash(path) != expected:
        raise ValueError(f"Frozen artifact differs: {path.name}")
    return path


def indexed(records):
    out = {}
    for row in records:
        key = row["id"]
        if not isinstance(key, str) or not HEX.fullmatch(key) or key in out:
            raise ValueError("Expected one record per original image-content digest")
        out[key] = row
    return out


def project_path(project, path):
    value = (project / path).resolve(strict=True)
    if value == project or not value.is_relative_to(project):
        raise ValueError("A private data or model dependency leaves the shared project")
    return value


def original(project, claim, require_training=True):
    run = project_path(project, claim["run"])
    receipt = read(pinned(run / "dataset/receipt.json", claim["dataset_sha256"]))
    counts = receipt["class_counts"]["train"]
    if (receipt["dataset_name"] != "MiniCPM 野外物种识别" or receipt["rows"]["test"] != ROWS
            or receipt["groups"]["test"] != GROUPS or receipt["output_sha256"]["test"] != claim["blind_input_sha256"]
            or receipt["blind_gold_sha256"] != claim["blind_gold_sha256"]
            or receipt["source_release_sha256"] != claim["publisher_receipt_sha256"]
            or len(counts) != claim["training_species"] or sum(counts.values()) != receipt["rows"]["train"]):
        raise ValueError("The original training-class or blind input receipt differs")
    if require_training:
        result = read(pinned(project_path(project, claim["training_result"]), claim["training_result_sha256"]))
        if (result["slurm"] != claim["training_step"] or result["actual_optimizer_updates"] != 256
                or result["base_model"] != str(project_path(project, claim["runtime"]["model"]))
                or result["data_receipt_sha256"] != claim["dataset_sha256"]
                or result["model_manifest_sha256"] != claim["runtime"]["model_manifest_sha256"]):
            raise ValueError("The archived train result does not identify the original CP256 and bare model")
        checkpoint = project_path(project, claim["checkpoint"])
        if Path(result["checkpoint"]).resolve(strict=True) != checkpoint:
            raise ValueError("Original train result checkpoint path differs")
        for name, digest in claim["checkpoint_files"].items():
            pinned(checkpoint / name, digest)
        if (read(checkpoint / "trainer_state.json")["global_step"] != 256
                or any(result["checkpoint_sha256"][name] != digest for name, digest in claim["checkpoint_files"].items()
                       if name.startswith("adapter_"))):
            raise ValueError("Checkpoint step or trained LoRA identity differs")
    return receipt


def prepare(project, home, claim):
    data = original(project, claim, require_training=False)
    source = project_path(project / claim["run"], data["outputs"]["test"])
    items = indexed(dataset.read_manifest(pinned(source, claim["blind_input_sha256"])))
    if len(items) != ROWS:
        raise ValueError("Original blind prompts are incomplete")
    prompt = ORIGINAL_PROMPT
    target = home / "sealed-inputs"
    if target.exists():
        raise ValueError("Sealed inputs already exist and must be reconciled")
    report = []
    with TemporaryDirectory(dir=home, prefix=".gbif-blind-") as temp:
        stage = Path(temp) / "sealed"
        media = stage / "media"
        media.mkdir(parents=True, mode=0o700)
        for ident, row in items.items():
            if (set(row) != {"id", "messages", "images"} or row["messages"] != [{"role": "user", "content": prompt}]
                    or len(row["images"]) != 1 or not Path(row["images"][0]).is_absolute()):
                raise ValueError("Blind input contains an answer or differs from the original unlabelled prompt")
            source = project_path(project, row["images"][0])
            if source.suffix.lower() not in dataset.IMAGES:
                raise ValueError("Only prepared image assets belong in the isolated view")
            destination = media / (ident + source.suffix.lower())
            pinned(source, ident)
            try:
                os.link(source, destination, follow_symlinks=False)
            except OSError:
                with source.open("rb") as f, destination.open("xb") as w:
                    shutil.copyfileobj(f, w)
                pinned(destination, ident)
            request = {"id": ident, "media": "media/" + destination.name, "prompt": prompt}
            report.append({**request, "input_sha256": sha256(wire(request).encode()).hexdigest()})
        with (stage / "prompts.jsonl").open("x", encoding="utf8", newline="\n") as stream:
            for row in report:
                stream.write(wire(row))
        result = {"rows": ROWS, "prompt_policy": "publisher_original_open_response", "source_blind_sha256": claim["blind_input_sha256"],
                  "source_data_receipt_sha256": claim["dataset_sha256"], "gold_opened": False,
                  "prompts_sha256": dataset.file_hash(stage / "prompts.jsonl")}
        write(stage / "receipt.json", result)
        stage.rename(target)
    return result


def sealed_inputs(home, claim, *, check_media=False):
    source = home / "sealed-inputs"
    receipt = read(source / "receipt.json")
    if (receipt["rows"] != ROWS or receipt["gold_opened"] is not False
            or receipt["prompt_policy"] != "publisher_original_open_response"
            or receipt["source_blind_sha256"] != claim["blind_input_sha256"]
            or receipt["source_data_receipt_sha256"] != claim["dataset_sha256"]):
        raise ValueError("Unexpected answer-free preparation identity")
    rows = indexed(dataset.read_manifest(pinned(source / "prompts.jsonl", receipt["prompts_sha256"])))
    if len(rows) != ROWS:
        raise ValueError("Sealed blind request denominator changed")
    expected_prompt = ORIGINAL_PROMPT
    for ident, row in rows.items():
        media = Path(row["media"])
        if (set(row) != {"id", "media", "prompt", "input_sha256"} or media.parent != Path("media")
                or media.stem != ident or media.suffix not in dataset.IMAGES or row["prompt"] != expected_prompt
                or sha256(wire({k: v for k, v in row.items() if k != "input_sha256"}).encode()).hexdigest() != row["input_sha256"]):
            raise ValueError("Sealed media or original instruction was changed")
        if check_media:
            pinned(project_path(source, media), ident)
    return receipt, rows


def mince_answer(raw):
    if not isinstance(raw, str):
        return ""
    match = THINK.fullmatch(raw)
    if match:
        if "<think>" in match[1] or "</think>" in match[1]:
            return ""
        raw = match[2]
    if "<think>" in raw or "</think>" in raw:
        return ""
    return raw.strip()


def canonical_name(raw):
    clean = " ".join(raw.removesuffix(".").split()).casefold().capitalize()
    return clean if BINOMIAL.fullmatch(clean) else None


def answer_record(raw, finish):
    if finish == "length":
        return {"status": "cap", "finish_reason": finish}
    if finish != "stop" or not isinstance(raw, str):
        return {"status": "failed", "finish_reason": finish}
    rendered = mince_answer(raw)
    value = canonical_name(rendered)
    result = {"status": "invalid_name", "finish_reason": finish, "raw": raw}
    if value is not None:
        result.update(status="ok", species=value)
    return result


def engine_for(model_path):
    import torch
    from swift.infer_engine import RequestConfig, TransformersEngine
    from swift.model import get_model_processor
    from swift.template import get_template

    model, processor = get_model_processor(str(model_path), model_type="minicpmv4_6", load_model=True,
                                            download_model=False, device_map={"": 0}, torch_dtype=torch.bfloat16,
                                            attn_impl="sdpa")
    if model is None or getattr(model, "peft_config", {}) or processor.model_meta.template != "minicpmv4_6":
        raise ValueError("Expected the actual bare MiniCPM template and model")
    model.eval().requires_grad_(False)
    template = get_template(processor, template_type="minicpmv4_6", max_length=4096, max_pixels=262144,
                            padding_side="right", padding_free=False, truncation_strategy="raise")
    engine = TransformersEngine(model, template=template, max_batch_size=1)
    options = RequestConfig(max_tokens=CAP, temperature=0, num_beams=1, n=1, stream=False, return_details=True, stop=[])
    config = engine._prepare_generation_config(options)
    if config.do_sample or config.num_beams != 1 or config.max_new_tokens != CAP:
        raise ValueError("The actual MiniCPM generation policy differs")
    return engine, options


def verify_loaded_adapter(engine, checkpoint):
    import torch
    from peft import get_peft_model_state_dict
    from safetensors.torch import load_file

    source = load_file(str(checkpoint / "adapter_model.safetensors"), device="cpu")
    actual = get_peft_model_state_dict(engine.model, adapter_name="gbif_cp256", save_embedding_layers=False)
    if (source.keys() != actual.keys() or not source
            or any(not torch.equal(value.float(), actual[key].detach().cpu().float()) for key, value in source.items())):
        raise ValueError("Actual MiniCPM adapter weights differ from the archived original")


def verify_base(project, runtime):
    manifest = read(pinned(project_path(project, runtime["model_manifest"]), runtime["model_manifest_sha256"]))
    base = project_path(project, runtime["model"])
    if len(manifest["files"]) != 10 or "model.safetensors" not in manifest["files"]:
        raise ValueError("The original MiniCPM model inventory differs")
    for name, spec in manifest["files"].items():
        if pinned(project_path(base, name), spec["SHA256"]).stat().st_size != spec["bytes"]:
            raise ValueError("Original MiniCPM member size changed")
    return base


def worker(project, home, claim):
    import torch
    from swift.infer_engine import AdapterRequest, InferRequest

    step = os.environ.get("SLURM_STEP_ID", "")
    if (not step.isdecimal() or os.environ.get("SLURM_JOB_ID") != claim["parent"]
            or torch.cuda.device_count() != 1 or torch.version.cuda or torch.version.hip != "6.3.26113"):
        raise ValueError("Prediction must use the exact one-DCU native step")
    run = project / claim["run"] / "dataset"
    if ((project / claim["publisher_release"]).exists()
            or any((run / name).exists() for name in ("receipt.json", "train.jsonl", "dev.jsonl", "test.jsonl", "blind-labels.jsonl"))):
        raise ValueError("Original dataset paths, including answers, must be absent in the predictor")
    base_output = project / claim["output"]
    intent = read(base_output / "launch-intent.json")
    pinned(home / "claim.json", intent["claim_sha256"])
    pinned(home / "sealed-inputs/receipt.json", intent["sealed_receipt_sha256"])
    frozen, rows = sealed_inputs(home, claim, check_media=True)
    base = verify_base(project, claim["runtime"])
    checkpoint = project_path(project, claim["checkpoint"])
    for name, digest in claim["checkpoint_files"].items():
        pinned(checkpoint / name, digest)
    engine, options = engine_for(base)
    binding = {"base": None, "cp256": AdapterRequest(name="gbif_cp256", path=str(checkpoint))}
    output = base_output / "predictions"
    output.mkdir(mode=0o700)
    files, counts = {}, {}
    adapter_verified = False
    for arm in ARMS:
        target = output / (arm + ".jsonl")
        status = Counter()
        with target.open("x", encoding="utf8", newline="\n") as stream:
            for key, request in rows.items():
                record = {"id": key, "input_sha256": request["input_sha256"]}
                try:
                    if arm == "base" and getattr(engine.model, "peft_config", {}):
                        raise ValueError("Bare model must be evaluated before any adapter load")
                    image = home / "sealed-inputs" / request["media"]
                    with torch.inference_mode():
                        response, = engine.infer([InferRequest(images=[str(image)],
                                                  messages=[{"role": "user", "content": request["prompt"]}])],
                                                 options, use_tqdm=False, adapter_request=binding[arm])
                    if isinstance(response, Exception):
                        raise response
                    choice, = response.choices
                    record.update(answer_record(choice.message.content, choice.finish_reason))
                except (OSError, RuntimeError, TypeError, ValueError) as error:
                    record.update(status="failed", error_type=type(error).__name__)
                if arm == "cp256" and record["status"] != "failed" and not adapter_verified:
                    verify_loaded_adapter(engine, checkpoint)
                    adapter_verified = True
                stream.write(wire(record))
                stream.flush()
                status[record["status"]] += 1
        files[arm], counts[arm] = dataset.file_hash(target), dict(status)
    result = {"step": claim["parent"] + "." + step, "rows": ROWS, "generation_cap": CAP,
              "source_prompt_sha256": frozen["prompts_sha256"], "prediction_sha256": files, "counts": counts,
              "bare_model_sha256": claim["runtime"]["model_manifest_sha256"],
              "trained_adapter_sha256": claim["checkpoint_files"]["adapter_model.safetensors"],
              "adapter_values_verified": adapter_verified, "gold_opened": False, "model_loads": 1}
    write(output / "native-receipt.json", result)
    return result


def metrics(rows, taxonomy):
    truth, choices, status = Counter(), Counter(), Counter()
    correct = Counter()
    for expected, got, state in rows:
        truth[expected] += 1
        status[state] += 1
        if got is not None:
            choices[got] += 1
            if expected == got:
                correct[expected] += 1
    by_species = {
        name: {"n": truth[name], "predicted": choices[name], "correct": correct[name],
               "recall": correct[name] / truth[name] if truth[name] else None,
               "f1": 2 * correct[name] / (truth[name] + choices[name]) if truth[name] + choices[name] else 0.0}
        for name in taxonomy
    }
    return {"rows": len(rows), "accuracy": sum(correct.values()) / len(rows),
            "macro_f1": statistics.fmean(value["f1"] for value in by_species.values()),
            "status": dict(status), "non_valid_rate": (len(rows) - status["ok"]) / len(rows),
            "outside_blind_taxonomy": sum(choices[name] for name in choices.keys() - set(taxonomy)), "by_species": by_species}


def bootstrapped(groups, taxonomy, repeats=2000):
    """Resample paired source/near-duplicate connected groups, never individual prediction rows."""
    if len(groups) < 2:
        raise ValueError("Paired evaluation requires independent groups")
    rng = Random(20261204)
    names = sorted(groups)

    def effect(chosen):
        left, right = [], []
        for value in chosen:
            left.extend(groups[value]["base"])
            right.extend(groups[value]["cp256"])
        return metrics(right, taxonomy)["macro_f1"] - metrics(left, taxonomy)["macro_f1"]

    effects = sorted(effect(rng.choices(names, k=len(names))) for _ in range(repeats))
    return {"macro_f1_delta": effect(names), "paired_group_delta_95_ci": [effects[int(.025 * repeats)],
            effects[int(.975 * repeats)]], "groups": len(groups), "resamples": repeats}


def terminal_scope(launch, receipt, claim, command):
    if (receipt["step"] != launch["step"] or not re.fullmatch(claim["parent"] + r"\.[0-9]+", receipt["step"])
            or receipt["rows"] != ROWS or receipt["generation_cap"] != CAP or receipt["model_loads"] != 1
            or receipt["gold_opened"] is not False
            or receipt["trained_adapter_sha256"] != claim["checkpoint_files"]["adapter_model.safetensors"]
            or receipt["bare_model_sha256"] != claim["runtime"]["model_manifest_sha256"]
            or set(receipt["prediction_sha256"]) != set(ARMS)):
        raise ValueError("The original paired inference receipt differs")
    records = command("sacct", "-nP", "-S", claim["accounting_start"], "-j", receipt["step"],
                      "-o", "JobIDRaw,JobName%120,State,ExitCode,AllocTRES").splitlines()
    record, = [line.split("|") for line in records if line.startswith(receipt["step"] + "|")]
    if record[:4] != [receipt["step"], claim["label"], "COMPLETED", "0:0"] or "gres/dcu=1" not in record[4].split(","):
        raise ValueError("Need successful exact native one-DCU inference before opening gold")


def score(project, home, claim):
    from dispatch_domain_training_batch import command

    source = original(project, claim, require_training=False)
    output = project_path(project, claim["output"])
    target = output / "score.json"
    if target.exists():
        raise ValueError("This blind comparison already has an independent score")
    prediction_dir = output / "predictions"
    native = read(prediction_dir / "native-receipt.json")
    submission = read(output / "submission.json")
    terminal_scope(submission, native, claim, command)
    prepared, prompts = sealed_inputs(home, claim)
    if (read(output / "launch-intent.json")["sealed_receipt_sha256"] != dataset.file_hash(home / "sealed-inputs/receipt.json")
            or prepared["prompts_sha256"] != native["source_prompt_sha256"]):
        raise ValueError("Prediction identity differs from the original frozen blind inputs")
    observed = {}
    for arm in ARMS:
        path = pinned(prediction_dir / (arm + ".jsonl"), native["prediction_sha256"][arm])
        rows = indexed(dataset.read_manifest(path))
        if rows.keys() - prompts.keys():
            raise ValueError("Model produced predictions outside the frozen holdout")
        states = Counter()
        for ident, record in rows.items():
            if record["input_sha256"] != prompts[ident]["input_sha256"]:
                raise ValueError("Image and inference prompt pairing differs")
            if record["status"] not in {"ok", "cap", "invalid_name", "failed"}:
                raise ValueError("Unknown terminal request state")
            if record["status"] == "ok" and (not isinstance(record.get("species"), str)
                                             or not BINOMIAL.fullmatch(record["species"])):
                raise ValueError("Well-formed open response must be a scientific binomial")
            if record["status"] != "ok" and record.get("species") is not None:
                raise ValueError("Failed prediction cannot carry a classified label")
            states[record["status"]] += 1
        if dict(states) != native["counts"][arm]:
            raise ValueError("Native request counts and immutable output differ")
        observed[arm] = rows
    if (home / "sealed-inputs/blind-labels.jsonl").exists():
        raise ValueError("Answers must not reside in the predictor scope")
    publisher = project_path(project, claim["publisher_release"])
    release = read(pinned(publisher / "receipt.json", claim["publisher_receipt_sha256"]))
    gold_meta, assets_meta = (release["outputs"][k] for k in ("gold", "assets"))
    if (release["version_id"] != publisher.name or release["counts"]["blind"]["species"] != SPECIES
            or gold_meta["sha256"] != claim["blind_gold_sha256"] or assets_meta["sha256"] != claim["publisher_assets_sha256"]):
        raise ValueError("Published gold and group identities do not match")
    gold_path = project_path(publisher, gold_meta["path"])
    gold = indexed(dataset.read_manifest(pinned(gold_path, claim["blind_gold_sha256"])))
    asset_path = project_path(publisher, assets_meta["path"])
    assets = indexed(row for row in dataset.read_manifest(pinned(asset_path, claim["publisher_assets_sha256"]))
                     if row["split"] == "blind")
    if gold.keys() != prompts.keys() or assets.keys() != gold.keys() or len({r["group"] for r in assets.values()}) != GROUPS:
        raise ValueError("Gold IDs or original source/near-duplicate group partition differ")
    data = defaultdict(lambda: {arm: [] for arm in ARMS})
    raw_scores = {arm: [] for arm in ARMS}
    taxonomy = sorted({row["label"] for row in gold.values()})
    train_counts = source["class_counts"]["train"]
    if len(taxonomy) != SPECIES or any(name not in train_counts or canonical_name(name) != name for name in taxonomy):
        raise ValueError("Published blind taxonomy is inconsistent with the frozen train counts")
    rare = sorted(taxonomy, key=lambda name: (train_counts[name], name))[:8]
    for ident, row in gold.items():
        expected, asset = row["label"], assets[ident]
        if asset["label"] != expected or not isinstance(asset["group"], str) or not asset["group"]:
            raise ValueError("Blind truth or group is outside the fixed publisher inventory")
        for arm in ARMS:
            result = observed[arm].get(ident, {})
            triple = (expected, result.get("species"), result.get("status", "missing"))
            data[asset["group"]][arm].append(triple)
            raw_scores[arm].append(triple)
    absolute = {arm: metrics(raw_scores[arm], taxonomy) for arm in ARMS}
    for arm in ARMS:
        values = absolute[arm]["by_species"]
        known = [values[name]["recall"] for name in rare]
        if any(value is None for value in known):
            raise ValueError("Missing preregistered minority species support")
        absolute[arm]["minority_macro_recall"] = statistics.fmean(known)
    comparison = bootstrapped(data, taxonomy)
    limits = claim["quality_gate"]
    passed = (native["adapter_values_verified"] is True and comparison["macro_f1_delta"] >= limits["macro_f1_gain"]
              and comparison["paired_group_delta_95_ci"][0] > 0
              and absolute["cp256"]["non_valid_rate"] <= limits["max_candidate_non_valid_rate"]
              and absolute["cp256"]["minority_macro_recall"] - absolute["base"]["minority_macro_recall"]
                  >= limits["minority_recall_min_delta"])
    result = {"step": native["step"], "original_training_step": claim["training_step"],
              "native_receipt_sha256": dataset.file_hash(prediction_dir / "native-receipt.json"),
              "summary": absolute, "paired": comparison, "minority_species_defined_using_train_image_counts": rare,
              "candidate_gate_pass": passed, "adapter_values_verified": native["adapter_values_verified"],
              "row_count": ROWS, "group_count": GROUPS, "group_scope": "published source URL and near-duplicate groups",
              "gold_opened_on_host_after_terminal": True, "optimizer_updates": 0}
    write(target, result)
    return result


def check_and_render(project, home, claim):
    from dispatch_domain_training_batch import admit, command, slurm_steps

    for name, expected in claim["source_files"].items():
        pinned(project_path(home, name), expected)
    meta = original(project, claim)
    receipt, prepared = sealed_inputs(home, claim)
    src = project_path(project / claim["run"], meta["outputs"]["test"])
    original_rows = indexed(dataset.read_manifest(pinned(src, claim["blind_input_sha256"])))
    if (prepared.keys() != original_rows.keys() or receipt["taxonomy"] != meta["taxonomy"]
            or any(original_rows[k]["messages"] != [{"role": "user", "content": row["prompt"]}] for k, row in prepared.items())):
        raise ValueError("Private source does not agree with the sealed public prompt view")
    original_step = claim["training_step"]
    found = command("sacct", "-nP", "-S", claim["accounting_start"], "-j", original_step, "-o", "JobIDRaw,State,ExitCode").splitlines()
    if [line for line in found if line.startswith(original_step + "|")] != [original_step + "|COMPLETED|0:0"]:
        raise ValueError("No original successful CP256 training terminal")
    parent, label, (node,) = claim["parent"], claim["label"], claim["nodes"]
    prior = command("sacct", "-nP", "-S", claim["accounting_start"], "-j", parent, "-o", "JobIDRaw,JobName%120")
    out = project / claim["output"]
    if (out.exists() or any(line.split("|")[-1].strip() == label for line in prior.splitlines())
            or any(row.get("Name") == label for row in slurm_steps(parent))):
        raise ValueError("One evaluation already records this immutable scope")
    if claim["cards"] != 1:
        raise ValueError("Unexpected research card budget")
    admit(home, dict(claim, cards=8))
    runtime = claim["runtime"]
    base, framework, manifest = (project_path(project, runtime[k]) for k in ("model", "framework", "model_manifest"))
    pinned(manifest, runtime["model_manifest_sha256"])
    ck = project_path(project, claim["checkpoint"])
    members = [ck / n for n in claim["checkpoint_files"]]
    mounts = [f"{p}:{p}:ro" for p in (home, base, framework, manifest, *members)]
    mounts.extend(f"{project_path(project, path)}:{target}:ro" for target, path in runtime["mounts"].items())
    mounts.extend((f"{out}:{out}:rw", "/opt/hyhal:/opt/hyhal:ro"))
    cache = out / "cache"
    settings = dict(HOME=cache, HF_HOME=cache, XDG_CACHE_HOME=cache / "xdg", MIOPEN_USER_DB_PATH=cache / "miopen-db",
                    MIOPEN_CUSTOM_CACHE_DIR=cache / "miopen-kernels", HF_HUB_OFFLINE=1, TRANSFORMERS_OFFLINE=1,
                    OMP_NUM_THREADS=2, PYTHONNOUSERSITE=1, PYTHONPATH=f"/vision:/processor:/swift-runtime/site:{framework}")
    body = "set -e; source /opt/dtk/env.sh; exec " + shlex.join([
        "env", *(f"{k}={v}" for k, v in settings.items()), "python3", "-B", str(Path(__file__).resolve()),
        "worker", str(project), str(home)])
    argv = ["srun", f"--jobid={parent}", "--nodes=1", "--ntasks=1", "--exact", "--gres=dcu:1",
            f"--mem={claim['memory_MiB']}M", "--immediate=12", "--kill-on-bad-exit=1", f"--time={claim['minutes']}",
            f"--nodelist={node}", f"--job-name={label}", "env", "-u", "APPTAINER_BIND", "-u", "APPTAINER_BINDPATH",
            "-u", "APPTAINER_MOUNT", "-u", "SINGULARITY_BIND", "-u", "SINGULARITY_BINDPATH", "-u", "SINGULARITY_MOUNT",
            runtime["apptainer"], "exec", "--rocm", "--no-mount", "home,cwd,hostfs,bind-paths", "--bind", ",".join(mounts),
            str(project_path(project, runtime["container"])), "/bin/bash", "-c", body]
    return out, argv


def submit(project, home, claim):
    from dispatch_domain_training_batch import admit, slurm_steps

    out, argv = check_and_render(project, home, claim)
    out.mkdir(mode=0o700)
    for leaf in ("miopen-db", "miopen-kernels", "xdg"):
        (out / "cache" / leaf).mkdir(parents=True, mode=0o700)
    write(out / "launch-intent.json", {"argv": argv, "claim_sha256": dataset.file_hash(home / "claim.json"),
                                       "sealed_receipt_sha256": dataset.file_hash(home / "sealed-inputs/receipt.json")})
    admit(home, dict(claim, cards=8))
    with (out / "supervisor.log").open("xb") as stream:
        proc = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=stream, stderr=stream, cwd="/",
                                start_new_session=True, env=dict(os.environ, TZ="UTC", LC_ALL="C"))
    write(out / "supervisor.json", {"pid": proc.pid})
    for _ in range(8):
        matches = [row for row in slurm_steps(claim["parent"]) if row.get("Name") == claim["label"]]
        if matches:
            step, = matches
            result = {"step": step["StepId"], "state": step["State"], "tres": step["TRES"],
                      "node": step["NodeList"], "pid": proc.pid}
            write(out / "submission.json", result)
            return result
        if proc.poll() is not None:
            break
        time.sleep(1)
    return {"state": "NATIVE_STEP_UNCONFIRMED", "supervisor_rc": proc.poll(), "pid": proc.pid}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("seal", "preflight", "submit", "worker", "score"))
    parser.add_argument("project", type=Path)
    parser.add_argument("home", type=Path)
    args = parser.parse_args()
    project = args.project.resolve(strict=True)
    home = project_path(project, args.home)
    claim = read(home / "claim.json")
    if args.action != "worker":
        sys.path.insert(0, str(home / "tools"))
    if args.action == "preflight":
        out, argv = check_and_render(project, home, claim)
        result = {"state": "PREFLIGHT_ONLY", "output": str(out), "argv": argv}
    else:
        result = {"seal": prepare, "submit": submit, "worker": worker, "score": score}[args.action](project, home, claim)
    print(wire(result), end="")


if __name__ == "__main__":
    main()
