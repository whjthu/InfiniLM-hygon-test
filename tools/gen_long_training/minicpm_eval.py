"""Generate and score an independent paired MiniCPM TextVQA holdout."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys

import dataset
from textvqa_numeric import DATASET_NAMES

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS))
from textvqa_effect import ANNOTATIONS_SHA256, annotations, official_evaluator, score_answer, score_arm
from training_pipeline_contracts import need_shared_storage
from collect_cluster_workbench_slurm import fields, read
from m01_training import _parent_node_list
from tuning_queue import user_held_nodes


ARMS = ("base", "adapter")
EMPTY_THINK_ANSWER = re.compile(r"\s*<think>\s*</think>\s*(.*?)\s*", re.DOTALL)
THINK_ANSWER = re.compile(r"\s*<think>(.*?)</think>\s*(.*?)\s*", re.DOTALL)
POLICIES = ("raw", "empty-think-prefix-v1", "short-answer-v1")


def short_answer(answer):
    match = THINK_ANSWER.fullmatch(answer)
    if match:
        if "<think>" in match[1] or "</think>" in match[1]:
            raise ValueError("Nested thinking block")
        answer = match[2]
    if not answer.strip() or "<think>" in answer or "</think>" in answer:
        raise ValueError("Missing final short answer")
    return answer.strip()


def holdout(run):
    ready = json.loads((run / "dataset/receipt.json").read_bytes())
    if ready.get("dataset_name") != "TextVQA 0.5.1 OCR" and ready.get("dataset_name") not in DATASET_NAMES:
        raise ValueError("Expected the frozen independent MiniCPM OCR data")
    manifest = dataset.pinned(run, ready["outputs"]["test"], ready["output_sha256"]["test"])
    rows = dataset.read_manifest(manifest)
    if not rows or any(set(row) != {"question_id", "image", "image_id", "question", "image_sha256"} for row in rows):
        raise ValueError("Invalid or non-answerless holdout")
    ids = [row["question_id"] for row in rows]
    if any(type(ident) is not int or ident < 0 for ident in ids) or len(set(ids)) != len(rows):
        raise ValueError("Duplicate or invalid evaluation ID")
    return ready, rows


def inference_engine(model_path, max_tokens):
    import torch
    from swift.infer_engine import RequestConfig, TransformersEngine
    from swift.model import get_model_processor
    from swift.template import get_template

    loaded, processor = get_model_processor(str(model_path), model_type="minicpmv4_6", load_model=True,
                                             download_model=False, device_map={"": 0}, torch_dtype=torch.bfloat16,
                                             attn_impl="sdpa")
    if loaded is None or hasattr(loaded, "peft_config") or processor.model_meta.template != "minicpmv4_6":
        raise ValueError("Evaluation did not load a naked original MiniCPM base")
    loaded.eval()
    loaded.requires_grad_(False)
    template = get_template(processor, template_type="minicpmv4_6", max_length=4096, max_pixels=262144,
                            padding_side="right", padding_free=False, truncation_strategy="raise")
    engine = TransformersEngine(loaded, template=template, max_batch_size=1)
    generation = RequestConfig(max_tokens=max_tokens, temperature=0, num_beams=1, n=1, stream=False,
                               return_details=True, stop=[])
    actual = engine._prepare_generation_config(generation)
    if actual.do_sample or actual.num_beams != 1 or actual.max_new_tokens != max_tokens:
        raise ValueError("Unfrozen greedy generation policy")
    return engine, generation


def generate(run, training_result, model_path, output, policy, read_holdout=holdout, *, arms=ARMS):
    if not os.environ.get("SLURM_STEP_ID", "").isdecimal():
        raise ValueError("Generate only inside an owned live numbered step")
    if not arms or len(arms) != len(set(arms)) or not set(arms) <= set(ARMS):
        raise ValueError("Expected distinct supported prediction arms")
    import torch
    from swift.infer_engine import AdapterRequest, InferRequest

    if torch.cuda.device_count() != 1:
        raise ValueError("Evaluation requires one explicitly assigned visible card")
    result = json.loads(training_result.read_bytes())
    if (result["base_model"] != str(model_path) or
            result["data_receipt_sha256"] != dataset.file_hash(run / "dataset/receipt.json")):
        raise ValueError("Evaluation base model or dataset differs from the accepted training")
    checkpoint = Path(result["checkpoint"]).resolve(strict=True)
    expected = {}
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        expected[name] = result["checkpoint_sha256"][name]
        dataset.pinned(checkpoint, name, expected[name])
    ready, rows = read_holdout(run)
    active = {}
    for row in rows:
        path = Path(row["image"]).resolve(strict=True)
        expected_sha = row["image_sha256"]
        if path not in active:
            active[path] = dataset.file_hash(path)
        if active[path] != expected_sha:
            raise ValueError("Frozen holdout image changed")
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    engine, generation = inference_engine(model_path, 128 if policy == "short-answer-v1" else 32)
    files, counts = {}, {}
    for arm in arms:
        adapter = None if arm == "base" else AdapterRequest(name="minicpm_long_eval", path=str(checkpoint))
        path = output / f"{arm}.jsonl"
        failed = 0
        with path.open("x", encoding="utf-8") as stream:
            for row in rows:
                result = dict(question_id=row["question_id"])
                try:
                    prompt = "<image>\n" + row["question"]
                    if policy == "short-answer-v1":
                        prompt += "\nReply with only the shortest answer supported by the image. Do not explain."
                    with torch.inference_mode():
                        response, = engine.infer([InferRequest(
                            messages=[{"role": "user", "content": prompt}],
                            images=[row["image"]])], generation, use_tqdm=False, adapter_request=adapter)
                    if isinstance(response, BaseException):
                        raise response
                    choice, = response.choices
                    answer = choice.message.content
                    if not isinstance(answer, str) or not answer.strip() or choice.finish_reason == "length":
                        raise ValueError("Empty or capped generation")
                    if policy == "empty-think-prefix-v1":
                        from textvqa_effect import EMPTY_THINK_PREFIX
                        body = answer.removeprefix(EMPTY_THINK_PREFIX)
                        if body == answer or not body.strip() or "<think>" in body or "</think>" in body:
                            raise ValueError("Expected the frozen MiniCPM answer policy")
                    if policy == "short-answer-v1":
                        result["original_answer"] = answer
                        answer = short_answer(answer)
                    if arm == "adapter" and "minicpm_long_eval" not in getattr(engine.model, "peft_config", {}):
                        raise ValueError("Final adapter was not loaded")
                    result.update(status="scored", answer=answer, finish_reason=choice.finish_reason)
                except (RuntimeError, ValueError, TypeError) as error:
                    result.update(status="failed", reason=type(error).__name__)
                    failed += 1
                stream.write(json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n")
                stream.flush()
        files[arm] = dict(path=path.name, sha256=dataset.file_hash(path))
        counts[arm] = dict(completed=len(rows) - failed, failed=failed)
    for name, digest in expected.items():
        dataset.pinned(checkpoint, name, digest)
    dataset.write(output / "predictions.json", dict(planned=len(rows), arms=files, counters=counts,
                  model=str(model_path), checkpoint=str(checkpoint), adapter_sha256=expected, policy=policy,
                  heldout_sha256=ready["output_sha256"]["test"],
                  slurm=os.environ["SLURM_JOB_ID"] + "." + os.environ["SLURM_STEP_ID"]))


def score(run, output, annotations_path, framework, result_path, policy):
    ready, rows = holdout(run)
    verified = json.loads((output / "predictions.json").read_bytes())
    if (verified["heldout_sha256"] != ready["output_sha256"]["test"] or verified["planned"] != len(rows)
            or set(verified["arms"]) != set(ARMS) or verified["policy"] != policy):
        raise ValueError("Predictions differ from the frozen holdout plan")
    if dataset.file_hash(annotations_path) != ANNOTATIONS_SHA256:
        raise ValueError("Official TextVQA annotations changed")
    gold = annotations(annotations_path.read_bytes())
    scorer = official_evaluator(framework)
    ids = [str(row["question_id"]) for row in rows]
    scores = {}
    ledger = {}
    for arm, original in verified["arms"].items():
        path = dataset.pinned(output, original["path"], original["sha256"])
        scoring_policy = "raw" if policy == "short-answer-v1" else policy
        samples = score_arm(path.read_bytes(), path.name, ids, gold, scorer, scoring_policy)
        failed = sum(row["status"] == "failed" for row in samples)
        if {"completed": len(rows) - failed, "failed": failed} != verified["counters"][arm]:
            raise ValueError("Original prediction denominator differs")
        ledger[arm] = samples
        scores[arm] = dict(accuracy=sum(row["textvqa_credit_x30"] for row in samples) / (30 * len(rows)),
                           failed=failed, completed=len(rows) - failed)
    inventory = output / "official-credits.json"
    dataset.write(inventory, ledger)
    delta = scores["adapter"]["accuracy"] - scores["base"]["accuracy"]
    result = dict(planned=len(rows), completed=scores["adapter"]["completed"], failed=scores["adapter"]["failed"],
                  scores=scores, accuracy_delta=delta, per_sample_sha256=dataset.file_hash(inventory),
                  prediction_receipt_sha256=dataset.file_hash(output / "predictions.json"),
                  heldout_scope=ready["holdout_scope"], slurm=verified["slurm"], policy=policy)
    dataset.write(result_path, result)
    return result


def diagnose_raw_holdout(run, output, annotations_path, framework, original_result, result_path):
    """Rescore archived raw predictions without promoting an evaluation with generation failures."""
    ready, rows = holdout(run)
    receipt_path = output / "predictions.json"
    receipt = json.loads(receipt_path.read_bytes())
    original = json.loads(original_result.read_bytes())
    planned = len(rows)
    if (receipt["policy"] != "raw" or original["policy"] != "raw"
            or original["prediction_receipt_sha256"] != dataset.file_hash(receipt_path)
            or receipt["heldout_sha256"] != ready["output_sha256"]["test"]
            or receipt["planned"] != planned or original["planned"] != planned
            or set(receipt["arms"]) != set(ARMS) or original["slurm"] != receipt["slurm"]):
        raise ValueError("Expected the same frozen raw evaluation and holdout")
    if dataset.file_hash(annotations_path) != ANNOTATIONS_SHA256:
        raise ValueError("Official TextVQA annotations changed")
    gold = annotations(annotations_path.read_bytes())
    evaluator = official_evaluator(framework)
    ids = [str(row["question_id"]) for row in rows]
    results = {}
    for arm, pin in receipt["arms"].items():
        source = dataset.pinned(output, pin["path"], pin["sha256"])
        raw = source.read_bytes()
        samples = score_arm(raw, source.name, ids, gold, evaluator, "raw")
        raw_credit = sum(sample["textvqa_credit_x30"] for sample in samples)
        failed = sum(sample["status"] == "failed" for sample in samples)
        if original["scores"][arm] != dict(accuracy=raw_credit / (30 * planned),
                                           completed=planned - failed, failed=failed):
            raise ValueError("Original scores cannot be reproduced")
        if receipt["counters"][arm] != dict(completed=planned - failed, failed=failed):
            raise ValueError("Archived generation counters do not match the predictions")
        credit = malformed = 0
        for line in raw.splitlines():
            record = json.loads(line)
            if record["status"] == "failed":
                continue
            match = EMPTY_THINK_ANSWER.fullmatch(record["answer"])
            answer = match[1].strip() if match else ""
            if not answer or "<think>" in answer or "</think>" in answer:
                malformed += 1
                continue
            credit += score_answer(evaluator, answer, gold[str(record["question_id"])], "raw")
        results[arm] = dict(planned=planned, original_failures=failed, invalid_answer_envelopes=malformed,
                            raw_credit_x30=raw_credit, answer_credit_x30=credit,
                            answer_only_accuracy=credit / (30 * planned), prediction_sha256=pin["sha256"])
    result = dict(kind="answer_extraction_diagnostic", slurm=receipt["slurm"],
                  original_result_sha256=dataset.file_hash(original_result),
                  answer_policy="single-empty-think-envelope", scores=results,
                  answer_only_delta=results["adapter"]["answer_only_accuracy"] - results["base"]["answer_only_accuracy"])
    with result_path.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return result


def launch(run, project, training_config, training_result, annotations_path, output, parent, node, minutes, policy):
    from minicpm import validate, wait_for_successful_step

    if (not run.is_relative_to(project) or not output.is_relative_to(run) or
            not Path(__file__).resolve().is_relative_to(project)):
        raise ValueError("Evaluation must stay in the shared project")
    if not re.fullmatch(r"[0-9]+", parent) or not re.fullmatch(r"[A-Za-z0-9-]+", node) or not 1 <= minutes <= 1440:
        raise ValueError("Invalid isolated evaluation scope")
    if node in user_held_nodes(project) or node not in read("scontrol", "show", "hostnames", _parent_node_list(parent)):
        raise ValueError("Evaluation node is outside the owned, available pool")
    label = "minicpm-ocr-eval-" + run.name
    if policy == "short-answer-v1":
        label = "minicpm-ocr-eval-short-" + sha256(str(output).encode()).hexdigest()[:16]
    if not re.fullmatch(r"minicpm-ocr-eval-[a-z0-9-]{1,44}", label):
        raise ValueError("Invalid isolated run name")
    if any(fields(line).get("Name") == label for line in read("scontrol", "show", "step", "-o", parent)):
        raise ValueError("Original evaluation label exists; reconcile before retry")
    config = validate(json.loads(training_config.read_bytes()))
    accepted = json.loads(training_result.read_bytes())
    if accepted["config_sha256"] != dataset.file_hash(training_config):
        raise ValueError("Expected exact training runtime configuration for cold evaluation")
    _, heldout = holdout(run)
    if not heldout or dataset.file_hash(annotations_path) != ANNOTATIONS_SHA256:
        raise ValueError("Missing frozen heldout split or official annotations")
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    dataset.write(output / "intent.json", {"label": label, "node": node, "parent": parent, "items": len(heldout),
                                             "checkpoint": accepted["checkpoint"], "policy": policy})
    assets = config["assets"]
    command = ["python3", "-B", str(Path(__file__).resolve()), "generate", str(run), str(training_result),
               assets["model"], str(output / "predictions"), "--policy", policy]
    subprocess.run(["srun", f"--jobid={parent}", "--nodes=1", "--ntasks=1", "--gres=dcu:1", "--exclusive",
                    "--mem=64000M", "--kill-on-bad-exit=1", "--immediate=60",
                    f"--time={minutes}", f"--nodelist={node}", f"--job-name={label}",
                    *evaluation_container(project, output, assets, command)], check=True)
    pred = output / "predictions"
    step = json.loads((pred / "predictions.json").read_bytes())["slurm"]
    wait_for_successful_step(step, label)
    return score(run, pred, annotations_path, Path(assets["framework"]), output / "result.json", policy)


def evaluation_container(project, output, assets, command):
    cache = output / "runtime-cache"
    for directory in ("miopen-db", "miopen-kernels", "xdg"):
        (cache / directory).mkdir(parents=True, exist_ok=True)
    binds = [f"{project}:{project}", "/opt/hyhal:/opt/hyhal:ro", f"{assets['model']}:{assets['model']}:ro",
             f"{assets['swift']}:/swift-runtime:ro", f"{assets['vision']}:/vision:ro",
             f"{assets['processor']}:/processor:ro", f"{assets['framework']}:{assets['framework']}:ro"]
    overrides = dict(HOME=str(cache), HF_HOME=str(cache), MIOPEN_USER_DB_PATH=str(cache / "miopen-db"),
                     MIOPEN_CUSTOM_CACHE_DIR=str(cache / "miopen-kernels"), XDG_CACHE_HOME=str(cache / "xdg"),
                     HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", OMP_NUM_THREADS="2", PYTHONNOUSERSITE="1",
                     PYTHONPATH=f"/vision:/processor:/swift-runtime/site:{assets['framework']}")
    body = "set -e; source /opt/dtk/env.sh; exec " + shlex.join(["env", *(f"{k}={v}" for k, v in overrides.items()), *command])
    return [assets["apptainer"], "exec", "--rocm", "--no-home", "--bind", ",".join(binds),
            assets["container"], "/bin/bash", "-c", body]


def main():
    parser = ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    infer = subs.add_parser("generate")
    for key in ("run", "training_result", "model", "output"):
        infer.add_argument(key, type=Path)
    infer.add_argument("--policy", choices=POLICIES, required=True)
    grade = subs.add_parser("score")
    for key in ("run", "output", "annotations", "framework", "result"):
        grade.add_argument(key, type=Path)
    grade.add_argument("--policy", choices=POLICIES, required=True)
    diagnose = subs.add_parser("diagnose-raw-holdout")
    for key in ("run", "output", "annotations", "framework", "original_result", "result"):
        diagnose.add_argument(key, type=Path)
    schedule = subs.add_parser("launch")
    for key in ("run", "project", "training_config", "training_result", "annotations", "output"):
        schedule.add_argument(key, type=Path)
    schedule.add_argument("--parent", required=True)
    schedule.add_argument("--node", required=True)
    schedule.add_argument("--minutes", type=int, required=True)
    schedule.add_argument("--policy", choices=POLICIES, required=True)
    args = parser.parse_args()
    if args.action == "generate":
        for path in (args.run, args.training_result, args.model):
            need_shared_storage(path.resolve(strict=True))
        generate(args.run.resolve(), args.training_result.resolve(strict=True), args.model.resolve(strict=True),
                 args.output.resolve(), args.policy)
    elif args.action == "score":
        result = score(args.run.resolve(), args.output.resolve(), args.annotations, args.framework, args.result, args.policy)
        print(json.dumps(result, ensure_ascii=False))
    elif args.action == "diagnose-raw-holdout":
        result = diagnose_raw_holdout(args.run, args.output, args.annotations, args.framework,
                                      args.original_result, args.result)
        print(json.dumps(result, ensure_ascii=False))
    else:
        for path in (args.run, args.training_result, args.annotations):
            need_shared_storage(path.resolve(strict=True))
        result = launch(*(getattr(args, key).resolve() for key in
                          ("run", "project", "training_config", "training_result", "annotations", "output")),
                        args.parent, args.node, args.minutes, args.policy)
        print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
