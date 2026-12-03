"""Run the same native Gemma prompts for the base and a completed classification adapter."""

from argparse import ArgumentParser
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dispatch_domain_training_batch import admit
from vlm_long_training import gqa_predict, launch

from public_classification_run import digest, pinned, under
from score_public_classification import indexed, score, text


def read(path):
    return json.loads(path.read_bytes())


def prompts(project, config):
    blind = pinned(under(project, config["blind_inputs"]), config["blind_inputs_sha256"])
    source = indexed(blind, "id")
    native = gqa_predict.read_prompts(project, config["prompts"], config["prompts_sha256"], "gemma")
    rows = {row["question_id"]: row for row in native["prompts"]}
    if (len(source) != config["rows"] or rows.keys() != source.keys()
            or native["plan_sha256"] != config["blind_inputs_sha256"]):
        raise ValueError("Native prompts do not match the full answer-free split")
    for key, row in source.items():
        message, = row["messages"]
        image, = row["images"]
        native_row = rows[key]
        if (message["role"] != "user" or not message["content"].startswith("<image>\n")
                or message["content"].removeprefix("<image>\n") != native_row["question"]
                or under(project, image) != under(project, native_row["media"]["path"])):
            raise ValueError("Native prompt or image differs from the answer-free source")
    return native


def bind_adapter(project, config):
    case = config["training"]
    run = under(project, case["run"])
    submission = pinned(run / "submission.json", case["submission_sha256"])
    if read(submission)["step"] != case["step"] or launch.prior_accounting(case["step"]) != ("COMPLETED", "0:0"):
        raise ValueError("Original training has no successful terminal accounting")
    result = read(run / "train-result.json")
    expected = run / "model-output" / f"checkpoint-{case['updates']}"
    checkpoints = dict(launch.verified_checkpoints(run, case["cards"]))
    if (result["slurm"] != case["step"] or result["step"] != case["updates"]
            or result["phase"] != "target_completed" or Path(result["checkpoint"]).resolve() != expected
            or checkpoints.get(case["updates"]) != expected
            or digest(run / "data/data.json") != case["dataset_sha256"]):
        raise ValueError("The final checkpoint does not match the original full training")
    return {"path": expected.relative_to(project).as_posix(),
            "members": {name: digest(expected / name) for name in gqa_predict.CHECKPOINT_FILES}}


def predict(project, config, home, node):
    prompts(project, config)
    runtime_path = pinned(under(project, config["runtime"]), config["runtime_sha256"])
    runtime = gqa_predict.evaluation_runtime(project, runtime_path)
    binding = {"schema": 1, "base_checkpoint_sha256": gqa_predict.base_identity(runtime),
               "adapters": {"candidate": bind_adapter(project, config)}}
    out = under(project, config["output"], existing=False)
    if node not in config["node_candidates"]:
        raise ValueError("Select a node from the bound evaluation allocation")
    nodes = [node]
    admit(home, {"parent": config["parent"], "nodes": nodes, "cards": 8})
    path = home / "adapters.json"
    gqa_predict.emit(path, binding)
    gqa_predict.controller(project, runtime_path, path, config["prompts"], config["prompts_sha256"],
                           out, config["parent"], nodes, config["minutes"], "gemma")


def score_result(project, config, output):
    native = prompts(project, config)
    source = pinned(under(project, config["gold"]), config["gold_sha256"])
    gold = {key: text(row["answer"]) for key, row in indexed(source, "id").items()}
    if gold.keys() != {row["question_id"] for row in native["prompts"]}:
        raise ValueError("Gold IDs differ from the frozen native prompt split")
    run = under(project, config["output"])
    terminal = read(run / "terminal.json")
    if terminal["gold_read_in_prediction_workers"] or launch.prior_accounting(terminal["step"]) != ("COMPLETED", "0:0"):
        raise ValueError("The evaluation terminal does not confirm isolated prediction")
    manifest_path = run / "predictions.json"
    manifest = read(manifest_path)
    scopes = {"baseline", "candidate"}
    if manifest["plan_sha256"] != config["blind_inputs_sha256"] or set(manifest["arms"]) != scopes:
        raise ValueError("Prediction manifest is outside the frozen paired scope")
    predictions, checkpoint_pins = {}, {}
    for arm in sorted(scopes):
        binding = manifest["arms"][arm]
        ref = binding["prediction"]
        predictions[arm] = indexed(pinned(under(project, ref["path"]), ref["sha256"]), "question_id")
        checkpoint_pins[arm] = binding["checkpoint_sha256"]
    base = gqa_predict.base_identity(gqa_predict.evaluation_runtime(
        project, pinned(under(project, config["runtime"]), config["runtime_sha256"])))
    selected = bind_adapter(project, config)["members"]["adapter_model.safetensors"]
    if checkpoint_pins != {"baseline": base, "candidate": selected}:
        raise ValueError("Prediction checkpoints do not match the bound native training and base")
    result = score(gold, predictions["baseline"], predictions["candidate"], config["blind_inputs_sha256"], base, selected)
    gate = config["gate"]
    accepted = result["candidate"]["dispositions"].get("ok", 0)
    result.update(step=terminal["step"], training_step=config["training"]["step"],
                  prediction_manifest_sha256=digest(manifest_path), checkpoint_sha256=checkpoint_pins,
                  pass_effect=(result["exact_match_delta"] >= gate["exact_match_delta_abs"]
                               and result["macro_f1_delta"] >= gate["macro_f1_delta_abs"]
                               and (len(gold) - accepted) / len(gold) <= gate["maximum_candidate_failed_or_missing_fraction"]))
    gqa_predict.emit(output, result)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("claim", type=Path)
    parser.add_argument("--claim-sha256", required=True)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("check-prompts")
    submit = commands.add_parser("predict")
    submit.add_argument("--node", required=True)
    scoring = commands.add_parser("score")
    scoring.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    project = args.project.resolve(strict=True)
    claim = pinned(under(project, args.claim), args.claim_sha256)
    config = read(claim)
    if args.action == "check-prompts":
        scope = prompts(project, config)
        print(json.dumps({"rows": len(scope["prompts"]), "input_sha256": scope["plan_sha256"]}))
    elif args.action == "predict":
        predict(project, config, claim.parent, args.node)
    else:
        score_result(project, config, under(project, args.output, existing=False))


if __name__ == "__main__":
    main()
