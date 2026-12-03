"""Compile a controlled confirmation from a completed vision objective comparison."""

from argparse import ArgumentParser
import json
from collections import defaultdict
from pathlib import Path

from vision_scratch_comparison import digest


def prepare(reference, observation, seed, placements, minimum_dev_gain, attempt, output):
    if observation["seed"] != reference["seed"] or seed == reference["seed"]:
        raise ValueError("Confirmation requires a different seed and the matching reference observation")
    if type(attempt) is not int or not reference["attempt"] < attempt <= 10:
        raise ValueError("Expected a new attempt number supported by the training launcher")
    if not 0 < minimum_dev_gain <= reference["counts"]["dev"]:
        raise ValueError("Invalid minimum development improvement")
    groups = defaultdict(dict)
    for key, (family, method) in reference["arms"].items():
        row = observation["outcomes"][key]
        if row["exit"] != "COMPLETED|0:0" or not 0 <= row["dev_correct"] <= reference["counts"]["dev"]:
            raise ValueError(f"Missing clean development evaluation for {key}")
        if method in groups[family]:
            raise ValueError("Reference family has duplicate objective arms")
        groups[family][method] = key, row["dev_correct"], row["step"]
    selected, decisions = {}, {}
    for family, methods in groups.items():
        control, baseline, baseline_step = methods["cross_entropy"]
        treatment, candidate, candidate_step = methods["cross_entropy_supcon"]
        qualifies = candidate - baseline >= minimum_dev_gain
        decisions[family] = dict(dev_correct_delta=candidate - baseline, baseline_step=baseline_step,
                                 candidate_step=candidate_step, selected=qualifies)
        if qualifies:
            selected.update({key: reference["arms"][key] for key in (control, treatment)})
    if not selected:
        raise ValueError("No objective comparison meets the development split rule")
    assigned = {key: placements[key] for key in selected}
    if len(set(assigned.values())) != len(assigned):
        raise ValueError("Assign one distinct candidate node to each selected arm")
    plan = dict(reference)
    for field in ("correction", "prior_native"):
        plan.pop(field, None)
    plan.update(id=f'{reference["id"]}-confirmation-{attempt}', arms=selected, candidate_nodes=assigned,
                seed=seed, attempt=attempt, output=output,
                purpose="Confirm the selected objective under a new paired initialization and input order.",
                model_scope="Only the selected reduced, randomly initialized families from the reference recipe.",
                selection=dict(split="dev", minimum_correct_gain=minimum_dev_gain, decisions=decisions,
                               prior_updates_per_arm=reference["updates"]))
    return plan


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("observation", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--placement", type=Path, required=True)
    parser.add_argument("--minimum-dev-gain", type=int, required=True)
    parser.add_argument("--attempt", type=int, required=True)
    parser.add_argument("--run-output", required=True)
    args = parser.parse_args()
    reference = json.loads(args.reference.read_bytes())
    observation = json.loads(args.observation.read_bytes())
    reference_sha = digest(args.reference)
    if observation["plan_sha256"] != reference_sha:
        raise ValueError("The completed observation does not identify the reference claim")
    if Path(args.run_output).is_absolute() or ".." in Path(args.run_output).parts or args.run_output == reference["output"]:
        raise ValueError("Confirmation requires a new project-relative output")
    plan = prepare(reference, observation, args.seed, json.loads(args.placement.read_bytes()),
                   args.minimum_dev_gain, args.attempt, args.run_output)
    plan["selection"].update(reference_sha256=reference_sha, observation_sha256=digest(args.observation))
    with args.destination.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(plan, stream, ensure_ascii=False, sort_keys=True, allow_nan=False, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
