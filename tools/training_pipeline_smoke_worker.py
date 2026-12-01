"""Synthetic CPU validation stage adapter. No network or production assets."""
from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter
import os

from training_pipeline import write_once
from training_pipeline_contracts import NUMERICAL, need, read_json, relative_file, sha_file, sha_json

TRAIN = [(1.0, 2.0), (2.0, 4.0)]
DEV = [(3.0, 6.0)]
HOLDOUT = [(4.0, 8.0), (5.0, 10.0)]
INITIAL = {"weight": 0.0, "velocity": 0.0, "step": 0}
CLOCK = sha_json({"window": "batch-gradient-update", "updates_in_window": 1000, "device": "CPU"})


def update(state):
    weight = state["weight"]
    gradient = sum(x * (weight * x - y) for x, y in TRAIN) / len(TRAIN)
    clipped = min(10.0, max(-10.0, gradient))
    velocity = .5 * state["velocity"] + clipped
    return {"weight": weight - .1 * velocity, "velocity": velocity, "step": state["step"] + 1}


def timing():
    result = []
    for _ in range(3):
        state = INITIAL
        start = perf_counter()
        for _ in range(1000):
            state = update(state)
        result.append(1000 / (perf_counter() - start))
    return result


def loss(state):
    return sum((state["weight"] * x - y)**2 for x, y in HOLDOUT) / len(HOLDOUT)


def artifact(store, path, data):
    write_once(path, data)
    return dict(path=path.relative_to(store).as_posix(), sha256=sha_file(path), bytes=path.stat().st_size)


def run(context):
    identity = context["identity"]
    need(context["profile"] == "smoke" and identity["case"] == "smoke.cpu", "This adapter is synthetic only")
    root = Path(context["run_root"])
    folder = Path(context["attempt_root"])
    stage = identity["stage"]
    pid = f"process-{os.getpid()}"
    plan = context["plan"]
    prior = context["prior"]
    records = {}

    def save(name, value):
        records[name] = artifact(root, folder / f"{name}.json", value)
        return records[name]

    def record(previous, name):
        return prior[previous]["artifacts"][name]

    def contents(previous, name):
        return read_json(relative_file(root, record(previous, name)["path"]))

    if stage == "prepare":
        save("assets", {"fixture": "in-memory synthetic pairs", "network": False})
        save("splits", {key: [sha_json(row) for row in rows]
                        for key, rows in (("train", TRAIN), ("development", DEV), ("holdout", HOLDOUT))})
        metrics = {}
    elif stage == "reference":
        result = timing()
        save("reference", {"pairs": TRAIN, "initial": INITIAL, "expected_first": {"weight": .5, "velocity": -5.0, "step": 1},
                           "measured_reference_updates_per_second": result})
        metrics = dict(input_sha256=sha_json(TRAIN), initial_state_sha256=sha_json(INITIAL),
                       timing_contract_sha256=CLOCK, throughput_samples=result,
                       split_sha256=record("prepare", "splits")["sha256"], holdout_scores={"mse": loss(INITIAL)})
    elif stage == "first_step":
        actual = update(INITIAL)
        baseline = contents("reference", "reference")["expected_first"]
        error = max(abs(actual[key] - baseline[key]) for key in actual)
        save("comparison", {"expected": baseline, "actual": actual, "absolute_error": error})
        metrics = dict(input_sha256=sha_json(TRAIN), initial_state_sha256=sha_json(INITIAL), updates=1,
                       numeric_errors=dict.fromkeys(NUMERICAL, error))
    elif stage == "train":
        state = INITIAL
        trace = []
        for i in range(1, plan["updates"] + 1):
            state = update(state)
            trace.append(state)
            if i == plan["resume_step"]:
                save("resume_checkpoint", state)
        save("checkpoint", state)
        save("trace", trace)
        metrics = dict(updates=len(trace), saved_step=plan["resume_step"], process_id=pid)
    elif stage == "resume":
        state = contents("train", "resume_checkpoint")
        reference = contents("train", "checkpoint")
        for _ in range(plan["resume_step"], plan["updates"]):
            state = update(state)
        error = max(abs(state[key] - reference[key]) for key in reference)
        save("checkpoint", state)
        save("comparison", {"reference": reference, "resumed": state, "absolute_error": error})
        metrics = dict(process_id=pid, resume_state_sha256=record("train", "resume_checkpoint")["sha256"],
                       continuous_state_sha256=record("train", "checkpoint")["sha256"],
                       updates=plan["updates"]-plan["resume_step"], numeric_error=error)
    elif stage == "performance":
        target = timing()
        reference = prior["reference"]["metrics"]["throughput_samples"]
        save("timings", {"target": target, "reference": reference})
        metrics = dict(target=target, reference=reference, timing_contract_sha256=CLOCK)
    elif stage == "evaluate":
        target = loss(contents("train", "checkpoint"))
        baseline = loss(INITIAL)
        need(target < baseline, "CPU smoke training should improve held-out loss")
        scores = {"mse": {"target": target, "reference": baseline}}
        save("scores", {"scores": scores, "holdout": HOLDOUT})
        metrics = dict(scores=scores, examples=len(HOLDOUT), failures=0,
                       model_sha256=record("train", "checkpoint")["sha256"],
                       split_sha256=record("prepare", "splits")["sha256"])
    elif stage == "deliver":
        model = save("model", contents("train", "checkpoint"))
        loadback = read_json(relative_file(root, model["path"]))
        need(loadback["step"] == plan["updates"], "Delivery loadback mismatch")
        save("manifest", {"model": model, "holdout": prior["evaluate"]["metrics"]["scores"], "scope": "synthetic CPU smoke"})
        metrics = dict(verification_process_id=pid, reloaded_sha256=model["sha256"])
    else:
        raise ValueError(stage)
    write_once(folder / "result.json", dict(identity=identity, status="passed", artifacts=records, metrics=metrics))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--context", type=Path, required=True)
    options = cli.parse_args()
    run(read_json(options.context))
