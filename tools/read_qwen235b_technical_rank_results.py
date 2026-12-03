"""Read the original 16 rank receipts after a whole-model technical update ends."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import re

from check_primus_dtk_provider import read_pinned


def read_records(ranks: Path, count: int, suffix: str) -> tuple[list[dict], list[int]]:
    records, missing = [], []
    for i in range(count):
        path = ranks / f"rank-{i:04d}{suffix}.json"
        if not path.is_file():
            missing.append(i)
            continue
        raw = path.read_bytes()
        if len(raw) > 1 << 20:
            raise ValueError("Rank receipt has an unexpected extent")
        records.append({"rank": i, "sha256": sha256(raw).hexdigest(), "body": json.loads(raw)})
    return records, missing


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--plan-sha256", required=True)
    p.add_argument("--handle", required=True)
    p.add_argument("--state", required=True)
    p.add_argument("--exit-code", required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if not re.fullmatch(r"\d+\.\d+", a.handle) or a.state in ("RUNNING", "PENDING", "CONFIGURING", "COMPLETING"):
        p.error("Require original numbered Slurm terminal accounting")
    plan = json.loads(read_pinned(a.plan, a.plan_sha256))
    expected = plan["tp"] * plan["pp"] * plan["dp"]
    if expected != 16 or not plan["technical_no_checkpoint"]:
        p.error("Only the frozen original 16-DCU diagnostic with no checkpoint is in scope")
    rank_root = Path(plan["rank_receipt_directory"])
    loads, load_missing = read_records(rank_root, expected, "")
    updates, update_missing = read_records(rank_root, expected, "-update")
    coverage = {}
    for row in loads:
        i, d = row["rank"], row["body"]
        topo = d["native_topology"]
        if topo["rank"] != i or topo["world"] != expected or not topo["pipeline_spans_hosts"]:
            raise ValueError("Original native rank, world or cross-host pipeline differs")
        stage = d["pp_rank"]
        if not 0 <= stage < plan["pp"] or d["layer_range"] != plan["resources"]["pipeline_layer_cuts"][stage:stage + 2]:
            raise ValueError("A stage omitted or shifted original layers")
        coverage.setdefault(stage, []).append((d["tp_rank"], d["ep_rank"]))
        if d["copied_tensor_bytes"] <= 0 or d["memory_after_weight_load_and_lora"]["free_device_bytes"] < plan["min_free_device_bytes"]:
            raise ValueError("Original rank load was empty or failed the device memory bound")
    for row in updates:
        d, i = row["body"], row["rank"]
        if d["rank"] != i or d["checkpoint_written"] or not any(d["updated_B_parameter_nonzeros"].values()):
            raise ValueError("A native rank did not produce a real qualifying adapter update")
    stdout = rank_root.parent / "stdout"
    raw = stdout.read_bytes() if stdout.is_file() else b""
    loss_matches = re.findall(r"lm loss\s*:\s*([0-9eE.+-]+)", raw.decode(errors="replace"))
    losses = [float(x) for x in loss_matches]
    positive = (
        a.state == "COMPLETED" and a.exit_code == "0:0" and not load_missing and not update_missing
        and list(sorted(coverage)) == list(range(plan["pp"]))
        and all(sorted(pair[0] for pair in pairs) == list(range(plan["tp"]))
                and sorted(pair[1] for pair in pairs) == list(range(plan["ep"])) for pairs in coverage.values())
        and losses and all(isfinite(x) for x in losses)
    )
    result = {"step": a.handle, "state": a.state, "exit_code": a.exit_code, "plan_sha256": a.plan_sha256,
              "expected_ranks": expected, "missing_loads": load_missing, "missing_updates": update_missing,
              "load_receipts": [{"rank": r["rank"], "sha256": r["sha256"]} for r in loads],
              "update_receipts": [{"rank": r["rank"], "sha256": r["sha256"]} for r in updates],
              "logical_original_bytes_copied_across_ranks": sum(r["body"]["copied_tensor_bytes"] for r in loads),
              "stdout_sha256": sha256(raw).hexdigest() if raw else None, "observed_native_losses": losses,
              "passed": bool(positive), "full_model_optimizer_updates_verified": int(bool(positive))}
    with a.output.open("x", encoding="utf-8") as f:
        json.dump(result, f, sort_keys=True)
        f.write("\n")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
