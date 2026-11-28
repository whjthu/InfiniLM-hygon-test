"""Run one published standby batch after all of its exact predecessors return."""

import argparse
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import re
import time


ROOT = Path("/public/home/aclsylqidf/hygon-inference-refactor-20261014/results")
BASE_SOURCE = "6506e772e729621187c9ad9838fe797f369a696320ec2d177eabbc4a9c5220af"
TRES = "cpu=8,gres/dcu=8,mem=16G,node=1"
HEX = re.compile(r"[a-f0-9]{64}")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def raw_file(path, maximum, expected=None):
    require(path.resolve(strict=True) == path, "Noncanonical source path")
    with path.open("rb") as stream:
        raw = stream.read(maximum + 1)
    require(0 < len(raw) <= maximum, "Source outside bounded size")
    if expected is not None:
        require(sha256(raw).hexdigest() == expected, "Pinned source has changed")
    return raw


def receipt_members(receipt, historical, entries):
    require(receipt["request"] == historical["request"] and receipt["synthetic"] is True,
            "Original standby receipt scope changed")
    kind = historical.get("receipt_kind", "batch")
    if kind == "direct":
        require(historical["node_count"] == len(entries) == 1 and type(receipt["running_confirmed"]) is bool
                and type(receipt["rc"]) is int and receipt["rc"] == 0,
                "Direct launch receipt differs")
        member = receipt["submission"]
        item = entries[0]
        require((member["node"], member["parent"], member["label"], member["worker_seconds"]) ==
                (item["node"], historical["parent"], item["label"], item["budget_seconds"]),
                "Direct predecessor assignment changed")
        return
    require(kind == "batch", "Unknown predecessor receipt format")
    receipt_nodes = {x["node"] for x in receipt["submit_records"]}
    require(len(receipt_nodes) == historical["node_count"] and {x["node"] for x in entries} <= receipt_nodes,
            "Predecessors are outside the original assignment")


def confirm_predecessors(batch, historical, query):
    parent = batch["parent"]
    entries = batch["predecessors"]
    root = ROOT / ("training80-dcu-standby-" + historical["request"])
    receipt = json.loads(raw_file(root / "submission-receipt.json", 64 << 10, historical["original_receipt_SHA256"]))
    receipt_members(receipt, historical, entries)
    ids = set(x["step"] for x in entries)
    account = {}
    for line in query("sacct", "-nP", "-j", ",".join(sorted(ids)), "-o",
                      "JobIDRaw,JobName%128,State,ExitCode,ElapsedRaw,NodeList,AllocTRES%160,Start,End"):
        row = line.split("|")
        if row[0] in ids:
            require(len(row) == 9 and row[0] not in account, "Ambiguous predecessor accounting")
            account[row[0]] = row
    pending = []
    terminals = {}
    for item in entries:
        node, step = item["node"], item["step"]
        require(re.fullmatch(parent + r"\.\d+", step) and item["label"] ==
                "training80-dcu-standby-" + historical["request"][:12] + "-" + node,
                "Predecessor label and resource scope changed")
        folder = root / node
        worker = json.loads(raw_file(folder / "worker.json", 16 << 10, item["worker_SHA256"]))
        decl = json.loads(raw_file(folder / "expected.json", 16 << 10, item["expected_SHA256"]))
        require(worker["synthetic"] is True and worker["step"] == step and worker["node"] == decl["node"] == node
                and decl["request"] == historical["request"] and decl["parent"] == parent
                and decl["seconds"] == item["budget_seconds"]
                and int(worker["epoch"] + decl["seconds"]) == item["probable_end"], "Exact prior worker changed")
        row = account.get(step)
        if row is None or row[2] in {"PENDING", "RUNNING", "COMPLETING"}:
            pending.append({"step": step, "state": row[2] if row else "MISSING"})
            continue
        require(row[1:4] == [item["label"], "COMPLETED", "0:0"] and row[5:7] == [node, TRES],
                f"Predecessor {step} did not return normally")
        disk = raw_file(folder / "terminal.json", 16 << 10)
        returned = json.loads(disk)
        end = datetime.fromisoformat(row[8] + "+00:00").timestamp()
        require(returned["state"] == "WORKER_RETURNED" and returned["step"] == step and returned["node"] == node
                and item["probable_end"] - 1 <= returned["epoch"] <= end + 2
                and end <= time.time() + 2, "Missing natural return with current accounting")
        terminals[step] = {"worker_terminal_SHA256": sha256(disk).hexdigest(), "accounting": row}
    return terminals, pending


def run(claim, index, publication, base, *, check_only=False):
    require(re.fullmatch(r"[a-f0-9]{40}", publication), "Invalid published revision")
    require(type(index) is int and 0 <= index < len(claim["batches"]), "Unknown fixed batch")
    batch = claim["batches"][index]
    nodes = [x["node"] for x in batch["predecessors"]]
    require(batch["parent"] in {"1103606", "1194900"} and 1 <= len(nodes) <= 8
            and len(nodes) == len(set(nodes)) and batch["index"] == index
            and re.fullmatch(r"[a-f0-9]{32}", batch["request"]), "Invalid batch scope")
    base["os"].environ.update(TZ="UTC", LC_ALL="C", SLURM_TIME_FORMAT="standard")
    terminals, pending = confirm_predecessors(batch, claim["members"][batch["parent"]], base["query"])
    result = {"request": batch["request"], "batch": index, "terminals": terminals, "pending": pending,
              "launch_attempted": False, "synthetic": True}
    if not pending and not check_only:
        source = json.dumps(terminals, sort_keys=True, allow_nan=False).encode()
        scope = {"request": batch["request"], "original_snapshot_SHA256": sha256(source).hexdigest(),
                 "targets": {batch["parent"]: nodes}}
        base["PARENTS"] = (batch["parent"],)
        result["launch_attempted"] = True
        result["submission"] = base["run"](scope, publication)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("claim", "base-source"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--claim-sha", required=True)
    parser.add_argument("--publication", required=True)
    parser.add_argument("--index", required=True, type=int)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    require(HEX.fullmatch(args.claim_sha), "Invalid claim SHA")
    claim = json.loads(raw_file(args.claim, 128 << 10, args.claim_sha))
    require(claim["base_source_SHA256"] == BASE_SOURCE, "Unexpected qualified base launcher")
    program = raw_file(args.base_source, 64 << 10, BASE_SOURCE)
    base = {"__name__": "qualified_original_expiry_wave"}
    exec(compile(program, str(args.base_source), "exec"), base)
    print(json.dumps(run(claim, args.index, args.publication, base, check_only=args.check_only), sort_keys=True))


if __name__ == "__main__":
    main()
