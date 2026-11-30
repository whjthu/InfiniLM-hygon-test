"""Reduce actual VizWiz rank witnesses after a separately observed terminal."""
import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import stat
from types import ModuleType


MANIFEST = "3370822a9e1342abb93772f760521a70db122f1056e5abc05befeef360911796"
ARROW = "6b8e52c0a2626c1cefe53d8eadb6ce08c27563d67dcba92f246e6c481a00d967"
INDEX = "744858883db9bb1d9ecba2c6f260364d5fda334c005fbac810637778d3dc80ba"
LINEAGE = "e11388c2d25c601c76261d3e365b989714d428d59d80165684692b46d7eabba3"
CPU_EVIDENCE = {
    "1103606.6072": "085cf8835c35f1ae4aa4d0f6a2b0f621f966bff0723f6359be68124fe5792602",
    "1103606.6073": "cd0d44e46c1358becd8758f9a676a99c39a3b38ad9bbc66d96135a318a65083b",
}
WORLD, SLOTS, UPDATES = 8, 12, 3
MEMBERS = {"gemma_vizwiz_three_updates.py", "gemma_vizwiz_two_updates_inputs.py",
           "vizwiz3_alignment.py", "vizwiz3_contract.py", "vizwiz3_runtime_observer.py"}
HEX = re.compile("[a-f0-9]{64}")
ERRORS = (ValueError, OSError, KeyError, TypeError, ArithmeticError)


def need(ok, code):
    if not ok:
        raise ValueError(code)


def digest(raw):
    return sha256(raw).hexdigest()


def wire(value):
    return (json.dumps(value, sort_keys=True, allow_nan=False) + "\n").encode()


def pinned(path, limit, want=None):
    before = path.lstat()
    need(path.is_absolute() and path.resolve(strict=True) == path and stat.S_ISREG(before.st_mode)
         and 0 < before.st_size <= limit, "EXACT_CANONICAL_BOUNDED_WITNESS_FILE")
    token = lambda s: (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns)
    flags = getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0) | os.O_RDONLY
    with os.fdopen(os.open(path, flags), "rb") as stream:
        opened = os.fstat(stream.fileno())
        raw = stream.read(limit + 1)
        after = os.fstat(stream.fileno())
    current_sha = digest(raw)
    need(token(before) == token(opened) == token(after) == token(path.lstat()) and len(raw) == before.st_size
         and (want is None or current_sha == want), "EXACT_STABLE_BOUND_WITNESS_BYTES")
    return raw, current_sha


def load(path, limit, want=None):
    raw, signature = pinned(path, limit, want)
    def entries(items):
        result = dict(items)
        need(len(result) == len(items), "EXACT_UNIQUE_JSON_FIELDS")
        return result
    def bad(_):
        raise ValueError("EXACT_FINITE_JSON_VALUES")
    return json.loads(raw, object_pairs_hook=entries, parse_constant=bad), signature


def bundle(folder):
    source, _ = load(folder / "SOURCE_FILES.json", 8192, MANIFEST)
    need(set(source) == MEMBERS, "EXACT_FROZEN_NATIVE_FIVE_FILE_BUNDLE")
    contract = ModuleType("frozen_vizwiz3_contract")
    for name, stamp in sorted(source.items()):
        body, _ = pinned(folder / name, stamp["bytes"], stamp["SHA256"])
        need(len(body) == stamp["bytes"], "EXACT_NATIVE_WITNESS_SOURCE_EXTENT")
        if name == "vizwiz3_contract.py":
            exec(compile(body, str(folder / name), "exec"), contract.__dict__)
    return contract


def approved_config(path, signature, request, contract):
    value, _ = load(path, 65536, signature)
    need(value["request"] == request and value["case"] == "T02.sft" and value["dataset_SHA256"] == contract.VIEW and
         value["initialization_mode"] == "TARGET_FRESH_DOMAIN_ONLY" and value["seed"] == value["data_seed"] == 42
         and "initial_trainables" not in value, "EXACT_ORIGINAL_VIZWIZ_NATIVE_ACTIVE_CONFIG")
    need((value["vizwiz_native_arrow_SHA256"], value["vizwiz_native_index_SHA256"], value["vizwiz_lineage_SHA256"]) ==
         (ARROW, INDEX, LINEAGE), "EXACT_6072_ARROW_6073_INDEX_AND_ORIGINAL_LINEAGE_PINS")
    proof, _ = load(Path(value["vizwiz_native_arrow"]), 160000, ARROW)
    lineage, _ = load(Path(value["vizwiz_lineage"]), 100000, LINEAGE)
    index, _ = load(Path(value["vizwiz_native_index"]), 16384, INDEX)
    need(proof["actual_step"] == "1103606.6072" and proof["verified_physical"] == 800 and proof["verified_ranks"] == 8
         and index["schema"] == "gemma-vizwiz-two-updates-native-collator-index-v1" and
         index["view_SHA256"] == lineage["view_SHA256"] == contract.VIEW and
         index["original_media_pins_checked"] == 12 and len(index["index"]) == len(set(index["index"].values())) == 12 and
         set(index["index"].values()) == set(lineage["ordered_source_line_SHA256"]), "EXACT_BOUND_INPUT_PRODUCER_IDENTITIES")
    for rank in range(WORLD):
        contract.physical_proof(proof, lineage, rank)
    return proof, lineage


def as_error(error):
    text = str(error)
    return {"type": type(error).__name__, "reason": text if re.fullmatch("[A-Z_0-9]{1,120}", text) else None,
            "message_SHA256": digest(text.encode("utf-8", errors="replace"))}


def bounded_numbers(values):
    return all(type(value) in (int, float) and math.isfinite(value) for value in values)


def project_after(after):
    """Retain only scalar optimizer evidence even for an invalid sidecar."""
    def numbers(name, fields):
        obj = after.get(name)
        if type(obj) is not dict:
            return None
        return {key: value for key in fields if (value := obj.get(key)) is not None and
                (type(value) is bool or bounded_numbers((value,)))}

    lr = after.get("learning_rates")
    result = {"learning_rates": lr if type(lr) is list and len(lr) <= 476 and bounded_numbers(lr) else None,
              "gradient": numbers("gradient", ("present", "absent", "l2", "finite")),
              "delta": numbers("delta", ("parameter_tensors", "changed_elements", "changed_tensors", "l2", "max_abs"))}
    for name in ("parameters_before_SHA256", "parameters_after_SHA256"):
        value = after.get(name)
        result[name] = value if type(value) is str and HEX.fullmatch(value) else None
    counters = after.get("counters")
    if type(counters) is list and len(counters) <= 476 and bounded_numbers(counters):
        result["adamw_counters"] = {"count": len(counters), "unique": sorted(set(counters)),
                                    "SHA256": digest(wire(counters))}
    return result

def step_pair(contract, index, pre, after):
    need(type(pre["global_step"]) is type(after["global_step"]) is int and
         pre["global_step"] == after["global_step"] == index and
         pre["parameters_SHA256"] == after["parameters_before_SHA256"] and
         all(HEX.fullmatch(after[key]) for key in ("parameters_before_SHA256", "parameters_after_SHA256")) and
         pre["gradient"] == after["gradient"] and pre["learning_rates"] == after["learning_rates"] and
         type(after["learning_rates"]) is list and bounded_numbers(after["learning_rates"]) and
         bounded_numbers(after["counters"]), "EXACT_NATIVE_ADAMW_PRE_POST_SIDECAR_JOIN")
    contract.qualify_step(index, after["counters"], after["learning_rates"], after["gradient"], after["delta"])
    changed = after["parameters_before_SHA256"] != after["parameters_after_SHA256"]
    need(changed is (index > 1), "EXACT_STEP_PARAMETER_HASH_CHANGE_AT_POSITIVE_LR")


def complete_rank(contract, rank, report, progress, sidecars):
    need(report["rank"] == rank and report["expected_total_forward_occurrences"] == 96 and
         progress == {"rank": rank, "planned_updates": UPDATES, "planned_microbatches": SLOTS,
                      "inputs": SLOTS, "outputs": SLOTS, "recorded_updates": UPDATES, "saved_checkpoints": []}
         and len(report["steps"]) == UPDATES and len(report["inputs"]) == len(report["outputs"]) == SLOTS,
         "EXACT_COMPLETE_NATIVE_RANK_PROGRESS_AND_RESULT")
    last = None
    for step, callback in enumerate(report["steps"], 1):
        before, after = sidecars[step]
        step_pair(contract, step, before, after)
        need(callback["native_optimizer_step"] == after and callback["global_step"] == step and
             callback["optimizer_slot_count"] == 476 and callback["learning_rates"] == after["learning_rates"] and
             callback["zero_learning_rate"] is (step == 1) and callback["adapter_changed"] is (step > 1) and
             ((callback["adapter_before_SHA256"] != callback["adapter_after_SHA256"]) is (step > 1)) and
             all(HEX.fullmatch(callback[key]) for key in ("adapter_before_SHA256", "adapter_after_SHA256")) and
             (last is None or last["parameters_after_SHA256"] == after["parameters_before_SHA256"] and
              report["steps"][step - 2]["adapter_after_SHA256"] == callback["adapter_before_SHA256"]),
             "EXACT_CALLBACK_AND_NATIVE_ADAMW_CONTINUITY")
        last = after
        for row in report["inputs"][4*(step - 1):4*step]:
            need(row["optimizer_learning_rates"] == after["learning_rates"] and
                 row["selector_mode"] in ("no_compression", "native_mask", "native_suffix") and
                 type(row["supervised"]) is type(row["full_length"]) is type(row["effective_length"]) is int and
                 0 < row["supervised"] <= row["effective_length"] <= row["full_length"] <= 512 and
                 row["reference_targets_SHA256"] == row["effective_targets_SHA256"] and
                 all(HEX.fullmatch(row[key]) for key in ("reference_targets_SHA256", "selector_positions_SHA256",
                       "full_collated_labels_SHA256", "selected_forward_labels_SHA256", "full_text_and_bf16_image_SHA256")),
                 "EXACT_FORWARDS_AND_NATIVE_LABEL_ALIGNMENT")
    return report


def reduce_ranks(contract, proof, lineage, read_rank):
    ranks = []
    completed = []
    owners = []
    for rank in range(WORLD):
        files = {}
        out = {"rank": rank, "status": "missing", "source_files": {}, "failure": None,
               "owner": None, "forward_callback_progress": None, "native_optimizer_observations": []}
        for name in ("owner.json", "progress.json", "result.json",
                     *(f"optimizer-step-{step}-{boundary}.json" for step in (1, 2, 3) for boundary in ("before", "after"))):
            try:
                value, sha = read_rank(rank, name)
                files[name] = value
                out["source_files"][name] = sha
            except FileNotFoundError:
                continue
            except ERRORS as error:
                out["status"], out["failure"] = "invalid", as_error(error)
        if files and out["status"] == "missing":
            out["status"] = "incomplete"
        try:
            if "owner.json" in files:
                owner = files["owner.json"]
                need(owner["rank"] == owner["local_rank"] == rank and all(type(owner[k]) is int and owner[k] > 0
                     for k in ("PID", "PGID", "startticks")) and bounded_numbers([owner["epoch"], owner["deadline"]])
                     and 0 < owner["epoch"] < owner["deadline"], "EXACT_RANK_OWNER_RECEIPT")
                out["owner"] = {key: owner[key] for key in ("PID", "PGID", "startticks", "epoch", "deadline")}
            if "progress.json" in files:
                progress = files["progress.json"]
                known = progress["inputs"], progress["outputs"], progress["recorded_updates"]
                need(progress["rank"] == rank and progress["planned_updates"] == UPDATES and
                     progress["planned_microbatches"] == SLOTS and all(type(x) is int for x in known) and
                     0 <= known[2] * 4 <= known[1] <= known[0] <= SLOTS, "EXACT_BOUNDED_RANK_CALLBACK_PROGRESS")
                out["forward_callback_progress"] = dict(inputs=known[0], returned=known[1], recorded_updates=known[2])
            sidecars = {}
            for step in range(1, UPDATES + 1):
                before = files.get(f"optimizer-step-{step}-before.json")
                after = files.get(f"optimizer-step-{step}-after.json")
                item = dict(step=step, before_present=before is not None, after_present=after is not None, qualified=False)
                if type(after) is dict:
                    item["native_after"] = project_after(after)
                if before is not None and after is not None:
                    try:
                        step_pair(contract, step, before, after)
                        item["qualified"] = True
                        sidecars[step] = before, after
                    except ERRORS as error:
                        item["failure"] = as_error(error)
                out["native_optimizer_observations"].append(item)
            if "result.json" in files:
                need(out["status"] != "invalid" and out["owner"] is not None and len(sidecars) == UPDATES,
                     "EXACT_OWNER_AND_ALL_ADAMW_SIDECARS_FOR_RESULT")
                complete = complete_rank(contract, rank, files["result.json"], files["progress.json"], sidecars)
                completed.append(complete)
                owners.append(out["owner"])
                out["status"] = "complete_local"
        except ERRORS as error:
            out["status"], out["failure"] = "invalid", as_error(error)
        ranks.append(out)
    passing = None
    rejection = None
    if len(completed) == WORLD:
        try:
            need(len({owner["PID"] for owner in owners}) == WORLD and
                 len({(owner["epoch"], owner["deadline"]) for owner in owners}) == 1, "EXACT_EIGHT_DISTINCT_RANK_OWNERS")
            passing = contract.independent_ranks(completed, proof, lineage)
        except ERRORS as error:
            rejection = as_error(error)
    return ranks, passing, rejection


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bundle", "config", "witness", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--request", required=True)
    parser.add_argument("--config-sha", required=True)
    args = parser.parse_args()
    need(re.fullmatch("[a-f0-9]{32}", args.request) and HEX.fullmatch(args.config_sha),
         "EXACT_TERMINAL_REDUCER_REQUEST_AND_CONFIG_PIN")
    result = dict(schema="gemma-vizwiz-native-three-updates-terminal-witness-v1", request=args.request,
                  source_bundle_SHA256=MANIFEST, config_SHA256=args.config_sha, CPU_evidence_SHA256=CPU_EVIDENCE,
                  planned_ranks=WORLD, planned_forward_occurrences=WORLD*SLOTS, planned_optimizer_boundaries=UPDATES,
                  original_view_exposures=800, gpu_terminal_verified=False, independent_post_verified=False,
                  release_permitted=False, training_ready=False, native_training_contract_passed=False)
    try:
        contract = bundle(args.bundle)
        proof, lineage = approved_config(args.config, args.config_sha, args.request, contract)
        ranks, passing, failure = reduce_ranks(contract, proof, lineage,
            lambda rank, name: load(args.witness / f"rank-{rank:02d}" / name, 512 << 10))
        result.update(ranks=ranks, fully_observed_local_ranks=sum(row["status"] == "complete_local" for row in ranks),
                      certified_all_rank_metrics=passing, rank_consensus_failure=failure,
                      native_training_contract_passed=passing is not None)
    except ERRORS as error:
        result.update(setup_failure=as_error(error), ranks=[], fully_observed_local_ranks=0,
                      certified_all_rank_metrics=None)
    raw = wire(result)
    with args.output.open("xb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    print(json.dumps(dict(result_SHA256=digest(raw), native_training_contract_passed=result["native_training_contract_passed"]),
                     sort_keys=True))
    return 0 if result["native_training_contract_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
