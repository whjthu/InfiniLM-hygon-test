"""Freeze VizWiz CP3 and the native 12-skipped / 4-retained rank cursors in place."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import stat


R = Path("/public/home/aclsylqidf/hygon-inference-refactor-20261014")
ORIGINAL = "9ce4db7d49844b228f511f863a9c8f5b"
ROOT = R / "results" / ("training-gemma-vizwiz-native-three-" + ORIGINAL) / "native/train"
CHECKPOINT = ROOT / "checkpoint-3"
ARROW_REQUEST = "9840521c1d0a44b383805aa1993f175f"
ARROW = R / "results" / ("vizwiz-arrow-v4-" + ARROW_REQUEST) / ("worker-" + ARROW_REQUEST) / "vizwiz-native-arrow.private.json"
ARROW_SHA = "6b8e52c0a2626c1cefe53d8eadb6ce08c27563d67dcba92f246e6c481a00d967"
VIEW_SHA = "cebeecad13db010a06f2ae7ef48260c6b26cc5ad42ea4993f6b8a60849ce1ad4"
OPEN_SHA = "d82dcbaf61682af1ffcf5198b83ce2f4b7da4e77a840d061bbfaebf15d561208"
ORDER_SHA = "d227eeb4a562fa1ef70bd1542e5c06a25354f82a39a5fd73b5c26ebdd3edb0c8"
CORE = {"trainer_state.json", "args.json", "adapter_config.json", "adapter_model.safetensors",
        "optimizer.pt", "scheduler.pt", *(f"rng_state_{rank}.pth" for rank in range(8))}
MEMBERS = CORE | {"README.md", "additional_config.json", "training_args.bin"}
LR4 = 9.829629131445342e-05
LR_AFTER4 = 9.619397662556435e-05


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def check_file(path, limit, pin=None, retain=False):
    named = path.lstat()
    need(path == path.resolve(strict=True) and stat.S_ISREG(named.st_mode) and 0 < named.st_size <= limit,
         "EXACT_CANONICAL_BOUNDED_PRIVATE_ARTIFACT")
    ident = lambda s: (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)
    h, total, parts = sha256(), 0, []
    with os.fdopen(os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)), "rb") as stream:
        first = os.fstat(stream.fileno())
        while body := stream.read(2 << 20):
            total += len(body)
            need(total <= limit, "BOUNDED_PRIVATE_ARTIFACT_STREAM")
            h.update(body)
            if retain:
                parts.append(body)
        last = os.fstat(stream.fileno())
    result = {"bytes": total, "SHA256": h.hexdigest()}
    need(ident(first) == ident(last) and ident(named) == ident(path.lstat())
         and (os.name == "nt" or ident(named) == ident(first)) and total == named.st_size
         and (pin is None or (result == pin if type(pin) is dict else result["SHA256"] == pin)),
         "EXACT_STABLE_PRIVATE_ARTIFACT_BYTES")
    return result, b"".join(parts)


def read(path, pin=None, limit=4 << 20):
    return json.loads(check_file(path, limit, pin, retain=True)[1])


def order(proof):
    matrix = proof["all_logical_by_rank"]
    physical_map = proof["logical_to_physical"]
    source_by_position = proof["physical_source_line_SHA256"]
    need(proof["schema"] == "gemma-vizwiz-native-arrow-occurrences-v2" and proof["request"] == ARROW_REQUEST
         and proof["actual_step"] == "1103606.6072" and proof["view_SHA256"] == VIEW_SHA
         and proof["native_order_SHA256"] == ORDER_SHA and
         proof["exact_native_full_table_and_training_shuffle"] is True and
         proof["verified_ranks"] == 8 and proof["verified_physical"] == 800 and
         proof["diagnostic_loader_workers"] == 0 and proof["production_loader_workers"] == 4,
         "EXACT_ORIGINAL_6072_ARROW_PROOF")
    need(len(matrix) == 8 and all(len(items) == 100 for items in matrix)
         and sorted(i for rank in matrix for i in rank) == list(range(800))
         and sorted(physical_map) == list(range(800)) and all(type(i) is int for i in physical_map)
         and all(type(i) is int for rank in matrix for i in rank)
         and len(source_by_position) == 800 and len(set(source_by_position)) == 12
         and all(re.fullmatch("[a-f0-9]{64}", value) for value in source_by_position)
         and [items[:12] for items in matrix] == proof["first12_logical_by_rank"],
         "EXACT_ALL_800_OCCURRENCES_AND_96_HISTORICAL_PREFIX")

    def project(logical):
        physical = physical_map[logical]
        return dict(logical=logical, physical=physical, source_line_SHA256=source_by_position[physical])

    return [list(map(project, row[:16])) for row in matrix]


def bind(opened, proof, path, rank_files, request):
    need(opened["request"] == ORIGINAL and opened["actual_step"] == "1103606.6291" and opened["native_DCU"] == 0
         and opened["GPU_step"] == "1103606.6289" and opened["post_step"] == "1103606.6290"
         and opened["checkpoint_step"] == 3 and opened["independent_resume_values"] is True
         and opened["device_restore_verified"] is False and opened["actual_optimizer_updates"] == 0
         and set(opened["files"]) == MEMBERS, "EXACT_AUTHENTICATED_6291_NATIVE_CP3_READER_RESULT")
    prefixes = order(proof)
    by_rank = []
    need(len(opened["rank_witness"]) == 8, "EXACT_ORIGINAL_EIGHT_CPU_READER_RANKS")
    for rank, witness in enumerate(opened["rank_witness"]):
        need(witness["rank"] == rank, "EXACT_6291_RANK_WITNESS_ORDER")
        saved, result = rank_files(rank, witness)
        first = [{key: row[key] for key in ("logical", "physical", "source_line_SHA256")} for row in result["inputs"]]
        need(saved["request"] == ORIGINAL and saved["rank"] == result["rank"] == rank
             and saved["global_step"] == result["completed_global_step"] == 3 and result["saved_checkpoints"] == [3]
             and first == prefixes[rank][:12] and len(result["outputs"]) == 12,
             "EXACT_6289_OBSERVED_FIRST_12_AND_6072_ORDER_MATCH")
        by_rank.append({key: saved[key] for key in ("adapter", "optimizer", "scheduler", "RNG")})
    need(all(by_rank[rank][key] == by_rank[0][key] for rank in range(8) for key in ("adapter", "optimizer", "scheduler")),
         "EXACT_COMMON_CP3_VALUES_ALL_RANKS")
    return dict(schema="vizwiz-native-cp3-resume4-inputs-v1", request=request, original_request=ORIGINAL,
                checkpoint=str(path), files=opened["files"], original_CP3_reader_stdout_SHA256=OPEN_SHA,
                arrow_SHA256=ARROW_SHA, first16_by_rank=prefixes, logical_to_physical=proof["logical_to_physical"],
                expected_rank_state=by_rank, nominal_steps=25, planned_actual_updates=1,
                skipped_per_rank=12, new_per_rank=4, training_READY=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cp3-reader-stdout", type=Path, required=True)
    parser.add_argument("--request", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    new = args.request
    need(re.fullmatch("[a-f0-9]{32}", new) and new not in {ORIGINAL, ARROW_REQUEST, "b62ee309cd474b9487c18d9b8da47792"}
         and args.output == R / "results" / ("vizwiz-cp3-resume4-inputs-" + new) / "binding.json",
         "EXACT_NEW_PRIVATE_INPUT_NAMESPACE")
    opened = read(args.cp3_reader_stdout, OPEN_SHA)
    proof = read(ARROW, ARROW_SHA)
    need({item.name for item in CHECKPOINT.iterdir()} == MEMBERS, "EXACT_ORIGINAL_17_CP3_MEMBERS")
    for name, pin in opened["files"].items():
        need(name in MEMBERS, "EXACT_ALLOWED_CP3_MEMBER")
        check_file(CHECKPOINT / name, 256 << 20, pin)

    def rank_files(rank, witness):
        root = ROOT / "continuous-witness" / f"rank-{rank:02d}"
        return read(root / "checkpoint-3-state.json", witness["native_save"]), read(root / "result.json", witness["training_result"])

    contract = bind(opened, proof, CHECKPOINT, rank_files, new)
    state = read(CHECKPOINT / "trainer_state.json", contract["files"]["trainer_state.json"])
    config = read(CHECKPOINT / "args.json", contract["files"]["args.json"])
    need((state["global_step"], state["max_steps"], state["train_batch_size"], state["epoch"]) == (3, 25, 1, .12)
         and (config["max_steps"], config["per_device_train_batch_size"], config["gradient_accumulation_steps"]) == (25, 1, 4)
         and config["ignore_data_skip"] is config["resume_only_model"] is False,
         "EXACT_800_8_RANK_NATIVE_MID_EPOCH_CURSOR")
    args.output.parent.mkdir(mode=0o700)
    raw = canonical(contract) + b"\n"
    with args.output.open("xb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    print(json.dumps(dict(request=new, binding_SHA256=sha256(raw).hexdigest(), CP3_files=17, same_first_rank_slots=96,
                          next_slots=32, model_forwards=0, updates=0, training_READY=False), sort_keys=True))


if __name__ == "__main__":
    main()
