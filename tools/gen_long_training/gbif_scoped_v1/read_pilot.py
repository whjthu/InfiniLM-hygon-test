"""Build independent GBIF original CP2 evidence for formal admission."""

from argparse import ArgumentParser
from collections import Counter
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import os
import re

from scope import DATA_SHA, RUN, read_pinned


READER_SHA = "d68778ddcc2fb3733b2bae89252767a14898eead76e45f82f2b8402fd20b0e68"
RESULT_NAME = "result.json"


def inspect_original(attempt, accounting, config, config_sha, result_sha):
    original = read_pinned(attempt / RESULT_NAME, result_sha)
    handle = original["slurm"]
    if (not re.fullmatch(r"1103606\.[0-9]+", handle)
            or accounting["accounting_columns"] != ["JobIDRaw", "State", "ExitCode"]
            or accounting["rows"] != [[handle, "COMPLETED", "0:0"]]):
        raise ValueError("The exact native two-update pilot must be successfully terminal")
    if (original["config_sha256"] != config_sha or original["actual_optimizer_updates"] != 2 or original["ranks"] != 8
            or original["data_receipt_sha256"] != DATA_SHA or original["pilot"]["horizon"] != 768
            or original["pilot"]["draw_unit"] != "ordered_three_image_row"
            or [row["draws"] for row in original["pilot"]["images_per_step"]] != [32, 32]
            or (config["pilot_updates"], config["pilot_global_batch"], config["steps"]) != (2, 32, 768)
            or config["learning_rate"] != 0.00002):
        raise ValueError("Checkpoint origin or measured three-image updates differ from the actual pilot scope")
    witness = read_pinned(attempt / "optimizer-witness.json", original["optimizer_witness_sha256"])
    if (witness["first_step"] != 0 or witness["final_step"] != 2 or witness["actual_updates"] != [1, 2]
            or witness["initial_adapter_sha256"] == witness["final_adapter_sha256"]):
        raise ValueError("The native optimizer updates or LoRA changes are missing")
    trace_pins = original["pilot"]["trace_sha256"]
    trace_names = [f"pilot-inputs-rank{rank}.json" for rank in range(8)]
    if set(trace_pins) != set(trace_names):
        raise ValueError("Original result is missing one or more rank input traces")
    counts = [Counter(), Counter()]
    for rank, name in enumerate(trace_names):
        trace = read_pinned(attempt / name, trace_pins[name])
        if (trace["rank"] != rank or len(trace["steps"]) != 2
                or not all(len(values) == 4 and all(re.fullmatch("[0-9a-f]{64}", v) for v in values)
                           for values in trace["steps"])):
            raise ValueError("Expected exactly four ordered triplets per rank in each measured update")
        for c, keys in zip(counts, trace["steps"]):
            c.update(keys)
    if [{"draws": sum(c.values()), "unique_images": len(c), "maximum_draws_per_image": max(c.values())}
        for c in counts] != original["pilot"]["images_per_step"]:
        raise ValueError("Observed rank traces do not reconstruct the original measured exposure counts")
    return handle


def verify(project, attempt, reader_path, account, account_sha, config, config_sha, result_sha, output):
    import torch
    from hashlib import sha256

    if torch.cuda.device_count() != 0 or not os.environ.get("SLURM_STEP_ID", "").isdecimal():
        raise ValueError("Independent checkpoint qualification uses a numbered native zero-card step")
    if not attempt.is_relative_to(project / RUN):
        raise ValueError("Qualification must use the original supervised GBIF view")
    start = inspect_original(attempt, read_pinned(account, account_sha), read_pinned(config, config_sha),
                             config_sha, result_sha)
    if sha256(reader_path.read_bytes()).hexdigest() != READER_SHA:
        raise ValueError("Original plain MiniCPM checkpoint reader version changed")
    spec = spec_from_file_location("pinned_minicpm_cp2_reader", reader_path)
    reader = module_from_spec(spec)
    spec.loader.exec_module(reader)
    recipe = {"format": "minicpm", "cards": 8, "steps": 2, "horizon": 768, "global_batch": 32,
              "lr": 0.00002, "training_step": start, "data_receipt_sha256": DATA_SHA}
    with TemporaryDirectory(dir=attempt, prefix=".gbif-independent-reload-") as temporary:
        original = Path(temporary) / "native-cp2.json"
        reader.verify(attempt, recipe, config_sha, original)
        results = json.loads(original.read_bytes())
    if results["optimizer_states"] != results["adapter_tensors"] or len(results["rank_rng_sha256"]) != 8:
        raise ValueError("Independent adapter/update or rank RNG count is incomplete")
    result = {"data_receipt_sha256": DATA_SHA, "actual_optimizer_updates": 2, "ranks": 8, "horizon": 768,
              "actual_rows_per_update": [32, 32], "actual_image_slots": 192, "training_step": start,
              "independent_read_step": os.environ["SLURM_JOB_ID"] + "." + os.environ["SLURM_STEP_ID"],
              "original_accounting_sha256": account_sha, "original_result_sha256": result_sha,
              "checkpoint_readback": results}
    with output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, allow_nan=False, sort_keys=True)
        stream.write("\n")


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("project", "attempt", "reader", "accounting", "config"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--accounting-sha", required=True)
    parser.add_argument("--config-sha", required=True)
    parser.add_argument("--result-sha", required=True)
    a = parser.parse_args()
    attempt = a.attempt.resolve(strict=True)
    output = attempt / "independent-checkpoint-2.json"
    if output.exists() or output.is_symlink():
        raise ValueError("The original independent checkpoint witness already exists")
    verify(a.project.resolve(strict=True), attempt, a.reader, a.accounting, a.accounting_sha,
           a.config, a.config_sha, a.result_sha, output)


if __name__ == "__main__":
    main()
