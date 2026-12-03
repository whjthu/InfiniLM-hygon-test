"""Independently reload the original ART02 CP2 and tally its eight native-rank row witnesses."""

from argparse import ArgumentParser
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import os


ORIGINAL = "1103606.7706"
RUN = "results/qwen-art02-visual-grounding-pilot640-v1"
DATA = "results/qwen-art02-visual-grounding-input-v1/data/data.json"
DATA_SHA = "e5e568cf14299eff7e9bf69c3893cb78edbe063a2ed4542f2d4a2eec19b706d5"
READER_SHA = "d68778ddcc2fb3733b2bae89252767a14898eead76e45f82f2b8402fd20b0e68"
SOURCE_CLAIM_SHA = "7c6e81db54268703dce8e4b806e9991980e499a9a908cca75c5d29b3bbb80b2d"


def pinned(path, expected):
    if not path.is_file() or sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Original bytes changed: {path.name}")
    return path


def read(path):
    return json.loads(path.read_bytes())


def exposures(run):
    expected = {"rank", "microbatch_rows_per_step", "optimizer_updates"}
    witnesses = {}
    for rank in range(8):
        path = run / f"art02-rank-{rank}-exposure.json"
        record = read(path)
        if (set(record) != expected or type(record["rank"]) is not int or record["rank"] != rank
                or record["microbatch_rows_per_step"] != [16, 16] or record["optimizer_updates"] != [1, 2]):
            raise ValueError("ART02 rank did not complete the two original batches with actual optimizer updates")
        witnesses[path.name] = sha256(path.read_bytes()).hexdigest()
    return witnesses


def original_receipts(project, run, accounting_path, accounting_sha):
    result = read(run / "train-result.json")
    submit = read(run / "submission.json")
    update = read(run / "parameter-update.json")
    witness = read(run / "scheduler-witness.json")
    intent = read(run / "launch-intent.json")
    accounting = read(pinned(accounting_path, accounting_sha))
    expected = [ORIGINAL, "COMPLETED", "0:0"]
    fields = accounting["accounting_columns"]
    matches = [line for line in accounting["rows"] if line and line[0] == ORIGINAL]
    if fields != ["JobIDRaw", "State", "ExitCode"] or matches != [expected]:
        raise ValueError("Independent readback requires successful original Slurm accounting")
    if (result["slurm"] != ORIGINAL or result["step"] != 2 or submit["step"] != ORIGINAL
            or (update["from_step"], update["to_step"], update["tensor_count"]) != (0, 2, 504)
            or update["before"] == update["after"] or result["parameter_update"] != update
            or witness["horizon"] != 640 or witness["gradient_accumulation"] != 16
            or witness["scheduler"] != "cosine" or witness["configured_learning_rate"] != 0.00005
            or intent["data_manifest_sha256"] != DATA_SHA):
        raise ValueError("Original update, horizon, run identity or dataset binding differs")
    pinned(project / DATA, DATA_SHA)


def execute(project, reader_path, accounting_path, accounting_sha, output):
    import torch

    if torch.cuda.device_count() != 0 or not os.environ.get("SLURM_STEP_ID", "").isdecimal():
        raise ValueError("Read the checkpoint in a numbered zero-device DTK step")
    run = (project / RUN).resolve(strict=True)
    original_receipts(project, run, accounting_path, accounting_sha)
    rank_proofs = exposures(run)
    reader_path = pinned(reader_path, READER_SHA)
    spec = spec_from_file_location("verified_previous_m01_reader", reader_path)
    reader = module_from_spec(spec)
    spec.loader.exec_module(reader)
    recipe = {"steps": 2, "horizon": 640, "lr": 0.00005, "cards": 8, "training_step": ORIGINAL}
    with TemporaryDirectory(dir=output.parent, prefix=".art02-independent-reload-") as temporary:
        intermediate = Path(temporary) / "checkpoint-readback.json"
        reader.verify(run, recipe, SOURCE_CLAIM_SHA, intermediate)
        result = read(intermediate)
        optimizer = torch.load(run / "model-output/checkpoint-2/optimizer.pt", map_location="cpu", weights_only=True)
        states = optimizer["state"].values()
        if (len(states) != 504 or set(float(state["step"]) for state in states) != {2.0}
                or result["adapter_tensors"] != 504 or result["optimizer_states"] != 504):
            raise ValueError("Readback adapter or real optimizer-step count differs")
        result.update(data_manifest_sha256=DATA_SHA, native_accounting_sha256=accounting_sha,
                      source_claim_sha256=SOURCE_CLAIM_SHA, rank_exposure_sha256=rank_proofs,
                      actual_rows_per_update=[128, 128], actual_total_row_exposures=256)
        with output.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, allow_nan=False, sort_keys=True)
            stream.write("\n")


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("project", "reader", "accounting", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--accounting-sha", required=True)
    args = parser.parse_args()
    project = args.project.resolve(strict=True)
    output = args.output.parent.resolve(strict=True) / args.output.name
    if output != project / RUN / "independent-cp2-readback.json" or output.exists() or output.is_symlink():
        raise ValueError("Use the one independent original checkpoint receipt path")
    execute(project, args.reader, args.accounting, args.accounting_sha, output)


if __name__ == "__main__":
    main()
