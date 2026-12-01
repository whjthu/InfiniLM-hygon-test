"""Bind an existing guarded stage runner and its result to a pipeline attempt.

A descriptor freezes the command bytes and exact arguments. The existing entry
remains responsible for target node admission, launch authority and its worker.
"""
from argparse import ArgumentParser
from pathlib import Path
import os
import re
import subprocess
import sys

from training_pipeline import write_once
from training_pipeline_contracts import artifact, digest, identifier, need, read_json, relative_file, sha_file


def attempt_scope(context):
    root = Path(context["run_root"]).resolve(strict=True)
    attempt = Path(context["attempt_root"]).resolve(strict=True)
    identity = context["identity"]
    need(attempt == root / identity["stage"] / f"{identity['attempt']:04}", "Unexpected pipeline attempt location")
    return root, attempt


def result(context, source_file):
    run, attempt = attempt_scope(context)
    fields = read_json(source_file)
    need(set(fields) == {"artifacts", "metrics"} and fields["artifacts"], "Unexpected worker evidence")
    for item in fields["artifacts"].values():
        artifact(run, item)
    write_once(attempt / "result.json", dict(identity=context["identity"], status="passed", **fields))


def launch(context, descriptor_file, expected_sha, code):
    _, attempt = attempt_scope(context)
    need(digest(expected_sha) and sha_file(descriptor_file) == expected_sha, "Launcher descriptor bytes changed")
    descriptor = read_json(descriptor_file)
    need(set(descriptor) == {"entry", "sha256", "argv", "response_file"}, "Unexpected guarded launcher descriptor")
    child = relative_file(code, descriptor["entry"])
    need(child.suffix == ".py" and sha_file(child) == descriptor["sha256"], "Guarded launcher bytes changed")
    args = descriptor["argv"]
    need(isinstance(args, list) and all(isinstance(arg, str) and "\0" not in arg for arg in args), "Invalid guarded arguments")
    response = relative_file(attempt, descriptor["response_file"], exists=False)
    need(not response.exists(), "Guarded response already exists")
    environment = dict(os.environ, HYGON_PIPELINE_CONTEXT=str(attempt / "context.json"),
                       HYGON_PIPELINE_RESPONSE=str(response))
    subprocess.run([sys.executable, "-B", "-X", "utf8", str(child), *args], cwd=code, env=environment,
                   stdin=subprocess.DEVNULL, check=True)
    if context["mode"] == "slurm":
        submission = read_json(response)
        need(set(submission) == {"job_id", "job_name", "owner"}
             and re.fullmatch(r"\d+(\.\d+)?", submission["job_id"])
             and identifier(submission["job_name"]) and identifier(submission["owner"]),
             "Unexpected guarded launch identity")
        write_once(attempt/"submitted.json", dict(identity=context["identity"], **submission))
    else:
        result(context, response)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--context", type=Path, required=True)
    modes = parser.add_subparsers(dest="action", required=True)
    start = modes.add_parser("launch")
    start.add_argument("--descriptor", type=Path, required=True)
    start.add_argument("--descriptor-sha256", required=True)
    start.add_argument("--code-root", type=Path, default=Path(__file__).resolve().parents[1])
    record = modes.add_parser("record-result")
    record.add_argument("--evidence", type=Path, required=True)
    args = parser.parse_args()
    context = read_json(args.context)
    if args.action == "launch":
        launch(context, args.descriptor, args.descriptor_sha256, args.code_root.resolve(strict=True))
    else:
        result(context, args.evidence)


if __name__ == "__main__":
    main()
