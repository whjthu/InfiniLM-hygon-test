"""Discover an immutable backend, and construct a common recipe invocation."""
from argparse import ArgumentParser
from pathlib import Path
import json
import subprocess
import sys

from training_pipeline_contracts import digest, need, sha_file


def command(checkout, expected_sha256, case, reference, assets, run_name, cards, execute, resume=None):
    checkout = checkout.resolve(strict=True)
    entry = (checkout / "tools/hygon_training_recipe.py").resolve(strict=True)
    need(entry.is_relative_to(checkout) and digest(expected_sha256) and sha_file(entry) == expected_sha256,
         "Common training registry entry differs from the frozen package")
    argv = [sys.executable, "-B", "-s", str(entry), case, "--a100-launch", str(reference.resolve(strict=True)),
            "--asset-map", str(assets.resolve(strict=True)), "--run-name", run_name,
            "--cards", cards, "--run" if execute else "--dry-run"]
    if resume:
        argv.extend(("--resume-from-checkpoint", str(resume.resolve(strict=True))))
    return argv


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", type=Path, required=True)
    parser.add_argument("--entry-sha256", required=True)
    parser.add_argument("--case", required=True)
    parser.add_argument("--a100-launch", type=Path, required=True)
    parser.add_argument("--asset-map", type=Path, required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--cards", required=True)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    argv = command(args.checkout, args.entry_sha256, args.case, args.a100_launch, args.asset_map,
                   args.run_name, args.cards, execute=False, resume=args.resume)
    result = subprocess.run(argv, cwd=args.checkout, check=True, stdin=subprocess.DEVNULL,
                            capture_output=True, timeout=45, text=True)
    need(len(result.stdout) <= 1 << 20, "Dry-run response exceeds bound")
    print(json.dumps({"entry": "tools/hygon_training_recipe.py", "case": args.case, "dry_run": result.stdout},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
