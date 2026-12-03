"""Run the frozen PPT pilot evaluator with writable shared caches and explicit error accounting."""

from argparse import ArgumentParser
from collections import Counter
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

from ppt_editable import canonical, records, shared
import ppt_qwen_blind_predict as original


CACHE_DIRECTORIES = {
    "HOME": "home",
    "HF_HOME": "hf",
    "XDG_CONFIG_HOME": "config",
    "XDG_CACHE_HOME": "xdg",
    "MIOPEN_CUSTOM_CACHE_DIR": "miopen-kernels",
    "MIOPEN_USER_DB_PATH": "miopen-db",
    "TMPDIR": "temporary",
}


def configure_cache(cache, output):
    host = output.parent.resolve(strict=True)
    if cache.parent.resolve(strict=True) != host or cache.is_symlink() or cache.resolve() == output.resolve():
        raise ValueError("Use a fresh cache directory inside the private evaluation output parent")
    shared(host)
    cache.mkdir(mode=0o700)
    for name, suffix in CACHE_DIRECTORIES.items():
        directory = cache / suffix
        directory.mkdir(mode=0o700)
        with NamedTemporaryFile(dir=directory) as proof:
            proof.write(b"shared-cache-write-proof")
            proof.flush()
        os.environ[name] = str(directory)


def check_generation(output):
    results = {}
    for arm in ("base", "candidate"):
        rows = records(output / f"{arm}.jsonl")
        if len(rows) != 64:
            raise ValueError("The evaluator must preserve all 64 planned rows per arm")
        results[arm] = {
            "generated": sum(isinstance(row.get("raw_response"), str)
                             and bool(row["raw_response"].strip()) for row in rows),
            "finish_reasons": dict(Counter(row["finish_reason"] for row in rows)),
            "errors": dict(Counter(row["error"] for row in rows if "error" in row)),
        }
    path = output / "generation-status.json"
    with path.open("xb") as stream:
        stream.write(canonical({"schema": 1, "arms": results}))
    if any(result["generated"] == 0 for result in results.values()):
        raise RuntimeError("At least one arm generated zero visible responses; preserve all failures")


def main():
    args = ArgumentParser(description=__doc__)
    args.add_argument("--cache", type=Path, required=True)
    wrapped, parameters = args.parse_known_args()
    if len(parameters) < 5 or any(value.startswith("-") for value in parameters[:5]):
        raise ValueError("Expected the five original PPT evaluator positional arguments")
    output = Path(parameters[4])
    configure_cache(wrapped.cache, output)
    sys.argv[1:] = parameters
    original.main()
    check_generation(output)


if __name__ == "__main__":
    main()
