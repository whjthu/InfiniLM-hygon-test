"""Pipeline adapter for immutable inputs and remote shared-storage acquisition."""
from argparse import ArgumentParser
from pathlib import Path

from training_pipeline import write_once
from training_pipeline_assets import prepare_asset
from training_pipeline_contracts import digest, need, need_shared_storage, read_json, sha_file


def manifest(path, expected):
    need(digest(expected) and sha_file(path) == expected, "Source manifest SHA-256 differs")
    return read_json(path)


def freeze(context, options):
    identity = context["identity"]
    need(identity["stage"] == "prepare" and context["profile"] != "smoke", "Production prepare context required")
    root = Path(context.get("shared_root") or context["afs_root"]).resolve(strict=True)
    run = Path(context["run_root"]).resolve(strict=True)
    folder = Path(context["attempt_root"]).resolve(strict=True)
    need(folder.is_relative_to(run) and run.is_relative_to(root), "Unexpected production storage scope")
    need_shared_storage(root)
    need_shared_storage(folder)
    for path in (options.assets, options.splits):
        need_shared_storage(path.resolve(strict=True))
    plan = manifest(options.assets, options.assets_sha256)
    splits = manifest(options.splits, options.splits_sha256)
    need(set(plan) == {"dataset", "weights"} and all(isinstance(x, list) and x for x in plan.values()),
         "Empty or malformed asset manifest")
    need(set(splits) == {"train", "development", "holdout"}, "Expected frozen train, development and holdout splits")
    markers = [value for group in splits.values() for value in group]
    need(markers and all(digest(value) for value in markers) and len(set(markers)) == len(markers),
         "Dataset identity missing, duplicate or overlapping")
    assets = {kind: [prepare_asset(root, item, options.fetch) for item in files] for kind, files in plan.items()}
    artifacts = {}
    for name, value in (("assets", assets), ("splits", splits)):
        path = folder / (name+".json")
        write_once(path, value)
        artifacts[name] = dict(path=path.relative_to(run).as_posix(), sha256=sha_file(path), bytes=path.stat().st_size)
    write_once(folder/"result.json", dict(identity=identity, status="passed", artifacts=artifacts, metrics={}))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--context", type=Path, required=True)
    cli.add_argument("--assets", type=Path, required=True)
    cli.add_argument("--assets-sha256", required=True)
    cli.add_argument("--splits", type=Path, required=True)
    cli.add_argument("--splits-sha256", required=True)
    cli.add_argument("--fetch", action="store_true")
    options = cli.parse_args()
    freeze(read_json(options.context), options)
