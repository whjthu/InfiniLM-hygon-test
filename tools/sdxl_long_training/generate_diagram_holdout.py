"""Generate the entire frozen diagram test split with one trained SDXL adapter."""

from argparse import ArgumentParser
import json
import math
from pathlib import Path
import subprocess

from data import digest, rows, write


def main():
    parser = ArgumentParser(description=__doc__)
    for path in ("pipeline", "pipeline_manifest", "holdout", "adapter", "output"):
        parser.add_argument(path, type=Path)
    for pin in ("pipeline-manifest-sha", "holdout-sha", "adapter-sha"):
        parser.add_argument("--" + pin, required=True)
    parser.add_argument("--size", type=int, required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--guidance", type=float, required=True)
    args = parser.parse_args()

    if not (128 <= args.size <= 1024 and args.size % 64 == 0 and 10 <= args.steps <= 100
            and math.isfinite(args.guidance) and 1 <= args.guidance <= 20):
        raise ValueError("Invalid frozen generation configuration")
    fs = subprocess.check_output(["findmnt", "-n", "-o", "FSTYPE", "--target", str(args.output.parent)], text=True).strip()
    if fs not in {"afs", "openafs", "nfs", "nfs4"}:
        raise ValueError("Expected a shared destination")
    if (digest(args.pipeline_manifest) != args.pipeline_manifest_sha or digest(args.holdout) != args.holdout_sha
            or args.adapter.suffix != ".safetensors" or digest(args.adapter) != args.adapter_sha):
        raise ValueError("A frozen pipeline, holdout or adapter has changed")
    model_files = json.loads(args.pipeline_manifest.read_bytes())
    actual = {file.relative_to(args.pipeline).as_posix() for file in args.pipeline.rglob("*") if file.is_file()}
    if actual != model_files.keys():
        raise ValueError("The installed model member set differs")
    for name, meta in model_files.items():
        path = args.pipeline / name
        if path.is_symlink() or path.stat().st_size != meta["bytes"] or digest(path) != meta["SHA256"]:
            raise ValueError("The installed model bytes differ")
    items = [row for row in rows(args.holdout) if row["split"] == "test"]
    if not items or len({row["id"] for row in items}) != len(items) or len({row["generation_seed"] for row in items}) != len(items):
        raise ValueError("Nonunique test IDs or generation RNG seeds")

    import torch
    from diffusers import EulerDiscreteScheduler, StableDiffusionXLPipeline

    if torch.cuda.device_count() != 1:
        raise ValueError("The evaluation task requires one assigned accelerator")
    device = torch.device("cuda:0")
    pipe = StableDiffusionXLPipeline.from_pretrained(args.pipeline, local_files_only=True, torch_dtype=torch.bfloat16,
                                                   use_safetensors=True).to(device)
    pipe.scheduler = EulerDiscreteScheduler.from_config(pipe.scheduler.config)
    pipe.load_lora_weights(args.adapter.parent, weight_name=args.adapter.name, local_files_only=True, use_safetensors=True)
    pipe.set_progress_bar_config(disable=True)
    args.output.mkdir(exist_ok=False)
    (args.output / "images").mkdir()
    write(args.output / "generation-plan.json", dict(
        holdout_sha256=args.holdout_sha, pipeline_manifest_sha256=args.pipeline_manifest_sha,
        adapter_sha256=args.adapter_sha, scheduler="EulerDiscreteScheduler", steps=args.steps,
        size=args.size, guidance=args.guidance, planned=len(items)))
    successes = 0
    with torch.inference_mode(), (args.output / "predictions.jsonl").open("x",encoding="utf-8",newline="\n") as log:
        for index, row in enumerate(items):
            generator = torch.Generator(device=device).manual_seed(row["generation_seed"])
            path = args.output / "images" / f"{index:04d}.png"
            value = dict(id=row["id"], seed=row["generation_seed"])
            try:
                results = pipe(row["prompt"], generator=generator, num_inference_steps=args.steps,
                               height=args.size, width=args.size, guidance_scale=args.guidance)
                if len(results.images) != 1 or results.images[0].size != (args.size,args.size):
                    raise ValueError("Invalid returned image")
                with path.open("xb") as media:
                    results.images[0].save(media,format="PNG")
                value.update(file=path.relative_to(args.output).as_posix(), sha256=digest(path), status="ok")
                successes += 1
            except (RuntimeError, OSError, ValueError) as error:
                value.update(status="failed", error=type(error).__name__)
            log.write(json.dumps(value,sort_keys=True) + "\n")
            log.flush()
    write(args.output / "generation-result.json", dict(planned=len(items),successful=successes,
          failed=len(items)-successes,predictions_sha256=digest(args.output / "predictions.jsonl")))


if __name__ == "__main__":
    main()
