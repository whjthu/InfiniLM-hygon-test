"""Read both native latent payloads after independently verified Slurm accounting."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re

import contract as c


ASSETS = ("bolt_cutters_01", "crowbar_01")
NODE, PARENT = "f13r3n14", "1103606"


def review(folder, request, worker_sha, terminal, terminal_sha):
    raw = c.read(folder / "worker.json", 24_576)
    evidence = c.read(terminal, 16_384)
    c.require(c.pin(raw)["SHA256"] == worker_sha and c.pin(evidence)["SHA256"] == terminal_sha,
              "EXACT_WORKER_AND_INDEPENDENT_TERMINAL_PINS")
    worker, accounting = json.loads(raw), json.loads(evidence)
    c.require(re.fullmatch(r"[0-9a-f]{32}", request) and accounting["request"] == worker["request"] == request
              and accounting["worker_SHA256"] == worker_sha and accounting["independent"] is True
              and accounting["TZ"] == "UTC", "INDEPENDENT_ACCOUNTING_SCOPE")
    row = accounting["accounting"]
    c.require(type(row) is list and len(row) == 9 and row[0] == worker["actual_step"]
              and re.fullmatch(PARENT + r"\.\d+", row[0]) and row[1] == f"{c.LABEL}-{request[:12]}-gpu"
              and row[2:4] == ["COMPLETED", "0:0"] and row[4].isdecimal() and row[5] == worker["node"] == NODE,
              "EXACT_NUMERIC_GPU_TERMINAL")
    start, end = (datetime.strptime(value, "%Y-%m-%dT%H:%M:%S").replace(tzinfo=timezone.utc).timestamp()
                  for value in row[7:9])
    elapsed = int(row[4])
    c.require(0 <= elapsed <= 600 and worker["epoch"] - 1 <= start <= end <= worker["deadline"] + 1
              and abs(end - start - elapsed) <= 1, "ORIGINAL_SINGLE_EPOCH")
    resources = dict(value.split("=", 1) for value in row[6].split(","))
    gres = {key: value for key, value in resources.items() if key.startswith("gres/")}
    c.require(len(resources) == len(row[6].split(",")) and resources.get("node") == "1"
              and resources.get("cpu") == "8" and resources.get("mem") in {"128000M", "125G"}
              and gres in ({"gres/dcu": "1"}, {"gres/dcu:gfx936": "1"},
                           {"gres/dcu": "1", "gres/dcu:gfx936": "1"}), "EXACT_SINGLE_DCU_RESOURCES")
    c.require(worker["passed"] is True and worker["phase"] == "sealed" and worker["mode"] == "encode"
              and worker["recipe"] == c.RECIPE and worker["vae_loads"] == worker["actual_GPU"] == 1
              and worker["actual_candidate_latents"] == worker["actual_native_encode_calls"]
              == worker["native_encode_attempts"] == 2 and worker["planned_frames"] == worker["validated_frames"] == 18
              and worker["training_rows"] == worker["text_embeddings"] == worker["optimizer_updates"] == 0,
              "ONE_LOAD_TWO_ENCODES_NO_TRAINING")
    asset = worker["asset"]
    c.require(asset["config"] == c.CONFIG_PIN and asset["header"] == c.HEADER_PIN and asset["weight"] == c.WEIGHTS_PIN
              and asset["actual_whole_weight_SHA256"] == c.WEIGHTS_PIN["SHA256"]
              and worker["source"]["active_class_source"] == c.SOURCE_PIN, "EXACT_NATIVE_PROVIDER_AND_WEIGHTS")
    c.require(tuple(clip["asset"] for clip in worker["clips"]) == ASSETS
              and tuple(clip["asset"] for clip in worker["media"]) == ASSETS, "SAME_TWO_ORDERED_MEDIA_AND_OUTPUTS")
    latents = []
    for clip, media in zip(worker["clips"], worker["media"], strict=True):
        runtime = clip["runtime"]
        c.require(runtime["actual_qualified_mapping"] is True and runtime["actual_native_encode_calls"] == 1
                  and runtime["architecture"] == "gfx936" and runtime["device"] == "cuda:0"
                  and runtime["native_input_shape"] == c.INPUT_SHAPE and runtime["native_input_dtype"] == "bfloat16"
                  and runtime["config_scale"] == 1.03682 and runtime["config_shift"] == 0.0
                  and runtime["posterior"] == "mode" and len(set(media["decoded_RGB_SHA256"])) == 9,
                  "ACTUAL_NATIVE_PROVIDER_SHAPE_AND_MEDIA")
        filename = clip["asset"] + "." + c.LATENT
        c.require(clip["filename"] == filename, "CANONICAL_LATENT_MEMBER")
        measured = c.payload_summary(c.read(folder / filename, c.BYTES, clip["latent"]["payload"]), c.SHAPE)
        c.require(measured == clip["latent"], "INDEPENDENT_PAYLOAD_NUMERIC_SUMMARY")
        latents.append({"asset": clip["asset"], "decoded_RGB_SHA256": media["decoded_RGB_SHA256"],
                        "prompt_SHA256": media["prompt_SHA256"], "latent": measured,
                        "actual_pci": runtime["actual_pci"],
                        "torch_reserved_peak_bytes": runtime["torch_reserved_peak_bytes"]})
    c.require(len({x["actual_pci"] for x in latents}) == 1
              and len({x["latent"]["payload"]["SHA256"] for x in latents}) == 2, "SAME_CARD_DISTINCT_NATIVE_PAYLOADS")
    return {"request": request, "worker": c.pin(raw), "terminal": c.pin(evidence), "accounting": row,
            "independent": True, "actual_latents": latents, "training_rows": 0, "optimizer_updates": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", required=True)
    parser.add_argument("--worker-dir", type=Path, required=True)
    parser.add_argument("--worker-sha256", required=True)
    parser.add_argument("--terminal", type=Path, required=True)
    parser.add_argument("--terminal-sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    outcome = review(args.worker_dir, args.request, args.worker_sha256, args.terminal, args.terminal_sha256)
    print(json.dumps({"request": args.request, "readback": c.write(args.out, c.encoded(outcome)),
                      "verified_latents": len(outcome["actual_latents"])}))


if __name__ == "__main__":
    main()
