"""Read and score the six recovered CP20 development slots against sealed controls."""
import argparse
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
import re
from statistics import fmean
from types import SimpleNamespace

import checkpoint
import comparison
import plan
from scheduler_bridge import verify as verify_bridge

CP25_DIR = "sdxl-seven-cp25-six-af14798a7a13405f98aba6cbddd76869"
CP25_REQUEST = "af14798a7a13405f98aba6cbddd76869"
CP25_RESULT = "776fb269e142979b64984a3cb9e7985f95b7f10abc8f482ea4bd2fca7b0817a5"
CP25_LEDGER = "55a19201bd6015d2859ad28ea0eef41c83a2674995a763e64aa2062d15ca5ce3"
CP25_SCORE = "24fff2ad9de05114c8a7033eb260cef5ed8c1febb5a78af3405ef01ab8ee5c6d"
STOCK_SCORER = "726c77a7e1df9a37ff82974fa1f858ccd34611c94625fdf6774c11728eee5d51"
ARMS = ("seven_row_cp25", "base")


def paired(old_status, old_rows, cp25_rows, fresh, rows):
    facts = fresh["facts"]
    counts = {kind: sum(row["outcome"] == kind for row in rows)
              for kind in ("completed", "error", "missing")}
    plan.need(fresh["counts"] == counts and fresh["only_new_arm"] == comparison.NEW_ARM
              and fresh["original_result_SHA256"] == comparison.OLD_RESULT
              and facts["adapter_manifest_SHA256"] == checkpoint.CHECKPOINT_SHA
              and facts["adapter_SHA256"] == checkpoint.ADAPTER_SHA, "EXACT_RECOVERED_ARM_AND_FAILURE_DENOMINATOR")
    if any(row["outcome"] == "completed" for row in rows):
        verify_bridge(facts, rows, old_status["facts"]["effective_scheduler_config_SHA256"],
                      complete=fresh["passed"] is True)
        plan.need(facts["latent_manifest_SHA256"] == comparison.OLD_LATENTS and facts["model_loads"] == 1 and
                  facts["live_adapter"] == dict(active=comparison.NEW_ARM, SHA256=checkpoint.ADAPTER_SHA,
                                               strength=1.0, tensors=1120), "EXACT_RECOVERED_ACTIVE_LORA")
    for i, row in enumerate(rows):
        base = old_rows["base", i]
        prior = cp25_rows["seven_row_cp25", i]
        plan.need(plan.same_noise(base, prior) and (row["outcome"] != "completed" or
                  plan.same_noise(row, base) and plan.same_noise(row, prior)), "EXACT_MATCHED_NOISE_AND_TIMESTEPS")
    return counts


def summarize(results):
    good = [row for row in results if row["status"] == "scored"]
    families = sorted({row["family"] for row in results})
    values = {family: {
        "scored": sum(row["family"] == family for row in good),
        "deltas": {arm: fmean(row["recovered_cp20"] - row[arm] for row in good if row["family"] == family)
                   if any(row["family"] == family for row in good) else None for arm in ARMS},
    } for family in families}
    return dict(counts={kind: sum(row["status"] == kind for row in results) for kind in ("scored", "error", "missing")},
                family=values, equal_family_delta={arm: fmean(values[key]["deltas"][arm] for key in families)
                if len(good) == 6 else None for arm in ARMS})


def run(args):
    plan.need(all(os.environ.get(key) == "-1" for key in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"))
              and os.environ.get("SLURM_STEP_GPUS") in (None, "", "(null)"), "EXACT_DEVELOPMENT_ZERO_GRES")
    frozen, manifest_sha = plan.frozen(args.plan)
    old, old_rows = comparison.original(args.original, frozen, manifest_sha)
    earlier, cp25 = comparison.results(args.cp25, frozen, manifest_sha, ("seven_row_cp25",), CP25_RESULT, images=False)
    plan.need(earlier["request"] == CP25_REQUEST and earlier["facts"]["step"] == "1103606.5783" and earlier["passed"] is True
              and earlier["generations_SHA256"] == CP25_LEDGER, "EXACT_5783_DEVELOPMENT_ONLY")
    terminal = json.loads(plan.read(args.terminal, 16 << 10, args.terminal_sha))
    plan.need(set(terminal) == {"request", "numbered_gpu_step", "worker_result_SHA256", "independent_post_clean"}
              and terminal["independent_post_clean"] is True and re.fullmatch(r"1103606\.\d+", terminal["numbered_gpu_step"])
              and terminal["numbered_gpu_step"] not in ("1103606.5783", "1103606.5787", "1103606.6046"),
              "EXACT_INDEPENDENT_NEW_DEVELOPMENT_TERMINAL")
    fresh, fresh_rows = comparison.results(args.new, frozen, manifest_sha, (comparison.NEW_ARM,),
                                            terminal["worker_result_SHA256"], images=False)
    plan.need(fresh["request"] == terminal["request"] and fresh["facts"]["step"] == terminal["numbered_gpu_step"],
              "EXACT_RECOVERED_CP20_GENERATION_STEP")
    rows = [fresh_rows[comparison.NEW_ARM, i] for i in range(6)]
    generation_counts = paired(old, old_rows, cp25, fresh, rows)
    score = json.loads(plan.read(args.cp25_score, 64 << 10, CP25_SCORE))
    prior = score["result"]
    plan.need(prior["new_generation_SHA256"] == CP25_RESULT and prior["planned_pairs"] == 6 and
              prior["plan_SHA256"] == manifest_sha and score["independent"]["independent_arithmetic"] is True,
              "EXACT_5785_FROZEN_DEVELOPMENT_CONTROLS")
    retained = prior["results"]
    for item, row in zip(frozen["samples"], retained, strict=True):
        plan.need(row["status"] == "scored" and (row["pair"], row["family"]) == (item["pair"], item["family"]),
                  "EXACT_ORIGINAL_DEVELOPMENT_SCORE_SLOT")
    raw = plan.read(args.scorer, 64 << 10, STOCK_SCORER)
    spec = spec_from_file_location("retained_sdxl_clip", args.scorer)
    scorer = module_from_spec(spec)
    exec(compile(raw, str(args.scorer), "exec"), scorer.__dict__)
    for path in (args.plan, args.original, args.cp25, args.new, args.terminal, args.cp25_score,
                 args.scorer, args.prior_scorer, args.weights, args.provider):
        scorer.readonly(path)
    results = [dict(status="error" if row["outcome"] == "error" else "missing",
                    generation_outcome=row["outcome"]) for row in rows]
    activity = dict(new_image_encodings=0, new_image_encoding_attempts=0)
    scorer.score(SimpleNamespace(new=args.new, provider=args.provider, weights=args.weights, prior_scorer=args.prior_scorer),
                 frozen["samples"], rows, results, activity)
    for row, retained_row in zip(results, retained, strict=True):
        row.update(pair=retained_row["pair"], family=retained_row["family"],
                   **{arm: retained_row[arm] for arm in ARMS})
        if row["status"] == "scored":
            row["recovered_cp20"] = row.pop("four_row_cp25")
    value = dict(scope="development_diagnostic", score_class="secondary_CPU_CLIP", planned_pairs=6,
                 generation_counts=generation_counts, retained_CP25_result_SHA256=CP25_RESULT,
                 new_CP20_result_SHA256=terminal["worker_result_SHA256"], results=results, **activity,
                 **summarize(results), formal_FID=False, human_primary=False, domain_credit=0)
    plan.put(args.output, plan.wire(value))
    return value


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("plan", "original", "cp25", "new", "terminal", "cp25-score", "scorer", "prior-scorer", "weights",
                "provider", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--terminal-sha", required=True)
    run(p.parse_args())
