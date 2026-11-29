"""Score the six new SDXL development outputs with the original CPU CLIP."""

from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
from statistics import fmean
from types import SimpleNamespace

import comparison
import plan


SCORER = "726c77a7e1df9a37ff82974fa1f858ccd34611c94625fdf6774c11728eee5d51"
FOUR_REPORT = "a489e4a8c83b56b2d78484885739d2dc74493d893ada00c7507b26fae3fcf346"
GEN_PUBLIC = "31725a1bce8164ca01f5212ac6ee07d2ed622d4e46ae3bb0cf2d7610ea2c94c7"
WORKER = "776fb269e142979b64984a3cb9e7985f95b7f10abc8f482ea4bd2fca7b0817a5"
BASE = ("base", "two_row_cp25", "four_row_cp25")


def prior_module(path):
    raw = plan.read(path, 64 << 10, SCORER)
    spec = spec_from_file_location("retained_four_row_clip", path)
    module = module_from_spec(spec)
    exec(compile(raw, str(path), "exec"), module.__dict__)
    return module


def retained_four(raw, frozen, old_controls):
    report = json.loads(raw)
    score = report["score"]
    plan.need(report["accounting_utc"][:4] == ["1194900.2823", "sdxl-four-row-cp25-clip-v1-05c83b4ed280",
                                             "COMPLETED", "0:0"]
              and report["independent"]["response"]["independent_arithmetic_pass"]
              and score["counts"] == {"scored": 6, "error": 0, "missing": 0}
              and score["metric"] == "OpenAI CLIP ViT-B/32 normalized cosine", "EXACT_PRIOR_FOUR_ROW_SCORE")
    rows = score["results"]
    for row, sample, old in zip(rows, frozen["samples"], old_controls, strict=True):
        plan.need((row["pair"], row["family"], row["status"]) == (sample["pair"], sample["family"], "scored")
                  and row["base"] == old["base"] and row["two_row_cp25"] == old["cp25"],
                  "EXACT_PRIOR_CONTROL_ROW")
    return rows


def summarize(rows):
    families = sorted({row["family"] for row in rows})
    ready = [row for row in rows if row["status"] == "scored"]
    for row in ready:
        row["delta"] = {arm: row["seven_row_cp25"] - row[arm] for arm in BASE}
    groups = {}
    for family in families:
        matched = [row for row in ready if row["family"] == family]
        groups[family] = dict(scored=len(matched), delta={arm: fmean(row["delta"][arm] for row in matched)
                                                       if matched else None for arm in BASE})
    full = len(ready) == 6
    return dict(counts={outcome: sum(row["status"] == outcome for row in rows)
                        for outcome in ("scored", "error", "missing")}, family=groups,
                equal_family_delta={arm: fmean(group["delta"][arm] for group in groups.values())
                                    if full else None for arm in BASE})


def run(request):
    work = Path("/score-scope")
    generated = Path("/seven-generation")
    old = Path("/old-generation")
    provider = Path("/clip-runtime/provider")
    weights = Path("/clip-runtime/ViT-B-32.pt")
    result = Path("/score-out") / "result.json"
    plan.need(all(os.environ.get(key) == "-1" for key in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"))
              and os.environ.get("SLURM_STEP_GPUS") in (None, "", "(null)"), "EXACT_ZERO_GRES_CLIP")
    scorer = prior_module(work / "score_cpu_four.py")
    for path in (work, generated, old, provider, weights):
        scorer.readonly(path)
    frozen, plan_sha = plan.frozen(work / "PLAN.json")
    evidence = json.loads(plan.read(work / "generation-result.json", 64 << 10, GEN_PUBLIC))
    terminal = evidence["slurm"]["rows"]
    plan.need(terminal[1][0] == "1103606.5783" and terminal[2][0] == "1103606.5784"
              and all(row[2:4] == ["COMPLETED", "0:0"] for row in terminal) and
              evidence["independent"]["worker"]["SHA256"] == WORKER and
              evidence["independent"]["independent_post_clean"], "EXACT_ORIGINAL_EVALUATION_TERMINAL")
    old_scores = scorer.original_controls(work / "controls-2765.json", frozen, plan_sha)
    baseline = retained_four(plan.read(work / "controls-2823.json", 64 << 10, FOUR_REPORT), frozen, old_scores)
    _, old_records = comparison.original(old, frozen, plan_sha)
    status, records = comparison.results(generated, frozen, plan_sha, (comparison.NEW_ARM,), WORKER, images=False)
    plan.need(status["passed"] and status["request"] == "af14798a7a13405f98aba6cbddd76869",
              "EXACT_5783_NATIVE_SOURCE")
    slots = [records[comparison.NEW_ARM, i] for i in range(6)]
    plan.need(all(plan.same_noise(row, old_records["base", i]) for i, row in enumerate(slots)), "SAME_NOISE_5783")
    results = [dict(pair=row["pair"], family=row["family"], status="missing",
                    **{arm: baseline[i][arm] for arm in BASE}) for i, row in enumerate(slots)]
    counts = dict(new_image_encodings=0, new_image_encoding_attempts=0)
    # The earlier scorer writes its new score under its historical arm name.
    new = [dict(status="missing") for _ in slots]
    scorer.score(SimpleNamespace(prior_scorer=work / "score_cpu_prior.py", new=generated, provider=provider, weights=weights),
                 frozen["samples"], slots, new, counts)
    for row, value in zip(results, new, strict=True):
        if value["status"] == "scored":
            value["seven_row_cp25"] = value.pop("four_row_cp25")
        row.update(value)
    plan.put(result, plan.wire(dict(request=request, plan_SHA256=plan_sha, new_generation_SHA256=WORKER, **counts,
                                  metric=scorer.METRIC, scope="development_diagnostic", planned_pairs=6,
                                  results=results, **summarize(results), formal_domain_credit=0)))


if __name__ == "__main__":
    import sys

    run(sys.argv[1])
