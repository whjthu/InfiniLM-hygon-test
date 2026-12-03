"""Compare paired Z-Image renders against the frozen ART-02 geometry cohort."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import json
from pathlib import Path
from random import Random
import re
import sys

from art02_geometry import judge
from data import digest, rows


ARMS = ("base", "candidate")
SHA = re.compile(r"[0-9a-f]{64}")


def read_frozen(path, expected):
    if not SHA.fullmatch(expected) or digest(path) != expected:
        raise ValueError(f"Frozen evidence differs for {path.name}")
    return rows(path)


def prompts_and_noise(prompts, prompt_sha, noise, noise_sha, cases):
    plan = read_frozen(prompts,prompt_sha)
    frozen_noise = read_frozen(noise,noise_sha)
    if len(plan) != cases or len(frozen_noise) != cases or len({r["id"] for r in plan}) != cases:
        raise ValueError("Prompt and initial latent denominators must match the entire blind cohort")
    for prompt, noise_row in zip(plan,frozen_noise,strict=True):
        if (set(prompt) != {"id","prompt","seed"} or prompt["id"] != noise_row["id"]
                or prompt["seed"] != noise_row["seed"] or not SHA.fullmatch(noise_row["latent_sha256"])):
            raise ValueError("Prompt / initial latent identities differ")
    return plan, frozen_noise


def validate_arm(result_file, expected_sha, prompts, noise, eligible):
    attempts = read_frozen(result_file,expected_sha)
    mapped = {}
    for item in attempts:
        ident = item["id"]
        if (ident in mapped or ident not in eligible or item["seed"] != prompts[ident]["seed"]
                or item["status"] not in {"failed","ok"}):
            raise ValueError("Duplicate, wrong seed or foreign render")
        if item["status"]=="ok" and item["latent_sha256"] != noise[ident]["latent_sha256"]:
            raise ValueError("The native initial latent did not match the frozen shared input")
        mapped[ident] = item
    return mapped


def classify(root, case, render):
    empty = dict(count_exact=False,color_and_position_exact=False)
    if render is None:
        return dict(empty,status="missing")
    if render["status"]!="ok":
        return dict(empty,status="render_failed")
    path = (root/render["file"]).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Image escaped its exact output root")
    if not path.is_file():
        return dict(empty,status="missing_image")
    if digest(path) != render["image_sha256"]:
        raise ValueError("The original rendered image bytes differ")
    try:
        return dict(judge(path,case),status="scored")
    except (OSError,ValueError):
        return dict(empty,status="invalid_image")


def summarize(pairs, metric):
    grouped = defaultdict(list)
    for pair in pairs:
        grouped[pair["group"]].append(int(pair["candidate"][metric])-int(pair["base"][metric]))
    estimates = [(sum(members),len(members)) for _,members in sorted(grouped.items())]
    generator = Random(271204)
    ci = []
    for _ in range(2000):
        sample = generator.choices(estimates,k=len(estimates))
        ci.append(sum(score for score,_ in sample)/sum(count for _,count in sample))
    ci.sort()
    return {"candidate_minus_base":sum(score for score,_ in estimates)/len(pairs),
            "group_bootstrap_95":[ci[50],ci[1949]]}


def compare(*, prompts, prompt_sha, noise, noise_sha, gold, gold_sha, shard_root, receipt_pins,
            base_sha, adapter_sha, cases, families):
    if not SHA.fullmatch(base_sha) or not SHA.fullmatch(adapter_sha):
        raise ValueError("Expected immutable foundation and DP adapter identities")
    plan, frozen = prompts_and_noise(prompts,prompt_sha,noise,noise_sha,cases)
    prompt_rows = {row["id"]:row for row in plan}
    noise_rows = {row["id"]:row for row in frozen}
    shard_root = shard_root.resolve(strict=True)
    observed = {key:{} for key in ARMS}
    count = len(receipt_pins)
    if not 1 <= count <= cases:
        raise ValueError("Provide all independent shard receipt fingerprints in index order")
    for index, pin in enumerate(receipt_pins):
        root = shard_root/f"shard-{index:03d}"
        receipt_path = root/"receipt.json"
        if digest(receipt_path) != pin:
            raise ValueError("Original native render receipt differs")
        receipt = json.loads(receipt_path.read_bytes())
        roster = [p["id"] for p in plan[index::count]]
        scope = {"schema":1,"checkpoint_sha256":adapter_sha,"foundation_sha256":base_sha,
                 "prompt_sha256":prompt_sha,"noise_sha256":noise_sha,"index":index,"shards":count,
                 "planned_ids":roster,"gold_read":False,"width":512,"height":512,"steps":8,"guidance":1.0}
        if any(receipt.get(key)!=value for key,value in scope.items()) or receipt["gold_read"] is not False:
            raise ValueError("The render receipt does not bind these exact prompts, latent or tuned weights")
        for arm in ARMS:
            render = validate_arm(root/f"{arm}.jsonl",receipt["rows_sha256"][arm],prompt_rows,noise_rows,set(roster))
            observed[arm].update({ident:(root,row) for ident,row in render.items()})
    answers = read_frozen(gold,gold_sha)
    key = {row["id"]:row for row in answers}
    groups = {row["group"] for row in answers}
    if (len(answers)!=cases or key.keys()!=prompt_rows.keys()
            or len(groups)!=families or {row["split"] for row in answers}!={"test"}):
        raise ValueError("The original held-out geometry roster differs")
    outcomes = []
    for row in plan:
        ident = row["id"]
        expected = key[ident]
        verdict = {"id":ident,"group":expected["group"]}
        for arm in ARMS:
            root, render = observed[arm].get(ident,(shard_root,None))
            verdict[arm] = classify(root,expected,render)
        outcomes.append(verdict)
    metrics = ("count_exact","color_and_position_exact")
    stats = {}
    for arm in ARMS:
        stats[arm] = {metric:sum(row[arm][metric] for row in outcomes)/cases for metric in metrics}
        stats[arm]["statuses"] = dict(Counter(row[arm]["status"] for row in outcomes))
    return {"schema":1,"planned":cases,"groups":len(groups),"stats":stats,
            "paired":{metric:summarize(outcomes,metric) for metric in metrics},"outputs":outcomes,
            "evidence":{"prompt":prompt_sha,"noise":noise_sha,"gold":gold_sha,"receipts":receipt_pins,
                        "foundation":base_sha,"checkpoint":adapter_sha},
            "scope":"Frozen palette-component count and half-frame position; no fine-grained silhouette metric."}


def main():
    p = ArgumentParser(description=__doc__)
    for arg in ("prompts","noise","gold","shard_root","output"):
        p.add_argument(arg,type=Path)
    for arg in ("prompt-sha","noise-sha","gold-sha","base-sha","adapter-sha"):
        p.add_argument("--"+arg,required=True)
    p.add_argument("--receipt-pins",nargs="+",required=True)
    p.add_argument("--cases",type=int,default=512)
    p.add_argument("--families",type=int,default=32)
    options = vars(p.parse_args())
    path = options.pop("output")
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    from training_pipeline_contracts import need_shared_storage
    need_shared_storage(path.parent.resolve(strict=True))
    report = compare(**options)
    with path.open("x",encoding="utf-8",newline="\n") as stream:
        json.dump(report,stream,sort_keys=True)
        stream.write("\n")
    print(json.dumps({k:v for k,v in report.items() if k!="outputs"},sort_keys=True))


if __name__ == "__main__":
    main()
