"""Check the DeepSeekMath outcome-GRPO objective against the frozen invoice rewards."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from math import exp, expm1, isclose, log
from pathlib import Path
from statistics import mean, pstdev

from build_qwen_m02_synthetic_invoices import FIELDS, amount, cents, score_completion


def advantages(rewards):
    average = mean(rewards)
    spread = pstdev(rewards)
    return [(reward - average) / spread if spread else 0.0 for reward in rewards]


def token_loss(current, old, reference, advantage, clip=0.2, beta=0.04):
    ratio = exp(current - old)
    bounded = min(1 + clip, max(1 - clip, ratio))
    ref_delta = reference - current
    return -min(ratio * advantage, bounded * advantage) + beta * (expm1(ref_delta) - ref_delta)


def token_derivative(current, old, reference, advantage, clip=0.2, beta=0.04):
    ratio = exp(current - old)
    clipped = (advantage > 0 and ratio > 1 + clip) or (advantage < 0 and ratio < 1 - clip)
    return (0.0 if clipped else -ratio * advantage) + beta * (1 - exp(reference - current))


def objective(completions, rewards):
    return mean(mean(token_loss(*token, adv) for token in tokens)
                for tokens, adv in zip(completions, advantages(rewards), strict=True))


def check(path):
    raw = path.read_bytes()
    checked = 0
    worst = 0.0
    max_equal_policy_loss = 0.0
    seen = set()
    for line in raw.splitlines():
        row = json.loads(line)
        assert row["id"] not in seen and set(row["expected"]) == set(FIELDS)
        seen.add(row["id"])
        correct = row["expected"]
        bad_total = dict(correct, total=amount(cents(correct["total"]) + 1))
        bad_currency = dict(correct, currency="EUR" if correct["currency"] != "EUR" else "USD")
        candidates = [json.dumps(c) for c in (correct, bad_currency, bad_total)] + ["{}"]
        rewards = [score_completion(value, correct)["reward"] for value in candidates]
        assert rewards[0] == 1 and rewards[0] > rewards[1] > rewards[2] > rewards[3] == 0
        adv = advantages(rewards)
        assert abs(sum(adv)) < 1e-12 and isclose(mean(v*v for v in adv), 1.0, abs_tol=1e-12)
        max_equal_policy_loss = max(max_equal_policy_loss,
                                    abs(objective([[(-2, -2, -2)] * n for n in (1, 2, 3, 4)], rewards)))
        for value in adv:
            for ratio in (0.65, 0.92, 1.08, 1.4):
                old, ref = -2.0, -2.3
                current = old + log(ratio)
                h = 1e-6
                numerical = (token_loss(current + h, old, ref, value)
                             - token_loss(current - h, old, ref, value)) / (2*h)
                worst = max(worst, abs(numerical - token_derivative(current, old, ref, value)))
                checked += 1
    assert len(seen) == 36 and checked == 576 and worst < 1e-8 and max_equal_policy_loss < 1e-12
    assert advantages([0.5] * 4) == [0.0] * 4
    return dict(dataset_SHA256=sha256(raw).hexdigest(), prompts=len(seen), controlled_completion_groups=len(seen),
                controlled_completion_count=4 * len(seen), gradient_checks=checked,
                max_absolute_gradient_error=worst, max_equal_policy_loss=max_equal_policy_loss,
                standard_deviation="population", zero_variance="zero advantages",
                actual_model_rollouts=0, actual_optimizer_updates=0)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("targets", type=Path)
    args = parser.parse_args()
    print(json.dumps(check(args.targets), sort_keys=True, allow_nan=False))
