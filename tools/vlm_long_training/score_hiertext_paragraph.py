"""Score paired HierText paragraph decisions while retaining the full holdout denominator."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from math import dist, exp, hypot, isfinite
from pathlib import Path
from random import Random
import re


ARMS = ('base', 'adapter')


def verify(path, expected):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError(f'Input bytes differ from the frozen experiment: {path.name}')
    return raw


def read_rows(raw):
    values = {}
    for line in raw.splitlines():
        row = json.loads(line)
        key = row['id']
        if key in values:
            raise ValueError('Duplicate question identity in prediction or source data')
        values[key] = row
    return values


def geometry(row):
    def center(box):
        x0, y0, x1, y1 = box
        return (x0 + x1) / 2, (y0 + y1) / 2

    def gap(a, b):
        return hypot(max(0, max(a[0], b[0]) - min(a[2], b[2])),
                     max(0, max(a[1], b[1]) - min(a[3], b[3])))

    anchor = row['anchor_xyxy']
    options = row['options_xyxy']
    center_distances = [dist(center(anchor), center(option)) for option in options]
    gaps = [gap(anchor, option) for option in options]
    return {'nearest_center': 'AB'[center_distances.index(min(center_distances))],
            'nearest_edge': 'AB'[gaps.index(min(gaps))]}


def input_pin(value):
    return isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value) is not None


def prediction(row):
    if row is None:
        return None, 'missing'
    if row['status'] == 'failed':
        return None, 'failed'
    if row['status'] != 'ok' or not input_pin(row['input_sha256']):
        raise ValueError('A valid paired prediction requires a checked native input identity')
    scores = row['option_logp']
    if len(scores) != 2 or any(type(x) not in (int, float) or not isfinite(x) or x > 1e-7 for x in scores):
        raise ValueError('Expected two finite conditional log probabilities')
    if abs(sum(exp(x) for x in scores) - 1.0) > 1e-5:
        raise ValueError('Two-way conditional probabilities do not sum to one')
    if scores[0] == scores[1]:
        return None, 'tie'
    return 'AB'[scores.index(max(scores))], 'ok'


def measure(prompts, attribution, gold, outputs, groups, reps, seed):
    if prompts.keys() != attribution.keys() or prompts.keys() != gold.keys():
        raise ValueError('The prompt, author groups and gold must cover the exact same questions')
    if any(set(rows) - prompts.keys() for rows in outputs.values()):
        raise ValueError('Predictions cannot contain additional questions')
    by_group, options, status = {}, Counter(), {name: Counter() for name in outputs}
    for key, row in prompts.items():
        gold_idx = gold[key]['same_paragraph_index']
        if type(gold_idx) is not int or gold_idx not in (0, 1) or 'same_paragraph_index' in row:
            raise ValueError('Gold or answer-free prompt has an unexpected schema')
        group = attribution[key]['group']
        if not group:
            raise ValueError('All holdout questions require an author group')
        counts = by_group.setdefault(group, Counter())
        counts['examples'] += 1
        label = 'AB'[gold_idx]
        options[label] += 1
        left, right = [outputs[arm].get(key) for arm in ARMS]
        for arm, item in zip(ARMS, (left, right), strict=True):
            answer, outcome = prediction(item)
            counts[arm] += int(answer == label)
            status[arm][outcome] += 1
        if left and right and left['status'] == right['status'] == 'ok' and left['input_sha256'] != right['input_sha256']:
            raise ValueError('Paired native input tensors differ')
        for arm, answer in geometry(row).items():
            counts[arm] += int(answer == label)

    if len(by_group) != groups or set(options) != {'A', 'B'} or reps <= 0:
        raise ValueError('Photographer groups, both option labels or bootstrap budget differs')
    keys = sorted(by_group)
    aggregate = sum(by_group.values(), Counter())
    n = aggregate.pop('examples')
    ratios = {name: aggregate[name] / n for name in ('base', 'adapter', 'nearest_center', 'nearest_edge')}
    difference = ratios['adapter'] - ratios['base']
    fractions = {name: 1.0 - status[name]['ok'] / n for name in ARMS}
    rng = Random(seed)
    bootstrap = []
    for _ in range(reps):
        sample = sum((by_group[key] for key in rng.choices(keys, k=groups)), Counter())
        bootstrap.append((sample['adapter'] - sample['base']) / sample['examples'])
    bootstrap.sort()
    bounds = [bootstrap[int((len(bootstrap) - 1) * p)] for p in (.025, .975)]
    passed = (difference >= .05 and ratios['adapter'] > max(ratios['nearest_center'], ratios['nearest_edge'])
              and fractions['adapter'] <= .05)
    return dict(rows=n, author_groups=groups, accuracy=ratios, adapter_vs_base=difference,
                adapter_vs_base_bootstrap95=bounds, failed_or_missing_fraction=fractions, coverage=status,
                option_counts=options, passes_research_screen=passed)


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ('project', 'claim', 'predictions', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    claim = json.loads(args.claim.read_bytes())
    prediction_spec = json.loads(args.predictions.read_bytes())
    held = claim['untouched_test']
    if (prediction_spec['prompt_sha256'] != held['prompt_sha256'] or prediction_spec['gold_opened'] is not False
            or prediction_spec['adapter_updates'] != claim['proposed_full']['updates']
            or prediction_spec['adapter_run'] != claim['proposed_full']['output']
            or not input_pin(prediction_spec['adapter_model_sha256'])
            or not input_pin(prediction_spec['base_model_sha256'])):
        raise ValueError('Prediction run did not bind the exact holdout and complete trained checkpoint')
    release = args.project / claim['release']
    prompts = read_rows(verify(release / 'test.jsonl', held['prompt_sha256']))
    raw = verify(release / 'assets.private.jsonl', claim['assets_sha256'])
    groups = {key: row for key, row in read_rows(raw).items() if row['split'] == 'test'}
    gold = read_rows(verify(release / 'gold.private.jsonl', held['gold_sha256']))
    if len(prompts) != held['rows'] or set(prediction_spec['arms']) != set(ARMS):
        raise ValueError('Evaluation denominator or paired arm identity differs')
    outputs = {name: read_rows(verify(args.project / item['path'], item['sha256']))
               for name, item in prediction_spec['arms'].items()}
    result = measure(prompts, groups, gold, outputs, held['groups'], reps=2000, seed=20261204)
    result['predictions_sha256'] = sha256(args.predictions.read_bytes()).hexdigest()
    result['adapter_model_sha256'] = prediction_spec['adapter_model_sha256']
    result['base_model_sha256'] = prediction_spec['base_model_sha256']
    with args.output.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(result, stream, sort_keys=True, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    main()
