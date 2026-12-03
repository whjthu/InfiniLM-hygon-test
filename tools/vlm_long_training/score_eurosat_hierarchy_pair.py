"""Seal matched EuroSAT image prompts and compare two closed-label prediction streams."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
import json
from math import exp, isfinite
from pathlib import Path
from random import Random
import re


LETTERS = 'ABCDEFGHIJ'
ARMS = ('flat', 'hierarchy')


def load(path, pin):
    data = path.read_bytes()
    if sha256(data).hexdigest() != pin:
        raise ValueError(f'Frozen input changed: {path.name}')
    return data


def is_digest(value):
    return isinstance(value, str) and re.fullmatch(r'[0-9a-f]{64}', value) is not None


def rows(data, key):
    index = {}
    for line in data.splitlines():
        row = json.loads(line)
        ident = row[key]
        if ident in index:
            raise ValueError('Input contains a repeated evaluation identity')
        index[ident] = row
    return index


def write(path, value):
    with path.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, ensure_ascii=False, sort_keys=True, allow_nan=False)
        stream.write('\n')


def seal(project, plan, output):
    release = project / plan['release']
    receipt = json.loads(load(release / 'receipt.json', plan['release_sha256']))
    expected_outputs = receipt['outputs']
    if any(expected_outputs[name]['sha256'] != pin for name, pin in plan['frozen_files'].items()):
        raise ValueError('The release receipt differs from the registered holdout')
    test = rows(load(release / 'test.jsonl', plan['frozen_files']['test.jsonl']), 'id')
    assets = rows(load(release / 'assets.private.jsonl', expected_outputs['assets.private.jsonl']['sha256']), 'id')
    media = {ident: (row['block'], row['rgb_sha256']) for ident, row in assets.items() if row['split'] == 'test'}
    if media.keys() != test.keys() or len(test)!=plan['rows']:
        raise ValueError('Exact geographically isolated holdout identity differs')
    if len({json.dumps(block,sort_keys=True) for block, _ in media.values()}) != plan['groups']:
        raise ValueError('The sealed geographic block denominator differs')
    prompts, blocks = [], {}
    for ident, user in test.items():
        block, image_sha = media[ident]
        image, = user['images']
        original, = user['messages']
        path = (project / image).resolve(strict=True)
        if original['role']!='user' or not path.is_relative_to(project) or not original['content'].startswith('<image>\n'):
            raise ValueError('Unexpected official answer-free evaluation context')
        load(path, image_sha)
        options = sorted(plan['taxonomy'], key=lambda label: sha256((ident+'\0'+label).encode()).digest())
        message = 'Identify the main land-cover class in this satellite patch. Answer with one option letter.\n'
        message += '\n'.join(f'{k}. {v}' for k, v in zip(LETTERS, options, strict=True))
        prompts.append(dict(id=ident, image=path.relative_to(project).as_posix(), image_sha256=image_sha,
                            prompt=message, options=options))
        blocks[ident] = json.dumps(block, sort_keys=True)
    output.mkdir(mode=0o700)
    write(output/'prompts.json',dict(schema='eurosat.closed10/v1',prompts=prompts))
    write(output/'blocks.private.json',blocks)
    (output/'blocks.private.json').chmod(0o600)
    write(output/'receipt.json',dict(rows=len(prompts),groups=plan['groups'],release_sha256=plan['release_sha256'],
          prompts_sha256=sha256((output/'prompts.json').read_bytes()).hexdigest(),
          blocks_sha256=sha256((output/'blocks.private.json').read_bytes()).hexdigest(),
          gold_sha256=receipt['outputs']['gold.private.jsonl']['sha256'],gold_opened=False))


def choice(item, row):
    if item is None:
        return None, 'missing'
    if item['status'] == 'failed':
        return None, 'failed'
    if item['status'] != 'ok':
        raise ValueError('Unknown paired prediction state')
    values = item['conditional_logp']
    if (len(values)!=len(LETTERS) or not all(type(x) in (int,float) and isfinite(x) and x<=1e-6 for x in values)
            or abs(sum(exp(x) for x in values)-1)>1e-5 or values.count(max(values))!=1):
        raise ValueError('Invalid or tied closed-label likelihoods')
    return row['options'][values.index(max(values))], 'ok'


def metrics(examples, taxonomy):
    support, predicted, correct, options = Counter(), Counter(), Counter(), Counter()
    coarse_ok, total = 0, 0
    for label, choice_label, state in examples:
        total += 1
        support[label] += 1
        options[state] += 1
        if choice_label is not None:
            predicted[choice_label] += 1
            correct[label] += choice_label == label
            coarse_ok += taxonomy[label] == taxonomy[choice_label]
    per_class = {key:dict(n=support[key], recall=correct[key]/support[key] if support[key] else None,
                          f1=2*correct[key]/(support[key]+predicted[key]) if support[key]+predicted[key] else 0.0)
                 for key in taxonomy}
    return dict(accuracy=sum(correct.values())/total, coarse_accuracy=coarse_ok/total,
                macro_f1=sum(row['f1'] for row in per_class.values())/len(taxonomy), by_class=per_class,
                disposition=dict(options))


def compare(prompts, groups, gold, predictions, plan):
    if prompts.keys()!=groups.keys() or prompts.keys()!=gold.keys() or len(prompts)!=plan['rows']:
        raise ValueError('Prediction plan, truth and blocks do not bind to the same cases')
    if any(set(arm)-prompts.keys() for arm in predictions.values()):
        raise ValueError('Prediction outside the preregistered set')
    taxonomy = plan['taxonomy']
    if {row['label'] for row in gold.values()} != set(taxonomy):
        raise ValueError('The full holdout must cover each registered land-cover class')
    pairs = defaultdict(list)
    for ident, row in prompts.items():
        left, right = (predictions[arm].get(ident) for arm in ARMS)
        if any(not is_digest(item.get('input_sha256')) for item in (left, right) if item and item['status'] == 'ok'):
            raise ValueError('A successful prediction must identify its native multimodal tensors')
        if left and right and left['status'] == right['status'] == 'ok' and left['input_sha256'] != right['input_sha256']:
            raise ValueError('Paired native tensors differ')
        label = gold[ident]['label']
        pairs[groups[ident]].append(tuple((label, *choice(item,row)) for item in (left,right)))
    block_ids=sorted(pairs)
    if len(block_ids)!=plan['groups']:
        raise ValueError('All geographic clusters must enter scoring')

    def matched(blocks):
        sample=[item for g in blocks for item in pairs[g]]
        return [metrics((row[i] for row in sample),taxonomy) for i in range(len(ARMS))]

    results=matched(block_ids)
    def delta(result):
        return {metric:result[1][metric]-result[0][metric] for metric in ('accuracy','macro_f1','coarse_accuracy')}

    changes=delta(results)
    rng=Random(plan['seed'])
    replicates=defaultdict(list)
    for _ in range(plan['bootstrap_repetitions']):
        for key, value in delta(matched(rng.choices(block_ids,k=len(block_ids)))).items():
            replicates[key].append(value)
    bounds={}
    for key, values in replicates.items():
        values.sort()
        bounds[key]=[values[int((len(values)-1)*rate)] for rate in (.025,.975)]
    drop = any(results[0]['by_class'][label]['recall']-results[1]['by_class'][label]['recall']>plan['max_recall_drop']
               for label in taxonomy)
    qualified=changes['macro_f1']>=plan['required_macro_f1_gain'] and changes['coarse_accuracy']>=0 and not drop
    return dict(rows=len(prompts),groups=len(block_ids),**dict(zip(ARMS,results,strict=True)),
                absolute_difference=changes,block_bootstrap_95=bounds,recall_drop_exceeds_limit=drop,
                passed_screen=qualified)


def validate_prediction_manifest(data, plan, seal_info):
    if (data['prompts_sha256'] != seal_info['prompts_sha256'] or data['gold_read'] is not False
            or set(data['arms']) != set(ARMS) or data['training_recipe'] != plan['training_recipe']
            or not is_digest(data['base_model_sha256'])):
        raise ValueError('Prediction, holdout or paired training identity differs from the registered plan')
    checkpoints = set()
    for arm in ARMS:
        item = data['arms'][arm]
        pin = item['adapter_sha256']
        if (item['training_run'] != plan['training_runs'][arm]
                or item['actual_updates'] != plan['training_recipe']['optimizer_updates']
                or not is_digest(pin) or not is_digest(item['sha256'])):
            raise ValueError('Exact completed training output or adapter pin is missing')
        checkpoints.add(pin)
    if len(checkpoints) != len(ARMS):
        raise ValueError('Expected separately trained checkpoints for the two methods')


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('seal','score'))
    for key in ('project','plan','output'):
        parser.add_argument(key,type=Path)
    parser.add_argument('--predictions',type=Path)
    args=parser.parse_args()
    project=args.project.resolve(strict=True)
    plan=json.loads(args.plan.read_bytes())
    if args.action=='seal':
        return seal(project,plan,args.output)
    if args.predictions is None:
        parser.error('Paired prediction manifest is required')
    seal_info=json.loads((args.output/'receipt.json').read_bytes())
    data=json.loads(args.predictions.read_bytes())
    validate_prediction_manifest(data, plan, seal_info)
    raw=load(args.output/'prompts.json',seal_info['prompts_sha256'])
    prompts={row['id']:row for row in json.loads(raw)['prompts']}
    arms={}
    for name, ref in data['arms'].items():
        arms[name] = rows(load(project / ref['path'], ref['sha256']), 'id')
        if any(item['adapter_sha256'] != ref['adapter_sha256'] for item in arms[name].values()):
            raise ValueError('Prediction rows do not identify the declared adapter')
    groups=json.loads(load(args.output/'blocks.private.json',seal_info['blocks_sha256']))
    gold=rows(load(project/plan['release']/'gold.private.jsonl',seal_info['gold_sha256']),'id')
    result = compare(prompts, groups, gold, arms, plan)
    result['identities'] = {name: {k: ref[k] for k in ('adapter_sha256', 'sha256', 'training_run')}
                            for name, ref in data['arms'].items()}
    result['base_model_sha256'] = data['base_model_sha256']
    write(args.output/'paired-score.json', result)


if __name__=='__main__':
    main()
