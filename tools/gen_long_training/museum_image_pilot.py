"""Qualify a catalog VQA release and measure its frozen MiniCPM base baseline."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import unicodedata


def pin(path, expected):
    digest = sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1 << 20),b''):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError(f'Frozen bytes changed: {path.name}')
    return path


def rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def write(path, value):
    with path.open('x', encoding='utf-8') as f:
        json.dump(value, f, allow_nan=False)


def verify(project, claim):
    release = project/claim['release']
    pin(release/'receipt.json',claim['receipt_sha256'])
    evidence = rows(pin(release/'catalog-evidence.jsonl',claim['catalog_sha256']))
    inventory, contents = {}, set()
    for item in evidence:
        image = (release/Path(item['image'])).resolve(strict=True)
        digest = item['asset_sha256']
        if not image.is_relative_to(project) or image in inventory or digest in contents:
            raise ValueError('Invalid or duplicated catalog image')
        pin(image,digest)
        inventory[image] = item
        contents.add(digest)
    observed = {}
    for split, entry in claim['splits'].items():
        cases = rows(pin(release/f'{split}.jsonl',entry['sha256']))
        ids, grouped = set(), Counter()
        expected_roles = ['user'] if split == 'test' else ['user','assistant']
        for item in cases:
            ident, messages = item['id'], item['messages']
            image, = map(Path,item['images'])
            metadata = inventory[(release/image).resolve(strict=True)]
            source_split = 'test' if metadata['split'] == 'blind' else metadata['split']
            if (ident in ids or [m['role'] for m in messages] != expected_roles
                    or source_split != split):
                raise ValueError('Dataset record is duplicated or crosses an official split')
            ids.add(ident)
            grouped[metadata['group_id']] += 1
        if len(cases) != entry['rows'] or len(grouped) != entry['groups'] or set(grouped.values()) != {2}:
            raise ValueError('Catalog pair count differs')
        observed[split] = dict(rows=len(cases),groups=len(grouped))
    if len(inventory) != sum(x['groups'] for x in observed.values()):
        raise ValueError('Catalog metadata includes unmatched image groups')
    return observed


def predict(project, claim, output):
    import torch
    from swift.infer_engine import InferRequest
    from minicpm_eval import inference_engine, short_answer

    step = os.environ['SLURM_STEP_ID']
    if not step.isdecimal() or os.environ['SLURM_JOB_ID'] != claim['parent'] or torch.cuda.device_count() != 1:
        raise ValueError('Expected exactly one assigned MiniCPM DCU')
    data = project/claim['release']/'test.jsonl'
    items = rows(pin(data,claim['splits']['test']['sha256']))
    engine, options = inference_engine(project/claim['model'],128)
    with (output/'base.jsonl').open('x',encoding='utf-8') as stream:
        for item in items:
            result = dict(id=item['id'])
            try:
                images = [str((data.parent/Path(name)).resolve(strict=True)) for name in item['images']]
                with torch.inference_mode():
                    response, = engine.infer([InferRequest(messages=item['messages'],images=images)],options,use_tqdm=False)
                if isinstance(response,BaseException):
                    raise response
                choice, = response.choices
                if choice.finish_reason == 'length' or not isinstance(choice.message.content,str):
                    raise ValueError('Missing or capped answer')
                result.update(answer=short_answer(choice.message.content),status='scored')
            except (ValueError, RuntimeError, TypeError, OSError, AttributeError) as error:
                result.update(status='failed',reason=type(error).__name__)
            print(json.dumps(result,ensure_ascii=False,allow_nan=False),file=stream,flush=True)
    write(output/'prediction-receipt.json',dict(slurm=claim['parent']+'.'+step,planned=len(items),optimizer_updates=0))


def normalized(value):
    return ' '.join(unicodedata.normalize('NFKC',value).casefold().strip().rstrip('.').split())


def score(project, claim, output):
    directory = project/claim['release']
    answers = rows(pin(directory/'gold.private.jsonl',claim['gold_sha256']))
    values = rows(output/'base.jsonl')
    gold, predictions = ({row['id']:row for row in group} for group in (answers,values))
    if len(answers) != len(values) or len(gold) != claim['splits']['test']['rows'] or gold.keys()!=predictions.keys():
        raise ValueError('Scoring permutation is missing or contains extra question IDs')
    by_task, audit = {}, []
    for key, answer in gold.items():
        observed = predictions[key]
        result = by_task.setdefault(answer['task'],Counter())
        result['planned'] += 1
        failed = observed['status'] != 'scored'
        correct = not failed and normalized(observed['answer']) == normalized(answer['answer'])
        result['failed'] += failed
        result['exact'] += correct
        audit.append(dict(id=key,task=answer['task'],failed=failed,correct=correct))
    write(output/'per-question-scores.json',audit)
    receipt = json.loads((output/'prediction-receipt.json').read_bytes())
    write(output/'scored.json',dict(receipt,by_task=by_task,exact=sum(row['correct'] for row in audit),
                                   failed=sum(row['failed'] for row in audit),metric='normalized exact match'))


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('verify','predict','score'))
    for arg in ('project','claim','output'):
        p.add_argument(arg,type=Path)
    a=p.parse_args()
    c=json.loads(a.claim.read_bytes())
    if a.action=='verify':
        print(json.dumps(verify(a.project,c),allow_nan=False))
    elif a.action=='predict':
        predict(a.project,c,a.output)
    else:
        score(a.project,c,a.output)


if __name__=='__main__':
    main()
