"""Create a deterministic image-balanced training view with unchanged dev and test bytes."""

from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import random
import shutil


def prepare(source, destination, expected, seed):
    receipt_path = source/'dataset/receipt.json'
    original = receipt_path.read_bytes()
    if sha256(original).hexdigest() != expected:
        raise ValueError('Original split receipt changed')
    receipt = json.loads(original)
    splits, sets, original_paths = {}, {}, {}
    for key in ('train', 'dev', 'test'):
        path = (source/receipt['outputs'][key]).resolve(strict=True)
        if not path.is_relative_to(source):
            raise ValueError('Manifest escaped its run')
        raw = path.read_bytes()
        if sha256(raw).hexdigest() != receipt['output_sha256'][key]:
            raise ValueError('Existing split bytes no longer fit the reference receipt')
        items = raw.splitlines(keepends=True)
        grouped = defaultdict(list)
        for item in items:
            row = json.loads(item)
            name, = row['images']
            grouped[Path(name).name].append(item)
        if len(items) != receipt['rows'][key] or len(grouped) != receipt['groups'][key]:
            raise ValueError(f'{key}: row or image-group denominator differs')
        splits[key] = grouped
        sets[key] = set(grouped)
        original_paths[key] = path
    if sets['train'] & sets['dev'] or sets['train'] & sets['test'] or sets['dev'] & sets['test']:
        raise ValueError('Original image-group splits are not isolated')
    count = receipt['rows']['train']
    rng = random.Random(seed)
    image_order = sorted(splits['train'])
    rng.shuffle(image_order)
    base, extra = divmod(count, len(image_order))
    picked = []
    for index, image in enumerate(image_order):
        questions = splits['train'][image].copy()
        rng.shuffle(questions)
        for i in range(base + (index < extra)):
            picked.append(questions[i % len(questions)])
    rng.shuffle(picked)
    train = b''.join(picked)
    new_digests = dict(receipt['output_sha256'], train=sha256(train).hexdigest())
    if len(picked) != count or new_digests['train'] == receipt['output_sha256']['train']:
        raise ValueError('Reweighting did not preserve dose or change exposure')
    destination.mkdir(mode=0o700)
    (destination/'dataset').mkdir()
    with (destination/receipt['outputs']['train']).open('xb') as f:
        f.write(train)
    for key in ('dev','test'):
        shutil.copyfile(original_paths[key], destination/receipt['outputs'][key])
    audit = dict(original_receipt_sha256=expected, input_media_overlap_across_splits=0, seed=seed,
                 train_rows=count, train_images=len(image_order), original_min_questions=min(map(len,splits['train'].values())),
                 original_max_questions=max(map(len,splits['train'].values())), new_min_questions=base,
                 new_max_questions=base+bool(extra), distinct_selected_rows=len(set(picked)), evaluation_answers_used=False)
    receipt.update(output_sha256=new_digests, manifest_sha256=sha256(json.dumps(new_digests,sort_keys=True).encode()).hexdigest(),
                   dataset_name=receipt['dataset_name']+' · 图像等权采样', exposure_audit=audit)
    with (destination/'dataset/receipt.json').open('x',encoding='utf-8') as f:
        json.dump(receipt,f,allow_nan=False,sort_keys=True,ensure_ascii=False)
    print(json.dumps(dict(receipt_sha256=sha256((destination/'dataset/receipt.json').read_bytes()).hexdigest(),
                          output_sha256=new_digests, **audit),allow_nan=False,ensure_ascii=False))


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('destination',type=Path)
    p.add_argument('--receipt-sha256',required=True)
    p.add_argument('--seed',required=True,type=int)
    a=p.parse_args()
    prepare(a.source.resolve(strict=True),a.destination.resolve(),a.receipt_sha256,a.seed)


if __name__=='__main__':
    main()
