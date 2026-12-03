"""Materialize the frozen EuroSAT RGB supervised splits for the native Qwen worker."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory


SCHEMA = 'qwen-eurosat-rgb-native-v1'


def digest(path):
    sha = sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            sha.update(block)
    return sha.hexdigest()


def require_pinned(path, expected):
    if digest(path) != expected:
        raise ValueError(f'Frozen file identity differs: {path.name}')
    return path


def write(path, data):
    with path.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(data, stream, ensure_ascii=False, sort_keys=True, allow_nan=False)
        stream.write('\n')


def prepare(project, claim, output):
    release = (project / claim['release']).resolve(strict=True)
    if not release.is_relative_to(project) or output != project / claim['data_output'] or output.exists():
        raise ValueError('Prepare exactly the fresh shared data directory from the claim')
    require_pinned(release / 'receipt.json', claim['release_sha256'])
    ids, names, media_digests = set(), set(), set()
    jsonl_pins, counts, supports = {}, {}, {}
    with TemporaryDirectory(prefix='.qwen-eurosat-rgb-', dir=output.parent) as tmp:
        stage = Path(tmp) / 'pending'
        images = stage / 'data/images'
        images.mkdir(parents=True)
        for split in ('train', 'dev'):
            spec = claim['splits'][split]
            source = require_pinned(release / f'{split}.jsonl', spec['sha256'])
            staged = stage / 'data' / f'{split}.jsonl'
            support = Counter()
            with source.open(encoding='utf-8') as src, staged.open('x', encoding='utf-8', newline='\n') as sink:
                for line in src:
                    row = json.loads(line)
                    image, = row['images']
                    media = (project / image).resolve(strict=True)
                    messages = row['messages']
                    if (row['id'] in ids or not row['id'] or not media.is_relative_to(project) or media.suffix.lower() != '.jpg'
                            or [item['role'] for item in messages] != ['user', 'assistant']
                            or not messages[0]['content'].startswith('<image>')
                            or messages[1]['content'] not in claim['labels']):
                        raise ValueError('Invalid native image or supervised example')
                    ids.add(row['id'])
                    raw = media.read_bytes()
                    pin = sha256(raw).hexdigest()
                    filename = pin[:16]+'.jpg'
                    if pin in media_digests or filename in names or not raw.startswith(b'\xff\xd8\xff'):
                        raise ValueError('Repeated media, filename collision or invalid JPEG')
                    media_digests.add(pin)
                    names.add(filename)
                    os.link(media, images / filename)
                    sink.write(json.dumps(dict(images=[str(output/'data/images'/filename)], messages=messages),
                                          ensure_ascii=False, separators=(',', ':'))+'\n')
                    support[messages[1]['content']] += 1
            if sum(support.values()) != spec['rows'] or support.keys() != set(claim['labels']):
                raise ValueError('Image or class denominator differs from the proposed training scope')
            counts[split] = sum(support.values())
            supports[split] = dict(support)
            jsonl_pins[split] = digest(staged)
        manifest = stage / 'data/data.json'
        write(manifest, dict(schema=1, contract=SCHEMA, source_release=claim['release'],
             release_sha256=claim['release_sha256'], rows=counts, class_counts=supports,
             jsonl_sha256=jsonl_pins, unique_images=len(names), blind_inputs_materialized=0,
             media_mode='shared NFS hardlinks, original JPEG bytes', scope='internal_research'))
        manifest_pin = digest(manifest)
        write(stage / 'dataset-contract.json', dict(data_manifest_sha256=manifest_pin,
              data_manifest_contract=SCHEMA, display=claim['display']))
        stage.rename(output)
    result = dict(rows=counts, unique_images=len(names), data_manifest_sha256=manifest_pin,
                  dataset_contract_sha256=digest(output/'dataset-contract.json'), blind_inputs_materialized=0,
                  release_sha256=claim['release_sha256'])
    write(output/'prepare-receipt.json', result)
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ('project', 'claim'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--claim-sha256', required=True)
    args = parser.parse_args()
    project = args.project.resolve(strict=True)
    claim = json.loads(require_pinned(args.claim, args.claim_sha256).read_bytes())
    output = project / claim['data_output']
    print(json.dumps(prepare(project, claim, output), sort_keys=True), flush=True)


if __name__ == '__main__':
    main()
