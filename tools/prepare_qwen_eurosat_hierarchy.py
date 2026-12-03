"""Add coarse land-cover supervision while retaining the frozen fine-label image order."""

from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from prepare_qwen_eurosat_rgb import digest, require_pinned, write


SCHEMA = 'qwen-eurosat-rgb-fine-and-coarse-v1'


def prepare(project, claim):
    base = project / claim['base_data']
    native = base / 'data'
    facts = json.loads(require_pinned(native / 'data.json', claim['base_data_sha256']).read_bytes())
    output = project / claim['data_output']
    if output.exists() or not output.parent.resolve(strict=True).is_relative_to(project):
        raise ValueError('Expected a fresh shared data directory')
    images = (native / 'images').resolve(strict=True)
    taxonomy = claim['taxonomy']
    if not images.is_relative_to(project) or len(taxonomy) != 10 or len(set(taxonomy.values())) != 4:
        raise ValueError('Expected the frozen image root and 10-to-4 class taxonomy')
    hashes, support = {}, {}
    with TemporaryDirectory(prefix='.qwen-eurosat-hierarchy-', dir=output.parent) as temp:
        stage = Path(temp) / 'pending'
        data = stage / 'data'
        data.mkdir(parents=True)
        (data / 'images').symlink_to(images, target_is_directory=True)
        for split in ('train', 'dev'):
            original = require_pinned(native / f'{split}.jsonl', facts['jsonl_sha256'][split])
            rewritten = data / original.name
            counts = Counter()
            with original.open(encoding='utf-8') as src, rewritten.open('x', encoding='utf-8', newline='\n') as sink:
                for text in src:
                    row = json.loads(text)
                    name, = row['images']
                    if Path(name).parent != images or [item['role'] for item in row['messages']] != ['user','assistant']:
                        raise ValueError('The base image or supervised task contract changed')
                    user, answer = row['messages']
                    fine = answer['content']
                    coarse = taxonomy[fine]
                    counts[fine] += 1
                    user['content'] += '\nGive the fine land-cover class first, then its broad group on a second line. Broad groups: agriculture, natural vegetation, built environment, water.'
                    answer['content'] = f'{fine}\nGroup: {coarse}'
                    sink.write(json.dumps(row, ensure_ascii=False, separators=(',', ':')) + '\n')
            if dict(counts) != facts['class_counts'][split]:
                raise ValueError('The rewrite changed the base supervision denominator')
            hashes[split] = digest(rewritten)
            support[split] = dict(counts)
        manifest = data / 'data.json'
        write(manifest, dict(facts, contract=SCHEMA, jsonl_sha256=hashes, class_counts=support,
                            taxonomy=taxonomy, base_data_sha256=claim['base_data_sha256'],
                            media_mode='same exact read-only shared images', blind_inputs_materialized=0))
        write(stage / 'dataset-contract.json', dict(data_manifest_sha256=digest(manifest),
              data_manifest_contract=SCHEMA, display=claim['display']))
        write(stage / 'prepare-receipt.json', dict(data_manifest_sha256=digest(manifest),
             dataset_contract_sha256=digest(stage / 'dataset-contract.json'), rows=facts['rows'],
             unchanged_image_order=True, blind_inputs_materialized=0, source_model_calls=0))
        stage.rename(output)
    return json.loads((output / 'prepare-receipt.json').read_bytes())


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('project', type=Path)
    parser.add_argument('claim', type=Path)
    parser.add_argument('--claim-sha256', required=True)
    args = parser.parse_args()
    claim = json.loads(require_pinned(args.claim, args.claim_sha256).read_bytes())
    result = prepare(args.project.resolve(strict=True), claim)
    print(json.dumps(result, sort_keys=True), flush=True)


if __name__ == '__main__':
    main()
