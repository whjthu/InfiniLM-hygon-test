"""Build Swift supervision for HierText's official paragraph membership pairs."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory


TASK = 'which_line_belongs_to_the_anchor_paragraph'
CONTRACT = 'hiertext-paragraph-swift-v1'
PHOTO_LICENSE = 'https://creativecommons.org/licenses/by/2.0/'
ANNOTATION_LICENSE = 'CC-BY-SA-4.0'


def freeze(path, digest):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError(f'Frozen input changed: {path.name}')
    return raw


def dump(path, row):
    with path.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(row, stream, ensure_ascii=False, sort_keys=True, allow_nan=False)
        stream.write('\n')


def file_sha(path):
    return sha256(path.read_bytes()).hexdigest()


def encode_box(box, width, height):
    if len(box) != 4 or any(type(value) is not int for value in box):
        raise ValueError('Expected the publisher integer bounding box')
    x0, y0, x1, y1 = box
    if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
        raise ValueError('Publisher line bounding box falls outside the actual photo')
    return f'[{x0},{y0},{x1},{y1}]'


def prompt(row, width, height):
    if row['task'] != TASK or len(row['options_xyxy']) != 2 or type(row['same_paragraph_index']) is not int:
        raise ValueError('Expected an official two-option paragraph question')
    label = row['same_paragraph_index']
    if label not in (0, 1):
        raise ValueError('Correct candidate index must be zero or one')
    anchor = encode_box(row['anchor_xyxy'], width, height)
    left, right = (encode_box(box, width, height) for box in row['options_xyxy'])
    if len({anchor, left, right}) != 3:
        raise ValueError('Anchor and options must describe three distinct lines')
    user = (
        f'<image>\nThe original image has width {width} and height {height}. '
        'Boxes are in pixels from the top left, as [left,top,right,bottom]. '
        f'The anchor text line is in box {anchor}. Which candidate text line belongs to the same paragraph?\n'
        f'A. {left}\nB. {right}\nAnswer with one letter.'
    )
    return [{'role': 'user', 'content': user}, {'role': 'assistant', 'content': 'AB'[label]}]


def photo(path, media_sha, target, known):
    from PIL import Image

    if path in known:
        prior_sha, width, height = known[path]
        if prior_sha != media_sha:
            raise ValueError('A repeated photo has conflicting media pins')
        return width, height
    raw = freeze(path, media_sha)
    if not raw.startswith(b'\xff\xd8\xff'):
        raise ValueError('Expected original publisher JPEG bytes')
    with Image.open(path) as image:
        width, height = image.size
        if image.format != 'JPEG' or min(width, height) <= 0 or max(width, height) > 1600:
            raise ValueError('Unexpected HierText image dimensions or format')
        image.verify()
    os.link(path, target)
    known[path] = (media_sha, width, height)
    return width, height


def rows(data, expected, split, photo_root, output, media, seen_ids):
    groups, assets, photos, options = set(), set(), set(), Counter()
    for line in data.splitlines():
        row = json.loads(line)
        ident = row['id']
        original, = row['images']
        path = (photo_root / original).resolve(strict=True)
        if ident in seen_ids or not path.is_relative_to(photo_root):
            raise ValueError('Repeated question or reference outside shared project')
        item = media[ident]
        rights = item['image_rights']
        if (item['split'] != split or item['official_split'] != expected['official_split']
                or rights['License'] != PHOTO_LICENSE or not all(rights.get(k) for k in ('Author', 'OriginalLandingURL'))):
            raise ValueError('Per-photo image attribution or publisher partition differs')
        digest = item['asset_sha256']
        filename = digest[:16] + '.jpg'
        width, height = photo(path, digest, output['staged_images'] / filename, output['decoded'])
        groups.add(item['group'])
        assets.add(digest)
        photos.add(path)
        seen_ids.add(ident)
        messages = prompt(row, width, height)
        options[messages[-1]['content']] += 1
        example = {'images': [str(output['final_images'] / filename)], 'messages': messages}
        output['sink'].write(json.dumps(example, ensure_ascii=False, separators=(',', ':')) + '\n')
    if (sum(options.values()) != expected['rows'] or len(groups) != expected['groups']
            or len(photos) != expected['photos'] or len(assets) != len(photos) or set(options) != {'A', 'B'}):
        raise ValueError('Exact rows, photographer groups, original image uniqueness or option support differs')
    return dict(rows=sum(options.values()), groups=len(groups), photos=len(photos), options=dict(options)), groups, assets


def prepare(project, claim):
    release = (project / claim['release']).resolve(strict=True)
    receipt = json.loads(freeze(release / 'receipt.json', claim['release_sha256']))
    correction = json.loads(freeze(project / claim['correction'], claim['correction_sha256']))
    if (correction['receipt_sha256'] != claim['release_sha256'] or correction['version_id'] != release.name
            or correction['annotation_license'] != ANNOTATION_LICENSE):
        raise ValueError('Publisher license correction does not bind this release')
    assets_sha = claim['assets_sha256']
    if receipt['outputs']['assets.private.jsonl']['sha256'] != assets_sha:
        raise ValueError('Per-photo attribution list differs from the release receipt')
    media = {}
    for line in freeze(release / 'assets.private.jsonl', assets_sha).splitlines():
        item = json.loads(line)
        if item['split'] == 'test':
            continue
        if item['id'] in media:
            raise ValueError('A question has more than one rights binding')
        media[item['id']] = item

    output = project / claim['data_output']
    if not output.parent.resolve().is_relative_to(project) or output.exists():
        raise FileExistsError('Expected a new data directory in the shared results tree')
    final_images = output / 'data/images'
    with TemporaryDirectory(prefix='.hiertext-paragraph-', dir=output.parent) as temp:
        staged = Path(temp) / 'pending'
        staged_images = staged / 'data/images'
        staged_images.mkdir(parents=True)
        seen_ids, shared_groups, shared_media, decoded = set(), set(), set(), {}
        support, pins = {}, {}
        for split, expected in claim['splits'].items():
            source = f'{split}.jsonl'
            if split not in {'train', 'dev'} or receipt['outputs'][source]['sha256'] != expected['sha256']:
                raise ValueError('Only frozen official train and development questions may enter the recipe')
            dest = staged / 'data' / source
            with dest.open('x', encoding='utf-8', newline='\n') as sink:
                support[split], groups, digests = rows(freeze(release / source, expected['sha256']), expected, split,
                    project, dict(staged_images=staged_images, final_images=final_images, decoded=decoded, sink=sink),
                    media, seen_ids)
            if groups & shared_groups or digests & shared_media:
                raise ValueError('Photographer groups and original photo content must be isolated between splits')
            shared_groups.update(groups)
            shared_media.update(digests)
            pins[split] = file_sha(dest)
        if support.keys() != {'train', 'dev'} or seen_ids != media.keys():
            raise ValueError('Prepared splits do not cover their frozen attribution rows')
        counts = {split: item['rows'] for split, item in support.items()}
        result = dict(schema=1, contract=CONTRACT, rows=counts, support=support, jsonl_sha256=pins, source_release=claim['release'],
                      release_sha256=claim['release_sha256'], correction_sha256=claim['correction_sha256'],
                      blind_inputs_materialized=0, usage='internal_research')
        dump(staged / 'data/data.json', result)
        result['data_manifest_sha256'] = file_sha(staged / 'data/data.json')
        dump(staged / 'dataset-contract.json', dict(data_manifest_sha256=result['data_manifest_sha256'],
            data_manifest_contract=CONTRACT, display=claim['display']))
        result['dataset_contract_sha256'] = file_sha(staged / 'dataset-contract.json')
        dump(staged / 'prepare-receipt.json', result)
        staged.rename(output)
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('project', type=Path)
    parser.add_argument('claim', type=Path)
    parser.add_argument('--claim-sha256', required=True)
    args = parser.parse_args()
    claim = json.loads(freeze(args.claim, args.claim_sha256))
    print(json.dumps(prepare(args.project.resolve(strict=True), claim), sort_keys=True), flush=True)


if __name__ == '__main__':
    main()
