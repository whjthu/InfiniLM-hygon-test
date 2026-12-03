"""Discover, acquire through the shared archive, and freeze fresh CC0 artwork groups."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json
import os
import re
import ssl
import subprocess
import unicodedata
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen


CLASSES = ('ceramic', 'drawing', 'painting', 'photograph', 'print', 'sculpture', 'textile')
LETTERS = 'ABCDEFG'
INDEX_HOST = 'openaccess-api.clevelandart.org'
MEDIA_HOST = 'openaccess-cdn.clevelandart.org'


def fingerprint(data):
    return sha256(data).hexdigest()


def pinned(path, digest):
    raw = path.read_bytes()
    if fingerprint(raw) != digest:
        raise ValueError(f'Input identity changed: {path.name}')
    return raw


def normalized(value):
    return ' '.join(re.findall(r'\w+', unicodedata.normalize('NFKC', value).casefold())) if isinstance(value, str) else ''


def creator_keys(description):
    if not isinstance(description, str) or not description:
        return set()
    values = {normalized(item.split(' (', 1)[0]) for item in re.split(r'\),\s*|;\s*', description)}
    return {value for value in values if value and value != 'the cleveland museum of art'
            and value.split()[0] not in {'unknown', 'unidentified', 'anonymous'}}


def catalog_group(creator, series):
    name, title = normalized(creator), normalized(series)
    return (name, title) if name and title else None


def old_inventory(project, claim):
    items, media, source_urls, groups, creators, series = set(), set(), set(), set(), set(), set()
    visual = set()
    for spec in claim['historical_inventory']:
        for line in pinned(project / spec['path'], spec['sha256']).splitlines():
            row = json.loads(line)
            media.add(row['sha256'])
            visual.add(int(row['dhash'], 16))
            groups.add(row['group_id'])
            for source in row['sources']:
                if source['provider'] != 'cleveland' or not source.get('catalog'):
                    continue
                catalog = source['catalog']
                items.add(str(catalog['item_id']))
                source_urls.update([source['source_url'], source['media_url']])
                creators.update(creator_keys(catalog.get('creator')))
                if key := catalog_group(catalog.get('creator'), catalog.get('series')):
                    series.add(key)
    if not items or not media or not visual:
        raise ValueError('Full historical inventory exclusions are required')
    return dict(items=items, media=media, urls=source_urls, groups=groups, creators=creators, series=series, visual=visual)


def source_record(record, label):
    key = record.get('id')
    photo = ((record.get('images') or {}).get('web') or {}).get('url') or ''
    if (type(key) is not int or record.get('share_license_status') != 'CC0'
            or normalized(record.get('type')) != label or urlsplit(photo).netloc != MEDIA_HOST
            or urlsplit(photo).scheme != 'https' or not urlsplit(photo).path):
        return None
    identity = record.get('accession_number')
    if not isinstance(identity, str) or not identity:
        return None
    creators = [x['description'] for x in record.get('creators') or []
                if isinstance(x, dict) and isinstance(x.get('description'), str)]
    keys = sorted({value for person in creators for value in creator_keys(person)})
    series = catalog_group(', '.join(creators), record.get('series'))
    return dict(id=str(key), acquisition_id=f'cleveland-artwork-{key}', accession=identity, label=label,
                media_url=photo, source_url=record.get('url') or '', photographers=keys if label == 'photograph' else [],
                series=list(series) if series else None, license='CC0')


def page(label, offset, size, context):
    query = urlencode(dict(cc0=1, has_image=1, type=label.title(), limit=size, skip=offset))
    href = f'https://{INDEX_HOST}/api/artworks/?'+query
    req = Request(href, headers={'User-Agent': 'InfiniLMResearchData/1.0'})
    with urlopen(req, timeout=20, context=context) as response:
        if urlsplit(response.geturl()).netloc != INDEX_HOST:
            raise ValueError('Unexpected publisher redirect')
        raw = response.read((4 << 20) + 1)
    if len(raw) > 4 << 20:
        raise ValueError('Publisher metadata page exceeds its byte limit')
    return json.loads(raw)['data'], dict(url=href, sha256=fingerprint(raw))


def enumerate_sources(project, claim, out):
    history = old_inventory(project, claim)
    ctx = ssl.create_default_context(cafile=claim['ca_file'])
    selected, pages, seen_ids = [], [], set()
    for label in CLASSES:
        used_photographers = set()
        choices = []
        for offset in claim['page_offsets'][label]:
            records, evidence = page(label, offset, claim['page_size'], ctx)
            pages.append(evidence)
            for raw in records:
                row = source_record(raw, label)
                if row is None or row['id'] in history['items'] or row['id'] in seen_ids:
                    continue
                seen_ids.add(row['id'])
                if {row['media_url'], row['source_url']} & history['urls']:
                    continue
                people = set(row['photographers'])
                if label == 'photograph' and (not people or people & (history['creators'] | used_photographers)):
                    continue
                if row['series'] and tuple(row['series']) in history['series']:
                    continue
                used_photographers.update(people)
                choices.append(dict(row, metadata_page_sha256=evidence['sha256']))
                if len(choices) >= claim['candidates_per_class']:
                    break
            if len(choices) >= claim['candidates_per_class']:
                break
        selected.extend(choices)
    assets = [dict(id=row['acquisition_id'], url=row['media_url'], filename='original.jpg', max_bytes=10_000_000)
              for row in selected]
    out.mkdir(mode=0o700)
    write(out / 'source-assets.json', dict(schema=1, assets=assets))
    write(out / 'catalog.private.json', dict(records=selected, metadata_pages=pages,
                                             counts=dict(Counter(row['label'] for row in selected)),
                                             excluded_historical_items=len(history['items'])))


def visual_hash(path):
    from PIL import Image, ImageOps
    with Image.open(path) as image:
        if image.format != 'JPEG' or image.width * image.height > 20_000_000:
            raise ValueError('Invalid image format or pixel budget')
        data = list(ImageOps.exif_transpose(image).convert('L').resize((9, 8), Image.Resampling.LANCZOS).getdata())
    bits = ''.join('1' if data[9*y+x] > data[9*y+x+1] else '0' for y in range(8) for x in range(8))
    return int(bits, 2)


def choice_order(key):
    return sorted(CLASSES, key=lambda name: fingerprint((key+'\0'+name).encode()))


def write(path, data):
    with path.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(data, stream, allow_nan=False, sort_keys=True)
        stream.write('\n')


def write_rows(path, rows):
    with path.open('x', encoding='utf-8', newline='\n') as stream:
        for row in rows:
            stream.write(json.dumps(row, allow_nan=False, sort_keys=True) + '\n')


def image_receipt(archive, row):
    directory = archive / row['acquisition_id']
    receipt = directory / 'receipt.json'
    if not receipt.is_file():
        raise FileNotFoundError('Downloaded object has no completion receipt')
    meta = json.loads(receipt.read_bytes())
    if (meta['state'] != 'complete' or meta['path'] != 'original.jpg' or meta['id'] != row['acquisition_id']
            or meta['source']['url'] != row['media_url'] or not 0 < meta['bytes'] <= 10_000_000):
        raise ValueError('Image receipt does not bind the official CC0 object')
    image = directory / meta['path']
    if image.is_symlink() or image.stat().st_size != meta['bytes']:
        raise ValueError('Shared image size or path differs from the receipt')
    pinned(image, meta['sha256'])
    return image, meta['sha256'], visual_hash(image)


def seal(project, claim, draft, digest, output):
    history = old_inventory(project, claim)
    catalog = json.loads(pinned(draft, digest))
    archive = project / 'datasets/domain-public-v1'
    rejected, counts = Counter(), Counter()
    admitted, catalog_ids, accession_ids, creators, series, hashes, visual = [], set(), set(), set(), set(), set(), set()
    for row in sorted(catalog['records'], key=lambda r: fingerprint((claim['seed']+':'+r['id']).encode())):
        label = row['label']
        if label not in CLASSES or row['license'] != 'CC0':
            raise ValueError('Candidate changed label or license')
        if counts[label] >= claim['pairs_per_class']:
            continue
        people = set(row['photographers'])
        group = tuple(row['series']) if row['series'] else None
        if (row['id'] in history['items'] | catalog_ids or row['accession'] in accession_ids
                or {row['media_url'], row['source_url']} & history['urls']
                or (group and group in history['series'] | series)
                or (label == 'photograph' and (not people or people & (history['creators'] | creators)))):
            rejected['historical_or_repeated_catalog_group'] += 1
            continue
        try:
            image, pin, visual_id = image_receipt(archive, row)
        except FileNotFoundError:
            rejected['missing_download'] += 1
            continue
        except (OSError, ValueError):
            rejected['invalid_image_or_receipt'] += 1
            continue
        if pin in history['media'] | hashes or any((name ^ visual_id).bit_count() <= claim['dhash_distance']
                                                    for name in history['visual'] | visual):
            rejected['historical_or_repeated_content'] += 1
            continue
        catalog_ids.add(row['id'])
        accession_ids.add(row['accession'])
        creators.update(people)
        if group:
            series.add(group)
        hashes.add(pin)
        visual.add(visual_id)
        counts[label] += 1
        admitted.append((row, image, pin, visual_id))
    expected = {name: claim['pairs_per_class'] for name in CLASSES}
    if counts != expected:
        raise ValueError(f'Incomplete balanced holdout: {dict(counts)}; exclusions: {dict(rejected)}')
    output.mkdir(mode=0o700)
    (output / 'media').mkdir()
    prompts, gold, audit = [], [], []
    for row, path, pin, visual_id in admitted:
        key = fingerprint(('cleveland-closed7-v1:'+row['id']+':'+pin).encode())
        frozen = output / 'media' / f'{pin}.jpg'
        os.link(path, frozen)
        ordered = choice_order(key)
        text = 'Identify the type of artwork in this image. Answer with one letter only.\n' + '\n'.join(
            f'{letter}. {label}' for letter, label in zip(LETTERS, ordered, strict=True))
        prompts.append(dict(question_id=key, question=text, choices=ordered,
                            media=dict(path=frozen.relative_to(project).as_posix(), sha256=pin)))
        gold.append(dict(id=key, answer=row['label']))
        audit.append(dict(row, question_id=key, media_sha256=pin, dhash=f'{visual_id:016x}'))
    prompts.sort(key=lambda row: row['question_id'])
    write(output / 'prompts.json', dict(schema='cleveland.closed7/v1', prompts=prompts))
    write_rows(output / 'gold.private.jsonl', gold)
    write_rows(output / 'catalog.private.jsonl', audit)
    for name in ('gold.private.jsonl', 'catalog.private.jsonl'):
        (output / name).chmod(0o600)
    write(output / 'receipt.json', dict(schema='cleveland.closed7-release/v1', rows=len(prompts),
          labels=expected, manifest_sha256=fingerprint((output / 'prompts.json').read_bytes()),
          gold_sha256=fingerprint((output / 'gold.private.jsonl').read_bytes()), catalog_sha256=digest,
          exclusions=dict(rejected), old_exclusion_items=len(history['items']), license='CC0',
          evaluation_only=True, formal_training_authorized=False, model_calls=0))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('enumerate', 'seal'))
    for key in ('project', 'claim', 'output'):
        parser.add_argument(key, type=Path)
    parser.add_argument('--draft', type=Path)
    parser.add_argument('--draft-sha256')
    args = parser.parse_args()
    project = args.project.resolve(strict=True)
    if not args.output.is_absolute() or not args.output.parent.resolve(strict=True).is_relative_to(project):
        raise ValueError('Output must be in the shared project')
    fs = subprocess.check_output(['findmnt', '-n', '-o', 'FSTYPE', '--target', str(args.output.parent)],
                                 text=True, timeout=10).strip()
    if fs not in {'afs', 'openafs', 'nfs', 'nfs4'}:
        raise ValueError('Expected shared AFS/NFS storage')
    claim = json.loads(args.claim.read_bytes())
    if args.action == 'enumerate':
        enumerate_sources(project, claim, args.output)
    else:
        if not args.draft or not args.draft_sha256:
            parser.error('The sealed catalog requires --draft and --draft-sha256')
        seal(project, claim, args.draft, args.draft_sha256, args.output)


if __name__ == '__main__':
    main()
