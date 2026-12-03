"""Seal two new public TUM RGB-D recordings before evaluating any VGGT head."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from time import monotonic, sleep

from audit_vggt_tum_scale_archives import verify
from qualify_tum_scale_reprojection import reproject_recording, write


MEDIA_FIELDS = ('original_rgb_sha256', 'original_depth_sha256', 'rgb224_sha256')


def pinned(path, expected):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError(f'Frozen input changed: {path.name}')
    return raw


def load_archive(project, planned, source, windows):
    directory = project / 'datasets/domain-public-v1' / planned['asset_id']
    receipt_path = directory / 'receipt.json'
    raw_receipt = receipt_path.read_bytes()
    receipt = json.loads(raw_receipt)
    observed = (receipt['id'], receipt['state'], receipt['bytes'], receipt['etag'], receipt['path'], receipt['source']['url'])
    expected = (source['id'], 'complete', source['bytes'], source['etag'], source['filename'], source['url'])
    if observed != expected or not re.fullmatch(r'[a-f0-9]{64}', receipt['sha256']):
        raise ValueError(f'Download did not complete on the pinned official object: {source["id"]}')
    return dict(sequence=planned['sequence'], file=(directory / source['filename']).relative_to(project).as_posix(),
                bytes=receipt['bytes'], sha256=receipt['sha256'], windows=windows,
                download_receipt_sha256=sha256(raw_receipt).hexdigest(), original_url=source['url'])


def select(report, count):
    qualified = [row for row in report['pairs'] if row['state'] == 'REPROJECTION_PASSED']
    if len(qualified) < count:
        raise ValueError(f'{report["sequence"]} passed {len(qualified)} of {report["expected"]} candidates, needs {count}')
    rows = [dict(row, window=i, original_window=row['window']) for i, row in enumerate(qualified[:count], 1)]
    return dict(report, expected=count, passed=count, all_reprojection_passes=len(qualified), pairs=rows)


def seal(project, claim, reports, output, step):
    prior = [json.loads(line) for spec in claim['previous_manifests']
             for line in pinned(project / spec['path'], spec['sha256']).splitlines()]
    excluded = set(claim['excluded_recordings']) | {row['recording'] for row in prior}
    seen = {k: set() for k in MEDIA_FIELDS}
    for row in prior:
        for name, bucket in seen.items():
            value = row[name]
            bucket.update([value] if isinstance(value, str) else value)
    rows, report_bindings, counts = [], [], {}
    for item, path in zip(claim['recordings'], reports, strict=True):
        raw = path.read_bytes()
        report = json.loads(raw)
        sequence, expected = item['sequence'], claim['pairs_per_recording']
        if (sequence in excluded or report['sequence'] != sequence or report['slurm'] != step
                or report['expected'] != expected or report['passed'] != expected or len(report['pairs']) != expected):
            raise ValueError('Recording exclusion, Slurm provenance or final test denominator differs')
        excluded.add(sequence)
        counts[sequence] = expected
        for row in report['pairs']:
            image = output / row['rgb_file']
            if image.parent != output or image.is_symlink():
                raise ValueError('Frozen RGB input path is invalid')
            pinned(image, row['rgb_file_sha256'])
            line = dict(recording=sequence, pair=row['window'], rgb224=image.relative_to(project).as_posix(),
                        rgb224_sha256=row['rgb_file_sha256'], w2c=row['world_to_camera'],
                        original_rgb_sha256=row['rgb_sha256'], original_depth_sha256=row['depth_sha256'],
                        original_window=row['original_window'])
            for name, bucket in seen.items():
                value = line[name]
                identities = {value} if isinstance(value, str) else set(value)
                if bucket & identities:
                    raise ValueError(f'Existing or repeated media detected in fresh cohort: {name}')
                bucket.update(identities)
            rows.append(line)
        report_bindings.append(dict(path=path.relative_to(project).as_posix(), sequence=sequence,
                                    pairs=expected, sha256=sha256(raw).hexdigest()))
    manifest = b''.join(json.dumps(row, sort_keys=True, allow_nan=False).encode() + b'\n' for row in rows)
    with (output / 'manifest.jsonl').open('xb') as stream:
        stream.write(manifest)
    write(output / 'receipt.json', dict(schema='tum-vggt-fixed-evaluation/v1', version=claim['label'], slurm=step,
                                        manifest_sha256=sha256(manifest).hexdigest(), pairs=len(rows),
                                        rows_by_recording=counts, report_pins=report_bindings, original_media_overlap=0,
                                        formal_training_authorized=False, model_calls=0, license=claim['license'],
                                        previous_manifests=claim['previous_manifests']))


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ('project', 'claim', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    claim = json.loads(args.claim.read_bytes())
    rank = int(os.environ['SLURM_PROCID'])
    step = os.environ['SLURM_STEP_ID']
    if (not step.isdecimal() or os.environ['SLURM_JOB_ID'] != claim['parent']
            or int(os.environ['SLURM_NTASKS']) != len(claim['recordings']) or not 0 <= rank < len(claim['recordings'])
            or args.output != args.project / claim['output']):
        raise ValueError('Expected the pinned zero-DCU allocation and output')
    step = claim['parent'] + '.' + step
    source_spec = claim['download_manifest']
    source = json.loads(pinned(args.claim.parent / source_spec['name'], source_spec['sha256']))
    sources = {row['id']: row for row in source['assets']}
    item = claim['recordings'][rank]
    asset = load_archive(args.project, item, sources[item['asset_id']], claim['time_windows'])
    audit = verify(args.project, asset)
    report = reproject_recording(args.project, asset, audit['pairs'], item['calibration'], args.output, step)
    report.update(archive_sha256=asset['sha256'], download_receipt_sha256=asset['download_receipt_sha256'],
                  original_url=asset['original_url'], requested_time_windows=claim['time_windows'],
                  input_archive_bytes=asset['bytes'])
    write(args.output / f'audit-rank-{rank:02d}.json', report)
    filtered = select(report, claim['pairs_per_recording'])
    temporary = args.output / f'rank-{rank:02d}.part'
    write(temporary, filtered)
    temporary.rename(args.output / f'rank-{rank:02d}.json')
    if rank == 0:
        reports = [args.output / f'rank-{slot:02d}.json' for slot in range(len(claim['recordings']))]
        deadline = monotonic() + claim['peer_wait_seconds']
        while not all(path.is_file() for path in reports):
            if monotonic() >= deadline:
                raise TimeoutError('Peer recording did not complete the fixed reprojection')
            sleep(1)
        seal(args.project, claim, reports, args.output, step)


if __name__ == '__main__':
    main()
