"""Prepare and run one pinned VGGT evaluation on the previously scored TUM23 cohort."""

from argparse import ArgumentParser
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path

from launch_vggt_fr3_research import slurm_command


def checked_bytes(path, expected):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError(f'Input identity changed: {path.name}')
    return raw


def identities(rows, field):
    values = set()
    for row in rows:
        entry = row[field]
        values.update([entry] if isinstance(entry, str) else entry)
    return values


def verify(claim_path, claim):
    project, home = Path(claim['project']), Path(claim['bundle'])
    if claim_path.resolve(strict=True) != (home / 'claim.json').resolve(strict=True):
        raise ValueError('Published bundle does not match the staged claim')
    for name, expected in claim['source_files'].items():
        checked_bytes(home / name, expected)
    seal = claim['release_binding']
    raw_binding = checked_bytes(project / seal['path'], seal['sha256'])
    binding = json.loads(raw_binding)
    release = project / binding['receipt']
    checked_bytes(release, binding['receipt_sha256'])
    regression = checked_bytes(release.parent / 'manifest.jsonl', binding['manifest_sha256'])
    baseline = claim['baseline_records']
    checked_bytes(project / baseline['path'], baseline['sha256'])
    for report in claim['reports']:
        checked_bytes(project / report['path'], report['sha256'])
    candidate = claim['candidate']
    training = checked_bytes(project / claim['training_manifest'], candidate['training_manifest_sha256'])
    result = json.loads(checked_bytes(project / claim['training_result'], claim['training_result_sha256']))
    if (result['slurm'] != candidate['gpu_step'] or result['updates'] != candidate['global_step']
            or result['head_sha256'] != candidate['module_SHA256'] or result['blind_pairs_consumed'] != 0
            or result['checkpoint']['sha256'] != candidate['file_SHA256']
            or (project / candidate['path']).stat().st_size != candidate['head_bytes_stat']):
        raise ValueError('The frozen training result or checkpoint differs')
    used = [json.loads(line) for line in training.splitlines()]
    heldout = [json.loads(line) for line in regression.splitlines()]
    if len(heldout) != claim['expected_pairs'] or binding['version'] != claim['dataset_version']:
        raise ValueError('Regression denominator or dataset version differs')
    for field in ('recording', 'original_rgb_sha256', 'original_depth_sha256', 'rgb224_sha256'):
        if identities(used, field) & identities(heldout, field):
            raise ValueError(f'Regression repeats current training or development {field}')
    return raw_binding


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('claim', type=Path)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    raw_claim = args.claim.read_bytes()
    claim = json.loads(raw_claim)
    command = slurm_command(claim)
    if not args.execute:
        print(json.dumps(command))
        return
    binding = verify(args.claim, claim)
    output = Path(claim['project']) / claim['output']
    output.mkdir()
    for relative in ('.config', 'miopen-db', 'miopen-cache'):
        (output / 'runtime-home' / relative).mkdir(parents=True)
    with (output / 'intent.json').open('x', encoding='utf-8') as stream:
        json.dump(dict(created_at=datetime.now(timezone.utc).isoformat(), claim_sha256=sha256(raw_claim).hexdigest(),
                       cohort='fixed_previously_scored_regression', argv=command), stream)
        stream.flush()
        os.fsync(stream.fileno())
    with (Path(claim['bundle']) / 'release-binding.json').open('xb') as stream:
        stream.write(binding)
    os.execvp(command[0], command)


if __name__ == '__main__':
    main()
