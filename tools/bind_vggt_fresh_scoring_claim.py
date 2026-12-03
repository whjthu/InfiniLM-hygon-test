"""Bind the preregistered VGGT scorer to the first successfully sealed fresh release."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import subprocess


def terminal(step):
    text = subprocess.check_output(['sacct', '-nP', '-j', step, '-o', 'JobIDRaw,State,ExitCode'], text=True, timeout=15)
    if [line for line in text.splitlines() if line.startswith(step+'|')] != [step+'|COMPLETED|0:0']:
        raise ValueError('The zero-DCU fresh release has not passed original accounting')


def bind(project, plan):
    claim = dict(plan['scoring_claim'])
    release = project / claim['dataset']
    raw_receipt = (release / 'receipt.json').read_bytes()
    receipt = json.loads(raw_receipt)
    manifest_sha = sha256((release / 'manifest.jsonl').read_bytes()).hexdigest()
    if (receipt['version'] != release.name or receipt['manifest_sha256'] != manifest_sha
            or receipt['rows_by_recording'] != claim['expected_recordings'] or receipt['original_media_overlap'] != 0
            or receipt['model_calls'] != 0 or receipt['formal_training_authorized'] is not False
            or receipt['previous_manifests'] != plan['required_previous_manifests']
            or not receipt['slurm'].startswith(plan['data_parent']+'.')):
        raise ValueError('Fresh release does not match the supplied evaluation plan')
    terminal(receipt['slurm'])
    reports = receipt['report_pins']
    if ({row['sequence']: row['pairs'] for row in reports} != claim['expected_recordings']
            or len(reports) != len(claim['expected_recordings'])):
        raise ValueError('Unexpected independent report denominator')
    for report in reports:
        path = (project / report['path']).resolve(strict=True)
        if path.parent != release.resolve(strict=True) or sha256(path.read_bytes()).hexdigest() != report['sha256']:
            raise ValueError('Fresh qualification report failed the release check')
    receipt_sha = sha256(raw_receipt).hexdigest()
    claim.update(data_step=receipt['slurm'], reports=reports, manifest_sha256=manifest_sha, receipt_sha256=receipt_sha,
                 release=dict(receipt=(release / 'receipt.json').relative_to(project).as_posix(),
                              receipt_sha256=receipt_sha, manifest_sha256=manifest_sha))
    return claim


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ('project', 'plan', 'claim'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    claim = bind(args.project, json.loads(args.plan.read_bytes()))
    with args.claim.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(claim, stream, indent=2, sort_keys=True)
        stream.write('\n')


if __name__ == '__main__':
    main()
