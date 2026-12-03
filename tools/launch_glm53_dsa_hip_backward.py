"""Validate and launch the published single-DCU GLM-5.3-shaped component check."""

from argparse import ArgumentParser
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess


def field_map(line):
    return dict(re.findall(r'([A-Za-z_][A-Za-z0-9_/]*)=(\S*)', line))


def slurm(*args):
    return subprocess.check_output(args, text=True, timeout=12).splitlines()


def command(claim):
    project = Path(claim['project'])
    source = project / claim['bundle'] / 'check_glm53_dsa_hip_backward.py'
    output = project / claim['output']
    if claim['cards'] != 1 or claim['minutes'] != 3 or not re.fullmatch(r'f\d+r\d+n\d+', claim['node']):
        raise ValueError('Expected the published single-DCU scope and 3-minute budget')
    home = output / 'runtime-home'
    binds = f'{project}:{project}:ro,{output}:{output}:rw,/opt/hyhal:/opt/hyhal:ro'
    return [
        'srun', f'--jobid={claim["parent"]}', '--nodes=1', '--ntasks=1', '--gres=dcu:1', '--exact', '--mem=8192M',
        '--immediate=20', '--time=3', f'--nodelist={claim["node"]}', f'--job-name={claim["label"]}',
        claim['apptainer'], 'exec', '--no-home', '--pwd', '/', '--bind', binds, str(project / claim['container']),
        '/bin/bash', '-c', 'set -e; source /opt/dtk/env.sh; exec "$@"', 'glm53-dsa-hip-component',
        'env', 'PYTHONNOUSERSITE=1', 'OPENBLAS_NUM_THREADS=1', 'OMP_NUM_THREADS=1', 'HF_HUB_OFFLINE=1',
        'TRANSFORMERS_OFFLINE=1', f'PYTHONPATH={project / claim["framework"]}', f'HOME={home}',
        f'XDG_CONFIG_HOME={home / ".config"}', f'MIOPEN_USER_DB_PATH={home / "miopen-db"}',
        f'MIOPEN_CUSTOM_CACHE_DIR={home / "miopen-cache"}', 'python3', '-B', '-u', str(source),
        str(output / 'component-result.json'),
    ]


def verify_install(project, doc, path):
    source = (project / doc['bundle']).resolve(strict=True)
    if not source.is_relative_to(project) or path.resolve(strict=True) != source / 'claim.json':
        raise ValueError('Use the uniquely staged and published capability bundle')
    for name, expected in doc['source_files'].items():
        if sha256((source / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f'Published capability source differs: {name}')
    for name, expected in doc['input_evidence'].items():
        if sha256((project / name).read_bytes()).hexdigest() != expected:
            raise ValueError('The actual CPU reference or exact BF16 configuration evidence differs')
    for name, expected in doc['hold_files'].items():
        raw = (project / doc['hold_root'] / name).read_bytes()
        if sha256(raw).hexdigest() != expected:
            raise ValueError('Review the current project hold manifest')
        hold = json.loads(raw)
        if hold['state'] != 'RELEASED_BY_USER' and doc['node'] in hold['nodes']:
            raise ValueError('Node belongs to a current user or InfiniOps hold')
    if not Path(doc['apptainer']).is_file() or not (project / doc['container']).is_dir():
        raise ValueError('Target DTK sandbox not found')


def verify_placement(claim):
    parent, node = claim['parent'], claim['node']
    job = field_map(slurm('scontrol', 'show', 'job', '-o', parent)[0])
    if (job['JobState'] != 'RUNNING' or not job['UserId'].endswith(f'({os.getuid()})')
            or node not in slurm('scontrol', 'show', 'hostnames', job['NodeList'])):
        raise ValueError('The fixed node is outside the original held allocation')
    hw = field_map(slurm('scontrol', 'show', 'node', '-o', node)[0])
    if hw['State'] not in {'MIXED', 'ALLOCATED'} or 'dcu:Hygon:8' not in hw['Gres']:
        raise ValueError('Expected the admitted eight-DCU compute-node type')
    for row in map(field_map, slurm('scontrol', 'show', 'step', '-o', parent)):
        if row.get('Name') == claim['label']:
            raise ValueError('The unique GLM component step already exists')
        if row.get('State') in {'RUNNING', 'CONFIGURING', 'COMPLETING', 'PENDING'} and 'gres/dcu=' in row.get('TRES', ''):
            if node in slurm('scontrol', 'show', 'hostnames', row['NodeList']):
                raise ValueError('Existing active DCU step on the reserved node')


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('claim', type=Path)
    parser.add_argument('--sha256', required=True)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    raw = args.claim.read_bytes()
    if sha256(raw).hexdigest() != args.sha256:
        raise ValueError('Claim bytes differ from publication')
    claim = json.loads(raw)
    argv = command(claim)
    if not args.execute:
        print(json.dumps(argv))
        return
    project = Path(claim['project']).resolve(strict=True)
    verify_install(project, claim, args.claim)
    verify_placement(claim)
    output = project / claim['output']
    if not output.parent.resolve(strict=True).is_relative_to(project):
        raise ValueError('Output is outside the shared project')
    output.mkdir(mode=0o700)
    for relative in ('.config', 'miopen-db', 'miopen-cache'):
        (output / 'runtime-home' / relative).mkdir(parents=True)
    with (output / 'intent.json').open('x', encoding='utf-8') as stream:
        json.dump(dict(claim_sha256=args.sha256, argv=argv, created_at=datetime.now(timezone.utc).isoformat()), stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.execvp(argv[0], argv)


if __name__ == '__main__':
    main()
