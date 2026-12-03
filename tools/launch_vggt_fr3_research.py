"""Verify a staged VGGT research claim and launch its single Slurm step."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path, PurePosixPath
from datetime import datetime, timezone


def slurm_command(claim):
    project = PurePosixPath(claim['project'])
    home = PurePosixPath(claim['bundle'])
    output = project / claim['output']
    source = home / claim['source']
    if not project.is_absolute() or not home.is_relative_to(project) or not output.is_relative_to(project):
        raise ValueError('The bundle and output must be inside the shared project')
    if claim['cards'] != 1 or len(claim['nodes']) != 1:
        raise ValueError('Expected a single node and a single DCU')
    framework = project / claim['framework']
    paths = (project / claim['python_site'], framework / 'generation/src', framework)
    python_path = ':'.join(str(path) for path in paths)
    mounts = f'{project}:{project}:ro,{output}:{output}:rw,/opt/hyhal:/opt/hyhal:ro'
    home_cache = output / 'runtime-home'
    return [
        'srun', f'--jobid={claim["parent"]}', '--exact', '--nodes=1', '--ntasks=1',
        f'--immediate={claim["immediate_seconds"]}', f'--nodelist={claim["nodes"][0]}',
        '--gres=dcu:1', f'--mem={claim["memory_MiB"]}M', f'--time={claim["minutes"]}',
        f'--job-name={claim["label"]}', claim['apptainer'], 'exec', '--no-home', '--pwd', '/',
        '--bind', mounts, str(project / claim['container']),
        '/bin/bash', '-c', 'set -e; source /opt/dtk/env.sh; exec "$@"', 'vggt-epoch',
        'env', 'PYTHONNOUSERSITE=1', 'OMP_NUM_THREADS=2', 'OPENBLAS_NUM_THREADS=1',
        f'HOME={home_cache}', f'XDG_CONFIG_HOME={home_cache / ".config"}',
        f'MIOPEN_USER_DB_PATH={home_cache / "miopen-db"}', f'MIOPEN_CUSTOM_CACHE_DIR={home_cache / "miopen-cache"}',
        'HF_HUB_OFFLINE=1', 'TRANSFORMERS_OFFLINE=1', f'PYTHONPATH={python_path}',
        'python3', '-B', str(source), 'evaluate', str(project), str(home), str(output),
    ]


def verify_install(claim_file, claim):
    project, home = Path(claim['project']), Path(claim['bundle'])
    if claim_file.resolve(strict=True) != (home / 'claim.json').resolve(strict=True):
        raise ValueError('The staged claim path does not match its published bundle')
    for name, expected in claim['source_files'].items():
        if sha256((home / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f'Staged source changed: {name}')
    dataset = project / claim['dataset']
    for name, expected in [('manifest.jsonl', claim['manifest_sha256']), ('receipt.json', claim['receipt_sha256'])]:
        if sha256((dataset / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f'Frozen dataset identity changed: {name}')
    if (project / claim['weights']).stat().st_size != claim['weight_bytes']:
        raise ValueError('Original weights did not pass the size preflight')
    if not Path(claim['apptainer']).is_file() or not (project / claim['container']).is_dir():
        raise ValueError('Pinned container launcher or sandbox is unavailable')
    return project / claim['output']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('claim', type=Path)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    claim_bytes = args.claim.read_bytes()
    claim = json.loads(claim_bytes)
    command = slurm_command(claim)
    if not args.execute:
        print(json.dumps(command))
        return
    output = verify_install(args.claim, claim)
    output.mkdir()
    for relative in ('.config', 'miopen-db', 'miopen-cache'):
        (output / 'runtime-home' / relative).mkdir(parents=True)
    with (output / 'intent.json').open('x', encoding='utf-8') as stream:
        json.dump({'label': claim['label'], 'created_at': datetime.now(timezone.utc).isoformat(),
                   'claim_sha256': sha256(claim_bytes).hexdigest(), 'argv': command}, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.execvp(command[0], command)


if __name__ == '__main__':
    main()
