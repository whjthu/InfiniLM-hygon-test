"""Bind the sealed Cleveland evaluation and launch its paired native rank."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import shlex
import subprocess


def digest(path):
    sha = sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            sha.update(chunk)
    return sha.hexdigest()


def checked(path, expected):
    if digest(path) != expected:
        raise ValueError(f'File identity changed: {path.name}')
    return json.loads(path.read_bytes())


def terminal(step):
    rows = subprocess.check_output(['sacct', '-nP', '-j', step, '-o', 'JobIDRaw,State,ExitCode'], text=True, timeout=15)
    if [line for line in rows.splitlines() if line.startswith(step+'|')] != [step+'|COMPLETED|0:0']:
        raise ValueError('Original CP128 training did not complete')


def bind(project, plan):
    release = project / plan['release']
    receipt = json.loads((release / 'receipt.json').read_bytes())
    if (receipt['labels'] != plan['support'] or receipt['rows'] != sum(plan['support'].values())
            or not receipt['evaluation_only'] or receipt['model_calls'] != 0
            or receipt['old_exclusion_items'] < plan['old_exclusion_items_min']
            or digest(release / 'prompts.json') != receipt['manifest_sha256']):
        raise ValueError('Independent Cleveland release is not complete')
    runtime = checked(project / plan['runtime']['path'], plan['runtime']['sha256'])
    training = plan['training']
    train = project / training['run']
    submission = checked(train / 'submission.json', training['submission_sha256'])
    terminal(training['step'])
    result = json.loads((train / 'train-result.json').read_bytes())
    checkpoint = train / 'model-output' / f'checkpoint-{training["updates"]}'
    if (submission['step'] != training['step'] or result['slurm'] != training['step'] or result['step'] != training['updates']
            or result['phase'] != 'target_completed' or Path(result['checkpoint']).resolve(strict=True) != checkpoint.resolve(strict=True)
            or digest(train / 'data/data.json') != training['dataset_sha256']):
        raise ValueError('The exact CP128 training lineage differs')
    members = {name: digest(checkpoint / name) for name in ('adapter_config.json', 'adapter_model.safetensors')}
    if members['adapter_model.safetensors'] != plan['candidate_sha256']:
        raise ValueError('Adapted checkpoint differs from the frozen CP128')
    model = Path(runtime['model'])
    model_files = {Path(name).relative_to(model).as_posix(): pin for name, pin in runtime['pins'].items() if Path(name).is_relative_to(model)}
    base = sha256(json.dumps(sorted(model_files.items()), separators=(',', ':')).encode()).hexdigest()
    if not model_files or base != plan['expected_baseline_sha256']:
        raise ValueError('Original runtime model differs')
    return dict({name: plan[name] for name in ('parent', 'node_candidates', 'label', 'output', 'support',
                                              'gate', 'max_length', 'hip', 'minutes', 'source_files', 'runtime')},
                rows=receipt['rows'], package_versions=runtime['evaluation_package_versions'], gold_sha256=receipt['gold_sha256'],
                prompts={'path': (release / 'prompts.json').relative_to(project).as_posix(), 'sha256': receipt['manifest_sha256']},
                baseline={'checkpoint_sha256': base, 'model_files': model_files},
                candidate={'path': checkpoint.relative_to(project).as_posix(), 'members': members})


def command(project, source, claim_path, config, node, mode):
    if node not in config['node_candidates']:
        raise ValueError('Node is outside the frozen parent candidates')
    rt = checked(project / config['runtime']['path'], config['runtime']['sha256'])
    output = project / config['output']
    gpu = mode == 'predict'
    cache = output / 'cache'
    environment = {'HOME': str(cache), 'HF_HOME': str(cache), 'MIOPEN_USER_DB_PATH': str(cache),
                   'MIOPEN_CUSTOM_CACHE_DIR': str(cache), 'PYTHONPATH': ':'.join(rt['pythonpath']),
                   'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1', 'PYTHONNOUSERSITE': '1', 'OMP_NUM_THREADS': '1'}
    invoke = ['env', *(f'{k}={v}' for k, v in environment.items()), 'python3', '-B', str(source), mode,
              str(project), str(claim_path), str(output)]
    mounts = [f'{project}:{project}:ro', f'{output}:{output}:rw', '/opt/hyhal:/opt/hyhal:ro']
    mounts.extend(f'{host}:{guest}:ro' for host, guest in rt['bind_ro'].items())
    shell = 'set -e; source /opt/dtk/env.sh; exec ' + shlex.join(invoke)
    container = [rt['apptainer'], 'exec', *(['--rocm'] if gpu else []), '--no-home', '--bind', ','.join(mounts),
                 rt['container'], '/bin/bash', '-c', shell]
    label = config['label'] if gpu else config['label']+'-probe'
    return ['srun', f'--jobid={config["parent"]}', f'--job-name={label}', '--exact', '--immediate=30',
            '--nodes=1', '--ntasks=1', f'--gres={"dcu:1" if gpu else "none"}',
            f'--mem={"65536M" if gpu else "8192M"}', f'--time={config["minutes"] if gpu else 5}',
            f'--nodelist={node}', *container]


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('bind', 'command', 'run'))
    for name in ('project', 'input'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--claim', type=Path)
    parser.add_argument('--node')
    parser.add_argument('--mode', choices=('probe', 'predict'), default='predict')
    args = parser.parse_args()
    project = args.project.resolve(strict=True)
    config = json.loads(args.input.read_bytes())
    if args.action == 'bind':
        if args.claim is None:
            parser.error('A distinct new claim path is required')
        write_json(args.claim, bind(project, config))
        return
    if not args.node:
        parser.error('Select one admitted Slurm node through --node')
    source = Path(__file__).resolve().with_name('cleveland_closed7.py')
    for name, path in {'cleveland_closed7.py': source, 'launch_cleveland_closed7.py': Path(__file__)}.items():
        if digest(path) != config['source_files'][name]:
            raise ValueError(f'Staged source changed: {name}')
    argv = command(project, source, args.input.resolve(strict=True), config, args.node, args.mode)
    if args.action == 'command':
        print(json.dumps(argv))
        return
    output = project / config['output']
    if args.mode == 'probe':
        output = output.with_name(output.name + '-probe')
        config['output'] = output.relative_to(project).as_posix()
        argv = command(project, source, args.input.resolve(strict=True), config, args.node, args.mode)
    output.mkdir()
    (output / 'cache').mkdir()
    write_json(output / 'intent.json', dict(argv=argv, source_sha256=digest(source), mode=args.mode))
    os.execvp(argv[0], argv)


def write_json(path, doc):
    with path.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(doc, stream, sort_keys=True, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    main()
