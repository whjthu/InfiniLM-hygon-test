"""Submit each registered final-checkpoint evaluation once after successful original training."""

from argparse import ArgumentParser
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import time

from bind_qwen_long_endpoint import verify
from qwen_textocr_eval import digest, emit, pin, read

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cluster_workbench_training import register
from dispatch_domain_training_batch import command, slurm_steps
from launch_qwen_textvqa_retention import dispatch as dispatch_retention


def observe(project, home, name, spec):
    rows = [row for row in slurm_steps(spec['parent']) if row.get('Name') == spec['label']]
    if rows:
        row, = rows
        register(project, spec['output'], row['StepId'], row['Name'], row['StartTime'], kind='evaluation', title=spec['title'])
        return dict(step=row['StepId'], state=row['State'], tres=row['TRES'], nodes=row['NodeList'], start=row['StartTime'])
    lines = command('sacct','-nP','-S',spec['accounting_start'],'-j',spec['parent'],
                    '-o','JobIDRaw,State,ExitCode,JobName%100').splitlines()
    terminal = [line.split('|') for line in lines if line.split('|')[-1].strip() == spec['label']]
    if terminal:
        row, = terminal
        return dict(step=row[0], state=row[1], exit_code=row[2])
    if (home/f'{name}-invocation.json').is_file():
        return dict(state='AWAITING_ORIGINAL_NATIVE_ACCOUNTING')
    return None


def run(project, home, name):
    plans = read(home/'controller.json')
    for path, expected in plans['source_files'].items():
        pin(home/path, expected)
    claim_path = pin(project/plans['binding_path'],plans['binding_sha256'])
    binding = read(claim_path)
    spec = dict(plans[name], source_files=plans['source_files'])
    with (home/f'{name}.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        current = observe(project, home, name, spec)
        if current:
            return current
        endpoint = verify(project,binding)
        if not endpoint['ready']:
            return dict(state=endpoint['state'], original=endpoint['native'], last_logged=endpoint['last_logged_update'])
        original_ready = claim_path.with_name('ready.json')
        if original_ready.exists():
            prior = read(original_ready)
            if any(prior[k] != endpoint[k] for k in ('native','checkpoint','checkpoint_sha256','train_result_sha256')):
                raise ValueError('Original endpoint binding differs from a fresh read')
        run_spec = dict(spec, training_step=endpoint['source_step'], training_run=binding['training']['run'],
                        saved_step=endpoint['planned_updates'], checkpoint=endpoint['checkpoint'],
                        training_result_sha256=endpoint['train_result_sha256'])
        adapters = {k:v for k,v in endpoint['checkpoint_sha256'].items() if k.startswith('adapter_')}
        if set(adapters) != {'adapter_model.safetensors','adapter_config.json'}:
            raise ValueError('End-of-training adapter closure differs')
        run_spec['adapter'] = run_spec['adapter_sha256'] = adapters
        scope = home/f'{name}-claim.json'
        if scope.is_file():
            if read(scope) != run_spec:
                raise ValueError('Existing native evaluation intent changed')
        else:
            emit(scope, run_spec)
        if (project/spec['output']).exists():
            raise ValueError('Original evaluation output exists without known accounting')
        if name == 'retention':
            result = dispatch_retention(project,home,run_spec,claim_filename=scope.name)
            return observe(project,home,name,spec) or result
        runtime = pin(project/spec['runtime_manifest'],spec['runtime_sha256'])
        cmd = [sys.executable,'-B',str(home/'tools/vlm_long_training/qwen_long_region_endpoint.py'),
               'submit',str(project),str(home),str(scope),str(runtime)]
        with (home/f'{name}-supervisor.log').open('xb') as log:
            process = subprocess.Popen(cmd,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
        emit(home/f'{name}-invocation.json', dict(pid=process.pid, claim_sha256=digest(scope)))
        for _ in range(16):
            current = observe(project,home,name,spec)
            if current and 'step' in current:
                return current
            if process.poll() is not None:
                return dict(state='ORIGINAL_LAUNCH_EXITED', process_rc=process.returncode)
            time.sleep(1)
        return dict(state='AWAITING_ORIGINAL_NATIVE_ACCOUNTING')


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('project',type=Path)
    parser.add_argument('home',type=Path)
    parser.add_argument('arm',choices=('regional','retention'))
    args = parser.parse_args()
    print(json.dumps(run(args.project,args.home,args.arm),allow_nan=False))


if __name__ == '__main__':
    main()
