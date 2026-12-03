"""Independently reload a completed two-update Swift checkpoint on a zero-DCU step."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import math
import os
from pathlib import Path


def digest(path):
    value = sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1 << 20),b''):
            value.update(chunk)
    return value.hexdigest()


def verify(run, spec, plan_sha256, work):
    import torch
    from safetensors import safe_open

    minicpm = spec.get('format', 'swift') == 'minicpm'
    result_name, checkpoint_dir, step_field = (
        ('result.json', 'model', 'actual_optimizer_updates')
        if minicpm else ('train-result.json', 'model-output', 'step')
    )
    outcome = json.loads((run / result_name).read_bytes())
    step = spec['steps']
    checkpoint = Path(outcome['checkpoint']).resolve(strict=True)
    state = json.loads((checkpoint/'trainer_state.json').read_bytes())
    if (outcome[step_field] != step or checkpoint != run / checkpoint_dir / f'checkpoint-{step}'
            or state['global_step'] != step or ('training_step' in spec and outcome['slurm'] != spec['training_step'])):
        raise ValueError('Checkpoint or recorded optimizer step does not match the pilot')
    members = ('adapter_config.json', 'adapter_model.safetensors', 'optimizer.pt', 'scheduler.pt', 'trainer_state.json')
    hashes = {name: digest(checkpoint/name) for name in members}
    ranks = {f'rng_state_{i}.pth': digest(checkpoint/f'rng_state_{i}.pth') for i in range(spec['cards'])}
    if minicpm and (outcome['ranks'] != spec['cards']
            or outcome['data_receipt_sha256'] != spec['data_receipt_sha256']
            or outcome['checkpoint_sha256'] != hashes | ranks):
        raise ValueError('MiniCPM pilot run, data or checkpoint bytes differ from the verified result')
    optimizer = torch.load(checkpoint/'optimizer.pt', map_location='cpu', weights_only=True)
    scheduler = torch.load(checkpoint/'scheduler.pt', map_location='cpu', weights_only=True)
    rate = float(spec['lr'])
    if (not optimizer['state'] or scheduler['last_epoch'] != step
            or any(not math.isclose(x, rate, rel_tol=1e-8) for x in scheduler['base_lrs'])):
        raise ValueError('Restored PyTorch optimizer or scheduler is incomplete or uses a different rate')
    with safe_open(checkpoint/'adapter_model.safetensors', framework='pt', device='cpu') as source:
        names = list(source.keys())
        if not names or not all('lora_' in name and torch.isfinite(source.get_tensor(name)).all() for name in names):
            raise ValueError('Saved adapter tensors are missing or invalid')
    lines = [row for row in map(json.loads, (run/'loss.jsonl').read_bytes().splitlines()) if 'loss' in row]
    if [p['global_step'] for p in lines] != list(range(1, step+1)) or not all(math.isfinite(r['loss']) for r in lines):
        raise ValueError('Expected real finite training loss for every planned pilot update')
    schedule = run/'scheduler-witness.json'
    visible = json.loads(schedule.read_bytes()) if schedule.is_file() else None
    if minicpm:
        horizon = spec['horizon']
        images = outcome['pilot']['images_per_step']
        if (state['max_steps'] != horizon or outcome['pilot']['horizon'] != horizon
                or len(images) != step or any(row['draws'] != spec['global_batch'] for row in images)
                or {float(row['step']) for row in optimizer['state'].values()} != {step}):
            raise ValueError('MiniCPM optimizer updates, horizon or input coverage differ')
        visible = dict(horizon=horizon, images_per_step=images, scheduler_base_lr=scheduler['base_lrs'])
    elif spec['horizon'] != step:
        if (visible is None or visible['horizon'] != spec['horizon'] or visible['scheduler'] != 'cosine'
                or not math.isclose(visible['configured_learning_rate'], rate, rel_tol=1e-8)):
            raise ValueError('Expected the unchanged full-length cosine schedule in the bounded pilot')
    value = dict(training_step=outcome['slurm'], step=step, reload_step=os.environ['SLURM_JOB_ID']+'.'+os.environ['SLURM_STEP_ID'],
                 plan_sha256=plan_sha256, checkpoint_files_sha256=hashes, rank_rng_sha256=ranks, adapter_tensors=len(names),
                 optimizer_states=len(optimizer['state']), scheduler_base_lr=scheduler['base_lrs'],
                 scheduler_last_epoch=scheduler['last_epoch'], schedule=visible, losses=lines)
    with work.open('x', encoding='utf-8') as f:
        json.dump(value, f, allow_nan=False)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('project', type=Path)
    parser.add_argument('plan', type=Path)
    parser.add_argument('key', choices=('qwen', 'gemma', 'minicpm'))
    parser.add_argument('output', type=Path)
    a = parser.parse_args()
    if (os.environ.get('SLURM_GPUS_ON_NODE') not in {None, '', '0'}
            or any(os.environ.get(name) not in {None, '', '-1'}
                   for name in ('SLURM_STEP_GPUS','HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES'))):
        raise ValueError('Only a zero-DCU checkpoint reader is in scope')
    spec = json.loads(a.plan.read_bytes())['pilot_jobs'][a.key]
    verify((a.project/spec['run']).resolve(strict=True), spec, digest(a.plan), a.output)


if __name__ == '__main__':
    main()
