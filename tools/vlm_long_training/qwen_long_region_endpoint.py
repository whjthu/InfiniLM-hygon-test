"""Score the final Qwen adapter on the full frozen grid, reusing the completed bare-arm predictions."""

from argparse import ArgumentParser
import json
import os
from pathlib import Path
import shlex
import socket
import subprocess
import time

from complete_qwen_textocr_holdout import frozen_inputs, preserved_predictions
from qwen_textocr_eval import (digest, emit, frozen_checkpoint, load_engine, pin, placement, prompts, rank_config,
                               read, worker_device, write_predictions)
from textocr_score import read_index, report


def terminal(step):
    result = subprocess.check_output(['sacct','-nP','-j',step,'-o','JobIDRaw,State,ExitCode'],text=True,timeout=20)
    if [r for r in result.splitlines() if r.startswith(step+'|')] != [step+'|COMPLETED|0:0']:
        raise ValueError(f'Exact Slurm step has not exited successfully: {step}')


def adapter_worker(project, config, runtime):
    from swift.infer_engine import AdapterRequest

    rank, local, world, out = rank_config(project, config)
    device, pci = worker_device(local, runtime)
    cp = frozen_checkpoint(project, config)
    all_rows = prompts(project, config)
    groups = sorted({key.split(':')[0] for key in all_rows})
    assigned = set(groups[rank::world])
    rows = [value for key, value in all_rows.items() if key.split(':')[0] in assigned]
    engine, options = load_engine(project/config['model'], device, config['max_new_tokens'])
    path = out/'adapter.jsonl'
    write_predictions(path, rows, engine, options, AdapterRequest(name='textocr_eval', path=str(cp)))
    emit(out/'receipt.json', dict(rank=rank, host=socket.gethostname().split('.')[0], pci=pci,
                                  planned=len(rows), slurm=config['parent']+'.'+os.environ['SLURM_STEP_ID'],
                                  predictions_sha256=digest(path)))


def grade(project, config, inputs, base):
    destination = project/config['output']
    groups = sorted({key.split(':')[0] for key in inputs})
    seen, steps, merged, receipts = set(), set(), {}, {}
    for rank in range(config['cards']):
        shard = destination/f'rank-{rank:04d}'
        path = shard/'receipt.json'
        receipt = read(path)
        device = receipt['host'], receipt['pci']
        assigned = set(groups[rank::config['cards']])
        expected = {key for key in inputs if key.split(':')[0] in assigned}
        values = read_index(pin(shard/'adapter.jsonl', receipt['predictions_sha256']))
        if (receipt['rank'] != rank or receipt['planned'] != len(expected) or device in seen
                or device[0] not in config['nodes'] or set(values) != expected or merged.keys() & values.keys()):
            raise ValueError('Final regional prediction coverage or device identity differs')
        seen.add(device)
        merged.update(values)
        steps.add(receipt['slurm'])
        receipts[str(rank)] = digest(path)
    step, = steps
    deadline = time.monotonic()+45
    while True:
        try:
            terminal(step)
            break
        except ValueError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(2)
    gold = read_index(pin(project/config['data']/'blind/dev-gold.jsonl', config['gold_sha256']))
    if any(set(rows) != set(inputs) for rows in (gold, base, merged)):
        raise ValueError('All original regional samples must be scored exactly once per arm')
    outcome = report(gold, base, merged)
    emit(destination/'result.json', dict(outcome, slurm=step, training_step=config['training_step'],
                                           heldout_regions=len(inputs), retained_base_rows=len(base),
                                           original_cp960_reference=config['prior_cp960'], shards=receipts))


def submit(project, home, config, runtime_path, runtime, claim_path):
    from dispatch_domain_training_batch import admit, command

    terminal(config['training_step'])
    frozen_checkpoint(project, config)
    for path, expected in config['source_files'].items():
        pin(home/path, expected)
    references = read(pin(project/config['prior_scope']['path'], config['prior_scope']['sha256']))
    original, _, coverage = frozen_inputs(project, references)
    inputs = prompts(project, config)
    if (original['prompts_sha256'], original['gold_sha256'], original['max_new_tokens']) != (
            config['prompts_sha256'], config['gold_sha256'], config['max_new_tokens']):
        raise ValueError('Regional prompt, gold or decoding budget changed')
    base = preserved_predictions(project, original, coverage, inputs)['base']
    if set(base) != set(inputs):
        raise ValueError('Sealed bare predictions do not cover the entire regional holdout')
    for name, expected in config['model_pins'].items():
        pin(project/config['model']/name, expected)
    pin(project/config['prior_cp960']['path'], config['prior_cp960']['sha256'])
    parent, nodes = config['parent'], config['nodes']
    prior = command('sacct','-nP','-S',config['accounting_start'],'-j',parent,'-o','JobIDRaw,JobName%100')
    if any(line.split('|')[-1].strip() == config['label'] for line in prior.splitlines()):
        raise ValueError('Regional final evaluation already has original Slurm accounting')
    admit(home, config)
    placement(config)
    out = project/config['output']
    out.mkdir(mode=0o700)
    binds = [f'{project}:{project}:ro',f'{out}:{out}:rw','/opt/hyhal:/opt/hyhal:ro']
    binds += [f'{src}:{dst}:ro' for src,dst in runtime['bind_ro'].items()]
    env = ['PYTHONPATH='+':'.join(runtime['pythonpath']),'PYTHONNOUSERSITE=1','HF_HUB_OFFLINE=1',
           'TRANSFORMERS_OFFLINE=1','OMP_NUM_THREADS=1']
    worker = ['env',*env,'python3','-B',str(Path(__file__).resolve()),'worker',str(project),str(home),str(claim_path),str(runtime_path)]
    args = ['srun',f'--jobid={parent}',f"--job-name={config['label']}",'--exact','--exclusive','--immediate=30',
            f'--nodes={len(nodes)}',f"--nodelist={','.join(nodes)}",f"--ntasks={config['cards']}",
            '--ntasks-per-node=8','--gres=dcu:8','--mem=224000M','--kill-on-bad-exit=0',f"--time={config['minutes']}",
            runtime['apptainer'],'exec','--rocm','--no-home','--bind',','.join(binds),runtime['container'],'/bin/bash','-c',
            'set -e; source /opt/dtk/env.sh; exec '+shlex.join(worker)]
    emit(out/'intent.json',dict(argv=args,retained_base_rows=len(base),claims_sha256=digest(claim_path)))
    subprocess.run(args,check=True)
    grade(project,config,inputs,base)


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('submit','worker'))
    for name in ('project','home','claim','runtime'):
        parser.add_argument(name,type=Path)
    a=parser.parse_args()
    config=read(a.claim)
    runtime=read(pin(a.runtime,config['runtime_sha256']))
    if a.action=='worker':
        adapter_worker(a.project,config,runtime)
    else:
        submit(a.project,a.home,config,a.runtime,runtime,a.claim)


if __name__=='__main__':
    main()
