"""Train against recording-interleaved Freiburg3 data and measure paired development results."""

from argparse import ArgumentParser
import io
from itertools import zip_longest
import json
import math
import os
from pathlib import Path
import runpy
from time import perf_counter

import numpy as np

from score_vggt_tum_reprojected import checksum, runtime
from score_vggt_tum_saved_head import pinned_state
from train_vggt_fr3_camera_step import cases, score


def training_epoch(root, claim):
    dataset = root / claim['dataset']
    manifest = dataset / 'manifest.jsonl'
    groups = {}
    rows = list(map(json.loads, manifest.read_bytes().splitlines()))
    for index, row in enumerate(rows):
        if row['split'] != 'train':
            continue
        path = dataset / row['file']
        if path.parent != dataset or checksum(path) != row['sha256']:
            raise ValueError('Frozen training sample changed')
        with np.load(io.BytesIO(path.read_bytes()), allow_pickle=False) as record:
            raw = dict(record)
        raw.update(seq_name=row['recording'], ids=[index])
        groups.setdefault(row['recording'], []).append((row, raw))
    recordings = claim.get('expected_training_recordings')
    counts = {key: len(group) for key, group in groups.items()}
    if (recordings is None and sorted(counts.values()) != [12, 12]) or (recordings is not None and counts != recordings):
        raise ValueError('Training recording denominators differ')
    epoch = [item for pair in zip_longest(*(groups[key] for key in sorted(groups))) for item in pair if item is not None]
    repetitions = claim.get('training_epochs', 1)
    if type(repetitions) is not int or repetitions <= 0:
        raise ValueError('Expected a positive integer number of training epochs')
    epoch = epoch * repetitions
    if len(epoch) != claim['expected_optimizer_updates'] or epoch[0][0]['id'] != claim['update_pair']:
        raise ValueError('Optimizer update denominator or first frozen training pair differs')
    return epoch


def checkpoint(torch, model, optimizer, out, claim, step):
    path = out / f'checkpoint-{step}.pt'
    temp = path.with_suffix('.part')
    with temp.open('xb') as stream:
        torch.save(dict(global_step=step, camera_head=model.camera_head.state_dict(), optimizer=optimizer.state_dict(),
                        torch_rng=torch.get_rng_state(), device_rng=torch.cuda.get_rng_state(),
                        optimizer_steps_planned=claim['expected_optimizer_updates'], order='recording-interleaved',
                        manifest_sha256=claim['manifest_sha256'], learning_rate=claim['learning_rate']), stream)
        stream.flush()
        os.fsync(stream.fileno())
    temp.rename(path)
    return dict(name=path.name, bytes=path.stat().st_size, sha256=checksum(path))


def train(root, home, claim, out, epoch, dev, provider):
    from gencuda.backends import vggt_training as native

    torch, module_sha, autocast, sync, model_type, decode = provider
    step = os.environ['SLURM_STEP_ID']
    if not step.isdecimal() or os.environ['SLURM_JOB_ID'] != claim['parent'] or torch.cuda.device_count() != 1:
        raise ValueError('Expected one DCU on the claimed parent allocation')
    torch.manual_seed(claim['seed'])
    scorer = runpy.run_path(str(home / claim['scorer']))
    state = pinned_state(torch, root / claim['weights'], claim['weight_bytes'], claim['weight_sha256'])
    model = model_type(enable_camera=True, enable_point=False, enable_depth=False, enable_track=False)
    missing, extra = model.load_state_dict(state.get('model', state), strict=False)
    del state
    if missing or any(not k.startswith(('point_head.', 'depth_head.', 'track_head.')) for k in extra):
        raise ValueError('Original model does not fit the native camera-only scope')
    if module_sha(model.camera_head) != scorer['BASE_HEAD'] or module_sha(model.aggregator) != scorer['AGGREGATOR']:
        raise ValueError('Original camera or aggregator weights changed')
    model.eval().requires_grad_(False).cuda()
    predictions = []

    def development():
        return [score(torch, model, autocast, decode, scorer['angular_errors'],
                      native._device_batch(native._tensor_batch(torch, raw)), raw['extrinsics']) for _, raw in dev]

    baseline = development()
    model.camera_head.train().requires_grad_(True)
    params = list(model.camera_head.parameters())
    optimizer = torch.optim.AdamW(params, lr=claim['learning_rate'], weight_decay=claim['weight_decay'])
    native._vggt_assert_optimizer_binding(optimizer, params)
    with (out / 'loss.jsonl').open('x', encoding='utf-8') as log:
        for i, (row, raw) in enumerate(epoch, 1):
            optimizer.zero_grad(set_to_none=True)
            batch = native._device_batch(native._tensor_batch(torch, raw))
            sync()
            entered = perf_counter()
            with autocast():
                encodings = model(batch['images'])['pose_enc_list']
                if not all(value.is_cuda and torch.isfinite(value).all() for value in encodings):
                    raise ValueError(f'Invalid camera output at planned update {i}')
                loss = native._camera_loss(torch, encodings, batch)
            if not math.isfinite(float(loss)):
                raise ValueError(f'Nonfinite camera loss at planned update {i}')
            loss.backward()
            grad = float(torch.nn.utils.clip_grad_norm_(params, claim['gradient_clip'], error_if_nonfinite=True))
            if grad <= 0:
                raise ValueError(f'Zero camera gradient at planned update {i}')
            optimizer.step()
            native._vggt_assert_optimizer_state_initialized(optimizer, params)
            sync()
            record = dict(global_step=i, loss=float(loss), gradient_norm=grad, sample=row['id'],
                          step_wall_s=perf_counter()-entered)
            print(json.dumps(record, allow_nan=False), file=log, flush=True)
    final_head = module_sha(model.camera_head)
    if final_head == scorer['BASE_HEAD'] or module_sha(model.aggregator) != scorer['AGGREGATOR']:
        raise ValueError('Training failed the frozen-parameter boundary')
    target = checkpoint(torch, model, optimizer, out, claim, len(epoch))
    model.eval()
    for (row, raw), old, new in zip(dev, baseline, development(), strict=True):
        predictions.append(dict(sequence=row['recording'], frame_ids=raw['ids'], pair_id=row['id'],
                                baseline=old, updated=new, inputs_sha256=row['sha256']))
    raw = out / 'development.jsonl'
    with raw.open('x', encoding='utf-8') as stream:
        for item in predictions:
            print(json.dumps(item, allow_nan=False), file=stream)
    with (out / 'result.json').open('x', encoding='utf-8') as stream:
        json.dump(dict(slurm=claim['parent']+'.'+step, updates=len(epoch), head_sha256=final_head,
                       train_loss_sha256=checksum(out/'loss.jsonl'), development_sha256=checksum(raw),
                       development=scorer['summarize_development'](predictions), checkpoint=target,
                       blind_pairs_consumed=0, peak_allocated_bytes=torch.cuda.max_memory_allocated()), stream, allow_nan=False)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('preflight', 'evaluate'))
    for name in ('project', 'home', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    c = json.loads((args.home/'claim.json').read_bytes())
    if checksum(args.home/c['scorer']) != c['scorer_sha256']:
        raise ValueError('Original development scoring changed')
    _, dev = cases(args.project, c)
    epoch = training_epoch(args.project, c)
    provider = runtime(args.project, c)
    if args.action == 'preflight':
        print(f'VGGT_FR3_EPOCH_READY {len(epoch)}/{len(dev)}')
    else:
        train(args.project, args.home, c, args.output, epoch, dev, provider)


if __name__ == '__main__':
    main()
