"""Train a bounded metric-depth correction around the measured nearest-anchor baseline."""

from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import sys

from vggt_depth_one_update import checked, identity, load_state
from vggt_metric_depth import build_native, completion_head, estimate, load_item, release, training_loss


def training_order(roster, seed, samples):
    groups = defaultdict(list)
    for row, asset in roster:
        groups[asset['group']].append((row, asset))
    ordered = [sorted(items, key=lambda pair: sha256(f'{seed}:{pair[0]["id"]}'.encode()).digest())
               for _, items in sorted(groups.items())]
    sequence = [items[index] for index in range(max(map(len, ordered))) for items in ordered if index < len(items)]
    if not 0 < samples <= len(sequence):
        raise ValueError('Paired research training requires the declared rows without replacement')
    return sequence[:samples]


def order_sha(sequence):
    return sha256(json.dumps([row['id'] for row, _ in sequence], separators=(',', ':')).encode()).hexdigest()


def nearest_features(torch, ndimage, sparse_image, device):
    distances, locations = ndimage.distance_transform_edt(sparse_image == 0, return_indices=True)
    nearest = torch.from_numpy(sparse_image[tuple(locations)])[None, None].to(device)
    normalized = torch.from_numpy(distances.astype('float32'))[None, None].to(device)
    return nearest, normalized.div_(math.hypot(*sparse_image.shape))


def paired_predictions(torch, native, head, project, item, max_correction):
    from scipy import ndimage

    pixels, sparse_host, dense_host = load_item(project, *item)
    device = next(head.parameters()).device
    rgb = torch.from_numpy(pixels).permute(2, 0, 1)[None].to(device, dtype=torch.float32) / 255
    sparse = torch.from_numpy(sparse_host)[None, None].to(device)
    dense = torch.from_numpy(dense_host)[None, None].to(device)
    nearest, distance = nearest_features(torch, ndimage, sparse_host, device)
    # The VGGT path uses its original metric calibration; this frozen value is only a feature.
    _, prior = estimate(torch, native, lambda channels: torch.zeros_like(channels[:, :1]), rgb, sparse)
    features = torch.cat((rgb, torch.log1p(nearest), torch.log1p(prior), distance), dim=1)
    missing = (sparse == 0)
    estimate_m = nearest + max_correction * torch.tanh(head(features))
    fixed = torch.where(missing, estimate_m.clamp_min(1 / 5000), sparse)
    if not torch.equal(fixed[~missing], sparse[~missing]):
        raise ValueError('A measured sparse anchor changed')
    return sparse, dense, {'nearest': nearest, 'frozen_dpt': prior, 'guided_nearest': fixed}


def errors(torch, prediction, dense, missing):
    delta = prediction[missing] - dense[missing]
    if delta.numel() == 0 or not torch.isfinite(delta).all():
        raise ValueError('Missing or nonfinite pixels in a fixed development row')
    return {'n': delta.numel(), 'absolute_sum_m': delta.abs().sum().item(),
            'squared_sum_m2': delta.square().sum().item()}


def aggregate(rows, expected_ids):
    if [row['id'] for row in rows] != expected_ids:
        raise ValueError('Development result is missing or reorders a frozen row')
    if not rows or any(row.get('error') for row in rows):
        return {'complete': False, 'failed_rows': sum(bool(row.get('error')) for row in rows),
                'requested_rows': len(expected_ids)}
    names = ('nearest', 'frozen_dpt', 'guided_nearest')
    if any(len({row['arms'][name]['n'] for name in names}) != 1 for row in rows):
        raise ValueError('Paired arms do not have equal valid-pixel denominators')
    scores = {}
    for name in names:
        parts = [row['arms'][name] for row in rows]
        n = sum(part['n'] for part in parts)
        scores[name] = {'n': n, 'mae_m': sum(part['absolute_sum_m'] for part in parts) / n,
                        'rmse_m': math.sqrt(sum(part['squared_sum_m2'] for part in parts) / n)}
    candidate = scores['guided_nearest']
    comparisons = {name: {metric: candidate[metric] / control[metric] - 1 if control[metric] > 0 else None
                          for metric in ('mae_m', 'rmse_m')}
                   for name, control in scores.items() if name != 'guided_nearest'}
    return {'complete': True, 'failed_rows': 0, 'requested_rows': len(expected_ids),
            'unique_source_frames': len({row['source_frame'] for row in rows}), 'metrics': scores,
            'relative_change': comparisons}


def append(path, row):
    with path.open('a', encoding='utf-8', newline='\n') as stream:
        stream.write(json.dumps(row, allow_nan=False, sort_keys=True) + '\n')
        stream.flush()


def validate(project, claim):
    if claim['case'] != 'vggt-tum-nearest-anchored-residual-r1' or claim['scope'] != 'research_train_dev_only':
        raise ValueError('Unexpected metric-depth training scope')
    if claim['updates'] != 128 or claim['batch'] != 4:
        raise ValueError('The first and resumed loops must retain their shared declared dose')
    receipt = project / claim['one_update_evidence']['result']
    original = json.loads(checked(receipt, claim['one_update_evidence']['result_sha256']).read_bytes())
    if original['optimizer_updates'] != 1 or original['step'] != claim['one_update_evidence']['step']:
        raise ValueError('Original one-update qualification differs')
    readback = project / claim['one_update_evidence']['readback']
    verified = json.loads(checked(readback, claim['one_update_evidence']['readback_sha256']).read_bytes())
    if (verified['source_step'] != original['step'] or verified['restored_optimizer_step'] != 1
            or verified['checkpoint_sha256'] != original['checkpoint_sha256']):
        raise ValueError('Independent original checkpoint readback differs')
    data, published = release(project, claim['dataset'], claim['dataset_sha256'])
    if len(data['dev']) != 720 or published['formal_training_authorized'] is not False:
        raise ValueError('Unexpected development cohort or data scope')
    schedule = training_order(data['train'], claim['seed'], claim['batch'] * claim['updates'])
    if order_sha(schedule) != claim['training_order_sha256']:
        raise ValueError('Training draw order does not match the frozen schedule')
    development = [data['dev'][idx] for idx in claim['development_indices']]
    if order_sha(development) != claim['development_order_sha256']:
        raise ValueError('Development order changed')
    if len(development) != 72 or len({asset['parent_frame'] for _, asset in development}) != 36:
        raise ValueError('Development must retain both sparse masks from each fixed frame')
    return schedule, development


def gpu(project, case, digest, output, resume_receipt, resume_sha):
    import torch

    if torch.cuda.device_count() != 1 or torch.version.hip != case['hip'] or torch.version.cuda:
        raise ValueError('Expected the one-DCU DTK training environment')
    schedule, development = validate(project, case)
    output.mkdir(mode=0o700)
    upstream = project / case['upstream']
    for name, pin in case['provider'].items():
        checked(upstream / 'vggt' / name, pin)
    sys.path.insert(0, str(upstream))
    from vggt.models.vggt import VGGT

    torch.manual_seed(case['seed'])
    native = build_native(torch, VGGT, load_state, project / case['weights'], case['weight_bytes'],
                          case['weight_sha256']).cuda()
    head = completion_head(torch).cuda()
    optimizer = torch.optim.AdamW(head.parameters(), lr=case['lr'])
    start, finish = 0, case['first_updates']
    if resume_receipt is not None:
        value = json.loads(checked(resume_receipt, resume_sha).read_bytes())
        development_result = value['development']
        if not development_result['complete']:
            raise ValueError('Do not resume an incomplete paired development evaluation')
        relative = development_result['relative_change']['nearest']
        if all(relative[key] is not None and relative[key] > .01 for key in ('mae_m', 'rmse_m')):
            raise ValueError('Both paired development errors regressed above the registered resume threshold')
        path = resume_receipt.parent / f'checkpoint-{finish}.pt'
        state = torch.load(checked(path, value['checkpoint_sha256']), map_location='cpu', weights_only=True)
        if (value['optimizer_updates'] != finish or value['claim_sha256'] != digest or state['global_step'] != finish
                or state['order_sha256'] != case['training_order_sha256']
                or state['next_cursor'] != finish * case['batch']):
            raise ValueError('The original CP32 or cursor does not bind the resumed schedule')
        head.load_state_dict(state['head'], strict=True)
        optimizer.load_state_dict(state['optimizer'])
        if not optimizer.state or any(int(item['step']) != finish for item in optimizer.state.values()):
            raise ValueError('Independent process restored a different optimizer step')
        torch.set_rng_state(state['cpu_rng'])
        torch.cuda.set_rng_state(state['device_rng'])
        start, finish = finish, case['updates']
    progress = output / 'loss.jsonl'
    for step in range(start, finish):
        optimizer.zero_grad(set_to_none=True)
        losses, selected = [], schedule[step * case['batch']:(step + 1) * case['batch']]
        if len(selected) != case['batch']:
            raise ValueError('Missing a frozen training frame')
        for item in selected:
            sparse, target, arms = paired_predictions(torch, native, head, project, item, case['max_correction_m'])
            if step == 0 and not torch.equal(arms['nearest'], arms['guided_nearest']):
                raise ValueError('Zero initialization must exactly reproduce nearest interpolation')
            loss = training_loss(torch, arms['guided_nearest'], sparse, target)
            if not bool(loss.isfinite()):
                raise ValueError('Nonfinite supervised residual loss')
            (loss / len(selected)).backward()
            losses.append(float(loss))
        grad = torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0, error_if_nonfinite=True)
        if not grad > 0 or any(value.grad is not None for value in native.parameters()):
            raise ValueError('No residual gradient or frozen VGGT accumulated a gradient')
        before = [parameter.detach().clone() for parameter in head.parameters()]
        optimizer.step()
        delta = sum((parameter.detach() - prior).float().square().sum().item()
                    for parameter, prior in zip(head.parameters(), before, strict=True)) ** .5
        if not math.isfinite(delta) or delta <= 0:
            raise ValueError('Optimizer did not make a finite nonzero residual-head update')
        append(progress, {'global_step': step + 1, 'loss': sum(losses) / len(losses), 'gradient_norm': float(grad),
                          'parameter_delta_l2': delta, 'batch_sha256': order_sha(selected)})
    path = output / f'checkpoint-{finish}.pt'
    torch.save({'head': head.state_dict(), 'optimizer': optimizer.state_dict(), 'cpu_rng': torch.get_rng_state(),
                'device_rng': torch.cuda.get_rng_state(), 'global_step': finish, 'next_cursor': finish * case['batch'],
                'order_sha256': case['training_order_sha256']}, path)
    scores = output / 'development.jsonl'
    paired = []
    with torch.no_grad():
        for item in development:
            result = {'id': item[0]['id'], 'source_frame': item[1]['parent_frame']}
            try:
                sparse, target, arms = paired_predictions(torch, native, head, project, item, case['max_correction_m'])
                held = torch.isfinite(target) & (target > 0) & (sparse == 0)
                result['arms'] = {name: errors(torch, value, target, held) for name, value in arms.items()}
            except (OSError, ValueError) as error:
                result['error'] = {'type': type(error).__name__, 'reason': str(error)}
            paired.append(result)
            append(scores, result)
    report = {'step': f'{os.environ["SLURM_JOB_ID"]}.{os.environ["SLURM_STEP_ID"]}', 'claim_sha256': digest,
              'started_from_update': start,
              'optimizer_updates': finish, 'checkpoint_sha256': identity(path), 'score_rows': len(development),
              'score_sha256': identity(scores), 'development': aggregate(paired, [item[0]['id'] for item in development]),
              'test_targets_read': False}
    append(output / 'train-result.json', report)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('project', type=Path)
    parser.add_argument('claim', type=Path)
    parser.add_argument('--sha256', required=True)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--resume-receipt', type=Path)
    parser.add_argument('--resume-sha256')
    args = parser.parse_args()
    claim = json.loads(checked(args.claim, args.sha256).read_bytes())
    project = args.project.resolve(strict=True)
    if (args.resume_receipt is None) != (args.resume_sha256 is None) or (args.output is None and args.resume_receipt):
        parser.error('A resumed execution requires an output, the original report and its SHA-256')
    if args.output is None:
        train, dev = validate(project, claim)
        print(json.dumps(dict(train_rows=len(train), development=len(dev), draw_order_sha256=order_sha(train),
                              development_sha256=order_sha(dev), no_gpu_initialized=True, test_targets_read=False)))
        return
    if not args.output.parent.resolve(strict=True).is_relative_to(project):
        raise ValueError('Expected a fresh output on shared project storage')
    gpu(project, claim, args.sha256, args.output, args.resume_receipt, args.resume_sha256)


if __name__ == '__main__':
    main()
