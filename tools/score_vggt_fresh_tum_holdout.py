"""Evaluate the original and the frozen VGGT candidate on identical fresh TUM inputs."""

from argparse import ArgumentParser
from collections import Counter
import json
import os
from pathlib import Path
import runpy

import numpy as np

from score_vggt_tum_reprojected import checksum, inputs, runtime
from score_vggt_tum_saved_head import pinned_state


def cohort(project, claim):
    release = project / claim['release']['receipt']
    manifest = release.parent / 'manifest.jsonl'
    if checksum(release) != claim['release']['receipt_sha256'] or checksum(manifest) != claim['release']['manifest_sha256']:
        raise ValueError('Fresh release identity changed')
    receipt = json.loads(release.read_bytes())
    if (receipt['slurm'] != claim['data_step'] or receipt['model_calls'] != 0 or receipt['original_media_overlap'] != 0
            or receipt['report_pins'] != claim['reports'] or receipt['rows_by_recording'] != claim['expected_recordings']):
        raise ValueError('Unexpected fresh cohort or scoring access during data preparation')
    cases = inputs(project, claim)
    expected = {(x['recording'], x['pair']): x['rgb224_sha256'] for x in map(json.loads, manifest.read_bytes().splitlines())}
    actual = {(sequence, i): checksum_rgb for sequence, i, _, _, checksum_rgb in cases}
    if (expected != actual or len(cases) != sum(claim['expected_recordings'].values())
            or Counter(case[0] for case in cases) != claim['expected_recordings']):
        raise ValueError('Frozen independent case set or denominator differs')
    return cases


def predictions(torch, model, autocast, decode, angular_errors, cases):
    for sequence, pair, rgb, truth, digest in cases:
        tensor = torch.from_numpy(rgb.astype(np.float32)).permute(0, 3, 1, 2).div(255).unsqueeze(0).cuda()
        with torch.inference_mode(), autocast():
            pose = model(tensor)['pose_enc']
        error = {'pair_error_deg': None}
        prediction = None
        if tuple(pose.shape) == (1, 2, 9) and pose.is_cuda and torch.isfinite(pose).all():
            transforms, _ = decode(pose.float(), (224, 224), build_intrinsics=False)
            candidate = transforms[0].cpu().numpy()
            if np.isfinite(candidate).all():
                error = angular_errors(candidate, truth)
                prediction = candidate.tolist()
        yield dict(sequence=sequence, frame_ids=[pair], inputs_sha256=digest, score=error, w2c=prediction)


def acceptance(total, by_group, claim):
    def gap(value):
        return value['updated']['development_AUC_at_30'] - value['baseline']['development_AUC_at_30']

    delta = gap(total)
    per_recording = {name: gap(value) for name, value in by_group.items()}
    no_new_failures = all(value['updated']['failed_pairs'] <= value['baseline']['failed_pairs']
                          for value in by_group.values())
    passed = (delta >= claim['required_auc30_improvement'] and no_new_failures
              and all(d >= -claim['maximum_recording_auc30_drop'] for d in per_recording.values()))
    return dict(passed=passed, auc30_change=delta, auc30_change_by_recording=per_recording,
                no_additional_failed_pairs=no_new_failures)


def evaluate(project, home, claim, output, cases, provider):
    torch, module_sha, autocast, _, model_type, decode = provider
    step = os.environ['SLURM_STEP_ID']
    if not step.isdecimal() or os.environ['SLURM_JOB_ID'] != claim['parent'] or torch.cuda.device_count() != 1:
        raise ValueError('Expected the pinned Slurm parent and one DCU')
    scorer = home / claim['scorer']
    if checksum(scorer) != claim['scorer_sha256']:
        raise ValueError('Canonical pose scorer changed')
    methods = runpy.run_path(str(scorer))
    state = pinned_state(torch, project / claim['weights'], claim['weight_bytes'], claim['weight_sha256'])
    model = model_type(enable_camera=True, enable_point=False, enable_depth=False, enable_track=False)
    missing, extra = model.load_state_dict(state.get('model', state), strict=False)
    del state
    if missing or any(not k.startswith(('point_head.', 'depth_head.', 'track_head.')) for k in extra):
        raise ValueError('Native original camera model did not load exactly')
    if module_sha(model.camera_head) != methods['BASE_HEAD'] or module_sha(model.aggregator) != methods['AGGREGATOR']:
        raise ValueError('Original head or frozen aggregator changed')
    model.eval().requires_grad_(False).cuda()
    base = list(predictions(torch, model, autocast, decode, methods['angular_errors'], cases))
    head = claim['candidate']
    state = pinned_state(torch, project / head['path'], head['head_bytes_stat'], head['file_SHA256'])
    if state['global_step'] != head['global_step'] or state['manifest_sha256'] != head['training_manifest_sha256']:
        raise ValueError('Candidate training lineage differs')
    model.camera_head.load_state_dict(state[head['checkpoint_head_key']], strict=True)
    del state
    if module_sha(model.camera_head) != head['module_SHA256']:
        raise ValueError('Candidate head did not load exactly')
    records = output / 'records.jsonl'
    rows = []
    with records.open('x', encoding='utf-8', newline='\n') as stream:
        for old, new in zip(base, predictions(torch, model, autocast, decode, methods['angular_errors'], cases), strict=True):
            keys = ('sequence', 'frame_ids', 'inputs_sha256')
            if any(old[k] != new[k] for k in keys):
                raise ValueError('Paired evaluation input changed')
            row = dict({k: old[k] for k in keys}, baseline=old['score'], updated=new['score'],
                       baseline_w2c=old['w2c'], updated_w2c=new['w2c'])
            rows.append(row)
            print(json.dumps(row, allow_nan=False), file=stream, flush=True)
    if module_sha(model.camera_head) != head['module_SHA256'] or module_sha(model.aggregator) != methods['AGGREGATOR']:
        raise ValueError('Model evaluation altered weights')
    score = methods['summarize_development']
    total = score(rows)
    by_recording = {name: score([row for row in rows if row['sequence'] == name])
                    for name in claim['expected_recordings']}
    with (output / 'result.json').open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(dict(slurm=claim['parent']+'.'+step, evaluation_type='fresh_recording_holdout',
                       optimizer_updates=0, input_pairs=len(rows), release=claim['release'], all=total,
                       by_recording=by_recording, acceptance=acceptance(total, by_recording, claim),
                       candidate_step=head['gpu_step'], records_sha256=checksum(records)), stream, allow_nan=False)
        stream.write('\n')


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('preflight', 'evaluate'))
    for key in ('project', 'home', 'output'):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    claim = json.loads((args.home / 'claim.json').read_bytes())
    cases = cohort(args.project, claim)
    provider = runtime(args.project, claim)
    if args.action == 'preflight':
        print(f'VGGT_FRESH_TUM_READY {len(cases)}')
    else:
        evaluate(args.project, args.home, claim, args.output, cases, provider)


if __name__ == '__main__':
    main()
