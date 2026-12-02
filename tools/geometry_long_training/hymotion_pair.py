"""Continue the original native HY-Motion CP1 twice with one optimizer-rate difference."""

import argparse
from hashlib import sha256
from importlib import import_module
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
from types import ModuleType


NATIVE = 1e-4
HALF = 5e-5
ORIGINAL = '1103606.6352'
ORIGINAL_PAIR_SHA = 'c73d5a7133b9502b3fb61c0c399958d8aaa5a5262c6abc967fd81969a9366970'
ORIGINAL_WORKER_FILES = {
    'paired_worker.py': '9eb7905517a4cecb9639deb977e83e9294470dd3dff5db412ea2ccbcd8bd826e',
    'pair_contract.py': '176f37c8d2487b61279db41d48906ed749239e88c7c39e074b4ce40eecceeaa6',
}
FRAME = re.compile(r'[0-9]+\.[0-9]+')


def need(ok, message):
    if not ok:
        raise ValueError(message)


def selected(args):
    for name, expected in ORIGINAL_WORKER_FILES.items():
        need(sha256((args.pair_code / name).read_bytes()).hexdigest() == expected,
             'Original native pair worker or boundary verifier changed')
    sys.path.insert(0, str(args.pair_code))
    import paired_worker
    return paired_worker


def bind(root, partner):
    contract = partner.compare(root, ORIGINAL)
    outcome = root / 'pair-result.json'
    need(partner.digest(outcome) == ORIGINAL_PAIR_SHA and json.loads(outcome.read_bytes()) == dict(contract, error=None),
         'Exact original successful pair receipt changed')
    need(contract['recovered_exactly'] and contract['actual_updates'] == 3, 'Original pair is not exactly recovered')
    continuous = partner.arm(root, 'continuous', ORIGINAL)
    source = continuous['checkpoints']['1']
    return dict(cp1=continuous['files']['checkpoint-1/state.pt'], native_cp2=continuous['files']['checkpoint-2/state.pt'],
                source=source, expected=continuous['records'][1], native=continuous['checkpoints']['2'])


def bind_step_rate(optimizer, rate, witness):
    need(rate in (NATIVE, HALF) and len(optimizer.param_groups) == 1, 'Unexpected optimizer rate or group count')

    def before(obj, _args, _kwargs):
        group, = obj.param_groups
        need(not witness and group['lr'] == NATIVE, 'Expected one original optimizer step and rate')
        group['lr'] = rate
        witness.append(dict(actual_optimizer_lr=group['lr'], old_lr=NATIVE, returned=False))

    def after(obj, _args, _kwargs):
        group, = obj.param_groups
        need(len(witness) == 1 and not witness[0]['returned'] and group['lr'] == rate,
             'AdamW rate changed inside the step')
        group['lr'] = NATIVE
        witness[0]['returned'] = True

    return optimizer.register_step_pre_hook(before), optimizer.register_step_post_hook(after)


def canonical_adapter(state, canonical_name):
    mapped = {}
    for name, value in state.items():
        name = canonical_name(name)
        need(name not in mapped, 'Checkpoint adapter names collide after native wrapper removal')
        mapped[name] = value
    need(bool(mapped), 'Checkpoint contains no trainable adapter tensors')
    return mapped


def journal_adapter_sha256(canonical):
    """Match the native _adapter_sha name/shape/float32-byte framing."""
    digest = sha256()
    for name, tensor in sorted(canonical.items()):
        value = tensor.detach().float().cpu().contiguous()
        digest.update(name.encode('utf-8'))
        digest.update(str(tuple(value.shape)).encode('ascii'))
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def publication_binding(backend, pair, source, folder, bindings, record):
    from safetensors.torch import load_file

    cp1 = source / 'continuous/checkpoint-1/state.pt'
    cp2 = folder / 'checkpoint-2/state.pt'
    adapter = folder / 'adapter-final.safetensors'
    cp1_sha = pair.digest(cp1)
    cp2_sha = pair.digest(cp2)
    export_sha = pair.digest(adapter)
    payload = backend.hy_resume.load_checkpoint(cp2)
    final = pair.checkpoint(backend, payload, 2)
    canonical = canonical_adapter(payload['state']['trainable'], backend._adapter_parameter_name)
    expected = journal_adapter_sha256(canonical)
    exported = load_file(str(adapter), device='cpu')
    tree = backend.hy_resume.tree_sha256
    from_checkpoint, from_export = tree(canonical), tree(exported)
    need(pair.digest(cp2) == cp2_sha and pair.digest(adapter) == export_sha, 'Final artifacts changed during CPU inspection')
    report = dict(original_cp1_expected_sha256=bindings['cp1'], original_cp1_read_sha256=cp1_sha,
        original_cp1_unchanged=cp1_sha == bindings['cp1'], cp2_file_sha256=cp2_sha,
        cp2_native_resume_tree_sha256=final['adapter_SHA256'], cp2_canonical_journal_sha256=expected,
        output_journal_sha256=record['adapter_after'], journal_matches_cp2=expected == record['adapter_after'],
        cp2_canonical_tensor_tree_sha256=from_checkpoint, export_tensor_tree_sha256=from_export,
        export_matches_cp2=from_checkpoint == from_export, export_file_sha256=export_sha,
        native_tensor_count=len(canonical), export_tensor_count=len(exported))
    return final, report


def compare(source, a, b):
    need(a['pid'] != b['pid'] and a['step'] == b['step'] and a['step'] != ORIGINAL
         and bool(FRAME.fullmatch(a['step'])), 'Missing separate processes on one new Slurm step')
    for item, rate in ((a, NATIVE), (b, HALF)):
        row = item['record']
        need(item['restored'] == source['source'] and item['cp1_sha256'] == source['cp1'] and row['global_step'] == 2
             and row['applied_lr'] == rate and row['sample_id'] == source['expected']['sample_id']
             and row['AdamW_optimizer_step_returned'] is True and row['grad_norm'] > 0
             and all(math.isfinite(row[f]) for f in ('loss', 'grad_norm'))
             and row['adapter_before'] == source['expected']['adapter_before']
             and row['adapter_after'] != row['adapter_before']
             and row['operand_SHA256'] == source['expected']['operand_SHA256'], 'Resumed step does not match original CP1')
        binding = item['publication_binding']
        need(all(binding[key] is True for key in ('original_cp1_unchanged', 'journal_matches_cp2', 'export_matches_cp2'))
             and binding['cp2_native_resume_tree_sha256'] == item['checkpoint']['adapter_SHA256']
             and binding['cp2_canonical_journal_sha256'] == row['adapter_after']
             and binding['cp2_file_sha256'] == item['checkpoint_sha256']
             and binding['export_file_sha256'] == item['adapter_sha256'], 'Publication identity does not match the verified arm')
    need(a['checkpoint'] == source['native'], 'Nominal rate failed to reproduce the original logical CP2')
    keys = ['optimizer_SHA256', 'RNG_SHA256', 'contract_SHA256', 'global_step', 'next_global_step',
            'next_data_cursor', 'next_data_epoch']
    need(all(a['checkpoint'][field] == b['checkpoint'][field] for field in keys)
         and a['checkpoint']['adapter_SHA256'] != b['checkpoint']['adapter_SHA256'],
         'An effect beyond adapter weights changed, or the changed rate did not alter the result')
    need(all(abs(a['record'][field] - b['record'][field]) <= 1e-6 for field in ('loss', 'grad_norm')),
         'Rate comparison changed the pre-update loss or gradient')
    return dict(case='hymotion-b10-real-adamw-rate-control', origin=ORIGINAL, step=a['step'],
                optimizer_updates=2, cp1_sha256=source['cp1'], original_native_cp2_sha256=source['native_cp2'],
                native_cp2_reproduced=True, changed_adapter=True, independent_domain_effect_verified=False,
                arms=dict(native=a, half=b))


def arm(args, pair, bindings):
    import torch

    original = pair.original_worker()
    step = pair.assigned_step()
    need(step != ORIGINAL and torch.version.hip == '6.3.26113' and torch.cuda.device_count() == 1
         and not os.environ.get('TORCH_FORCE_WEIGHTS_ONLY_LOAD'), 'Exact new HY-Motion device runtime is required')
    need(original.digest(args.input_manifest) == pair.CACHE
         and original.digest(args.weights / 'HY-Motion-1.0/config.yml') == original.MODEL_CONFIG_SHA,
         'Original B10 cache or publisher configuration changed')
    # Keep the exact original backend bytes in the checkpoint's strict contract.
    source = pair.instrument(original.seal_backend((args.framework / original.BACKEND).read_bytes()))
    projection = args.output / (args.action + '-backend.py')
    with projection.open('xb') as handle:
        handle.write(source)
    sys.path.insert(0, str(args.framework))
    module = ModuleType('gencuda.backends._hymotion_rate_pair')
    module.__file__ = str(projection)
    module.__package__ = 'gencuda.backends'
    module.load_publisher_pipeline = original.load_publisher_pipeline
    sys.modules[module.__name__] = module
    exec(compile(source, str(projection), 'exec'), vars(module))
    cp1 = args.original / 'continuous/checkpoint-1/state.pt'
    recipe = original.recipe(args.input_manifest, args.qwen, args.clip)
    recipe.update(max_steps=2, checkpoint_steps=[1, 2], resume_from_checkpoint=str(cp1))
    restored, witness, hooks = [], [], []
    rate = NATIVE if args.action == 'native' else HALF
    previous = module._assert_hy_motion_full_restored_boundary

    def observe(payload, contract, model, optimizer, progress):
        previous(payload, contract, model, optimizer, progress)
        need(not restored, 'Native CP1 was restored more than once')
        restored.append(pair.checkpoint(module, payload, 1))
        need(type(optimizer) is torch.optim.AdamW, 'Unexpected native optimizer class')
        hooks.extend(bind_step_rate(optimizer, rate, witness))

    module._assert_hy_motion_full_restored_boundary = observe
    folder = args.output / args.action
    try:
        result = module.run_hy_motion_training(args.weights, recipe, folder, args.source)
    finally:
        for hook in hooks:
            hook.remove()
    metrics = result['metrics']
    rows = (folder / 'steps.ndjson').read_text(encoding='utf-8').splitlines()
    need(len(rows) == metrics['measurement_steps'] == len(restored) == len(witness) == 1
         and witness[0] == dict(actual_optimizer_lr=rate, old_lr=NATIVE, returned=True),
         'One resumed AdamW update at the requested rate required')
    record, = map(json.loads, rows)
    need(record['applied_lr'] == NATIVE, 'Old native journal no longer records the original configured rate')
    record.update(configured_lr=record['applied_lr'], applied_lr=witness[0]['actual_optimizer_lr'])
    need(metrics['adapter_sha_after'] == record['adapter_after'], 'Live native journal and summary adapter digests differ')
    final, publication = publication_binding(module, pair, args.original, folder, bindings, record)
    pair.exclusive(folder / 'publication-binding.json', publication)
    need(publication['original_cp1_unchanged'], 'Original CP1 file SHA changed across the resumed update')
    need(publication['journal_matches_cp2'], 'Canonical adapter journal SHA does not match saved CP2')
    need(publication['export_matches_cp2'], 'Exported adapter tensors do not match canonical CP2 tensors')
    pair.exclusive(folder / 'receipt.json', dict(pid=os.getpid(), step=step, restored=restored[0],
        cp1_sha256=bindings['cp1'], checkpoint=final, record=record, checkpoint_sha256=publication['cp2_file_sha256'],
        adapter_sha256=publication['export_file_sha256'], publication_binding=publication,
        backend_sha256=sha256(source).hexdigest()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('bind', 'pair', 'native', 'half', 'verify', 'diagnose-native'))
    for key in ('pair-code', 'original'):
        parser.add_argument('--' + key, type=Path, required=True)
    keys = ('framework', 'source', 'weights', 'qwen', 'clip', 'input-manifest', 'output')
    for key in keys:
        parser.add_argument('--' + key, type=Path)
    args = parser.parse_args()
    pair = selected(args)
    source = bind(args.original, pair)
    if args.action == 'bind':
        print(json.dumps(source, sort_keys=True, allow_nan=False))
        return
    if not args.output:
        parser.error('The selected action requires --output')
    if args.action == 'diagnose-native':
        if not args.framework:
            parser.error('The diagnosis requires --framework for the original native checkpoint loader')
        original = pair.original_worker()
        need(original.digest(args.framework / original.BACKEND) == original.BACKEND_SHA, 'Native loader code has changed')
        sys.path.insert(0, str(args.framework))
        backend = import_module('gencuda.backends.hy_motion_training')
        folder = args.output / 'native'
        record, = map(json.loads, (folder / 'steps.ndjson').read_text(encoding='utf-8').splitlines())
        need(record['global_step'] == 2 and record['AdamW_optimizer_step_returned'] is True
             and record['applied_lr'] == NATIVE and record['operand_SHA256'] == source['expected']['operand_SHA256'],
             'Expected one independently readable original-rate step from frozen CP1')
        final, publication = publication_binding(backend, pair, args.original, folder, source, record)
        print(json.dumps(dict(optimizer_updates=1, native_cp2_matches_original=final == source['native'],
                              publication_binding=publication), sort_keys=True, allow_nan=False))
        return
    if args.action in ('native','half'):
        arm(args, pair, source)
        return
    if args.action == 'pair':
        need(all(getattr(args, key.replace('-', '_')) for key in keys), 'Missing frozen training paths')
        args.output.mkdir(mode=0o700)
        argv = [part for key in ('pair-code', 'original', *keys) for part in (
            '--' + key, str(getattr(args, key.replace('-', '_'))))]
        for kind in ('native', 'half'):
            subprocess.run([sys.executable, '-B', str(Path(__file__).resolve()), kind, *argv], check=True)
    a, b = (json.loads((args.output / kind / 'receipt.json').read_bytes()) for kind in ('native','half'))
    report = compare(source, a, b)
    for kind, item in report['arms'].items():
        need(pair.digest(args.output / kind / 'checkpoint-2/state.pt') == item['checkpoint_sha256']
             and pair.digest(args.output / kind / 'adapter-final.safetensors') == item['adapter_sha256'],
             'Real native checkpoint or exported adapter differs from the receipt')
    output = args.output / ('verify.json' if args.action == 'verify' else 'pair-result.json')
    pair.exclusive(output, report)
    print(json.dumps(report, sort_keys=True, allow_nan=False))


if __name__ == '__main__':
    main()
