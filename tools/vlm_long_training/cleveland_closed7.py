"""Gemma 3 next-token classification on a sealed Cleveland seven-label cohort."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from importlib.metadata import version
import json
from math import exp, isfinite
import os
from pathlib import Path
import sys


CLASSES = ('ceramic', 'drawing', 'painting', 'photograph', 'print', 'sculpture', 'textile')
LETTERS = 'ABCDEFG'
ARMS = ('baseline', 'candidate')


def pinned(path, digest):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError(f'Frozen file changed: {path.name}')
    return raw


def prompts(project, config):
    spec = config['prompts']
    raw = pinned(project / spec['path'], spec['sha256'])
    doc = json.loads(raw)
    if doc['schema'] != 'cleveland.closed7/v1' or len(doc['prompts']) != config['rows']:
        raise ValueError('Expected the complete answer-free seven-label prompts')
    found = set()
    for row in doc['prompts']:
        key = row['question_id']
        if key in found or set(row) != {'question_id', 'question', 'choices', 'media'} or sorted(row['choices']) != list(CLASSES):
            raise ValueError('Invalid or duplicate answer-free case')
        found.add(key)
        expected = 'Identify the type of artwork in this image. Answer with one letter only.\n' + '\n'.join(
            f'{letter}. {name}' for letter, name in zip(LETTERS, row['choices'], strict=True))
        if row['question'] != expected:
            raise ValueError('Closed classification prompt differs from the agreed option list')
        path = (project / row['media']['path']).resolve(strict=True)
        if not path.is_relative_to(project) or path.name != row['media']['sha256']+'.jpg':
            raise ValueError('Prompt media lacks a shared content address')
    return doc['prompts']


def letter_ids(tokenizer):
    result = []
    for choice in LETTERS:
        ids = tokenizer.encode(choice, add_special_tokens=False)
        if (len(ids) != 1 or ids[0] in tokenizer.all_special_ids
                or tokenizer.decode(ids, skip_special_tokens=False).strip() != choice):
            raise ValueError(f'Gemma does not encode {choice} as exactly one ordinary token')
        result.append(ids[0])
    if len(set(result)) != len(LETTERS):
        raise ValueError('Choice token IDs must be distinct')
    return result


def winner(log_probabilities):
    if len(log_probabilities) != len(LETTERS) or not all(isinstance(x, (int, float)) and isfinite(x) for x in log_probabilities):
        raise ValueError('Expected seven finite conditional log probabilities')
    if max(log_probabilities) > 1e-6 or abs(sum(exp(value) for value in log_probabilities)-1.0) > 1e-5:
        raise ValueError('The seven constrained probabilities do not sum to one')
    peak = max(log_probabilities)
    if log_probabilities.count(peak) != 1:
        return None
    return log_probabilities.index(peak)


def provider(project, config):
    runtime = json.loads(pinned(project / config['runtime']['path'], config['runtime']['sha256']))
    model = Path(runtime['model']).resolve(strict=True)
    if not model.is_relative_to(project):
        raise ValueError('Base path must be within the admitted project')
    for name, expected in config['package_versions'].items():
        if version(name) != expected:
            raise ValueError(f'Pinned native package differs: {name}')
    from transformers import AutoProcessor
    processor = AutoProcessor.from_pretrained(str(model), local_files_only=True)
    return model, processor, letter_ids(processor.tokenizer)


def encode(processor, row, project, limit):
    from io import BytesIO
    from PIL import Image, ImageOps
    data = pinned(project / row['media']['path'], row['media']['sha256'])
    with Image.open(BytesIO(data)) as source:
        image = ImageOps.exif_transpose(source).convert('RGB')
    messages = [{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': row['question']}]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    batch = processor(text=text, images=image, return_tensors='pt', do_pan_and_scan=False)
    if (batch['input_ids'].ndim != 2 or batch['input_ids'].shape[0] != 1 or not 1 <= batch['input_ids'].shape[1] <= limit
            or batch.get('pixel_values') is None or batch['pixel_values'].shape[0] != 1
            or not bool((batch['attention_mask'] == 1).all())):
        raise ValueError('Expected a single fully observed, untruncated image prompt')
    return batch


def input_digest(batch):
    import torch
    ctx = sha256()
    for name, tensor in sorted(batch.items()):
        ctx.update(json.dumps([name, str(tensor.dtype), list(tensor.shape)], separators=(',', ':')).encode())
        ctx.update(tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return ctx.hexdigest()


def check_base(model, config):
    base = config['baseline']
    rows = sorted(base['model_files'].items())
    actual = sha256(json.dumps(rows, separators=(',', ':')).encode()).hexdigest()
    if actual != base['checkpoint_sha256']:
        raise ValueError('Baseline identity and file list differ')
    for name, expected in rows:
        digest = sha256()
        with (model / name).open('rb') as stream:
            for block in iter(lambda: stream.read(1 << 20), b''):
                digest.update(block)
        if digest.hexdigest() != expected:
            raise ValueError(f'Native base changed: {name}')


def attach(model, project, config):
    import torch
    from peft import PeftModel
    from safetensors.torch import load_file
    spec = config['candidate']
    directory = project / spec['path']
    for name, expected in spec['members'].items():
        pinned(directory / name, expected)
    adapted = PeftModel.from_pretrained(model, str(directory), adapter_name='cleveland_closed7', is_trainable=False)
    tensors = load_file(str(directory / 'adapter_model.safetensors'), device='cpu')
    loaded = dict(adapted.named_parameters())
    if len(tensors) != 476 or sum(value.numel() for value in tensors.values()) != 29_802_496:
        raise ValueError('Unexpected Gemma adapter tensor denominator')
    for key, expected in tensors.items():
        name = key.replace('.lora_A.', '.lora_A.cleveland_closed7.').replace('.lora_B.', '.lora_B.cleveland_closed7.')
        actual = loaded[name].detach().cpu()
        if not torch.equal(actual, expected):
            raise ValueError('Loaded Gemma adapter tensor differs from its checkpoint')
    if adapted.active_adapter != 'cleveland_closed7':
        raise ValueError('Expected the explicitly loaded Cleveland adapter')
    return adapted


def predict(project, config, output):
    import torch
    from transformers import Gemma3ForConditionalGeneration
    model_path, processor, choices = provider(project, config)
    rows = prompts(project, config)
    check_base(model_path, config)
    if (torch.version.hip != config['hip'] or torch.version.cuda or torch.cuda.device_count() != 1
            or os.environ.get('SLURM_JOB_ID') != config['parent'] or not os.environ.get('SLURM_STEP_ID', '').isdecimal()):
        raise ValueError('Expected a single admitted native HIP rank')
    device = torch.device('cuda:0')
    model = Gemma3ForConditionalGeneration.from_pretrained(str(model_path), local_files_only=True,
                                                          torch_dtype=torch.bfloat16, attn_implementation='sdpa',
                                                          device_map={'': 0})
    if hasattr(model, 'peft_config'):
        raise ValueError('The baseline already has an adapter')
    model.eval().requires_grad_(False)
    assigned = torch.tensor(choices, dtype=torch.int64, device=device)
    bindings = dict(baseline=config['baseline']['checkpoint_sha256'],
                    candidate=config['candidate']['members']['adapter_model.safetensors'])
    observed_inputs = {}
    for arm in ARMS:
        if arm == 'candidate':
            model = attach(model, project, config)
            model.eval().requires_grad_(False)
        path = output / f'{arm}.jsonl'
        with path.open('x', encoding='utf-8', newline='\n') as sink:
            for row in rows:
                key = row['question_id']
                evidence = dict(question_id=key, plan_sha256=config['prompts']['sha256'], checkpoint_sha256=bindings[arm])
                try:
                    batch = encode(processor, row, project, config['max_length'])
                    digest = input_digest(batch)
                    if observed_inputs.setdefault(key, digest) != digest:
                        raise ValueError('Paired arms received different input tensors')
                    batch = {k: v.to(device=device, dtype=torch.bfloat16 if v.is_floating_point() else v.dtype)
                             for k, v in batch.items()}
                    with torch.inference_mode():
                        logits = model(**batch, use_cache=False, logits_to_keep=1).logits
                    if tuple(logits.shape[:2]) != (1, 1):
                        raise ValueError('Expected a single native next-token distribution')
                    logp = torch.log_softmax(logits[0, 0].float().index_select(0, assigned), dim=0).detach().cpu().tolist()
                    result = winner(logp)
                    evidence.update(input_sha256=digest, choice_token_ids=choices, option_logp=logp,
                                    status='ok' if result is not None else 'failed', choice_index=result)
                except (OSError, ValueError, RuntimeError) as err:
                    evidence.update(status='failed', error_type=type(err).__name__)
                sink.write(json.dumps(evidence, allow_nan=False) + '\n')
                sink.flush()
    step = config['parent']+'.'+os.environ['SLURM_STEP_ID']
    with (output / 'terminal.json').open('x', encoding='utf-8') as stream:
        json.dump(dict(slurm=step, plan_sha256=config['prompts']['sha256'], bindings=bindings,
                       choice_token_ids=choices, rows=len(rows), gold_read=False,
                       predictions_sha256={arm: sha256((output / f'{arm}.jsonl').read_bytes()).hexdigest() for arm in ARMS}), stream)


def index(raw, key):
    rows = {}
    for line in raw.splitlines():
        item = json.loads(line)
        ident = item[key]
        if ident in rows:
            raise ValueError('Duplicate prediction or gold ID')
        rows[ident] = item
    return rows


def score(project, config, output, gold_path, gold_sha):
    from subprocess import check_output
    rows = prompts(project, config)
    terminal = json.loads((output / 'terminal.json').read_bytes())
    step = terminal['slurm']
    states = check_output(['sacct', '-nP', '-j', step, '-o', 'JobIDRaw,State,ExitCode'], text=True, timeout=15).splitlines()
    if f'{step}|COMPLETED|0:0' not in states or terminal['gold_read'] is not False or terminal['plan_sha256'] != config['prompts']['sha256']:
        raise ValueError('The paired prediction run failed terminal or input binding')
    arms = {arm: index(pinned(output / f'{arm}.jsonl', terminal['predictions_sha256'][arm]), 'question_id') for arm in ARMS}
    if gold_sha != config['gold_sha256']:
        raise ValueError('Private truth does not match the sealed release')
    gold = index(pinned(gold_path, gold_sha), 'id')
    if gold.keys() != {row['question_id'] for row in rows} or Counter(row['answer'] for row in gold.values()) != config['support']:
        raise ValueError('Private truth differs from the frozen seven-class denominator')
    return compare(rows, gold, arms, terminal, config)


def compare(rows, gold, arms, terminal, config):
    def measure(values, arm):
        counts, tp, predicted, results = Counter(), Counter(), Counter(), {}
        if set(values) - gold.keys():
            raise ValueError('Unplanned prediction ID')
        for row in rows:
            key = row['question_id']
            real = gold[key]['answer']
            item = values.get(key)
            outcome = None
            if item is None:
                counts['missing'] += 1
            elif item['checkpoint_sha256'] != terminal['bindings'][arm] or item['plan_sha256'] != terminal['plan_sha256']:
                raise ValueError('Paired prediction path changed')
            elif item['status'] == 'ok':
                choice = winner(item['option_logp'])
                if choice is None or choice != item['choice_index'] or item['choice_token_ids'] != terminal['choice_token_ids']:
                    raise ValueError('Recorded prediction disagrees with the seven scores')
                outcome = row['choices'][choice]
                predicted[outcome] += 1
                counts['ok'] += 1
            elif item['status'] == 'failed':
                counts['failed'] += 1
            else:
                raise ValueError('Unknown next-token scoring outcome')
            results[key] = outcome == real
            tp[real] += results[key]
        per_class = {k: dict(support=config['support'][k], recall=tp[k]/config['support'][k],
                             f1=2*tp[k]/(config['support'][k]+predicted[k])) for k in CLASSES}
        return dict(correct=sum(tp.values()), accuracy=sum(tp.values())/len(rows), by_class=per_class,
                    macro_f1=sum(v['f1'] for v in per_class.values())/len(CLASSES), dispositions=dict(counts)), results

    wanted = dict(baseline=config['baseline']['checkpoint_sha256'], candidate=config['candidate']['members']['adapter_model.safetensors'])
    if terminal['bindings'] != wanted or len(set(wanted.values())) != 2 or terminal['rows'] != len(rows):
        raise ValueError('Original and adapted arm identities or denominator differ')
    for key in set(arms['baseline']) & set(arms['candidate']):
        left, right = (arms[arm][key] for arm in ARMS)
        if left['status'] == right['status'] == 'ok' and (not left.get('input_sha256') or left['input_sha256'] != right['input_sha256']):
            raise ValueError('Baseline and candidate do not see the same image/prompt tensors')
    base, b = measure(arms['baseline'], 'baseline')
    adapted, a = measure(arms['candidate'], 'candidate')
    accuracy = adapted['accuracy'] - base['accuracy']
    macro = adapted['macro_f1'] - base['macro_f1']
    accepted = adapted['dispositions'].get('ok', 0) / len(rows)
    return dict(rows=len(rows), evaluation='independent_closed_seven_label_next_token', baseline=base, candidate=adapted,
                accuracy_delta=accuracy, macro_f1_delta=macro, candidate_only_correct=sum(a[key] and not b[key] for key in gold),
                baseline_only_correct=sum(b[key] and not a[key] for key in gold), pass_effect=(
                    accuracy >= config['gate']['accuracy_delta'] and macro >= config['gate']['macro_f1_delta']
                    and 1-accepted <= config['gate']['max_failure_fraction']))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('probe', 'predict', 'score'))
    for key in ('project', 'claim', 'output'):
        parser.add_argument(key, type=Path)
    parser.add_argument('--gold', type=Path)
    parser.add_argument('--gold-sha256')
    args = parser.parse_args()
    project = args.project.resolve(strict=True)
    config = json.loads(args.claim.read_bytes())
    if args.action == 'probe':
        _, processor, tokens = provider(project, config)
        row = prompts(project, config)[0]
        batch = encode(processor, row, project, config['max_length'])
        print(json.dumps(dict(choice_token_ids=tokens, input_ids=batch['input_ids'].shape[-1],
                              input_sha256=input_digest(batch), model_loaded=False)))
    elif args.action == 'predict':
        predict(project, config, args.output)
    else:
        if args.gold is None or args.gold_sha256 is None:
            parser.error('CPU scoring requires the exact separately frozen truth file')
        result = score(project, config, args.output, args.gold, args.gold_sha256)
        with (args.output / 'score.json').open('x', encoding='utf-8') as stream:
            json.dump(result, stream, allow_nan=False)


if __name__ == '__main__':
    main()
