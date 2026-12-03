"""Predict paired A/B logits on frozen, answer-free HierText layout cases."""

from argparse import ArgumentParser
from hashlib import sha256
from importlib.metadata import version
from io import BytesIO
import json
import os
from pathlib import Path
import sys

from score_hiertext_paragraph import read_rows, verify

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prepare_qwen_hiertext_paragraph import prompt


def file_sha(path):
    digest = sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def exact_members(directory, files):
    if not files:
        raise ValueError('A named checkpoint manifest must identify its original bytes')
    for name, pin in files.items():
        member = (directory / name).resolve(strict=True)
        if not member.is_relative_to(directory) or file_sha(member) != pin:
            raise ValueError('Checkpoint file identity differs from the pinned manifest')


def load_cases(project, claim):
    held = claim['untouched_test']
    release = project / claim['release']
    questions = read_rows(verify(release / 'test.jsonl', held['prompt_sha256']))
    media = {key: row['asset_sha256'] for key, row in read_rows(verify(
             release / 'assets.private.jsonl', claim['assets_sha256'])).items() if row['split'] == 'test'}
    if questions.keys() != media.keys() or len(questions) != held['rows']:
        raise ValueError('Answer-free holdout differs from expected rows or original media')
    if any('same_paragraph_index' in row for row in questions.values()):
        raise ValueError('Test input contains a correct answer')
    return questions, media


def encode(project, processor, row, media_sha):
    from PIL import Image
    import torch

    ref, = row['images']
    image_path = (project / ref).resolve(strict=True)
    if not image_path.is_relative_to(project):
        raise ValueError('Held-out image path leaves the shared project')
    with Image.open(BytesIO(verify(image_path, media_sha))) as image:
        rgb = image.convert('RGB')
    # The preparation helper renders user text and a target together. The dummy target never reaches the processor.
    text = prompt(dict(row, same_paragraph_index=0), rgb.width, rgb.height)[0]['content'].removeprefix('<image>\n')
    messages = [{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': text}]}]
    rendered = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    tensors = processor(text=[rendered], images=[rgb], return_tensors='pt')
    tensors.pop('token_type_ids', None)
    if (tensors['input_ids'].ndim != 2 or tensors['input_ids'].shape[0] != 1
            or not 1 <= tensors['input_ids'].shape[1] <= 4096 or not bool(tensors['attention_mask'].all())
            or tensors.get('pixel_values') is None or tuple(tensors['image_grid_thw'].shape) != (1, 3)):
        raise ValueError('Native input does not contain a single complete image and prompt')
    digest = sha256()
    for name, value in sorted(tensors.items()):
        digest.update(json.dumps([name, str(value.dtype), list(value.shape)]).encode())
        digest.update(value.contiguous().view(torch.uint8).numpy().tobytes())
    return tensors, digest.hexdigest()


def prepare(project, config):
    import torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    for pkg, expected in config['packages'].items():
        if version(pkg) != expected:
            raise ValueError(f'Unexpected scoring runtime package: {pkg}')
    if (torch.version.hip != config['hip'] or torch.version.cuda or torch.cuda.device_count() != 1
            or os.environ.get('SLURM_JOB_ID') != config['parent'] or not os.environ.get('SLURM_STEP_ID', '').isdecimal()):
        raise ValueError('Scoring requires the pinned native runtime and one admitted DCU')
    base = (project / config['model']).resolve(strict=True)
    if not base.is_relative_to(project):
        raise ValueError('Model path is outside the shared project')
    exact_members(base, config['model_files'])
    proc = AutoProcessor.from_pretrained(str(base), local_files_only=True,
                                        max_pixels=262144)
    choices = [proc.tokenizer.encode(label, add_special_tokens=False) for label in 'AB']
    if (any(len(ids) != 1 or ids[0] in proc.tokenizer.all_special_ids or proc.tokenizer.decode(ids).strip() != label
            for ids, label in zip(choices, 'AB', strict=True)) or choices[0] == choices[1]):
        raise ValueError('Both letter options must encode as distinct single ordinary tokens')
    model = Qwen3VLForConditionalGeneration.from_pretrained(str(base), local_files_only=True, attn_implementation='sdpa',
                                                          torch_dtype=torch.bfloat16, device_map={'': 0})
    return model.eval().requires_grad_(False), proc, torch.tensor([ids[0] for ids in choices], device='cuda:0')


def run_arm(project, output, model, processor, choices, cases, media):
    import torch

    with output.open('x', encoding='utf-8', newline='\n') as stream:
        for key, row in cases.items():
            result = {'id': key}
            try:
                cpu, digest = encode(project, processor, row, media[key])
                device = {k: v.to(device='cuda:0', dtype=torch.bfloat16 if v.is_floating_point() else v.dtype)
                          for k, v in cpu.items()}
                with torch.inference_mode():
                    logits = model(**device, use_cache=False, logits_to_keep=1).logits
                    if tuple(logits.shape[:2]) != (1, 1):
                        raise ValueError('Expected one native next-token distribution')
                    tested = logits[0, 0].float().index_select(0, choices)
                    if not torch.isfinite(tested).all():
                        raise ValueError('Native A/B logits are non-finite')
                    scores = torch.log_softmax(tested, dim=0).cpu().tolist()
                result.update(status='ok', input_sha256=digest, option_logp=scores)
            except (OSError, ValueError, RuntimeError) as error:
                result.update(status='failed', error_type=type(error).__name__)
            stream.write(json.dumps(result, allow_nan=False) + '\n')
            stream.flush()


def execute(project, claim, config, output):
    from peft import PeftModel

    run = project / claim['proposed_full']['output']
    steps = claim['proposed_full']['updates']
    adapter = (run / 'model-output' / f'checkpoint-{steps}').resolve(strict=True)
    if not adapter.is_relative_to(project):
        raise ValueError('Adapter is outside the shared model directory')
    result = json.loads((run / 'train-result.json').read_bytes())
    trainer = json.loads((adapter / 'trainer_state.json').read_bytes())
    if (result['slurm'], result['step'], Path(result['checkpoint']).resolve(), trainer['global_step']) != (
            config['original_training_step'], steps, adapter, steps):
        raise ValueError('Exact step-384 adapter did not bind to its original terminal training result')
    exact_members(adapter, config['adapter_files'])
    cases, media = load_cases(project, claim)
    model, processor, labels = prepare(project, config)
    output.mkdir(mode=0o700)
    run_arm(project, output / 'base.jsonl', model, processor, labels, cases, media)
    model = PeftModel.from_pretrained(model, str(adapter), is_trainable=False).eval().requires_grad_(False)
    run_arm(project, output / 'adapter.jsonl', model, processor, labels, cases, media)
    result = dict(prompt_sha256=claim['untouched_test']['prompt_sha256'], gold_opened=False,
                  base_model_sha256=sha256(json.dumps(config['model_files'], sort_keys=True).encode()).hexdigest(),
                  adapter_model_sha256=config['adapter_files']['adapter_model.safetensors'],
                  adapter_run=claim['proposed_full']['output'], adapter_updates=claim['proposed_full']['updates'],
                  arms={name: dict(path=(output / f'{name}.jsonl').relative_to(project).as_posix(),
                                   sha256=file_sha(output / f'{name}.jsonl')) for name in ('base', 'adapter')})
    with (output / 'predictions.json').open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(result, stream, sort_keys=True, allow_nan=False)
        stream.write('\n')


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ('project', 'claim', 'runtime', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    root = args.project.resolve(strict=True)
    execute(root, json.loads(args.claim.read_bytes()), json.loads(args.runtime.read_bytes()), args.output.resolve())


if __name__ == '__main__':
    main()
