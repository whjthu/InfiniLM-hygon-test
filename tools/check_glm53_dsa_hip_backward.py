"""Verify GLM-5.3-shaped interleaved RoPE and selected-key attention backward on one DCU."""

from argparse import ArgumentParser
import json
import os
from pathlib import Path
from time import monotonic


HEADS = 64
HEAD = 256
ROPE = 64
INDEX_HEADS = 32
INDEX_HEAD = 128
THETA = 8_000_000.0
CASES = ((33, 7), (37, 5), (17, 2048))


def inputs(torch, count):
    random = torch.Generator(device='cpu').manual_seed(530_000 + count)
    qkv = [torch.randn((1, HEADS, count, HEAD), generator=random).mul_(0.25).to(torch.bfloat16)
           for _ in range(3)]
    index_q = torch.randn((1, INDEX_HEADS, count, INDEX_HEAD), generator=random)
    index_k = torch.randn((1, count, INDEX_HEAD), generator=random)
    index_weights = torch.rand((1, INDEX_HEADS, count, 1), generator=random).add_(0.5)
    probe = torch.randn(qkv[0].shape, generator=random)
    return qkv, index_q, index_k, index_weights, probe


def selection(torch, q_idx, k_idx, weights, topk, device):
    count = q_idx.shape[-2]
    q_idx, k_idx, weights = [value.to(device) for value in (q_idx, k_idx, weights)]
    logits = torch.einsum('bhqd,bkd->bhqk', q_idx, k_idx)
    logits = (logits * (INDEX_HEAD ** -0.5)).relu().mul(weights).sum(dim=1)
    causal = torch.ones((count, count), dtype=torch.bool, device=device).tril()
    indices = logits.masked_fill(~causal, -torch.inf).topk(min(topk, count), dim=-1).indices
    return torch.zeros_like(logits, dtype=torch.bool).scatter_(-1, indices, True) & causal


def oracle_selection(torch, q, k, weights, cap):
    count = q.shape[-2]
    mask = torch.zeros((1, count, count), dtype=torch.bool)
    for t in range(count):
        raw = (q[0, :, t] @ k[0, : t + 1].T).multiply(INDEX_HEAD ** -0.5)
        values = (raw.clamp_min(0) * weights[0, :, t]).sum(0).tolist()
        indices = sorted(range(t + 1), key=lambda index: (-values[index], index))[:cap]
        mask[0, t, indices] = True
    return mask


def native_rope(torch, tensor):
    count = tensor.shape[-2]
    scale = THETA ** (-torch.arange(0, ROPE, 2, device=tensor.device, dtype=torch.float32) / ROPE)
    phi = (torch.arange(count, device=tensor.device).float().unsqueeze(-1) * scale).to(torch.float32)
    cos, sin = phi.cos().to(tensor.dtype), phi.sin().to(tensor.dtype)
    tail = tensor[..., -ROPE:]
    even, odd = tail[..., 0::2], tail[..., 1::2]
    rotated = torch.stack((even * cos - odd * sin, odd * cos + even * sin), dim=-1).flatten(-2)
    return torch.cat((tensor[..., :-ROPE], rotated), dim=-1)


def oracle_rope(torch, tensor):
    clock = torch.arange(tensor.shape[-2], dtype=torch.float32)
    freq = torch.exp(-torch.arange(ROPE // 2).float() * (2 / ROPE) * torch.log(torch.tensor(THETA)))
    phase = torch.outer(clock, freq)
    paired = torch.view_as_complex(tensor[..., -ROPE:].contiguous().reshape(*tensor.shape[:-1], ROPE // 2, 2))
    unit = torch.polar(torch.ones_like(phase), phase)
    shifted = torch.view_as_real(paired * unit).flatten(-2)
    return torch.cat((tensor[..., :-ROPE], shifted), dim=-1)


def native_forward(torch, qkv, mask):
    q, k, v = qkv
    q, k = native_rope(torch, q), native_rope(torch, k)
    return torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask[:, None],
                                                           dropout_p=0.0, scale=HEAD ** -0.5)


def oracle_forward(torch, qkv, mask):
    q, k, v = qkv
    q, k = oracle_rope(torch, q), oracle_rope(torch, k)
    logits = torch.einsum('bhqd,bhkd->bhqk', q, k).multiply(HEAD ** -0.5)
    probability = logits.masked_fill(~mask[:, None], -torch.inf).softmax(-1)
    return torch.einsum('bhqk,bhkd->bhqd', probability, v)


def objective(output, probe):
    return (output.float() * probe).mean()


def compare(torch, observed, reference):
    observed = observed.detach().to(device='cpu', dtype=torch.float32)
    reference = reference.detach()
    diff = observed - reference
    denominator = reference.norm().item()
    return dict(finite=bool(torch.isfinite(observed).all() and torch.isfinite(reference).all()),
                reference_norm=denominator, rel_l2=diff.norm().item() / max(denominator, 1e-12),
                max_abs=diff.abs().max().item(), shape=list(observed.shape))


def evaluate(torch, count, budget, device):
    qkv, q_idx, k_idx, weights, probe = inputs(torch, count)
    intended = oracle_selection(torch, q_idx, k_idx, weights, budget)
    actual = selection(torch, q_idx, k_idx, weights, budget, device)
    if not torch.equal(actual.cpu(), intended):
        return dict(context=count, selected_limit=budget, selected_mask_match=False,
                    mismatched_mask_entries=int((actual.cpu() != intended).sum()), passed=False)
    expected_row_count = [min(i + 1, budget) for i in range(count)]
    if intended.sum(dim=-1).flatten().tolist() != expected_row_count:
        raise AssertionError('Expected a positive, causal selection count for every row')
    cpu = [value.to(torch.float32).requires_grad_(True) for value in qkv]
    dcu = [value.to(device).detach().requires_grad_(True) for value in qkv]
    reference = oracle_forward(torch, cpu, intended)
    output = native_forward(torch, dcu, actual)
    objective(reference, probe).backward()
    objective(output, probe.to(device)).backward()
    if device == 'cuda':
        torch.cuda.synchronize()
    errors = {'output': compare(torch, output, reference)}
    for name, left, right in zip(('q_gradient', 'k_gradient', 'v_gradient'), dcu, cpu, strict=True):
        if left.grad is None or right.grad is None:
            raise AssertionError(f'Missing required DSA attention gradient: {name}')
        errors[name] = compare(torch, left.grad, right.grad)
    passed = all(row['finite'] and row['reference_norm'] > 0
                 and row['rel_l2'] <= (0.025 if name == 'output' else 0.05)
                 for name, row in errors.items())
    return dict(context=count, selected_limit=budget, selected_mask_match=True, selected_count=sum(expected_row_count),
                contains_real_pruning=count > budget, components=errors, passed=passed)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--fixture-cpu', action='store_true')
    args = parser.parse_args()
    import torch

    torch.set_num_threads(1)
    parent, step = os.environ.get('SLURM_JOB_ID', ''), os.environ.get('SLURM_STEP_ID', '')
    device = 'cpu' if args.fixture_cpu else 'cuda'
    if device == 'cuda' and (not parent.isdecimal() or not step.isdecimal() or not torch.version.hip
                             or torch.version.cuda or torch.cuda.device_count() != 1):
        raise ValueError('Expected exactly one real HIP DCU in a numbered Slurm step')
    before = monotonic()
    rows = [evaluate(torch, count, budget, device) for count, budget in CASES]
    result = dict(device=device, step=f'{parent}.{step}' if parent.isdecimal() and step.isdecimal() else None,
                  hip=torch.version.hip, torch=torch.__version__, measured_wall_seconds=monotonic() - before,
                  dimensions=dict(heads=HEADS, head_dim=HEAD, interleaved_rope_dim=ROPE, index_heads=INDEX_HEADS,
                                  index_head_dim=INDEX_HEAD, rope_theta=THETA),
                  fixed_limits=dict(output_rel_l2=0.025, gradient_rel_l2=0.05),
                  cases=rows, passed=all(row['passed'] for row in rows), classification='masked_attention_component',
                  checkpoint_shards_loaded=0, full_model_construction=0, model_optimizer_updates=0)
    with args.output.open('x', encoding='utf-8', newline='\n') as output:
        json.dump(result, output, sort_keys=True, allow_nan=False)
        output.write('\n')
    print(json.dumps(result, sort_keys=True, allow_nan=False), flush=True)
    return 0 if result['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
