"""Build the full Qwen235B technical worker and plan from the exact original training files."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

from build_qwen235b_original_layer_attribution import replace_exact
from check_primus_dtk_provider import read_pinned
from qwen235b_v4_technical_contract import ADDED_ARGV, OLD_PLAN_PIN, SCOPE, verify_plan

WORKER = "run_qwen235b_local_megatron_sft.py"
PRIOR_WORKER_SHA = "ea509b4c1a5cd5d52638534b47a2f7203360d97ca9f43833ac977bb869ab4c72"


def derive(old_worker, old_plan):
    original = json.loads(read_pinned(old_plan, OLD_PLAN_PIN))
    source = read_pinned(old_worker, PRIOR_WORKER_SHA).decode()
    source = replace_exact(source, "from qwen235b_frozen_megatron_data import FrozenTokenDataset",
      """from qwen235b_frozen_megatron_data import FrozenTokenDataset
from qwen235b_v4_technical_contract import AuditedTrainRows, frozen_rows""")
    source = replace_exact(source, '        "dataloader_type": "single",',
      '        "dataloader_type": "single", "no_persist_layer_norm": True, "num_workers": 0,')
    source = replace_exact(source, "    local_models = []", """    local_models = []
    audited_sources = []
    data_identity = frozen_rows(plan)""")
    source = replace_exact(source, "        model = model_provider(gpt_builder, *args, **kwargs)",
      """        model = model_provider(gpt_builder, *args, **kwargs)
        for local_layer in model.decoder.layers:
            norms = (local_layer.input_layernorm, local_layer.pre_mlp_layernorm)
            if any(type(norm) is not torch.nn.RMSNorm or norm.weight.dtype != torch.bfloat16
                   or not norm.weight.sequence_parallel for norm in norms):
                raise ValueError("The full GPT provider did not build the qualified native BF16 SP RMSNorm")""")
    source = replace_exact(source, '            local_models.append((model, names))',
      '''            trainable_set = {key for key, p in model.named_parameters() if p.requires_grad}
            if trainable_set != set(trainable) or not names:
                raise ValueError("The original frozen base has a trainable non-LoRA parameter")
            frozen_digests = {}
            for key, p in model.named_parameters():
                if not p.requires_grad and key.endswith(("input_layernorm.weight", "pre_mlp_layernorm.weight")):
                    frozen_digests[key] = sha256(p.detach().cpu().contiguous().view(torch.uint8).numpy()).hexdigest()
            if not frozen_digests:
                raise ValueError("There are no original layer weights to audit in the optimizer step")
            evidence["frozen_norm_source_sha256"] = frozen_digests
            local_models.append((model, names, frozen_digests))''')
    source = replace_exact(source, "from argparse import ArgumentParser\n", "from argparse import ArgumentParser\nfrom hashlib import sha256\n")
    source = replace_exact(source, '            FrozenTokenDataset(Path(plan["data"]),',
                           '            (AuditedTrainRows if split == "train" else FrozenTokenDataset)(Path(plan["data"]),')
    source = replace_exact(source, "        return *result, None", "        audited_sources.append(result[0])\n        return *result, None")
    source = replace_exact(source, "        model, names = local_models[0]", "        model, names, frozen_digests = local_models[0]")
    source = replace_exact(source, '        evidence = {"original_model":', '''        frozen_after = {}
        for key, param in model.named_parameters():
            if not param.requires_grad and param.grad is not None:
                raise ValueError("A frozen original parameter received a gradient")
            if key in frozen_digests:
                frozen_after[key] = sha256(param.detach().cpu().contiguous().view(torch.uint8).numpy()).hexdigest()
        if frozen_after != frozen_digests:
            raise ValueError("A frozen original RMSNorm checksum changed during the update")
        observed_rows = [row for each in audited_sources for row in each.actual_calls]
        expected_rows = [{k: row[k] for k in ("offset", "payload_row_sha256")}
                         for row in data_identity["first_update_rows"]]
        if observed_rows and observed_rows != expected_rows:
            raise ValueError("The actual training accesses diverged from the four frozen, ordered GSM8K rows")
        evidence = {"training_rows_actually_accessed": observed_rows, "frozen_norm_unchanged": True,
                    "original_model":''')
    worker = source.encode()
    compile(worker, WORKER, "exec")
    candidate = {**original, "scope": SCOPE, "state": "NATIVE_UNSIGNED_16DCU_TECHNICAL",
        "entry_sha256": sha256(worker).hexdigest(),
        "rank_receipt_directory": str(Path(original["shared_root"]) / "results" / SCOPE / "ranks").replace("\\","/"),
        "megatron_argv_candidate": original["megatron_argv_candidate"] + list(ADDED_ARGV)}
    # Use POSIX remote project paths independently of the preparation host.
    verify_plan(candidate, original, sha256(worker).hexdigest())
    return worker, (json.dumps(candidate, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode()


if __name__ == "__main__":
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("--old-worker", required=True, type=Path)
    ap.add_argument("--old-plan", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    args = ap.parse_args()
    worker, plan = derive(args.old_worker, args.old_plan)
    args.output.mkdir()
    pins = {}
    for n, raw in ((WORKER, worker), ("plan.json", plan)):
        with (args.output/n).open("xb") as f:
            f.write(raw)
        pins[n] = sha256(raw).hexdigest()
    print(json.dumps(pins, sort_keys=True))
