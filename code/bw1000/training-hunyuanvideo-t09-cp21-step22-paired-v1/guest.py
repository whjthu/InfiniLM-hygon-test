"""CP22 callable for the same native single-DCU T09 owner."""
from hashlib import sha256
import os
from pathlib import Path
import re
import runpy
import socket
import sys

from pair import BACKEND_SHA, CACHE_SHA, CP20, CP20_PIN, PROVIDER_SHA, ROOT, need, pinned
import promotion


CLI_SHA = "b218b9a6c1b5b80aaf6df5a73006b06c1529a30a77b1e4ed7b6a8a1d7a9b4f96"
FRAMEWORK = ROOT / "results/training-qwen-a68952c-swift-initial-CPU-v1/framework"


def replace(text, expected, update):
    need(text.count(expected) == 1, "EXACT_NATIVE_CP22_SOURCE_ANCHOR")
    return text.replace(expected, update, 1)


def derive(raw):
    need(sha256(raw).hexdigest() == BACKEND_SHA, "EXACT_ORIGINAL_T09_BACKEND")
    text = raw.decode()
    text = replace(text, '    resume_path = _checkpoint_path(config.get("resume_from_checkpoint"))',
                   '    resume_path = _checkpoint_path(config.get("resume_from_checkpoint"))\n'
                   '    _promotion.need(resume_path == _promotion.CP20 and actual_cache_sha == _promotion.CACHE_SHA\n'
                   '                    and not validate_recovery_enabled(config), "EXACT_ORIGINAL_SETUP_AND_CACHE")\n'
                   '    _promotion.pinned(resume_path, _promotion.CP20_PIN[0], _promotion.CP20_PIN)')
    text = replace(text, '        def train_step(global_step: int) -> dict[str, float]:',
                   '        def train_step(global_step: int, trace: dict) -> dict[str, float]:')
    text = replace(text, '            noise = torch.randn_like(latents)',
                   '            trace["before_sampling_RNG_SHA256"] = resume_checkpoint.tree_sha256(\n'
                   '                resume_checkpoint.common.capture_rng(contract["device_ids"]))\n'
                   '            noise = torch.randn_like(latents)')
    text = replace(text, '            hidden_states = torch.cat((latents_noised, cond), dim=1)',
                   '''            hidden_states = torch.cat((latents_noised, cond), dim=1)
            trace["after_sampling_RNG_SHA256"] = resume_checkpoint.tree_sha256(
                resume_checkpoint.common.capture_rng(contract["device_ids"]))
            trace["timestep_SHA256"] = resume_checkpoint.tree_sha256(_cpu_tree(timestep))
            trace["noise_SHA256"] = resume_checkpoint.tree_sha256(_cpu_tree(noise))
            trace["model_operands_SHA256"] = resume_checkpoint.tree_sha256(_cpu_tree(dict(
                hidden_states=hidden_states, timestep=timestep, text_states=text_emb, text_states_2=None,
                encoder_attention_mask=text_mask, vision_states=None, mask_type="t2v",
                extra_kwargs=dict(byt5_text_states=byt5_text_states, byt5_text_mask=byt5_text_mask),
                return_dict=False, target=target)))''')
    text = replace(text, '            optimizer.step()\n            synchronize()',
                   '''            gradients = {name: parameter.grad for name, parameter in transformer.named_parameters()
                         if parameter.requires_grad}
            present = [grad for grad in gradients.values() if grad is not None]
            _promotion.need(present and all(bool(torch.isfinite(grad).all()) for grad in present)
                            and bool(torch.isfinite(loss)) and bool(torch.isfinite(grad_norm))
                            and float(grad_norm.detach().cpu()) > 0, "EXACT_FINITE_STEP22_BEFORE_MUON")
            trace["clipped_gradients_SHA256"] = resume_checkpoint.tree_sha256(_cpu_tree(gradients))
            _promotion.next_step22(optimizer, trace, synchronize)''')
    start = text.index("        adapter_before = _adapter_sha(transformer)")
    end = text.index("    finally:\n        if created_group", start)
    return (text[:start] + '''        _promotion.need(completed_global_step == 20 and transformer.attn_mode == "torch",
                        "EXACT_NATIVE_BASE_CONTRACT_AND_SDPA")
        output = output_dir / "step22-paired"
        paired = _promotion.run_pair(resume_checkpoint, resume_payload, contract, transformer, optimizer,
                                     train_step, output, _implementation, _prior_summary, _prior_cpu)
        _promotion.pinned(resume_path, _promotion.CP20_PIN[0], _promotion.CP20_PIN)
        artifacts = [dict(path=str(output / arm / "checkpoint-22/state.pt"), sha256=row["checkpoint_SHA256"])
                     for arm, row in paired["arms"].items()]
        summary = output / "summary.json"
        return dict(artifacts=artifacts, logs=[dict(path=str(summary), sha256=sha256_path(summary))],
                    metrics=dict(actual_diagnostic_updates=2, planned_diagnostic_updates=2, nominal_steps=25),
                    stage_timings={}, checks=dict(step22_paired=True))

''' + text[end:]).encode()


def namespace_for(cli_argv, context):
    request, step = context["request"], context["step"]
    number = os.environ.get("SLURM_STEP_ID", "")
    job = promotion.PARENT
    need(re.fullmatch("[a-f0-9]{32}", request) and request != promotion.PRIOR_REQUEST
         and number.isdecimal() and int(number) > 6311 and step == job + "." + number
         and os.environ.get("SLURM_JOB_ID") == job and socket.gethostname().split(".")[0] == promotion.NODE
         and re.fullmatch("[0-9]+", os.environ.get("SLURM_STEP_GPUS", ""))
         and re.fullmatch("[0-9]+", os.environ.get("CUDA_VISIBLE_DEVICES", ""))
         and any(f"/job_{job}/step_{number}/" in row + "/" for row in Path("/proc/self/cgroup").read_text().splitlines()),
         "EXACT_NEW_OWNED_ONE_DCU_CP22_CONTEXT")
    label = "training-hunyuanvideo-t09-cp22-pair-" + request[:12]
    run = ROOT / "results" / label
    cli = FRAMEWORK / "tools/hygon_training_recipe.py"
    need(cli_argv[:2] == [str(cli), "T09.sft"] and cli_argv.count("--run") == 1 and
         all(cli_argv.count(flag) == 1 and cli_argv[cli_argv.index(flag) + 1] == expected for flag, expected in (
             ("--resume-from-checkpoint", str(CP20)), ("--output-root", str(run / "outputs")), ("--run-name", label))),
         "EXACT_NEW_CP22_CLI_AND_ORIGINAL_BASE_SETUP")
    return cli, run


def run(cli_argv, context, original_cpu_stdout):
    cli, root = namespace_for(cli_argv, context)
    source = FRAMEWORK / "generation/src"
    backend = source / "gencuda/backends/hunyuanvideo_training_walltime.py"
    provider = source / "gencuda/hunyuanvideo_resume_checkpoint.py"
    need(pinned(cli, 32 << 10)[1][1] == CLI_SHA and pinned(provider, 128 << 10)[1][1] == PROVIDER_SHA,
         "EXACT_NATIVE_CF_AND_CHECKPOINT_PROVIDER")
    prior, cpu = promotion.source_proofs(Path(original_cpu_stdout))
    rendered = derive(pinned(backend, 64 << 10)[0])
    implementation = dict(request=context["request"], actual_gpu_step=context["step"], body=sha256(rendered).hexdigest(),
                          original_backend=BACKEND_SHA, checkpoint_provider=PROVIDER_SHA,
                          original_CP21_GPU=promotion.PRIOR_GPU, original_CP21_CPU=promotion.PRIOR_READER,
                          original_CP21_CPU_stdout_SHA256=promotion.PRIOR_CPU_PIN)
    for name in ("guest.py", "promotion.py", "pair.py"):
        implementation[name] = pinned(root / "src" / name, 64 << 10)[1][1]
    sys.path.insert(0, str(source))
    from gencuda.backends import hunyuanvideo_training_walltime as native
    need(Path(native.__file__) == backend and Path(native.resume_checkpoint.__file__) == provider,
         "EXACT_ACTUAL_NATIVE_CP22_IMPORT")
    runtime = dict(vars(native), _promotion=promotion, _implementation=implementation,
                   _prior_summary=prior, _prior_cpu=cpu)
    exec(compile(rendered, str(root / "src/derived_step22_body.py"), "exec"), runtime)
    previous = native.run_hunyuanvideo_training
    saved_argv = sys.argv
    native.run_hunyuanvideo_training = runtime["run_hunyuanvideo_training"]
    try:
        sys.argv = list(cli_argv)
        sys.path.insert(0, str(cli.parent))
        runpy.run_path(str(cli), run_name="__main__")
    finally:
        sys.argv = saved_argv
        native.run_hunyuanvideo_training = previous
