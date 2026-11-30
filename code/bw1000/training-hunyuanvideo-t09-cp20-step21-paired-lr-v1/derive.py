"""Bind the experimental step-only body to the original native T09 CLI."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import runpy
import socket
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pair


HERE = Path(__file__).resolve().parent
FRAMEWORK = pair.ROOT / "results/training-qwen-a68952c-swift-initial-CPU-v1/framework"
CLI_SHA = "b218b9a6c1b5b80aaf6df5a73006b06c1529a30a77b1e4ed7b6a8a1d7a9b4f96"
ARCHIVE_830 = "98011dffef6501ab4dacdfbc67c6d090cf386ba4e34f80ea7d2b00509da9834d"
ARCHIVE_1401 = "281a7e4ab81f51d5dcfcf75efa0b4fef3f16817f21d38ebe3e986d49f2c59a5a"


def change(text, before, after):
    pair.need(text.count(before) == 1, "EXACT_ORIGINAL_T09_ANCHOR")
    return text.replace(before, after, 1)


def derive(raw):
    pair.need(sha256(raw).hexdigest() == pair.BACKEND_SHA, "EXACT_ORIGINAL_2331_BACKEND")
    text = raw.decode()
    text = change(text, '    resume_path = _checkpoint_path(config.get("resume_from_checkpoint"))',
                  '    resume_path = _checkpoint_path(config.get("resume_from_checkpoint"))\n'
                  '    _pair.need(resume_path == _pair.CP20 and actual_cache_sha == _pair.CACHE_SHA and\n'
                  '               not validate_recovery_enabled(config), "EXACT_794_CP20_CACHE_AND_NO_HIDDEN_RECOVERY_STEP")\n'
                  '    _pair.pinned(resume_path, _pair.CP20_PIN[0], _pair.CP20_PIN)')
    text = change(text, '        def train_step(global_step: int) -> dict[str, float]:',
                  '        def train_step(global_step: int, trace: dict) -> dict[str, float]:')
    text = change(text, '            hidden_states = torch.cat((latents_noised, cond), dim=1)',
                  '''            hidden_states = torch.cat((latents_noised, cond), dim=1)
            trace["operands_SHA256"] = resume_checkpoint.tree_sha256(_cpu_tree(dict(
                hidden_states=hidden_states, timestep=timestep, noise=noise, target=target,
                text_emb=text_emb, text_mask=text_mask, byt5_text_states=byt5_text_states,
                byt5_text_mask=byt5_text_mask)))''')
    text = change(text, '            optimizer.step()',
                  '''            gradients = {name: parameter.grad for name, parameter in transformer.named_parameters()
                         if parameter.requires_grad}
            present = [grad for grad in gradients.values() if grad is not None]
            _pair.need(present and all(bool(torch.isfinite(grad).all()) for grad in present),
                       "EXACT_FINITE_CLIPPED_TRAINABLE_GRADIENTS")
            trace["clipped_gradients_SHA256"] = resume_checkpoint.tree_sha256(_cpu_tree(gradients))
            trace["applied_lr"] = _pair.apply_muon(optimizer, trace["factor"], trace["original_rates"])''')
    start = text.index("        adapter_before = _adapter_sha(transformer)")
    end = text.index("    finally:\n        if created_group", start)
    return (text[:start] + '''        _pair.need(completed_global_step == 20 and transformer.attn_mode == "torch",
                   "EXACT_ORIGINAL_RESTORE_AND_SDPA")
        paired = _pair.run_pair(resume_checkpoint, resume_payload, contract, transformer, optimizer,
                                train_step, output_dir / "step21-paired", _pair_implementation)
        _pair.pinned(resume_path, _pair.CP20_PIN[0], _pair.CP20_PIN)
        artifacts = [dict(path=str(output_dir / "step21-paired" / name / "checkpoint-21/state.pt"),
                          sha256=record["checkpoint_SHA256"]) for name, record in paired["arms"].items()]
        result = output_dir / "step21-paired/summary.json"
        return dict(artifacts=artifacts, logs=[dict(path=str(result), sha256=sha256_path(result))],
                    metrics=dict(actual_diagnostic_updates=2, planned_diagnostic_updates=2, nominal_steps=25),
                    stage_timings={}, checks=dict(step21_paired=True))

''' + text[end:]).encode()


def original_evidence():
    repo = HERE.parents[2]
    paths = (repo / "results/bw1000/2026-11-22/training-hunyuanvideo-resume20-original828-independent830-exact-match.json",
             repo / "results/bw1000/2026-11-23/training-hunyuanvideo-original1401-25-updates-phase-profile-terminal.json")
    actual = []
    for path, wanted in zip(paths, (ARCHIVE_830, ARCHIVE_1401)):
        raw = path.read_bytes()
        pair.need(sha256(raw).hexdigest() == wanted, "EXACT_HISTORICAL_T09_EVIDENCE")
        actual.append(json.loads(raw))
    corrected, separate = actual
    pair.need(corrected["comparison"]["checkpoint20_SHA256"] == pair.CP20_PIN[1]
              and corrected["comparison"]["first_step"] == 21 and corrected["same_platform_recovery_qualified"] is True
              and separate["actual_rows"]["gpu"][0] == "1103606.1401", "EXACT_DISTINCT_794_AND_1401_LINEAGE")


def launch(args):
    root = FRAMEWORK / "generation/src"
    backend = root / "gencuda/backends/hunyuanvideo_training_walltime.py"
    provider = root / "gencuda/hunyuanvideo_resume_checkpoint.py"
    cli = FRAMEWORK / "tools/hygon_training_recipe.py"
    original = pair.pinned(backend, 64 << 10)[0]
    pair.need(sha256(pair.pinned(provider, 128 << 10)[0]).hexdigest() == pair.PROVIDER_SHA
              and sha256(pair.pinned(cli, 32 << 10)[0]).hexdigest() == CLI_SHA, "EXACT_NATIVE_RESTORE_AND_COMMON_CLI")
    rendered = derive(original)
    implementation = {name: sha256(pair.pinned(HERE / name, 64 << 10)[0]).hexdigest()
                      for name in ("pair.py", "derive.py")}
    implementation["original_backend"] = pair.BACKEND_SHA
    implementation["instrumented_body"] = sha256(rendered).hexdigest()
    implementation["original_830"] = ARCHIVE_830
    implementation["distinct_1401"] = ARCHIVE_1401
    raw, (_, grant_sha) = pair.pinned(args.authorization, 16384)
    grant = json.loads(raw)
    step = os.environ.get("SLURM_STEP_ID", "")
    parent = os.environ.get("SLURM_JOB_ID", "")
    pair.need(grant_sha == args.authorization_sha and implementation == grant["implementation"]
              and grant["root_GO"] is grant["GPU_GO"] is True
              and re.fullmatch(r"[a-f0-9]{32}", grant["request"]) is not None
              and grant["node"] == socket.gethostname().split(".", 1)[0]
              and step.isdecimal() and parent.isdecimal() and grant["step"] == parent + "." + step
              and re.fullmatch(r"0|[1-9][0-9]*", os.environ.get("CUDA_VISIBLE_DEVICES", "")) is not None
              and any(f"/job_{parent}/step_{step}/" in line + "/" for line in Path("/proc/self/cgroup").read_text().splitlines())
              and grant["common_native_argv"] == args.native_argv and args.native_argv[:1] == ["T09.sft"],
              "EXACT_AUTHORIZED_ONE_CARD_EXPERIMENT_BODY_AND_SCOPE")
    sys.path.insert(0, str(root))
    from gencuda.backends import hunyuanvideo_training_walltime as native
    pair.need(Path(native.__file__) == backend and Path(native.resume_checkpoint.__file__) == provider,
              "EXACT_ACTUAL_IMPORTED_NATIVE_PROVIDER")
    namespace = vars(native).copy()
    namespace.update(_pair=pair, _pair_implementation=implementation)
    exec(compile(rendered, str(HERE / "derived_step21_body.py"), "exec"), namespace)
    original_function = native.run_hunyuanvideo_training
    native.run_hunyuanvideo_training = namespace["run_hunyuanvideo_training"]
    try:
        sys.argv = [str(cli), *args.native_argv]
        runpy.run_path(str(cli), run_name="__main__")
    finally:
        native.run_hunyuanvideo_training = original_function


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_subparsers(dest="mode", required=True)
    check = options.add_parser("verify-local")
    check.add_argument("--backend", type=Path, required=True)
    target = options.add_parser("run")
    target.add_argument("--authorization", type=Path, required=True)
    target.add_argument("--authorization-sha", required=True)
    target.add_argument("native_argv", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.mode == "verify-local":
        original_evidence()
        rendered = derive(args.backend.read_bytes())
        compile(rendered, "<derived_step21_body>", "exec")
        print(json.dumps(dict(passed=True, instrumented_body_SHA256=sha256(rendered).hexdigest(), GPU_GO=False)))
    else:
        if args.native_argv and args.native_argv[0] == "--":
            args.native_argv.pop(0)
        launch(args)
