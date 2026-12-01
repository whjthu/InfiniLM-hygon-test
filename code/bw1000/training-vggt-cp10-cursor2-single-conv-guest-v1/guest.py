"""Run and synchronize one native VGGT patch embedding Conv2d from CP10."""
import argparse
import ast
from hashlib import sha256
import inspect
import json
import os
from pathlib import Path
import re
import sys
import time

import provider


PAIR = Path("/step11-source")
BACKEND = "762fc0d74a6ebb3ebbd052a8bdfbe302477a518a6868ec322bd89ef07e16c998"
PATCH_SHA = "c2543ec293951d081db662b2125027625f6e632971630facaa7f911c2377d335"
ORIGINAL_FAILED = "4883bbfb172f47688fd9f7bdf1f15897"
ORIGINAL_STEP = "1103606.6379"
ORIGINAL_PAIR = "660a888bd2493dd2b905dccd8823336ef1c2660c7ac93903eda625e4a2b8b6ad"
OWNER_PINS = {"worker.py": "0127388080eb78bc84bacb38d483a8509a74ee0263351f5f85b64630855570cb",
              "experiment.py": "cc25bf199c47ec3e0e03b57ea7ff1931bc5e092e5d064771d1da3b18ec1125e2"}


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


class StoppedAfterConvolution(BaseException):
    pass


def instrument(raw):
    need(sha256(raw).hexdigest() == BACKEND, "EXACT_6379_VGGT_BACKEND")
    text = raw.decode()
    anchor = "    training_scope, cache_enabled = _vggt_training_preflight(config)\n"
    need(text.count(anchor) == 1, "EXACT_NATIVE_CACHE_POLICY_ANCHOR")
    text = text.replace(anchor, anchor + '    _probe.need_uncached(cache_enabled)\n')
    anchor = "        resume_boundary_validated = True\n"
    need(text.count(anchor) == 1, "EXACT_NATIVE_CP10_RESTORE_ANCHOR")
    text = text.replace(anchor, anchor + "    _probe.restored(resume_payload, restored, completed_global_step,\n"
                       "                    final_global_step, resume_checkpoint_sha)\n")
    # Keep the actual step-11 batch selection, grad mode and BF16 autocast. The
    # derivative has no loss, backward, optimizer.step or checkpoint-save path.
    start = text.index("    def _native_train_step(")
    stop = text.index("    training_started = perf_counter()", start)
    old = text[start:stop]
    before, sep, _ = old.partition("        if first_update_recorder is not None:\n")
    call = '                predictions = model(batch["images"])\n'
    need(bool(sep) and old.count(call) == 1 and old.count("        optimizer.step()") == 1,
         "EXACT_ORIGINAL_NATIVE_MODEL_FORWARD_AND_ADAMW_ANCHORS")
    tail = """
        try:
            _probe.before_model(model, batch, global_optimizer_step, cache_entry, len(batches))
            synchronize()
            with autocast_bf16():
                predictions = model(batch["images"])
            raise ValueError("EXACT_PATCH_CONV_MUST_TERMINATE_THE_NATIVE_MODEL_CALL")
        except _probe.stop:
            return _probe.result
        finally:
            _probe.detach()

    try:
        return _native_train_step(completed_global_step + 1)
    finally:
        hook.remove()
"""
    rendered = (text[:start] + before + tail).encode()
    parsed = ast.parse(rendered)
    native, = (node for node in parsed.body if isinstance(node, ast.FunctionDef) and node.name == "run_vggt_training")
    prohibited = {"step", "backward", "zero_grad"}
    need(not any(isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in prohibited
                 for node in ast.walk(native)), "EXACT_NO_OPTIMIZER_OR_BACKWARD_CALL_SURFACE")
    return rendered


def tensor(torch, value):
    if value is None:
        return None
    need(isinstance(value, torch.Tensor), "EXACT_REAL_CONV_TENSOR")
    return dict(shape=list(value.shape), stride=list(value.stride()), dtype=str(value.dtype),
                layout=str(value.layout), device=str(value.device), contiguous=value.is_contiguous(),
                channels_last=value.ndim == 4 and value.is_contiguous(memory_format=torch.channels_last),
                requires_grad=value.requires_grad)


def module_forward_is_direct(patch, conv, patch_provider):
    frame = sys._getframe(1)
    while frame is not None:
        if frame.f_code is patch_provider.forward.__code__:
            return (frame.f_locals.get("self") is patch and getattr(patch, "proj") is conv)
        frame = frame.f_back
    return False


class Probe:
    stop = StoppedAfterConvolution

    def __init__(self, worker, torch, native, root, grant, original):
        self.worker, self.torch, self.native = worker, torch, native
        self.root, self.grant, self.original = root, grant, original
        self.restore = self.result = self.pre = None
        self.hook = None
        self.attempted = False
        self.returned = False
        self.assignments = []

    def need_uncached(self, value):
        need(value is False, "EXACT_NATIVE_NO_PRECOMPUTED_AGGREGATOR_FEATURES")

    def restored(self, payload, checked, step, planned, wire):
        from experiment import CP10, CP10_BOUNDARY, project
        need((step, planned, wire) == (10, 25, CP10) and self.restore is None
             and checked["metadata"]["contract"]["identity"] == self.original["checkpoint_identity"],
             "EXACT_NATIVE_ORIGINAL_CP10_RESTORE")
        state = project(self.native, payload, 10)
        need(state["full_boundary_SHA256"] == CP10_BOUNDARY and state["next_batch_cursor"] == 2
             and state["next_global_step"] == 11, "EXACT_ORIGINAL_THIRD_CURSOR_AFTER_CP10")
        self.restore = state
        self.worker.write(self.root / "restored.json", state)

    def before_model(self, model, batch, step, cache_entry, batches):
        from vggt.layers.patch_embed import PatchEmbed
        from torch.nn.modules import conv as conv_provider

        torch = self.torch
        need(self.restore is not None and step == 11 and cache_entry is None and batches == 8
             and (step-1) % batches == 2, "EXACT_FIRST_REAL_VGGT_CURSOR2")
        self.batch_sha = self.native._vggt_batch_content_sha256([batch])
        location = Path(inspect.getsourcefile(PatchEmbed.forward))
        expected = self.worker.UPSTREAM / "vggt/layers/patch_embed.py"
        conv_source = Path(inspect.getsourcefile(conv_provider.Conv2d.forward))
        torch_root = Path(torch.__file__).parent
        self.worker.readonly(expected)
        raw = provider.bounded(expected, 2794)
        conv_members = provider.bounded(conv_source, 128 << 10)
        need(location == expected and len(raw) == 2794 and provider.digest(raw) == PATCH_SHA
             and conv_source == (torch_root / "nn/modules/conv.py").resolve(strict=True)
             and conv_provider.Conv2d is torch.nn.Conv2d and torch.cuda.current_device() == 0,
             "EXACT_UPSTREAM_PATCH_AND_ACTIVE_NATIVE_TORCH_CONV")
        self.conv_source = dict(bytes=len(conv_members), SHA256=provider.digest(conv_members),
                                forward_line=conv_provider.Conv2d.forward.__code__.co_firstlineno,
                                patch_embed_SHA256=PATCH_SHA,
                                effective_source_readonly=bool(os.statvfs(conv_source).f_flag & os.ST_RDONLY))
        candidates = {}
        for label, patch in model.named_modules():
            if type(patch) is PatchEmbed and type(getattr(patch, "proj", None)) is torch.nn.Conv2d:
                module = patch.proj
                need(id(module) not in candidates and "forward" not in vars(module)
                     and getattr(module.forward, "__func__", None) is torch.nn.Conv2d.forward,
                     "EXACT_NATIVE_PATCH_CONV_MODULE_IDENTITY")
                candidates[id(module)] = (label + ".proj", patch)
        need(0 < len(candidates) <= 8, "EXACT_BOUNDED_NATIVE_PATCH_PROJECTIONS")

        def admit(module, args):
            if not isinstance(module, torch.nn.modules.conv._ConvNd):
                return
            need(id(module) in candidates and not self.attempted, "NO_OTHER_CONVOLUTION_BEFORE_TARGET")
            label, patch = candidates[id(module)]
            need(module_forward_is_direct(patch, module, PatchEmbed), "EXACT_ACTUAL_PINNED_PATCH_TO_CONV_CALL")

        self.hook = torch.nn.modules.module.register_module_forward_pre_hook(admit)
        for module in model.modules():
            if id(module) in candidates:
                label, patch = candidates[id(module)]
                original = module.forward
                self.assignments.append(module)
                module.forward = self.wrap(module, label, patch, PatchEmbed, original)

    def wrap(self, module, label, patch, patch_provider, original):
        def observed(*args, **kwargs):
            need(len(args) == 1 and not kwargs and not self.attempted and
                 module_forward_is_direct(patch, module, patch_provider), "EXACT_ONE_ACTUAL_PATCH_CONV_OPERAND_CALL")
            torch = self.torch
            value, = args
            self.pre = dict(request=self.grant["request"], step=self.grant["step"], original_step=ORIGINAL_STEP,
                            assigned_PCI=self.grant["pci"], boot_id=self.grant["boot"],
                            PID=os.getpid(), startticks=int(Path("/proc/self/stat").read_text().rsplit(") ", 1)[1].split()[19]),
                            global_optimizer_step=11, batch_cursor=2, batch_SHA256=self.batch_sha,
                            module=label, input=tensor(torch, value), weight=tensor(torch, module.weight),
                            bias=tensor(torch, module.bias), kernel_size=module.kernel_size, stride=module.stride,
                            padding=module.padding, dilation=module.dilation, groups=module.groups,
                            padding_mode=module.padding_mode, conv_provider=self.conv_source,
                            input_autocast=dict(enabled=torch.is_autocast_enabled("cuda"),
                               dtype=str(torch.get_autocast_dtype("cuda")), grad_enabled=torch.is_grad_enabled()),
                            runtime=provider.capture(), planned_convolutions=1, planned_optimizer_updates=0)
            need(self.pre["input_autocast"]["enabled"] is True and
                 self.pre["input_autocast"]["dtype"] == "torch.bfloat16", "EXACT_ORIGINAL_ACTIVE_BF16_AUTOCAST")
            self.worker.write(self.root / "conv-intent.json", self.pre)
            self.attempted = True
            output = original(*args, **kwargs)
            self.returned = True
            torch.cuda.synchronize()
            self.result = dict(status="synchronized", observed_convolutions=1, kernel_completed=True,
                               output=tensor(torch, output))
            raise self.stop()
        return observed

    def detach(self):
        if self.hook is not None:
            self.hook.remove()
        for module in self.assignments:
            del module.forward


def run(args):
    need(re.fullmatch("[a-f0-9]{32}", args.request) and args.request != ORIGINAL_FAILED,
         "EXACT_NEW_SINGLE_CONV_DIAGNOSTIC_SCOPE")
    package = Path(__file__).resolve().parent
    for name, digest in OWNER_PINS.items():
        path = PAIR / name
        need(path.resolve(strict=True) == path and os.statvfs(path).f_flag & os.ST_RDONLY
             and provider.digest(provider.bounded(path, 64 << 10)) == digest, "EXACT_ORIGINAL_6379_GUEST_PROVIDER")
    sys.path.insert(0, str(PAIR))
    import experiment
    import worker

    need(Path(worker.__file__) == PAIR / "worker.py" and Path(experiment.__file__) == PAIR / "experiment.py",
         "EXACT_IMPORTED_ORIGINAL_6379_GUEST")
    worker.readonly(package)
    worker.readonly(package / "provider.py")
    need(Path(provider.__file__) == package / "provider.py", "EXACT_LOADED_BOUNDED_PROVIDER_WITNESS")
    grant = worker.placement(args)
    need(grant["step"] != ORIGINAL_STEP and int(grant["step"].split(".")[-1]) > 6380
         and grant["node"] == "f13r1n01", "EXACT_NEW_N01_ONE_DCU_POST_6380")
    args.output.mkdir(mode=0o700)
    worker.write(args.output / "scope.json", dict(request=args.request, step=grant["step"], original_GPU=ORIGINAL_STEP,
                 original_pair_result_SHA256=ORIGINAL_PAIR, assigned_PCI=grant["pci"],
                 planned_convolutions=1, planned_optimizer_updates=0, once=True))
    probe = None
    report = dict(status="failed", request=args.request, step=grant["step"], assigned_PCI=grant["pci"],
                  planned_convolutions=1, planned_optimizer_updates=0, optimizer_calls=0, no_replay=True)
    try:
        original = worker.original_inputs()
        torch, native = worker.backend_runtime()
        need(torch.cuda.device_count() == 1 and original["epoch"] < grant["epoch"],
             "EXACT_ONE_CURRENT_DEVICE_AFTER_ORIGINAL")
        from gencuda import domain_overlay

        domain_overlay.verify_bundle(worker.DATA, experiment.BUNDLE)
        config = dict(domain_overlay.SETTINGS, dataset_root=str(worker.DATA), annotation_root=str(worker.DATA),
                      dataset_manifest=str(worker.DATA / "bundle.json"), dataset_sha=experiment.BUNDLE,
                      resume_from_checkpoint=str(worker.CP))
        domain_overlay.check_config(config)
        source = instrument(worker.SOURCE.read_bytes())
        implementation = dict(vars(native), _probe=Probe(worker, torch, native, args.output, grant, original))
        probe = implementation["_probe"]
        exec(compile(source, "<exact-vggt-single-conv-delta>", "exec"), implementation)
        report["runtime_delta_SHA256"] = provider.digest(source)
        result = implementation["run_vggt_training"](worker.WEIGHTS, config, args.output / "native", worker.UPSTREAM)
        need(probe.attempted and probe.returned and result is probe.result and result["kernel_completed"] is True,
             "EXACT_ONE_NATIVE_CONV_SYNCHRONIZED")
        report.update(result)
    except Exception as error:
        message = str(error)
        report.update(error_type=type(error).__name__, error_message_SHA256=provider.digest(message.encode(errors="replace")),
                      miopen_status_unknown_reported="miopenStatusUnknownError" in message,
                      failure_phase=("sync" if probe and probe.returned else
                                     "original_conv" if probe and probe.attempted else "before_conv"))
    report.update(conv_intent_exists=(args.output / "conv-intent.json").is_file(),
                  conv_call_entered=bool(probe and probe.attempted), conv_call_returned=bool(probe and probe.returned))
    if time.time() <= grant["deadline"]:
        try:
            report["after"] = provider.capture()
        except (RuntimeError, OSError, ValueError) as error:
            report["after_observation_error"] = type(error).__name__
    report["within_deadline"] = time.time() <= grant["deadline"]
    if not report["within_deadline"]:
        report["status"] = "deadline"
    worker.write(args.output / "conv-result.json", report)
    print(json.dumps({key: report[key] for key in ("status", "request", "step", "conv_call_entered",
                                                  "conv_call_returned", "optimizer_calls")}, sort_keys=True), flush=True)
    return 0 if report["status"] == "synchronized" else 2


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    verify = modes.add_parser("verify-source")
    verify.add_argument("--backend", type=Path, required=True)
    native = modes.add_parser("run")
    for field in ("request", "placement-sha"):
        native.add_argument("--" + field, required=True)
    for field in ("placement", "output"):
        native.add_argument("--" + field, type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "verify-source":
        body = instrument(args.backend.read_bytes())
        compile(body, "<exact-vggt-single-conv-delta>", "exec")
        print(json.dumps(dict(source_verified=True, derived_SHA256=provider.digest(body), actual_GPU_calls=0)))
    else:
        raise SystemExit(run(args))
