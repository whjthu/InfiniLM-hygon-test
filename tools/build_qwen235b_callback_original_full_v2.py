"""Build the 64-DCU Qwen original-weight worker using the real Megatron provider route."""

from argparse import ArgumentParser
import json
from pathlib import Path, PurePosixPath

from build_qwen235b_full_megatron_v4 import WORKER
from build_qwen235b_original_layer_attribution import replace_exact
from build_qwen235b_static_scaled_technical import CPU_WORKER, digest, serialized
from check_primus_dtk_provider import read_pinned

SCOPE = "qwen235b-original-64dcu-static-callback-one-update-v2"
NATIVE = "qwen235b_static_scaled_native.py"
CONFIG = "qwen235b_callback_pretrain_config.py"
PINS = {
    "plan.json": "f59ca77d2f5c490f83e0fd43c9cf8ca5c9d47065297d8eee13c27e7486a002b8",
    WORKER: "4bbdc13ef261e4ba94df7d5953eeb8f00a345687510a4931f3934b1f32c3cdfb",
    CPU_WORKER: "e1924fb7adb349ea1810be1cf34754ce4718d456723c87160825f87c11bc1bfe",
    NATIVE: "479ef00f57139e0ad0606329903264cbc643057a5786c2035348e336bc390d0b",
}


def make_worker(old):
    text = replace_exact(old, "    from megatron.training.argument_utils import gpt_config_from_args, pretrain_cfg_container_from_args",
        "    from qwen235b_callback_pretrain_config import callback_config")
    text = replace_exact(text, "    config = pretrain_cfg_container_from_args(args, gpt_config_from_args(args))",
        "    config = callback_config(args)")
    text = replace_exact(text, "        model = model_provider(gpt_builder, *args, **kwargs)",
        """        rank = torch.distributed.get_rank()
        start = Path(plan["rank_receipt_directory"]) / f"before-load-rank-{rank:04d}.json"
        receipt = {"rank": rank, "plan_sha256": options.qwen_plan_sha256, "native_topology": topology,
                   "memory_before_provider": before, "original_tensor_payload_bytes_read": 0,
                   "optimizer_updates": 0, "model_constructed": False, "cfg_model_present": False,
                   "slurm_step": os.environ["SLURM_JOB_ID"] + "." + os.environ["SLURM_STEP_ID"]}
        with start.open("x", encoding="utf-8") as stream:
            json.dump(receipt, stream, sort_keys=True, allow_nan=False)
            stream.write("\\n")
            stream.flush()
            os.fsync(stream.fileno())
        # No rank may construct or load before all 64 actual provider callbacks reach this point.
        torch.distributed.barrier(device_ids=[torch.cuda.current_device()])
        model = model_provider(gpt_builder, *args, **kwargs)""")
    return text.encode()


def make_cpu(old):
    text = replace_exact(old, "from check_primus_dtk_provider import read_pinned",
        "from check_primus_dtk_provider import read_pinned\nfrom qwen235b_callback_pretrain_config import check_installed_callback")
    text = replace_exact(text, "    checkpoint = Path(plan[\"checkpoint\"])",
        "    callback = check_installed_callback(args, plan)\n    checkpoint = Path(plan[\"checkpoint\"])")
    text = replace_exact(text, '"data": data, "rank_copy_plan": rank_bytes,', '"data": data, "rank_copy_plan": rank_bytes, "native_callback_gate": callback,')
    return text.encode()


def make_native(old):
    text = replace_exact(old, 'or plan["scope"] != f"qwen235b-original-{8*n}dcu-static-{phase}-v1"',
        f'or (plan["scope"], n, phase) != ("{SCOPE}", 8, "update")')
    text = replace_exact(text, '"launch_qwen235b_original_megatron_technical.py", *HOLD_FILES}',
        f'"launch_qwen235b_original_megatron_technical.py", "{CONFIG}", "prior_failure.json", *HOLD_FILES}}')
    text = replace_exact(text, '        records.append({"node": name, "route": route, "native": checked})',
        """        callback = checked["native_callback_gate"]
        if (callback["baseline_bypasses_callback"] is not True or callback["fixed_invokes_supplied_callback"] is not True
                or callback["actual_native_setup_model_and_optimizer"] is not True
                or callback["actual_native_get_model"] is not True
                or callback["optimizer_constructed"] is not False or callback["model_constructed"] is not False
                or callback["checkpoint_payload_bytes_read"] != 0 or callback["optimizer_updates"] != 0):
            raise ValueError("The installed CPU branch did not enter the supplied callback exclusively")
        records.append({"node": name, "route": route, "native": checked})""")
    start = text.index('            if plan["scaled_phase"] == "update":\n')
    stop = text.index("        if root.exists():\n", start)
    text = text[:start] + """            failed = accounting("1194900.4562")
            basis = json.loads(read_pinned(path.parent / "prior_failure.json", claim["files"]["prior_failure.json"]))
            if (failed["State"] != "FAILED" or failed["ExitCode"] != "1:0" or basis["before_load_rank_proofs"] != 0
                    or basis["oom_ranks"] != 32 or basis["observed_original_optimizer_updates"] != 0
                    or basis["actual_setup_source_sha256"] != "d968ef8216f63d6373372190ac895fc905234c116bba3e804d2951876e6ad98c"):
                raise ValueError("The exact native callback-bypass terminal is required")
""" + text[stop:]
    return text.encode()


def build(prior, native, config, output):
    previous = json.loads(read_pinned(prior/"plan.json", PINS["plan.json"]))
    if previous["scope"] != "qwen235b-original-64dcu-static-update-v1" or previous["pp"] != 16:
        raise ValueError("Wrong original full Qwen 64-DCU plan")
    worker = make_worker(read_pinned(prior/WORKER, PINS[WORKER]).decode())
    plan = {**previous, "scope": SCOPE, "entry_sha256": digest(worker),
        "rank_receipt_directory": str(PurePosixPath(previous["shared_root"]) / "results" / SCOPE / "ranks"),
        "prior_exact_scale_plan_sha256": PINS["plan.json"]}
    files = {WORKER:worker, CPU_WORKER:make_cpu(read_pinned(prior/CPU_WORKER, PINS[CPU_WORKER]).decode()),
        NATIVE:make_native(read_pinned(native, PINS[NATIVE]).decode()), CONFIG:config.read_bytes(),
        "plan.json":serialized(plan)}
    for name, raw in files.items():
        if name.endswith(".py"):
            compile(raw, name, "exec")
    pins = {name:digest(raw) for name,raw in files.items()}
    output.mkdir()
    for name, raw in {**files, "manifest.json":serialized(pins)}.items():
        with (output/name).open("xb") as stream:
            stream.write(raw)
    return pins


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--prior", type=Path, required=True)
    cli.add_argument("--old-native", type=Path, required=True)
    cli.add_argument("--config", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    a = cli.parse_args()
    print(json.dumps(build(a.prior,a.old_native,a.config,a.output),sort_keys=True))
