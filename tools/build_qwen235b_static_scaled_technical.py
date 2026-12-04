"""Build immutable Qwen3-235B 32/64-device stage plans from the original worker."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath

from build_qwen235b_full_megatron_v4 import WORKER, derive
from build_qwen235b_original_layer_attribution import replace_exact
from check_primus_dtk_provider import read_pinned
from primus_qwen235b_hf_partition import layer_bounds

ORIGINAL_PLAN = "ff91fbc34c28df829b821a3acb7b8775c3069f2b8dd4dcf5a9de02fd37f804d0"
ORIGINAL_WORKER = "4bbdc13ef261e4ba94df7d5953eeb8f00a345687510a4931f3934b1f32c3cdfb"
ORIGINAL_CPU = "84e0a65a32e2dacbce7b730b39ec95fab2033fc9d1cc84b79bef2d5e1b95d8dd"
CPU_WORKER = "check_qwen235b_static_scaled_native.py"
SCALES = (32, 64)


def digest(raw):
    return sha256(raw).hexdigest()


def serialized(obj):
    return (json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode()


def stage_scope(cards, phase):
    if cards not in SCALES or phase not in ("startup", "update"):
        raise ValueError("Use a frozen 32/64-card startup or one-update scope")
    return f"qwen235b-original-{cards}dcu-static-{phase}-v1"


def stage_layout(pp):
    return "|".join(
        ("E" if stage == 0 else "") + f"t*{end-start}" + ("L" if stage == pp - 1 else "")
        for stage, (start, end) in enumerate(layer_bounds(pp, stage) for stage in range(pp))
    )


def replace_arg(argv, flag, original, new):
    if argv.count(flag) != 1:
        raise ValueError(f"The original CLI lacks one exact {flag}")
    i = argv.index(flag) + 1
    if argv[i] != original:
        raise ValueError(f"The original {flag} differs")
    argv[i] = new


def stage_worker(original, startup):
    if not startup:
        return original
    source = replace_exact(original.decode(), "\ndef main() -> None:", """
class BeforeLoadComplete(Exception):
    pass


def main() -> None:""")
    source = replace_exact(source, "        model = model_provider(gpt_builder, *args, **kwargs)", '''        import torch.distributed as dist

        plan_path = Path(plan["rank_receipt_directory"])
        path = plan_path / f"rank-{dist.get_rank():04d}.json"
        pp_rank = parallel_state.get_pipeline_model_parallel_rank()
        tp_rank = parallel_state.get_tensor_model_parallel_rank()
        ep_rank = parallel_state.get_expert_model_parallel_rank()
        receipt = {
            "plan_sha256": options.qwen_plan_sha256, "native_topology": topology,
            "pipeline_rank": pp_rank, "tensor_rank": tp_rank, "expert_rank": ep_rank,
            "layer_range": layer_bounds(plan["pp"], pp_rank), "memory_before_provider": before,
            "original_tensor_payload_bytes_read": 0, "optimizer_updates": 0,
            "provider_started": False, "checkpoint_written": False,
            "slurm_step": os.environ["SLURM_JOB_ID"] + "." + os.environ["SLURM_STEP_ID"],
        }
        with path.open("x", encoding="utf-8") as fp:
            json.dump(receipt, fp, sort_keys=True)
            fp.write("\\n")
            fp.flush()
            os.fsync(fp.fileno())
        dist.barrier()
        raise BeforeLoadComplete
        model = model_provider(gpt_builder, *args, **kwargs)''')
    source = replace_exact(source,
        "    pretrain(config, datasets, ModelType.encoder_or_decoder, create_sft_forward_step(), model_provider=model_on_rank)",
        """    try:
        pretrain(config, datasets, ModelType.encoder_or_decoder, create_sft_forward_step(), model_provider=model_on_rank)
    except BeforeLoadComplete:
        torch.distributed.destroy_process_group()
        return
    raise RuntimeError("The startup-only worker did not reach the before-load stop")""")
    raw = source.encode()
    compile(raw, WORKER, "exec")
    return raw


def cpu_worker(path):
    original = read_pinned(path, ORIGINAL_CPU).decode()
    source = replace_exact(original, "from qwen235b_technical_two_node_probe import exchange\n", "")
    source = replace_exact(source, "from qwen235b_v4_technical_contract import DATA_HELPER, HELPER_SHA, NORM, NORM_SHA, expected_ranks, frozen_rows, json_sha",
        """from qwen235b_v4_technical_contract import DATA_HELPER, HELPER_SHA, NORM, NORM_SHA, frozen_rows, json_sha
from qwen235b_static_scaled_native import expected_ranks, stage_layout""")
    source = replace_exact(source, "    if (rank not in (0, 1) or nodes[rank] != node or os.environ[\"SLURM_JOB_ID\"] != parent",
        "    if (not 0 <= rank < len(nodes) or nodes[rank] != node or os.environ[\"SLURM_JOB_ID\"] != parent")
    source = replace_exact(source, 'os.environ["SLURM_NTASKS"] != "2"):', 'int(os.environ["SLURM_NTASKS"]) != len(nodes)):')
    source = replace_exact(source,
        '    required = (4, 4, 4, 1, 1, True, True, 94, 128, 4, 512, True, 0, 1, "local", "Et*23|t*24|t*24|t*23L")',
        '    required = (4, plan["pp"], 4, 1, 1, True, True, 94, 128, 4, 512, True, 0, 1, "local", stage_layout(plan["pp"]))')
    source = replace_exact(source, "    duration = exchange(nodes, rank, port, plan_sha)\n", "")
    source = replace_exact(source, '"available_host_memory_mib": available, "tcp_roundtrip_seconds": duration,',
        '"available_host_memory_mib": available,')
    source = replace_exact(source, 'nargs=2, required=True)', 'nargs="+", required=True)')
    source = replace_exact(source, "does not match two exact nodes", "does not match the exact multi-node placement")
    raw = source.encode()
    compile(raw, CPU_WORKER, "exec")
    return raw


def build_scaled(original_worker, original_plan, original_cpu, output):
    worker, plan_bytes = derive(original_worker, original_plan)
    if digest(worker) != ORIGINAL_WORKER or digest(plan_bytes) != ORIGINAL_PLAN:
        raise ValueError("The exact .4517 source or plan failed to reproduce")
    original = json.loads(plan_bytes)
    cpu = cpu_worker(original_cpu)
    output.mkdir()
    inventory = {}
    for cards in SCALES:
        pp, nodes = cards // 4, cards // 8
        for phase in ("startup", "update"):
            scope = stage_scope(cards, phase)
            entry = stage_worker(worker, phase == "startup")
            argv = original["megatron_argv_candidate"][:]
            replace_arg(argv, "--pipeline-model-parallel-size", "4", str(pp))
            replace_arg(argv, "--pipeline-model-parallel-layout", stage_layout(4), stage_layout(pp))
            plan = {
                **original, "scope": scope, "scaled_phase": phase, "pp": pp,
                "state": "UNSIGNED_NATIVE_TECHNICAL", "entry_sha256": digest(entry),
                "prior_whole_plan_sha256": ORIGINAL_PLAN,
                "rank_receipt_directory": str(PurePosixPath(original["shared_root"]) / "results" / scope / "ranks"),
                "megatron_argv_candidate": argv,
                "resources": {**original["resources"], "cards": cards, "full_nodes": nodes,
                    "assignment": "One static GPU process per visible card on one Slurm parent",
                    "pipeline_layer_cuts": [layer_bounds(pp, rank)[0] for rank in range(pp)] + [94]},
            }
            package = output / scope
            package.mkdir()
            inventory[scope] = {}
            for name, raw in ((WORKER, entry), (CPU_WORKER, cpu), ("plan.json", serialized(plan))):
                with (package / name).open("xb") as stream:
                    stream.write(raw)
                inventory[scope][name] = digest(raw)
    with (output / "manifest.json").open("xb") as stream:
        stream.write(serialized(inventory))
    return inventory


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--old-worker", type=Path, required=True)
    cli.add_argument("--old-plan", type=Path, required=True)
    cli.add_argument("--old-cpu", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    print(json.dumps(build_scaled(args.old_worker, args.old_plan, args.old_cpu, args.output), sort_keys=True))
