"""Read-only binding for the MiniCPM OFF checkpoint produced by 1103606.5725."""

from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import step4_binding as step4


SOURCE_REQUEST = "e4f813cd3661443a896f56ff19dbb02c"
SOURCE_RUN = PurePosixPath(
    "/public/home/aclsylqidf/hygon-inference-refactor-20261014/results/"
    "training-minicpm-off-order2-miopen-e4f813cd3661"
)
CHECKPOINT = step4.CHECKPOINT
PLAN_SHA = "b484b4ac53b928ff7f7300e39d33ebe9f55e7d2c757f69dbd67668b6d331e73e"
FIRST_TWO_SHA = "89fae0c492a9f5716e95b01fd75b9303c02528d5cfe1698c7c86537bf696552e"
INVENTORY_SHA = "2e3af8a88c97c60e6e39557153e7c9d2710e37b8b14f98af8c77ea51e2f439ff"
ORDER_SHA = "89edad3f89b1a11d8f9f529607e5fba94ddb8b3ad473bcbd7ea202acc52ce208"
CALLBACK = 'minicpm_off_half_cp3_native_cp4'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_plan(raw, run, port):
    """Edit only placement, the callback, and native resume flags in the actual command."""
    require(sha256(raw).hexdigest() == PLAN_SHA, "MiniCPM producer command changed")
    plan = json.loads(raw)
    return resume_plan(plan, run, port)


def resume_plan(plan, run, port):
    source, run = SOURCE_RUN, PurePosixPath(run)
    require(run.parent == source.parent and run != source and ".." not in run.parts,
            "Resume must write to a separate results directory")
    require(type(port) is int and 1024 <= port < 65536, "Invalid resume rendezvous port")
    require(plan["planned_optimizer_updates"] == 2 and plan["checkpoint_steps"] == [2]
            and plan["nominal_max_steps"] == 25 and plan["physical_rows"] == 800,
            "Unexpected producer schedule or data view")
    argv = list(plan["command"])
    entry = "framework/vlm/runtime/swift_entry.py"
    require(argv[:2] == [str(source / entry), "sft"], "Unexpected native Swift entry")

    def replace(value, replacement):
        require(argv.count(value) == 1, "Missing or ambiguous producer argument: " + value)
        argv[argv.index(value)] = replacement

    for option, value in {
        "--dataset": str(source / "view/training800.jsonl"),
        "--max_steps": "25", "--save_steps": "10", "--warmup_steps": "5",
        "--per_device_train_batch_size": "1", "--gradient_accumulation_steps": "4",
        "--attn_impl": "sdpa", "--torch_dtype": "bfloat16", "--optim": "adamw_torch",
        "--lr_scheduler_type": "cosine", "--gradient_checkpointing": "false",
        "--freeze_vit": "true", "--freeze_aligner": "true",
    }.items():
        require(argv.count(option) == 1 and argv[argv.index(option) + 1] == value,
                "Producer recipe differs: " + option)
    require(not set(argv) & {"--resume_from_checkpoint", "--resume_only_model", "--ignore_data_skip"},
            "Producer command already has resume arguments")
    argv[0] = str(run / entry)
    replace(str(source / "continuous/train"), str(run / "resumed/train"))
    replace(str(source / "src/off_callback.py"), str(run / "src/resume_callback.py"))
    replace("minicpm_off_two_updates", CALLBACK)
    argv += ["--resume_from_checkpoint", str(CHECKPOINT), "--resume_only_model", "false",
             "--ignore_data_skip", "false"]
    env = dict(plan["environment_overrides"])
    require(env["NPROC_PER_NODE"] == "8" and env["CUDA_VISIBLE_DEVICES"] == "0,1,2,3,4,5,6,7"
            and str(port) != env["MASTER_PORT"], "Resume requires eight ranks and a fresh port")
    env["MASTER_PORT"] = str(port)
    return dict(command=argv, environment_overrides=env, source_request=SOURCE_REQUEST,
                checkpoint=str(CHECKPOINT), checkpoint_steps=[4],
                first_update=4, last_update=4, planned_optimizer_updates=1, source_CP3_inventory_SHA256=step4.INVENTORY_SHA,
                planned_microbatches_per_rank=4, planned_native_forwards=32)


def load_source_checkpoint(order):
    """Close the original result, inventory and rank-owned optimizer proofs."""
    run = Path(SOURCE_RUN)
    result, _ = order.read_bound(run / "off-first-two.json", 65536, json.load,
                                 {"bytes": 2482, "SHA256": FIRST_TWO_SHA})
    inventory_pin = {"bytes": 2130, "SHA256": INVENTORY_SHA}
    require(result["request"] == SOURCE_REQUEST and result["checkpoint_inventory"] == inventory_pin,
            "MiniCPM producer result or checkpoint inventory does not match")
    inventory, _ = order.read_bound(run / "continuous-checkpoint-2-files.json", 32768,
                                    json.load, inventory_pin)
    require(inventory["global_step"] == 2 and inventory["member_count"] == 14,
            "MiniCPM checkpoint must contain the complete step-2 training state")
    proof, groups, moments = order.read_rank_proof(run, SOURCE_REQUEST, inventory)
    summary_pin = {"bytes": 2202, "SHA256": ORDER_SHA}
    summary, _ = order.read_bound(run / order.SUMMARY, 65536, json.load, summary_pin)
    require(result["optimizer_order_summary"] == summary_pin and proof == summary,
            "MiniCPM eight-rank optimizer order is not the archived producer order")
    return inventory["files"], groups, moments, proof


def verify_live_optimizer(order, optimizer, model, groups, moments, torch):
    """Compare native AdamW state by live named parameter, including same-shaped slots."""
    current = order.capture_final(optimizer, model, groups, torch)
    require(current == moments, "Restored AdamW moments differ for named parameters")
