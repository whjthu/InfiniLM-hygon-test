"""Train the seven frozen SDXL rows through step 25, then restore new CP20 in a second process."""

import argparse
from hashlib import sha256
import importlib
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
import re
import stat
import sys

import input_binding as train4
import bridge
import verify
import compare_cp20 as cp
from render_backend import backend_patch

from derive import BACKEND, HELPER, SCHEMA, TRAINER, backend_source, helper_source, need, trainer_source


PIPE_MANIFEST = "b0a2515ad9a6422d83991788f6af7749bc50812ad0b4e028e52b86350c519175"
FIRST_UPDATE_SOURCE = "15145c880bd9d3ce08c09607b8ed43a93fae7ddb9f3c73459a81e7c42bcf4c63"
FIRST_UPDATE_WITNESS = "6305e21a7a85a11b6706b5fe17e7d9a6a852a68a49b7a5f4c8cf804706856568"
ORIGINAL_FIRST_UPDATE = "24624803a2f89d04f89d832c0cef459e2fda57eb3cf85092351b56c87781d2b7"
ORIGINAL_STATIC_RNG = "adee3624410f35a60be1166a275f6deda481f23c7fa69203c4c01000b75ea9a2"
TRAINER_FILE = "train_text_to_image_lora_sdxl.py"
CONFIG = dict(max_train_steps=25, checkpointing_steps=10, extra_checkpoint_steps="25",
              checkpoints_total_limit=3, warmup_steps=5, resolution=256, train_batch_size=1,
              learning_rate=1e-4, lora_rank=4, seed=20260911, gradient_checkpointing=False,
              dataloader_num_workers=0, sdxl_hip_full_checkpoint=True)


def report_file(path, value):
    raw = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    with path.open("xb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())


def source_bytes(inputs):
    return {
        TRAINER_FILE: trainer_source(inputs[0]),
        "sdxl_hip_common.py": backend_source(inputs[1]),
        "sdxl_hip_checkpoint.py": helper_source(inputs[2]),
    }


def checkpoint(helper, path, step, pins, data):
    doc = helper.preflight(path)
    need(doc["schema"] == SCHEMA and doc["step"] == step and doc["next_step"] == step + 1,
         "EXACT_NATIVE_HIP_CHECKPOINT_BOUNDARY")
    contract = doc["contract"]
    need(contract["hip"] is True and contract["data"] == data
         and contract["trainer_sha256"] == pins[TRAINER_FILE]
         and contract["helper_sha256"] == pins["sdxl_hip_checkpoint.py"]
         and contract["backend_sha256"] == pins["sdxl_hip_common.py"], "ACTIVE_HIP_STACK_CONTRACT")
    return doc


def updates(work, start, stop, records):
    return train4.check_updates(train4.read(work / "steps.ndjson", 2 << 20), start, stop, records)


def compare(continuous, resumed, source_doc, final_a, final_b, witness_a, witness_b, resume_step):
    need(len(continuous) == 25 and len(resumed) == 25 - resume_step, "PLANNED_PAIR_DENOMINATOR")
    original = continuous[resume_step:]
    need([row["global_step"] for row in original] == [row["global_step"] for row in resumed],
         "EXACT_RESUMED_UPDATE_ORDINALS")
    need(witness_a["completed_step"] == 0 and witness_b["completed_step"] == resume_step
         and witness_b["next_step"] == resume_step + 1 and witness_b["restored_full_state_exact"] is True
         and witness_b["state_sha256"] == witness_b["restored"]["state_sha256"] == source_doc["state_sha256"]
         and all(type(row[key]) is int and row[key] > 0 for row in (witness_a, witness_b)
                 for key in ("process_pid", "process_startticks"))
         and (witness_a["process_pid"], witness_a["process_startticks"]) !=
         (witness_b["process_pid"], witness_b["process_startticks"]), "NEW_PROCESS_EXACT_RESTORE_BEFORE_UPDATE")
    different = {}
    for left, right in zip(original, resumed, strict=True):
        fields = [name for name in ("sample_witness", "loss", "grad_norm") if left[name] != right[name]]
        if fields:
            different[left["global_step"]] = fields
    final_equal = final_a["state_sha256"] == final_b["state_sha256"]
    return dict(passed=not different and final_equal, first_different_update=min(different, default=None),
                differing_updates=different, final_full_state_exact=final_equal, resumed_from=resume_step,
                restored_full_state_exact=True, continuous_updates=len(continuous), resumed_updates=len(resumed),
                actual_updates=len(continuous) + len(resumed), final_step=25,
                continuous_final_state_SHA256=final_a["state_sha256"], resume_final_state_SHA256=final_b["state_sha256"],
                source_checkpoint_state_SHA256=source_doc["state_sha256"])


def load_module(path, name):
    spec = spec_from_file_location(name, path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def firstupdate_tools(root):
    for name, digest in (("run.py", FIRST_UPDATE_SOURCE), ("sdxl_cc0_witness.py", FIRST_UPDATE_WITNESS)):
        need(sha256((root / name).read_bytes()).hexdigest() == digest, "EXACT_ORIGINAL_INPUT_AND_ASSET_VERIFIER")
    sys.path.insert(0, str(root))
    try:
        return load_module(root / "run.py", "sdxl_original_firstupdate_tools")
    finally:
        sys.path.pop(0)


def run(args):
    need(sys.platform == "linux" and re.fullmatch(r"[a-f0-9]{32}", args.request) and
         args.request[:12] not in {*train4.ORIGINAL_REQUESTS, "ca9dab66b150"} and
         os.environ.get("SDXL_SINGLE_DCU_OWNER_REQUEST") == args.request
         and re.fullmatch(r"[0-9]+", os.environ.get("SLURM_STEP_GPUS", ""))
         and all(os.environ.get(key, "").isdecimal() for key in ("SLURM_JOB_ID", "SLURM_STEP_ID"))
         and (Path("/tmp/.sdxl-owner-request").read_text().strip() == args.request)
         and stat.S_IMODE(Path("/tmp").stat().st_mode) == 0o700 and Path("/tmp").stat().st_uid == os.geteuid()
         and os.environ.get("PYTHONPATH") == "/training-runtime/site"
         and args.image_id == train4.IMAGE_ID, "FRESH_HIP_RUNTIME_AND_OWNER")
    for root in (args.firstupdate_source, args.original_trainer, args.framework, args.pipeline, args.input, args.input_proof, args.original, args.archive):
        need(root.resolve(strict=True) == root and os.statvfs(root).f_flag & os.ST_RDONLY, "READONLY_ORIGINAL_MOUNTS")
    tools = firstupdate_tools(args.firstupdate_source)
    home = Path("/tmp/sdxl-home")
    home.mkdir(mode=0o700)
    db, cache = home / ".config/miopen/user-db", home / ".cache/miopen"
    for directory in (db, cache):
        directory.mkdir(mode=0o700, parents=True)
    os.environ.update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      PYTHONDONTWRITEBYTECODE="1", TOKENIZERS_PARALLELISM="false",
                      HOME=str(home), XDG_CONFIG_HOME=str(home / ".config"), TMPDIR="/tmp", TMP="/tmp", TEMP="/tmp",
                      MIOPEN_USER_DB_PATH=str(db), MIOPEN_CUSTOM_CACHE_DIR=str(cache))
    need(args.work.is_absolute() and args.work.parent.resolve(strict=True) == args.work.parent, "EXACT_DURABLE_OUTPUT")
    need(args.work == Path("/durable/once") and args.input_proof_sha == cp.INPUT,
         "EXACT_NEW_75_UPDATE_OUTPUT_AND_ORIGINAL_7_INPUTS")
    args.work.mkdir(mode=0o700)
    counters = dict(continuous_updates=None, resumed_updates=None, scientific_pass=False)
    planned = 75
    report_file(args.work / "intent.json", dict(request=args.request, planned_updates=planned, resume_from=args.resume_step,
                original_first_update_SHA256=ORIGINAL_FIRST_UPDATE, original_rng_projection_SHA256=ORIGINAL_STATIC_RNG))
    phase = "assets"
    bridge.progress(args.work, args.request, "RUNNING", 0, phase)
    try:
        tools.assets(args.pipeline, args.pipeline_manifest, PIPE_MANIFEST)
        data = train4.bind_data(args.input, args.input_proof, args.input_proof_sha, decode=True)
        records = data["records"]
        phase = "provider"
        old_backend = args.framework / "gencuda/backends/sdxl_training.py"
        old_helper = args.framework / "genmlu/sdxl_training_resume_checkpoint.py"
        sources = source_bytes(tuple(tools.read_pinned(path, pin, keep=True) for path, pin in (
            (args.original_trainer, TRAINER), (old_backend, BACKEND), (old_helper, HELPER))))
        overlay = args.work / "source"
        child_source = overlay / "examples/text_to_image"
        child_source.mkdir(parents=True)
        pins = {}
        for name, raw in sources.items():
            with (child_source / name).open("xb") as stream:
                stream.write(raw)
            pins[name] = sha256(raw).hexdigest()
        helper = load_module(child_source / "sdxl_hip_checkpoint.py", "sdxl_hip_checkpoint_readonly")
        sys.path.insert(0, str(args.framework))
        stock = importlib.import_module("gencuda.backends.sdxl_training")
        need(Path(stock.__file__) == old_backend, "EXACT_BOUND_GENCUDA")
        namespace = dict(vars(stock))
        patched = backend_patch(sources["sdxl_hip_common.py"])
        exec(compile(patched, "sdxl_hip_common.py", "exec"), namespace)
        base = dict(CONFIG, runtime_image_id=args.image_id, train_data_dir=str(args.input))
        phase = "original_native_cp25"
        archive = cp.original_archive(args.archive)
        need(pins == archive["native_result"]["source_SHA256"], "EXACT_ORIGINAL_5780_NATIVE_PROVIDERS")
        source = cp.original_path(args.original, archive, 25)
        source_doc, state = cp.state(helper, source, 25)
        need(source_doc["state_sha256"] == bridge.PARENT_STATE and source_doc["contract"]["data"] == data
             and (state["data"]["epoch"], state["data"]["consumed"]) == (3, 4),
             "EXACT_ARCHIVED_SEVEN_ROW_CP25_RESTORE_CURSOR")
        rates = bridge.lr_state(state, 25)
        next_sample = state["data"]["order"][4]
        del state
        report_file(args.work / "native-horizon-intent.json", dict(original_step=25, target_step=100,
                    scheduler="constant", positive_learning_rates=rates, initial_cursor=[3, 4],
                    initial_native_sample_id=next_sample, exact_native_providers=pins,
                    executed_backend_SHA256=sha256(patched).hexdigest(),
                    explicit_bridge_SHA256=sha256(Path(bridge.__file__).read_bytes()).hexdigest()))
        phase = "native_cp25_to100"
        resume = args.work / "resume"
        namespace["run_sdxl_training"](args.pipeline, dict(base, max_train_steps=100,
            resume_from_checkpoint=str(source), continuation100_request=args.request,
            continuation100_bootstrap=str(Path(bridge.__file__).resolve())), resume, overlay)
        phase = "seal_and_reopen"
        result = verify.inspect(args.original, resume, helper, archive, data)
        report_file(args.work / "result.json", dict(request=args.request, source_checkpoint_step=25, final_step=100,
                    **result, input_tree_SHA256=data["tree_sha256"], input_receipt_SHA256=args.input_proof_sha,
                    independent_cpu_reopen_required=True))
        bridge.progress(args.work, args.request, "COMPLETED", 75, "NATIVE_COMPUTE_AND_CHECKPOINTS_RETURNED")
        return 0
    except BaseException as error:
        counters = verify.partial(args.work)
        report_file(args.work / "result.json", dict(request=args.request, planned_updates=planned, phase=phase,
                    passed=False, independent_cpu_reopen_required=True,
                    failure_class=type(error).__name__, failure_SHA256=sha256(str(error).encode()).hexdigest(),
                    **counters, formal_domain_credit=0))
        bridge.progress(args.work, args.request, "FAILED", counters["verified_optimizer_returns"], phase,
                         type(error).__name__)
        return 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="mode", required=True)
    check = subparsers.add_parser("verify-source")
    for name in ("trainer", "backend", "helper"):
        check.add_argument("--" + name, type=Path, required=True)
    launch = subparsers.add_parser("run")
    for name in ("firstupdate-source", "original-trainer", "framework", "pipeline", "pipeline-manifest", "input", "work"):
        launch.add_argument("--" + name, type=Path, required=True)
    launch.add_argument("--input-proof", type=Path, required=True)
    launch.add_argument("--input-proof-sha", required=True)
    launch.add_argument("--resume-step", type=int, choices=(25,), required=True)
    launch.add_argument("--original", type=Path, required=True)
    launch.add_argument("--archive", type=Path, required=True)
    launch.add_argument("--request", required=True)
    launch.add_argument("--image-id", required=True)
    args = parser.parse_args()
    if args.mode == "verify-source":
        print(json.dumps({name: sha256(raw).hexdigest() for name, raw in source_bytes(
            tuple(path.read_bytes() for path in (args.trainer, args.backend, args.helper))).items()}, sort_keys=True))
        return 0
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
