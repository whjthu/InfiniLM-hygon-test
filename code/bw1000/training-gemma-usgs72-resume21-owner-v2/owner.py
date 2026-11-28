"""Stage and verify one private Gemma CP20→21 diagnostic; never submit Slurm."""

import argparse
import ctypes
from hashlib import sha256
from importlib import metadata
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path, PurePosixPath
import re
import socket
import stat
import sys
import time

HERE = Path(__file__).resolve().parent
R = Path("/public/home/aclsylqidf/hygon-inference-refactor-20261014")
ORIGINAL = R / "results/training-gemma-usgs72-fresh-initial-domain25-v1"
CORE = R / "incoming/training-gemma-usgs72-fresh-initial-domain25-v1-source"
MODEL_ROOT = R / "results/training-gemma-original-model-v1"
MODEL = MODEL_ROOT / "gemma-3-4b-it"
MEDIA = R / "results/training-gemma-usgs-render72-native-CPU-v1/data/train/media"
CHECKPOINT = ORIGINAL / "continuous/train/checkpoint-20"
VIEW = ORIGINAL / "view/train800-swift.jsonl"
SWIFT = R / "results/training-vlm-swift-offline-runtime-v1"
TRANSFORMERS = R / "results/training-minicpm-hygon-processor-r2/cpu/runtime-site"
IMAGE = R / "containers/dtk26-sandbox-r1"
PARENT, NODE, UID = "1103606", "f13r1n12", 154459
LIGHT = "acece24b93f645c3b4236c266e632bc866a535b83652befb7fde598547a9d539"
ORIGINAL_GATE = "ba9e7917eb04b298de2104aa5fce80f38b19aa39486d18a2f1f681f446c07a09"
ORIGINAL_STAGE = "f10d27753331d6ea085084af202a571a09880d69e86164e4c914cbcfbfe59fa0"
FRAMEWORK = "40ed7488227fffc4da0a34353fc711c8720c0ebc407040fc61e748b2a7d24329"
RUNTIME = "2bf81432130fa7c69920753f1666ce5cafedaecefe941327a268ad86d6412b10"
TRAINER = "c1a56423fcfcf9cfec6847467ffb2e2c8a9a9e8cc1836b82c87ed0c81e504be0"
VIEW_SHA = "74fd9aad043441b7e29578223605a0030a93c5c9614057707b381175cda9a0cc"
MODEL_BINDING = "46428e251757e386835e2832a32308a6a07178d9ef776a3ea1b70062c5cf77b3"
BINDING = "7bd0b8e46b164ef179ac59a2525322dfb50b6802e3a277c45113a4e9bc6cc8a1"
ORIGINAL_TRAINING = "247fa3682a114542ac3640fbc726aaae"
ORIGINAL_CP20_RECEIPT = "8640239b01279a59261e1b370e5f8aebd833b11f31d60662c2a19643f7ad2040"
PREDECESSOR_REQUEST = "beee3228972146a0a68d2fc4f23fcaa1"
ORIGINAL_CORRECTED_STEP = "1103606.851"
ORIGINAL_SUPERSEDED_STEP = "1194900.851"
CORRECTION_ID = "c8c5d73277c44ad4bffe402e0afe39d6"
CORRECTION = R / "results" / ("gemma-cp20-actual-original-accounting-correction-" + CORRECTION_ID + ".json")
CORRECTION_SHA = "ff0bd49ad981ccb4147d25ca9378fd23662db2a434af502386723825c379e778"
HYHAL_HOST = Path("/usr/local/hyhal")
HYHAL_GUEST = Path("/opt/hyhal")
CP20_NAMES = {"adapter_config.json", "adapter_model.safetensors", "trainer_state.json", "args.json",
              "optimizer.pt", "scheduler.pt", *(f"rng_state_{i}.pth" for i in range(8))}
HEX = re.compile(r"[a-f0-9]{64}")
STEP = re.compile(PARENT + r"\.\d+")
PCI = re.compile(r"[a-f0-9]{4,8}:[a-f0-9]{2}:[a-f0-9]{2}\.[0-7]")
UTC = re.compile(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d")
OVERLAY = {"vlm/plugins/gemma_domain_continuous.py", "vlm/plugins/gemma_domain_resume.py",
           "vlm/runtime/resume_witness.py", "vlm/runtime/forward_context_state.py", "vlm/runtime/first_tail.py"}


def need(ok, code):
    if not ok:
        raise ValueError(code)


def wire(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def digest(value):
    return sha256(value).hexdigest()


def put(path, value):
    raw = wire(value)
    with path.open("xb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    return digest(raw)


def canonical(path, mode):
    info = path.lstat()
    need(path.is_absolute() and path.resolve(strict=True) == path and mode(info.st_mode), "CANONICAL_REGULAR_OR_DIR")
    return info


def nofollow(path, limit, pin=None, *, keep=True, check=lambda: None, allow_empty=False):
    before = canonical(path, stat.S_ISREG)
    need((0 if allow_empty else 1) <= before.st_size <= limit and (pin is None or HEX.fullmatch(pin)), "BOUNDED_PINNED_FILE")
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0))
    pieces, h, total = [], sha256(), 0
    with os.fdopen(fd, "rb") as stream:
        opened = identity(os.fstat(stream.fileno()))
        # Windows exposes a different ctime meaning through the FD stat API.
        extent = 4 if os.name == "nt" else 5
        need(opened[:extent] == identity(before)[:extent], "ORIGINAL_FD_IDENTITY")
        while True:
            check()
            data = stream.read(min(1 << 20, limit - total + 1))
            if not data:
                break
            total += len(data)
            need(total <= limit, "FILE_EXCEEDED_BOUND")
            h.update(data)
            if keep:
                pieces.append(data)
        need(identity(os.fstat(stream.fileno())) == opened, "STABLE_OPEN_FILE_IDENTITY")
    need(total == before.st_size and identity(path.lstat()) == identity(before)
         and (pin is None or h.hexdigest() == pin), "EXACT_SOURCE_LENGTH_HASH_IDENTITY")
    return (b"".join(pieces) if keep else None), dict(bytes=total, SHA256=h.hexdigest(), file_identity=identity(before))


def identity(info):
    return [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns]


def document(path, pin=None, limit=1 << 20):
    return json.loads(nofollow(path, limit, pin)[0])


def scope(request):
    need(re.fullmatch(r"[a-f0-9]{32}", request) and request[:12] not in
         {"247fa3682a11", "66e39b4b1aeb", PREDECESSOR_REQUEST[:12]}, "EXACT_NEW_REQUEST")
    return R / "results" / ("training-gemma-usgs72-resume21-light-" + request)


def label(request):
    scope(request)
    return "gemma-usgs72-resume21-" + request[:12]


def safe_member(name):
    item = PurePosixPath(name)
    need(not item.is_absolute() and ".." not in item.parts and item.as_posix() == name and item.parts,
         "SAFE_FRAMEWORK_MEMBER")
    return item


def match_file(path, expected, check=lambda: None, *, keep=True):
    need(type(expected["bytes"]) is int and 0 <= expected["bytes"] <= 512 << 20
         and HEX.fullmatch(expected["SHA256"]), "EXACT_BOUNDED_FILE_PIN")
    raw, stamp = nofollow(path, expected["bytes"], expected["SHA256"], keep=keep, check=check, allow_empty=True)
    need(stamp["bytes"] == expected["bytes"], "EXACT_MEMBER_EXTENT")
    return raw, stamp


def load_light(folder):
    manifest = document(folder / "SOURCE_FILES.json", LIGHT, 16 << 10)
    need(set(manifest) == {"prepare.py", "first_tail.py", "HANDOFF.md", "test_local.py"},
         "EXACT_PUBLISHED_LIGHT_SOURCE_SET")
    sources = {name: match_file(folder / name, manifest[name])[0] for name in ("prepare.py", "first_tail.py")}
    spec = spec_from_file_location("gemma_resume21_existing_light_source", folder / "prepare.py")
    module = module_from_spec(spec)
    exec(compile(sources["prepare.py"], str(folder / "prepare.py"), "exec"), module.__dict__)
    return module


def checkpoint_gate(gate):
    need(gate["request_id"] == ORIGINAL_TRAINING and gate["passed"] is gate["independent_passed"]
         is gate["accounting_C0"] is gate["owned_cleanup_passed"] is True
         and gate["arm"] == "continuous" and gate["actual_updates"] == 25 and gate["ranks_completed"] == 8
         and gate["microbatches_per_rank"] == 100 and set(gate["checkpoint20_files"]) == CP20_NAMES,
         "EXACT_ORIGINAL_851_AND_CP20_14_MEMBER_GATE")
    return gate["checkpoint20_files"]


def bounded_clock(seconds):
    deadline = time.monotonic() + seconds

    def check():
        need(time.monotonic() < deadline, "SOURCE_VERIFICATION_DEADLINE")
    return check


def install_framework(original_manifest, light, root, context, check):
    expected = original_manifest["files"]
    need(len(expected) == 396 and "vlm/runtime/first_tail.py" not in expected
         and "vlm/runtime/swift_entry.py" in expected, "EXACT_ORIGINAL_396_FRAMEWORK_SHAPE")
    overlay = root / "overlay"
    generated = light.overlay(ORIGINAL / "framework", context, overlay)
    need(set(generated) == OVERLAY, "EXACT_FIVE_LIGHT_OVERLAY_MEMBERS")
    members = {}
    for name in sorted(set(expected) | OVERLAY):
        safe_member(name)
        # Verify original replaced source bytes too, when they are in the frozen framework.
        original = match_file(ORIGINAL / "framework" / name, expected[name], check)[0] if name in expected else None
        raw = match_file(overlay / name, generated[name], check)[0] if name in generated else original
        dest = root / "framework" / name
        dest.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with dest.open("xb") as stream:
            stream.write(raw)
        members[name] = dict(bytes=len(raw), SHA256=digest(raw))
    return members


def available_runtime(binding, *, actionable):
    need(binding["trainer"]["SHA256"] == TRAINER and binding["imports_Torch"] is False,
         "EXACT_ORIGINAL_RUNTIME_BINDING")
    if actionable:
        versions = {name: metadata.version(name) for name in binding["versions"]}
        path = Path(metadata.distribution("transformers").locate_file("transformers/trainer.py")).resolve(strict=True)
        need(versions == binding["versions"] and path == Path(binding["trainer"]["path"]),
             "EXACT_DEPLOYED_TRANSFORMERS_TRAINER_AND_RUNTIME")
        match_file(path, binding["trainer"], keep=False)


def verify_correction(value):
    rows = [
        ["1103606.851", "training-gemma-usgs72-continuous25-supervisor-v2-gpu", "COMPLETED", "0:0", "183", NODE,
         "cpu=64,gres/dcu=8,mem=224000M,node=1", "2026-11-22T00:46:09", "2026-11-22T00:49:12"],
        ["1103606.852", "training-gemma-usgs72-continuous25-supervisor-v2-post", "COMPLETED", "0:0", "0", NODE,
         "cpu=2,mem=4G,node=1", "2026-11-22T00:49:15", "2026-11-22T00:49:15"],
        ["1103606.853", "gemma-usgs72-original851-independent-terminal-v2", "COMPLETED", "0:0", "1", NODE,
         "cpu=2,mem=4G,node=1", "2026-11-22T00:49:25", "2026-11-22T00:49:26"],
    ]
    need(wire(value) == wire(dict(request=CORRECTION_ID, rc=0, original_checkpoint_scope=ORIGINAL_TRAINING,
         original_step_actual=ORIGINAL_CORRECTED_STEP, mistaken_previous_accounting_id=ORIGINAL_SUPERSEDED_STEP,
         actual_accounting=rows, old_checkpoint_content_receipt_SHA256=ORIGINAL_CP20_RECEIPT,
         validated_same_current_inode_and_exact_bytes_unchanged=14, underlying_original_gate_SHA256=ORIGINAL_GATE,
         file_bytes_rehashed_in_this_request=0, prior_bytes_independently_cached=358258232, no_Slurm_launch=True)),
         "ORIGINAL_CP20_CORRECTION_AND_THREE_EXACT_ROLES")
    return rows


def stage(args):
    step = os.environ.get("SLURM_JOB_ID", "") + "." + os.environ.get("SLURM_STEP_ID", "")
    need(hasattr(os, "geteuid") and os.geteuid() == UID and socket.gethostname().split(".")[0] == NODE
         and STEP.fullmatch(step) and all(os.environ.get(name) == "-1" for name in
             ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"))
         and os.environ.get("SLURM_STEP_GPUS") in (None, "", "(null)") and 20 <= args.budget <= 180,
         "EXACT_ZERO_GRES_SOURCE_STAGE")
    root = scope(args.request)
    verify_correction(document(CORRECTION, CORRECTION_SHA, 32 << 10))
    readonly(CORRECTION)
    light = load_light(args.light)
    verify_source(args.manifest_sha)
    plan = light.plan(ORIGINAL / "resumed-plan.json", args.request, args.port)
    need(plan["framework"] == str(root / "framework") and plan["resume_from_checkpoint"] == str(CHECKPOINT)
         and plan["native_skip"] == 80 and plan["nominal_max_steps"] == 25 and plan["stop_after_update"] == 21
         and plan["forwards_per_rank_planned"] == 4 and plan["world_size"] == 8, "EXACT_DERIVED_NATIVE_PLAN")
    check = bounded_clock(args.budget)
    for source in (ORIGINAL, CORE, MODEL_ROOT, MEDIA, Path("/swift-runtime"), Path("/minicpm-transformers")):
        readonly(source)
    root.mkdir(mode=0o700)
    scope_stage = root / "stage"
    scope_stage.mkdir(mode=0o700)
    put(scope_stage / "intent.json", dict(request=args.request, original_851=ORIGINAL_CORRECTED_STEP, planned_GPU=0,
                                        original_CP20_correction_SHA256=CORRECTION_SHA,
                                        source_manifest_SHA256=args.manifest_sha))
    try:
        old = document(ORIGINAL / "stage-complete.json", ORIGINAL_STAGE, 256 << 10)
        need(old["passed"] is True and old["training_request_id"] == ORIGINAL_TRAINING and old["framework_files"] == 396,
             "EXACT_ORIGINAL_STAGING_EVIDENCE")
        entries = checkpoint_gate(document(ORIGINAL / "continuous-independent-terminal.json", ORIGINAL_GATE, 16 << 10))
        pins = {name: dict(bytes=entry["bytes"], SHA256=entry["SHA256"]) for name, entry in entries.items()}
        need(sum(item["bytes"] for item in pins.values()) == 358258232, "EXACT_CURRENT_CP20_AGGREGATE_EXTENT")
        checkpoints = {name: match_file(CHECKPOINT / name, value, check, keep=False)[1] for name, value in pins.items()}
        cursor = document(CHECKPOINT / "trainer_state.json", pins["trainer_state.json"]["SHA256"], 256 << 10)
        cp_args = document(CHECKPOINT / "args.json", pins["args.json"]["SHA256"], 64 << 10)
        need(cursor["global_step"] == 20 and cursor["max_steps"] == cp_args["max_steps"] == 25
             and cp_args["gradient_accumulation_steps"] == 4 and cp_args["per_device_train_batch_size"] == 1,
             "EXACT_ORIGINAL_CP20_CURSOR_AND_RECIPE")
        runtime = document(ORIGINAL / "runtime-binding.json", RUNTIME, 16 << 10)
        available_runtime(runtime, actionable=True)
        config = dict(case="T02.sft", dataset_SHA256=VIEW_SHA, binding=str(ORIGINAL / "structural-binding.json"),
                      checkpoint_step=20, checkpoint=str(CHECKPOINT), checkpoint_files=pins, trainer_SHA256=TRAINER)
        view, view_stamp = nofollow(VIEW, 602794, VIEW_SHA)
        need(len(view) == 602794 and len(view.splitlines()) == 800, "EXACT_EIGHT_HUNDRED_ORIGINAL_EXPOSURES")
        media = {json.loads(line)["images"][0] for line in view.splitlines()}
        need(len(media) == 12 and all(Path(path).is_relative_to(MEDIA) for path in media), "TRAIN_ONLY_MEDIA_SCOPE")
        # Archive .851 covers original media bodies and full model shards. Rebind current file identities.
        model = document(CORE / "MODEL_BINDING.json", MODEL_BINDING, 64 << 10)
        need(model["target_model_directory"] == str(MODEL) and len(model["files"]) == 16
             and model["actual_full_target_weight_SHA_verified"] is True, "EXACT_ORIGINAL_FULL_MODEL16_EVIDENCE")
        media_stamps = {path: stage_reference(Path(path), old["reads"][path]) for path in sorted(media)}
        model_stamps = {name: stage_reference(MODEL / name, old["reads"][str(MODEL / name)], model["files"][name])
                        for name in model["files"]}
        nofollow(ORIGINAL / "structural-binding.json", 106000, BINDING)
        framework = install_framework(document(ORIGINAL / "fresh-framework-files.json", FRAMEWORK, 128 << 10),
                                      light, root, args.context, check)
        documents = {
            "plan.json": plan,
            "native-config.json": config,
            "framework.json": framework,
            "assets.json": dict(checkpoint=checkpoints, view=view_stamp, media=media_stamps, model=model_stamps),
        }
        bindings = {name: put(scope_stage / name, content) for name, content in documents.items()}
        outcome = dict(request=args.request, planned_step=21, passed=True, GPU_GO=False, training_ready=False,
                       stage_step=step, original_step=ORIGINAL_CORRECTED_STEP, superseded_original_step=ORIGINAL_SUPERSEDED_STEP,
                       original_CP20_correction_SHA256=CORRECTION_SHA, original_cp20_proof_SHA256=ORIGINAL_CP20_RECEIPT,
                       original_gate_SHA256=ORIGINAL_GATE, original_full_framework_files=396,
                       effective_framework_files=len(framework), cp20_verified_files=len(checkpoints),
                       cp20_verified_bytes=358258232, original_exposures=800, original_media=12,
                       original_model_files=16, trainer_SHA256=TRAINER, port=args.port,
                       source_manifest_SHA256=args.manifest_sha, light_manifest_SHA256=LIGHT, bindings=bindings)
        pin = put(scope_stage / "complete.json", outcome)
        return dict(outcome, stage_SHA256=pin)
    except Exception as exc:
        put(scope_stage / "failure.json", dict(request=args.request, passed=False, GPU_GO=False,
                                               type=type(exc).__name__, detail_SHA256=digest(str(exc).encode())))
        raise


def stage_reference(path, prior, expected=None):
    info = canonical(path, stat.S_ISREG)
    need(prior["bytes"] == info.st_size and identity(info)[1:] == prior["file_identity"][1:]
         and HEX.fullmatch(prior["SHA256"]), "STABLE_ORIGINAL_ARTIFACT_ACROSS_MOUNTS")
    if expected is not None:
        need(prior["bytes"] == expected["bytes"] and prior["SHA256"] == expected["SHA256"],
             "ORIGINAL_MODEL_SOURCE_AND_EVIDENCE_AGREE")
    return dict(bytes=info.st_size, SHA256=prior["SHA256"], file_identity=identity(info))

APPTAINER = "/public/software/apps/apptainer/1.3.4/bin/apptainer"
ADMISSION_NS = 45_000_000_000


def verify_source(pin):
    members = document(HERE / "SOURCE_FILES.json", pin, 32 << 10)
    need("owner.py" in members, "EXACT_OWNER_SOURCE_MEMBER")
    for name, expected in members.items():
        need(safe_member(name).name == name, "FLAT_OWNER_SOURCE")
        match_file(HERE / name, expected, keep=False)


def load_stage(request, pin):
    root = scope(request)
    staged = document(root / "stage/complete.json", pin, 16 << 10)
    need(staged["request"] == request and staged["passed"] is True and staged["GPU_GO"] is False
         and staged["original_gate_SHA256"] == ORIGINAL_GATE and staged["light_manifest_SHA256"] == LIGHT
         and staged["original_step"] == ORIGINAL_CORRECTED_STEP
         and staged["superseded_original_step"] == ORIGINAL_SUPERSEDED_STEP
         and staged["original_CP20_correction_SHA256"] == CORRECTION_SHA
         and staged["cp20_verified_files"] == 14 and staged["cp20_verified_bytes"] == 358258232,
         "EXACT_COMPLETE_PRIVATE_STAGE")
    names = {"plan.json", "native-config.json", "framework.json", "assets.json"}
    need(set(staged["bindings"]) == names, "EXACT_PRIVATE_STAGE_BINDINGS")
    docs = {name: document(root / "stage" / name, staged["bindings"][name]) for name in names}
    return root, staged, docs


def physical(receipt, run, phase, *, now_ns=None):
    pci = receipt["pci"]
    need(receipt["request_id"] == run["request"] and receipt["phase"] == phase and receipt["node"] == NODE
         and STEP.fullmatch(receipt["step"]) and type(receipt["monotonic_ns"]) is int
         and receipt["boot_id"] == run["boot_id"] and pci == run["pci"]
         and len(pci) == len(set(pci)) == 8 and pci == sorted(pci) and all(PCI.fullmatch(item) for item in pci)
         and receipt["kfd_holder_count"] == 0 and receipt["full_fd_inventory_performed"] is True
         and receipt["master_port"] == run["port"] and receipt["master_port_available"] is True,
         "EXACT_SCOPE_BOOT_EIGHT_PCI_NO_HOLDER_PORT")
    if now_ns is not None:
        need(0 <= now_ns - receipt["monotonic_ns"] <= ADMISSION_NS, "FRESH_NATIVE_PRE_ADMISSION")
    if phase == "post":
        need(receipt["owned_processes_remaining"] == [] and receipt["owned_registry_present"] is True
             and receipt["held_reaped"] is True, "INDEPENDENT_FULL_OWNER_CLEANUP")
    return receipt["step"]


def live_documents(args, *, current):
    run = document(args.authority, args.authority_sha, 16 << 10)
    root, staged, docs = load_stage(args.request, run["stage_SHA256"])
    need(run["request"] == args.request and run["parent"] == PARENT and run["node"] == NODE
         and run["label"] == label(args.request) and run["port"] == staged["port"]
         and run["source_manifest_SHA256"] == staged["source_manifest_SHA256"]
         and run["pre_SHA256"] == args.pre_sha and run["root_GO"] is True and run["ordinary_excluded"] is True
         and HEX.fullmatch(run["holder_release_SHA256"])
         and run["original_accounting_correction_SHA256"] == CORRECTION_SHA
         and 0 < run["native_deadline"] - run["epoch"] <= 2280
         and 120 <= run["deadline"] - run["native_deadline"] <= 2400
         and run["deadline"] - run["epoch"] <= 2400, "EXACT_FRESH_ROOT_SCOPE_AUTHORITY")
    verify_source(run["source_manifest_SHA256"])
    pre = document(args.pre, args.pre_sha, 32 << 10)
    physical(pre, run, "pre", now_ns=time.monotonic_ns() if current else None)
    return run, root, docs, pre


def gpu_argv(args):
    run, root, _, _ = live_documents(args, current=False)
    need(run["epoch"] <= time.time() < run["native_deadline"], "RENDER_INSIDE_APPROVED_EPOCH")
    need(args.authority.parent == args.pre.parent == root / "authority", "EXACT_PRIVATE_CARRIER_PATHS")
    return render_mounts(args, root)[0]


def hyhal_binding(host, guest):
    source = canonical(host, stat.S_ISDIR)
    alias = guest.lstat()
    need(stat.S_ISLNK(alias.st_mode) and Path(os.readlink(guest)) == host
         and guest.resolve(strict=True) == host, "EXACT_APPROVED_HOST_HYHAL_SYMLINK")
    target = guest.stat()
    need((source.st_dev, source.st_ino) == (target.st_dev, target.st_ino)
         and identity(host.lstat()) == identity(source) and identity(guest.lstat()) == identity(alias),
         "STABLE_HOST_HYHAL_ALIAS_OBJECT")
    return {"canonical_source": str(host), "approved_alias": str(guest),
            "target_device": source.st_dev, "target_inode": source.st_ino, "symlink": True}


def render_mounts(args, root, *, preview=False):
    hyhal = hyhal_binding(HYHAL_HOST, HYHAL_GUEST)
    canonical(IMAGE, stat.S_ISDIR)
    scratch = Path("/tmp") / ("g21-" + args.request[:12])
    mounts = [(root, root, "rw"), (root / "framework", root / "framework", "ro"),
              (root / "stage", root / "stage", "ro"), (root / "authority", root / "authority", "ro"),
              (HERE, HERE, "ro"), (CORE, CORE, "ro"), (MODEL_ROOT, MODEL_ROOT, "ro"),
              (MEDIA, MEDIA, "ro"), (ORIGINAL / "view", ORIGINAL / "view", "ro"),
              (ORIGINAL / "structural-binding.json", ORIGINAL / "structural-binding.json", "ro"),
              (ORIGINAL / "runtime-binding.json", ORIGINAL / "runtime-binding.json", "ro"),
              (CHECKPOINT, CHECKPOINT, "ro"), (SWIFT, Path("/swift-runtime"), "ro"),
              (TRANSFORMERS, Path("/minicpm-transformers"), "ro"),
              (HYHAL_HOST, HYHAL_GUEST, "ro")]
    command = [APPTAINER, "exec", "--rocm", "--no-home", "--pwd", "/"]
    files = {ORIGINAL / "structural-binding.json", ORIGINAL / "runtime-binding.json"}
    projection = []
    for source, target, mode in mounts:
        if not (preview and source == root / "authority"):
            canonical(source, stat.S_ISREG if source in files else stat.S_ISDIR)
        projection.append(dict(source=str(source), target=str(target), mode=mode,
                               validation="future_private_authority" if preview and source == root / "authority" else "host_type_canonical"))
        command += ["--bind", f"{source}:{target}:{mode}"]
    import shlex

    pythonpath = "/minicpm-transformers:/swift-runtime/site:" + str(root / "framework")
    guest = ["python3", "-B", "-u", str(HERE / "owner.py"), "worker", "--request", args.request,
             "--authority", str(args.authority), "--authority-sha", args.authority_sha,
             "--pre", str(args.pre), "--pre-sha", args.pre_sha]
    shell = ("set -euo pipefail; umask 077; ulimit -c 0; source /opt/dtk/env.sh; "
             "unset PYTHONPYCACHEPREFIX; export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1; "
             "export PYTHONPATH=" + shlex.quote(pythonpath) + "; exec " + shlex.join(guest))
    return dict(request=args.request, node=NODE, parent=PARENT, label=label(args.request) + "-gpu",
                n_tasks=1, gpus=8, cpus=64, memory_MiB=224000, scratch=str(scratch),
                exec_argv=command + [str(IMAGE), "/bin/bash", "--noprofile", "--norc", "-c", shell]), projection, hyhal


def mount_preflight(args):
    from types import SimpleNamespace

    need(sys.platform == "linux" and os.geteuid() == UID and not os.environ.get("SLURM_STEP_ID"),
         "LOGIN_ONLY_STATIC_MOUNT_PREFLIGHT")
    verify_source(args.manifest_sha)
    root, staged, _ = load_stage(args.request, args.stage_sha)
    need(staged["source_manifest_SHA256"] == args.manifest_sha and not os.path.lexists(root / "authority")
         and not os.path.lexists(root / "resumed"), "STATIC_PREFLIGHT_BEFORE_ANY_GPU_AUTHORITY")
    verify_correction(document(CORRECTION, CORRECTION_SHA, 32 << 10))
    authority = root / "authority"
    preview = SimpleNamespace(request=args.request, authority=authority / "run.json", pre=authority / "pre.json",
                              authority_sha="<FUTURE_AUTHORITY_SHA256>", pre_sha="<FUTURE_PRE_SHA256>")
    argv, matrix, hyhal = render_mounts(preview, root, preview=True)
    value = dict(passed=True, request=args.request, stage_SHA256=args.stage_sha,
                 source_manifest_SHA256=args.manifest_sha, original_accounting_correction_SHA256=CORRECTION_SHA,
                 GPU_GO=False, no_scheduler_calls=True, effective_guest_mounts_verified=False,
                 mount_matrix=matrix, hyhal_alias=hyhal, non_runnable_preview=argv)
    if args.out is not None:
        need(args.out == root / "stage" / "login-mount-preflight.json", "EXCLUSIVE_PRIVATE_STATIC_EVIDENCE_PATH")
        pin = put(args.out, value)
        return dict(value, preflight_SHA256=pin)
    return value


def readonly(path):
    need(bool(os.statvfs(path).f_flag & os.ST_RDONLY), "EXACT_EFFECTIVE_READONLY_BIND")


def hold_original(path, stamp):
    now = canonical(path, stat.S_ISREG)
    need(identity(now)[1:] == stamp["file_identity"][1:], "STAGED_ARTIFACT_CHANGED_ACROSS_MOUNTS")


def guest_devices(pre, port):
    original_manifest = document(CORE / "SOURCE_FILES.json",
                                 "d3e8a6432e89db845e527a0d32b9ff39139416d2fb08885babcb5eba67156eb1", 64 << 10)
    snapshot_body = match_file(CORE / "snapshot.py", original_manifest["files"]["snapshot.py"])[0]
    source = {"__name__": "exact_original_device_snapshot"}
    exec(compile(snapshot_body, str(CORE / "snapshot.py"), "exec"), source)
    source["NODE"] = NODE
    seen = source["snapshot"](True)
    need(seen["pci"] == pre["pci"] and seen["boot_id"] == pre["boot_id"] and seen["kfd_holder_count"] == 0,
         "KERNEL_DEVICE_CUSTODY_CHANGED")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", port))
    hip = ctypes.CDLL("libamdhip64.so")
    count = ctypes.c_int()
    need(hip.hipGetDeviceCount(ctypes.byref(count)) == 0 and count.value == 8, "ACTUAL_NATIVE_HIP_EIGHT")
    pci = []
    for index in range(count.value):
        buf = ctypes.create_string_buffer(32)
        need(hip.hipDeviceGetPCIBusId(buf, len(buf), index) == 0, "ACTUAL_NATIVE_HIP_PCI")
        value = buf.value.decode().lower()
        pci.append("0000:" + value if len(value) == 7 else value)
    need(sorted(pci) == pre["pci"], "EXACT_NATIVE_HIP_AND_PHYSICAL_PCIS")
    return pci


def worker(args):
    run, root, docs, pre = live_documents(args, current=True)
    step_id = os.environ.get("SLURM_STEP_ID", "")
    step = os.environ.get("SLURM_JOB_ID", "") + "." + step_id
    need(os.geteuid() == UID and socket.gethostname().split(".")[0] == NODE and STEP.fullmatch(step)
         and step != pre["step"] and not any(key in os.environ for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE")),
         "EXACT_UNRANKED_NATIVE_CONTAINER_UID_NODE_STEP")
    paths = Path("/proc/self/cgroup").read_text().splitlines()
    need(any(f"/job_{PARENT}/step_{step_id}/" in row + "/" for row in paths), "ACTUAL_NUMBERED_STEP_CGROUP")
    need(run["epoch"] <= time.time() < run["native_deadline"], "LIVE_NATIVE_EPOCH")
    check = bounded_clock(max(0, (ADMISSION_NS - (time.monotonic_ns() - pre["monotonic_ns"])) / 1e9))
    for path in (root / "framework", root / "stage", root / "authority", HERE, CORE, MODEL_ROOT, MEDIA,
                 ORIGINAL / "view", ORIGINAL / "structural-binding.json", ORIGINAL / "runtime-binding.json",
                 CHECKPOINT, Path("/swift-runtime"), Path("/minicpm-transformers"), Path("/opt/hyhal")):
        readonly(path)
    available_runtime(document(ORIGINAL / "runtime-binding.json", RUNTIME), actionable=True)
    assets = docs["assets.json"]
    hold_original(VIEW, assets["view"])
    for name, stamp in assets["model"].items():
        hold_original(MODEL / name, stamp)
    for path, stamp in assets["media"].items():
        hold_original(Path(path), stamp)
    need(set(assets["checkpoint"]) == CP20_NAMES, "EXACT_FOURTEEN_CP20_IDENTITIES")
    for name, stamp in assets["checkpoint"].items():
        hold_original(CHECKPOINT / name, stamp)
    for name, item in docs["framework.json"].items():
        match_file(root / "framework" / safe_member(name), item, check, keep=False)
    pci = guest_devices(pre, run["port"])
    scratch = Path("/tmp") / ("g21-" + args.request[:12])
    scratch.mkdir(mode=0o700)
    mode = canonical(scratch, stat.S_ISDIR)
    need(mode.st_uid == os.geteuid() and stat.S_IMODE(mode.st_mode) == 0o700, "EXCLUSIVE_PRIVATE_SHORT_TMP")
    put(scratch / ".scope", dict(request=args.request, step=step))
    arm = root / "resumed"
    arm.mkdir(mode=0o700)
    plan = docs["plan.json"]
    put(arm / "entry.json", dict(request=args.request, step=step, pre_SHA256=args.pre_sha,
                               stage_SHA256=run["stage_SHA256"], actual_visible_PCI=pci,
                               native_updates_planned=1, native_forwards_planned=32))
    env = dict(os.environ, **plan["environment_overrides"])
    env.update(MASTER_ADDR="127.0.0.1", TMPDIR=str(scratch), TMP=str(scratch), TEMP=str(scratch),
               NATIVE_RESUME_CONFIG=str(root / "stage/native-config.json"),
               NATIVE_RESUME_CONFIG_SHA256=digest(wire(docs["native-config.json"])),
               NATIVE_RESUME_EPOCH=str(run["epoch"]), NATIVE_RESUME_DEADLINE=str(run["native_deadline"]),
               NATIVE_RESUME_MAX_SECONDS="2400")
    check()
    os.execve(sys.executable, [sys.executable, "-B", *plan["command"]], env)


def accounting(rows, expected, stage_row):
    from datetime import datetime

    need(isinstance(rows, list) and len(rows) == 4 and all(type(row) is list and len(row) == 9
         and all(type(field) is str for field in row) and STEP.fullmatch(row[0]) for row in rows),
         "EXACT_FOUR_UTC_NINE_COLUMN_NUMBERED_ROWS")
    by_label = {row[1]: row for row in rows}
    need(len(by_label) == 4 and len({row[0] for row in rows}) == 4, "UNIQUE_FOUR_NUMBERED_PHASES")
    sequence = []
    for name, step, resources in [stage_row, *expected]:
        row = by_label[name]
        fields = row[6].split(",")
        tres = dict(field.split("=", 1) for field in fields)
        need(row[0] == step and row[2:4] == ["COMPLETED", "0:0"] and row[5] == NODE
             and row[4].isdigit() and int(row[4]) > 0 and len(fields) == len(tres)
             and tres in resources and UTC.fullmatch(row[7]) and UTC.fullmatch(row[8]),
             "EXACT_TERMINAL_AND_PHASE_TRES")
        sequence.extend(datetime.fromisoformat(value) for value in row[7:9])
    need(sequence == sorted(sequence), "INDEPENDENT_PHASE_UTC_CHRONOLOGY")


def rank_result(folder, rank):
    from math import isfinite

    docs = {}
    for name in ("result.json", "owner.json", "native-data-skip.json"):
        raw, stamp = nofollow(folder / name, 256 << 10)
        docs[name] = (json.loads(raw), stamp["SHA256"])
    result, owner, skip = (docs[name][0] for name in ("result.json", "owner.json", "native-data-skip.json"))
    need(result["rank"] == owner["rank"] == owner["local_rank"] == rank and result["world_size"] == 8
         and result["completed_global_step"] == result["diagnostic_stop_step"] == 21
         and result["diagnostic_stop_requested"] is result["declared_observation_window_complete"] is True
         and result["native_resume_window_complete"] is result["entry_state_captured"] is False
         and result["entry_state_SHA256"] is result["entry_state_step"] is None
         and result["saved_checkpoints"] == [] and len(result["RNG_loads"]) == 1
         and result["RNG_loads"][0]["global_step"] == 20 and result["RNG_loads"][0]["saved_equal"] is True
         and [step["global_step"] for step in result["steps"]] == [21]
         and skip == dict(rank=rank, before=100, skipped=80, after=20)
         and owner["PID"] > 0 and owner["startticks"] > 0
         and not (folder / "forward-entry-state.json").exists(),
         "EXACT_RANK_CP20_RESTORE_ONE_UPDATE_NO_FULL_ENTRY_DUMP")
    need(len(result["inputs"]) == len(result["outputs"]) == 4, "EXACT_FOUR_NATIVE_FORWARDS_PER_RANK")
    for index, (inp, out) in enumerate(zip(result["inputs"], result["outputs"]), 1):
        need(inp["ordinal"] == out["ordinal"] == index and inp["global_step"] == 20
             and inp["full_input"]["finite"] is out["loss"]["finite"] is True and isfinite(out["loss_scalar"]),
             "EXACT_ACTUAL_FINITE_FORWARD_ORDINAL")
    receipt = {name: info[1] for name, info in docs.items()}
    light = folder / "first-tail-forward.json"
    if rank in (0, 1):
        raw, stamp = nofollow(light, 64 << 10)
        witness = json.loads(raw)
        need(witness["rank"] == rank and witness["arm"] == "resumed"
             and (witness["global_step_before"], witness["micro_in_update"], witness["input_ordinal"]) == (20, 1, 1)
             and witness["full_input"] == result["inputs"][0]["full_input"] and "input_layout" in witness["before"]
             and witness["loss"] == {k: result["outputs"][0][k] for k in ("loss", "loss_scalar")}
             and all(set(witness[side]["RNG"]) == {"python", "numpy", "cpu", "assigned_HIP"}
                     and all(HEX.fullmatch(value) for value in witness[side]["RNG"].values())
                     and "context" in witness[side] for side in ("before", "after")),
             "EXACT_MATCHED_LIGHT_FIRST_FORWARD")
        receipt[light.name] = stamp["SHA256"]
    else:
        need(not light.exists() and not light.is_symlink(), "ONLY_TWO_LIGHT_WITNESS_RANKS")
    return (owner["PID"], owner["startticks"]), receipt


def terminal(args):
    run, root, _, pre = live_documents(args, current=False)
    _, staged, _ = load_stage(args.request, run["stage_SHA256"])
    post = document(args.post, args.post_sha, 32 << 10)
    physical(post, run, "post")
    need(post["monotonic_ns"] > pre["monotonic_ns"], "INDEPENDENT_POST_AFTER_PRE")
    entry = document(root / "resumed/entry.json")
    need(entry["request"] == args.request and entry["stage_SHA256"] == run["stage_SHA256"]
         and entry["pre_SHA256"] == args.pre_sha and sorted(entry["actual_visible_PCI"]) == run["pci"],
         "EXACT_ACTUAL_NATIVE_ENTRY")
    cpu = [dict(cpu="2", node="1", mem=mem) for mem in ("8G", "8192M")]
    gpu = [dict(cpu="64", node="1", mem=mem, **{"gres/dcu": "8"}) for mem in ("224000M", "218.75G")]
    base = run["label"]
    rows = document(args.rows, args.rows_sha, 64 << 10)
    accounting(rows, [(base + "-pre", pre["step"], cpu), (base + "-gpu", entry["step"], gpu),
                      (base + "-post", post["step"], cpu)], (base + "-stage", staged["stage_step"], cpu))
    records = [rank_result(root / f"resumed/train/resume-witness/rank-{rank:02d}", rank) for rank in range(8)]
    need(len({owner[0] for owner, _ in records}) == 8, "EIGHT_DISTINCT_REAL_RANK_PROCESSES")
    value = dict(request=args.request, passed=True, diagnostic_only=True, actual_updates=1, actual_forwards=32,
                 planned_updates=1, planned_forwards=32, planned_ranks=8, resumed_global_step=21,
                 independent_accounting_SHA256=args.rows_sha, independent_post_SHA256=args.post_sha,
                 original_accounting_correction_SHA256=CORRECTION_SHA,
                 rank_receipts={str(rank): records[rank][1] for rank in range(8)}, recovery_qualified=False,
                 original_continuous_tail_equivalence=None)
    put(root / "terminal.json", value)
    return value


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="mode", required=True)
    make = commands.add_parser("stage")
    make.add_argument("--request", required=True)
    make.add_argument("--port", required=True, type=int)
    make.add_argument("--manifest-sha", required=True)
    make.add_argument("--light", required=True, type=Path)
    make.add_argument("--context", required=True, type=Path)
    make.add_argument("--budget", default=150, type=int)
    static = commands.add_parser("mount-preflight")
    static.add_argument("--request", required=True)
    static.add_argument("--stage-sha", required=True)
    static.add_argument("--manifest-sha", required=True)
    static.add_argument("--out", type=Path)
    for mode in ("gpu-argv", "worker", "terminal"):
        cmd = commands.add_parser(mode)
        cmd.add_argument("--request", required=True)
        for name in (("authority", "pre", "post", "rows") if mode == "terminal" else ("authority", "pre")):
            cmd.add_argument("--" + name, required=True, type=Path)
            cmd.add_argument("--" + name + "-sha", required=True)
    args = cli.parse_args()
    try:
        result = {"stage": stage, "gpu-argv": gpu_argv, "worker": worker, "terminal": terminal,
                  "mount-preflight": mount_preflight}[args.mode](args)
        print(json.dumps(result, sort_keys=True, separators=(",", ":")))
    except Exception as exc:
        import errno

        code = str(exc) if re.fullmatch("[A-Z0-9_]+", str(exc)) else None
        print(json.dumps(dict(passed=False, phase=args.mode, code=code, exception_type=type(exc).__name__,
                              errno=errno.errorcode.get(getattr(exc, "errno", None)),
                              detail_SHA256=digest(str(exc).encode())), sort_keys=True))
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
