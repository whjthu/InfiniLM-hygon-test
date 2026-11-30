"""Bind and exec the original native Swift plan with the qualified VizWiz callback."""
import argparse
import ctypes
from hashlib import sha256
from importlib import metadata
from importlib.machinery import PathFinder
import json
import math
import os
from pathlib import Path
import re
import socket
import stat
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from reduce import approved_config, bundle, load, need, pinned, wire
import private_cache


HERE = Path(__file__).resolve().parent
R = Path("/public/home/aclsylqidf/hygon-inference-refactor-20261014")
ORIGINAL = R / "results/training-gemma-usgs72-fresh-initial-domain25-v1"
INPUT = R / "results/vizwiz-three-updates-input-binding-v1-6072-6073"
VIEW = R / "incoming/gemma-vizwiz-train-only-800-v1/train800-swift.jsonl"
FRAMEWORK = Path("/vizwiz-framework")
RUNTIME = FRAMEWORK / "vlm/runtime"
MODEL = R / "results/training-gemma-original-model-v1/gemma-3-4b-it"
NODE, PARENT, UID = "f13r1n12", "1103606", 154459
INPUT_SHA = "f0c398942d8512e01053fde3a33818a6dba97d9e5c345855069eda3ee89680d5"
STAGE_SHA = "f10d27753331d6ea085084af202a571a09880d69e86164e4c914cbcfbfe59fa0"
FRAMEWORK_SHA = "40ed7488227fffc4da0a34353fc711c8720c0ebc407040fc61e748b2a7d24329"
PLAN_SHA = "12d67618d386b04ac973e59e4580f32e8cb938e77d7322fb2bd5e4c31bf64de7"
STRUCTURE_SHA = "7bd0b8e46b164ef179ac59a2525322dfb50b6802e3a277c45113a4e9bc6cc8a1"
RUNTIME_SHA = "2bf81432130fa7c69920753f1666ce5cafedaecefe941327a268ad86d6412b10"
MODEL_SHA = "46428e251757e386835e2832a32308a6a07178d9ef776a3ea1b70062c5cf77b3"
SNAPSHOT_SHA = "98b45c22130c1e39a14ebb7393d85f2a763ffc2417de35a4f57fa303f3f05b8a"
MANIFEST_NAME = "SOURCE_FILES.json"
FILES = {"worker.py", "reduce.py", "private_cache.py", "snapshot.py", "continuous-plan.json", "MODEL_BINDING.json"}
PYTHONPATH = "/minicpm-transformers:/swift-runtime/site:" + str(FRAMEWORK)
PREFIX = "NATIVE_CONTINUOUS_"
CALLBACK = "gemma_vizwiz_three_updates_witness"
STEP = re.compile(r"1103606\.[0-9]+")
REQUEST = re.compile("[0-9a-f]{32}")
HEX = re.compile("[0-9a-f]{64}")
PCI = re.compile(r"[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]")


def write(path, value):
    raw = wire(value)
    with path.open("xb") as out:
        out.write(raw)
        out.flush()
        os.fsync(out.fileno())
    return sha256(raw).hexdigest()


def readonly(path):
    need(path.resolve(strict=True) == path and os.statvfs(path).f_flag & os.ST_RDONLY,
         "EXACT_EFFECTIVE_READONLY_BIND")


def exact_file(path, stamp):
    data, _ = pinned(path, stamp["bytes"], stamp["SHA256"])
    need(len(data) == stamp["bytes"], "EXACT_FILE_EXTENT")
    return data


def source_manifest(expected_sha):
    readonly(HERE)
    members, signature = load(HERE / MANIFEST_NAME, 8192, expected_sha)
    need(set(members) == FILES, "EXACT_COMPUTE_SOURCE_MEMBERS")
    for name, pin in members.items():
        exact_file(HERE / name, pin)
    return signature


def rebind(plan, train, port):
    argv = list(plan["command"])
    need(argv[:2] == [(ORIGINAL / "framework/vlm/runtime/swift_entry.py").as_posix(), "sft"]
         and plan["case"] == "T02.sft" and plan["resume_from_checkpoint"] is None,
         "EXACT_ORIGINAL_FRESH_SWIFT_PLAN")
    changes = {"--dataset": VIEW.as_posix(), "--output_dir": train.as_posix(),
               "--external_plugins": (RUNTIME / "gemma_vizwiz_three_updates.py").as_posix(), "--callbacks": CALLBACK}
    argv[0] = (RUNTIME / "swift_entry.py").as_posix()
    for option, value in changes.items():
        need(argv.count(option) == 1, "EXACT_UNIQUE_ORIGINAL_SWIFT_ARGUMENT")
        argv[argv.index(option) + 1] = value
    env = dict(plan["environment_overrides"], DATASET=VIEW.as_posix(), OUTPUT_DIR=train.as_posix(),
               MASTER_PORT=str(port), MASTER_ADDR="127.0.0.1", PYTHONPATH=PYTHONPATH,
               PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1")
    need(env["NPROC_PER_NODE"] == "8" and "--resume_from_checkpoint" not in argv, "EXACT_EIGHT_RANK_FRESH_RECIPE")
    return argv, env


def source_check(source_sha, check=lambda: None):
    source_manifest(source_sha)
    for path in (FRAMEWORK, INPUT, VIEW, MODEL, Path("/swift-runtime"), Path("/minicpm-transformers"),
                 Path("/opt/hyhal"), ORIGINAL / "stage-complete.json", ORIGINAL / "fresh-framework-files.json",
                 ORIGINAL / "structural-binding.json", ORIGINAL / "runtime-binding.json"):
        readonly(path)
    need(os.environ.get("PYTHONPATH") == PYTHONPATH, "EXACT_NATIVE_SWIFT_PROVIDER_ORDER")
    contract = bundle(INPUT / "vlm-runtime")
    binding, _ = load(INPUT / "input-binding.json", 16384, INPUT_SHA)
    need([binding[k] for k in ("view_rows", "source_rows", "ranks", "rank_prefix_slots", "runtime_files")] ==
         [800, 12, 8, 96, 5] and binding["stage_only"] is True and binding["training_ready"] is False,
         "EXACT_ACTUAL_STAGE_RECEIPT")
    config = dict(binding["config_fields"], case="T02.sft", initialization_mode="TARGET_FRESH_DOMAIN_ONLY",
                  seed=42, data_seed=42, binding=str(ORIGINAL / "structural-binding.json"))
    for name in ("vizwiz_native_arrow", "vizwiz_native_index", "vizwiz_lineage"):
        readonly(Path(config[name]))
    view, _ = pinned(VIEW, 345722, config["dataset_SHA256"])
    rows = view.splitlines()
    need(len(view) == 345722 and len(rows) == 800, "EXACT_IMMUTABLE_800_EXPOSURES")
    media = set()
    for raw in rows:
        (name,) = json.loads(raw)["images"]
        media.add(Path(name))
    runtime, _ = load(ORIGINAL / "runtime-binding.json", 16384, RUNTIME_SHA)
    versions = {name: metadata.version(name) for name in runtime["versions"]}
    trainer = Path(metadata.distribution("transformers").locate_file("transformers/trainer.py")).resolve(strict=True)
    need(versions == runtime["versions"] and trainer == Path(runtime["trainer"]["path"]) and
         runtime["trainer"]["SHA256"] == "c1a56423fcfcf9cfec6847467ffb2e2c8a9a9e8cc1836b82c87ed0c81e504be0",
         "EXACT_ORIGINAL_NATIVE_TRAINER_AND_DISTRIBUTIONS")
    readonly(trainer)
    exact_file(trainer, runtime["trainer"])
    providers = {
        "swift": (Path("/swift-runtime/site/swift/__init__.py"),
                  "d345fd8f68077d11730ffe56747a52b1858550e8c21067ed55a1db2f79ab5caf"),
        "transformers": (Path("/minicpm-transformers/transformers/__init__.py"),
                         "135ddabaeed9a78e2a40f5fd5ec948361b59650c96ce9222cba011826ee17632"),
    }
    for name, (path, signature) in providers.items():
        spec = PathFinder.find_spec(name)
        need(spec is not None and spec.origin == str(path), "EXACT_SWIFT_TRANSFORMERS_PROVIDER_RESOLUTION")
        readonly(path)
        pinned(path, 262144, signature)
    path = Path("/minicpm-transformers/transformers/training_args.py")
    readonly(path)
    pinned(path, 141713, "9f8efa157954d691d260f97ddd50dd2a88c7a19db7f3457283c93492f7547035")
    pinned(ORIGINAL / "structural-binding.json", 106000, STRUCTURE_SHA)
    stage, _ = load(ORIGINAL / "stage-complete.json", 262144, STAGE_SHA)
    original, _ = load(ORIGINAL / "fresh-framework-files.json", 131072, FRAMEWORK_SHA)
    model, _ = load(HERE / "MODEL_BINDING.json", 65536, MODEL_SHA)
    need(stage["training_request_id"] == "247fa3682a114542ac3640fbc726aaae" and stage["passed"] is True
         and len(original["files"]) == stage["framework_files"] == 396 and len(model["files"]) == 16
         and model["actual_full_target_weight_SHA_verified"] is True and model["target_model_directory"] == str(MODEL),
         "EXACT_ORIGINAL_MODEL_AND_FRAMEWORK_PROVENANCE")
    for name, pin in model["files"].items():
        check()
        path = MODEL / name
        old = stage["reads"][str(path)]
        readonly(path)
        need(old["SHA256"] == pin["SHA256"] and old["bytes"] == pin["bytes"], "EXACT_ORIGINAL_MODEL_SHA_EVIDENCE")
        def stamp(s):
            return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns
        with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW), "rb") as stream:
            current = stamp(os.fstat(stream.fileno()))
            need(current == stamp(path.lstat()) and tuple(old["file_identity"][1:]) == current[1:],
                 "SAME_ORIGINAL_MODEL_INODE_EXTENT_MTIME_CTIME")
    wrappers = INPUT / "vlm-runtime"
    members, _ = load(wrappers / MANIFEST_NAME, 8192, binding["runtime_manifest_SHA256"])
    check()
    overlays = {"vlm/runtime/" + name for name in members}
    for name, pin in original["files"].items():
        check()
        if name not in overlays:
            path = FRAMEWORK / name
            readonly(path)
            exact_file(path, pin)
    for name, pin in members.items():
        path = RUNTIME / name
        readonly(path)
        exact_file(path, pin)
    need("vlm/runtime/swift_entry.py" in original["files"], "EXACT_NATIVE_SWIFT_ENTRY")
    media_source = {}
    exec(compile(exact_file(wrappers / "gemma_vizwiz_two_updates_inputs.py",
                           members["gemma_vizwiz_two_updates_inputs.py"]), "vizwiz_media_source", "exec"), media_source)
    seen = set()
    for family, signature, extent in media_source["BOUND_MEDIA"]:
        data = R / "results" / family / "data"
        pin_path = data / "data-binding-private.json"
        readonly(pin_path)
        entries, _ = load(pin_path, extent, signature)
        for name, pin in entries["media"].items():
            path = data / "images" / name
            readonly(path)
            exact_file(path, pin)
            seen.add(path)
    need(seen == media and len(seen) == 12, "EXACT_TRAIN_ONLY_TWELVE_MEDIA_BYTES")
    plan, _ = load(HERE / "continuous-plan.json", 16384, PLAN_SHA)
    return contract, config, plan, len(overlays)


def approved(run, pre, step, now, now_ns, pre_sha, manifest_sha):
    request = run["request"]
    need(type(request) is str and REQUEST.fullmatch(request) and run["parent"] == PARENT and run["node"] == NODE
         and run["root"] == str(R / "results" / ("training-gemma-vizwiz-native-three-" + request))
         and run["root_GO"] is True and run["ordinary_excluded"] is True
         and run["input_binding_SHA256"] == INPUT_SHA and run["source_manifest_SHA256"] == manifest_sha
         and run["pre_SHA256"] == pre_sha and HEX.fullmatch(run["holder_release_SHA256"])
         and valid_port(run["port"]) and STEP.fullmatch(step),
         "EXACT_ROOT_GPU_SCOPE")
    epoch, native, deadline = (run[k] for k in ("epoch", "native_deadline", "deadline"))
    need(all(type(v) in (int, float) and math.isfinite(v) for v in (epoch, native, deadline)) and
         epoch <= now < native <= deadline - 120 and deadline - epoch <= 2400, "EXACT_NATIVE_EPOCH_AND_POST_RESERVE")
    pcis = pre["pci"]
    need(pre["request_id"] == request and pre["phase"] == "pre" and pre["node"] == NODE
         and STEP.fullmatch(pre["step"]) and pre["step"] != step and pre["boot_id"] == run["boot_id"]
         and type(pre["monotonic_ns"]) is int and 0 <= now_ns - pre["monotonic_ns"] <= 45_000_000_000
         and pre["full_fd_inventory_performed"] is True and type(pre["kfd_holder_count"]) is int
         and pre["kfd_holder_count"] == 0 and pre["master_port"] == run["port"] and pre["master_port_available"] is True
         and pcis == run["pci"] and len(pcis) == len(set(pcis)) == 8 and pcis == sorted(pcis)
         and all(PCI.fullmatch(p) for p in pcis), "EXACT_FRESH_ZERO_GRES_FULL_FD_BOOT_PCI_PORT")
    return Path(run["root"])


def valid_port(port):
    return type(port) is int and 20000 <= port <= 60999 and port != 29932


def kernel_and_hip(pre, port):
    source = {"__name__": "original_gemma_snapshot"}
    snapshot = HERE / "snapshot.py"
    raw, _ = pinned(snapshot, 32768, SNAPSHOT_SHA)
    exec(compile(raw, str(snapshot), "exec"), source)
    source["NODE"] = NODE
    actual = source["snapshot"](True)
    need(actual["pci"] == pre["pci"] and actual["boot_id"] == pre["boot_id"]
         and actual["kfd_holder_count"] == 0, "EXACT_CURRENT_CONTAINER_KERNEL_CUSTODY")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", port))
    hip = ctypes.CDLL("libamdhip64.so")
    count = ctypes.c_int()
    need(hip.hipGetDeviceCount(ctypes.byref(count)) == 0 and count.value == 8, "EXACT_ACTUAL_HIP_EIGHT")
    pci = []
    for index in range(8):
        buf = ctypes.create_string_buffer(32)
        need(hip.hipDeviceGetPCIBusId(buf, len(buf), index) == 0, "ACTUAL_HIP_PCI_QUERY")
        value = buf.value.decode().lower()
        pci.append("0000:" + value if len(value) == 7 else value)
    need(sorted(pci) == pre["pci"], "EXACT_ACTUAL_HIP_PCI_MAPPING")
    return pci


def site():
    step_id = os.environ.get("SLURM_STEP_ID", "")
    step = os.environ.get("SLURM_JOB_ID", "") + "." + step_id
    cgroup = Path("/proc/self/cgroup").read_text().splitlines()
    need(os.geteuid() == UID and socket.gethostname().split(".")[0] == NODE and STEP.fullmatch(step)
         and any(f"/job_{PARENT}/step_{step_id}/" in line + "/" for line in cgroup)
         and not any(key in os.environ for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE")),
         "EXACT_UNRANKED_OWNED_NUMBERED_CONTAINER_STEP")
    return step


def run(args):
    step = site()
    readonly(args.authority)
    readonly(args.pre)
    grant, _ = load(args.authority, 16384, args.authority_sha)
    pre, _ = load(args.pre, 32768, args.pre_sha)
    root = approved(grant, pre, step, time.time(), time.monotonic_ns(), args.pre_sha, args.manifest_sha)
    private_cache.identity(root)
    need(args.authority.parent == args.pre.parent == root / "authority", "EXACT_SCOPE_AUTHORITY_PATH")
    def check():
        approved(grant, pre, step, time.time(), time.monotonic_ns(), args.pre_sha, args.manifest_sha)

    contract, config, plan, overlay_count = source_check(args.manifest_sha, check)
    check()
    # Exclusive attempt precedes the first HIP interaction.
    attempt = root / "native"
    attempt.mkdir(mode=0o700)
    os.umask(0o077)
    config["request"] = grant["request"]
    config_path = attempt / "witness-config.json"
    config_pin = write(config_path, config)
    approved_config(config_path, config_pin, grant["request"], contract)
    argv, plan_env = rebind(plan, attempt / "train", grant["port"])
    # Scratch is created in the exact owned step and may be retired only by its owner.
    scratch = Path("/tmp") / ("vw3-" + grant["request"][:12])
    scratch.mkdir(mode=0o700)
    write(scratch / ".scope", {"request": grant["request"], "step": step})
    home = scratch / "home"
    home.mkdir(mode=0o700)
    env, caches = private_cache.configure(scratch, dict(os.environ, **plan_env, HOME=str(home)))
    env.update({PREFIX + "CONFIG": str(config_path), PREFIX + "CONFIG_SHA256": config_pin,
                PREFIX + "EPOCH": str(grant["epoch"]), PREFIX + "DEADLINE": str(grant["native_deadline"]),
                PREFIX + "MAX_SECONDS": "2400"})
    # Apply validated visibility before libhip can initialize, and keep private MIOpen HOME.
    for name in ("CUDA_VISIBLE_DEVICES", "HOME", "XDG_CACHE_HOME", "TMPDIR", "TMP", "TEMP"):
        os.environ[name] = env[name]
    check()
    pci = kernel_and_hip(pre, grant["port"])
    write(attempt / "entry.json", dict(request=grant["request"], step=step, config_SHA256=config_pin,
                                     source_manifest_SHA256=args.manifest_sha, pre_SHA256=args.pre_sha,
                                     readonly_overlays=overlay_count, actual_visible_PCI=pci, caches=caches,
                                     planned_rank_forward_occurrences=96, planned_optimizer_updates=3,
                                     checkpoint_claimed=False))
    check()
    os.execve(sys.executable, [sys.executable, "-B", *argv], env)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="command", required=True)
    check = modes.add_parser("verify-source")
    launch = modes.add_parser("run")
    for mode in (check, launch):
        mode.add_argument("--manifest-sha", required=True)
    for label in ("authority", "pre"):
        launch.add_argument("--" + label, type=Path, required=True)
        launch.add_argument("--" + label + "-sha", required=True)
    args = parser.parse_args()
    if args.command == "run":
        run(args)
    else:
        need(all(os.environ.get(k) == "-1" for k in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES")),
             "EXACT_ZERO_VISIBLE_DEVICE_SOURCE_PREFLIGHT")
        _, _, plan, count = source_check(args.manifest_sha)
        rebind(plan, Path("/verify-only/train"), 49339)
        print(json.dumps(dict(passed=True, input_binding_SHA256=INPUT_SHA, source_manifest_SHA256=args.manifest_sha,
                              verified_train_rows=800, verified_source_media=12, verified_overlays=count,
                              actual_model_loads=0, actual_optimizer_updates=0, GPU_GO=False), sort_keys=True))


if __name__ == "__main__":
    main()
