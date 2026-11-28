"""Zero-card, no-fallback cold-cache check on the exact .5349 input and Swift loader."""
import argparse
from contextlib import contextmanager, redirect_stdout, redirect_stderr
from hashlib import sha256
import importlib.metadata
import inspect
import json
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import stat
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import private_cache
import r31_modelscope_cache as r31

R = Path("/public/home/aclsylqidf/hygon-inference-refactor-20261014")
ORIGINAL = R / "results/training-gemma-usgs72-fresh-initial-domain25-v1"
FAILED_SCOPE = R / "results/training-gemma-usgs72-resume21-light-8e44410c8bd443aeb1a6062dd0607cb7"
FAILED_STAGE = "e950a4d225ebf43bafa3e7e69252c0aeb375804595d4f133c882c5a8adf71678"
FAILURE_STDERR_SHA = "512e7dda8eb6c68886b5932dba1ec4b531d5d11801dde47aa6349824b506530a"
FAILURE_ERRNO_PROOF_SHA = "b91ec9f3f725f348912d9c688f4e7dbaa5ae072daed6108d332eec921f574f23"
VIEW = ORIGINAL / "view/train800-swift.jsonl"
VIEW_SHA = "74fd9aad043441b7e29578223605a0030a93c5c9614057707b381175cda9a0cc"
TRAIN_MEDIA = R / "results/training-gemma-usgs-render72-native-CPU-v1/data/train/media"
PROCESSOR = R / "results/training-gemma-processor-assets-v1/models/gemma-3-4b-it"
RUNTIME_SHA = "2bf81432130fa7c69920753f1666ce5cafedaecefe941327a268ad86d6412b10"
SWIFT_SRC = Path("/swift-runtime/site/swift")
HEX = re.compile("[0-9a-f]{64}")


def need(ok, code):
    if not ok:
        raise ValueError(code)


def digest(raw):
    return sha256(raw).hexdigest()


def read(path, size=None, expected=None, cap=4 << 20):
    before = path.lstat()
    need(path.is_absolute() and path.resolve(strict=True) == path and stat.S_ISREG(before.st_mode)
         and 0 < before.st_size <= cap and (size is None or size == before.st_size), "EXACT_BOUNDED_REGULAR_MEMBER")
    key = lambda v: (v.st_dev, v.st_ino, v.st_size, v.st_mtime_ns, v.st_ctime_ns)
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0))
    with os.fdopen(fd, "rb") as stream:
        start = os.fstat(stream.fileno())
        raw = stream.read(cap + 1)
        end = os.fstat(stream.fileno())
    n = 4 if os.name == "nt" else 5
    need(key(before) == key(path.lstat()) and key(start) == key(end) and key(start)[:n] == key(before)[:n]
         and len(raw) == before.st_size and (expected is None or digest(raw) == expected), "EXACT_STABLE_SOURCE_SHA")
    return raw


def canonical(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def write(path, value):
    raw = canonical(value)
    need(len(raw) <= 32768, "BOUNDED_PRIVATE_RESULT")
    with path.open("xb") as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    return digest(raw)


def load_inputs(manifest):
    names = {"probe.py", "private_cache.py", "render_worker.py", "r31_modelscope_cache.py",
             "MODEL_PROCESSOR_FILES.json", "HANDOFF.md", "test_local.py"}
    pins = json.loads(read(HERE / "SOURCE_FILES.json", expected=manifest, cap=16 << 10))
    need(set(pins) == names, "EXACT_NEW_CACHE_PACKAGE")
    for name, stamp in pins.items():
        read(HERE / name, stamp["bytes"], stamp["SHA256"])
    seed = json.loads(read(FAILED_SCOPE / "stage/complete.json", expected=FAILED_STAGE, cap=16 << 10))
    need(seed["request"] == "8e44410c8bd443aeb1a6062dd0607cb7" and seed["stage_step"] == "1103606.5293"
         and seed["original_exposures"] == 800 and seed["GPU_GO"] is False, "EXACT_5349_ORIGINAL_800_PLAN_STAGE")
    plan_sha = seed["bindings"]["plan.json"]
    plan = json.loads(read(FAILED_SCOPE / "stage/plan.json", expected=plan_sha, cap=64 << 10))
    runtime = json.loads(read(ORIGINAL / "runtime-binding.json", 350, RUNTIME_SHA))
    need({name: importlib.metadata.version(name) for name in runtime["versions"]} == runtime["versions"],
         "EXACT_5349_ORIGINAL_PRODUCTION_IMAGE_RUNTIME")
    trainer = runtime["trainer"]
    read(Path(trainer["path"]), trainer["bytes"], trainer["SHA256"], 512 << 10)
    processor = json.loads(read(HERE / "MODEL_PROCESSOR_FILES.json", 2107,
                    "eaab7b89d89e5cbe27391c3601ab36acfa5aa35f8c0ea18f6f1730d5424d228b"))["files"]
    need(len(processor) == 14 and set(processor) == {item.name for item in PROCESSOR.iterdir()},
         "EXACT_OLD_R31_PROCESSOR_ONLY_VIEW")
    for name, pin in processor.items():
        need(Path(name).name == name and not re.search(r"\.(safetensors|pt|pth|bin)$", name, re.I),
             "NO_MODEL_WEIGHT_FILES_IN_PROCESSOR")
        read(PROCESSOR / name, pin["bytes"], pin["SHA256"], 64 << 20)
    body = read(VIEW, 602794, VIEW_SHA)
    need(len(body.splitlines()) == 800, "EXACT_ORIGINAL_PHYSICAL_INPUT_ROWS")
    return body, plan


def arguments(plan, scratch):
    cmd = plan["command"]
    need(cmd[1] == "sft" and cmd[0] == str(FAILED_SCOPE / "framework/vlm/runtime/swift_entry.py"),
         "EXACT_FAILED_RUN_SWIFT_ENTRY")
    opts = cmd[2:].copy()
    required = {"--dataset": str(VIEW), "--torch_dtype": "bfloat16", "--max_length": "512",
                "--per_device_train_batch_size": "1", "--gradient_accumulation_steps": "4", "--data_seed": "42",
                "--dataloader_num_workers": "4", "--model_type": "gemma3_vision", "--dataset_shuffle": "true",
                "--external_plugins": str(FAILED_SCOPE / "framework/vlm/plugins/gemma_domain_resume.py"),
                "--callbacks": "gemma_domain_resume_witness", "--load_args": "false"}
    for key, value in required.items():
        need(opts.count(key) == 1 and opts[opts.index(key)+1] == value, "EXACT_ORIGINAL_SCOPED_SWIFT_ARGUMENT")
    for key in ("--external_plugins", "--callbacks"):
        i = opts.index(key)
        need(i+2 == len(opts) or opts[i+2].startswith("--"), "ONLY_ORIGINAL_OPTIMIZER_CALLBACK_REMOVED")
        del opts[i:i+2]
    opts[opts.index("--model")+1] = str(PROCESSOR)
    opts[opts.index("--output_dir")+1] = str(scratch/"unused")
    need("--use_cpu" not in opts, "ONLY_EXPLICIT_NEW_CPU_MODE")
    return opts + ["--use_cpu", "true"]


def category(value, scratch):
    try:
        path = Path(os.fsdecode(value))
    except TypeError:
        return "UNAVAILABLE"
    if not path.is_absolute():
        return "RELATIVE"
    if path.resolve(strict=False).is_relative_to(scratch):
        return "REQUEST_SCRATCH_CACHE"
    return "OUTSIDE_REQUEST"


def project(value, scratch):
    kind = category(value, scratch)
    projected = dict(category=kind, path_SHA256=None, exists=False)
    if not isinstance(value, (str, bytes, os.PathLike)):
        return projected
    absolute = Path(os.fsdecode(value)).resolve(strict=False)
    projected["path_SHA256"] = digest(os.fsencode(str(absolute)))
    if kind == "REQUEST_SCRATCH_CACHE" and absolute.exists():
        info = absolute.stat()
        projected.update(exists=True, dev=info.st_dev, inode=info.st_ino)
    return projected


class NativeCacheTrace:
    """Observe genuine calls, returns and paths, preserving arguments and exceptions."""
    def __init__(self, scratch, front, builder, init, report, configured):
        self.root = scratch
        self.configured = configured
        self.codes = {inspect.unwrap(front).__code__: "hf_front", inspect.unwrap(builder).__code__: "hf_builder",
                      inspect.unwrap(init).__code__: "dataset_builder_init", os.makedirs.__code__: "os_makedirs"}
        self.report = report
        self.current = set()

    def trace(self, frame, event, arg):
        role = self.codes.get(frame.f_code)
        if role is None or event not in ("call", "return"):
            return
        rows = self.report
        if role == "os_makedirs":
            if event == "call" and self.current:
                need(len(rows) < 96, "BOUNDED_ACTUAL_BUILDER_MKDIR_CALLS")
                item = project(frame.f_locals.get("name"), self.root)
                rows.append(dict(role=role, path=item))
                need(item["category"] == "REQUEST_SCRATCH_CACHE", "NATIVE_BUILDER_OUTSIDE_PRIVATE_SCRATCH")
            return
        if event == "call":
            need(len(rows) < 96, "BOUNDED_NATIVE_CACHE_CALLS")
            if role == "dataset_builder_init":
                self.current.add(id(frame))
            else:
                value = frame.f_locals.get("cache_dir")
                rows.append(dict(role=role, cache_dir_was_none=(value is None),
                                 effective_arg=project(self.configured if value is None else value, self.root)))
        if event == "return" and role == "dataset_builder_init":
            self.current.discard(id(frame))
            builder = frame.f_locals.get("self")
            need(len(rows) < 96, "BOUNDED_NATIVE_BUILDER_RESULTS")
            rows.append(dict(role=role, cache_root=project(getattr(builder, "_cache_dir_root", None), self.root),
                             cache_dir=project(getattr(builder, "_cache_dir", None), self.root),
                             downloads=project(getattr(builder, "_cache_downloaded_dir", None), self.root)))
            return
        if event == "return" and role == "hf_builder" and arg is not None:
            need(len(rows) < 96, "BOUNDED_NATIVE_BUILDER_RESULTS")
            rows.append(dict(role="returned_builder", cache_root=project(getattr(arg, "_cache_dir_root", None), self.root),
                             cache_dir=project(getattr(arg, "_cache_dir", None), self.root)))

    @contextmanager
    def observing(self):
        previous = sys.getprofile()
        need(previous is None, "NO_PREEXISTING_TRACE_REPLACED")
        sys.setprofile(self.trace)
        try:
            yield
        finally:
            sys.setprofile(previous)

    def verify(self, ds, cold):
        rows = self.report
        front = [row for row in rows if row["role"] == "hf_front"]
        builders = [row for row in rows if row["role"] == "hf_builder"]
        initialized = [row for row in rows if row["role"] == "dataset_builder_init"]
        returned = [row for row in rows if row["role"] == "returned_builder"]
        makedirs = [row for row in rows if row["role"] == "os_makedirs"]
        configured = project(ds, self.root)
        path_id = configured["path_SHA256"]
        def refers_to_configured_path(item):
            return item["category"] == "REQUEST_SCRATCH_CACHE" and item["path_SHA256"] == path_id

        need(len(front) == len(builders) == len(initialized) == len(returned) == 1
             and configured["exists"] is True
             and refers_to_configured_path(front[0]["effective_arg"])
             and refers_to_configured_path(builders[0]["effective_arg"])
             and initialized[0]["cache_root"] == returned[0]["cache_root"] == configured
             and returned[0]["cache_dir"]["category"] == "REQUEST_SCRATCH_CACHE"
             and all(row["path"]["category"] == "REQUEST_SCRATCH_CACHE" for row in makedirs)
             and (not cold or bool(makedirs)), "ORIGINAL_HF_BUILDER_AND_MKDIR_BOUND_TO_PRIVATE_ROOT")
        return dict(front=1, builder=1, init=1, builder_mkdir_calls=len(makedirs))


def native_physical(dataset, raw):
    from datasets import Dataset

    need(type(dataset) is Dataset and len(dataset) == 800 and dataset._data.table.num_rows == 800
         and dataset._indices is not None, "EXACT_NATIVE_SHUFFLED_800_AND_ARROW_STORAGE")
    table = dataset._data.table
    need({"messages", "images"} <= set(table.column_names), "EXACT_TRAIN_MESSAGES_AND_MEDIA")
    indices = dataset._indices.table
    need(indices.column_names == ["indices"] and sorted(indices.column("indices").to_pylist()) == list(range(800)),
         "EXACT_NATIVE_SHUFFLED_PHYSICAL_PERMUTATION")

    def message_list(value):
        need(type(value) is list and len(value) == 2, "EXACT_TWO_TRAIN_MESSAGES")
        if all(type(x) is str for x in value):
            def pairs(items):
                out = dict(items)
                need(len(out) == len(items), "NO_DUPLICATE_JSON_KEYS_IN_ARROW")
                return out
            value = [json.loads(x, object_pairs_hook=pairs) for x in value]
        need(all(type(x) is dict and set(x) == {"role", "content"} and type(x["content"]) is str for x in value)
             and [x["role"] for x in value] == ["user", "assistant"], "EXACT_ARROW_MESSAGE_STRUCTURE")
        return value

    def image_path(value):
        need(type(value) is list and len(value) == 1, "SINGLE_TRAIN_ONLY_IMAGE")
        item = value[0]
        if type(item) is dict:
            need(set(item) == {"bytes", "path"} and item["bytes"] is None, "MEDIA_BYTES_UNDECODED_AND_NULL")
            item = item["path"]
        need(type(item) is str and Path(item).parent == TRAIN_MEDIA and not Path(item).name.startswith("."),
             "EXACT_TRAIN_MEDIA_PARENT")
        return item

    for physical, line in enumerate(raw.splitlines()):
        source = json.loads(line)
        need(message_list(source["messages"]) == message_list(table.column("messages")[physical].as_py())
             and image_path(source["images"]) == image_path(table.column("images")[physical].as_py()),
             f"NATIVE_ARROW_ROW_VALUES_AT_{physical}")
    return digest(canonical(indices.column("indices").to_pylist()))


def no_weight_or_network(event, values):
    if event in {"socket.connect", "socket.bind"} and values:
        if values[0].family in (socket.AF_INET, socket.AF_INET6):
            raise PermissionError("NO_INTERNET_FROM_CPU_DATA_PROBE")
    if event == "open" and values and isinstance(values[0], (str, bytes)):
        name = os.fsdecode(values[0])
        if name.startswith(str(R) + "/") and re.search(r"\.(safetensors|pt|pth|ckpt|bin)$", name, re.I):
            raise PermissionError("NO_WEIGHT_BODY_FROM_CPU_DATA_PROBE")


def paths_and_scope(args):
    step_id = os.environ.get("SLURM_STEP_ID", "")
    need(sys.platform == "linux" and os.geteuid() == 154459 and os.environ.get("SLURM_JOB_ID") == args.parent
         and re.fullmatch("[0-9]+", args.parent) and re.fullmatch(r"\d+", step_id)
         and socket.gethostname().split(".")[0] == args.node and re.fullmatch(r"f\d+r\d+n\d+", args.node)
         and os.environ.get("SLURM_CPUS_PER_TASK") == "4" and len(os.sched_getaffinity(0)) >= 4
         and os.environ.get("SLURM_STEP_GPUS") in (None, "", "(null)", "0")
         and os.environ.get("SLURM_GPUS_ON_NODE") in (None, "", "(null)", "0")
         and all(os.environ.get(key) == "-1" for key in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"))
         and re.fullmatch("[0-9a-f]{32}", args.request) and args.request[:12] not in ("8e44410c8bd4", "beee32289721")
         and HEX.fullmatch(args.manifest_sha) and sys.dont_write_bytecode
         and any(f"/job_{args.parent}/step_{step_id}/" in row + "/" for row in Path("/proc/self/cgroup").read_text().splitlines()),
         "NEW_EXACT_ZERO_GRES_NUMBERED_CPUS_AND_UID")
    for protected in (HERE, ORIGINAL, FAILED_SCOPE / "stage", PROCESSOR, TRAIN_MEDIA, SWIFT_SRC.parent.parent,
                      Path("/minicpm-transformers")):
        need(os.statvfs(protected).f_flag & os.ST_RDONLY, "ACTUAL_ORIGINAL_READONLY_MOUNTS")
    return args.parent + "." + step_id


def find_fds():
    for entry in Path("/proc/self/fd").iterdir():
        try:
            current = os.readlink(entry)
        except FileNotFoundError:
            continue
        need(current != "/dev/kfd" and not current.startswith("/dev/dri/"), "NO_ACTUAL_GPU_DEVICE_FD")


def error_record(error, phase):
    import traceback

    return dict(phase=phase, type=type(error).__name__, errno=getattr(error, "errno", None),
                reason_code=str(error) if re.fullmatch("[A-Z0-9_]{1,100}", str(error)) else None,
                message_SHA256=digest(str(error).encode()), frames=[
                    dict(file=Path(row.filename).name, line=row.lineno, function=row.name)
                    for row in traceback.extract_tb(error.__traceback__)[-8:]])


def probe(args):
    step = paths_and_scope(args)
    need(30 <= args.budget <= 150, "BOUNDED_CPU_GATE_BUDGET")
    output = R / "results" / ("training-gemma-resume21-cold-cache-" + args.request)
    output.mkdir(mode=0o700)
    scratch = Path("/tmp") / ("g21-" + args.request[:12])
    report = dict(request=args.request, step=step, pass_native=False, source_manifest_SHA256=args.manifest_sha,
                  previous_step="1103606.5349", previous_native_stderr_SHA256=FAILURE_STDERR_SHA,
                  previous_errno_proof_SHA256=FAILURE_ERRNO_PROOF_SHA, GPU=0, actual_optimizer_updates=0, model_loads=0,
                  prior_replay=False, planned_rows=800, actual_native_rows=0, cache_trace=[], model_scope={},
                  alternate_routes=0, cache_rewrites=0, training_ready=False)
    phase = "preflight"
    owned = None

    def expired(*_):
        raise TimeoutError("ORIGINAL_COLD_CPU_BUDGET")

    previous = signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, args.budget)
    try:
        raw, plan = load_inputs(args.manifest_sha)
        scratch.mkdir(mode=0o700)
        owned = private_cache.identity(scratch)
        env, declaration = private_cache.configure(scratch, os.environ)
        os.environ.clear()
        os.environ.update(env)
        tempfile.tempdir = str(scratch)
        report["cache_directories"] = declaration
        report["input_extent_SHA256"] = dict(bytes=len(raw), SHA256=digest(raw))
        find_fds()
        sys.addaudithook(no_weight_or_network)
        phase = "provider"
        with open(os.devnull, "w", encoding="utf-8") as sink, redirect_stdout(sink), redirect_stderr(sink):
            import torch
            import safetensors
            import safetensors.torch

            def deny(*_a, **_kw):
                raise PermissionError("NO_MODEL_OR_GPU_RUNTIME_FOR_DATASET_PROBE")

            torch.cuda._lazy_init = deny
            torch.load = torch.serialization.load = deny
            safetensors.safe_open = safetensors.torch.safe_open = safetensors.torch.load_file = deny
            torch.set_num_threads(2)
            import datasets
            import datasets.load as hf_load
            from datasets.builder import DatasetBuilder
            from swift.pipelines.train.sft import SwiftSft
            import swift.dataset.utils as swift_utils
            import modelscope.hub.utils.utils as ms

            ds = Path(os.environ["HF_DATASETS_CACHE"])
            need(Path(datasets.config.HF_DATASETS_CACHE) == ds and datasets.load_dataset is hf_load.load_dataset,
                 "EXACT_IMPORTED_HF_DATASETS_DEFAULT_CACHE_AND_CALLABLE")
            ms_dir = Path(os.environ["MODELSCOPE_CACHE"])
            r31.verify(swift_utils, ms, ms_dir, scratch, lambda p: category(p, scratch), read, report["model_scope"])
            need(Path(inspect.getsourcefile(SwiftSft._get_dataset)) == SWIFT_SRC / "pipelines/train/sft.py",
                 "EXACT_SWIFT_DATA_PATH_PROVIDER")
            providers = (SwiftSft._get_dataset, hf_load.load_dataset, hf_load.load_dataset_builder, DatasetBuilder.__init__)
            report["provider_source"] = {call.__name__: dict(bytes=len(b), SHA256=digest(b)) for call in providers
                for b in [read(Path(inspect.getsourcefile(call)).resolve(strict=True), cap=512 << 10)]}
            phase = "parse"
            holder = object.__new__(SwiftSft)
            parsed = holder._parse_args(arguments(plan, scratch))
            t = parsed.training_args
            need(t.use_cpu is t.bf16 is True and parsed.data_seed == parsed.seed == 42
                 and parsed.dataset_shuffle is True and parsed.split_dataset_ratio == 0 and not parsed.val_dataset
                 and tuple(parsed.dataset) == (str(VIEW),) and not parsed.packing and not parsed.padding_free
                 and parsed.per_device_train_batch_size == 1 and parsed.gradient_accumulation_steps == 4
                 and parsed.max_steps == 25 and parsed.dataloader_num_workers == 4, "EXACT_5349_CPU_PARSE_DATA_CONFIGURATION")
            holder.args = parsed
            phase = "cold_loader"
            explicit_swift_cache = ms_dir / "datasets"
            need(not any(ds.iterdir()) and not os.path.lexists(explicit_swift_cache)
                 and category(explicit_swift_cache, scratch) == "REQUEST_SCRATCH_CACHE",
                 "COLD_DATASETS_ROOT_BEFORE_NATIVE_SINGLE_LOAD")
            observer = NativeCacheTrace(scratch, hf_load.load_dataset, hf_load.load_dataset_builder,
                                        DatasetBuilder.__init__, report["cache_trace"], ds)
            with observer.observing():
                dataset, valid = SwiftSft._get_dataset(holder)
            need(valid is None and len(dataset) == 800, "SINGLE_ACTUAL_SWIFT_TRAIN800_NO_VALIDATION")
            report["actual_native_rows"] = len(dataset)
            report["native_cache_calls"] = observer.verify(explicit_swift_cache, True)
            actual_files = [project(item["filename"], scratch) for item in dataset.cache_files]
            need(actual_files and all(item["category"] == "REQUEST_SCRATCH_CACHE" and item["exists"] for item in actual_files),
                 "ACTUAL_COLD_ARROW_CACHE_FILES_INSIDE_OWNED_SCRATCH")
            report["arrow_cache_files"] = actual_files
            phase = "native_arrow_values"
            report["logical_index_SHA256"] = native_physical(dataset, raw)
            del dataset
            need(not torch.cuda.is_initialized(), "NO_GPU_WAS_INITIALIZED")
            find_fds()
        report["pass_native"] = True
    except BaseException as error:
        report["failure"] = error_record(error, phase)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
        if owned is not None:
            try:
                import multiprocessing
                import multiprocess

                need(not multiprocessing.active_children() and not multiprocess.active_children()
                     and private_cache.identity(scratch) == owned, "ALL_NATIVE_CPU_CHILDREN_REAPED_OWN_SCRATCH")
                need(shutil.rmtree.avoids_symlink_attacks, "FD_SAFE_EXCLUSIVE_CPU_SCRATCH_CLEANUP")
                shutil.rmtree(scratch)
                report["private_scratch_removed"] = not scratch.exists()
            except BaseException as error:
                report["cleanup_failure"] = error_record(error, "cleanup")
                report["private_scratch_removed"] = False
        report["passed"] = report["pass_native"] and report.get("private_scratch_removed") is True
        stamp = write(output / "result.json", report)
    print(json.dumps(dict(passed=report["passed"], step=step, actual_native_rows=report["actual_native_rows"],
                          result_SHA256=stamp, GPU=0), sort_keys=True), flush=True)
    return 0 if report["passed"] else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("request", "parent", "node", "manifest-sha"):
        parser.add_argument("--" + key, required=True)
    parser.add_argument("--budget", type=int, default=120)
    args = parser.parse_args()
    try:
        return probe(args)
    except Exception as exc:
        print(json.dumps(dict(passed=False, **error_record(exc, "admission")), sort_keys=True), flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
