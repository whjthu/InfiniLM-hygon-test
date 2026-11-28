"""Real MiniCPM OFF native metadata-loader cursor, zero GRES and one new scope."""
import argparse
from copy import copy
from datetime import timedelta
from hashlib import sha256
import importlib
import inspect
import json
import os
from pathlib import Path
import re
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
R = Path("/public/home/aclsylqidf/hygon-inference-refactor-20261014")
RUN = R / "results/training-minicpm-off-native2-c6dab1cb2089"
TRAIN = R / "incoming/training-minicpm-off-native6-cpu-1fde0c1744ce/train"
CPU6 = R / "results/training-minicpm-off-native6-cpu-1fde0c1744ce"
MODEL = R / "results/training-minicpm-original-model-v1/MiniCPM-V-4.6"
PROCESSOR = CPU6 / "metadata-only/MiniCPM-V-4.6"
VIEW = RUN / "view/training800.jsonl"
CP2 = RUN / "continuous/train/checkpoint-2"
OFF_REQUEST = "c6dab1cb20894c45a2bf140a15fb0f2f"
INPUT_PIN = "9a1338a008b91e2524873e12f49517889a23af4a9869232d5fa1c6103a0e60d4"
VIEW_PIN = "72db4dc77d892ef035e51717993c72b843abab655570f29f1131f565e3e4281b"
ARCHIVE_4479 = "0f35f9af0a091016a9f3857ba28cbb19ead563ae42645a9b91ed539385d52369"
ARCHIVE_4484_4486 = "1e17cd6c34eb8007d925504d8f1f4ed771cfaa474291dbd103bf6c26eef996ce"
STAGE_PIN = "7fc6bc03cfabc5c13739ad0e2279a20e953b0969da5467b36891f84ebaa122de"
INVENTORY_PIN = "11207b254a8c417d0729927500ecd1c23ed80462f16dfa925f3d4b2ec019fb95"
RELOAD_PIN = "03bbd7fe6047f6db2e93d4987fa1fa67f5d2130ae4fdb1e0148f4b58f0650220"
ORIGINAL_A100 = "015401ce4791ec978f645afd8eea7724a57f075b6d06a6eac474123418a78789"
CURSOR_RECEIPT_SHA = "7184481918713a9e8a582709d1e229e270be2f002a1409d6e11e872f39e4fd69"
ACCELERATE = Path("/usr/local/lib/python3.10/dist-packages/accelerate/data_loader.py")
CANDIDATE_ACCELERATE = "e08c5f5cd3f7a8b8aaece03ad51f1c37994e390faf47d368281ad49c31bc84d1"
CP2_METADATA = {'args.json': {'SHA256': '11f7a9c8db641a85d7baa1eb4dd34a37e8dd713ea48ec0fa8ca6d7054366d40f', 'bytes': 16812},
 'trainer_state.json': {'SHA256': '13d1b87515fa3ec0d523a6c12cc19d868222dab2467b7b420aba3d78706ca33c',
                        'bytes': 1147}}
RANK_PINS = [{'SHA256': 'febb186be1dee84cc3f1a22f0bd42fe2363baeb576932beb900ee7b5f3884ef3', 'bytes': 7103},
 {'SHA256': '71abe684cba3f6f93df2c1ceffa428fee092dcb9f16f8a7a6f086ee984277901', 'bytes': 7109},
 {'SHA256': '475aa3eb7279c14ff8d118b4a04f010074296dd0e057054c6b0d368d4305f5ca', 'bytes': 7102},
 {'SHA256': 'f35e992df607c70cf263ef4c82b5310a19eb7f45dd0bdf7e134e909d5f04b6e3', 'bytes': 7082},
 {'SHA256': '55e623b2e7d78a71cab73b7179121b4f26e3c41b14213a0725d611f7c81f3ac5', 'bytes': 7103},
 {'SHA256': 'ca55d41dfe7d9ccca9729a485a33e1df1175789d30d545441c068e6a3246b2fe', 'bytes': 7095},
 {'SHA256': '8412f887621ded4c331b31b58c7e94a8da7b0229369e0240e0bb436974853617', 'bytes': 7128},
 {'SHA256': '5cfe6c3065694c63f54d57c8a4670dc5b2b2aaed42a352bf9ea03fa9e6a5586b', 'bytes': 7087}]
TRAINER_PIN = "c1a56423fcfcf9cfec6847467ffb2e2c8a9a9e8cc1836b82c87ed0c81e504be0"
SWIFT = Path("/swift-runtime/site/swift")
PROVIDERS = {
    "mixin": (SWIFT / "trainers/mixin.py", "6b6de2e7503ce414cb837961e1355be41a56787ecca502e8570bfcfa36c15ab9"),
    "shard": (SWIFT / "dataloader/shard.py", "ad05502b587d37eb4de7d7cd61f5f652eb7751403320f2b18524d21b7fbd340c"),
    "sft": (SWIFT / "pipelines/train/sft.py", "024ff2ff4e6755a07c30bcc3dd081106816b31fbb30169d9e27125f0b67be7d0"),
    "dataset": (SWIFT / "dataset/loader.py", "bfd75ce24bf0b2ba2fe414a37afd1ce2465575269689325791481eb2bef6d9b4"),
    "trainer": (Path("/minicpm-transformers/transformers/trainer.py"), TRAINER_PIN),
}
MASKS = ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES")
HEX = re.compile("[0-9a-f]{64}")
WORLD, SIZE, GA, SKIP, NEXT = 8, 800, 4, 8, 4


def need(ok, code):
    if not ok:
        raise ValueError(code)


def digest(body):
    return sha256(body).hexdigest()


def wire(value):
    return (json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def read(path, pin, cap=1 << 20, *, exact=None):
    need(path.is_absolute() and path.resolve(strict=True) == path and HEX.fullmatch(pin), "CANONICAL_EXACT_INPUT")
    initial = path.lstat()
    sig = lambda s: (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)
    need(stat.S_ISREG(initial.st_mode) and 0 < initial.st_size <= cap, "BOUNDED_REGULAR_INPUT")
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0))
    with os.fdopen(fd, "rb") as stream:
        start = os.fstat(stream.fileno())
        body = stream.read(cap + 1)
        end = os.fstat(stream.fileno())
    compare = 4 if os.name == "nt" else 5
    need(sig(initial) == sig(path.lstat()) and sig(start) == sig(end)
         and sig(initial)[:compare] == sig(start)[:compare]
         and len(body) == start.st_size and (exact is None or len(body) == exact) and digest(body) == pin,
         "EXACT_STABLE_INPUT_SHA")
    return body


def put(path, value):
    body = wire(value)
    with path.open("xb") as stream:
        stream.write(body)
        stream.flush()
        os.fsync(stream.fileno())
    return digest(body)


def verified_source(pin):
    files = json.loads(read(HERE / "SOURCE_FILES.json", pin, 8192))
    need(set(files) == {"probe.py", "test_local.py", "HANDOFF.md", "RELOAD_ENVELOPE_SCALARS.json"}, "EXACT_PROBE_SOURCE_SET")
    for name, want in files.items():
        read(HERE / name, want["SHA256"], exact=want["bytes"])


def projected(row):
    messages = row["messages"]
    need(type(messages) is list and len(messages) == 2, "EXACT_ONE_CHAT_PAIR")
    if all(type(element) is str for element in messages):
        def pairs(items):
            result = dict(items)
            need(len(result) == len(items), "NO_DUPLICATE_CHAT_KEYS")
            return result
        messages = [json.loads(element, object_pairs_hook=pairs) for element in messages]
    need(all(type(item) is dict and set(item) == {"role", "content"} and type(item["content"]) is str
             for item in messages) and [item["role"] for item in messages] == ["user", "assistant"],
         "EXACT_NATIVE_CHAT_STORAGE")
    images = row["images"]
    need(type(images) is list and len(images) == 1, "EXACT_ONE_TRAIN_IMAGE")
    image = images[0]
    if type(image) is dict:
        need(set(image) == {"path", "bytes"} and image["bytes"] is None, "PATH_ONLY_ARROW_MEDIA")
        image = image["path"]
    need(type(image) is str, "NATIVE_MEDIA_PATH_TYPED")
    return dict(messages=messages, images=[image])


def cursor(state, args, loader_batches):
    required = dict(gradient_accumulation_steps=4, per_device_train_batch_size=1,
                    max_steps=25, warmup_steps=5.0, ignore_data_skip=False)
    need(state["global_step"] == 2 and state["max_steps"] == 25 and state["epoch"] == 2/25
         and loader_batches == 100 and all(args[key] == expected and type(args[key]) is type(expected)
                                          for key, expected in required.items()), "EXACT_ORIGINAL_CP2_NATIVE_CURSOR")
    updates = loader_batches // GA
    return dict(global_step=2, epoch_index=2 // updates, microbatches_to_skip=2 % updates * GA,
                full_loader_batches=loader_batches, updates_per_epoch=updates)


def verify_original_reload(envelope):
    accounting = [
        "1103606.4486", "training-minicpm-off-native2-c6dab1cb2089-cp2-reload-9ce5f64a",
        "COMPLETED", "0:0", "7", "f13r1n19", "cpu=4,mem=8G,node=1",
        "2026-11-27T09:24:59", "2026-11-27T09:25:06",
    ]
    need(envelope["request"] == "9ce5f64ab2c248689c239c9b6253b32b"
         and envelope["training_request"] == OFF_REQUEST and envelope["zero_GRES_verified"] is True
         and type(envelope["rc"]) is int and envelope["rc"] == 0
         and envelope["errors"] == [] and envelope["accounting_UTC"] == accounting,
         "EXACT_4486_ORIGINAL_NUMBERED_RELOAD_ENVELOPE")
    proof = envelope["result"]
    need(proof["request"] == OFF_REQUEST and type(proof["actual_GPU"]) is int and proof["actual_GPU"] == 0
         and proof["planned_optimizer_updates"] == proof["actual_optimizer_updates"] == 2
         and proof["planned_native_forwards"] == proof["native_forwards"] == 64
         and proof["checkpoint_members"] == 14 and proof["state"] == "OFF_NATIVE_CP2_INDEPENDENT_CPU_RELOAD_PASS",
         "EXACT_4486_CP2_RELOAD_BINDING")


def original_ingress():
    data = read(VIEW, VIEW_PIN, 400000, exact=355197)
    manifest = json.loads(read(TRAIN / "INPUT_FILES.json", INPUT_PIN, 8192))
    allowed = {f"off-image-{i:02d}.jpg" for i in range(1, 5)}
    need(manifest["role"] == "OFF_TRAIN_ONLY" and manifest["planned"] == 6 and manifest["unique_media"] == 4
         and set(manifest["files"]) == allowed | {"train.jsonl"}, "EXACT_4479_TRAIN_ONLY_MANIFEST")
    files = {name: read(TRAIN / name, pin["SHA256"], 2 << 20, exact=pin["bytes"])
             for name, pin in manifest["files"].items()}
    need(len({digest(files[name]) for name in allowed}) == 4 and all(
         files[name].startswith(b"\xff\xd8\xff") for name in allowed),
         "EXACT_FOUR_ORIGINAL_JPEG_MEMBERS")
    source = [json.loads(line) for line in files["train.jsonl"].splitlines()]
    need(len(source) == 6 and [row["id"] for row in source] == [f"off-train-{i:02d}" for i in range(1, 7)]
         and {row["images"][0] for row in source} == allowed, "EXACT_SIX_DISTINCT_TRAIN_ROWS")
    for row in source:
        row["images"] = [str(TRAIN / row["images"][0])]
    originals = [json.loads(line) for line in data.splitlines()]
    need(originals == [source[index % 6] for index in range(SIZE)], "EXACT_ORIGINAL_800_ORDERED_EXPOSURES")
    cpu6 = json.loads(read(CPU6 / "worker-result.json", "839ac443deb900103175835b5db9ba08702ca854c52659bd68b890cb5545b6b1", exact=1453))
    need(cpu6["passed"] is True and cpu6["model_loaded"] is False and cpu6["completed_rows"] == 6
         and cpu6["source_dataset_SHA256"] == INPUT_PIN and cpu6["actual_optimizer_updates"] == 0,
         "EXACT_4479_NATIVE_PROOF")
    ready = json.loads(read(RUN / "asset-stage-complete.json", STAGE_PIN))
    staged = json.loads(read(RUN / "asset-stage-record.json", ready["stage"]["SHA256"], exact=ready["stage"]["bytes"]))
    plan = json.loads(read(RUN / "continuous-plan.json", staged["plan"]["SHA256"], exact=staged["plan"]["bytes"]))
    need(ready["request"] == staged["request"] == OFF_REQUEST and staged["input_manifest_SHA256"] == INPUT_PIN
         and plan["dataset_SHA256"] == VIEW_PIN and plan["physical_rows"] == 800
         and plan["planned_optimizer_updates"] == 2, "EXACT_4484_ORIGINAL_TARGET_PLAN")
    read(RUN / "src/original-launch.json", ORIGINAL_A100)
    metadata = {name: pin for name, pin in staged["model_files"].items() if name != "model.safetensors"}
    need(len(metadata) == 9 and set(metadata) == {item.name for item in PROCESSOR.iterdir()}
         and all(not re.search(r"\.(safetensors|pt|pth|bin)$", name, re.I) for name in metadata),
         "EXACT_4479_PROCESSOR_ONLY_MODEL_METADATA")
    for name, pin in metadata.items():
        read(PROCESSOR / name, pin["SHA256"], 32 << 20, exact=pin["bytes"])
    verify_original_reload(json.loads(read(RUN / "independent-reload-cp2/result.json", RELOAD_PIN)))
    inventory = json.loads(read(RUN / "continuous-checkpoint-2-files.json", INVENTORY_PIN))
    expected = {"trainer_state.json", "args.json", "adapter_model.safetensors", "adapter_config.json",
                "optimizer.pt", "scheduler.pt", *(f"rng_state_{i}.pth" for i in range(8))}
    need(inventory["global_step"] == 2 and inventory["member_count"] == 14 and set(inventory["files"]) == expected,
         "EXACT_ORIGINAL_CP2_MANIFEST")
    need(all(all(inventory["files"][name][k] == v for k, v in known.items())
             for name, known in CP2_METADATA.items()), "EXACT_INDEPENDENT_CP2_CURSOR_SOURCE_PINS")
    state, args = (json.loads(read(CP2 / name, inventory["files"][name]["SHA256"],
                                   exact=inventory["files"][name]["bytes"])) for name in ("trainer_state.json", "args.json"))
    return originals, plan["command"], cursor(state, args, 100)


def cpu_args(command, tmp):
    need(command[0] == str(RUN / "framework/vlm/runtime/swift_entry.py") and command[1] == "sft",
         "EXACT_ORIGINAL_UNIFIED_SFT_ENTRY")
    argv = command[2:].copy()
    exact = {"--dataset": str(VIEW), "--model": str(MODEL), "--torch_dtype": "bfloat16",
             "--per_device_train_batch_size": "1", "--gradient_accumulation_steps": "4", "--max_steps": "25",
             "--warmup_steps": "5", "--model_type": "minicpmv4_6", "--attn_impl": "sdpa",
             "--data_seed": "42", "--seed": "42", "--dataset_shuffle": "true", "--dataloader_num_workers": "4",
             "--external_plugins": str(RUN / "src/off_callback.py"), "--callbacks": "minicpm_off_two_updates"}
    for key, value in exact.items():
        need(argv.count(key) == 1 and argv[argv.index(key) + 1] == value, "EXACT_ORIGINAL_SFT_ARGUMENT")
    for key in ("--external_plugins", "--callbacks"):
        i = argv.index(key)
        need(i + 2 == len(argv) or argv[i + 2].startswith("--"), "EXACT_ONLY_ORIGINAL_TRAINING_PLUGIN")
        del argv[i:i+2]
    need(argv.count("--output_dir") == 1 and "--use_cpu" not in argv and "--resume_from_checkpoint" not in argv,
         "EXACT_PROBE_OUTPUT_AND_CPU_ARG_ROUTE")
    argv[argv.index("--output_dir")+1] = str(tmp/"unused-output")
    argv[argv.index("--model")+1] = str(PROCESSOR)
    return argv + ["--use_cpu", "true"]


def resolve_providers():
    import ast

    sources = {name: read(path, pin, 512 << 10) for name, (path, pin) in PROVIDERS.items()}
    names = dict(mixin="swift.trainers.mixin", shard="swift.dataloader.shard", sft="swift.pipelines.train.sft",
                 dataset="swift.dataset.loader", trainer="transformers.trainer")
    imported = {name: importlib.import_module(name_path) for name, name_path in names.items()}
    need(all(Path(mod.__file__) == PROVIDERS[name][0] for name, mod in imported.items()), "EXACT_ACTIVE_NATIVE_PROVIDER_PATHS")
    trainer = imported["trainer"]
    parsed = ast.parse(sources["trainer"])
    cls = next(node for node in parsed.body if isinstance(node, ast.ClassDef) and node.name == "Trainer")
    methods = {node.name: node for node in cls.body if isinstance(node, ast.FunctionDef)}
    init = methods["_init_training_state"]
    observed = {ast.unparse(node) for node in ast.walk(init) if isinstance(node, (ast.Assign, ast.AugAssign))}
    need({"epochs_trained = int(self.state.global_step // num_update_steps_per_epoch)",
          "steps_trained_in_current_epoch = self.state.global_step % num_update_steps_per_epoch",
          "steps_trained_in_current_epoch *= self.args.gradient_accumulation_steps"} <= observed,
         "ORIGINAL_TRAINER_EPOCH_AND_ACCUMULATION_CURSOR_ARITHMETIC")
    epoch = methods["_run_epoch"]
    uses = {}
    for node in ast.walk(epoch):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id == "skip_first_batches":
                uses.setdefault("skip", []).append(node.lineno)
            if isinstance(node.func, ast.Attribute) and node.func.attr == "set_epoch":
                uses.setdefault("epoch", []).append(node.lineno)
    need(len(uses.get("skip", [])) == len(uses.get("epoch", [])) == 1 and uses["skip"][0] < uses["epoch"][0]
         and inspect.getsourcefile(trainer.Trainer._run_epoch) == str(PROVIDERS["trainer"][0]),
         "EXACT_TRAINER_SKIP_THEN_SET_EPOCH")
    return imported


def arrow(first, second, wanted):
    from datasets import Dataset

    need(type(first) is type(second) is Dataset and len(first) == len(second) == SIZE
         and first._indices is None and second._indices is not None, "TWO_ACTUAL_SWIFT_ARROW_LOADS")
    ft, st = first._data.table, second._data.table
    columns = set(ft.column_names)
    need(columns in ({"messages", "images", "dataset"}, {"messages", "images", "dataset", "id"})
         and ft.num_rows == st.num_rows == SIZE and ft.schema.equals(st.schema, check_metadata=True)
         and ft.equals(st, check_metadata=False), "EXACT_NATIVE_ARROW_PHYSICAL_TABLE_AND_SCHEMA")
    need(str(ft.schema.field("dataset").type) == "string" and ft.column("dataset").to_pylist() == [str(VIEW)] * SIZE,
         "NATIVE_ARROW_DATASET_ROUTE")
    if "id" in columns:
        need(ft.column("id").to_pylist() == [row["id"] for row in wanted], "NATIVE_ARROW_SOURCE_IDS")
    indices = second._indices.table
    need(indices.column_names == ["indices"], "NATIVE_ARROW_INDEX_COLUMN")
    order = indices.column("indices").to_pylist()
    need(len(order) == SIZE and set(order) == set(range(SIZE)) and order != list(range(SIZE)),
         "EXACT_NATIVE_ARROW_PERMUTATION")
    plain, shuffled = (dataset.select_columns(["messages"]).with_format(None) for dataset in (first, second))
    inverse = {physical: logical for logical, physical in enumerate(order)}
    typed = []
    for physical, row in enumerate(wanted):
        raw = {name: ft.column(name)[physical].as_py() for name in ("messages", "images")}
        expected = projected(row)
        observed = projected(raw)
        p, s = plain[physical]["messages"], shuffled[inverse[physical]]["messages"]
        need(observed == expected and type(p) is list and all(type(item) is dict for item in p)
             and p == s == expected["messages"], "EXACT_NATIVE_TYPED_ARROW_ROW_VALUES")
        typed.append(digest(wire(observed)))
    return order, typed, shuffled, ft


class ObservationDataset:
    def __init__(self, order, messages, table):
        self.order, self.messages, self.table = order, messages, table
        self.fetches = []

    def __len__(self):
        return len(self.order)

    def __getitem__(self, logical):
        need(type(logical) is int and 0 <= logical < SIZE, "EXACT_PHYSICAL_FETCH_INDEX")
        p = self.order[logical]
        row = projected(dict(messages=self.messages[logical]["messages"],
                             images=self.table.column("images")[p].as_py()))
        self.fetches.append(logical)
        return dict(logical=logical, physical=p, typed_SHA256=digest(wire(row)))


def one_item(items):
    need(type(items) is list and len(items) == 1, "ONE_ACTUAL_METADATA_COLLATOR_ROW")
    return items[0]


def verify_slots(base, yielded, fetches, prefix, order, typed):
    need(len(base) == SKIP and base == prefix[:SKIP], "NATIVE_ORIGINAL_PREFIX_8")
    need(len(yielded) == NEXT and fetches in (prefix[SKIP:SKIP+NEXT], prefix[SKIP:SKIP+NEXT+1]),
         "NATIVE_SKIP_WITHOUT_SKIPPED_ROW_FETCH")
    expected = [dict(logical=i, physical=order[i], typed_SHA256=typed[order[i]]) for i in prefix[SKIP:SKIP+NEXT]]
    need(yielded == expected, "EXACT_FIRST_FOUR_REAL_RESUMED_LOADER_ROWS")
    return [dict(logical=i, physical=order[i], source_ordinal=order[i] % 6 + 1,
                 typed_SHA256=typed[order[i]]) for i in prefix[:SKIP+NEXT]]


def native_metadata(torch, rank, original, command, saved_cursor, provider_log, scratch):
    from accelerate.data_loader import SkipBatchSampler, skip_first_batches

    load = resolve_providers()
    trainer, mixin, shard = (load[key] for key in ("trainer", "mixin", "shard"))
    accel_path = Path(inspect.getsourcefile(SkipBatchSampler))
    need(accel_path == ACCELERATE, "ORIGINAL_DTK_ACCELERATE_IMPORT_PATH")
    actual = accel_path.lstat()
    need(stat.S_ISREG(actual.st_mode) and 0 < actual.st_size <= 256 << 10,
         "BOUNDED_ACTUAL_ACCELERATE_PROVIDER_FILE")
    raw = accel_path.read_bytes()
    pin = digest(raw)
    read(accel_path, pin, 256 << 10, exact=len(raw))
    put(provider_log, dict(bytes=len(raw), SHA256=pin, runtime_accelerate_import_verified=True,
                           candidate_4757_equal=(len(raw), pin) == (66830, CANDIDATE_ACCELERATE),
                           original_4484_accelerate_identity="UNVERIFIED"))
    need((len(raw), pin) == (66830, CANDIDATE_ACCELERATE) and trainer.skip_first_batches is skip_first_batches,
         "ACTUAL_DTK_ACCELERATE_MATCHES_SEPARATE_4757_CANDIDATE")
    cls = load["sft"].SwiftSft
    arg_holder = object.__new__(cls)
    arg = arg_holder._parse_args(cpu_args(command, scratch))
    t = arg.training_args
    need(t.use_cpu is t.bf16 is True and arg.dataset_shuffle is arg.train_dataloader_shuffle is True
         and arg.seed == arg.data_seed == 42 and arg.per_device_train_batch_size == 1
         and arg.gradient_accumulation_steps == 4 and arg.dataloader_num_workers == 4 and arg.split_dataset_ratio == 0
         and not arg.val_dataset and not arg.deepspeed and arg.packing is arg.padding_free is arg.group_by_length
         is arg.dataloader_drop_last is False, "EXACT_ORIGINAL_MINICPM_CPU_PARSE")
    datasets = []
    for state in (False, True):
        bound = copy(arg)
        bound.dataset_shuffle = state
        arg_holder.args = bound
        train, validation = cls._get_dataset(arg_holder)
        need(validation is None, "NO_VALIDATION_OR_BLIND_DATA")
        datasets.append(train)
    order, typed, message, table = arrow(*datasets, original)
    dist = torch.distributed
    need(dist.is_initialized() and (dist.get_rank(), dist.get_world_size()) == (rank, WORLD)
         and not torch.cuda.is_initialized(), "ACTUAL_NATIVE_RANK_WORLD_AND_NO_GPU")
    metadata = ObservationDataset(order, message, table)
    args = SimpleNamespace(process_index=dist.get_rank(), dataloader_num_workers=0,
                           dataloader_persistent_workers=False, dataloader_prefetch_factor=None,
                           dataloader_pin_memory=False, dataloader_drop_last=arg.dataloader_drop_last,
                           train_dataloader_shuffle=arg.train_dataloader_shuffle, data_seed=arg.data_seed,
                           deepspeed=arg.deepspeed, group_by_length=arg.group_by_length)
    holder = SimpleNamespace(template=SimpleNamespace(sequence_parallel_size=1), train_dataset=metadata,
                             _train_batch_size=1, data_collator=one_item,
                             accelerator=SimpleNamespace(device=torch.device("cpu")), args=args)
    method = mixin.DataLoaderMixin.get_train_dataloader
    patch = mixin.SwiftMixin._patch_skip_first_batches
    need(method.__globals__["BatchSamplerShard"] is shard.BatchSamplerShard
         and method.__globals__["DataLoaderShard"] is shard.DataLoaderShard, "EXACT_NATIVE_SWIFT_LOADER_PROVIDERS")
    builds = []

    def build(skip_batches=0):
        loader = method(holder, skip_batches=skip_batches)
        builds.append((skip_batches, loader))
        return loader

    holder.get_train_dataloader = build
    before_rng = torch.get_rng_state()
    plain = torch.Generator(device="cpu")
    plain.manual_seed(args.data_seed + saved_cursor["epoch_index"])
    prefix = torch.randperm(SIZE, generator=plain, device="cpu").tolist()[rank::WORLD]
    need(torch.equal(before_rng, torch.get_rng_state()), "CPU_REFERENCE_PRESERVES_RNG")
    with patch(holder):
        active = trainer.skip_first_batches
        context = inspect.getclosurevars(active).nonlocals
        need(active is not skip_first_batches and inspect.getsourcefile(active) == str(PROVIDERS["mixin"][0])
             and context.get("self") is holder and context.get("origin_skip_first_batches") is skip_first_batches,
             "EXACT_LIVE_NATIVE_SWIFT_SKIP_PATCH")
        base = build()
        resumed = active(base, saved_cursor["microbatches_to_skip"])
        need(builds == [(0, base), (SKIP, resumed)] and base is not resumed
             and type(base) is type(resumed) is shard.DataLoaderShard and len(base) == 100 and len(resumed) == 92,
             "NATIVE_BASE_AND_REBUILT_LOADER_100_92")
        wrapper = resumed.batch_sampler
        need(type(wrapper) is SkipBatchSampler and wrapper.skip_batches == SKIP
             and type(wrapper.batch_sampler) is type(base.batch_sampler) is shard.BatchSamplerShard
             and wrapper.batch_sampler is not base.batch_sampler, "TRUE_NATIVE_NESTED_SAMPLER")
        base.set_epoch(saved_cursor["epoch_index"])
        resumed.set_epoch(saved_cursor["epoch_index"])
        for item in (base.batch_sampler, wrapper.batch_sampler):
            desired = dict(rank=rank, world_size=WORLD, tp_size=1, total_samples=100, batch_size=1,
                           base_seed=42, curr_seed=42, group_by_length=False, shuffle=True, drop_last=False)
            need(all(getattr(item, key) == expected for key, expected in desired.items()), "EXACT_RANK_SAMPLER_STATE")
        from itertools import islice
        base_positions = [slots[0] for slots in islice(iter(base.batch_sampler), SKIP)]
        iterator = iter(resumed)
        try:
            rows = [next(iterator) for _ in range(NEXT)]
        finally:
            iterator.close()
        need(trainer.skip_first_batches is active, "NATIVE_PATCH_LIFETIME")
    need(trainer.skip_first_batches is skip_first_batches and not torch.cuda.is_initialized(),
         "RESTORED_PATCH_AND_NO_GPU_INITIALIZATION")
    slots = verify_slots(base_positions, rows, metadata.fetches, prefix, order, typed)
    return dict(rank=rank, order_SHA256=digest(wire(order)), native_metadata_only=True, base_len=100, resumed_len=92,
                skipped_dataset_fetches=0, actual_retained_fetches=len(metadata.fetches), slots=slots)


def assert_no_device_fd():
    for entry in Path("/proc/self/fd").iterdir():
        try:
            path = os.readlink(entry)
        except FileNotFoundError:
            continue
        need(path != "/dev/kfd" and not path.startswith("/dev/dri/"), "NO_ACTUAL_GPU_DEVICE_FD")


def torch_guard():
    import torch
    import safetensors
    import safetensors.torch

    def deny(*_args, **_kwargs):
        raise PermissionError("NO_MODEL_WEIGHT_BODY_OR_GPU_INITIALIZATION")

    torch.cuda._lazy_init = deny
    torch.load = torch.serialization.load = deny
    safetensors.safe_open = safetensors.torch.safe_open = safetensors.torch.load_file = deny

    def audit(event, fields):
        if event != "open" or not fields or not isinstance(fields[0], (str, bytes)):
            return
        name = os.fsdecode(fields[0])
        if re.search(r"\.(?:pt|pth|bin|safetensors)(?:$|/)", name, re.I):
            # Torch native modules can use binary files beneath the image; only original project assets are forbidden.
            if name.startswith(str(R) + "/") or name.startswith(("model.safetensors", "pytorch_model.bin")):
                deny()

    sys.addaudithook(audit)
    torch.set_num_threads(1)
    return torch


def qualified_shm(path):
    info = path.lstat()
    need(path.resolve(strict=True) == path and stat.S_ISDIR(info.st_mode)
         and info.st_uid in (0, os.geteuid()) and stat.S_IMODE(info.st_mode) == 0o1777
         and not os.statvfs(path).f_flag & os.ST_RDONLY, "WRITABLE_LOCAL_STICKY_STORE")
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        details = (Path("/proc/self/fdinfo") / str(fd)).read_text().splitlines()
        mounts = [row.split() for row in details if row.startswith("mnt_id:")]
        need(len(mounts) == 1 and len(mounts[0]) == 2, "EXACT_SHM_FD_MOUNT")
        number = mounts[0][1]
        rows = [row.split() for row in Path("/proc/self/mountinfo").read_text().splitlines() if row.split()[0] == number]
        need(len(rows) == 1 and rows[0][3:5] == ["/", str(path)]
             and rows[0][rows[0].index("-")+1] == "tmpfs"
             and rows[0][2] == f"{os.major(info.st_dev)}:{os.minor(info.st_dev)}"
             and os.fstat(fd).st_ino == info.st_ino, "EXACT_EFFECTIVE_NODE_LOCAL_TMPFS")
    finally:
        os.close(fd)
    return info.st_dev


def target_scope(args):
    need(sys.platform == "linux" and os.geteuid() == 154459 and re.fullmatch("[0-9a-f]{32}", args.request)
         and args.request not in (OFF_REQUEST, "1fde0c1744ce40898ed9d7a2724f0fac")
         and args.parent == os.environ.get("SLURM_JOB_ID") and re.fullmatch(r"\d+", os.environ.get("SLURM_STEP_ID", ""))
         and args.node == socket.gethostname().split(".")[0] and re.fullmatch(r"f\d+r\d+n\d+", args.node)
         and os.environ.get("SLURM_STEP_GPUS") in (None, "", "(null)")
         and os.environ.get("SLURM_GPUS_ON_NODE") in (None, "", "0")
         and all(os.environ.get(name) == "-1" for name in MASKS), "ACTUAL_UID_HOST_NUMBERED_ZERO_GRES")
    step = args.parent + "." + os.environ["SLURM_STEP_ID"]
    token = f"/job_{args.parent}/step_{os.environ['SLURM_STEP_ID']}/"
    need(any(token in row + "/" for row in Path("/proc/self/cgroup").read_text().splitlines()),
         "ACTUAL_NUMBERED_STEP_CGROUP")
    for path in (RUN, TRAIN, CPU6, HERE, SWIFT.parent, Path("/minicpm-transformers")):
        need(os.statvfs(path).f_flag & os.ST_RDONLY, "ACTUAL_SOURCE_MEDIA_AND_CP2_READONLY_MOUNTS")
    return R / "results" / ("training-minicpm-off-cp2-order-" + args.request), step


def worker(args):
    target, _ = target_scope(args)
    rank = args.rank
    need(0 <= rank < WORLD and time.monotonic() < args.deadline, "EXACT_LIVE_RANK_AND_DEADLINE")
    store = args.store
    device = qualified_shm(Path("/dev/shm"))
    folder = store.parent.lstat()
    need(store.parent.resolve(strict=True) == store.parent and store.parent.parent == Path("/dev/shm")
         and store.name == "gloo" and folder.st_dev == device and folder.st_uid == os.geteuid()
         and folder.st_ino == args.store_ino and stat.S_IMODE(folder.st_mode) == 0o700, "SAME_PRIVATE_FILESTORE_INODE")
    first, command, position = original_ingress()
    assert_no_device_fd()
    torch = torch_guard()
    dist = torch.distributed
    need(dist.is_gloo_available(), "ACTUAL_TORCH_GLOO_AVAILABLE")
    phase = "init"
    try:
        dist.init_process_group("gloo", init_method=store.as_uri(), rank=rank, world_size=WORLD,
                                timeout=timedelta(seconds=max(2, min(45, args.deadline - time.monotonic()))))
        phase = "native_metadata"
        result = native_metadata(torch, rank, first, command, position, target / f"rank-{rank}.provider.json", Path(os.environ["TMPDIR"]))
        phase = "destroy"
        dist.destroy_process_group()
        need(not dist.is_initialized() and not torch.cuda.is_initialized(), "GLOO_DESTROYED_GPU_NEVER_INITIALIZED")
        assert_no_device_fd()
        put(target / f"rank-{rank}.private.json", result)
        return 0
    except BaseException as exc:
        if dist.is_initialized():
            try:
                dist.destroy_process_group()
            except Exception:
                pass
        put(target / f"rank-{rank}.failure.json", details(exc, phase))
        return 2


def details(exc, phase):
    import traceback

    return dict(phase=phase, type=type(exc).__name__,
                reason=str(exc) if re.fullmatch(r"[A-Z0-9_]+", str(exc)) else None,
                message_SHA256=digest(str(exc).encode()),
                frames=[dict(file=Path(item.filename).name, line=item.lineno, name=item.name)
                        for item in traceback.extract_tb(exc.__traceback__)[-8:]])


def historic_compare(records):
    header = json.loads(read(CPU6 / "worker-result.json",
                             "839ac443deb900103175835b5db9ba08702ca854c52659bd68b890cb5545b6b1", exact=1453))
    identity = header["native_identities"]
    table = json.loads(read(CPU6 / "native-identities-private.json", identity["SHA256"], 512 << 10, exact=identity["bytes"]))
    need(len(table) == 6 and [row["ordinal"] for row in table] == list(range(1, 7)), "EXACT_4479_NATIVE_COUNTS")
    signatures = {row["ordinal"]: (row["length"], row["shifted_supervised_tokens"]) for row in table}
    matches = 0
    for rank, want in enumerate(RANK_PINS):
        result_file = RUN / "continuous/train/minicpm-usgs-witness" / f"rank-{rank:02d}" / "result.json"
        trace = json.loads(read(result_file, want["SHA256"], exact=want["bytes"]))
        need(trace["request"] == OFF_REQUEST and trace["rank"] == rank and trace["world_size"] == WORLD
             and len(trace["inputs"]) == SKIP and trace["completed_global_step"] == 2,
             "EXACT_ORIGINAL_4484_PRIVATE_RANK_RESULT")
        for i, (old, predicted) in enumerate(zip(trace["inputs"], records[rank]["slots"][:SKIP], strict=True), 1):
            need(old["ordinal"] == i and old["global_step"] == (i-1)//GA
                 and HEX.fullmatch(old["full_input"]["SHA256"]), "EXACT_ORIGINAL_GPU_FORWARD_BOUNDARIES")
            tok = old["tokens"]
            matches += (tok["padded_input_tokens"], tok["shifted_supervised_tokens"]) == signatures[predicted["source_ordinal"]]
    return dict(historic_tokens_checked=WORLD*SKIP, historic_tokens_matches=matches,
                historic_source_rows_distinguishable=len(set(signatures.values())) == 6,
                historic_token_order_matches=matches==WORLD*SKIP,
                historic_source_sequence_identified_by_token_counts=(len(set(signatures.values())) == 6 and matches==WORLD*SKIP),
                physical_original_GPU_ordinals_verified=False)


def parent(args):
    target, step = target_scope(args)
    verified_source(args.manifest_sha)
    need(45 <= args.budget <= 300, "BOUNDED_ZERO_GRES_DEADLINE")
    target.mkdir(mode=0o700)
    original_ingress()
    stop = time.monotonic() + args.budget
    qualified_shm(Path("/dev/shm"))
    children, status = [], []
    workspace = tempfile.TemporaryDirectory(prefix="mp3-", dir="/tmp")
    rendezvous = tempfile.TemporaryDirectory(prefix="mp3-", dir="/dev/shm")
    error = None
    try:
        store_root = Path(rendezvous.name)
        store = store_root / "gloo"
        need(not os.path.lexists(store), "EXCLUSIVE_INITIALLY_ABSENT_FILESTORE")
        ino = store_root.stat().st_ino
        for rank in range(WORLD):
            tmp = Path(workspace.name) / str(rank)
            tmp.mkdir(mode=0o700)
            env = dict(os.environ, GLOO_SOCKET_IFNAME="lo", HF_HUB_OFFLINE="1",
                       TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1",
                       TMPDIR=str(tmp), TEMP=str(tmp), TMP=str(tmp), HF_DATASETS_CACHE=str(tmp/"datasets"),
                       MODELSCOPE_CACHE=str(tmp/"modelscope"), HF_HOME=str(tmp/"hf"), OMP_NUM_THREADS="1",
                       TOKENIZERS_PARALLELISM="false", LOCAL_RANK=str(rank), RANK=str(rank), WORLD_SIZE=str(WORLD))
            command = [sys.executable, "-B", str(HERE / "probe.py"), "--request", args.request,
                       "--node", args.node, "--parent", args.parent, "--manifest-sha", args.manifest_sha,
                       "--rank", str(rank),
                       "--store", str(store), "--store-ino", str(ino), "--deadline", str(stop)]
            children.append(subprocess.Popen(command, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                             start_new_session=True))
        for child in children:
            status.append(child.wait(timeout=max(0.01, stop - time.monotonic())))
    except BaseException as exc:
        error = details(exc, "parent")
    finally:
        for child in children:
            if child.returncode is None:
                try:
                    os.killpg(child.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                child.wait(timeout=10)
        workspace.cleanup()
        rendezvous.cleanup()
    paths = [target / f"rank-{rank}.private.json" for rank in range(WORLD)]
    seen = [json.loads(path.read_bytes()) for path in paths if path.is_file()]
    result = dict(request=args.request, step=step, passed=False, planned_ranks=WORLD, observed_ranks=len(seen),
                  planned_reconstructed=64, planned_next=32, actual_GPU=0, model_loads=0, optimizer_updates=0,
                  original_CP2_in_place=True, error=error, rank_exits=status, local_scratch_clean=True,
                  original_4479_SHA256=ARCHIVE_4479, original_4484_4486_SHA256=ARCHIVE_4484_4486,
                  original_cursor_receipt_SHA256=CURSOR_RECEIPT_SHA, original_4484_accelerate_identity="UNVERIFIED")
    try:
        need(error is None and status == [0]*WORLD and len(seen) == WORLD and
             [row["rank"] for row in seen] == list(range(WORLD)) and
             len({row["order_SHA256"] for row in seen}) == 1 and
             len({item["physical"] for row in seen for item in row["slots"]}) == 96,
             "CONSENSUS_800_ARROW_64_PREFIX_AND_32_RETAINED_OCCURRENCES")
        result.update(historic_compare(seen))
        result.update(passed=True, full_physical_values_verified=800, cursor_epoch_index=0,
                      cursor_skip_microbatches=8, reconstructed_prefix=64, next_native_loader_slots=32,
                      model_or_training_ready=False, production_worker_equivalence_verified=False,
                      rank_private_SHA256=[digest(path.read_bytes()) for path in paths])
    except Exception as exc:
        result["error"] = details(exc, "collect")
    value = put(target / "result.json", result)
    summary = {key: result[key] for key in ("request", "step", "passed", "planned_ranks", "observed_ranks")}
    print(json.dumps(dict(summary, result_SHA256=value), sort_keys=True), flush=True)
    return 0 if result["passed"] else 2


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("request", "node", "parent", "manifest-sha"):
        p.add_argument("--" + key, required=True)
    p.add_argument("--budget", type=int, default=240)
    p.add_argument("--rank", type=int)
    p.add_argument("--store", type=Path)
    p.add_argument("--store-ino", type=int)
    p.add_argument("--deadline", type=float)
    args = p.parse_args()
    try:
        return parent(args) if args.rank is None else worker(args)
    except BaseException as exc:
        print(json.dumps(dict(passed=False, **details(exc, "entry")), sort_keys=True), flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
