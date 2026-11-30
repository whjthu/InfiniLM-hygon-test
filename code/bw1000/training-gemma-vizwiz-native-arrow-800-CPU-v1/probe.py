"""Observe the native eight-rank VizWiz train-only Arrow order without model execution."""
import argparse
from collections import Counter
import importlib
import json
import os
from pathlib import Path
import re
import socket
import stat
import sys
import tempfile

import lineage
import native_route
import sampler_v6 as runtime

HERE = Path(__file__).resolve().parent
N, WORLD, FIRST = 800, 8, 12
PER_RANK = N // WORLD
PROJECT = Path("/public/home/aclsylqidf/hygon-inference-refactor-20261014")
VIEW = PROJECT / "incoming/gemma-vizwiz-train-only-800-v1/train800-swift.jsonl"
VIEW_SHA = "cebeecad13db010a06f2ae7ef48260c6b26cc5ad42ea4993f6b8a60849ce1ad4"
VIEW_BYTES = 345722
PROCESSOR = PROJECT / "results/training-gemma-processor-assets-v1/models/gemma-3-4b-it"
PROCESSOR_PIN = "eaab7b89d89e5cbe27391c3601ab36acfa5aa35f8c0ea18f6f1730d5424d228b"
DATALOADER_PIN = "cb8d82b0de999f21349b7dd261d30919fcf692f0b1d7504ca2594e88e8fd0e96"
PLAN_PIN = "12d67618d386b04ac973e59e4580f32e8cb938e77d7322fb2bd5e4c31bf64de7"
SCOPE_REQUEST = "da32d7ebf36d48dc94cf3557db5e82e8"
INDEPENDENT_REQUEST = "a3a4ce14a3df4a389bb5b8388fd5e9e9"
INDEPENDENT_VIEW_SHA = "ab08c18119dc73fbad572837a5378d4e176809393dd71242841910a96d44c888"
MASKS = ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES")
need = lineage.need


def deny(*args, **kwargs):
    raise PermissionError("NO_MODEL_MEDIA_OR_DEVICE_ACCESS")


def audit(event, values):
    if event == "open" and values and isinstance(values[0], (str, bytes)):
        path = os.fsdecode(values[0])
        if re.search(r"\.(safetensors|pt|pth|bin|jpe?g|png|webp)(?:$|/)", path, flags=re.I) or re.match(
                r"^/dev/(?:kfd|dri)(?:$|/)", path):
            deny()
    if event == "socket.connect" and len(values) == 2 and getattr(values[0], "family", None) in (
            socket.AF_INET, socket.AF_INET6):
        deny()


def readonly(path, size, digest):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
    try:
        need(bool(os.fstatvfs(fd).f_flag & os.ST_RDONLY), "EXACT_READONLY_INPUT_MOUNT")
        before = os.fstat(fd)
        need(stat.S_ISREG(before.st_mode) and before.st_size == size and path.resolve(strict=True) == path,
             "EXACT_READONLY_REGULAR_FILE")
        with os.fdopen(os.dup(fd), "rb") as stream:
            raw = stream.read(size + 1)
        after, current = path.stat(), os.fstat(fd)
        fields = ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns")
        need(all(getattr(before, field) == getattr(after, field) == getattr(current, field)
                 for field in fields) and len(raw) == size and lineage.digest(raw) == digest,
             "EXACT_READONLY_INPUT_IDENTITY")
        return raw
    finally:
        os.close(fd)


def view_rows(raw, wanted=VIEW_SHA, size=VIEW_BYTES):
    need(len(raw) == size and lineage.digest(raw) == wanted, "EXACT_ORIGINAL_800_VIEW_BYTES")
    rows = raw.splitlines(keepends=True)
    need(len(rows) == N and all(row.endswith(b"\n") for row in rows), "EXACT_800_COMPLETE_SOURCE_LINES")
    hashes = [lineage.digest(row) for row in rows]
    need(len(set(hashes[:12])) == 12 and hashes == [hashes[i % 12] for i in range(N)] and
         Counter(Counter(hashes).values()) == {66: 4, 67: 8}, "EXACT_FROZEN_TWELVE_SOURCE_ROSTER")
    values = {i: (lineage.canonical_row(lineage.strict_json(row)), None) for i, row in enumerate(rows)}
    return values, hashes


def validate_processor():
    manifest = HERE / "MODEL_PROCESSOR_FILES.json"
    raw = runtime.pin(manifest, 16384, PROCESSOR_PIN, exact=False)
    files = lineage.strict_json(raw)["files"]
    need(len(files) == 14 and {item.name for item in PROCESSOR.iterdir()} == set(files),
         "EXACT_PROCESSOR_METADATA_ONLY_MEMBERS")
    for name, item in files.items():
        need(re.fullmatch(r"[A-Za-z0-9_.-]+", name) and not re.search(r"\.(safetensors|pt|pth|bin)$", name),
             "EXACT_PROCESSOR_METADATA_ONLY_NAMES")
        readonly(PROCESSOR / name, item["bytes"], item["SHA256"])


def scratch_root(path):
    need(path.is_absolute() and path.resolve(strict=True) == path and path.is_relative_to(Path("/tmp")) and
         path.is_dir() and len(os.fsencode(path)) <= 42 and path.stat().st_uid == os.getuid() and
         stat.S_IMODE(path.stat().st_mode) == 0o700, "EXACT_PRIVATE_LOCAL_SCRATCH")
    return path


def provider():
    from importlib.metadata import version
    import torch

    need(str(torch.__version__) == "2.10.0+das.opt1.dtk2604.2606161421.g91a580" and
         torch.version.hip == "6.3.26113" and torch.version.cuda is None and not torch.cuda.is_initialized() and
         version("transformers") == "5.12.1" and version("ms-swift") == "4.4.2",
         "EXACT_MASKED_GEMMA_RUNTIME_PROVIDER")
    torch.cuda._lazy_init = deny
    provider_path = Path(torch.utils.data.dataloader.__file__).resolve(strict=True)
    runtime.pin(provider_path, 250000, DATALOADER_PIN, exact=False)
    torch.set_num_threads(1)
    return torch, runtime.check_provider()


def draw(torch, output, rank, scratch):
    import safetensors
    import safetensors.torch
    from datasets import Dataset
    from types import SimpleNamespace

    torch.cuda._lazy_init = deny
    torch.load = torch.serialization.load = deny
    safetensors.safe_open = safetensors.torch.safe_open = safetensors.torch.load_file = deny
    expected, _ = view_rows(readonly(VIEW, VIEW_BYTES, VIEW_SHA))
    validate_processor()
    command = lineage.strict_json(runtime.pin(HERE / "continuous-plan.json", 32768, PLAN_PIN, exact=False))["command"]
    cls, get_dataset = native_route.actual_swift(runtime.pin)
    parsed, load = native_route.original_loader(command, VIEW, PROCESSOR, scratch / "unused", cls, get_dataset)
    need(parsed.model_type == parsed.template == "gemma3_vision" and parsed.max_length == 512 and
         parsed.max_pixels == 262144, "EXACT_ORIGINAL_GEMMA_PARSED_TEMPLATE")
    unshuffled, shuffled = load(False), load(True)
    order, messages, typed = lineage.arrow_projection(unshuffled, shuffled, Dataset, expected, str(VIEW))
    metadata = lineage.ObservedOccurrences(messages, shuffled._data.table, order)
    traversal = native_route.MetadataTraversalArguments(parsed, torch.distributed, rank)
    mixin = importlib.import_module("swift.trainers.mixin").DataLoaderMixin
    impl = importlib.import_module("swift.dataloader.shard")
    need(native_route.method_globals_are_actual(mixin.get_train_dataloader, impl), "EXACT_REAL_SHARD_GLOBALS")
    holder = SimpleNamespace(template=SimpleNamespace(sequence_parallel_size=1), train_dataset=metadata,
                             _train_batch_size=1, data_collator=lineage.collate_observed,
                             accelerator=SimpleNamespace(device=torch.device("cpu")), args=traversal)
    loader = mixin.get_train_dataloader(holder, skip_batches=0)
    shard = loader.batch_sampler
    need(type(loader) is impl.DataLoaderShard and type(shard) is impl.BatchSamplerShard and
         loader.dataset is metadata and len(loader) == len(shard) == shard.total_samples == PER_RANK and
         shard.rank == rank and all(getattr(shard, key, None) == want for key, want in runtime.FIELDS.items()),
         "EXACT_NATIVE_OWNER_SHARD_GEOMETRY")
    actual = []
    iterator = iter(loader)
    try:
        for value in iterator:
            need(len(actual) < PER_RANK, "EXACT_NATIVE_RANK_DRAW_CAPACITY")
            actual.append(value)
    finally:
        close = getattr(iterator, "close", None)
        if close is not None:
            close()
    need(len(actual) == PER_RANK and not torch.cuda.is_initialized(), "EXACT_NATIVE_CPU_RANK_COMPLETION")
    runtime.write(output / f"rank-{rank}-arrow-private.json",
                  {"rank": rank, "order": order, "typed": [typed[i] for i in range(N)], "observed": actual})
    return [item["logical"] for item in actual]


def worker(output, rank, deadline, store, store_pin):
    with open(os.devnull, "wb") as sink:
        os.dup2(sink.fileno(), 1)
        os.dup2(sink.fileno(), 2)
        try:
            scratch = Path(tempfile.mkdtemp(prefix=f"rank{rank}-", dir=scratch_root(Path(os.environ["VIZWIZ_CPU_SCRATCH"]))))
            cache = {"TMPDIR": "tmp", "HF_HOME": "hf-home", "HF_DATASETS_CACHE": "datasets",
                     "HF_HUB_CACHE": "hub", "MODELSCOPE_CACHE": "modelscope"}
            for key, name in cache.items():
                path = scratch / name
                path.mkdir(mode=0o700)
                os.environ[key] = str(path)
            tempfile.tempdir = None
            sys.addaudithook(audit)
        except Exception as error:
            runtime.mark(output, rank, "start", "error", **runtime.failure(error))
            raise SystemExit(2) from None
        runtime.rank_draw = lambda torch, _shard, owner: draw(torch, output, owner, scratch)
        runtime.worker(output, rank, deadline, store, store_pin, load_provider=provider)


def assemble(ranks, native_logical, expected_values, hashes):
    need(type(ranks) is list and len(ranks) == len(native_logical) == WORLD and len(hashes) == N,
         "EXACT_FULL_EIGHT_RANK_ARROW_REPORTS")
    order = lineage.check_permutation(ranks[0]["order"])
    typed = [lineage.digest(lineage.encode(expected_values[i][0])) for i in range(N)]
    need(order != list(range(N)), "EXACT_NATIVE_NONIDENTITY_SHUFFLE")
    for rank, (values, logical) in enumerate(zip(ranks, native_logical, strict=True)):
        need(values["rank"] == rank and values["order"] == order and values["typed"] == typed and
             len(logical) == len(values["observed"]) == PER_RANK, "EXACT_OWNER_AND_COMPLETE_ARROW_CONSENSUS")
        for logical_id, observed in zip(logical, values["observed"], strict=True):
            need(type(logical_id) is int and 0 <= logical_id < N, "EXACT_CANONICAL_LOGICAL_ID")
            physical = order[logical_id]
            need(observed == {"logical": logical_id, "physical": physical, "typed_row_SHA256": typed[physical]},
                 "EXACT_FETCHED_OCCURRENCE_NOT_CONTENT_ONLY")
    lineage.check_permutation([index for row in native_logical for index in row])
    return dict(schema="gemma-vizwiz-native-arrow-occurrences-v2", view_SHA256=VIEW_SHA,
                exact_native_full_table_and_training_shuffle=True, logical_to_physical=order,
                physical_source_line_SHA256=hashes, first12_logical_by_rank=[row[:FIRST] for row in native_logical],
                all_logical_by_rank=native_logical, typed_physical_row_SHA256=typed,
                verified_physical=N, verified_ranks=WORLD, diagnostic_loader_workers=0, production_loader_workers=4,
                physical_model_forward_order_verified=False, source_view_build_request=SCOPE_REQUEST,
                independent_view_request=INDEPENDENT_REQUEST, independent_view_receipt_SHA256=INDEPENDENT_VIEW_SHA)


def source_manifest(wanted):
    document = runtime.pin(HERE / "SOURCE_FILES.json", 16384, wanted, exact=False)
    manifest = lineage.strict_json(document)
    names = {"probe.py", "lineage.py", "native_route.py", "sampler_v6.py", "continuous-plan.json",
             "MODEL_PROCESSOR_FILES.json"}
    need(manifest["schema"] == "gemma-vizwiz-native-arrow-800-CPU-source-v1" and
         manifest["training_ready"] is False and set(manifest["files"]) == names,
         "EXACT_RENDERED_WITNESS_MEMBERS")
    for name, pin in manifest["files"].items():
        readonly(HERE / name, pin["bytes"], pin["SHA256"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", required=True)
    parser.add_argument("--parent", required=True)
    parser.add_argument("--node", required=True)
    parser.add_argument("--source-manifest-SHA256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    args = parser.parse_args()
    need(re.fullmatch(r"[0-9a-f]{32}", args.request) and args.request not in (SCOPE_REQUEST, INDEPENDENT_REQUEST)
         and args.request in args.output.name and args.output.is_relative_to(PROJECT / "results") and
         args.output.parent.resolve(strict=True) == args.output.parent, "EXACT_NEW_REQUEST_OUTPUT")
    need(all(os.environ.get(key) == "-1" for key in MASKS) and
         all(os.environ.get(key) == "1" for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE")),
         "EXACT_MASKED_OFFLINE_ENVIRONMENT")
    parent, step = os.environ.get("SLURM_JOB_ID", ""), os.environ.get("SLURM_STEP_ID", "")
    need(re.fullmatch(r"[0-9]+", parent) and parent == args.parent and re.fullmatch(r"[0-9]+", step) and
         re.fullmatch(r"f[0-9]+r[0-9]+n[0-9]+", args.node) and socket.gethostname().split(".")[0] == args.node and
         not os.environ.get("SLURM_STEP_GPUS") and os.environ.get("SLURM_GPUS_ON_NODE") in (None, "", "0") and
         any({"job_" + parent, "step_" + step} <= set(line.split(":")[-1].split("/"))
             for line in Path("/proc/self/cgroup").read_text().splitlines()), "EXACT_NUMBERED_ZERO_GRES_CONTEXT")
    scratch = scratch_root(args.scratch)
    need(not any(scratch.iterdir()), "EXACT_NEW_EMPTY_CPU_SCRATCH")
    os.umask(0o077)
    args.output.mkdir(mode=0o700)
    os.environ.update(GLOO_SOCKET_IFNAME="lo", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                      TOKENIZERS_PARALLELISM="false", VIZWIZ_CPU_SCRATCH=str(scratch))
    summary = dict(request=args.request, actual_step=parent + "." + step, planned_occurrences=N, planned_ranks=WORLD,
                   view_SHA256=VIEW_SHA, passed=False, actual_model_loaded=False, actual_optimizer_updates=0,
                   independent_zero_GRES_terminal_required=True, training_ready=False)
    try:
        source_manifest(args.source_manifest_SHA256)
        expected, hashes = view_rows(readonly(VIEW, VIEW_BYTES, VIEW_SHA))
        native = runtime.run(args.output, 210, target=worker)
        summary["native"] = {k: v for k, v in native.items() if k != "rank_logical_indices"}
        need(native["native_logical_permutation_verified"] and native["normal_ranks"] == native["reaped_ranks"] == WORLD,
             "EXACT_EIGHT_NATIVE_RANKS_CLEAN_COMPLETION")
        ranks = []
        for rank in range(WORLD):
            with (args.output / f"rank-{rank}-arrow-private.json").open("rb") as stream:
                raw = stream.read(100001)
            need(len(raw) <= 100000, "EXACT_BOUNDED_RANK_ARROW_OUTPUT")
            ranks.append(lineage.strict_json(raw))
        proof = assemble(ranks, native["rank_logical_indices"], expected, hashes)
        proof.update(request=args.request, actual_step=summary["actual_step"], native_order_SHA256=native["native_order_SHA256"],
                     plan_SHA256=PLAN_PIN, processor_manifest_SHA256=PROCESSOR_PIN,
                     native_data_source_SHA256=native_route.SOURCES["dataset/loader.py"][1],
                     native_sampler_source_SHA256=runtime.SHARD_PIN,
                     torch_dataloader_source_SHA256=DATALOADER_PIN, source_manifest_SHA256=args.source_manifest_SHA256)
        path = args.output / "vizwiz-native-arrow.private.json"
        runtime.write(path, proof)
        summary.update(passed=True, physical_proof_SHA256=lineage.digest(path.read_bytes()),
                       first_rank_occurrences=WORLD * FIRST, verified_occurrences=N)
    except (ValueError, OSError, KeyError, TypeError) as error:
        summary["failure"] = runtime.failure(error)
    result = args.output / "result.json"
    runtime.write(result, summary)
    print(lineage.encode(dict(request=args.request, passed=summary["passed"],
                              result_SHA256=lineage.digest(result.read_bytes()))).decode(), end="")
    return 0 if summary["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
