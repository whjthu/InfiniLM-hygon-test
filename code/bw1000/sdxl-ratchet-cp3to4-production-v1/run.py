"""Derive and run a one-update diagnostic through the exact common SDXL backend."""

import argparse
import ast
from hashlib import sha256
import importlib
import json
import os
from pathlib import Path
import re
import stat
import sys

from sdxl_cc0_witness import exclusive, require


TRAINER = Path("examples/text_to_image/train_text_to_image_lora_sdxl.py")
BACKEND = Path("gencuda/backends/sdxl_training.py")
TRAINER_SHA = "b3e85543eaeeb42edd67dca0ffbc54391e4d8fa33b44aa1522e24b31ffc6c7bd"
BACKEND_SHA = "1965014be6e0040ffb6ba033f491569c5530a8a8d665012b46247a5ff43ed5e7"
WEIGHTS = {
    "unet/diffusion_pytorch_model.safetensors": (10270077736, "357650fbfb3c7b4d94c1f5fd7664da819ad1ff5a839430484b4ec422d03f710a"),
    "vae/diffusion_pytorch_model.safetensors": (334643268, "1598f3d24932bcfe6634e8b618ea1e30ab1d57f5aad13a6d2de446d2199f2341"),
    "text_encoder/model.safetensors": (492265168, "5c3d6454dd2d23414b56aa1b5858a72487a656937847b6fea8d0606d7a42cdbc"),
    "text_encoder_2/model.safetensors": (2778702264, "3a6032f63d37ae02bbc74ccd6a27440578cd71701f96532229d0154f55a8d3ff"),
}
CONFIG_HASHES = {
    "unet/config.json": "30ebc70750223e59006f7f2b4e1e6c102570aa19a9c4ae3e1fbe7591332dbae6",
    "vae/config.json": "0b331c8ac22ded5f9997a144a575c1d113d6169aff262c353f39015bd24a6264",
    "text_encoder/config.json": "39b8b2e4b1949e36969caa425b6c81c68bace99198dd9078ce05d16ad401fe7f",
    "text_encoder_2/config.json": "a892d1c3a69a7e9247a24de2bc1d5891e3109a54696e53be20093af671072c34",
    "tokenizer/merges.txt": "9fd691f7c8039210e0fced15865466c65820d09b63988b0174bfe25de299051a",
    "tokenizer/vocab.json": "e089ad92ba36837a0d31433e555c8f45fe601ab5c221d4f607ded32d9f7a4349",
    "tokenizer/special_tokens_map.json": "c4864a9376a8401918425bed71fc14fc0e81f9b59ec45c1cf96cccb2df508eac",
    "tokenizer/tokenizer_config.json": "19d7b034cb0cc3ce9766c2231373ab8aa8991fc72e2c8f76558bfaae3de0d563",
    "tokenizer_2/merges.txt": "9fd691f7c8039210e0fced15865466c65820d09b63988b0174bfe25de299051a",
    "tokenizer_2/vocab.json": "e089ad92ba36837a0d31433e555c8f45fe601ab5c221d4f607ded32d9f7a4349",
    "tokenizer_2/special_tokens_map.json": "f118ab3a983206e4f32583448de6bd6aae4ee21869135cef1f5848a753cdaab6",
    "tokenizer_2/tokenizer_config.json": "c9d23941f76a41cbd50eda9290f57be7828f0a7a677939e9ef181f7e12bd1bdf",
}
REQUIRED = set(WEIGHTS) | set(CONFIG_HASHES) | {"model_index.json", "scheduler/scheduler_config.json"}
CONFIG = dict(max_train_steps=25, checkpointing_steps=1, checkpoints_total_limit=3, warmup_steps=0,
              resolution=256, train_batch_size=1, learning_rate=1e-4, lora_rank=4, seed=20260911,
              gradient_checkpointing=False, dataloader_num_workers=2)


def read_pinned(path, expected, size=None, keep=False):
    require(path.is_absolute() and path.resolve(strict=True) == path, "NONCANONICAL_INPUT")
    original = path.lstat()
    identity = ("st_dev", "st_ino", "st_size")
    fields = identity + ("st_mtime_ns", "st_ctime_ns")
    def same(left, right, keys):
        return all(getattr(left, key) == getattr(right, key) for key in keys)

    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_BINARY", 0) |
                         (os.O_NOFOLLOW if sys.platform == "linux" else 0))
    with os.fdopen(descriptor, "rb") as stream:
        before = os.fstat(stream.fileno())
        require(stat.S_ISREG(before.st_mode) and (size is None or before.st_size == size)
                and (not keep or before.st_size <= 4 << 20)
                and same(original, before, fields if sys.platform == "linux" else identity),
                "INVALID_PINNED_INPUT_SIZE_OR_OPEN_IDENTITY")
        digest = sha256()
        raw = bytearray()
        for block in iter(lambda: stream.read(4 << 20), b""):
            digest.update(block)
            if keep:
                raw.extend(block)
        require(digest.hexdigest() == expected and same(before, os.fstat(stream.fileno()), fields)
                and same(original, path.lstat(), fields), "PIN_OR_IDENTITY_CHANGED")
    return bytes(raw)


def replace_once(source, original, replacement):
    require(source.count(original) == 1, "NATIVE_SOURCE_ANCHOR_NOT_UNIQUE")
    return source.replace(original, replacement, 1)


from transforms import trainer_delta, backend_delta


def assets(root, manifest, manifest_sha):
    records = json.loads(read_pinned(manifest, manifest_sha, keep=True))
    require(type(records) is dict and set(records) == REQUIRED, "EXACT_OFFICIAL_PIPELINE_CLOSURE")
    for relative, pin in sorted(records.items()):
        require(type(pin) is dict and set(pin) == {"bytes", "SHA256"}
                and type(pin["bytes"]) is int and pin["bytes"] > 0
                and re.fullmatch(r"[0-9a-f]{64}", pin["SHA256"]), "INVALID_ASSET_PIN")
        require(relative not in WEIGHTS or WEIGHTS[relative] == (pin["bytes"], pin["SHA256"]), "OFFICIAL_WEIGHT_PIN")
        require(relative not in CONFIG_HASHES or CONFIG_HASHES[relative] == pin["SHA256"], "OFFICIAL_CONFIG_PIN")
    actual = {str(path.relative_to(root).as_posix()) for path in root.rglob("*") if not path.is_dir() or path.is_symlink()}
    require(root.resolve(strict=True) == root and actual == REQUIRED, "EXACT_MOUNTED_PIPELINE_CLOSURE")
    for relative, pin in sorted(records.items()):
        require(os.statvfs(root / relative).f_flag & os.ST_RDONLY, "OFFICIAL_SOURCE_MUST_BE_READ_ONLY")
        read_pinned(root / relative, pin["SHA256"], pin["bytes"])


from ratchet_input import dataset
from resume_contract import bind, seal
from cp4_contract import REQUEST


def launch(args):
    require(sys.platform == "linux" and re.fullmatch(r"[0-9a-f]{32}", args.request)
            and args.request == REQUEST == os.environ.get("SDXL_SINGLE_DCU_OWNER_REQUEST")
            and re.fullmatch(r"\d+\.\d+", os.environ.get("SLURM_JOB_ID", "") + "." +
                             os.environ.get("SLURM_STEP_ID", ""))
            and re.fullmatch(r"\d+", os.environ.get("SLURM_STEP_GPUS", "")), "NO_SINGLE_DCU_OWNER_ADMISSION")
    require(Path("/tmp/.sdxl-owner-request").read_text().strip() == args.request
            and Path("/tmp").stat().st_uid == os.geteuid() and stat.S_IMODE(Path("/tmp").stat().st_mode) == 0o700,
            "EXACT_PRIVATE_TMP_BIND_REQUIRED")
    home = Path("/tmp/sdxl-home")
    home.mkdir(mode=0o700)
    db = home / ".config/miopen/user-db"
    cache = home / ".cache/miopen"
    for directory in (db, cache):
        directory.mkdir(mode=0o700, parents=True)
    os.environ.update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      PYTHONDONTWRITEBYTECODE="1", TOKENIZERS_PARALLELISM="false",
                      HOME=str(home), XDG_CONFIG_HOME=str(home / ".config"), TMPDIR="/tmp", TMP="/tmp", TEMP="/tmp",
                      MIOPEN_USER_DB_PATH=str(db), MIOPEN_CUSTOM_CACHE_DIR=str(cache))
    require(args.work.is_absolute() and args.work.parent.resolve(strict=True) == args.work.parent,
            "EXACT_PRIVATE_OUTPUT_PARENT")
    args.work.mkdir(mode=0o700)
    exclusive(args.work / "intent.json", dict(request=args.request, planned_updates=1, nominal_steps=25))
    phase = "SOURCE"
    try:
        original = read_pinned(args.original_trainer, TRAINER_SHA, 64125, keep=True)
        backend_raw = read_pinned(args.framework / BACKEND, BACKEND_SHA, keep=True)
        candidate = trainer_delta(original)
        backend_source = backend_delta(backend_raw)
        phase = "ASSETS"
        assets(args.pipeline, args.pipeline_manifest, args.pipeline_manifest_sha)
        phase = "DATA"
        cp3 = bind()
        dataset(args.input, args.work / "input")
        overlay = args.work / "trainer" / TRAINER
        overlay.parent.mkdir(parents=True)
        overlay.write_bytes(candidate)
        overlay.with_name("sdxl_cc0_witness.py").write_bytes(Path(__file__).with_name("sdxl_cc0_witness.py").read_bytes())
        overlay.with_name("ratchet_input.py").write_bytes(Path(__file__).with_name("ratchet_input.py").read_bytes())
        overlay.with_name("cp4_contract.py").write_bytes(Path(__file__).with_name("cp4_contract.py").read_bytes())
        sys.path.insert(0, str(args.framework))
        backend = importlib.import_module("gencuda.backends.sdxl_training")
        require(Path(backend.__file__) == args.framework / BACKEND, "ACTIVE_COMMON_MODULE_PATH")
        namespace = dict(vars(backend))
        exec(compile(backend_source, "<reviewed-original-common-backend-delta>", "exec"), namespace)
        phase = "NATIVE_TRAINING"
        out = args.work / "native"
        result = namespace["run_sdxl_training"](args.pipeline, dict(CONFIG, train_data_dir=str(args.work / "input"), resume_from_checkpoint=str(cp3)),
                                               out, args.work / "trainer")
        phase = "NATIVE_SEAL"
        continuation = seal(out, result["metrics"], namespace["_adapter_tensor_identity"])
        exclusive(args.work / "result.json",
                  dict(continuation, request=args.request, state="NATIVE_RATCHET_CP4_PASS"))
    except Exception as error:
        complete = [step for step in (4,) if (args.work / "native" / f"adamw-{step}.json").is_file()]
        exclusive(args.work / "result.json", dict(request=args.request, state="FAILED",
                  planned_updates=1, witnessed_optimizer_updates=len(complete), phase=phase,
                  error_type=type(error).__name__, error_SHA256=sha256(str(error).encode()).hexdigest(),
                  formal_domain_credit=0))
        return 2
    return 0


def file_sha(path):
    require(path.is_file() and not path.is_symlink(), "EXPECTED_REGULAR_OUTPUT")
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    render = sub.add_parser("verify-source")
    for name in ("trainer", "backend"):
        render.add_argument("--" + name, required=True, type=Path)
    prepare = sub.add_parser("prepare-input")
    prepare.add_argument("--input", required=True, type=Path)
    prepare.add_argument("--output", required=True, type=Path)
    verify = sub.add_parser("verify-assets")
    for name in ("pipeline", "pipeline-manifest"):
        verify.add_argument("--" + name, required=True, type=Path)
    verify.add_argument("--pipeline-manifest-sha", required=True)
    run = sub.add_parser("run")
    for name in ("original-trainer", "framework", "pipeline", "pipeline-manifest", "input", "work"):
        run.add_argument("--" + name, required=True, type=Path)
    run.add_argument("--pipeline-manifest-sha", required=True)
    run.add_argument("--request", required=True)
    args = parser.parse_args()
    if args.command == "verify-source":
        trainer = trainer_delta(args.trainer.read_bytes())
        backend = backend_delta(args.backend.read_bytes())
        print(json.dumps(dict(trainer_delta_SHA256=sha256(trainer).hexdigest(),
                             backend_delta_SHA256=sha256(backend.encode()).hexdigest(), actual_updates=0)))
        return 0
    if args.command == "prepare-input":
        dataset(args.input, args.output)
        return 0
    if args.command == "verify-assets":
        assets(args.pipeline, args.pipeline_manifest, args.pipeline_manifest_sha)
        print(json.dumps(dict(exact_readonly_pipeline_files=len(REQUIRED), actual_optimizer_updates=0)))
        return 0
    return launch(args)


if __name__ == "__main__":
    raise SystemExit(main())
