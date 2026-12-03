"""Prebuild the pinned Megatron dataset extension and qualify its read-only training mount."""

from argparse import ArgumentParser
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path
import re
import shutil
import subprocess
import sysconfig
import typing


RECEIPT_SHA256 = "ea5ef1794b2159612bd02e17328789d222fb1e47acfed8d1a55429ea96a1f427"
SOURCE_PINS = {
    "Makefile": "0555c53484b55bf1a7e40aa4d2e09329f6767512282d428e2c868c677ed50350",
    "utils.py": "b0b7f4461623dbcd076e41ccf2de6d0214c4e9433c363c03daec6a5a060613c2",
}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def source_tree(path):
    rows = {}
    for item in sorted(path.rglob("*")):
        rel = item.relative_to(path)
        if "__pycache__" in rel.parts or item.suffix in (".pyc", ".so"):
            continue
        if item.is_symlink():
            raise ValueError(f"Unexpected symbolic link in the pinned dataset source: {rel}")
        if item.is_file():
            rows[rel.as_posix()] = digest(item)
    if not SOURCE_PINS.items() <= rows.items() or "helpers.cpp" not in rows:
        raise ValueError("The helper source has changed")
    return rows


def mount_mode(path):
    # A bind mount's mountpoint mode can differ from the backing NFS superblock.
    matches = []
    for line in Path("/proc/self/mountinfo").read_text().splitlines():
        fields = line.split(" - ", 1)[0].split()
        mount = Path(re.sub(r"\\([0-7]{3})", lambda m: chr(int(m[1], 8)), fields[4]))
        if path.is_relative_to(mount):
            matches.append((len(mount.parts), mount, fields[5].split(",")[0]))
    if not matches:
        raise ValueError("Cannot identify the actual container mount point")
    _, mount, mode = sorted(matches, key=lambda row: row[0])[-1]
    return {"mount": str(mount), "mode": mode}


def install_provider(original, clone, build_receipt):
    """Create a full runtime provider without relying on overlapping Apptainer bind paths."""
    original = original.resolve(strict=True)
    if clone.resolve().is_relative_to(original) or digest(original / "source-receipt.json") != RECEIPT_SHA256:
        raise ValueError("Expected a distinct shared clone of the pinned upstream source")
    build_receipt = build_receipt.resolve(strict=True)
    build = json.loads(build_receipt.read_bytes())
    compiled = build_receipt.parent / "datasets" / build["artifact_name"]
    if (compiled.name != "helpers_cpp.cpython-310-x86_64-linux-gnu.so"
            or digest(compiled) != build["artifact_sha256"] or compiled.stat().st_size != build["artifact_bytes"]):
        raise ValueError("The cached DTK-built helper does not match its build receipt")
    paths = {original / "source-receipt.json", *original.glob("*.py")}
    for path in (original / "megatron").rglob("*"):
        if "__pycache__" in path.parts or path.suffix in (".pyc", ".so"):
            continue
        if path.is_symlink():
            raise ValueError(f"Symbolic link in the original runtime closure: {path.name}")
        if path.is_file():
            paths.add(path)
    if not {original / name for name in ("gpt_builders.py", "model_provider.py")} <= paths:
        raise ValueError("Original runtime builder entry files are missing")
    total_bytes = sum(path.stat().st_size for path in paths)
    if len(paths) > 3000 or total_bytes > 80 * 1024**2:
        raise ValueError("The selected provider source tree exceeds the bounded installation scope")
    clone.mkdir(exist_ok=False, mode=0o700)
    pins = {}
    for path in sorted(paths):
        rel = path.relative_to(original)
        target = clone / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        data = path.read_bytes()
        with target.open("xb") as stream:
            stream.write(data)
        pins[rel.as_posix()] = sha256(data).hexdigest()
        if digest(target) != pins[rel.as_posix()]:
            raise ValueError(f"Cloned provider source differs: {rel}")
    cloned_datasets = clone / "megatron/core/datasets"
    if source_tree(cloned_datasets) != build["source_files"]:
        raise ValueError("The runtime data namespace differs from the actual build inputs")
    with (cloned_datasets / compiled.name).open("xb") as stream:
        stream.write(compiled.read_bytes())
    return {"source_tree": pins, "source_bytes": total_bytes, "source_file_count": len(paths),
            "artifact_bytes": build["artifact_bytes"], "artifact_sha256": build["artifact_sha256"],
            "build_receipt_sha256": digest(build_receipt), "upstream_source_receipt_sha256": RECEIPT_SHA256}


def run(args):
    if args.phase == "install":
        result = install_provider(args.megatron_root, args.overlay, args.receipt)
        with (args.overlay / "provider-install-receipt.json").open("x", encoding="utf-8") as stream:
            json.dump(result, stream, sort_keys=True)
        print(json.dumps({k: v for k, v in result.items() if k != "source_tree"}, sort_keys=True), flush=True)
        return
    source = (args.megatron_root / "megatron/core/datasets").resolve(strict=True)
    if digest(args.megatron_root / "source-receipt.json") != RECEIPT_SHA256:
        raise ValueError("Use the previously pinned official Megatron source release")
    suffix = sysconfig.get_config_var("EXT_SUFFIX")
    if not suffix or "cpython-310" not in suffix:
        raise ValueError("Did not enter the actual DTK Python 3.10 runtime")
    artifact_name = "helpers_cpp" + suffix
    source_mount = mount_mode(source)

    if args.phase == "build":
        if source_mount["mode"] != "ro" or args.overlay.resolve().is_relative_to(args.megatron_root.resolve(strict=True)):
            raise ValueError(f"The official source mount must be read-only and separate from the build overlay: {source_mount}")
        src_files = source_tree(source)
        args.overlay.mkdir(exist_ok=False)
        for rel in src_files:
            target = args.overlay / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source / rel, target)
        if source_tree(args.overlay) != src_files:
            raise ValueError("The isolated overlay does not match the pinned dataset source files")
        build = subprocess.run(["make", "--no-print-directory", "-C", str(args.overlay)],
                               check=True, text=True, capture_output=True, timeout=150)
        artifact = args.overlay / artifact_name
        if artifact.stat().st_size <= 0 or artifact.read_bytes()[:4] != b"\x7fELF":
            raise ValueError("The original make recipe did not produce the expected ELF extension")
        if source_tree(args.overlay) != src_files or source_tree(source) != src_files:
            raise ValueError("A build mutated the pinned dataset source")
        result = {"source_files": src_files, "original_source_mount": source_mount,
                  "artifact_name": artifact_name, "artifact_sha256": digest(artifact),
                  "artifact_bytes": artifact.stat().st_size, "build_stdout_sha256": sha256(build.stdout.encode()).hexdigest(),
                  "build_stderr_sha256": sha256(build.stderr.encode()).hexdigest()}
        with args.receipt.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, sort_keys=True)
    else:
        if source_mount["mode"] != "ro":
            raise ValueError(f"Exercise the pinned active package under a read-only bind: {source_mount}")
        pinned = json.loads(args.receipt.read_bytes())
        if pinned["source_files"] != source_tree(source) or pinned["artifact_name"] != artifact_name:
            raise ValueError("The read-only artifact overlay lost the original package sources")
        artifact = source / artifact_name
        if digest(artifact) != pinned["artifact_sha256"]:
            raise ValueError("The read-only mounted extension differs from the DTK-built artifact")
        subprocess.run(["make", "-q", "-C", str(source)], check=True, timeout=8)
        if not hasattr(typing, "override"):
            from typing_extensions import override
            typing.override = override
        utils = import_module("megatron.core.datasets.utils")
        if Path(utils.__file__).resolve() != source / "utils.py":
            raise ValueError("The actual runtime selected a foreign Megatron dataset provider")
        utils.compile_helpers()
        module = import_module("megatron.core.datasets.helpers_cpp")
        if Path(module.__file__).resolve() != artifact:
            raise ValueError("The runtime loaded a different native dataset extension")
        exported = [name for name in dir(module) if not name.startswith("_") and callable(getattr(module, name))]
        if not exported or digest(artifact) != pinned["artifact_sha256"]:
            raise ValueError("The imported extension exposes no dataset helper functions or changed")
        result = {"original_mcore_path": str(source), "original_source_mount": source_mount,
                  "mounted_read_only": True, "original_compile_helpers_rc": 0,
                  "make_up_to_date": True, "native_import": module.__name__, "exported_functions": exported,
                  "artifact_sha256": pinned["artifact_sha256"], "artifact_bytes": pinned["artifact_bytes"],
                  "build_receipt_sha256": digest(args.receipt)}
    print(json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("build", "install", "qualify"))
    parser.add_argument("--megatron-root", type=Path, required=True)
    parser.add_argument("--overlay", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    run(parser.parse_args())
