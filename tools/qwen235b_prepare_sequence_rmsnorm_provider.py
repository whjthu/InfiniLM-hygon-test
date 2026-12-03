"""Install the local Megatron RMSNorm sequence-parallel fix without changing the original provider."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import shutil


NORM = Path("megatron/core/transformer/torch_norm.py")
NORM_SHA256 = "98259df6a9f8ad565160731e322c7b7b4f9b222fac2e459cd3610c0cbdad34dc"
INSTALL_SHA256 = "7e31f937d157e6c31bc1d6aaa2dfda3ee9d661715e5a1db9cd210d3a89376202"
HELPER = Path("megatron/core/datasets/helpers_cpp.cpython-310-x86_64-linux-gnu.so")
GRAD = Path("megatron/core/distributed/finalize_model_grads.py")
GRAD_SHA256 = "4b9cfce7c55487a606d3c5192b8da8044a6383bcc670e0ded18846b6d3221c1b"


OLD_CHECK = '        assert not config.sequence_parallel, f"sequence parallel not supported by torch LayerNorm"'
NEW_CHECK = '''        rmsnorm_sp = config.sequence_parallel and config.normalization == "RMSNorm" and config.transformer_impl == "local"
        assert (not config.sequence_parallel or rmsnorm_sp), "sequence parallel requires local Torch RMSNorm here"'''
OLD_RETURN = "        return norm_cls(normalized_shape=hidden_size, eps=eps)"
NEW_RETURN = '''        if rmsnorm_sp:
            norm = norm_cls(normalized_shape=hidden_size, eps=eps, dtype=config.params_dtype)
            # RMSNorm reduces only the hidden dimension, which remains local to each token.
            # Finish the replicated weight gradient via Megatron's existing TP sum.
            norm.weight.sequence_parallel = True
            return norm
        return norm_cls(normalized_shape=hidden_size, eps=eps)'''


def pin(path, expected):
    value = path.read_bytes()
    if sha256(value).hexdigest() != expected:
        raise ValueError(f"Frozen upstream bytes changed: {path.name}")
    return value


def install(original, destination):
    original = original.resolve(strict=True)
    if destination.resolve().is_relative_to(original) or destination.exists():
        raise ValueError("Use a fresh separate provider namespace on shared storage")
    manifest = json.loads(pin(original / "provider-install-receipt.json", INSTALL_SHA256))
    norma = pin(original / NORM, NORM_SHA256).decode("utf-8")
    pin(original / GRAD, GRAD_SHA256)
    pin(original / HELPER, manifest["artifact_sha256"])
    if norma.count(OLD_CHECK) != 1 or norma.count(OLD_RETURN) != 1:
        raise ValueError("The original TorchNorm source structure changed")
    patched_bytes = norma.replace(OLD_CHECK, NEW_CHECK).replace(OLD_RETURN, NEW_RETURN).encode()
    compile(patched_bytes, str(NORM), "exec")

    destination.mkdir(mode=0o700)
    pins = dict(manifest["source_tree"])
    pins[HELPER.as_posix()] = manifest["artifact_sha256"]
    for filename, sha in sorted(pins.items()):
        source = (original / filename).resolve(strict=True)
        if not source.is_relative_to(original):
            raise ValueError("Unexpected source escape from the immutable provider")
        target = destination / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        pin(source, sha)
        if Path(filename) == NORM:
            target.write_bytes(patched_bytes)
            pins[filename] = sha256(patched_bytes).hexdigest()
        else:
            # Preserve helper and Makefile input mtimes so training's original make does not rebuild.
            shutil.copy2(source, target)
        pin(target, pins[filename])

    report = {"original_install_sha256": INSTALL_SHA256, "source_tree": pins, "changed_source_files": [NORM.as_posix()],
              "original_norm_sha256": NORM_SHA256, "patched_norm_sha256": pins[NORM.as_posix()],
              "native_tp_gradient_finalizer_sha256": GRAD_SHA256,
              "unchanged_dataset_helper_sha256": manifest["artifact_sha256"]}
    with (destination / "rmsnorm-provider-install-receipt.json").open("x", encoding="utf-8") as f:
        json.dump(report, f, sort_keys=True)
    print(json.dumps({key: val for key, val in report.items() if key != "source_tree"}, sort_keys=True))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--original", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    install(args.original, args.output)
