"""Render the independent one-DCU device envelope around the original reload."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "training-hunyuanvideo-t09-abo-4560-full-cpu-reload-inventory-v3"
NATIVE = HERE.parent / "training-hunyuanvideo-t09-abo-domain-n14-fd-v3"
PINS = {
    OLD / "worker.py": "1efe9a667093c28d5031a8dd28356f98b4421a61e3813bae16ed3a19d955dc33",
    OLD / "host.py": "be8e9f6ff039f385cdb574ae3981fb0730d3fd3c4a3b7d368172f838a571eb17",
    NATIVE / "runtime_pci.py": "b42fa0870e69aa7ccf572f132939be3f024d58a7304b64d34ab618be502af401",
    NATIVE / "assigned_kfd.py": "270da1e9fbf1da0cb73759afaa582b1f30f355b20ab8535cf06bb97b168d21df",
}


def source(path):
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    if path in PINS and sha256(raw).hexdigest() != PINS[path]:
        raise ValueError("Frozen prior source differs: " + path.name)
    return raw


def change(text, old, new):
    if text.count(old) != 1:
        raise ValueError("Frozen source anchor differs: " + old[:80])
    return text.replace(old, new)


def render():
    worker = source(OLD / "worker.py").decode()
    start = worker.index("def ensure_zero(")
    worker = worker[:start] + worker[worker.index("def run(args):", start):]
    worker = change(worker, "import argparse", """import argparse
from importlib.util import find_spec
from device import check_runtime_pci, device_numbers, fd_receipt, guest_gate
from runtime_pci import runtime_pci
from assigned_kfd import assigned_kfd""")
    worker = change(worker, 'gate["zero_GRES"] is True', 'gate["GRES"] == 1 and gate["zero_GRES"] is False')
    worker = change(worker, '"EXACT_NUMBERED_ZERO_GRES_GATE"', '"EXACT_NUMBERED_SINGLE_DCU_GATE"')
    worker = change(worker, '        ensure_zero()\n        phase="source_and_mount"', '''        boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        guest_gate(gate, os.environ, boot, time.time())
        numbers = device_numbers(gate)
        observations = result["owned_descriptor_counts"] = {}
        observations["before_providers"] = fd_receipt(gate, numbers, initially=True)
        result["actual_GPU"] = 1
        result["allocation_receipt_SHA256"] = args.gate_sha
        phase="source_and_mount"''')
    worker = change(worker, "        from peft import LoraConfig", '''        phase = "allocated_runtime_pci"
        observations["before_hip"] = fd_receipt(gate, numbers, initially=True)
        pci = runtime_pci()
        check_runtime_pci(gate, pci)
        device = assigned_kfd(pci)
        result["assigned_GPU"] = {"pci": pci, "render": gate["render"], "kfd_gpu_id": device["gpu_id"],
                                  "slurm_index": gate["scheduler_index"]}
        observations["after_hip"] = fd_receipt(gate, numbers)
        phase = "pinned_peft_provider"
        spec = find_spec("peft")
        need(spec is not None and spec.origin and not str(spec.origin).startswith("/training-runtime/"),
             "ORIGINAL_IMAGE_PEFT_PROVIDER")
        peft_init = Path(spec.origin)
        for path, extent, sha in (
            (peft_init, 7031, "69de31a0c28be2a6e22d48a0cff469c8e98a67eece5a0bfccc37e52cee004751"),
            (peft_init.parent / "tuners/lora/config.py", 53728,
             "a9f95e1a143b8320cf2e0a3139f29c807d937876591f5fc1ce24fc4fd7833b59"),
        ):
            need(len(read(path, extent, sha)) == extent, "EXACT_4626_PEFT_PROVIDER")
        import peft
        from peft import LoraConfig
        need(Path(peft.__file__) == peft_init and LoraConfig.__module__ == "peft.tuners.lora.config"
             and Path(sys.modules[LoraConfig.__module__].__file__) == peft_init.parent / "tuners/lora/config.py",
             "ACTUAL_LORA_CONFIG_PROVIDER")
        observations["after_peft"] = fd_receipt(gate, numbers)
        need(any(o["kfd"] > 0 for o in observations.values()), "OWN_KFD_DESCRIPTOR_NOT_OBSERVED")''')
    worker = change(worker, '        ensure_zero()\n        need(not torch.cuda.is_initialized(),', '''        observations["after_original_reload"] = fd_receipt(gate, numbers)
        need(not torch.cuda.is_initialized(),''')
    worker = change(worker, '"CPU_RELOAD_NO_DEVICE_INITIALIZATION"', '"NO_TORCH_TENSOR_DEVICE_INITIALIZATION"')
    worker = change(worker, 'phase="COMPLETE_CPU_RELOAD"', 'phase="COMPLETE_SINGLE_DCU_BOUND_CPU_RELOAD"')
    worker = change(worker, "actual_GPU=0),sort_keys=True)", 'actual_GPU=result["actual_GPU"]),sort_keys=True)')
    payload = {
        "worker.py": worker.encode(),
        "original_host.py": source(OLD / "host.py"),
        "runtime_pci.py": source(NATIVE / "runtime_pci.py"),
        "assigned_kfd.py": source(NATIVE / "assigned_kfd.py"),
        **{name: source(HERE / name) for name in ("device.py", "compute.py")},
    }
    for name, raw in payload.items():
        compile(raw, name, "exec")
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = render()
    args.output.mkdir(mode=0o700)
    members = {name: {"SHA256": sha256(raw).hexdigest(), "bytes": len(raw)}
               for name, raw in payload.items()}
    manifest = (json.dumps({"files": members}, sort_keys=True) + "\n").encode()
    for name, raw in {**payload, "SOURCE.json": manifest}.items():
        with (args.output / name).open("xb") as file:
            file.write(raw)
    print(sha256(manifest).hexdigest())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
