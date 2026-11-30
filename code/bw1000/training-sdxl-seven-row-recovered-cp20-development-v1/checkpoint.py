"""Bind only the restored .6046 native CP20 LoRA to SDXL generation."""
import json
from pathlib import Path

from plan import digest, need, read, wire

NEW_TRAIN_REQUEST = "fe5eae971b634db09649d41456a0fa72"
TRAIN_PROOF = "006e2d1df5e9033f10e3085f2e7e3f017444221a454e45566ac9518cfb6c2586"
ADAPTER_SHA = "37117a8a5767a638ab8c85101401f656228944a9132d376cafd989f710b16471"
CHECKPOINT_SHA = "892b1e3243408a6d61cdeba471c7747b58ebc1ba0f528b999df8e9717951fdff"
STATE_SHA = "637f48f0ca8be3921805a16f4ee4af9983c516809c6362d53124b9c233f77b5a"
COMPARE_SHA = "ccfbeb7bf4fb0d4a037ca06f4203faecfc96778385c96cc3c79358e6604273cc"
TREE_SHA = "4a8e4fd0f3e98ff0dd788b9a90b4bfe382d335d58979dde5fd372b0392966653"
ORDER_SHA = "08d5fae1ff78c295d27e2b74ebae779e2c103d97e7f778978ba0cae963f3f430"
ADAPTER_BYTES = 11778368
MANIFEST_BYTES = 463027
CHECKPOINT_ROOT = Path("/seven-cp20")
COMPARATOR = Path("/cp20-independent.json")
MEMBER = "pytorch_lora_weights.safetensors"
MANIFEST = "genmlu-checkpoint.json"


def independent_compare(path):
    value = json.loads(read(path, 64 << 10, COMPARE_SHA))
    need(value["passed"] is value["restored_full_state_exact"] is True and not value["differing_updates"] and
         (value["source_checkpoint_step"], value["final_step"], value["actual_updates"], value["compared_updates"]) ==
         (10, 20, 10, 10) and value["original_full_state_SHA256"] == value["resumed_full_state_SHA256"] == STATE_SHA and
         value["checkpoint_wire_bytes_equal"][MEMBER] is True and
         value["resumed_checkpoint"][MANIFEST] == dict(bytes=MANIFEST_BYTES, SHA256=CHECKPOINT_SHA) and
         value["resumed_checkpoint"][MEMBER] == dict(bytes=ADAPTER_BYTES, SHA256=ADAPTER_SHA),
         "EXACT_INDEPENDENT_6051_CP20_RESTORE_AND_ADAPTER")
    return value


def verify(training, manifest):
    evidence = training["independent_comparison"]
    rows = training["actual_accounting"]
    need(training["request"] == NEW_TRAIN_REQUEST and training["original_continuous_step"] == "1103606.5780" and
         rows["training"] == ["1103606.6046", "COMPLETED", "0:0", 119]
         and rows["post"][:3] == ["1103606.6049", "COMPLETED", "0:0"]
         and rows["independent_comparator"] == ["1103606.6051", "COMPLETED", "0:0", 12]
         and training["clean_post"] is evidence["passed"] is evidence["same_restored_CP10_state"] is True
         and training["independent_comparison_SHA256"] == COMPARE_SHA
         and evidence["both_CP20_full_state_SHA256"] == STATE_SHA and evidence["differing_update_count"] == 0
         and MEMBER in evidence["wire_SHA256_equal_members"], "EXACT_6046_AND_6051_NATIVE_TERMINAL")
    remainder = {key: value for key, value in manifest.items() if key != "integrity_sha256"}
    data = manifest["contract"]["data"]
    records = data["records"]
    need(manifest["schema"] == "sdxl-native-lora-full-step-hip-v1" and (manifest["step"], manifest["next_step"]) == (20, 21)
         and manifest["boundary"] == "after-complete-optimizer-scheduler-update" and manifest["state_sha256"] == STATE_SHA
         and manifest["integrity_sha256"] == digest(wire(remainder).rstrip(b"\n"))
         and manifest["contract"]["hip"] is True and manifest["contract"]["plan"]["max_train_steps"] == 25
         and [row["id"] for row in records] == list(range(7)) and data["tree_sha256"] == TREE_SHA
         and data["ordered_sha256"] == ORDER_SHA == digest(wire(records).rstrip(b"\n"))
         and manifest["files"][MEMBER] == {"bytes": ADAPTER_BYTES, "sha256": ADAPTER_SHA},
         "EXACT_RECOVERED_CP20_NATIVE_MANIFEST")


def checkpoint(args):
    need(args.adapter == CHECKPOINT_ROOT / MEMBER and args.checkpoint_manifest == CHECKPOINT_ROOT / MANIFEST
         and args.adapter_sha == ADAPTER_SHA and args.checkpoint_manifest_sha == CHECKPOINT_SHA,
         "EXACT_RECOVERED_6046_CP20_AUTHORITY")
    training = json.loads(read(args.training_proof, 64 << 10, TRAIN_PROOF))
    independent_compare(COMPARATOR)
    raw = read(args.checkpoint_manifest, MANIFEST_BYTES, CHECKPOINT_SHA)
    need(len(raw) == MANIFEST_BYTES, "EXACT_RECOVERED_CP20_MANIFEST_EXTENT")
    verify(training, json.loads(raw))
    adapter = read(args.adapter, ADAPTER_BYTES, ADAPTER_SHA)
    need(len(adapter) == ADAPTER_BYTES, "EXACT_RECOVERED_CP20_ADAPTER_EXTENT")
    return adapter
