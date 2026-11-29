"""Bind the independently verified 5780 native checkpoint to generation."""

import json
from pathlib import Path

from plan import digest, need, read, wire


NEW_TRAIN_REQUEST = "ca9dab66b1504d869c9facdce00e8495"
TRAIN_PROOF = "c673a90e8b7c6c802744f5ec8bbb922d5cfafaf2b572300afa5eb066d740c84f"
ADAPTER_SHA = "a00dcd445824d5f7aab2b514489329ce43a8be76e4c442565052cf0d0e35b520"
CHECKPOINT_SHA = "16adb10a5df4e2b78d49c537a8ea9edd0005c610c8dd37f89cb6c5fcf9996549"
TREE_SHA = "4a8e4fd0f3e98ff0dd788b9a90b4bfe382d335d58979dde5fd372b0392966653"
ORDER_SHA = "08d5fae1ff78c295d27e2b74ebae779e2c103d97e7f778978ba0cae963f3f430"
ADAPTER_BYTES = 11778368
MANIFEST_BYTES = 463027
CHECKPOINT_ROOT = Path("/seven-cp25")
MEMBER = "pytorch_lora_weights.safetensors"
MANIFEST = "genmlu-checkpoint.json"


def verify(training, manifest):
    evidence = training["independent_readback"]
    native = training["native_result"]
    gpu = training["slurm"]["rows"][1]
    need(gpu[:4] == ["1103606.5780", "sdxl-seven-full25-ca9dab66b150", "COMPLETED", "0:0"]
         and training["owner_passed"] and evidence["clean_post"] and native["request"] == NEW_TRAIN_REQUEST
         and (native["continuous_updates"], native["resumed_updates"], native["input_rows"]) == (25, 5, 7)
         and native["final_full_state_exact"] and native["restored_full_state_exact"]
         and native["input_tree_SHA256"] == TREE_SHA, "EXACT_SEVEN_ROW_ORIGINAL_TERMINAL")
    last = evidence["checkpoint_artifacts"]["continuous/checkpoint-25"]
    need(last[MANIFEST] == {"bytes": MANIFEST_BYTES, "SHA256": CHECKPOINT_SHA}
         and last[MEMBER] == evidence["checkpoint_artifacts"]["resume/checkpoint-25"][MEMBER]
         == {"bytes": ADAPTER_BYTES, "SHA256": ADAPTER_SHA}, "EXACT_ORIGINAL_CP25_ARTIFACT_BINDING")
    remainder = {key: value for key, value in manifest.items() if key != "integrity_sha256"}
    data = manifest["contract"]["data"]
    records = data["records"]
    need(manifest["schema"] == "sdxl-native-lora-full-step-hip-v1" and (manifest["step"], manifest["next_step"]) == (25, 26)
         and manifest["boundary"] == "after-complete-optimizer-scheduler-update"
         and manifest["state_sha256"] == native["continuous_final_state_SHA256"]
         and manifest["integrity_sha256"] == digest(wire(remainder).rstrip(b"\n"))
         and manifest["contract"]["hip"] is True and manifest["contract"]["plan"]["max_train_steps"] == 25
         and [row["id"] for row in records] == list(range(7)) and data["tree_sha256"] == TREE_SHA
         and data["ordered_sha256"] == ORDER_SHA == digest(wire(records).rstrip(b"\n"))
         and manifest["files"][MEMBER] == {"bytes": ADAPTER_BYTES, "sha256": ADAPTER_SHA},
         "EXACT_SEVEN_ROW_CP25_NATIVE_MANIFEST")


def checkpoint(args):
    need(args.adapter == CHECKPOINT_ROOT / MEMBER and args.checkpoint_manifest == CHECKPOINT_ROOT / MANIFEST
         and args.adapter_sha == ADAPTER_SHA and args.checkpoint_manifest_sha == CHECKPOINT_SHA,
         "EXACT_CONTINUOUS_CP25_AUTHORITY")
    proof = json.loads(read(args.training_proof, 64 << 10, TRAIN_PROOF))
    raw = read(args.checkpoint_manifest, MANIFEST_BYTES, CHECKPOINT_SHA)
    need(len(raw) == MANIFEST_BYTES, "EXACT_CP25_MANIFEST_EXTENT")
    verify(proof, json.loads(raw))
    adapter = read(args.adapter, ADAPTER_BYTES, ADAPTER_SHA)
    need(len(adapter) == ADAPTER_BYTES, "EXACT_CP25_ADAPTER_EXTENT")
    return adapter
