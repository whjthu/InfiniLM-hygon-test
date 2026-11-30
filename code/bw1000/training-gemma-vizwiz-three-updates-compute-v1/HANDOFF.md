# Gemma VizWiz three-update compute entry

This package binds the original native Swift fresh SFT launch to the already staged 800-row VizWiz train-only view and the five frozen observer sources. The scheduler stays nominal 25, with BF16, 8 ranks, training batch 1, accumulation 4, AdamW, warmup ratio .03, data seed 42 and four native workers. The callback records and stops after three updates without a checkpoint claim. The companion reducer checks all eight native witnesses and all 96 forwards.

## Install and verify

Place the six sources named by SOURCE_FILES.json and the manifest in a private installed source directory. Mount that source directory read-only into the original DTK image. Set umask 077, source /opt/dtk/env.sh and use PYTHONPATH=/minicpm-transformers:/swift-runtime/site:/vizwiz-framework, PYTHONNOUSERSITE=1 and PYTHONDONTWRITEBYTECODE=1.

Mount an isolated copy or projection of the original .851 framework read-only at /vizwiz-framework. Bind each of the five staged files separately at /vizwiz-framework/vlm/runtime/<name>. The worker checks each file against its staged source manifest and every original unaffected framework member against the .851 manifest. The original entry and fresh model initialization are unchanged.

The target root prefix R is /public/home/aclsylqidf/hygon-inference-refactor-20261014. Mount these at unchanged absolute paths, read-only:

- R/results/training-gemma-usgs72-fresh-initial-domain25-v1/{stage-complete.json,fresh-framework-files.json,structural-binding.json,runtime-binding.json}
- R/results/training-gemma-original-model-v1/gemma-3-4b-it
- R/results/vizwiz-three-updates-input-binding-v1-6072-6073
- R/incoming/gemma-vizwiz-train-only-800-v1/train800-swift.jsonl
- R/results/vizwiz-arrow-v4-9840521c1d0a44b383805aa1993f175f/worker-9840521c1d0a44b383805aa1993f175f/vizwiz-native-arrow.private.json
- R/results/gemma-vizwiz-native-index-88dfd6cec85b4fb391d031d260966208-result/native-index.json
- R/results/{training-gemma-vizwiz-five-native-input-audit-v1,training-gemma-vizwiz-reviewed-train-native-v1}/data (only data-binding-private.json and images are read)

Use the original mounted Swift and Transformers providers at /swift-runtime and /minicpm-transformers and the previously verified canonical HOST Hyhal bound read-only to /opt/hyhal. A masked zero-GRES step can run:

```sh
CUDA_VISIBLE_DEVICES=-1 HIP_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1 \
python3 -B -u /path/to/installed/worker.py verify-source --manifest-sha <source_manifest_sha>
```

This checks mounted bytes, provider resolution without imports, the original model's historical full hash provenance plus current same-view FD identity, and the exact native argv delta. No model is loaded.

## Run interface for the scoped HOST owner

The owner creates an exclusive owned 0700 R/results/training-gemma-vizwiz-native-three-<32 hex request> (read-write) and gives it a read-only authority/ submount. It owns the actual 8-DCU/64-CPU/224000-MiB numbered step on parent 1103606/f13r1n12, ordering, single attempt, child registry, timeout/reaping/accounting, private scratch retirement and independent zero-GRES post. The owner obtains a fresh same-node zero-GRES physical pre with no KFD or full-FD holders and the approved master port free. Port range 20000–60999, excluding the original 29932. No automatic holder release is provided by this worker.

Authority fields consumed: request, parent, node, root, root_GO=true, ordinary_excluded=true, input_binding_SHA256, source_manifest_SHA256, pre_SHA256, holder_release_SHA256, port, epoch, native_deadline, deadline, boot_id, pci. Total cap 2400s, native deadline leaves at least 120s. The older keeper pre schema is consumed unchanged: request_id, phase=pre, step, node, boot_id, pci (sorted eight), monotonic_ns, kfd_holder_count=0, full_fd_inventory_performed=true, master_port, master_port_available=true. Pre freshness is measured on the same node and limited to 45s at native exec. The owner independently validates the pre/final Slurm handles, resources and ordinary exclusion.

```sh
python3 -B -u /path/to/installed/worker.py run --manifest-sha <source_manifest_sha> \
  --authority <run_root>/authority/authority.json --authority-sha <grant_sha> \
  --pre <run_root>/authority/pre.json --pre-sha <pre_sha>
```

The compute entry must run initially unranked. On the assigned numbered cgroup it checks physical PCI and HIP against pre, reuses the original `swift_entry.py sft` and creates /tmp/vw3-<request[:12]> with a request/step marker, isolated HF/ModelScope caches and a writable private HOME. Request-local persistent receipt is native/entry.json and config is native/witness-config.json. stdout/stderr and exit must be retained by the owner even if the worker stops before entry.json. The reducer takes --bundle <target staged vlm-runtime> --config <run_root>/native/witness-config.json --config-sha <from entry.json> --request <request> --witness <run_root>/native/train/continuous-witness --output <new result path>. Its success is only native evidence. Require independent accounting and zero-GRES post, including failure paths. The project host must also prove node-local writable /tmp and the selected scratch path unused before admitting the scope.
