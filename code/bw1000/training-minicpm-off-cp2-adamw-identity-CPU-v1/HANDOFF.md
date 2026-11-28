# MiniCPM original CP2 AdamW identity diagnostic

The immutable .5517 v5 failure reached the optimizer identity assertion on all eight ranks. Its three predicates were real optimizer type, exactly one parameter group, and exact object order against the recipe validator's lexicographically sorted names. The original failed operand was not measured. This scope does not change that assertion or run the training launcher.

The worker first opens the exact original .4486 receipt and CP2 manifest. It reads the pinned optimizer state from one stable descriptor with weights_only and CPU map location. It checks all ordered serialized group IDs, moment shape pairs and step-2 counters. It writes a bounded projection before importing the native model path, so saved group evidence survives unsupported metadata-only construction. It does not read the train view or train images.

The current-runtime phase uses the actual original saved optimizer options, the actual registered MiniCPM class and exact CP2 PEFT config to construct a meta-only model. The real adapter state names and shapes must match the exact safetensors checkpoint header. It calls the staged v5 validator, the real Swift/Transformers Trainer create_optimizer, and the real Accelerate prepare_optimizer in CPU device-placement-off mode. It checks parameter object identity and records independent per-layer file/method SHA, group cardinalities and first differing indices. It never invokes model forward, optimizer step, scheduler step, device RNG or model checkpoint load. Original adapter tensor payload is read for the file SHA only, never deserialized or instantiated.

The checkpoint may omit explicit param_names. Shapes alone do not establish historical index-to-name identity, particularly for repeated shapes. When shapes align, a separate digest describes the compatible current positional mapping. The output contains no parameter names, optimizer values or full model paths. It does not assert that the historical HIP wrapper is the same as the CPU wrapper, even when source providers match. Use the old .5517 per-rank restored optimizer fingerprint in a separate read-only comparison if it is available. Original .5517 remains failed even if this diagnostic returns C0.

## Source and target

Render with `python -B bundle.py --output <new-directory>`. Stage the four Python files and SOURCE_FILES.json read-only at /approved/source. The two helper files are exact copies from the existing .5356 cursor and .4479 wheel provider check.

Use one fresh numbered independent no-GRES step on actual 1103606/f13r1n19, 4 CPU / 16 GiB / 240-second outer bound. The worker caps itself at 180 seconds. Root owns admission and independent UTC accounting. Use the already used DTK image and the same MiniCPM CPU loader environment with no --rocm. Keep original sources read-only and expose only request-owned result/scratch writes. No training or eval media bind is needed.

R is `/public/home/aclsylqidf/hygon-inference-refactor-20261014`. Bind the following input roots at their original absolute paths, read-only

- `R/results/training-minicpm-off-native2-c6dab1cb2089`, including the actual CP2 and independent reload.
- `R/results/training-minicpm-off-native-cp3-639a2bd908bc`, including its original stage and validator.
- `R/results/training-minicpm-off-native6-cpu-1fde0c1744ce/metadata-only/MiniCPM-V-4.6` processor metadata.

Preserve `R/results/training-vlm-swift-offline-runtime-v1:/swift-runtime:ro`, `R/results/training-minicpm-hygon-processor-r2/cpu/runtime-site:/minicpm-transformers:ro`, `R/results/training-qwen-vision014-CPU-v2/vision:/vision:ro`, `R/results/training-vlm-swift-public-artifacts-v1/packages:/wheels/swift:ro` and `R/results/training-minicpm-hygon-processor-r2/packages:/wheels/transformers:ro`.

With DTK environment set, `PYTHONPATH=/vision:/minicpm-transformers:/swift-runtime/site` and CUDA_VISIBLE_DEVICES, HIP_VISIBLE_DEVICES and ROCR_VISIBLE_DEVICES all -1, run

```text
python3 -B /approved/source/probe.py --request <new-32-hex> --node f13r1n19 --parent 1103606 --manifest-sha <rendered-source-manifest-SHA>
```

The result is under `R/results/minicpm-cp2-adamw-identity-<request>`. Optional `--saved-only` stops after the original optimizer projection, and does not qualify the current native layer mapping. If meta construction or native optimizer device placement requires unsupported model allocation, retain the original failure and saved projection. Obtain a genuine pre-forward live-layer witness only after independently approving a later diagnostic scope. There is no GPU aperture or formal continuation clearance in this package.
