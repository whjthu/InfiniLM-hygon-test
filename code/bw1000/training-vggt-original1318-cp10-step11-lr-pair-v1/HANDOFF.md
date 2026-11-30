# VGGT native CP10→11 learning-rate pair

Use the original .1318 eight-pair TUM RGB-D training inputs and read-only CP10. The .3493 chain independently proved native restore from this CP10 and recovery of the original update 11 onward. This run uses two fresh subprocesses on one admitted physical DCU, each consuming batch cursor 2 and taking exactly one camera-head AdamW update. The restored config retains warmup 5, measured 20, seed 20260911, BF16, 224-pixel image size and the original eight batches. The nominal contract remains 25. Only the real optimizer call sees the arm rate of 2e-5 or 1e-5. Each CP11 retains the original 2e-5 continuation rate and saves step 11, next step 12, cursor 3. The applied rate is recorded separately.

## Stage and run

Stage `experiment.py`, `worker.py`, `read_cp11.py` and the original .3493 `resume_bindings.py` (SHA256 `35c1c5f3aecbe42cd975780081bace60f9eda0ceed6e169d468c71d733f272b3`) at `/step11-source:ro`. Use the actual .3493 DTK sandbox/runtime and active original backend. The unmodified read-only backend retains SHA256 `762fc0d74a6ebb3ebbd052a8bdfbe302477a518a6868ec322bd89ef07e16c998`. A narrowly instrumented in-process execution function is hashed separately. The checkpoint contract continues to identify the original on-disk provider.

The original mount aliases are part of the native contract. Set `R=/public/home/aclsylqidf/hygon-inference-refactor-20261014` and `OLD=R/results/training-vggt-tum-eight-pairs25-recovery-v2`.

- `OLD/data:/pilot/data:ro`, `OLD/framework:/pilot/framework:ro`, `OLD/arms/continuous:/reference:ro`.
- `R/results/training-vggt-original-public-model-v1/model:/weights:ro`, `R/results/training-vggt-native-provider-HIP-CPU-v1/upstream:/vggt-source:ro`.
- `R/results/training-t06-sdxl-runtime-v1:/training-runtime:ro`, original `/opt/hyhal` bind, `R/containers/dtk26-sandbox-r1`.
- Preserve the .3493 DTK environment and `PYTHONPATH=/training-runtime/site:/pilot/framework/generation/src:/pilot/framework`. Supply private writable output at `/output` and the authenticated read-only placement document separately.

The owner must independently obtain a fresh exact UID/Slurm membership and ordinary-exclusion decision, full resource and boot/PCI/port checks, same-step active device proof and an independent post on the new node. Reuse the .3493 single-card resource envelope of 4 CPU, 64 GiB and one DCU. The existing .3493 placement and request are historical and `f13r4n09` / `.1646` are refused. This package supplies the guest command and independent reader. The new HOST reservation, pre, terminal, post and fresh grant are still needed.

The validated owner mounts a JSON document with exactly `request,step,node,parent,boot,pci,roster,epoch,deadline`. The roster is the sorted eight-PCI inventory, the selected PCI is observed for the single allocated ordinal, and boot and numbered job/step are current. Mount it read-only and pass its authenticated SHA. Bind the fresh output parent and invoke inside the one-DCU step.

```sh
python3 -B -u /step11-source/worker.py --arm pair --request "$REQUEST" --placement /gate/assignment.json --placement-sha "$ASSIGNMENT_SHA" --output "/output/vggt-cp10-step11-$REQUEST"
```

A target zero-GRES source-only check can call `worker.py --verify-source /pilot/framework/generation/src/gencuda/backends/vggt_training.py`. The local regression independently reconstitutes this same original domain source and compiles the delta. The two subprocesses save separate CP11 and output receipts. A partial or failed run retains the two-update denominator in `pair-result.json`. The intervention reports separate actual LR, matching native objective and gradient witness, identical inputs/restored state and different camera-head checkpoints. Domain effectiveness is outside this diagnostic.

## Independent CP11 readback

After terminal accounting and clean post, mount the exact resulting root at `/readback:ro` in a fresh numbered zero-GRES job using the same original backend and reference aliases. Start with 4 CPU and 48 GiB as in the qualified native readback envelope, and empty CUDA/HIP/ROCR visibility. Bind the independently authenticated pair-result digest.

```sh
python3 -B -u /step11-source/read_cp11.py --request "$REQUEST" --pair-result-sha "$PAIR_RESULT_SHA"
```

It rehashes each emitted CP11 on the same read-only FD before native CPU deserialization, recomputes the full logical checkpoint identity, validates finite moments, original saved placements and RNG structure, and verifies the pair decision. The saved device RNG remains a recorded value. The independent reader does not advance or restore it onto a device.
