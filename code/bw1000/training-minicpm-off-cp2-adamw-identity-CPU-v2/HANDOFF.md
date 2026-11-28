# MiniCPM CP2 AdamW identity, CPU diagnostic v2

The original .5530 read one saved group with 372 AdamW state slots and no serialized names. Its real meta loader matched the checkpoint adapter names and shapes. The exact original validator stopped at line 10 before observing Trainer optimizer identity. This revision binds both original .5530 receipts and the original 1230-byte CP2 adapter config with SHA `331a767f39acd369e92dc24f87286b1d8eb00b3c3525ed91f96a96bc6ea00e31`. The config records inference_mode=true, zero modules_to_save, 143 target modules and bias none.

The first meta instance uses the original saved inference configuration unchanged. The diagnostic separately records zero trainables and non-LoRA trainables, then invokes the exact original validator. Only a verified zero-trainable reproduction continues. The snapshot counts and hashes are written even if the observed failure is different.

A second genuine meta base uses the same class and config. The native Swift `pipelines.train.tuner.prepare_adapter` uses the original SFT LoRA and PEFT recipe. The observer checks that the actual installed call into `peft.get_peft_model` used training inference_mode=false, rank 16, alpha 32, dropout .05, bias none and no modules_to_save. Only the base freeze used by the native LoRA path is applied to the second base. The diagnostic does not toggle saved adapter trainability manually, edit the saved config, inject fake parameters or reorder names. The resulting native training adapter must match all 372 original saved key/shape identities and contain no non-LoRA trainables. The unchanged validator must then return before the diagnostic calls the current Trainer and Accelerate.

The report records TYPE and ORDER separately. A real PyTorch optimizer's order can be reported before the exact AdamW/Accelerate layer check. The CPU result cannot identify the historical .5517 HIP wrapper. Its position mapping cannot prove historical names for an unnamed checkpoint. Any unsupported Meta or PEFT boundary remains a failure, with the earlier proof preserved. No model forward, optimizer step or actual training runs.

## Execute once

Render with `python -B bundle.py --output <new-directory>`. Stage the emitted five Python members and SOURCE_FILES.json read-only at /approved/source. Keep the exact v1 DTK/no-ROCm layout and masks. Use one fresh separately admitted 0-GRES step on 1103606/f13r1n19, 4 CPU, 16 GiB, 240 seconds with the unchanged 180-second worker bound.

In addition to the exact [v1 bind list](../training-minicpm-off-cp2-adamw-identity-CPU-v1/HANDOFF.md), bind `R/results/minicpm-cp2-adamw-identity-4913a38df321451b85d8d4b5afa24a99` read-only at the same absolute path. R is `/public/home/aclsylqidf/hygon-inference-refactor-20261014`. No train or eval media mount is needed. Keep the result scope and scratch private.

```text
python3 -B /approved/source/probe.py --request <new-32-hex> --node f13r1n19 --parent 1103606 --manifest-sha <rendered-manifest-SHA>
```

Read `R/results/minicpm-cp2-adamw-identity-v2-<request>/result.json` and its small stage projections against independent UTC accounting. The original .5517, .5530, CP2, v1 source and v5 production gate are unchanged.
