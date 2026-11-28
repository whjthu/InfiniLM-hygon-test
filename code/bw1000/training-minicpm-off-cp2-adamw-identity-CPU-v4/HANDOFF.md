# MiniCPM CP2 AdamW identity, CPU diagnostic v4

The exact .5606 step correctly parsed the original regex form and reproduced zero trainables and zero non-LoRA trainables in the saved inference adapter. All 372 original adapter key/shape identities matched. The native Swift training construction then failed before optimizer observation because `get_target_modules` read `model.model_meta` on the separately constructed meta base.

The replacement runs the existing, real `get_model_processor(load_model=False)` route. It verifies the exact active Swift register, tokenizer postprocessor, ModelInfo/ModelMeta definitions, MiniCPMV4_6Loader and tuner source. It observes the actual selected loader and the same processor/tokenizer metadata object identities. It takes the same model_dir value from the loader's observed load frame and its native ModelInfo. All of these identities must agree before the actual original `prepare_adapter` continues.

Only the three assignments proved at `ModelLoader._postprocess_model` lines 351–353 are projected onto the actual registered PyTorch meta base. The enclosing native method also enters parameter initialization, ZeRO and generation/config routes. The diagnostic uses the pinned assignments without calling that enclosing method. Any preexisting conflicting attribute on this separate CPU diagnostic instance is rejected before assignments. The registered targeting function, v3 regex proof, genuine PEFT training activation, original frozen validator, optimizer TYPE/ORDER and failure boundaries stay in place. No model weights or forward, optimizer step, or GPU training are requested.

## Execute once

Render with `python -B bundle.py --output <new-directory>`. Stage the six Python files and SOURCE_FILES.json read-only at /approved/source. Use the same [v3 startup and mounts](../training-minicpm-off-cp2-adamw-identity-CPU-v3/HANDOFF.md), including the original .5530 read-only receipt, and introduce no new bind. The actual new numbered step is 1103606/f13r1n19, zero GRES, 4 CPU, 16 GiB, and 240 seconds outer or 180 seconds internal. Use the same DTK image, existing offline environment and physical visibility -1.

```text
python3 -B /approved/source/probe.py --request <fresh-32hex> --node f13r1n19 --parent 1103606 --manifest-sha <rendered-source-SHA256>
```

The new result root uses `R/results/minicpm-cp2-adamw-identity-v4-<request>`. The owner independently verifies actual step accounting and retains the result SHA. A successful projected registration only qualifies this diagnostic's CPU boundary. Historical optimizer and current GPU authority stay separate.
