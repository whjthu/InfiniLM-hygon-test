# Gemma VizWiz native CP3→4

The original .6072 private Arrow proof contains all 800 logical occurrences across eight ranks. The target-local input freezer projects the first 16 per rank, checks the first 12 against eight actual .6289 forward journals, then binds the original .6291 CPU readback and all 17 CP3 members. This phase uses no model or images.

```sh
python3 -I -S -B freeze_inputs.py --cp3-reader-stdout "$ORIGINAL_6291_STDOUT" --request "$REQUEST" --output "$R/results/vizwiz-cp3-resume4-inputs-$REQUEST/binding.json"
```

The input must be the exact worker stdout bytes SHA256 `d82dcbaf61682af1ffcf5198b83ce2f4b7da4e77a840d061bbfaebf15d561208`. The authenticated bounded transport wrapper is a separate artifact. If the exact original stdout is unavailable, obtain a separately scoped original-state proof and review the freezer pin. No new 800-row Arrow run is required if the .6072 private proof `6b8e52c0a2626c1cefe53d8eadb6ce08c27563d67dcba92f246e6c481a00d967` is present.

Render four runtime members from the exact active .6289 observer.

```sh
python -I -S -B render.py --original-v5-observer "$V5/overlay/vizwiz3_runtime_observer.py" --out "$FRESH_RUNTIME"
```

Mount the four files individually at `/vizwiz-framework/vlm/runtime/` read-only. Mount immutable CP3 at `/vizwiz-cp3:ro` and the input binding read-only. In the verified v5 compute path, complete the original source and configuration admission using its v5 recipe view. Call `launch_bind.resume_bind(argv, env, config, binding_path, binding_sha, accelerate_skip_sha)` directly after v5 argument rebind and before emitting and hashing the new callback config. Export its path, SHA and deadline through the original callback environment. A successor n12 owner must bind this new source, mount plan and scope, qualify fresh placement, and replace the previous three-update reducer.

Authenticate the actual imported `accelerate.data_loader` file in the VizWiz DTK runtime and pass its digest as `accelerate_skip_SHA256`. The callback verifies the actual Swift closure, one rebuilt loader and native SkipBatchSampler, 12 skipped occurrences and the four physical occurrences and content that enter the model. Native restore applies optimizer, scheduler, adapter and each rank's RNG. The callback compares those values against CP3 and saves after one actual AdamW update at `9.829629131445342e-05` with nominal 25 retained.

The independent zero-GRES reader requires a separately authenticated terminal document with `request`, `independent_post_clear=true` and exact nine-column UTC rows under `exact_accounting.gpu/post`. The new owner labels are `gemma-vizwiz-cp3-resume4-$PREFIX-gpu` and `gemma-vizwiz-cp3-resume4-$PREFIX-post`. Mount the new train directory at `/vizwiz-cp4-output:ro` and use the same runtime as the original .6291 CPU job, with CUDA/HIP/ROCR visibility set to -1.

```sh
python3 -B read_cp4.py --request "$REQUEST" --binding "$BINDING" --binding-sha "$BINDING_SHA" --terminal "$TERMINAL" --terminal-sha "$TERMINAL_SHA" --train /vizwiz-cp4-output
```

It verifies 32 new physical forwards, eight rank reports, the actual update and checkpoint, native optimizer/scheduler and all eight saved RNG records. Independent zero-GRES accounting is required. Held-out effect and equivalence to a separate continuous step 4 require separate evidence.
