# MiniCPM CP2 AdamW identity CPU diagnostic v6

The original .5620 v5 worker stopped before CPU optimizer construction. It observed one Swift PEFT LoraConfig call with matching retained scalars and 372 LoRA trainables. The native target regex UTF-8 digest was a9112ab241271ff8b26ed5f406c421aaa4676274f7c42423d56e7cba14b4c6d6. Original saved CP2 regex digest is b6d46f83ae54f75b59c8271444d893d949958ea4b945fc578c2f22f221fb66d9. Both were strings of 143 bytes.

V6 snapshots the complete actual base named_modules names at the unchanged PEFT helper entry. It uses the exact inherited resolver of the live LoRA tuner, bound to the deployed source files, to evaluate the pinned saved config and captured current config over every name. Exact positive and exclusion sets, actual injected targets, and the full canonical name/shape map of the 372 saved versus native entries all must match. The sidecar records counts and hashes instead of candidate names or regex text. Current regex bytes may differ from the original .5620 bytes if the provider emits a separate encoding of the same finite match set. Equivalence is scoped to the actual pre-injection module universe and never claims general regular-language equivalence. Local fixtures use a deliberately non-native matcher to verify the comparison and rejection, not to qualify target execution.

Render with python -B bundle.py --output NEW. Stage the eight Python files and SOURCE_FILES.json using the exact v5 offline zero-GRES layout and a fresh scope. No additional environment dependencies or mounts.

    python3 -B /approved/source/probe.py --request <fresh-32hex> --node f13r1n19 --parent 1103606 --manifest-sha <rendered-manifest-sha>

Review native-target-semantics.json and native-training-activation.json independently. The later CPU optimizer diagnostic is unchanged. Saved optimizer groups lack serialized parameter names, so neither shape matches nor native optimizer order qualify historical index-to-name binding. No model weights initialization, forward, optimizer step, or GPU training authority is requested.
