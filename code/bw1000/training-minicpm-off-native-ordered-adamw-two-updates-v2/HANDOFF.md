# MiniCPM fresh ordered AdamW two-update producer

This scope starts at native step 0 and runs the original two-update diagnostic. It retains the same six input rows, 800-row view, eight ranks, original LR boundaries and nominal 25-step recipe. The prior .5624 CPU diagnosis is context, with its original unresolved historical optimizer-name mapping kept separate. The old c6dab1 checkpoint and request are outside this producer and reader namespace.

Render with python -B bundle.py --output NEW. Stage the rendered files at code/bw1000/training-minicpm-off-native-ordered-adamw-two-updates-v2 in a checkout containing the original companions. Run the normal rendered stage.py with a fresh private scope and the rendered source manifest hash. Its exact label is training-minicpm-off-order2- plus the first 12 characters of the new request. The root operator must qualify the original assets/runtime and own the new placement, port, authority, lock, terminal and resource-release separately. See the sibling v1 handoff for the existing physical and owner contracts. This source bundle carries no GPU authorization.

On train begin each rank exclusively fsyncs optimizer-order-step-0.json. After the native step-2 checkpoint save each rank writes optimizer-order-step-2.json. The producer verifies the fresh optimizer state dictionary directly references the live values under the ordered raw IDs. The supervisor requires equality across every named group and per-slot moment witness on all eight ranks and writes off-optimizer-order.json binding the saved optimizer.pt SHA and rank pins. Full names are private to the target run. Read back only hashes and counts.

Use the independent zero-GRES original reload CLI with the new scope and native runtime:

    python3 -B <new-run>/src/reload_cp2.py --run <new-run> --scope-sha <new-scope-sha>

The reload reopens every per-rank witness, verifies their summary and optimizer SHA, deserializes optimizer.pt from the verified descriptor on CPU with weights_only, and compares every exact ID, counter, dtype, moment shape and moment bytes. The 372 name/shape pairs must independently match the saved LoRA adapter representation. The retained scheduler and RNG-file checks remain separate. This verifies ownership for the new checkpoint without creating any mapping for the old unnamed CP2.
