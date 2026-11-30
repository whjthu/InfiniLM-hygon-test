# Z-Image Style18 step 16 and 17 state witness

The historical .1139 and .3650 records match on the step16 input, loss and preclip gradient norm. They first differ on the recorded step17 loss and preclip norm even though step17 input operands match. Neither run retained the optimizer or adapter state at this transition.

Render from the reviewed resume10 v2 package and original .1139 recipe:

    python -I -S -B render.py --out <fresh-source-directory>
    python -I -S -B check_local.py

The same rendered worker and loop serve the fresh continuous arm (steps 1–25, checkpoints 10/20/25) and the fresh-process restored arm (steps 11–25, checkpoints 20/25). Both keep the original 12 input rows, fused base, original optimizer and nominal checkpoint contract. The resume arm opens the immutable original .1139 CP10 by pinned identity and uses the original native restore and assert-restored calls. Existing input code still derives each native draw from the original step seed, with no historical noise or replay transport.

After step16 the native loop saves the observed completed-step payload after AdamW returns and optimizer progress advances. It takes the second snapshot before any step17 sample handling. Both contain the original logical native state; the paired sidecars separately record named adapter, raw optimizer, progress, buffers, modes, scheduler, CPU/HIP RNG and residual gradient hashes. The actual step17 loss, preclip norm, operand hash, applied LR, and clipped gradient hash are recorded before the AdamW call. Four private state files stay on target. The existing journals, original cadence and full 25/15 denominators survive.

For later deployment, bind this source in a fresh owner on the qualified single-DCU route. Keep the actual original v2 compute device, ownership, source/runtime/fusion, private MIOpen/HOME, initial/terminal account and independent post gates. Supply a new device_entry.current_worker() which validates the new manifest and current private grant, returns the fresh request, exact pair_arm, actual_step, deadline and PCIs, and retains the v2 private writable WORK mount. Use distinct owner requests and numbered GPU steps, both bound to the same exact assigned PCI and runtime. Then the ordinary GUI/HOST carrier executes one of these guest invocations in each fresh admitted scope:

    python3 -B -u /resume10-src/worker.py continuous
    python3 -B -u /resume10-src/worker.py resume10

Use a fresh work directory per step, keeping the original /fusion-run read-only and the original v2 mount/env layout from its device_entry.py. This source intentionally leaves current placement and wrapper/manifest integration to the new owner.

After both independently clean posts, compare in place without exporting any private checkpoint or reading raw noise:

    python3 -I -S -B compare.py --original <canonical-original-run> --continuous <fresh-continuous-output> --resume10 <fresh-resume10-output> --result <new-private-result.json>

The comparer joins full journals and 25/15 completed counts, requires distinct fresh requests and numbered steps, and compares checkpoint wire hashes plus native component digests. It first determines whether the fresh continuous CP10 matches the original CP10 semantically, then reports the observed boundary component differences. It does not assign a cause or claim an independent deserialize of the captured checkpoint state. No target execution or resource admission is established by local fixtures.
