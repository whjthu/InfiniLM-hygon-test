# HY Motion B10 native CP1→2 recovery

This scope uses one numbered DCU allocation for two fresh guest processes on the same visible device. The continuous process executes steps 1 and 2 and saves both checkpoints. After that process exits, the second process enters the native checkpoint restore boundary from the newly sealed continuous CP1 and executes step 2. Both processes use nominal total 2, seed 20260911, one B10 128×201 motion cache, the original publisher checkpoint and original constant AdamW LR 1e-4. The .6219 CP1 records total 1 and remains historical evidence. B11 remains development-only and its cache and media are outside the training input.

Run `python -I -S -B render.py --out <fresh-local-output>`. This proves the exact .6219 owner derivation, retains its pre, guest, device, process cleanup and post gates, and emits ten runtime files plus `SOURCE_FILES.json`. The native training source adds observations around the original AdamW call and a wrapper around the native restore assertion. The existing optimizer, training forward, checkpoint serializer and native RNG restore perform the actual operations.

Use the original bound transport to stage those eleven files in a fresh private root. On HOST invoke the exact generated manifest with the original 3.12 interpreter.

```sh
/usr/local/python3.12/bin/python3 -I -S -B "$STAGE/owner.py" verify-assets --manifest-sha "$MF"
/usr/local/python3.12/bin/python3 -I -S -B "$STAGE/owner.py" start --manifest-sha "$MF" --request "$REQUEST" --grant "$GRANT" --grant-sha "$GRANT_SHA" --release "$RELEASE" --release-sha "$RELEASE_SHA"
/usr/local/python3.12/bin/python3 -I -S -B "$STAGE/owner.py" readback --manifest-sha "$MF" --request "$REQUEST"
```

The requested parent and node are `1103606/f13r1n14`. Before authorizing start, root must establish current parent membership and budget, exclude ordinary work, close any prior or later business allocation including unresolved InternVL UNKNOWN, and obtain the original owner schema's fresh exact current-holder terminal, worker return and independent physical release. Current release, same boot, eight PCI devices, no KFD or matching owned PIDs, port availability, fresh grant and the new one-shot read-only source are required. The pre and post are separate numbered zero-GRES steps. The GPU is 1 DCU, 8 CPU, 64,000 MiB and eight minutes with the existing 720-second controller bound. The inherited controller holds the shared standby lock through this bounded sequence.

The private target result root is `R/results/hymotion-b10-cp1to2-v1-$REQUEST`. If the pair reaches both final checkpoints, an independent HOST readback reopens both journals, scope, single-PCI witness, pinned native checkpoint/export bytes, native restore evidence and the three-update denominator. The guest projects step-2 input and stochastic operands, per-step adapter changes, full logical CP2 identity and finite loss/gradient agreement within 1e-6. It reports wire equality separately. The independent host rehashes checkpoint files. The guest performs tensor deserialization. Through the original owner, GPU exits and post are independently accounted. Interrupted or missing evidence leaves actual update count unknown and records any verified prefix. Training readiness and domain delivery require separate evidence.
