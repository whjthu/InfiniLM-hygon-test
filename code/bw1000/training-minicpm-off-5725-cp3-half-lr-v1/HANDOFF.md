# MiniCPM OFF CP2→CP3 half-LR native experiment

The source reuses the actual .5746 native resume route from the read-only .5725 checkpoint-2 and the exact archived matched start adapter. The archived control 4e-5 and eight-rank observed delta L2 0.10008236026016265 remain historical. This package changes no CLI optimizer recipe or nominal 25-step scheduler. Its one scoped raw AdamW invocation checks the original restored LR and group/scheduler state, applies 2e-5 to the existing group's current lr only, restores 4e-5 before the native scheduler advances, and requires all 372 slots at step3. Restore-on-error leaves the original invocation failed. The native Trainer stops and saves at step3 after four original resumed microbatches on each of eight ranks. No held-out rows or outputs are read.

Render from the exact existing 17-member .5746 source pack using:

```sh
python -I -S -B render.py --out <fresh stage source directory> --reader <fresh readback script.py>
```

Stage and owner use the normal original MiniCPM .5725-resume25 source-only carrier and published unified worker/owner dependencies. The rendered package keeps all 17 members. For the new start/claim adapter use its new manifest, one planned update, 32 planned native forwards, and exact fresh f13r1n19 ownership on 1103606, original 8 DCU/64CPU/224000MiB and original private Arrow/HF/MIOpen. Retain application label prefix training-minicpm-off-order2-miopen- and mint a fresh request/port; block .5746 control and .5725 producer IDs. Stage and launch authorities must be new and externally authorized. Output off-cp3-half-lr.json binds eight optimizer/forward records and checkpoint-3 inventory. A complete attempt saves 14 primary state plus 3 ancillary files. Actual CPU/GPU target evidence remains pending.

Build a local stage-only packet with the same original prepare/transport. Use the actual distinct source and stage-claim publication commits, and use the same stage transport ID in both commands.

```sh
python -I -S -B carriers.py --source-publication <source-commit> --scope <new-scope.json> --claim <new-claim.json> --transport-request <stage-transport-id> claim --run-request <new-run-id> --port <fresh-port>
python -I -S -B carriers.py --source-publication <source-commit> --scope <new-scope.json> --claim <new-claim.json> --transport-request <stage-transport-id> pack --claim-publication <stage-claim-commit> --claim-sha <stage-claim-sha> --rendered <rendered-stage-source> --output <new-stage-packet-directory>
```

After independent stage verification and fresh placement, bind the normal GPU claim using schema `training80.minicpm-off-5725-cp3-half-lr-owner.v1`. The claim uses `launcher_SHA256` of `carriers.gpu_launcher()["render"]().encode()`, exact scope/stage/ready/terminal/owner pins from that stage, and the usual current ordinary roster, parent layout and two exclusion roster pins. Generate the normal `program, data` pair with `carriers.gpu_launcher()["packet"](claim_bytes, gpu_claim_commit)`. This function authenticates a packet and does not send it. Five local tests verify the original owner and worker render, 40-file HOST packet closure, scheduler guard, one-use LR boundaries, restoration on failure and the new GPU launcher bindings.

The independent reader is a separate script. Invoke through the existing zero-GRES original readback launcher using a unique request and exact new owner outcome, GPU/post row pins, inventory dictionary keyed only by "3", and pinned reader source. The original readback target mounts apply. The reader rehashes and native CPU-reopens CP3, exercises no model, compares live adapter/optimizer/scheduler fingerprints from all eight step-3 witnesses, validates eight RNG members and all ancillary bytes. Publication/target integration must bind the new manifest and reader digest, not the old .5746 authority. Holdout evaluation and repeat baseline are outside this scope.
