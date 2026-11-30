# VizWiz qualified warmup overlay v4

Render with `python -I -S -B render.py --out <new directory>`. Install the 17 manifest members and manifest under a new mode0700 source-only path. This uses the original .6128 401-member framework unchanged and replaces only the guest observer through one explicit readonly file bind. There is no second framework installation. Parent and node stay 1103606/f13r1n12. The release check requires the original .6155 raw result (11b6ab53…) and exact independent UTC accounting (483f6849…); CPU proof is scheduler-only with effective warmup1 and zero AdamW updates.

## Fresh overlay qualification before touching the holder

Run installed keeper.py verify-stage --manifest-sha <new keeper SHA> on HOST. For the new zero-GRES probe, create its distinct scope matching the authority sibling layout of .6139. Write two distinct tiny regular files authority.json and pre.json in the sibling (-authority), mode0600, and pin both. Production and qualification UUIDs differ.

```sh
/usr/local/python3.12/bin/python3 -I -S -B /private/keeper.py preview-overlay \
  --manifest-sha <new keeper SHA> --request <probe UUID> \
  --fixture-authority-sha <pin> --fixture-pre-sha <pin>
```

Use precisely that returned Apptainer argument array from a new CPU-only Slurm scope with --chdir=/, --jobid=1103606, n12, 2 CPU, 8192 MiB, zero GRES, and label vizwiz-warmup-overlay-preflight-<probeUUID[:12]>. The preview removes only --rocm and changes the worker role to the masked verifier. Save complete real stdout unchanged as scope/overlay-preflight.stdout, canonical mode0600. Build the private --overlay-proof JSON with worker = last decoded stdout object, row = exact independently reopened nine-column UTC C0 accounting, stdout_SHA256 = exact full stdout digest. Scope path is R/results/training-gemma-vizwiz-native-three-<probe UUID>. The keeper reopens stdout and current accounting, uses the existing full worker source checks, and verifies both guest statvfs and the new observer bytes.

## Handoff and production

Hold the exact current .6146 standby while qualifying. After an authenticated natural terminal, use the original v1 natural release schema with the latest real 8-DCU owned holder; the previous v3 .6133 shortcut is closed. An explicitly authorized orderly owned synthetic release needs independent live ownership/worker/once outcome evidence, and its signal chronology must be later than overlay qualification. The keeper never signals the incumbent. Exact original holder bytes, UTC C0, current scheduler views, fresh zero-card n12 pre, and current boot/PCI/port/FD admission remain enforced.

Production uses new label gemma-vizwiz-native-three-warmup-v4-<request[:12]>, the new compute and keeper digests, the original .6139 --alias-proof wrapper, and the additional --overlay-proof with grant.overlay_preflight_SHA256. Remaining grant, run and independent readback CLI are as in neutral-cwd-v3. Native worker still sees original sample roster and schedule. The independent reducer still preserves 96 forwards, three updates, and only steps 2 and 3 as valid positive parameter changes. Obtain cleanup and terminal evidence separately from science success.
