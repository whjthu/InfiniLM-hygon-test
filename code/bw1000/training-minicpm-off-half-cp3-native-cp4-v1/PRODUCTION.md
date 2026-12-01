# MiniCPM native step 4 after the half-LR CP3

This single arm asks whether the original .6329 half-rate CP3 can resume all native state and execute the original scheduled step 4 on the same 32 exposures. The saved scheduled step-4 LR is 6e-5. The callback observes the native raw AdamW at that LR and does not override it. The following scheduler LR is 8e-5. The nominal 25-step schedule, BF16, DP8, batch 1, accumulation 4, four DataLoader workers, 800-row train-only view, and inherited scratch/cache/MIOpen guards stay unchanged. There is no archived original-rate update-4 optimizer control or paired claim.

## Source and read-only preflight

- Use runtime-final/ with 19 members and manifest 2,091 B SHA256 3e5e6892af86dc89f770457565c756583a2e3b0ac9a14d1397c65409f700bbe5. The earlier runtime/ output was superseded after the local owner render exposed Windows separators in three newly added mount paths. The final renderer emits exact POSIX paths. Place the runtime members at the source name code/bw1000/training-minicpm-off-half-cp3-native-cp4-v1 in the HOST packet.
- Keep separate read_cp4_final.py, 6,647 B SHA256 7757bc5ddb91c1828bfec7fafd62d1736d3c86bec776aefb698bac4dd116998f. Render the HOST readback source as carriers.readback_source(), SHA256 5f70f0fef39dbbc51cfb419882ee82bf18ba53afd068f792f2c989a0451ac150.
- CP3 stays under R/results/training-minicpm-off-order2-miopen-77cffcb6fdb6/resumed/train/checkpoint-3. Its .6355 read-in-place inventory stays at R/results/minicpm-6329-cp3-cpu-f1d3f635573d4f109b1c01db63eeb54e/inventory.json, SHA256 f81c460619b33f7301a650c1055df53323797848be370bfea4c40c6aca370aab. R is the original project root.
- All original update-4 rank evidence stays at R/results/training-minicpm-off-order2-miopen-5be85fdaad2d/resumed/train/minicpm-usgs-witness/rank-XX/result.json. Each complete original is byte-pinned. The source-only stage rehashes each and recomputes the original four-row digest with Python default JSON separators and no trailing LF. It rehashes all 17 CP3 files, allocates no numbered step and prints only a stage receipt. The actual .6355 native deserialization is reused. The live callback still requires full native restoration and exact ordered 372-slot state.

## Stage, train and independent post

Fixed new request 9c0243d5cce74f068b9b6eaa31572267, run R/results/training-minicpm-off-order2-miopen-9c0243d5cce7, placement 1103606/f13r1n19. Select a fresh port and a distinct source-stage transport. Do not release an active holder as part of staging.

```sh
python -I -S -B carriers.py --manifest <exact-runtime-manifest-sha> \
  --source-publication <source-commit> --scope <new-scope.json> \
  --claim <stage-claim.json> --transport-request <stage-transport-id> \
  claim --run-request 9c0243d5cce74f068b9b6eaa31572267 --port <fresh-port>
python -I -S -B carriers.py --manifest <exact-runtime-manifest-sha> \
  --source-publication <source-commit> --scope <new-scope.json> \
  --claim <stage-claim.json> --transport-request <stage-transport-id> \
  pack --claim-publication <stage-claim-commit> --claim-sha <exact-stage-claim-sha> \
  --rendered <runtime-final> --output <fresh-output-dir>
```

The local packet builder produces program.py/data.json/PACK.json and checks the 42-file source closure. Read back the real HOST stage and check the two historical roots with original proof aliases, 19 runtime members, one planned update, 32 forwards, zero DCU steps. Use a separate current GPU claim schema training80.minicpm-off-half-cp3-native-cp4-owner.v1. Reuse the existing GPU claim ABI, but use exact final manifest and exact rendered launcher SHA256 56f8006688b729d44dae214d60994c0004708f4abb8483d9a4acedaf75efa4d0. The local helper is carriers.gpu(manifest), with render() and packet(claim_bytes, gpu_claim_commit). Never apply the earlier grants or reuse a previous owner request.

Root must independently verify current exact .6534 or its actual successor, then obtain separately authorized natural/safe owned release, same-node clean physical inventory, ordinary exclusion, eight free DCU, a fresh port, valid stage receipt and one-shot admission. The mature owner preserves 8 DCU/64 CPU/224,000 MiB, original step bounds and independent zero-GRES pre/post. Unknown original transport or launch state requires original-scope reconciliation. This payload contains no release action.

Training restores CP3's adapter, optimizer, scheduler and all rank RNG through actual Swift Trainer. Native skip is 12 from a 100-batch rank loader. The old step-4 observation has local ordinals 5–8 because it resumed at CP2. This run's local ordinals are 1–4. Only that offset is normalized. Per-rank full input fingerprint, tokens, global step 3 and the entire runtime cursor must equal the original before each forward, including microbatch coordinate and accumulation width. The verified raw optimizer returns once, all 372 moments advance to 4, the parameters actually change, and eight rank witnesses must agree before acceptance. Output off-cp4-native-after-half-cp3.json seals actual rank evidence and both checkpoint inventory hashes. The checkpoint is resumed/train/checkpoint-4 and retains all 17 members.

After the exact new GPU/post terminal pair and clean release, use the derived independent HOST source with a fresh CPU authority and transport, 4 CPU/8GiB/0 GRES. Pin the exact scope SHA, owner terminal, step rows, reader source and a checkpoint inventory map keyed only by 4. It mounts the native outputs and original rank reference read-only, then invokes read_cp4_final.py. Rehash all 17 before and after opening, compare adapter/optimizer/scheduler to eight step-4 witnesses, confirm CPU AdamW counters, finite moments and saved scheduler, and compare all eight saved RNG fingerprints. No GPU RNG is applied in this reader. No held-out images, answers, evaluation or retained-fidelity claims enter this scope.

Four offline tests exercised actual source and final worker/owner derivation, both packet carriers and fail-closed ordinal/input/schedule checks. The 42-file source-only packet was built offline. No target access, fresh owner admission, training, or checkpoint reader run occurred during this work.
