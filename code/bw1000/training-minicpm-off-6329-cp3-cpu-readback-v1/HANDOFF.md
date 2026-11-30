# MiniCPM .6329 independent CPU CP3 readback

This reader consumes the original failure and clean post. It retains .6329 FAILED 1:0 and .6330 COMPLETED 0:0, and leaves the original scope, checkpoint and current n19 standby untouched. It independently verifies 17 CP3 members and the eight original per-rank step-3 adapter, AdamW and scheduler receipts. Eight CP3 RNG payloads are reopened, structurally validated and reported by hash. The original run lacks an independent save-time live RNG witness.

Stage the reviewed source files and exact original public terminal archive separately. The archive SHA256 is `5e0b0c3806aaf32a14f754f5c0ffb78bfdb1f92caf92ef9ac2adf5914f965470`.

```sh
/usr/local/python3.12/bin/python3 -I -S -B "$STAGE/host.py" inspect --archive "$ORIGINAL_TERMINAL_ARCHIVE"
```

The inspect command rereads the exact original checkpoint and emits only the resulting inventory hash/count and producer-inventory provenance. If the producer inventory exists, its 14 core members must match the current hashes. If there is no producer inventory, the evidence records a new independent byte inventory. Normal native deserialization reuses the checkpoint reader from the exact original framework stage, under the .5749 DTK sandbox and Swift runtime, with no base model mount or forward.

Only `1103606/f13r1n05` is accepted. Root must freshly verify authorized n05 membership, ordinary exclusion, CPU/memory availability and sufficient parent time, and issue a new claim with `request,parent,node,authorized_node,issued_epoch,inventory_SHA256,source_manifest_SHA256,CPU,memory_MiB,DCU,GPU_GO,training_GO`. Use CPU=4, memory_MiB=8192, DCU=0 and both GO flags false. Issue within 65 seconds. The HOST revalidates current alternate placement against controller, queue and accounting and consumes a single exclusive result namespace. No coexistence exception is used.

```sh
/usr/local/python3.12/bin/python3 -I -S -B "$STAGE/host.py" start --archive "$ORIGINAL_TERMINAL_ARCHIVE" --request "$REQUEST" --claim "$CLAIM" --claim-sha "$CLAIM_SHA" --source-manifest-sha "$SOURCE_MANIFEST_SHA"
```

The sole numbered CPU role requests four cores, 8 GiB, zero GRES, immediate admission and three minutes. The result path is `R/results/minicpm-6329-cp3-cpu-$REQUEST`, where `R=/public/home/aclsylqidf/hygon-inference-refactor-20261014`. The owner requires a separate exact UTC accounting row before reporting pass. No GPU recovery, paired recovery or formal acceptance is inferred.
