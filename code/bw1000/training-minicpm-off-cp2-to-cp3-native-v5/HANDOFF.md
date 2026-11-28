# MiniCPM OFF checkpoint 2 to 3

This scope uses the original .4484 six-row MiniCPM OFF training view and original .4486 independently readable CP2. The original view remains in place. The native eight-rank recipe is unchanged at BF16, batch 1 per rank, accumulation 4, four production loader workers, AdamW cosine, five warmup steps and nominal 25 steps. The fresh process resumes CP2 with native Swift skip of eight slots at epoch zero, performs exactly one native positive-LR update and requests a native checkpoint at step 3. There is no fresh-initialized arm and no continuous comparison in this scope.

The source stage verifies .5356 and .5471 exact result and private ledger bytes. It closes the 64-prefix and following 32-slot physical roster and derives each next slot's input width and supervision count from the cross-checked six source rows. On the live worker, the same native patched Swift skip must rebuild a second loader and actual nested sampler. A separate sampler iterator checks four logical indices without advancing the training iterator or consuming the global Torch RNG. Every actual CUDA rank model entry must agree in width and shifted supervision count before forward. Current CPU position-SHA agreement is recorded separately. Historical .4484 mask positions remain unverified.

The existing resume witness validates actual adapter, optimizer and scheduler equality to exact CP2 values before training. It then observes the original native RNG loader and requires the saved state including device state on each rank before model entry. The native AdamW hook additionally requires identical ordered live trainable membership, one serialized/live optimizer group and correct moment shapes, all counters 2 to 3, the exact restored positive scheduler LR, finite nonzero gradients and positive named parameter movement. This live one-group/order predicate has not yet been measured for the successor. The steps, cardinalities and checkpoint value digests must agree across all eight ranks.

The .5471 originals are read from the private result bind rooted in its incoming scope without copying the ledger.

In the original checkpoint directory, Swift also wrote README.md, additional_config.json and training_args.bin. The stage and native worker verify the exact three ancillary byte hashes alongside the fourteen trainer state members. The source-only login stage never deserializes training_args.bin.

The owner uses the same existing container and binds with --contain. Actual zero-GRES projection 1103606.5490 showed that all eight original checkpoint, dataset, ledger and code paths were read-only with this argument. The previous GPU step 1103606.5479 stopped before the native model entered because its old container did not give the required read-only mounts. A fresh scope and independent placement are required.

This revision binds two owner-private run directories to /tmp and /var/tmp under the same container confinement. Zero-GRES step 1103606.5503 wrote and synced 96 MiB in each directory while all eight input paths remained read-only. The original GPU failure 1103606.5497 reported LLVM ENOSPC before rank progress. The exact failed pathname was unobserved.

This owner exports private Hugging Face, datasets, modules, XDG and ModelScope cache roots before Python starts. Native 1103606.5506 passed the previous scratch failure boundary but reached an EROFS write under the default home cache. Same-container zero-GRES step 1103606.5514 loaded the exact 800-line read-only training payload and wrote its Arrow cache under the new root. Dataset-loader success remains separate from the planned optimizer step and checkpoint reload.

## Source and launch

Build the 17-member source bundle with `python -B bundle.py --output <new-directory>`. No model or data assets are packed. BUNDLE.json is the runtime source manifest. Root stages the source bundle privately using the approved route.

Create a fresh scope JSON with `request,label,parent,node,port,publication,source_manifest_SHA256,stage_GO,GPU_GO,training_GO`. Parent/node are 1103606/f13r1n19, label is `training-minicpm-off-native-cp3-<first12>`, and `stage_GO=true,GPU_GO=false,training_GO=false`. Use a fresh unused loopback port. On the target login host

```text
python3 -B <bundle>/stage.py --scope <scope.json> --publication <40-hex> --manifest <BUNDLE.json SHA256>
```

This source-only stage reads the original sources and named evidence in place. It performs no Slurm call. It verifies the current model file inode, size and times against the previously hashed identity, and rehashes the 14 CP2 members. It creates the new record, owner and worker under `R/results/<label>`. The old scope is kept read-only in the guest. Preserve any partial stage and reconcile its original request. R is `/public/home/aclsylqidf/hygon-inference-refactor-20261014`.

Use the existing OFF2 custody and protected exclusion procedure. Root must provide fresh actual owner authorization and independent current inventory. Keep the existing shared training lock through ready/admission and until the newly numbered GPU is known. This owner issues no cancellation. Its independent pre and post use 2 CPU / 2048 MiB / 0 GRES. Original bounds remain 8 DCUs / 64 CPU / 224000 MiB, Slurm GPU up to 2100 seconds, native 1980 seconds and overall 2400. Clean post is evaluated separately after numbered GPU termination, including GPU failure if terminal is known.

The exact owner CLI and grant schema are

```text
python3 -B <run>/owner.py --stage-sha <asset-stage-complete SHA256> --source-sha <BUNDLE SHA256> --publication <40-hex> --authority <fresh-root-json> --authority-sha <root-json SHA256>
```

The root grant carries `request,parent,node,port,publication,asset_stage_complete_SHA256,source_manifest_SHA256,scope_SHA256,root_GO,GPU_GO,training_GO,ordinary_excluded,no_prior_numbered_holder,observed_epoch,expires_epoch`. The five GO/exclusion booleans are true here and the lifetime is at most 65 seconds. The stage proof is still the disabled-source record.

After an actual clean GPU/post and under a fresh separate numbered CPU step, hold the new run scope read-only, point at the exact DTK image and native venv aliases, hide all GPUs, and run

```text
python3 -B <run>/src/reload_cp3.py --run <run> --request <request> --scope-sha <off-scope.json SHA256> --inventory-sha <resumed-checkpoint-3-files.json SHA256>
```

The CPU reader verifies all 14 generated members, recomputes native adapter/optimizer/scheduler and checks all eight RNG files using the original scoped safe loader. It requests no model load, forward or device RNG application. Allow up to 180 seconds inside a separately bounded 4 CPU / 8 GiB zero-GRES step and attach actual nine-column UTC terminal evidence. It qualifies only the immutable new CP3 continuation artifact. The package never marks GPU ready from local validation.
