# Gemma VizWiz three-update HOST keeper

Deploy the nine immutable members in SOURCE_FILES.json plus that manifest. The seven base Python files and their source manifest are exact copies from the qualified Gemma resume20to25 controller. The keeper uses the already-installed .6128 source and 401-file framework under R/results/vizwiz-gpu-worker-preflight-4430f687e9fe495e86344586876b966c. R is /public/home/aclsylqidf/hygon-inference-refactor-20261014.

## Static source check, before touching a holder

```sh
/usr/local/python3.12/bin/python3 -I -S -B /private-installed/keeper.py verify-stage \
  --manifest-sha <keeper_SOURCE_FILES_sha>
```

Check availability of the existing parent and n12 outside this preparatory step. This command only reads the installed source and .6128 receipt. It does not perform scheduling, signal another job, or run model code.

## Root grant and former synthetic holder

Place the grant and release records in separate private canonical 0600 project-owned files. The release record keys are request, parent, node, independent_observer=true, holder_row (nine exact UTC sacct fields), standby_request (32 hex), and original_standby_SHA256 with submission, expected, worker, terminal. The four target files are read again under the precise old standby namespace. The natural kind is EMPTY_AFTER_NATURAL_TERMINAL with no_incumbent_signal=true and proof of elapsed worker budget. For a separately authorized, acknowledged owned handoff, kind is OBSERVED_OWNED_SYNTHETIC_RELEASE, plus signal object with authenticated_observer=true, exclusive_once=true, step, worker_PID, worker_SHA256, signal="TERM", returncode=0, epoch, outcome_SHA256, and live_witness_SHA256. Root must verify the original signal evidence and its hashes before issuing this latter receipt. Keeper never signals the incumbent.

The grant consumes request (fresh 32hex), parent="1103606", node="f13r1n12", label="gemma-vizwiz-native-three-"+request[:12], new port 20000..60999 except 29932, input_binding_SHA256=f0c398942d8512e01053fde3a33818a6dba97d9e5c345855069eda3ee89680d5, compute_manifest_SHA256=7cc9ce5ac8db1fa62905201bd9759cc4706651aef0be8718087fdcec6cce6071, preflight_result_SHA256=104296dfbeba60f8b45bb270cb0855acbfeaeac018eeb542477b66cea42f186c, independent_preflight_SHA256=3a1db28111c92e63f10ddebad6a332c7f98495f87e1fe1d0970292e13902be38, keeper_manifest_SHA256, holder_release_SHA256, source_publication (exact root-verified 40hex), root_GO=true, ordinary_excluded=true, single_gpu_attempt=true, issued_epoch (no more than 65s old) and valid_until (at least 2400s remaining). Root must establish no conflicting outside-party placement and choose a window in which the shared flock can be held through the bounded job.

```sh
/usr/local/python3.12/bin/python3 -I -S -B /private-installed/keeper.py run \
  --manifest-sha <keeper_SOURCE_FILES_sha> --grant /private/grant.json --grant-sha <sha> \
  --release /private/release.json --release-sha <sha>
```

The single exclusive run root is R/results/training-gemma-vizwiz-native-three-<request>. The keeper repeats UTC accounting, squeue and scontrol under the original shared standby flock before and after the fresh 0-GRES pre. The GPU step is one real numbered n12 step, 8 DCU, 64 CPU, 224000 MiB, exact immediate placement. The original held controller tracks owned srun; the GPU payload supervises only its own session and checked child identities. The 2400s keeper epoch preserves an independent 0-GRES post before the reducer. A known terminal can always go to bounded post, including failed science. UNKNOWN never clears the scope and the exclusive run root prevents replay. Post records no live original step/registry identities, full FD/KFD absence, PCI/boot equality and port; private labeled scratch may be retained for a separate owner inspection. The native reducer preserves the 8 ranks, 96 forwards and three update denominator. No checkpoint or model-effect qualification is issued.

Independent read-only reconciliation after the host reports terminal:

```sh
/usr/local/python3.12/bin/python3 -I -S -B /private-installed/keeper.py readback \
  --manifest-sha <keeper_SOURCE_FILES_sha> --request <request>
```

Use exclusive standard-out/stderr transport and preserve dispatch-terminal.json and keeper-outcome.json. An absent or incomplete keeper receipt needs separate read-only reconciliation. Do not rerun run for that scope.
