# VGGT CP10→11 n01 owner

The renderer verifies the exact .3493 ancestor and published CP11 pair manifests and creates 17 runtime members. The original scheduler budget, shared standby lock handoff, asset verification and physical snapshot stay in the execution path. The seven earlier history predicates and all three .3492/.3493/.3494 roles are rechecked. New training is restricted to 1103606/f13r1n01.

```sh
python -I -S -B render.py --out "$FRESH_LOCAL_RUNTIME"
```

Stage the generated tree plus manifest through the bound transport. On HOST run the disabled asset stage with the new request.

```sh
/usr/local/python3.12/bin/python3 -I -S -B "$UPLOADED/host.py" stage --request "$REQUEST" --manifest-sha "$MF"
```

This checks 65 training data files, 396 framework source pins, 69 upstream source members, the qualified model stat and the entire original CP10 byte digest. No scheduler step is necessary. The result root is `$R/results/vggt-cp10-step11-n01-$PREFIX`, where PREFIX is the first 12 request characters. The stage returns its own SHA256 and stays disabled.

After root handoff, supply `release.json` with `request,node,parent,row,pci,boot,source_SHA256,owned_worker_returned,independent_clean_post`. The row is the exact nine-column UTC .6342 completed 0:0 n01 8-DCU standby. The boot and eight sorted PCI addresses must come from the independent physical release. The new authority supplies `request,node,parent,root_GO,ordinary_exclusion_until_post,port,issued_epoch,valid_through_epoch,stage_SHA256,source_manifest_SHA256,release_SHA256`. Issue within 60 seconds of locked admission. The parent must cover the planned deadline. The owner has no external holder signal path.

```sh
/usr/local/python3.12/bin/python3 -I -S -B "$STAGED/host.py" start --request "$REQUEST" --manifest-sha "$MF" --stage-sha "$STAGE_SHA" --authority "$AUTH" --authority-sha "$AUTH_SHA" --release "$RELEASE" --release-sha "$RELEASE_SHA"
/usr/local/python3.12/bin/python3 -I -S -B "$STAGED/host.py" readback --request "$REQUEST" --manifest-sha "$MF" --outcome-sha "$OUTCOME_SHA"
```

The GPU role uses one DCU, four CPU and 64 GiB. Separate pre/post roles each use two CPU, 2 GiB and zero GRES. The driver checks the current numbered GPU and its single visible HIP/KFD PCI, creates a private assignment and mounts it read-only into the already-published pair worker. The two subprocesses share this single numbered step. An unknown GPU launch requires reconciliation.

After independent clean post, the owner prepares a separate zero-GRES CP11 reader command with a different request.

```sh
/usr/local/python3.12/bin/python3 -I -S -B "$STAGED/host.py" cpu-command --request "$REQUEST" --manifest-sha "$MF" --outcome-sha "$OUTCOME_SHA" --cpu-request "$CPU_REQUEST"
```

Root verifies fresh CPU admission, invokes the returned argv once and joins its numbered terminal and reader output independently. The CPU reader uses four CPU, 48 GiB and four minutes. It requires the retained pair result and exact GPU/post readback. The checkpoints stay on target.
