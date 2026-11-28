# Gemma USGS CP20 to update 21 diagnostic

The four local commands stage original inputs, render the existing native step, run inside that exact allocated step, and independently read the terminal result. The package never submits a job. Original 1194900.851 and .860 are historical. This revision leaves the original source, checkpoint, view and outcomes in place. The contemplated new node is f13r1n12 in parent 1103606.

## Source and zero-GRES stage

Install the flat package in a new private source directory and verify each member using SOURCE_FILES.json. Supply its externally reviewed SHA256 in every invocation. Install the separately pinned light witness package and make the pinned forward-context source available read-only. The original MiniCPM forward-entry-state CPU source contains that file at framework/vlm/runtime/forward_context_state.py and its required SHA256 is df412bb2982914fb47705a7a90b4a0bf340e6e5551595e754caa474eee6eed76.

Choose a new random 32-hex request, an unused port in 20000–60999 different from 29932, and an absent result root. The resource keeper owns a dedicated 2CPU/8192MiB zero-GRES stage with the label gemma-usgs72-resume21-<first12>-stage, exact UTC numbered accounting, and an outside timeout above the internal source budget. Use the original DTK image without --rocm in this CPU stage, with /opt/dtk/env.sh and PYTHONPATH=/minicpm-transformers:/swift-runtime/site. Set CUDA_VISIBLE_DEVICES, HIP_VISIBLE_DEVICES and ROCR_VISIBLE_DEVICES to -1. Use the runtime aliases rendered in gpu-argv. Mount the original .851 root, its original source root, original model root, train/media leaf, installed owner source, light source and context file read-only. Mount writable only the private new output scope and its parent as needed for exclusive creation. The original root is needed in this phase to rehash the 396 framework members and 14 CP20 members. No Torch or model deserialization takes place in the stage.

```sh
python3 -B /approved/owner/owner.py stage --request "$request" --port "$port" \
  --manifest-sha "$manifest_pin" --light "$light_dir" --context "$context_file" --budget 150
```

The result scope is R/results/training-gemma-usgs72-resume21-light-<request>. The stage writes stage/complete.json and four other bound stage documents. It compares original model/media inode, size, mtime and ctime to the .851 stable original read. It streams and rehashes CP20 all 14 for this scope. The original full checkpoint bytes stay read-only throughout.

## One GPU step through the existing resource keeper

Hold the existing R/results/.training80-dcu-standby.lock and obtain actual latest holder terminal, independent release and both live scheduler views with ordinary exclusion. Keep the lock through exclusive start intent and observation of the new numbered GPU step. Capture a fresh complete HOST snapshot/port proof on f13r1n12 under the same lock. Use the current qualified original snapshot producers rather than historical labels or a prior pre. The pre and independent post each have 2CPU/8192MiB/0GRES. Use one GPU step only, one task, 64CPU/224000MiB/8 DCUs. The parent keeper owns process groups/cgroups, PID/starttick registry, bounded timeout, cleanup and exact accounting. The guest requires its actual numbered cgroup, fresh same-boot physical pre and eight matching PCI devices from the real HIP runtime.

Create authority/ under the new result scope. Place authority/pre.json and authority/run.json there exclusively. The pre document uses the existing qualified complete HOST snapshot schema plus request_id, phase pre, master_port and master_port_available. The run document takes request, parent, node, label without phase suffix, port, stage_SHA256, source_manifest_SHA256, pre_SHA256, holder_release_SHA256, boot_id, pci, root_GO true, ordinary_excluded true, epoch, native_deadline and deadline. Confirm all referenced evidence before writing these documents. The enclosing deadline is at most 2400 seconds and reserves at least 120 seconds after the native deadline. The GPU pre cannot be older than 45 seconds as measured on the compute node. Write and retain an exclusive owner dispatch intent independently.

```sh
python3 -I -S -B /approved/owner/owner.py gpu-argv --request "$request" \
  --authority "$run" --authority-sha "$run_pin" --pre "$pre" --pre-sha "$pre_pin"
```

Pass only exec_argv as the existing keeper's explicit allocated executable argv, using the returned node, label and resources. Expect the worker to verify the effective read-only mounts before entry. The stage and worker must see the same published sources and current DTK runtime. The model and original training media are only mounted read-only. The GPU worker creates one exclusive short /tmp/g21-<first12> with a scope marker and leaves all generated state and failure evidence owned by this request. The keeper must include the scratch lifecycle in independent cleanup evidence and preserve unknown residue. The original unified Swift process remains responsible for the actual eight ranks, native AdamW/RNG restore and data skip 80. The published callback stops after step 21 using native Trainer control. It does not save CP21 or enable the 16 GiB forward-entry reader.

## Independent terminal

The keeper reaps owned processes, runs a new zero-GRES complete HOST post with same boot, PCI, scope and port, then supplies the stage/pre/gpu/post rows in a JSON array of four nine-column Slurm rows. Generate accounting with TZ=UTC, using JobIDRaw,JobName,State,ExitCode,ElapsedRaw,NodeList,AllocTRES,Start,End. Phase labels suffix the base label with -stage, -pre, -gpu and -post. Post must record owned_processes_remaining empty, owned_registry_present true, and held_reaped true. Bound and retain the original terminal/logs independently when the native diagnostic fails, as terminal.json is a success receipt.

```sh
python3 -I -S -B /approved/owner/owner.py terminal --request "$request" \
  --authority "$run" --authority-sha "$run_pin" --pre "$pre" --pre-sha "$pre_pin" \
  --post "$post" --post-sha "$post_pin" --rows "$rows" --rows-sha "$rows_pin"
```

Completion is one actual update, 32 forwards, 8 native RNG restores and two lightweight first-forward receipts. It leaves continuous-tail equivalence and recovery qualification open.
