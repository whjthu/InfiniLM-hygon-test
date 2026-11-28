# HunyuanVideo .4560 CP25 reload under one allocated DCU

The original .4567 run remains FAILED. It proved CPU materialization of 1,793 original BF16 tensors and compared 216 copied LoRA values, then rejected its own device descriptors. The independent zero-GRES .4574 prefix first observed a read-write /dev/kfd character descriptor after PEFT import. Its fdinfo lacked an optional inode field. Static .4626 verified the original image's PEFT sources without importing them. Neither receipt establishes exclusive ownership of a physical card.

This scope keeps the native transformer constructor, 16,653,216,320-byte BF16 inventory, checkpoint wrappers, rank-4 LoRA registration, page residency, exact adapter byte pin and exact 216-name/value comparison. The adapter file SHA is 2436d2a23b0a9415f9f8893e261008846afe37b8185dade67ce7b1fc65e02b76 and the native named SHA is bd9dfa706ee5dca1d4732caebada76d0cdb0a14094d5487acee52634d3b60221. All model and adapter tensors remain on CPU. Original input, source, framework and compatibility mounts are reused. The only accelerator API calls are the already qualified HIP runtime count and PCI query, followed by read-only assigned KFD topology. The code performs no model forward, generation, optimizer update or export.

## Render and bind

Use `python -B render.py --output <new-directory>` from this source directory. It verifies the original V3 CPU reload worker and HOST, and the .4560 HIP and KFD helpers byte for byte. The emitted SOURCE.json contains six runtime members. Stage those and SOURCE.json into the newly created 0700 `R/incoming/t09-abo-4560-single-dcu-reload-v1-<request>/src`. R is `/public/home/aclsylqidf/hygon-inference-refactor-20261014`. Create 0700 siblings home, tmp and var-tmp and preserve all original RO sources. Root owns publication, actual preflight, reservation, once-only request and the independent post. Root retains the shared standby lock until authoritative new numbered step visibility or exact reconciliation. Do not cancel or replace unrelated holders.

Create exclusive GPU_INTENT.json in the scope root with `request,label,manifest_SHA256,root_GPU_GO,resources,issued_epoch,preflight_SHA256`. The label is `t09-abo-4560-single-dcu-reload-v1-<first12ofrequest>`, resource document `{"CPU":8,"memory_MiB":64000,"DCU":1}`. The independently acquired preflight must show the node free for this request and capture the boot and eight PCI identities. Consume this intent at most once.

The compute command for the root owner, after qualification, is

```text
srun --jobid=1103606 --job-name=<label> --exact --immediate=5 --nodes=1 --ntasks=1 --nodelist=f13r3n14 --cpus-per-task=8 --mem=64000M --gres=dcu:1 --time=00:08:00 --kill-on-bad-exit=1 /usr/local/python3.12/bin/python3 -B <scope>/src/compute.py compute --request <request> --manifest <rendered SOURCE.json SHA256> --intent-sha <GPU_INTENT.json SHA256>
```

Its private awaiting-assignment.json marker is written after checking the exact numbered step, live controller TRES and cgroup, plus untouched numeric singleton visibility. Root may supply its independently obtained actual mapping within 35 seconds and the 65-second authorization. This integration requires a normal permitted route to verify the effective single-device kernel rules and the configured Slurm index-to-device mapping for that exact cgroup. Neither one numeric selector nor HIP's own PCI query proves those independently. No trusted current mapping has been established in the input evidence.

Write the following three files exclusively. Publish the SHA marker last, using a complete atomic publication. The sidecar holds just the lowercase hex SHA with an optional newline.

- ASSIGNMENT-EVIDENCE.json carries `request,step,node,boot_id,index,pci,render,allowed_GPU_PCIs,effective_kernel_rule_verified,configured_scheduler_mapping_verified` and cites its actual root observations. It must show exactly the allocated physical PCI in allowed_GPU_PCIs. A non-readable cgroup ruleset or missing configured GRES File mapping stops qualification.
- ASSIGNMENT.json carries `request,step,node,boot_id,index,pci,render,kernel_device_rules_verified,configured_gres_binding_verified,independent_evidence_SHA256,observed_epoch,same_boot_clean_preflight_SHA256,intent_SHA256`.
- ASSIGNMENT.SHA256 pins ASSIGNMENT.json.

The worker verifies the mount/device identity and same-step data before any accelerator initialization. It checks the untouched HIP-visible singleton PCI against the independently allocated PCI. It collects process-owned KFD and DRM snapshots at the provider boundaries and after native CPU reload. KFD is the shared driver device, so this FD does not on its own identify any PCI. DRM accepts only the assigned render character device. A missing fdinfo inode is handled explicitly and an existing mismatched inode still fails. Snapshots do not prove unobserved transient opens. KFD observation and true singleton PCI qualification are separately required.

After terminal GPU accounting, execute the existing separate zero-GRES physical post using the new `<label>-post` and unchanged 1 CPU / 1 GiB / no GRES. Root independently normalizes it to `independent-post.json` with `request,worker_step,step,boot_id,pci,kfd_holder_count,full_fd_inventory_performed`; compare all eight PCI and boot to the original preflight during normalization. Run `python3 -B <scope>/src/compute.py read-terminal --request <request> --manifest <source SHA> --post-sha <post SHA>`. The reader preserves failed actual accounting and needs true independent clean post for any qualification. Its output never authorizes blind generation. Unknown accounting requires reconciling the original step and scope.

## Evidence

- specialized-hunyuanvideo-abo-4567-native-adapter-readback-terminal-device-guard-fail.json — 709ba4cdfe00870a2244c7ed6bf3ce3ba5ae3d1d6bdaa68ede35ea542b760c0c
- specialized-hunyuanvideo-4574-peft-import-first-kfd-descriptor-zero-gres.json — 9db02f9494e37a4b81fb24b6922e531e5eea44475fe786491daea8c4fba038e1
- specialized-hunyuanvideo-4626-same-image-peft-static-provider-binding.json — 50b9f763ef357c7894969d1ba1cbf99e38bd548e4c8bf7e4ee8d17342d11edf0
