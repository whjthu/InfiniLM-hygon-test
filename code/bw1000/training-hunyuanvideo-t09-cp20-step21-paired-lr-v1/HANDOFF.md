# HunyuanVideo Muon step 21 paired learning-rate diagnostic

The exact start is the .794 continuous CP20, 7,479,771 bytes with SHA256 53f89e26678ff2853d2c8d7482ba63d80c6ec2c1a28e8f0881856e2c29ce3331. The corrected .828/.830 comparison binds that CP20, the original 1–25 step log and the exact CP25. The archive has per-step loss and preclip gradient norm. The historical step-21 adapter delta is unavailable. The separate .1401 scope has profile observations for steps 6 and 7 and supplies no start artifact.

The standard native loader runs once. Before each arm the original provider restores and checks the same trainable tensors, buffers, training modes, named Muon state and CPU/device RNG. Both arms execute the original step-21 forward, backward and gradient clip. The pair requires exact historical loss and preclip gradient norm, equal hashes of actual operands and clipped gradients, equal restored and ending RNG, and two finite positive parameter changes. Half rate reaches only the single native Muon invocation. The original group rates are restored before native checkpoint production. The 5+20 checkpoint contract remains 25 steps. Each experimental CP21 has a distinct dependency identity.

Check source and historical evidence locally using the original backend under local-only/common-training-zimage-native-recovery-v1/worktree/generation/src/gencuda/backends/:

    python -I -S -B derive.py verify-local --backend <exact-2331d0fa-backend>
    python -I -S -B check_local.py

For actual execution, retain the normal qualified one-DCU worker's model/cache/source binds, runtime, boot/PCI/KFD/device gate, exclusive attempt and independent post. Reopen original .794 independent terminal, CP20 and steps.ndjson under the original run and verify their read-only mounts. The source requires the original common framework including the exact CLI and b9ed0e8a checkpoint provider. The provider must accept the original CP20 dependency identity in the actual running environment. Use a fresh labeled scope and current placement.

The worker replaces only the original common CLI invocation after its normal live admission. Arguments after -- are the original common resume route beginning with T09.sft, with a fresh private output directory and the original --resume-from-checkpoint path.

    python3 -B /experiment/derive.py run --authorization <read-only-owner-grant.json> --authorization-sha <exact-SHA256> -- T09.sft <original-common-resume-arguments>

The owner grant binds the actual numbered step and node, a fresh 32-hex request, root_GO=true and GPU_GO=true, exact common_native_argv, and an implementation dictionary containing SHA fields for pair.py, derive.py, original_backend, instrumented_body, original_830 and distinct_1401. The entry verifies the read-only grant, matching step cgroup and single numeric device selector. The standard owner still supplies independent physical assignment and site authorization. Each arm writes its intent and observed result or failure separately under step21-paired/. A successful native reopen is same-process evidence; independent target readback of each CP21 remains a separate operation.
