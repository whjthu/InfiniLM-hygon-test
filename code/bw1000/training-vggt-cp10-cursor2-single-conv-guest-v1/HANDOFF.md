# VGGT .6379 native patch convolution diagnostic

Use a fresh owned n01 single-DCU diagnostic scope after the original .6380 clean post, with the original DTK runtime and staged VGGT 17-file package from .6379. The two original arms both reached the patch embedding convolution. Their original GPU and post and outcome stay sealed. This scope plans one convolution, zero optimizer updates and zero checkpoints.

The existing n01 owner path in `training-vggt-cp10-step11-n01-owner-v1/host.py` can be adapted in a fresh scope. Use its exact 8-PCI, pre/post, source and actual HIP assignment logic, and retain the current 1 DCU, 4 CPU and 64 GiB allocation, shared lock and timeout. Keep the original Apptainer bindings, including original `/step11-source`, `/reference`, `/training-runtime`, `/pilot/data`, `/pilot/framework`, `/weights`, and `/vggt-source`. Add just this exact source package at `/vggt-conv-diagnostic:ro` as a new read-only bind and use the new scope's output and assignment. Replace the pair worker arguments with this guest call. No MIOpen knobs or per-user mount policy change in this baseline diagnosis.

    python3 -B -u /vggt-conv-diagnostic/guest.py run --request <new-business-uuid> --placement /gate/assignment.json --placement-sha <new-gate-sha> --output /output/vggt-cp10-step11-<new-business-uuid>

The diagnostic validates exact original CP10 bytes and the native restored boundary, selects cursor 2 by the original step-11 code and keeps its real batch and BF16 autocast path. It admits only the actual pinned upstream PatchEmbed.forward call through its native Conv2d projection. The worker writes the actual tensor shapes, strides, dtypes, layout and Conv2d parameters, PCI, Torch source identity and MIOpen/runtime mount observations to `conv-intent.json` before entering that single native convolution. It calls the unchanged bound method with the same object, synchronizes, then aborts the rest of the model forward. The derived native function excludes loss, backward, optimizer zero_grad, optimizer.step and checkpoint production. The original optimizer construction and CP10 restore run as required to preserve the checkpoint contract.

Retain `scope.json`, `restored.json`, `conv-intent.json` and `conv-result.json` when present, together with the actual numbered terminal and independent device post. Exit 0 requires successful convolution and synchronization. A native error, synchronization error or deadline has a distinct status. An intent with no result remains uncertain without an original reconciliation. Ambient library evidence is a bounded mapping and same-device/inode projection plus mount metadata, with explicit unavailable values. The result does not infer MIOpen filesystem or kernel root cause.

Local source check uses the existing exact backend. It compiles the derived body but loads no Torch or model.

    python -B guest.py verify-source --backend <checkout>/local-only/training-vggt-domain-eight-pairs25-v1/delta/backends/vggt_training.py
    python -B test_local.py

The local boundary fixtures verify exact native source selection, absence of optimizer/backward calls in the runtime function, intent before call, exact object identity, synchronization and refusal of a second call. Target live provider and new owner/gpu authority remain required.
