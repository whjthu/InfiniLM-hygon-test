# HY Motion B10 native first update

The worker calls the qualified GenCUDA HY Motion backend with the frozen B10 128-frame cache and one positive-LR optimizer step. Only the official pipeline weight-loading call is projected. The worker writes that exact Python projection in its private scope so the GenCUDA checkpoint records the actual source hash. Publisher loading uses a read-only, SHA256-checked checkpoint and restricted deserialization. Training-side checkpoint reopening uses the existing GenCUDA implementation.

The original A100 recipe supplies seed, optimizer, LoRA scope and checkpointing policy. With the B10 data, this single step diagnoses the target train path. The result is a checkpoint and an adapter for independent readback. It does not qualify A100 throughput, recovery, or domain effect.

The worker requires an exact, separately provisioned Slurm step on f13r1n14 with one visible device. Host mounts, physical admission, independent post and dispatch are outside this worker. Do not count it as ready before those checks are connected.
