# T09 same-step single-DCU assignment observer v2

This is a HOST-side alternate entry for the existing frozen single-dcu-reload-v1 compute worker. It does not modify its source manifest or any historical scope. The observer contains no HIP import or device-open operation. Its own child is the original compute entry in the same Slurm step and waits for the three assignment artifacts.

The original GPU step 1103606.5419 failed before creating its compute child. The exact 90,705-byte gres.conf includes Cores on all eight applicable Hygon records, independently observed with zero DCUs in step 1103606.5446. This revision validates those eight exact affinity ranges in render order. The assignment receipt still requires the live numbered step, the child cgroup rules and the singleton HIP PCI. Use a new scope after an approved handoff and fresh independent preflight.

The stage still uses rendered manifest `16db134903d47f6629a1dff29dd8ef53c9218b8ffd610cf3914da971e3888ee1`. Install the observer in a separately owned read-only source directory and confirm its SHA. The old source directory stays at `R/incoming/t09-abo-4560-single-dcu-reload-v1-<request>/src`. Root retains its shared-lock, exclusive intent, actual preflight and independent post obligations from the worker handoff.

Use existing `GPU_INTENT.json` and put its referenced same-boot clean physical proof at `independent-preflight.json` in the new work directory. This proof carries the new request and actual node, boot ID, eight PCI IDs, KFD count zero and complete FD inventory. The observer's replacement srun entry is

```text
srun --jobid=1103606 --job-name=t09-abo-4560-single-dcu-reload-v1-<request-first12> --exact --immediate=5 --nodes=1 --ntasks=1 --nodelist=f13r3n14 --cpus-per-task=8 --mem=64000M --gres=dcu:1 --time=00:08:00 --kill-on-bad-exit=1 /usr/local/python3.12/bin/python3 -B <observer-source>/observe.py --request <request> --intent-sha <GPU_INTENT-SHA256>
```

The observer validates live exact TRES, the configured Slurm files relative to actual SLURM_CONF, the n14 sysfs device identities and the clean boot witness before creating its compute child. The actual child must remain the direct, unreaped same-UID PID with the same startticks and devices cgroup as first observed. The observer opens only the version-1 cgroup's `devices.list` procfs-style attribute. It compares the descriptor mount ID to the mountinfo mount, checks repeat rule bytes, and requires read/write for the assigned render and KFD. Any permission for another discovered DRM PCI stops the grant. The original .5393 all-device list is a hard reject. No device node is opened for this test.

The configured order is checked against all eight exact physical render rows, and the assigned scheduler index must agree with the single PCI independently observed in the kernel list. The effective evidence is private. The detector creates ASSIGNMENT-EVIDENCE.json and ASSIGNMENT.json with exclusive publication, then atomically publishes ASSIGNMENT.SHA256 as the final commit marker within the compute child's original 35-second window. It records controller TRES, source hashes, child PID/startticks, redacted cgroup and rule SHA, and mount ID. On partial publication or uncertainty, reconcile the original request and label, and preserve the original files.

The worker independently reconciles the resulting receipt against the physical HIP PCI and owns model reload. Root still needs the original separate clean post command and the frozen worker's terminal reader before treating reload as qualified.
