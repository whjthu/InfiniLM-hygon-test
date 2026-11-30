# One-shot VGGT n01 handoff

This bridge uses the untouched, already staged VGGT owner. It binds business UUID 4883bbfb172f47688fd9f7bdf1f15897, disabled stage SHA d16e58ae17cfbc19ba0aac62d0efe11af0cf2f3fd851a3bf298fc34a80240d49, and runtime manifest SHA f8377267a261d6fe5a5071aac4324f96a6e392395632a3e9e7e8bbf3281f09bc. Fresh UTC accounting must exactly reproduce .6372 before any handoff.

Publish a new claim containing the exact bindings below. Supply the new claim’s publication commit and actual SHA. Root must separately reconcile the ordinary exclusion through post and prove no earlier intent or owner role exists.

```json
{
  "request": "4883bbfb172f47688fd9f7bdf1f15897",
  "parent": "1103606",
  "node": "f13r1n01",
  "standby_request": "315e386e175a443f878d077a70f9b0bb",
  "standby_step": "1103606.6342",
  "stage_SHA256": "d16e58ae17cfbc19ba0aac62d0efe11af0cf2f3fd851a3bf298fc34a80240d49",
  "runtime_manifest_SHA256": "f8377267a261d6fe5a5071aac4324f96a6e392395632a3e9e7e8bbf3281f09bc",
  "stage_row": ["1103606.6372", "vggt-cp10-step11-n01-4883bbfb172f-stage", "COMPLETED", "0:0", "7", "f13r1n01", "cpu=2,mem=4G,node=1", "2026-11-30T22:30:21", "2026-11-30T22:30:28"],
  "ordinary_excluded_until_post": true,
  "owner_GO": true,
  "port": 44301,
  "release_mode": "OWNED_TERM_ALLOWED",
  "holder_SHA256": {
    "expected.json": "2a20f791ebcd343152f4e72673f7030cfa18c9ea3be76ce64831b4cd6dd1300a",
    "submit.json": "d7f9cde97ffca9cea856300a28fa9b329605cb544402df0ccb6483987c2a224a",
    "worker.json": "e40a19913eb3dc6b3eaa9a5c68698321093738d775e18e7d8324d71d0dc0823a"
  }
}
```

Choose `NATURAL_ONLY` if the new claim authorizes only natural return. A running holder in that mode refuses. In the authorized TERM mode, the already verified guard from the SDXL/HY handoff checks the exact exclusive controller/queue placement and all eight fresh BF16 standby card witnesses. It exclusively writes TERM intent before contacting Slurm and requires both owned WORKER_RETURNED and exact Slurm C0. The subsequent independent n01 probe uses 0 GRES, 2 CPUs, 4 GiB, one minute and the same previously qualified VGGT HOST PCI/KFD/FD/cgroup observer plus actual port binding. This has a distinct label and must have its exact completed UTC row before the bridge issues authority.

```sh
/usr/local/python3.12/bin/python3 -I -S -B "$BRIDGE/handoff.py" verify-claim --claim "$CLAIM" --claim-sha "$CLAIM_SHA" --publication "$CLAIM_PUBLICATION" --guard "$SDXL_GUARD"
/usr/local/python3.12/bin/python3 -I -S -B "$BRIDGE/handoff.py" handoff --claim "$CLAIM" --claim-sha "$CLAIM_SHA" --publication "$CLAIM_PUBLICATION" --guard "$SDXL_GUARD"
```

Set SDXL_GUARD to the canonical deployed bytes of `code/bw1000/training-sdxl-ratchet-cp1-to3-owner-v3/handoff.py` pinned to af9ecf3353272334289024dc615a63802181531fcb70086f92a78f4ba6d7907c. The bridge takes the qualified shared flock for release checks, physical observation and durable owner intent, then releases it before the untouched owner acquires it for its own independently checked admission. If placement changes in that gap, the owner refuses. The exclusion remains required until post. The owner owns GPU launch, deadline, post and CPU reader admission flow. The bridge returns the actual login owner PID/startticks when available. Any absent reply or identity becomes an original-attempt reconciliation, including the cases where only intent or TERM evidence landed. A new transport ID does not permit a repeat or fresh stage.

Bridge receipts live under `R/results/vggt-cp10-step11-n01-handoff-4883bbfb172f47688fd9f7bdf1f15897`. Original owner receipts live under `R/results/vggt-cp10-step11-n01-4883bbfb172f`. The original owner’s readback and cpu-command in its HANDOFF remain the normal independent terminal/CP11 path.

The .6372 role only verified source and selected assets. It did not execute the GPU-time DTK/Apptainer provider, the one-card PCI/KFD path, or the two native updates. The owner binds HOST /opt/hyhal as in the published predecessor. Current n01 usability of that container mount is a separate environment check if root has no fresh readback.
