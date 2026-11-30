# Style18 same-PCI admission

Render both new arms with the same inputs as the previous owner renderer. The renderer pins the published owner v1, underlying resume10 v2, paired science manifest and the existing exact single-card HIP PCI probe. The two manifests and PAIR.json retain separate new UUIDs. Existing owner, guest mount, cgroup, UTC windows, one-shot limits and private MIOpen environment remain in force.

    python -I -S -B render.py --science <exact-01553d2d-render> --out <new-path> --pair-id <UUID32> --continuous-request <UUID32> --resume10-request <UUID32>
    python -I -S -B check_local.py

Stage both exact rendered manifests and execute continuous first, following the previous owner instructions. The continuous owner needs no prior-PCI certificate. Require the original fresh independent receipt with 25/25 updates and its independently clean post.

The resume10 root-start.json adds two fields to the existing v1 schema:

- first_source_manifest_SHA256 is the exact continuous arm SOURCE_FILES.json digest from this new pair.
- first_independent_terminal_SHA256 is the exact continuous arm work-once/independent-terminal.json digest after actual readback.

Under the existing shared lock, the second owner reopens the pinned first manifest, admission, post and worker files and validates the original first terminal against current exact Slurm accounting. The authority records that observed PCI, boot and full inventory. The second arm preserves the original independent zero-GRES pre and checks that the boot and eight PCI records match. In the already-admitted one-DCU guest, the HIP provider resolves the sole visible ordinal before the worker imports Torch or begins model operations. Only the matching physical PCI passes. The ordinary native worker confirms its PCI again before fusion.

Use the previous owner CLI unchanged. Its independent reader retains the second pretraining PCI receipt digest and status, joins it to the actual terminal and independent clean post, and records 0/15 if a durable wrong-PCI or provider rejection is observed before the worker. An absent witness with no worker remains unknown. Use the unchanged v1 pair join with the new PAIR.json digest and two exact new independent terminal receipt digests.

The Slurm command still requests one DCU with no ordinal selection. A different scheduler-assigned card is a refused second scope. This package supplies neither a mechanism to choose a particular GPU nor an automated retry. Actual scheduling, placement, authority and terminal evidence are still required.
