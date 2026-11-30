# Style18 step 16 and 17 paired owner

The renderer derives two independently owned one-card scopes from the exact resume10 v2 owner and compute entry. It binds the published science render (3056e1896, manifest 01553d2d…), original v2 source manifest (b42c4f00…), historical .3643/.3644 and .3650/.3651 terminal identities, and original CP10. Both scopes use the original f13r2n07 route under 1103606. V2 private MIOpen/HOME, DTK mounts, Slurm resources, shared lock, boot/8 PCI/device inventory, deadlines and independent post remain in use. Current resource availability requires real checks.

Prepare immutable arm namespaces with fresh root-selected UUIDs:

    python -I -S -B render.py --science <exact-01553d2d-render> --out <new-path> --pair-id <UUID32> --continuous-request <UUID32> --resume10-request <UUID32>
    python -I -S -B check_local.py

Use both rendered label directories as individual target R/incoming children. Install exact bytes with a new mode 0700 namespace per arm. The emitted PAIR.json pins both arm manifests. Each arm needs a fresh private root-start.json with request, pair_id, pair_arm, peer_request, source_manifest_SHA256, parent 1103606, node f13r2n07, explicit root_GPU_GO, root_sole_owner, ordinary_exclusion_until_independent_post, and sent_epoch no more than 30 seconds old. It carries original_full_read_SHA256 (bf9140d…), prior_terminal_SHA256 (956f3ccf…) and prior_miopen_cause_SHA256 (83ac2df7…).

    /usr/local/python3.12/bin/python3 -I -S -B <exact-arm-stage>/owner.py --source-sha <arm-manifest-SHA256> --root-start-sha <root-start.json-SHA256>

The HOST owner retains the shared lock through pre and launch admission. A fresh zero-GRES pre and two scheduler views must pass. The numbered compute entry revalidates the grant, step/cgroup, exact Slurm role/label/TRES, boot and physical inventory before one guest exec. The guest runs continuous (25 updates) or resume10 (15 updates) into its own matching work-once arm directory. The owner does not signal existing standby jobs. Reconcile an attempted or unknown scope through its own original artifacts.

The owner automatically invokes the independent reader after the post. If that read was never attempted and the original terminal files are available, the same dedicated single-write reader is:

    /usr/local/python3.12/bin/python3 -I -S -B <exact-arm-stage>/device_entry.py independent-terminal --source-sha <arm-manifest-SHA256> --post-sha <post.json-SHA256>

After both independently read receipts, invoke join.py with terminal_guard.py as a sibling:

    /usr/local/python3.12/bin/python3 -I -S -B join.py --plan <PAIR.json> --plan-sha <pair-plan-SHA256> --stage-root <R/incoming> --original <canonical-original-results> --continuous-terminal-sha <independent-terminal-SHA256> --resume10-terminal-sha <independent-terminal-SHA256> --output <fresh-private-result.json>

The join reopens both staged manifests and terminal, admission, post and worker bytes. It requires four distinct numbered steps, nonoverlapping GPU-to-post intervals, same boot and eight PCI inventory, and the same assigned PCI. Missing worker evidence remains unknown. The science comparator runs only after both complete 25+15 results and independently clean posts. Private checkpoints and original raw noise remain on target.
