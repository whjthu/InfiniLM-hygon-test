# HunyuanVideo T09 CP22 paired owner

This owner derives from the exact approved .6309 package manifest `6ad84872c34c52fb987465678c5c903dd825e530e66572912e3af67e6227d4ac`. It adds the already reviewed CP22 guest manifest `f80c9cfadf715dd8f15cf41f7a9bb1df54e7802439ed359b1273acfbc2090b2e` and the exact 1126-byte .6311 stdout. Native controller, phase argv and local launch helper are byte-identical to .6309. Only the associated production observation, claim, route authority and result bridge change.

## Source review and staging

From the checkout use the real local packages below with a fresh business UUID and new output directory.

    python -B render.py --request <fresh-business-uuid> --base <checkout>/local-only/training-hunyuanvideo-t09-cp21-pair-5fa3146bb23d-approved-nfs54 --guest <checkout>/local-only/hunyuanvideo-t09-cp22-paired-v1-rendered --original-cpu <checkout>/local-only/hunyuanvideo-t09-cp22-paired-v1-ancestry/original-6311-stdout-byte-identical.json --out <review-dir>

The review emits a disabled 38-member flat runtime. Root can publish a separately approved copy of its `CLAIM.json` by setting GPU_GO, root_GO and training_GO true and the state to SOLE_ROOT_AFTER_FRESH_N13_CP22_PAIR_PLACEMENT. Keep every other claim field. Render the operative package to a different local directory with `--claim <published-exact-claim-bytes>`. Never stage the disabled review directory into the real target namespace.

Use `stage.py wire --package <operative-dir> --request <business-uuid> --publication <verified-commit> --transport-request <distinct-transport-uuid> --out <new-wire-dir>` locally to produce program.py and data.json. Pass their exact bytes and the transport UUID to the existing `tools/run_hygon_bound_payload.py::send` with a fresh one-use send token. The framed length is checked against its existing cap. The equivalent staged-program HOST CLI is as follows.

    /usr/local/python3.12/bin/python3 -I -S -B <stage.py> stage --request <business-uuid> --publication <verified-commit> --manifest-sha <operative-manifest-sha> --claim-sha <operative-claim-sha>

The canonical target is `R/results/training-hunyuanvideo-t09-cp22-pair-<uuid[:12]>/src`. The stage validates source bytes and a fresh read-only accounting census, creates the namespace exclusively and writes independent on-site source readback. No pre, GPU or post step is submitted in stage. Reconcile an absent reply from the original stage intent and receipt under that same namespace, without staging again.

## Existing launch and independent readback

Use the original `launch.prepare(publication, stub, package)` and its normal ROOT transport with a new real n13 route, authority and bounded epoch. Keep original stub fields `publication`, `request_id`, `parent`, `node`, `scope_is_new`, `manifest_SHA256`, `preflight_SHA256`, `authority_SHA256`, `route_SHA256`, `windows_roundtrip` and `epoch`. The private authority now uses `cp22_paired_diagnostic_GO: true`, `original_CP21_CPU_stdout_SHA256: 538a0665dd9a6adcd654e3f385f748009769bc784246740984efad392649d77c` and `cp22_guest_manifest_SHA256: f80c9cfadf715dd8f15cf41f7a9bb1df54e7802439ed359b1273acfbc2090b2e`. The exact prior .3616, model mount evidence, asset binding and other original fresh authority fields still apply.

The target uses parent 1103606 and node f13r3n13, one DCU, 8 CPUs, 128000 MiB, up to 1200 GPU seconds within 1440 total. Verify current n13 placement and protected exclusion, physical pre/post, model NFS custody and the inherited login/execution mount gates. The guest requires decimal single-device Slurm and CUDA selectors inside the actual bounded step. The previous source read alone established no selector or live n13 authority. The original path verifies 393 read-only source members and privately bound MIOpen before the forward. The CP22 bridge records the actual first and second forward returns in the respective arm from the same production model.

After the first original owner outcome, independently invoke the unchanged readback command shape.

    /usr/local/python3.12/bin/python3 -B <RUN>/src/read_terminal.py --epoch <original-epoch> --source-manifest-sha256 <operative-manifest-sha> --preflight-sha256 <original-preflight-sha> --output <RUN>/independent-terminal.json

The adapter preserves the original physical post evidence and carries exact UTC nine-column GPU and post rows for the CP22 reader. Missing or uncertain arms preserve the two-update denominator. Only after successful independent post, use a distinct same-image n13 0-GRES step with masked CUDA, HIP and ROCR, DTK runtime, and the project, new RUN outputs and source mounted read-only. Use 2 CPUs and 8 GiB as in .6311 and independently reconcile the new reader terminal.

    python3 -B <RUN>/src/read_cp22.py --request <business-uuid> --terminal-sha <independent-terminal-sha> --original-cpu-stdout <RUN>/src/original-6311-stdout.json

Unknown GPU execution must be reconciled at the original request. No claim of domain quality, device restores by the CPU reader, or pipeline readiness follows from the local render.
