# Gemma CP20 to 21 keeper v3

The standalone cold-cache zero-GRES proof is actual 1103606.5358 C0, 19 seconds, 800/800 native input rows. The keeper independently reads its original 5049-byte result (SHA256 269c727018cd533fe2b0a419ae756a7a427bae37c0d65fb718d5f1c259ea1685) and exact nine-column accounting. It separately preserves .5293, .5349 and clean .5350. The original corrected .851 CP20 proof and all 14 checkpoint members are inherited. There are no body transfers or launch actions in prepare.py.

    python -I -S -B prepare.py render-worker --output /new/local/source-only/owner
    python -I -S -B prepare.py plan --request "$new_32_hex" --port "$new_port" --light "$installed_light" --context "$installed_context"

The renderer is byte-for-byte the frozen cold-cache-v2 renderer. Its output manifest SHA256 is b6f2fb0f55f937a10c13cf2d4465659d5c90d421a932e33cf2eaa6b10633703b. Stage it under R/incoming/training-gemma-usgs72-resume21-owner-stage-<request>/owner, run the real 2CPU/8192 MiB/0GRES stage with the rendered command, and independently bind numbered C0 and its new stage SHA. Use the same readonly correction and original mounts as owner-v2. Run the login-only static mount preflight before any holder release and seal its receipt in the new stage. The port must be new, including different from the sealed .5349 stage port. The plan output intentionally leaves all actual authority, stage, and incumbent fields absent or null.

## Current incumbent and one live attempt

The latest evidenced standby was 1103606.5353 training80-dcu-standby-ee25521c7f1a-f13r1n12. It is neither asserted current nor released. Observe the real live current owner shortly before release and independently bind its expected owner, worker receipt, recent exact RUNNING row, PID/startticks/boot/PCI and authenticated readback. Use only the exact .5353 if still current or a newer independently verified current holder. Do not replay .5291. Root owns any holder decision and independent original terminal/physical post. This keeper never signals incumbents.

The scope JSON is private mode0600 with request, port, stage_SHA256, stage_row (exact nine UTC columns) and preflight_SHA256. Use v2 ordinary exclusion, grant/placement, shared lock, actual stage and post schemas. The v3 grant additionally requires port, cold_cache_5358_SHA256, bound_holder_step, holder_owner_SHA256, holder_worker_SHA256, and holder_live_witness_SHA256. The release file additionally carries holder_observed_running_row, holder_observed_epoch, holder_worker_SHA256 and holder_live_witness_SHA256. These are values from actual independent evidence. Original RUNNING and terminal strongly agree on handle/name/start/node/TRES and the evidence cannot be older than 300 seconds at admission. Current grant's existing freshness remains at most 65 seconds. Live holder evidence is verified externally by the authorized root carrier and bound by its actual SHA. No placeholder claims are consumed by the keeper.

    /usr/local/python3.12/bin/python3 -I -S -B /approved/keeper/keeper.py start --base "$original_supervisor" --manifest-sha "$keeper_sha" --scope-file "$scope" --scope-sha "$scope_sha" --grant "$grant" --grant-sha "$grant_sha" --release "$release"

The original eight-card render and unique worker are used. The original CP20, 64 CPU/224000 MiB GPU geometry, GA4/by1/8 ranks, 32 forwards, and one diagnostic update remain exactly preserved. A separate native receipt proves the private cache was configured before exec. The keeper holds the already shared lock through actual independent post and performs no separate job scheduling outside the existing once-only contract. Ensure ROOT covers outer custodial cleanup.

    /usr/local/python3.12/bin/python3 -I -S -B /approved/keeper/keeper.py terminal --base "$original_supervisor" --manifest-sha "$keeper_sha" --scope-file "$scope" --scope-sha "$scope_sha" --outcome-sha "$keeper_outcome_sha"

Independent success checks the separate cache receipt, original eight rank witnesses, one update, and exact actual process/device clearance. Zero-GRES cache qualification does not prove multi-rank cache or restored math; those remain target outcomes. No model READY, reproducibility or recovery qualification derives from this source-only work.
