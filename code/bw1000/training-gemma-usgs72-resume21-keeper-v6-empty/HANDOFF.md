# Gemma CP20 to 21 natural vacancy keeper

Use the exact existing .5979 zero-GRES stage and static mount preview. The new keeper directory changes custody admission only. The deployed V5 handoff and active-holder route remain in the rendered package. This source produces no grant, makes no scheduler calls and creates no standby.

Run from the repository checkout with Python 3:

```powershell
python -B code/bw1000/training-gemma-usgs72-resume21-keeper-v6-empty/test_empty.py -v
python -B code/bw1000/training-gemma-usgs72-resume21-keeper-v6-empty/render.py --output <new-deployment-dir>
```

The deployed keeper reads the exact original stage scope JSON and SHA. The existing V5 fields for a root grant still apply. For natural vacancy set `custody_kind` to `EMPTY_AFTER_NATURAL_TERMINAL`. Bind the exact numbered original holder in `bound_holder_step`. Set `holder_release_SHA256` to the natural ticket bytes, `holder_owner_SHA256` to original expected.json, `holder_worker_SHA256` to original worker.json and `holder_terminal_SHA256` to original terminal.json. Keep `no_incumbent_signal=true` and omit `holder_live_witness_SHA256`. The existing 65-second root grant age, independent ordinary exclusion, total budget and exact role limits apply.

The private natural ticket has these fields:

| Fields | Required evidence |
| --- | --- |
| custody_kind, request, parent, node | Natural vacancy type, exact current diagnostic scope 14e39eff7c604b4ca6fa80e5e6aea8aa, 1103606 and f13r1n12 |
| stage_SHA256, preflight_SHA256 | Exact .5979 complete.json and its original login mount preview |
| standby_request, original_standby_SHA256 | Exact original standby wave and keys submission, expected, worker, terminal, from its original unmodified receipts |
| holder_row, holder_owner_SHA256, authenticated_original_holder | Exact 9-column original UTC accounting C0 with 8 DCU, SHA of original expected.json, true |
| no_incumbent_signal | Explicit root attestation true. The original worker records the same terminal state on a signal, so compare worker/returned UTC epochs and actual declared duration as well. No synthetic RUNNING row. |
| observation_request, post_row, post_physical, independent_observer | Original independent zero-GRES post after the holder. Use the earlier keeper's exact physical post format including same PCI, boot, new port 49353, full FD, no KFD holders and owner cleanup. The proof is at most 300 seconds old when selected. |
| known_zero_GRES_rows | Exact other zero-GRES rows already authenticated on this same node after this holder and before the external post. Include .5979 if numerically newer than the holder. The known archived .5976 is admitted only as an exact FAILED 2:0 zero-GRES row. Other rows require C0. |

Install all four rendered source members with their manifest. Use the previously verified V3 base inventory. The normal guest/controller command remains:

```sh
/usr/local/python3.12/bin/python3 -I -S -B <new-keeper>/keeper.py start \
  --base <frozen-base> --manifest-sha <new-keeper-manifest-sha> \
  --scope-file <original-5979-scope-file> --scope-sha <original-scope-sha> \
  --grant <fresh-private-root-grant> --grant-sha <grant-sha> --release <private-natural-ticket>
```

The route copies the exact natural ticket once into the original diagnostic authority directory. The existing independent terminal command reopens that copy and the original holder receipts. It checks original custody rows live in UTC, then validates the same three original numbered role rows, the private cache entry, and the actual eight-rank restore/update output. Same-lock numbered pre remains mandatory even with the independent upstream post. A new, missing, ambiguous or changed numbered target row fails the empty admission; the normal accounting, same boot, PCI, KFD, FD and port gates remain in place. Production admission still needs real owner, original observations, stable live target, and fresh authority.


## Vacancy with no old live PID capture

Use deployment-v6-vacancy-history. Its manifest SHA256 is
`56869a2f0f4bbe31a7269b2e84b5c18f871a867518d85a7d7cbceb463eef610c`.
The standby producer records WORKER_RETURNED on either deadline or signal. The
local original5856.py compiler checks the authenticated .5856 observation and
the actual full original worker duration. The root's explicit opt-in means no
signal was observed and the controlled route sends none.

```powershell
python -B code/bw1000/training-gemma-usgs72-resume21-keeper-v6-empty/original5856.py `
  --observation local-only/gemma-n12-last-gpu-and-original-natural-evidence-v6-3ca69456e9eb49e5bff5db33b0a98a5d.json `
  --output <new-holder-evidence.json> --no-incumbent-signal-observed
```

After a separately authorized root placement, run the extra read-only keeper
role in one actual HOST 2 CPU, 2048 MiB, zero-GRES numbered step. The step name is
gemma-resume21-vacancy- plus the first twelve digits of the new 32-hex observation
request. Set explicit UTC and standard Slurm accounting time format as for the
existing keeper:

```sh
/usr/local/python3.12/bin/python3 -I -S -B <new-keeper>/keeper.py vacancy \
  --base <frozen-base> --manifest-sha <new-keeper-manifest-sha> \
  --scope-file <original-5979-scope-file> --scope-sha <original-scope-sha> \
  --holder-evidence <holder-evidence.json> --holder-evidence-sha <holder-evidence-sha> \
  --observation <new-32-hex>
```

Use its original JSON stdout as post_physical and the independently re-read
numbered C0 as post_row in the ticket. The physical record has phase=pre with
custody_observation_kind=EMPTY_NODE_AFTER_ORIGINAL_TERMINAL. It binds the former
holder step and terminal file SHA, confirms no live same-UID process in that
former cgroup, and records full KFD and same-UID FD inspection, PCI and a free
port. The observer can only claim absent old-scope processes and a clear node.
The later keeper still does its own separate same-lock pre and independent
post around the diagnostic.
