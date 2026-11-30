# SDXL ratchet CP1→3

The candidate renders the proven one-DCU owner around the exact original ratchet worker. It freezes the explicit parent and node into the stage receipt, authority, numbered Slurm commands and device entry. The old f12r3n03 placement remains blocked by the unresolved 1194900.188 controller/accounting conflict.

## Prepare and install

1. Run the original ratchet CP1→3 renderer to a fresh directory. Its eight-member manifest must hash to `4eb734ca272ceeb7c4ade710d7bd5494473a05cd62f5882cc0de826bd6ba6cbf`.
2. Run `python -I -S -B render.py --science /absolute/original-render --out /absolute/new-render --parent 1194900 --node f13r3n03`. The candidate node is an explicit input. Stage the generated ten members and their manifest through the existing bound transport. Stage helpers are the exact host from `training-llava-clevr-original5000-val16-owner-v1/host.py` and the four pinned supporting files from `training-llava-clevr-first2-owner-v1`.
3. Run `/usr/local/python3.12/bin/python3 -I -S -B /uploaded/host.py stage --request "$REQUEST" --manifest-sha "$MANIFEST_SHA" --common /uploaded/exact-common.py --support /uploaded/support`. This creates `R/incoming/sdxl-ratchet-cp1to3-v2-$PREFIX-stage` exclusively, verifies the original CP1 digest and emits `stage_SHA256` with `GPU_GO=false`. Here `R=/public/home/aclsylqidf/hygon-inference-refactor-20261014` and `PREFIX` is the first 12 characters of the new request.

## Admit and observe

Root first checks current parent membership, ordinary exclusion, scheduler occupancy and independent physical evidence. A selected node with a conflicting numbered step cannot enter. Release of an exact owned interruptible holder, if needed, must follow the ordinary external handoff process. The owner has no standby cancellation path.

The fresh authority JSON has exactly `request,parent,node,stage_SHA256,epoch,deadline,port,boot,pci,root_GO,ordinary_excluded,fresh_physical_SHA256`. Parent and node equal the render, both booleans are true, the PCI roster contains eight distinct sorted addresses. Pin the independently obtained current physical receipt in `fresh_physical_SHA256`. The receipt pin is provenance supplied by root. The owner makes its own fresh scheduler and in-step physical observations and reruns the native source and mount checks with zero GRES. Invocation begins within 55 seconds of `epoch`. Choose a legal positive port and a total deadline 301–2250 seconds after `epoch`.

Run `/usr/local/python3.12/bin/python3 -I -S -B "$STAGE/host.py" start --request "$REQUEST" --auth "$AUTHORITY" --auth-sha "$AUTH_SHA"`. The shared standby lock covers scheduler entry and numbered-GPU admission, then releases while science runs. The GPU role is one DCU, 8 CPU, 64,000 MiB and 30 minutes, with separately numbered 0-GRES physical pre/post steps (2 CPU, 2,048 MiB, one minute). Original CP1 is mounted read-only. The GPU executes exactly two native updates at steps 2 and 3 and preserves both checkpoint bundles on scientific pass. Failure leaves the original failure and denominator in the exclusive scope `R/results/sdxl-ratchet-cp1to3-v2-$PREFIX`. Unknown launches, incomplete post and already claimed requests remain closed.

The read-only login command is `/usr/local/python3.12/bin/python3 -I -S -B "$STAGE/host.py" terminal --request "$REQUEST"`. Run the state check separately only after a scientifically sealed GPU result and physical clean post. Bind the exact observed controller-outcome JSON digest as `TERMINAL_SHA`.

```sh
srun --exact --threads=1 --immediate=5 --jobid=1194900 --nodes=1 --ntasks=1 \
  --nodelist=f13r3n03 --cpus-per-task=2 --mem=16384M --time=3 --gres=none \
  --job-name="sdxl-ratchet-cp1to3-v2-$PREFIX-cpu-read" \
  /usr/local/python3.12/bin/python3 -I -S -B "$STAGE/host.py" cpu-read \
  --request "$REQUEST" --terminal-sha "$TERMINAL_SHA"
```

After the CPU step terminates, issue `terminal` again. It independently checks numbered CPU terminal/accounting, prior post chronology and readback identity before reporting `independent_CPU_state_verified=true`. That check reopens the two native optimizer/scheduler/RNG bundles with restricted CPU loading and the saved adapter via safetensors. Device RNG is read as stored CPU bytes. Training-domain credit remains zero.
