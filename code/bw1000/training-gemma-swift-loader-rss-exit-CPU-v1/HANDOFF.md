# Gemma real Swift loader RSS exit observation

Run one fresh zero-GRES observation of the same Swift dataset loader used by .5358. The child is the exact original cold-cache v2 probe, its original eight-file closure and its original manifest. The child still validates 800 physical Arrow rows and its own native multiprocessing and scratch cleanup. Neither the original .5358 scope nor the earlier synthetic controls are invoked under their old requests.

The outer observer is a separate process in the same DTK container and Slurm cgroup. It starts the original Python command behind an exclusive held pipe, records the direct PID/startticks and starts it once. It makes an ordinary 250 ms sleep after production RSS-v2 sampling. The original sampler and classifier run unmodified. Their reader receives the original same-owner stat/status/stat observations with additional bounded data on the first status missing VmRSS and the first live missing result, if different. Evidence includes stat flags, original status projection/SHA, all seven statm page counts and optional pidfd poll results. Statm never replaces VmRSS. Reading the additional evidence may change the exact race timing.

The scope reuses the original owned-tree and held-child cleanup. It follows the new session, same startticks and owned descendant relationships, taking no unrelated command-line bodies. A non-reaping waitid observation preserves the direct child identity until normally reaped by its actual Popen. A production policy rejection is recorded separately in this zero-card diagnostic so that the real loader can still produce its 800-row and cleanup evidence. Any policy rejection remains substantive evidence. The diagnostic continues neither an over-cap RSS observation nor a deadline violation. Nothing changes the training monitor. No observation here assigns causality to historical .5372.

## Bind and run

Create a new source package with `python -B bundle.py --output <new-directory>`. Freeze its 13 source members and BUNDLE.json. Stage that directory read-only at /approved/source. Root controls deployment and acquires a fresh numbered 0-GRES step on f13r1n12 under 1103606. Use the existing verified .5358 4 CPU / 8192 MiB DTK scope, with a 180-second outer cap and internal 120-second child cap. Independently retain the complete UTC nine-column accounting row.

Use the exact same .5358 Apptainer flags, environment and alias mounts, without --rocm. The model metadata and original source paths stay read-only, including the RO media alias. Set CUDA_VISIBLE_DEVICES, HIP_VISIBLE_DEVICES and ROCR_VISIBLE_DEVICES to -1. Retain /minicpm-transformers:/swift-runtime/site and the original /opt/dtk/env.sh. Allow writes only in exclusive result roots and request-local scratch. Replace only the guest command with

```text
python3 -B /approved/source/observe.py --request <new-32hex> --parent 1103606 --node f13r1n12 --manifest-sha <BUNDLE.json SHA256> --budget 120
```

The observer produces `R/results/gemma-swift-loader-rss-exit-<request>/result.json`; the original child separately writes `R/results/training-gemma-resume21-cold-cache-<request>/result.json`. R is `/public/home/aclsylqidf/hygon-inference-refactor-20261014`. Check the hashes, original child status and row count, exact step, direct wait and zero live owned-process census. If no live missing occurs, report nonreproduction in this run. If resources were incomplete remain explicit even when the actual loader returns C0. This source does not provide GPU or training clearance.
