# SDXL recovered CP20 development evaluation

The only generated arm is recovered CP20, with six frozen development slots
from .5783. The original .2762 controls and .5783 seven-row CP25 are reused.
The .5787 prospective twelve-pair human review keeps its own original assets,
labels and scoring. This package does not access those review folders.

Render with python -B render.py --output NEW. The source manifest contains nine
members and two target companion pins. Reuse base_owner.py and placement.py
from the original .5783 owner, verify both byte hashes, and include all eleven
in the new claim's source map. The existing native owner ABI is
`start(payload, claim_sha, revision)`. Use the .5783 claim layout with a newly
published request, transport, source map and actual site grant; six new slots,
exact original CPU/GPU resources, protected rosters and image stamp. The
rendered source manifest has GPU_GO=false. The new exclusive output root is
`R/results/sdxl-seven-recovered-cp20-six-<request>`.

Keep the original SDXL DTK runtime, official pipeline, seven-row plan and deck
of .2762 BF16 latents. Mount the recovered .6046 checkpoint-20 directory at
/seven-cp20:ro and the independently retained .6051 result.json at
/cp20-independent.json:ro. The owner performs its original same-node zero-GRES
pre/post around the single GPU process; it requires current n19 availability and
uses no recovery, standby interruption or job replay. Authorize the same node
only after fresh resource and own-worker inspection.

An independently numbered zero-GRES static preflight can use the exact GPU
ingress bind matrix without accelerators and run:

```sh
/usr/bin/python3 -B /scope/native.py verify-plan \
  --plan /scope/PLAN.json --r33-proof /scope/r33-result.json \
  --training-proof /scope/training-result.json --original /original-2762 \
  --adapter /seven-cp20/pytorch_lora_weights.safetensors \
  --adapter-sha 37117a8a5767a638ab8c85101401f656228944a9132d376cafd989f710b16471 \
  --checkpoint-manifest /seven-cp20/genmlu-checkpoint.json \
  --checkpoint-manifest-sha 892b1e3243408a6d61cdeba471c7747b58ebc1ba0f528b999df8e9717951fdff
```

For independent secondary scoring, put compare_dev.py beside the rendered
checkpoint.py, comparison.py, plan.py and scheduler_bridge.py. Run it in a
separate zero-GRES process, with the original CLIP model and provider from
.5785 read-only. The terminal input is the independently pinned exact
four-field record `request, numbered_gpu_step, worker_result_SHA256,
independent_post_clean` verified from actual new accounting and native files.
Mount .2762 and .5783 output roots, .5785 public aggregate, scorers and all input
files read-only. One example with separate target aliases:

```sh
/usr/bin/python3 -B /score-scope/compare_dev.py \
  --plan /score-scope/PLAN.json --original /original-2762 \
  --cp25 /seven-original-development-cp25 --new /recovered-development-cp20 \
  --terminal /score-scope/terminal.json --terminal-sha <actual-SHA256> \
  --cp25-score /score-scope/5785-public-score.json \
  --scorer /score-scope/score_cpu_four.py --prior-scorer /score-scope/score_cpu_prior.py \
  --weights /clip-runtime/ViT-B-32.pt --provider /clip-runtime/provider \
  --output /score-out/result.json
```

Use score_cpu_four.py SHA 726c77a7e1df9a37ff82974fa1f858ccd34611c94625fdf6774c11728eee5d51
and the real prior-scorer pin validated by that source. The reader checks the
exact original CP25 ledger and reuses original CP25 and base scalar scores.
It encodes only the six new generation slots. Primary development comparison
is recovered CP20 minus seven-row CP25. Secondary development comparison is
recovered CP20 minus base. Incomplete cohorts keep all six planned slots and
withhold the equal-family aggregate. No FID, prospective human score or domain
delivery credit is conferred.
