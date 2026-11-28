# SDXL CC0 ratchet native ImageFolder preflight

The three already-rendered 256×256 RGB PNG files come from the single Poly Haven CC0 ratchet asset. The source helper did fixed-angle unlit texture reprojection. This is three views of one candidate train family. The original two SDXL training families and all three frozen held-out families stay untouched. The only data projection is the three RGB PNGs and one deterministic metadata.jsonl. Do not transfer the RGBA, mesh or PBR atlases for this preflight.

Prepare using the public catalogue, .2766 archive and frozen holdout PLAN.json. The sample source is the existing render folder:

    python -B probe.py prepare --catalogue <catalogue.json> --original-2766 <2766.json> --holdout-plan <PLAN.json> --input <ratchet-static-3view-first> --output <new-private-imagefolder>

Bind the four-member folder read-only to /ratchet-input and the three public evidence files read-only, for example to /source/evidence. Use the same independently qualified DTK sandbox and /training-runtime as .2766, PYTHONPATH=/training-runtime/site, no --rocm, CUDA_VISIBLE_DEVICES/HIP_VISIBLE_DEVICES/ROCR_VISIBLE_DEVICES=-1, and a private local cache parent such as compute /tmp. Independent actual step accounting should verify 2 CPU/4 GiB/zero GRES on the fresh request (historical placement 1194900/f13r4n03). The guest command is:

    python3 -B /source/probe.py native --request <fresh-32-hex> --catalogue /source/evidence/catalogue.json --original-2766 /source/evidence/2766.json --holdout-plan /source/evidence/PLAN.json --input /ratchet-input

The result reads every row via installed datasets 5.0.0, validates original order, reference, caption, and every decoded RGB pixel. It also records the runtime loader and ImageFolder source digests. Current runtime bytes are observed inside the guest, while .2766 historical evidence supplies the version, qualified layout and native path. No model or training runs. The existing repository test exercises original provenance JSONs and synthetic local ImageFolder-style rows, including changed bytes and reversed order. It cannot replace native target evidence.
