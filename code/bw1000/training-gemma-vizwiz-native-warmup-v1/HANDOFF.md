# VizWiz native warmup representation and CPU LR qualification

Exact Transformers 5.12.1 migrates the original `--warmup_ratio 0.03` into float `warmup_steps=0.03` and computes one actual warmup step for the nominal 25-update schedule. The source pins bind the real installed TrainingArguments, Swift scheduler wrapper/default optimizer callback, HF Trainer and HF cosine scheduler. The optional GPU observer replacement changes the warmup guard in one runtime member. It requires original CLI provenance, no explicit warmup-steps switch, both original ratio fields, actual provider identity and native get_warmup_steps(25)=1. Other live gate predicates and three-update witnesses remain intact. This is source review pending independent CPU and later fresh GPU authorization.

Render with `python -I -S -B render.py --cpu-out <fresh> --observer-out <fresh>`. Install the six CPU members and source manifest read-only. Bind the same .6150 Swift and Transformers runtime aliases, verified train view and original 14 metadata-only processor files at their exact paths. There is no model weight or media mount. Start a new f13r1n12 numbered zero-GRES step under 1103606 with three accelerator masks -1 and the three offline flags 1. A small 2 CPU/8 GiB bounded step suffices by design; actual terminal resource and outcome still need independent accounting.

```sh
/usr/bin/python3 -B /private-probe/probe.py --request <new UUID> --manifest-sha <CPU source SHA> \
  --scratch <existing empty private node-local /tmp directory> --output <new R/results path including UUID>
```

The profiler tracks exact CPU Python function calls from one real Swift scheduled construction. It uses a single CPU AdamW dummy parameter, then samples LR before three nominal updates while advancing only the native scheduler twice. It verifies unchanged dummy bytes and empty AdamW state. Expected LR values 0.0, 0.0001, 0.00009957224306869053. The resulting CPU receipt proves only migrated representation and scheduler positions. Actual forwards, positive updates and 96-slot scientific evidence stay with a future guarded native run.
