# VizWiz .6141 native loader diagnosis

Use render.py with --cpu-out and --observer-out in distinct new directories. The latter is a prospective failure-only sidecar patch for review. It keeps the exact original guard expression and re-raises its original failure; it does not qualify a later GPU dispatch.

Stage all eight CPU inputs plus SOURCE_FILES.json. Start the real CPU worker using the same frozen .6072 DTK, Swift, Transformers, metadata processor, train-only view and private scratch/Gloo layout. The launch adapter must render the new manifest and 8 members, use parent 1103606 and n12, preserve 8 CPU/32768 MiB/0 GRES, five-minute Slurm envelope, three device masks -1 and upstream offline flags, and independently read exact terminal accounting. CPU worker inner budget stays 210 seconds. CLI:

```text
/usr/bin/python3 -B /vizwiz-arrow-source/probe.py --request <new UUID> --parent 1103606 --node f13r1n12 --source-manifest-SHA256 <new manifest> --output <new target results directory including request> --scratch <empty private node-local scratch>
```

The diagnostic uses the actual deployed Seq2SeqTrainer method and DataLoaderMixin/BatchSamplerShard source, parsed worker count 4, real 800-row Arrow, eight Gloo ranks, 800 sampler positions, and one scalar predicate record per rank. It allocates a Trainer shell without calling its constructor, and installs only a minimal CPU device and template shape projection. It never iterates the DataLoader, spawns its workers, opens media, calls collator/model, or initializes an accelerator. Even a matching CPU predicate set leaves the historical live GPU instance and its overrides unknown. Keep missing rank and structural-failure evidence. The result projection is the worker directory result.json (not the outer host result), reports and missing_geometry_ranks keys. No row contents or image bytes leave the target.

The prospective observer records loader class/MRO/sampler class, actual worker count and in_order presence/boolean, instance prepare override and each unchanged predicate only if the original 6141 guard fails. Upgrade only through an independently approved future scope and new fully bound runtime bundle. Original .6141 remains 0/96 forwards and 0/3 updates with clean .6142.
