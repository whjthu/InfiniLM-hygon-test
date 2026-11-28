# MiniCPM CP2 AdamW identity, CPU diagnostic v3

The exact .5579 v2 diagnostic stopped with zero GPU, forwards and updates at the saved PEFT configuration predicate. The 1230-byte CP2 adapter config, SHA `331a767f39acd369e92dc24f87286b1d8eb00b3c3525ed91f96a96bc6ea00e31`, stores target_modules as one 143-character regular expression. The previous probe treated 143 as the cardinality of a list.

V3 authenticates the unchanged complete config before deriving the regex's UTF-8 length and SHA. It verifies that the actual `LoraConfig.from_pretrained` preserves the same string representation and UTF-8 digest. The regex text does not enter any persisted report. Saved state activation, native Swift/PEFT training reconstruction, the original validator and the separate optimizer TYPE/ORDER checks are unchanged. No formal training path or optimizer group predicate is edited.

Render with `python -B bundle.py --output <new-directory>`. The emitted source-only bundle retains the five v2 member filenames and SOURCE_FILES.json. Stage it read-only at /approved/source. Use the full [v2 host bind and resource contract](../training-minicpm-off-cp2-adamw-identity-CPU-v2/HANDOFF.md), including the original .5530 receipt. V3 adds no bind and rejects the original .5579 request.

Use one actual new zero-GRES numbered step on 1103606/f13r1n19, 4 CPU / 16 GiB / 240 seconds, with the same guest 180-second budget. Keep all three accelerator masks at -1. The target command is

```text
python3 -B /approved/source/probe.py --request <fresh-32hex> --node f13r1n19 --parent 1103606 --manifest-sha <rendered-source-SHA256>
```

The version-specific result root is `R/results/minicpm-cp2-adamw-identity-v3-<request>`. Verify its SHA against the actual numbered terminal row. V3 changes only the saved regex representation, pin and successor provenance. No restored HIP optimizer layer, GPU work or training readiness can be established by this diagnostic alone.
