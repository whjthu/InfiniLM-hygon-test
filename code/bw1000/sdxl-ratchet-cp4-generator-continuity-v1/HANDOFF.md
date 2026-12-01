# SDXL ratchet CP4 zero-GRES generator continuity

Run a new CPU-only diagnostic on 1194900/f13r3n03, using the authorized DTK image, 2 CPUs, 16 GiB, zero GRES and a fresh private /tmp. Use independent probe and prospective scope UUIDs, an exclusive work directory, a numbered step newer than .3754, and a separate terminal read. Budget at most 300 seconds for the three sequential worker sessions and their cleanup. The earlier request and actual .3754 result remain immutable.

Keep the exact .3754 mount and environment contract for stock trainer, CP3, original scientific result, tokenizer manifests, dataset, runtime, original ratchet helper and all three -1 device masks. The predecessor is 1194900.3754 C0/12 s. Bind these additions separately from the new writable /cp4-output.

- Mount the exact published v2 prebind.py and device_boundary.py together at /cp4-prebind:ro. Source publication bc35b5567f967431f07351f976e4512a96adc1b8 and predecessor manifest b3299f769a4ae6b2fcbd3acda4f0ec4748e16c436ac7ae2a65db797ae57f55a3. The worker rechecks the two file pins before execution.
- Mount the old result file `R/results/sdxl-ratchet-cp4-prebind-e2ab010331d8435baee1908e1a91af51/work/probe-once/prebind.json` to /original-3754.json:ro. It must have SHA256 97e43247d104bffbf8756330dd796703acc45cf0cd0081e76c15ece1782f67a9. That file supplies both original complete projections. The published summary and historical receipt alone do not substitute for its bytes.
- Mount the new source at /cp4-continuity:ro. Keep all result files and sampler-state.private.bin inside the new private output.

```sh
python3 -B -u /cp4-continuity/continuity.py \
  --request <new-probe-uuid> --scope <distinct-prospective-uuid> \
  --trainer /stock-trainer.py --checkpoint /original-state/checkpoint-3 \
  --original-result /prior-result.json --input /ratchet-input \
  --pipeline /official-sdxl --pipeline-manifest /pipeline-spec/pipeline.json \
  --pipeline-manifest-sha b0a2515ad9a6422d83991788f6af7749bc50812ad0b4e028e52b86350c519175 \
  --original-probe /original-3754.json --work /cp4-output/continuity-once
```

The launcher uses three fresh interpreters, each with the exact native CP3 CPU load, verified provider and live prepared sampler graph. The reference runs all three epoch-0 batches through iterator exhaustion and writes the native private generator bytes before opening the next iterator. The control takes the first native resumed batch as-is. The injected arm sets only that freshly constructed generator to the state from the reference, checks global Python, NumPy and Torch CPU RNG, Accelerator.step and loader position again, then takes its first batch. It does not set epoch or skip ahead. Known roles verify the reference and control after capture. Recovery arm position and candidate output may fail to align.

Independently read continuity.json and its three per-arm reports, match the terminal zero-GRES row and verify the private state digest in place. A successful comparison needs full equality of role, pixel tensor projection, both tokenizer tensor projections, crop coordinates and source size. It also needs the complete unchanged and reference projections to match the .3754 originals and preserve their known difference. A clean technical exit can still carry INCONCLUSIVE_SINGLE_VARIABLE_CANDIDATE. A target run can only establish the model-free nominal sampler comparison. It cannot identify the historical private generator state, qualify a GPU job or claim an optimizer update.
