# LLaVA OneVision same-prefix EOS diagnostic

The .5840 worker ran teacher-forced evaluation only. The .5798 one-image run observed two capped continuations with no EOS and retained no logits. This package prospectively selects the exact .5798 image by 193647 bytes and SHA256 e0e9e1c96951283e0ce9db9bf220499301a6d7b147dd1221793157b8b8f0912b. The existing .5837/.5840 native train64 input and audit must contain exactly one occurrence of that image. This is verified before model load. An absent or ambiguous image rejects rather than substituting another row. Historical prompt equality remains unproved.

Each arm uses the original answerless prompt from the selected .5840 training row and the original caption from that row. The native Swift templates must reproduce the equal 227-token answer prefix and equal visual tensors, and the generator must receive those exact collated inputs. The reference teacher-forced logits immediately before the supervised EOS are compared to raw HF logits from real incremental greedy decoding at the same prefix. Caption tokens alone are constrained to put both routes at the identical coordinate. The final token decision is unforced. Raw logits, image bytes, token IDs and answers are kept out of receipts. Report bit equality, max absolute logit difference, argmax agreement, EOS log probability/rank intervals and the unforced selected EOS boolean per arm. Any observed difference is evidence to interpret, not an input failure by itself.

Render locally and compile the concrete worker:

    python -I -S -B render.py --out <new-worker.py>
    python -I -S -B check_local.py

The HOST source-only installer uses the archived teacher-forced owner source (SHA256 0af1c72b…a26), exact original development controller host artifact (4165824d…6e8), and the new worker (05da4072…e02). The installer preserves the original native guest paths and receipt pins. Use a fresh 32-hex request and the ordinary actual placement, authority, independent pre and independent post. It writes a fresh stage but does not launch a job.

    /usr/local/python3.12/bin/python3 -B stage.py --original-owner <exact-teacher-forced-owner.py> --request <fresh-UUID> --worker <frozen-worker.py>

Supply stage.py and host_report.inc.py together. The normal derived HOST dispatcher must be bound to the new staged host SHA and fresh label llava-clevr-same-prefix-eos-v1-UUID12, carrying original UTC grant checks. The worker CLI and original model/adapter mounts are identical to .5840, with the two guest cache-repair source files pinned by the original native code. The new host observer rehashes both native cells and their shared prefix. An actual zero-GRES read of the frozen 64-row binding can establish the image membership before any resource handoff. The GPU qualification still needs the original native Swift provider to pass through the bounded logits processor and return raw HF logits on target. If it cannot, retain the precise failure and both planned slots.

Results are two sealed cells and result.json under eval/once. The scope produces no training, held-out predictions or label mask. Mask suitability remains pending the actual comparison.
