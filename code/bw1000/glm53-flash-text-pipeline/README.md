# GLM-5.3-Flash text provider for InfiniLM

The provider reuses InfiniLM's HTTP routes, request types, streaming protocol and health endpoint. The model stages run the installed Transformers 5.20.2 GLM-5.3-Flash layer implementation on the Hygon HIP runtime. This provider can be used beside the existing native C++ backends. The experiment invokes the provider through the normal InfiniLM chat route on the loopback interface.

The initial scope is the official BF16 checkpoint at `f9fed3bbc82291073373d67452e9f25317ef7577`, text-only greedy generation, one live request, and a 128-token context limit for short-request validation. Visual weights and the NextN draft block stay out of the text pipeline. The transport uses CPU Gloo buffers for a first reproducible two-node baseline. Flash-specific C++ operators, TP/EP, continuous batching and direct DCU collective transport remain separate work.

## Verification entry

`job.py` accepts `parity` or `full`, a zip of the accompanying Python modules, the zip SHA-256 and the taskctl request path. The HPC layout is one whole node for parity or two whole nodes for full, each requesting eight DCUs. The full command uses `torch.distributed.run` with one contiguous-layer stage per DCU. Rank 0 owns the InfiniLM HTTP server and the embedding. The last rank owns the final norm and vocabulary head. Each rank reads only its assigned Safetensors entries, retaining the original BF16/FP32 storage types. Source shape, dtype and key coverage are checked before generation.

The GPU parity test writes the tiny seeded reference into the original split expert and KDA convolution layout, loads it into two stages, and checks cached prefill, two decode calls and cache reset. In `1371782.589`, the staged and reference logits were identical on all three calls. Comparing cached decode to full-prefix recomputation gave maximum errors of 0.015625 and 0.0126953125 in this tiny test. The independent `checkpoint-headers.json` records the real official tensor dtypes and stage byte totals. The largest stage has 44,475,831,816 bytes of text-layer weights before cache, head and working buffers.

The full run records one JSONL file per rank with startup, each weight shard, stage readiness, prefill and decode boundaries, device events and interstage transfer events. Rank 0 additionally records HTTP admission, dispatch and token emission. Client SSE chunks and request identifiers are recorded in `answers.json`. Use per-rank monotonic timestamps for duration comparisons and UTC for cross-rank visual alignment.
