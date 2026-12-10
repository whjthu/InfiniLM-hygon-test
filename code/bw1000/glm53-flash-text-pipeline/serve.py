"""Start the Flash provider under torchrun and use InfiniLM's HTTP server."""

import argparse
from pathlib import Path

import torch.distributed as dist

from pipeline import Pipeline, rendezvous, startup_ready


def serve(model, output, host, port, max_context, max_tokens, prefill_chunk, single_token_moe):
    output.mkdir(parents=True, exist_ok=True)
    rank, world, device, trace = rendezvous(output)
    try:
        if world != 16:
            raise ValueError("The complete BF16 checkpoint expects 16 pipeline ranks")
        pipeline = Pipeline(model, rank, world, device, trace)
        pipeline.warmup([min(16, max_context - max_tokens)])
        startup_ready(output, rank, world, trace)
        trace.record("engine_ready", world=world)
        if rank:
            pipeline.worker()
            return
        try:
            from provider import FlashInferenceServer

            server = FlashInferenceServer(model, pipeline, port=port, max_context=max_context, max_tokens=max_tokens,
                                          prefill_chunk=prefill_chunk)
            server.engine.single_token_moe = single_token_moe
            server.host = host
            server.start()
        finally:
            pipeline.exchange(close=True)
    finally:
        trace.record("process_group_close")
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--max-context", type=int, default=128)
    parser.add_argument("--max-tokens", type=int, default=16)
    parser.add_argument("--prefill-chunk", type=int, default=128)
    parser.add_argument("--single-token-moe", action="store_true", help="Reduce routing readbacks for one-token decode")
    args = parser.parse_args()
    if not 0 < args.max_tokens < args.max_context or args.prefill_chunk < 0:
        parser.error("Expected 0 < max-tokens < max-context and a nonnegative prefill-chunk")
    serve(args.model, args.output, args.host, args.port, args.max_context, args.max_tokens, args.prefill_chunk,
          args.single_token_moe)
