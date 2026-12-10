"""Run parity and real-weight generation with the same Flash stage implementation."""

import argparse
import copy
import json
from pathlib import Path
import tempfile
import time

print("FLASH_RUNTIME importing torch", flush=True)
import torch
import torch.distributed as dist
print("FLASH_RUNTIME importing transformers GLM5Next", flush=True)
from safetensors.torch import save_file
from transformers import AutoTokenizer
from transformers.models.glm5_next.modeling_glm5_next import Glm5NextTextModel
print("FLASH_RUNTIME importing pipeline", flush=True)

from checkpoint import TEXT, load_config, raw_name, read_index, split_layers
from pipeline import Pipeline, Stage, Timeline, rendezvous


QUESTIONS = ["请用一句话回答：2 加 2 等于几？", "What is the capital of France? Answer briefly."]


def tiny_raw(directory):
    model = json.loads((directory / "config.json").read_bytes())
    text = model["text_config"]
    text.update(hidden_size=128, num_hidden_layers=5, intermediate_size=128, moe_intermediate_size=128,
                n_routed_experts=8, num_experts_per_tok=2, num_attention_heads=8, num_key_value_heads=8,
                q_lora_rank=128, kv_lora_rank=64, index_n_heads=8, index_topk=8,
                max_position_embeddings=512, first_k_dense_replace=2, num_nextn_predict_layers=0,
                attention_dropout=0.0, vocab_size=256, pad_token_id=0, bos_token_id=1, eos_token_id=[2])
    text["layer_types"] = ["linear_attention"] * 3 + ["deepseek_sparse_attention", "linear_attention"]
    text["mlp_layer_types"] = ["dense", "dense", "sparse", "sparse", "sparse"]
    text["indexer_types"] = ["full"] * 5
    text["linear_attn_config"].update(num_heads=8, head_dim=128, kda_layers=[0, 1, 2, 4], full_attn_layers=[3])
    return model


def tiny_archive(reference, head, tiny):
    weights = {"lm_head.weight": head.weight.detach().cpu().contiguous()}
    for name, tensor in reference.state_dict().items():
        tensor = tensor.detach().cpu().contiguous()
        if not name.startswith("layers."):
            weights[TEXT + name] = tensor
            continue
        _, index, tail = name.split(".", 2)
        prefix = f"{TEXT}layers.{index}."
        if tail == "mlp.experts.gate_up_proj":
            for expert, combined in enumerate(tensor):
                for name, part in zip(("gate", "up"), combined.chunk(2)):
                    weights[f"{prefix}mlp.experts.{expert}.{name}_proj.weight"] = part.clone()
        elif tail == "mlp.experts.down_proj":
            for expert, weight in enumerate(tensor):
                weights[f"{prefix}mlp.experts.{expert}.down_proj.weight"] = weight.clone()
        elif tail == "self_attn.conv1d.weight":
            for component, weight in zip("qkv", tensor.chunk(3)):
                weights[f"{prefix}self_attn.{component}_conv1d.weight"] = weight.clone()
        else:
            weights[prefix + raw_name(tail)] = tensor
    save_file(weights, tiny / "model.safetensors")
    index = {"weight_map": {name: "model.safetensors" for name in weights}}
    (tiny / "model.safetensors.index.json").write_text(json.dumps(index))


@torch.inference_mode()
def parity(model, output):
    trace = Timeline(output / "parity-events.jsonl", 0)
    trace.record("parity_enter")
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    torch.set_num_threads(2)
    torch.manual_seed(80113)
    with tempfile.TemporaryDirectory(prefix="glm53-tiny-", dir="/tmp") as folder:
        tiny = Path(folder)
        (tiny / "config.json").write_text(json.dumps(tiny_raw(model)))
        cfg = load_config(tiny).text_config
        trace.record("tiny_reference_construct")
        reference = Glm5NextTextModel(copy.deepcopy(cfg)).eval().to(device=device, dtype=torch.bfloat16)
        head = torch.nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False, device=device, dtype=torch.bfloat16)
        trace.record("tiny_archive_enter")
        tiny_archive(reference, head, tiny)
        layout = read_index(tiny)
        first = Stage(cfg, split_layers(cfg.num_hidden_layers, 2, 0), True, False, "meta")
        second = Stage(cfg, split_layers(cfg.num_hidden_layers, 2, 1), False, True, "meta")
        for stage in (first, second):
            stage.load(tiny, layout, device)
        trace.record("tiny_comparison_enter")
        seen = 0
        previous = None
        history = []
        errors = []
        for ids in ([1, 23, 17, 32, 81, 74, 95, 98], [14], [11]):
            x = torch.tensor([ids], device=device)
            position = torch.arange(seen, seen + len(ids), device=device).unsqueeze(0)
            output_ref = reference(input_ids=x, position_ids=position, use_cache=True, past_key_values=previous)
            previous = output_ref.past_key_values
            expected = head(output_ref.last_hidden_state[:, -1:]).float()[0, 0]
            actual = second.transform(first.transform(x, seen), seen)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            history.extend(ids)
            recomputed = reference(input_ids=torch.tensor([history], device=device), use_cache=False)
            expected_full = head(recomputed.last_hidden_state[:, -1:]).float()[0, 0]
            torch.testing.assert_close(actual, expected_full, rtol=0.1, atol=0.065)
            errors.append({"position": seen, "tokens": len(ids), "stage_vs_reference_max_abs":
                           (actual - expected).abs().max().item(), "cache_vs_recomputed_max_abs":
                           (actual - expected_full).abs().max().item(), "argmax": actual.argmax().item()})
            trace.record("tiny_comparison_return", **errors[-1])
            seen += len(ids)
        if first.seen != 10 or second.seen != 10:
            raise RuntimeError("Incomplete cache progress")
        old = second.cache
        second.transform(first.transform(torch.tensor([[1, 25, 36, 48]], device=device), 0), 0)
        assert second.cache is not old and second.seen == 4
        prompt = torch.tensor([[1, 23, 17, 32, 81, 74, 95, 98]], device=device)
        appended = torch.tensor([[14]], device=device)
        whole = second.transform(first.transform(prompt, 0), 0)
        expected_decode = second.transform(first.transform(appended, 8), 8)
        for start, end in ((0, 3), (3, 6), (6, 8)):
            chunked = second.transform(first.transform(prompt[:, start:end], start), start)
        torch.testing.assert_close(chunked, whole, rtol=0.1, atol=0.065)
        first.single_token_moe = second.single_token_moe = True
        candidate = second.transform(first.transform(appended, 8), 8)
        torch.testing.assert_close(candidate, expected_decode, rtol=0.1, atol=0.065)
        first.single_token_moe = second.single_token_moe = False
        second.transform(first.transform(prompt, 0), 0)
        first.single_token_moe = second.single_token_moe = True
        fast = second.transform(first.transform(appended, 8), 8)
        torch.testing.assert_close(fast, expected_decode, rtol=0, atol=0)
        result = {"scope": "reduced random GLM-5.3-Flash, official reference and split stages on GPU",
                  "errors": errors, "reset_passed": True, "single_token_moe_max_abs":
                  (fast - expected_decode).abs().max().item(), "chunked_prefill_max_abs":
                  (chunked - whole).abs().max().item()}
        (output / "parity.json").write_text(json.dumps(result, indent=2) + "\n")


def http_probe(model, pipeline, output, limit, trace):
    from threading import Thread
    from urllib.error import URLError
    from urllib.request import Request, urlopen
    import socket
    import uvicorn

    from provider import FlashInferenceServer

    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        server = FlashInferenceServer(model, pipeline, port=listener.getsockname()[1], max_tokens=limit)
        runner = uvicorn.Server(uvicorn.Config(server._create_app(), log_level="warning"))
        thread = Thread(target=runner.run, kwargs={"sockets": [listener]}, daemon=True)
        base = f"http://127.0.0.1:{server.port}"
        thread.start()
        try:
            for _ in range(90):
                try:
                    with urlopen(base + "/health", timeout=1) as response:
                        assert json.load(response)["status"] == "healthy"
                    break
                except (URLError, TimeoutError):
                    if not thread.is_alive():
                        raise RuntimeError("InfiniLM HTTP server stopped before ready")
                    time.sleep(0.25)
            else:
                raise TimeoutError("InfiniLM HTTP server did not become ready")
            trace.record("http_ready", port=server.port)
            answers = []
            for question in QUESTIONS:
                payload = {"messages": [{"role": "user", "content": question}],
                           "max_tokens": limit, "temperature": 0.0, "top_k": 1, "stream": True}
                req = Request(base + "/v1/chat/completions", data=json.dumps(payload).encode(),
                              headers={"Content-Type": "application/json"})
                chunks = []
                parts = []
                started = time.monotonic_ns()
                with urlopen(req, timeout=240) as response:
                    for line in response:
                        if not line.startswith(b"data: "):
                            continue
                        if line.strip() == b"data: [DONE]":
                            break
                        row = json.loads(line[6:])
                        choice = row["choices"][0]
                        content = choice.get("delta", {}).get("content")
                        if content:
                            chunks.append({"elapsed_ns": time.monotonic_ns() - started, "content": content})
                            parts.append(content)
                        if choice.get("finish_reason"):
                            finish = choice["finish_reason"]
                            if finish not in ("stop", "length"):
                                raise RuntimeError(f"Flash HTTP returned {finish}: {''.join(parts)}")
                            answers.append({"question": question, "text": "".join(parts), "finish": finish,
                                            "request": row["id"], "sse_chunks": chunks,
                                            "request_elapsed_ns": time.monotonic_ns() - started})
                            trace.record("http_client_return", request=row["id"], chunks=len(chunks))
            if len(answers) != len(QUESTIONS) or not all(x["text"].strip() for x in answers):
                raise RuntimeError(f"Missing Flash HTTP completions: {answers}")
            (output / "answers.json").write_text(json.dumps(answers, ensure_ascii=False, indent=2) + "\n")
        finally:
            runner.should_exit = True
            thread.join(30)
            if thread.is_alive():
                raise TimeoutError("InfiniLM HTTP server did not close")


def full(model, output, limit, corpus=None):
    rank, world, device, trace = rendezvous(output)
    try:
        pipeline = Pipeline(model, rank, world, device, trace)
        lengths = torch.zeros(len(QUESTIONS), dtype=torch.long)
        if rank == 0:
            tokenizer = AutoTokenizer.from_pretrained(str(model), local_files_only=True)
            if not tokenizer.chat_template and (model / "chat_template.jinja").is_file():
                tokenizer.chat_template = (model / "chat_template.jinja").read_text(encoding="utf-8")
            for index, question in enumerate(QUESTIONS):
                formatted = tokenizer.apply_chat_template([{"role": "user", "content": question}], tokenize=False,
                                                          enable_thinking=False, add_generation_prompt=True)
                lengths[index] = len(tokenizer.encode(formatted, add_special_tokens=False))
        dist.broadcast(lengths, src=0)
        if not all(1 <= length <= 128 - limit for length in lengths.tolist()):
            raise ValueError("Warmup prompt does not fit the qualification context")
        pipeline.warmup(lengths.tolist())
        dist.barrier()
        trace.record("engine_ready", world=world)
        if rank:
            pipeline.worker()
            return
        try:
            if corpus is None:
                http_probe(model, pipeline, output, limit, trace)
            else:
                from benchmark import run_benchmark

                run_benchmark(model, pipeline, output, trace, corpus)
        finally:
            pipeline.exchange(close=True)
    finally:
        trace.record("process_group_close")
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("parity", "full", "bench"))
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--limit", type=int, default=16)
    args = parser.parse_args()
    if args.mode == "parity":
        parity(args.model, args.output)
    else:
        corpus = Path(__file__).with_name("workload.json") if args.mode == "bench" else None
        full(args.model, args.output, args.limit, corpus)
