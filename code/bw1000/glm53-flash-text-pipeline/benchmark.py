"""Exercise InfiniLM HTTP using checkpoint-tokenized public workload excerpts."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import socket
from threading import Thread
import time
from urllib.error import URLError
from urllib.request import Request, urlopen


def prompt_tokens(tokenizer, prompt):
    message = [{"role": "user", "content": prompt}]
    formatted = tokenizer.apply_chat_template(message, tokenize=False, enable_thinking=False,
                                              add_generation_prompt=True)
    return len(tokenizer.encode(formatted, add_special_tokens=False))


def long_prompt(tokenizer, case, budget):
    prefix = "Read this document, then answer the question.\n\n"
    suffix = case["suffix"]
    ids = tokenizer.encode(case["context"], add_special_tokens=False)
    if budget is None:
        text = prefix + case["context"] + suffix
        return text, prompt_tokens(tokenizer, text), False
    excess = prompt_tokens(tokenizer, prefix + suffix)
    end = min(len(ids), budget - excess - 8)
    while end > 0:
        text = prefix + tokenizer.decode(ids[:end], clean_up_tokenization_spaces=False) + suffix
        count = prompt_tokens(tokenizer, text)
        if count <= budget:
            if count < budget * 0.95:
                raise ValueError(f"Unexpected workload tokenization: {count} for budget {budget}")
            return text, count, end < len(ids)
        end -= count - budget + 1
    raise ValueError(f"No document tokens fit {budget}")


def call_http(base, entry, limit):
    request = Request(base + "/v1/chat/completions", headers={"Content-Type": "application/json"},
                      data=json.dumps({"messages": [{"role": "user", "content": entry["prompt"]}],
                                       "max_tokens": limit, "temperature": 0.0, "top_k": 1,
                                       "stream": True}).encode())
    start = time.monotonic_ns()
    row = {k: v for k, v in entry.items() if k != "prompt"}
    row.update(limit=limit, sent_ns=start, request=None, chunks=[], terminal=False, finish=None)
    parts = []
    try:
        with urlopen(request, timeout=1200) as response:
            for line in response:
                if not line.startswith(b"data: "):
                    continue
                if line.strip() == b"data: [DONE]":
                    row["terminal"] = True
                    break
                item = json.loads(line[6:])
                row["request"] = item["id"]
                choice = item["choices"][0]
                content = choice.get("delta", {}).get("content")
                if content:
                    row["chunks"].append({"elapsed_ns": time.monotonic_ns() - start, "characters": len(content)})
                    parts.append(content)
                if choice.get("finish_reason"):
                    row["finish"] = choice["finish_reason"]
    except (OSError, ValueError, KeyError) as error:
        row["error"] = f"{type(error).__name__}: {error}"
    row["done_ns"] = time.monotonic_ns()
    row["text"] = "".join(parts)
    row["success"] = row["terminal"] and row["finish"] in ("stop", "length") and bool(row["chunks"])
    if row.get("answer"):
        match = re.fullmatch(r"\s*([A-D])[.)]?\s*", row["text"], flags=re.IGNORECASE)
        row["prediction"] = match[1].upper() if match else None
        row["correct"] = row["prediction"] == row["answer"]
    return row


def suite(base, server, output, corpus, trace, full_only):
    tokenizer = server.engine.tokenizer
    chat = [{**row, "input_tokens": prompt_tokens(tokenizer, row["prompt"])} for row in corpus["chat"]]
    settings = {"baseline": (False, False), "direct_return": (True, False), "single_token_moe": (False, True),
                "both": (True, True)}
    log = output / "benchmark-http.jsonl"

    def group(name, variant, entries, limit, chunk=256, workers=1, arrival=None):
        trace.record("benchmark_group_enter", name=name, variant=variant, chunk=chunk, workers=workers,
                     arrival_seconds=arrival, cases=len(entries))
        engine = server.engine
        engine.direct_return, engine.single_token_moe = settings[variant]
        engine.prefill_chunk = chunk
        engine.profile_submodules = name == "operator_sample"
        with ThreadPoolExecutor(max_workers=workers) as pool, log.open("a", encoding="utf-8", buffering=1) as stream:
            def run(entry):
                return call_http(base, entry, limit)

            if arrival is None:
                results = pool.map(run, entries)
            else:
                futures = []
                start = time.monotonic()
                for index, entry in enumerate(entries):
                    delay = start + index * arrival - time.monotonic()
                    if delay > 0:
                        time.sleep(delay)
                    futures.append(pool.submit(run, entry))
                results = (future.result() for future in futures)
            rows = []
            for row in results:
                row.update(group=name, variant=variant, prefill_chunk=chunk, concurrency=workers,
                           arrival_seconds=arrival)
                rows.append(row)
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        trace.record("benchmark_group_return", name=name, successes=sum(row["success"] for row in rows))
        if not server.engine.accepting:
            raise RuntimeError(f"Flash provider reached an unrecoverable request failure in {name}")
        return rows

    if not all(row["success"] for row in group("warmup", "baseline", chat[:1], 2)):
        raise RuntimeError("Benchmark HTTP warmup failed")
    if full_only:
        for case in corpus["long"]:
            prompt, count, _ = long_prompt(tokenizer, case, None)
            if count + 8 > server.engine.max_context:
                raise ValueError(f"Complete document {case['id']} exceeds the context limit: {count}")
            full = {"id": case["id"], "dataset": case["dataset"], "row": case["row"], "domain": case["domain"],
                    "prompt": prompt, "input_tokens": count, "excerpt": False, "answer": case["answer"]}
            group("long_quality_subset", "single_token_moe", [full], 8, chunk=256)
        return
    for variant in ("baseline", "single_token_moe"):
        group("operator_sample", variant, chat[:1], 3)
    # Same inputs and token budget, alternating order across two prompt fixtures.
    for fixture, order in zip(chat[:2], (("baseline", "direct_return", "single_token_moe", "both"),
                                         ("both", "single_token_moe", "direct_return", "baseline"))):
        for variant in order:
            group("decode_ab", variant, [fixture], 24)
    long_cases = []
    for case in corpus["long"]:
        for budget in (2048, 8192):
            prompt, count, excerpt = long_prompt(tokenizer, case, budget)
            long_cases.append({"id": f"{case['id']}-{budget}", "dataset": case["dataset"], "row": case["row"],
                               "domain": case["domain"], "prompt": prompt, "input_tokens": count,
                               "excerpt": excerpt, "budget": budget, "answer": None if excerpt else case["answer"]})
    for case in sorted(long_cases, key=lambda entry: (entry["budget"], entry["id"])):
        group("long_prefill", "both", [case], 8)
        if case["budget"] == 2048:
            group("long_prefill", "both", [case], 8, chunk=512)
    group("chat_closed", "both", chat[2:6], 48, workers=4)
    group("chat_open", "both", chat[4:8], 48, workers=4, arrival=1.0)
    group("long_output", "both", chat[:2], 128)
    for case in corpus["long"]:
        prompt, count, _ = long_prompt(tokenizer, case, None)
        if count + 8 <= server.engine.max_context:
            full = {"id": case["id"], "dataset": case["dataset"], "row": case["row"], "domain": case["domain"],
                    "prompt": prompt, "input_tokens": count, "excerpt": False, "answer": case["answer"]}
            group("long_quality_subset", "both", [full], 8)
        else:
            trace.record("benchmark_case_skipped", name=case["id"], input_tokens=count,
                         reason="full_document_exceeds_context_limit")


def run_benchmark(model, pipeline, output, trace, corpus_file, *, full_only=False):
    import uvicorn
    from provider import FlashInferenceServer

    raw = Path(corpus_file).read_bytes()
    corpus = json.loads(raw)
    max_context = min(49152, pipeline.cfg.max_position_embeddings)
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        server = FlashInferenceServer(model, pipeline, port=listener.getsockname()[1], max_context=max_context,
                                      max_tokens=128, prefill_chunk=256)
        server.engine.step_timeout = 300
        server.engine.request_timeout = 1200
        runner = uvicorn.Server(uvicorn.Config(server._create_app(), log_level="warning"))
        thread = Thread(target=runner.run, kwargs={"sockets": [listener]}, daemon=True)
        base = f"http://127.0.0.1:{server.port}"
        thread.start()
        try:
            for _ in range(90):
                try:
                    with urlopen(base + "/health", timeout=1) as response:
                        if json.load(response)["status"] == "healthy":
                            break
                except (URLError, TimeoutError):
                    if not thread.is_alive():
                        raise RuntimeError("InfiniLM HTTP server stopped before readiness")
                    time.sleep(0.25)
            else:
                raise TimeoutError("InfiniLM benchmark server did not become ready")
            trace.record("benchmark_http_ready", corpus_sha256=hashlib.sha256(raw).hexdigest(),
                         context_limit=max_context)
            suite(base, server, output, corpus, trace, full_only)
            cases = (output / "benchmark-http.jsonl").read_bytes()
            results = [json.loads(row) for row in cases.splitlines()]
            status = {"cases": len(results), "successful": sum(row["success"] for row in results),
                      "http_sha256": hashlib.sha256(cases).hexdigest(), "corpus_sha256": hashlib.sha256(raw).hexdigest()}
            (output / "benchmark.json").write_text(json.dumps(status, indent=2) + "\n")
            if status["cases"] != status["successful"]:
                raise RuntimeError(f"Some benchmark requests failed: {status}")
        finally:
            runner.should_exit = True
            thread.join(30)
            if thread.is_alive():
                raise TimeoutError("InfiniLM benchmark server did not close")
