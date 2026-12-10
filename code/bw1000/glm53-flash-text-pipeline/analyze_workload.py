"""Join benchmark SSE evidence with startup, rank, and token timelines."""

import argparse
from collections import defaultdict
import csv
from datetime import datetime, timedelta
import hashlib
import json
from pathlib import Path
import statistics

from summarize import ms, quantile


def percentiles(values):
    return {f"p{p}": quantile(values, p / 100) for p in (50, 95, 99)}


def trace_files(directory):
    report_file = directory / "report.json"
    report = json.loads(report_file.read_bytes()) if report_file.exists() else None
    rank_paths = sorted(directory.glob("rank-*.jsonl"))
    http_file = directory / "benchmark-http.jsonl"
    if report is not None:
        captured = {path.name for path in rank_paths}
        if http_file.exists():
            captured.add(http_file.name)
        if captured != set(report["timeline"]):
            raise ValueError(f"Captured trace files differ from the terminal report: {captured ^ set(report['timeline'])}")
        if report["passed"] and len(rank_paths) != 16:
            raise ValueError(f"A successful Flash benchmark needs all 16 rank traces, got {len(rank_paths)}")

    def read(path):
        data = path.read_bytes()
        if report is not None:
            digest = report["timeline"][path.name]
            if len(data) != digest["bytes"] or hashlib.sha256(data).hexdigest() != digest["sha256"]:
                raise ValueError(f"Trace integrity failed for {path.name}")
        if data and not data.endswith(b"\n"):
            if report is not None:
                raise ValueError(f"Incomplete terminal JSONL record in {path.name}")
            data = data.rsplit(b"\n", 1)[0] if b"\n" in data else b""
        return [json.loads(line) for line in data.splitlines()]
    timeline = [row for path in rank_paths for row in read(path)]
    http = read(http_file) if http_file.exists() else []
    if report is not None and report["passed"]:
        check = report["result"]
        if len(http) != check["cases"] or sum(row["success"] for row in http) != check["successful"]:
            raise ValueError("Terminal client totals differ from the benchmark report")
    return timeline, http, report


def startup_metrics(rows):
    ranks = defaultdict(dict)
    for item in rows:
        event = item["event"]
        if event in {"device", "weights_enter", "weights_return", "warmup_enter", "warmup_return", "engine_ready"}:
            ranks[item["rank"]][event] = item
    result = []
    for rank, events in sorted(ranks.items()):
        start = events.get("weights_enter", {})
        end = events.get("weights_return", {})
        ready = events.get("engine_ready", {})
        result.append({"rank": rank, "layers": start.get("layers"), "device": events.get("device"),
                       "weight_start_utc": start.get("utc"), "weight_done_utc": end.get("utc"),
                       "weight_bytes": end.get("source_tensor_bytes"), "allocation_bytes": end.get("device_allocated_bytes"),
                       "weight_seconds": (end["mono_ns"] - start["mono_ns"]) / 1e9 if start and end else None,
                       "ready_utc": ready.get("utc")})
    return result


def requests_metrics(timeline, http):
    server = defaultdict(dict)
    steps = {}
    finished_steps = set()
    layers = defaultdict(list)
    submodules = defaultdict(list)
    transfer = defaultdict(dict)
    for row in timeline:
        event = row["event"]
        rank = row["rank"]
        call = row.get("call")
        if row.get("request") is not None and event.startswith("http_"):
            current = server[row["request"]]
            if event == "http_token_emit":
                current.setdefault("tokens", []).append(row)
            else:
                current[event] = row
        if event == "step_enter" and rank == 0:
            steps[call] = row
        if event == "step_return" and rank == 0:
            finished_steps.add(call)
        if event == "layer_device_elapsed":
            layers[call].append(row)
        if event == "submodule_device_elapsed":
            submodules[call].append(row)
        if event in ("boundary_send_enter", "boundary_send_return", "token_return_enter", "token_return_exit"):
            transfer[call, rank][event] = row

    output = []
    for client in http:
        events = server[client["request"]]
        tokens = events.get("tokens", [])
        admitted = events.get("http_request_admitted")
        dispatched = events.get("http_request_dispatched")
        returned = events.get("http_request_return")
        row = {key: value for key, value in client.items() if key not in ("text", "chunks")}
        if admitted and row["input_tokens"] != admitted["input_tokens"]:
            raise ValueError(f"Client and server tokenization differ for {client['id']}")
        if returned and len(tokens) != returned["output_tokens"]:
            raise ValueError(f"Incomplete token timeline for {client['id']}")
        gaps = [ms(b["mono_ns"] - a["mono_ns"]) for a, b in zip(tokens, tokens[1:])]
        row.update(tokens=[item["token"] for item in tokens], output_tokens=len(tokens), server_itl_ms=percentiles(gaps),
                   decode_tokens_per_second=1000 / statistics.mean(gaps) if gaps else None,
                   server_queue_ms=ms(dispatched["mono_ns"] - admitted["mono_ns"]) if dispatched and admitted else None,
                   server_ttft_ms=ms(tokens[0]["mono_ns"] - admitted["mono_ns"]) if tokens and admitted else None,
                   client_first_sse_ms=ms(client["chunks"][0]["elapsed_ns"]) if tokens and client["chunks"] else None,
                   client_finished_ms=ms(client["done_ns"] - client["sent_ns"]))
        if not dispatched or not returned:
            output.append(row)
            continue
        by_layer = defaultdict(list)
        by_submodule = defaultdict(list)
        boundary = defaultdict(list)
        chunks = []
        completed_prefill = 0
        for call in range(dispatched["first_call"], returned["last_call"] + 1):
            call_record = steps.get(call)
            if call_record is None:
                continue
            phase = call_record["phase"]
            if phase == "prefill":
                chunks.append(call_record["length"])
                if call in finished_steps:
                    completed_prefill += call_record["length"]
            for event in layers[call]:
                kind = "DSA" if event["layer"] % 4 == 3 else "KDA"
                by_layer[phase, kind].append(event["milliseconds"])
            for event in submodules[call]:
                name = event["name"]
                if name == "attention":
                    name = "dsa" if event["layer"] % 4 == 3 else "kda"
                by_submodule[phase, name].append(event["milliseconds"])
            for rank in range(16):
                span = transfer[call, rank]
                sent = span.get("boundary_send_enter")
                completed = span.get("boundary_send_return")
                if sent and completed:
                    boundary[phase, "cross_node" if rank == 7 else "same_node"].append(
                        ms(completed["mono_ns"] - sent["mono_ns"]))
                if rank == 15 and "token_return_enter" in span and "token_return_exit" in span:
                    boundary[phase, "final_rank_token_return"].append(
                        ms(span["token_return_exit"]["mono_ns"] - span["token_return_enter"]["mono_ns"]))
        row["prefill_chunks"] = chunks
        row["prefill_completed_tokens"] = completed_prefill
        row["layer_event_ms"] = {f"{phase}_{kind}": {"n": len(values), "sum": sum(values), **percentiles(values)}
                                 for (phase, kind), values in by_layer.items()}
        row["submodule_event_ms"] = {f"{phase}_{name}": {"n": len(values), "sum": sum(values), **percentiles(values)}
                                     for (phase, name), values in by_submodule.items()}
        row["transport_ms"] = {f"{phase}_{kind}": {"n": len(values), **percentiles(values)}
                               for (phase, kind), values in boundary.items()}
        if row["success"] and (sum(chunks) != row["input_tokens"] or completed_prefill != row["input_tokens"]):
            raise ValueError(f"Missing prefill chunks for {client['id']}")
        output.append(row)
    return output


def workload_summary(requests, devices):
    groups = defaultdict(list)
    for req in requests:
        band = req.get("budget") or (req["input_tokens"] if req["group"] == "long_quality_subset" else 0)
        groups[req["group"], req["variant"], req["prefill_chunk"], band].append(req)
    result = []
    for (name, variant, chunk, band), samples in sorted(groups.items()):
        ok = [row for row in samples if row["success"]]
        starts, ends = sorted((row["sent_ns"], row["done_ns"]) for row in samples), []
        for begin, end in starts:
            if ends and begin <= ends[-1][1]:
                ends[-1] = (ends[-1][0], max(ends[-1][1], end))
            else:
                ends.append((begin, end))
        active = sum(end - begin for begin, end in ends) / 1e9
        rates = [row["decode_tokens_per_second"] for row in ok if row["decode_tokens_per_second"] is not None]
        output = sum(row["output_tokens"] for row in ok)
        result.append({"group": name, "variant": variant, "chunk": chunk, "input_band": band or None,
                       "ok": len(ok), "attempted": len(samples),
                       "active_seconds": active, "output_tokens": output, "output_tokens_per_second": output / active,
                       "output_tokens_per_second_per_dcu": output / active / devices,
                       "decode_tokens_per_second": percentiles(rates),
                       "client_first_sse_ms": percentiles([row["client_first_sse_ms"] for row in ok]),
                       "queue_ms": percentiles([row["server_queue_ms"] for row in ok]),
                       "requests_above_15_decode_tokens_per_second": sum(rate > 15 for rate in rates)})
    return result


def paired_decode(requests):
    rows = [row for row in requests if row["group"] == "decode_ab" and row["success"]]
    baseline = {row["id"]: row for row in rows if row["variant"] == "baseline"}
    pairs = []
    for row in rows:
        other = baseline.get(row["id"])
        if other is None or row["variant"] == "baseline":
            continue
        left = other["decode_tokens_per_second"]
        right = row["decode_tokens_per_second"]
        pairs.append({"id": row["id"], "variant": row["variant"], "same_tokens": row["tokens"] == other["tokens"],
                      "speedup": right / left if left and right else None,
                      "baseline_tok_s": left, "variant_tok_s": right,
                      "baseline_tokens": other["output_tokens"], "variant_tokens": row["output_tokens"]})
    return pairs


def paired_prefill(requests):
    cases = defaultdict(dict)
    for row in requests:
        if row["group"] == "long_prefill" and row["success"]:
            cases[row["id"]][row["prefill_chunk"]] = row
    pairs = []
    for identifier, sizes in sorted(cases.items()):
        if 256 in sizes and 512 in sizes:
            left, right = sizes[256], sizes[512]
            start, end = left["client_first_sse_ms"], right["client_first_sse_ms"]
            pairs.append({"id": identifier, "input_tokens": left["input_tokens"], "ttft_256_ms": start,
                          "ttft_512_ms": end, "speedup": start / end, "same_tokens": left["tokens"] == right["tokens"]})
    return pairs


def client_events(timeline, clients):
    if not clients:
        return []
    anchor = next(row for row in timeline if row["rank"] == 0)
    utc = datetime.fromisoformat(anchor["utc"])
    def event(client, name, mono_ns, **values):
        stamp = utc + timedelta(microseconds=(mono_ns - anchor["mono_ns"]) / 1000)
        return {"event": name, "rank": 0, "mono_ns": mono_ns, "utc": stamp.isoformat(),
                "request": client["request"], "case": client["id"], "group": client["group"], **values}
    rows = []
    for client in clients:
        rows.append(event(client, "client_request_send", client["sent_ns"]))
        for index, chunk in enumerate(client["chunks"]):
            rows.append(event(client, "client_sse_content", client["sent_ns"] + chunk["elapsed_ns"],
                              chunk_index=index, characters=chunk.get("characters")))
        rows.append(event(client, "client_request_end", client["done_ns"], finish=client.get("finish"),
                          terminal=client.get("terminal"), success=client["success"]))
    return rows


def main(directory, destination):
    timeline, clients, report = trace_files(directory)
    startup = startup_metrics(timeline)
    requests = requests_metrics(timeline, clients)
    long_memory = defaultdict(lambda: {"peak_allocated_bytes": 0, "peak_reserved_bytes": 0})
    for event in timeline:
        if event["event"] == "long_prefill_memory":
            peak = long_memory[event["rank"]]
            for name in peak:
                peak[name] = max(peak[name], event[name])
    summary = {"native": report["native"] if report else None, "terminal_evidence_verified": report is not None,
               "passed": report["passed"] if report else None, "startup": startup, "requests": requests,
               "groups": workload_summary(requests, 16), "paired_decode": paired_decode(requests),
               "paired_prefill": paired_prefill(requests), "long_prefill_memory": dict(sorted(long_memory.items()))}
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "benchmark-summary.json").write_text(json.dumps(summary, ensure_ascii=False, allow_nan=False, indent=2),
                                                        encoding="utf-8")
    if timeline:
        timeline.extend(client_events(timeline, clients))
        with (destination / "timeline.csv").open("w", encoding="utf-8-sig", newline="") as out:
            writer = csv.DictWriter(out, sorted({key for row in timeline for key in row}))
            writer.writeheader()
            writer.writerows(sorted(timeline, key=lambda row: (row["utc"], row["rank"])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("output", type=Path)
    arguments = parser.parse_args()
    main(arguments.evidence, arguments.output)
