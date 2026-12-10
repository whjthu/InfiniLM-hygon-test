"""Verify and summarize the captured InfiniLM request and DCU timeline."""

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import statistics


def ms(nanoseconds):
    return round(nanoseconds / 1e6, 6)


def quantile(values, fraction):
    if not values:
        return None
    values = sorted(values)
    offset = fraction * (len(values) - 1)
    low = int(offset)
    delta = values[min(low + 1, len(values) - 1)] - values[low]
    return round(values[low] + (offset - low) * delta, 6)


def summarize(evidence, destination):
    saved = json.loads(evidence.read_text(encoding="utf-8-sig"))
    report = saved["report"]
    if not report["passed"] or report["mode"] != "full":
        raise ValueError("A successful full checkpoint run is required")
    all_rows = []
    for name, body in saved["trace_portable"].items():
        raw = body.encode()
        contract = report["timeline"][name]
        if hashlib.sha256(raw).hexdigest() != contract["sha256"] or len(raw) != contract["bytes"]:
            raise ValueError(f"Captured trace checksum mismatch for {name}")
        all_rows.extend(json.loads(line) for line in body.splitlines())
    ranks = defaultdict(list)
    for row in all_rows:
        ranks[row["rank"]].append(row)
    if set(ranks) != set(range(16)):
        raise ValueError(f"Expected all 16 DCU ranks, got {set(ranks)}")
    startup = []
    for rank, rows in sorted(ranks.items()):
        begin = next(x for x in rows if x["event"] == "weights_enter")
        end = next(x for x in rows if x["event"] == "weights_return")
        ready = next(x for x in rows if x["event"] == "engine_ready")
        warmup = [x for x in rows if x["event"] in ("warmup_enter", "warmup_return")]
        startup.append({"rank": rank, "layers": begin["layers"], "weight_load_utc": begin["utc"],
                        "weight_loaded_utc": end["utc"], "weight_load_ms": ms(end["mono_ns"] - begin["mono_ns"]),
                        "weights_bytes": end["source_tensor_bytes"], "tensors": end["source_tensors"],
                        "device_allocated_bytes": end["device_allocated_bytes"],
                        "warmup_ms": ms(warmup[-1]["mono_ns"] - warmup[0]["mono_ns"]) if warmup else None,
                        "ready_utc": ready["utc"]})
    requests = []
    for answer in report["result"]:
        req_id = answer["request"]
        rows = [x for x in ranks[0] if x.get("request") == req_id]
        entry = next(x for x in rows if x["event"] == "http_request_admitted")
        start = next(x for x in rows if x["event"] == "http_request_dispatched")
        tokens = [x for x in rows if x["event"] == "http_token_emit"]
        if [x["token_index"] for x in tokens] != list(range(len(tokens))) or not tokens:
            raise ValueError(f"Missing or disordered token events for {req_id}")
        intervals = [ms(b["mono_ns"] - a["mono_ns"]) for a, b in zip(tokens, tokens[1:])]
        calls = {x["call"] for x in tokens}
        kernels = [x for x in all_rows if x["event"] == "layer_device_elapsed" and x["call"] in calls]
        by_kind = defaultdict(list)
        for event in kernels:
            kind = "DSA" if event["layer"] % 4 == 3 else "KDA"
            by_kind[(event["phase"], kind)].append(event["milliseconds"])
        layer_times = {f"{phase}_{kind}": {"samples": len(values), "p50_ms": quantile(values, 0.5),
                                            "sum_ms": round(sum(values), 6)}
                       for (phase, kind), values in by_kind.items()}
        requests.append({"request": req_id, "question": answer["question"], "text": answer["text"],
                         "finish": answer["finish"], "input_tokens": entry["input_tokens"],
                         "output_tokens": len(tokens), "token_ids": [x["token"] for x in tokens],
                         "server_queue_ms": ms(start["mono_ns"] - entry["mono_ns"]),
                         "server_ttft_ms": ms(tokens[0]["mono_ns"] - entry["mono_ns"]),
                         "client_first_nonempty_sse_ms": ms(answer["sse_chunks"][0]["elapsed_ns"]),
                         "client_finished_ms": ms(answer["request_elapsed_ns"]),
                         "server_itl_p50_ms": quantile(intervals, 0.5),
                         "server_itl_p95_ms": quantile(intervals, 0.95),
                         "server_itl_p99_ms": quantile(intervals, 0.99),
                         "server_decode_tokens_per_second": 1000 / statistics.mean(intervals) if intervals else None,
                         "device_layer_elapsed": layer_times})
    summary = {"native": report["native"], "all_ranks": len(ranks), "launchers": report["nodes"],
               "weight_tensors_total": sum(rank["tensors"] for rank in startup),
               "weight_bytes_total": sum(rank["weights_bytes"] for rank in startup),
               "startup": startup, "requests": requests}
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    fieldnames = sorted({key for item in all_rows for key in item})
    with (destination / "timeline.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames)
        writer.writeheader()
        writer.writerows(sorted(all_rows, key=lambda x: (x["utc"], x["rank"])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    summarize(args.evidence, args.destination)
