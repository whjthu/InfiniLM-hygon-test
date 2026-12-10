"""Export measured spans as a Chrome Trace file for an interactive timeline."""

import argparse
import csv
from datetime import datetime
import gzip
import json
from pathlib import Path


SPANS = (
    ("checkpoint load", "startup", "weights_enter", "weights_return", ()),
    ("stage warmup", "startup", "warmup_enter", "warmup_return", ("length",)),
    ("readiness wait", "startup", "communication_ready_wait_enter", "communication_ready_wait_return", ()),
    ("pipeline step", "pipeline", "step_enter", "step_return", ("call",)),
    ("layer submission", "layers", "layer_submit_start", "layer_submit_end", ("call", "layer")),
    ("activation send", "transport", "boundary_send_enter", "boundary_send_return", ("call",)),
    ("activation wait", "transport", "boundary_recv_enter", "boundary_recv", ("call",)),
    ("token return", "transport", "token_return_enter", "token_return_exit", ("call",)),
    ("request queue", "queue", "http_request_admitted", "http_request_dispatched", ("request",)),
    ("server request", "http", "http_request_admitted", "http_request_return", ("request",)),
    ("client request", "http", "client_request_send", "client_request_end", ("request", "case")),
)
TRACKS = {name: index for index, name in enumerate(("startup", "pipeline", "layers", "transport", "queue", "http", "points"))}
POINTS = {"weight_shard_return", "engine_ready", "benchmark_http_ready", "http_token_emit", "client_sse_content",
          "benchmark_group_enter", "benchmark_group_return", "submodule_device_elapsed", "long_prefill_memory",
          "process_group_close"}
ATTRIBUTES = {"call", "layer", "phase", "position", "length", "request", "input_tokens", "output_tokens",
              "token_index", "token", "bytes", "source_tensor_bytes", "shard", "finish", "case", "group",
              "name", "variant", "chunk_index", "characters", "milliseconds", "reference_causal_conv", "success",
              "peak_allocated_bytes", "peak_reserved_bytes", "direct"}


def create_trace(rows):
    begin = datetime.fromisoformat(rows[0]["utc"])
    hip = {(row["rank"], row["call"], row["layer"]): float(row["milliseconds"])
           for row in rows if row["event"] == "layer_device_elapsed"}
    processes = sorted({int(row["rank"]) for row in rows}) + [100]
    requests = dict.fromkeys(row["request"] for row in rows if row.get("request") and row["event"] in
                             ("http_request_admitted", "client_request_send"))
    request_tracks = {request: 10 + index for index, request in enumerate(requests)}
    output = []
    for pid in processes:
        name = "Loopback HTTP client" if pid == 100 else f"DCU rank {pid:02d}"
        output.append({"name": "process_name", "ph": "M", "pid": pid, "tid": 0, "args": {"name": name}})
        for track, tid in TRACKS.items():
            output.append({"name": "thread_name", "ph": "M", "pid": pid, "tid": tid, "args": {"name": track}})
        if pid in (0, 100):
            for request, tid in request_tracks.items():
                output.append({"name": "thread_name", "ph": "M", "pid": pid, "tid": tid,
                               "args": {"name": f"request {tid - 9} · {request}"}})
                if pid == 0:
                    output.append({"name": "thread_name", "ph": "M", "pid": pid, "tid": tid + 1000,
                                   "args": {"name": f"queue {tid - 9} · {request}"}})

    def row_event(row, label, category, point=False):
        pid = 100 if row["event"].startswith("client_") else int(row["rank"])
        timestamp = (datetime.fromisoformat(row["utc"]) - begin).total_seconds() * 1e6
        tid = request_tracks.get(row.get("request"), TRACKS[category])
        if category == "queue" and tid >= 10:
            tid += 1000
        obj = {"name": label, "cat": category, "pid": pid, "tid": tid, "ts": round(timestamp, 3),
               "args": {key: value for key, value in row.items() if key in ATTRIBUTES and value != ""}}
        if point:
            obj.update(ph="i", s="t")
        return obj

    starts = {}
    for row in rows:
        event = row["event"]
        for label, category, start, finish, fields in SPANS:
            if event not in (start, finish):
                continue
            key = (row["rank"], label, *(row.get(field) for field in fields))
            if event == start:
                starts[key] = row
                continue
            first = starts.pop(key, None)
            if first is None:
                continue
            span = row_event(first, label, category)
            span.update(ph="X", dur=(int(row["mono_ns"]) - int(first["mono_ns"])) / 1000)
            span["args"].update({key: value for key, value in row.items()
                                 if key in {"finish", "success", "output_tokens", "token"} and value != ""})
            if category == "layers":
                elapsed = hip.get((row["rank"], row["call"], row["layer"]))
                if elapsed is not None:
                    span["args"]["hip_elapsed_ms"] = elapsed
            output.append(span)
        if event in POINTS:
            output.append(row_event(row, event, "points", point=True))
    for (_, label, *_), row in starts.items():
        output.append(row_event(row, f"{label} (open)", "points", point=True))
    return {"traceEvents": output, "displayTimeUnit": "ms"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("timeline", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.timeline.open(encoding="utf-8-sig", newline="") as stream:
        data = create_trace(list(csv.DictReader(stream)))
    opener = gzip.open if args.output.suffix == ".gz" else open
    with opener(args.output, "wt", encoding="utf-8") as target:
        json.dump(data, target, separators=(",", ":"), allow_nan=False)
