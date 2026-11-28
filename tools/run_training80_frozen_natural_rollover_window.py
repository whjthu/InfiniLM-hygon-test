"""Run one short window for an exact roster of already active standby workers."""
from hashlib import sha256
import json
import math
import re
import time

PARENTS = {"1103606", "1194900"}
EXPECTED_ROSTER = 53
MAX_WINDOW_MEMBERS = 5
MAX_WINDOW_SPAN = 65
EARLY_CEILING = 90
ORIGINAL_DIRECT_SOURCE = "aba5c688fd2065787aaeb46ab67df3794977431be83a01eaabcc0b37cb54bc7e"
HEX32 = re.compile(r"[a-f0-9]{32}")
HEX64 = re.compile(r"[a-f0-9]{64}")
HOST = re.compile(r"f\d{2}r\d+n\d{2}")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def validate(plan):
    require(plan["schema"] == "bw1000.training80.frozen_natural_53_windows.v1", "Wrong plan schema")
    require(plan["direct_source_SHA256"] == ORIGINAL_DIRECT_SOURCE, "Wrong direct guarded source")
    require(plan["numbered_busy_is_physical_busy"] is False and plan["active_signaling"] is False,
            "Resource semantics changed")
    require(HEX32.fullmatch(plan["observation_request"]) and HEX64.fullmatch(plan["observation_wrapper_SHA256"]),
            "Missing original scheduler and worker observation")
    members = plan["policies"]
    require(len(members) == EXPECTED_ROSTER, "Wrong number of predecessor workers")
    windows = plan["windows"]
    require(windows and all(type(v) is int for w in windows for v in w)
            and [v for w in windows for v in w] == list(range(EXPECTED_ROSTER)),
            "Missing, overlapping or reordered windows")
    require(all(1 <= len(w) <= MAX_WINDOW_MEMBERS for w in windows), "Oversized window")
    names, scopes, steps, due_times = set(), set(), set(), []
    for item in members:
        old = item["predecessor"]
        node, parent, step = (old[k] for k in ("node", "parent", "step"))
        require(parent in PARENTS and HOST.fullmatch(node) and re.fullmatch(parent + r"\.\d+", step)
                and HEX32.fullmatch(old["original_group"]) and HEX32.fullmatch(item["request"])
                and old["label"] == "training80-dcu-standby-" + old["original_group"][:12] + "-" + node,
                "Wrong predecessor identity")
        require(all(HEX64.fullmatch(old[k]) for k in ("worker_SHA256", "expected_SHA256")), "Wrong evidence pin")
        require(type(old["probable_end"]) is int and type(old["budget_seconds"]) is int
                and 9000 <= old["budget_seconds"] <= 10800 and old["probable_end"] > plan["observed_epoch"],
                "Worker had no future expiry when observed")
        require(node not in names and step not in steps and item["request"] not in scopes,
                "Duplicate standby ownership")
        require(item["allow_live_controls"] is False and item["protected"] == {} and item["terminal_SHA256"] is None,
                "Unexpected permission or terminal assumption")
        names.add(node)
        steps.add(step)
        scopes.add(item["request"])
        due_times.append(old["probable_end"] + 4)
    require(due_times == sorted(due_times), "Predecessor expiry order changed")
    require(all(due_times[w[-1]] - due_times[w[0]] <= MAX_WINDOW_SPAN for w in windows),
            "Window spans too many due times")
    return due_times


def wait_terminal(guard, previous, deadline):
    while True:
        rows = guard["accounting"](previous["parent"], "2026-11-28T00:00:00")
        exact = [row for row in rows if row[0] == previous["step"]]
        require(len(exact) <= 1, "Ambiguous predecessor accounting")
        if exact and exact[0][2] not in ("PENDING", "RUNNING", "COMPLETING"):
            return exact[0]
        if time.monotonic() >= deadline:
            raise TimeoutError("Exact predecessor terminal was not visible")
        time.sleep(0.75)


def run_window(plan, index, publication, direct_source):
    due = validate(plan)
    require(type(index) is int and 0 <= index < len(plan["windows"]), "Unknown window")
    require(re.fullmatch(r"[a-f0-9]{40}", publication), "Unknown claim revision")
    require(sha256(direct_source).hexdigest() == ORIGINAL_DIRECT_SOURCE, "Frozen direct source differs")
    window = plan["windows"][index]
    now = time.time()
    require(math.isfinite(now) and due[window[0]] - now <= EARLY_CEILING, "Window is too early")
    scope = {"__name__": "frozen_standby_guard"}
    exec(compile(direct_source, "<original guarded direct renewal>", "exec"), scope)
    scope["os"].umask(0o077)
    scope["os"].environ.update(TZ="UTC", LC_ALL="C", SLURM_TIME_FORMAT="standard")
    scope["read"](scope["PROBE"], 65536, scope["PINS"][scope["PROBE"]])
    outcomes = {}
    for idx in window:
        entry = plan["policies"][idx]
        old = entry["predecessor"]
        node = old["node"]
        time.sleep(max(0.0, due[idx] - time.time()))
        phase = "terminal_read"
        try:
            found = wait_terminal(scope, old, time.monotonic() + 21)
            if found[1:4] != [old["label"], "COMPLETED", "0:0"]:
                outcomes[node] = dict(request=entry["request"], predecessor_accounting=found, launch_entered=False)
                continue
            phase = "guarded_renew"
            outcomes[node] = scope["renew"](entry, publication)
        except (OSError, ValueError, KeyError, scope["subprocess"].SubprocessError) as error:
            outcomes[node] = dict(request=entry["request"], phase=phase, error=type(error).__name__,
                                  error_SHA256=sha256(str(error).encode()).hexdigest(),
                                  launch_entered=phase == "guarded_renew")
    return outcomes
