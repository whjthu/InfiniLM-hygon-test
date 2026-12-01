"""Exact predecessor and GPU terminal rules for the renewed M39 encoding."""

from math import isfinite
import re


TARGET_PARENT = "1103606"
TARGET_NODE = "f13r3n14"
OLD_M39 = "c2bb5dd64fe8480e8d0c7c1e87a70461"
LATEST_STEP = "1103606.6921"
LATEST_LABEL = "training80-dcu-standby-4868c4e2d6d9-f13r3n14"
LATEST_FOLDER_PREFIX = "training80-dcu-standby-4868c4e2d6d9"
TERMINAL_STATES = {"COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "OUT_OF_MEMORY",
                   "NODE_FAIL", "PREEMPTED", "BOOT_FAIL"}


def demand(ok, name):
    if not ok:
        raise ValueError(name)


def tokens(row):
    values = row[6].split(",")
    demand(len(values) == len(set(v.partition("=")[0] for v in values)), "UNIQUE_ACCOUNTING_TRES")
    return set(values)


def standby_terminal(rows, contains_target):
    seen = [row for row in rows if row[0] == LATEST_STEP]
    demand(len(seen) == 1, "EXACT_N14_STANDBY_ACCOUNTING")
    row, = seen
    demand(len(row) == 9 and row[1] == LATEST_LABEL and row[5] == TARGET_NODE
           and row[2:4] == ["COMPLETED", "0:0"] and row[8] != "Unknown"
           and tokens(row) in ({"cpu=8", "gres/dcu=8", "mem=16G", "node=1"},
                               {"cpu=8", "gres/dcu=8", "mem=16384M", "node=1"}),
           "CURRENT_N14_STANDBY_NATURAL_TERMINAL_REQUIRED")
    for item in rows:
        if (re.fullmatch(r"1103606\.\d+", item[0]) and int(item[0].split(".")[1]) > 6921
                and any(value.startswith("gres/") for value in item[6].split(","))
                and contains_target(item[5])):
            raise ValueError("N14_STANDBY_SUPERSEDED_RECONCILE_CURRENT")
    return row


def full_worker_window(expected_seconds, worker_epoch, terminal_epoch):
    """Reject a graceful return before the frozen worker deadline."""
    return (type(expected_seconds) is int and 0 < expected_seconds <= 11100
            and all(type(value) in (int, float) and isfinite(value) for value in (worker_epoch, terminal_epoch))
            and terminal_epoch - worker_epoch >= expected_seconds - 2)


def exact_gpu_terminal(rows, label):
    candidates = [row for row in rows if row[1] == label]
    demand(len(candidates) <= 1, "AMBIGUOUS_M39_GPU_STEP")
    if not candidates:
        return None
    row, = candidates
    exact = (len(row) == 9 and re.fullmatch(r"1103606\.\d+", row[0])
             and int(row[0].split(".")[1]) > 6921 and row[5] == TARGET_NODE)
    demand(exact, "M39_GPU_ACCOUNTING_IDENTITY")
    resources = tokens(row)
    gpu = {value for value in resources if value.startswith("gres/")}
    demand({"cpu=8", "node=1"} <= resources and bool({"mem=128000M", "mem=125G"} & resources)
           and gpu in ({"gres/dcu=1"}, {"gres/dcu:gfx936=1"}, {"gres/dcu=1", "gres/dcu:gfx936=1"}),
           "M39_GPU_ACCOUNTING_RESOURCE_MISMATCH")
    return row if row[2] in TERMINAL_STATES and row[8] != "Unknown" else None


def gpu_minutes(deadline, now):
    """Use whole minutes and reserve post observation inside the original epoch."""
    value = min(10, int((deadline-now-65) // 60))
    demand(value >= 1, "M39_GPU_AND_POST_BUDGET")
    return value
