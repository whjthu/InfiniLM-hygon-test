"""Verify the numbered GPU and independent post for one fixed Style18 arm."""
from datetime import datetime, timezone
import re


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


FIELDS = ("request", "pair_id", "pair_arm", "peer_request", "source_manifest_SHA256")


def identity(row, expected):
    need(all(row[field] == expected[field] for field in FIELDS), "EXACT_ARM_SCOPE_PEER_AND_SOURCE")


def utc(value):
    need(re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}", value) is not None,
         "EXACT_UTC_ACCOUNTING_TIMESTAMPS")
    return datetime.strptime(value,"%Y-%m-%dT%H:%M:%S").replace(tzinfo=timezone.utc).timestamp()


def terminal(admission, post, rows, expected, label, worker, live_fields, states):
    identity(admission, expected)
    identity(post, expected)
    need(admission["actual_1DCU"] is True and post["phase"] == "post" and
         admission["parent"] == post["parent"] and admission["node"] == post["node"]
         and admission["actual_step"] != post["step"], "EXACT_DISTINCT_SAME_ARM_GPU_AND_POST")
    need(all(len(row) == 9 for row in rows), "EXACT_NINE_ACCOUNTING_COLUMNS")
    gpu = [row for row in rows if row[0] == admission["actual_step"]]
    quiet = [row for row in rows if row[0] == post["step"]]
    need(len(gpu) == len(quiet) == 1, "EXACT_ONE_GPU_AND_ONE_POST_ACCOUNTING_ROW")
    gpu, quiet = gpu[0], quiet[0]
    start,end,post_start,post_end = [utc(value) for value in (gpu[7],gpu[8],quiet[7],quiet[8])]
    need(all(re.fullmatch(admission["parent"] + r"\.\d+", row[0]) is not None for row in (gpu, quiet))
         and (gpu[1], quiet[1]) == (label+"-gpu", label+"-post") and
         gpu[2].rstrip("+") in states and quiet[2:4] == ["COMPLETED","0:0"]
         and gpu[5] == quiet[5] == admission["node"] and live_fields(gpu[6], True) and live_fields(quiet[6], False)
         and quiet == post["accounting"] and admission["epoch"]-1 <= start <= end <= post_start <= post_end
         <= admission["execution_deadline"]+1 and all(row[4].isdecimal() for row in (gpu,quiet))
         and admission["boot_id_SHA256"] == post["boot_id_SHA256"]
         and admission["PCIs"] == post["PCIs"] and len(set(post["PCIs"])) == len(post["PCIs"]) == 8
         and post["kfd_process_count"] == post["own_device_fd_process_count"] == 0,
         "EXACT_TERMINAL_AND_INDEPENDENT_SAME_BOOT_POST")
    first = 1 if expected["pair_arm"] == "continuous" else 11
    planned = 26 - first
    completed = None
    returned = []
    if worker is not None:
        need((worker["request"], worker["arm"], worker["step"], worker["planned_optimizer_updates"]) ==
             (expected["request"], expected["pair_arm"], gpu[0], planned), "EXACT_ACTUAL_AUTHORIZED_WORKER_ARM")
        completed = worker["actual_optimizer_updates"]
        returned = worker.get("optimizer_returned_steps", [])
        intended = worker.get("optimizer_intended_steps", [])
        need(type(completed) is int and 0 <= completed <= planned and
             returned == list(range(first, first+completed)) and
             (intended == returned or completed < planned and intended == list(range(first,first+completed+1))),
             "EXACT_NATIVE_ARM_UPDATE_DENOMINATOR")
    success = bool(worker is not None and completed == planned and worker["passed"] is True
                   and worker["optimizer_completion_uncertain"] is False and gpu[2:4] == ["COMPLETED","0:0"]
                   and worker["physical_PCI"] in post["PCIs"])
    return dict(expected, actual_GPU_step=gpu, actual_post_step=quiet, post_clean=True,
                boot_id_SHA256=post["boot_id_SHA256"], PCIs=post["PCIs"],
                physical_PCI=worker.get("physical_PCI") if worker is not None else None,
                planned_updates=planned, completed_updates=completed,
                missing_updates=None if completed is None else planned-completed,
                returned_steps=returned, passed=success)
