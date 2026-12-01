"""Scope and result checks for the one-convolution VGGT diagnostic owner."""

import re


DIAG_NODE = "f13r1n01"
DIAG_PARENT = "1103606"
DIAG_LABEL = "vggt-cp10-cursor2-conv-n01"
ORIGINAL_GPU = "1103606.6379"
ORIGINAL_POST = "1103606.6380"
ORIGINAL_LABEL = "vggt-cp10-step11-n01-4883bbfb172f"
ORIGINAL_PCI = "0000:09:00.0"
ORIGINAL_BOOT = "117812eb-85c1-4a7a-81cc-c4aac7f3a9ed"
FAILED_ROW = [ORIGINAL_GPU, ORIGINAL_LABEL + "-gpu", "FAILED", "1:0", "143", DIAG_NODE,
              "cpu=4,gres/dcu=1,mem=64G,node=1", "2026-11-30T22:53:26", "2026-11-30T22:55:49"]
POST_ROW = [ORIGINAL_POST, ORIGINAL_LABEL + "-post", "COMPLETED", "0:0", "0", DIAG_NODE,
            "cpu=2,mem=2G,node=1", "2026-11-30T22:55:53", "2026-11-30T22:55:53"]
STATES = {"COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "OUT_OF_MEMORY",
          "NODE_FAIL", "PREEMPTED", "BOOT_FAIL"}
NUMBERED = re.compile(r"1103606\.[0-9]+")


def demand(ok, tag):
    if not ok:
        raise ValueError(tag)


def closure_rows(records, contains_node):
    """Require the original failed GPU and post, and enumerate later n01 GPU rows."""
    closed = {}
    later_gpu = []
    seen = set()
    for row in records:
        demand(len(row) == 9, "EXACT_DIAGNOSTIC_ACCOUNTING_COLUMNS")
        ident = row[0]
        if not NUMBERED.fullmatch(ident) or int(ident.split(".")[1]) < 6379:
            continue
        demand(ident not in seen, "AMBIGUOUS_DIAGNOSTIC_ACCOUNTING_ROW")
        seen.add(ident)
        if ident in (ORIGINAL_GPU, ORIGINAL_POST):
            closed[ident] = row
        if not contains_node(row[5]):
            continue
        demand(row[2] in STATES, "LIVE_OR_UNKNOWN_N01_ACCOUNTING")
        if int(ident.split(".")[1]) > 6380 and any(part.startswith("gres/") for part in row[6].split(",")):
            later_gpu.append(row)

    demand(set(closed) == {ORIGINAL_GPU, ORIGINAL_POST}, "ORIGINAL_VGGT_CLOSURE_NOT_OBSERVED")
    gpu, post = (closed[ident] for ident in (ORIGINAL_GPU, ORIGINAL_POST))
    demand(gpu == FAILED_ROW and post == POST_ROW, "ORIGINAL_VGGT_GPU_AND_POST_ACCOUNTING_CHANGED")
    return gpu, post, sorted(later_gpu, key=lambda row: int(row[0].split(".")[1]))


def check_current_release(records, release, contains_node):
    gpu, post, later_gpu = closure_rows(records, contains_node)
    if release["kind"] == "original_clean_post":
        demand(release["row"] == post and not later_gpu, "ORIGINAL_CLEAN_RELEASE_SUPERSEDED")
    else:
        demand(release["kind"] == "owned_standby_terminal" and later_gpu
               and later_gpu[-1] == release["row"], "LATEST_GPU_RELEASE_NOT_EXACT_CURRENT_STANDBY")
    return gpu, post


def check_release_document(release, request, is_boot, hex64):
    row = release["row"]
    pci = release["pci"]
    demand(release["request"] == request and release["parent"] == DIAG_PARENT and release["node"] == DIAG_NODE
           and len(row) == 9 and NUMBERED.fullmatch(row[0]) and row[5] == DIAG_NODE
           and release["owned_worker_returned"] is release["independent_clean_post"] is True
           and hex64.fullmatch(release["source_SHA256"]) and is_boot(release["boot"])
           and len(pci) == 8 and sorted(set(pci)) == pci
           and all(re.fullmatch(r"[0-9a-f]{4,8}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]", x) for x in pci),
           "EXACT_CURRENT_N01_INDEPENDENT_RELEASE")
    demand(row[2:4] == ["COMPLETED", "0:0"], "RELEASE_WITNESS_DID_NOT_RETURN_CLEANLY")
    if release["kind"] == "original_clean_post":
        demand(row[0] == ORIGINAL_POST, "EXACT_ORIGINAL_CLEAN_POST")
    else:
        demand(release["kind"] == "owned_standby_terminal" and int(row[0].split(".")[1]) > 6380
               and re.fullmatch(r"training80-dcu-standby-[0-9a-f]{12}-f13r1n01", row[1])
               and set(row[6].split(",")) in ({"cpu=8", "gres/dcu=8", "mem=16G", "node=1"},
                                             {"cpu=8", "gres/dcu=8", "mem=16384M", "node=1"}),
               "EXACT_LATEST_OWNED_STANDBY")


def exact_terminal_gpu(row, label, resources):
    return bool(row and len(row) == 9 and NUMBERED.fullmatch(row[0])
                and int(row[0].split(".")[1]) > 6380 and row[1] == label
                and row[2] in STATES and row[5] == DIAG_NODE and resources(row, "gpu"))


def guest_status(value, request, step, pci):
    demand(value["request"] == request and value["step"] == step and value["assigned_PCI"] == pci
           and value["planned_optimizer_updates"] == value["optimizer_calls"] == 0
           and value["planned_convolutions"] == 1 and value["no_replay"] is True,
           "EXACT_ONE_CONV_GUEST_RESULT_SCOPE")
    if value["status"] == "synchronized":
        demand(value["conv_intent_exists"] is value["conv_call_entered"] is value["conv_call_returned"] is True
               and value["kernel_completed"] is True and value["observed_convolutions"] == 1
               and value["within_deadline"] is True, "MISSING_SYNCHRONIZED_GUEST_WITNESS")
        return "SYNCHRONIZED"
    if value["status"] == "deadline":
        return "DEADLINE"
    demand(value["status"] == "failed", "UNRECOGNIZED_DIAGNOSTIC_GUEST_STATUS")
    phase = value["failure_phase"]
    demand(phase in {"before_conv", "original_conv", "sync"}
           and value["conv_call_entered"] is (phase != "before_conv")
           and value["conv_call_returned"] is (phase == "sync"), "INCONSISTENT_CONV_PHASE_WITNESS")
    if phase == "before_conv":
        return "FAILED_BEFORE_CONV"
    if phase == "sync":
        return "SYNC_FAILED"
    return "MIOPEN_STATUS_UNKNOWN" if value["miopen_status_unknown_reported"] else "CONV_FAILED"
