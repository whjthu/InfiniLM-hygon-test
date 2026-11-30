V7_CENSUS_SHA256 = "f275eafda1b501b54678f0fa4b0e5605cf2945db09e1e7ed4cdd71d473454c85"
V7_PRIOR_OBSERVATION = "2b065189fc824a8ba61f918b556f9cde"
V7_PRIOR_V6_ATTEMPT = "ffe8b20d9b9b4728a7b0cf22eb4b38e9"
V7_MONITOR, V7_PRIOR_VACANCY = __EXACT_CENSUS_ROWS__
V7_PRE_INTENT_FAILURE = {
    "dispatch_request": V7_PRIOR_V6_ATTEMPT,
    "failed_before_authority": True,
    "reason": "EXACT_EMPTY_CENSUS_NO_UNATTESTED_OR_CHANGED_NUMBERED_STEP",
    "safe_failure_receipt_SHA256": "982655570162943f7a8b73beccc8afff8df4f4e00546b97afcb418374bd6c961",
    "stopped_keeper_accounting_receipt_SHA256": "2240175a00a4a11cc128036cc0e76c15a120e507872d8f0df658da19da325a09",
    "original_vacancy_receipt_SHA256": "75d2e946d2d68441273915b8aa830a7775b17c3801b1a22423b4bc31dc2f7059",
    "original_vacancy_stdout_SHA256": "7ba635ee78e22d537739895f09b18ca245ce51996a5637399e552b52156150a0",
    "complete_historical_census_SHA256": V7_CENSUS_SHA256,
}


def v7_known_role(row):
    if row[0] == V7_MONITOR[0]:
        return row == V7_MONITOR
    if row[0] == V7_PRIOR_VACANCY[0]:
        return row == V7_PRIOR_VACANCY
    return (row[5] == NODE and
            (row[2:4] == ["COMPLETED", "0:0"] or
             (row[0] == PARENT + ".5976" and row[2:4] == ["FAILED", "2:0"])) and
            set(tres(row[6])) == {"cpu", "mem", "node"} and tres(row[6])["node"] == "1")


def v7_predecessor(release, grant, post):
    need(release["previous_V6_pre_intent_failure"] == grant["previous_V6_pre_intent_failure"] == V7_PRE_INTENT_FAILURE
         and grant.get("dispatch_request") not in (V7_PRIOR_V6_ATTEMPT, V7_PRIOR_OBSERVATION)
         and release["observation_request"] not in (V7_PRIOR_V6_ATTEMPT, V7_PRIOR_OBSERVATION)
         and int(NUMBERED.fullmatch(post[0])[1]) > int(NUMBERED.fullmatch(V7_PRIOR_VACANCY[0])[1])
         and utc(post[7]) >= utc(V7_PRIOR_VACANCY[8]),
         "EXACT_V7_NEW_ZERO_GRES_OBSERVATION_AND_V6_PRE_INTENT_FAILURE")
    known = release["known_zero_GRES_rows"]
    need(type(known) is list and all(known.count(row) == 1 for row in (V7_MONITOR, V7_PRIOR_VACANCY)),
         "EXACT_V7_ORIGINAL_39_NODE_OBSERVER_AND_PRIOR_VACANCY")


def v7_unused_gpu_scope(provenance):
    if provenance["custody_kind"] != EMPTY:
        return
    for path in ("authority", "resumed", "keeper-outcome.json", "native-outcome.json", "native-intent.json"):
        need(not os.path.lexists(ROOT / path), "EXACT_V7_REUSE_STAGE_WITHOUT_PRIOR_NATIVE_ATTEMPT")


def v7_exact_multi_node(row, nodes):
    if len(nodes) > 1 or row[0] == V7_MONITOR[0]:
        need(row == V7_MONITOR and len(nodes) == 39 and NODE in nodes,
             "EXACT_V7_ONLY_ORIGINAL_CLOSED_39_NODE_ZERO_GRES_OBSERVER")


def v7_exact_controller(fields, nodes):
    step = fields["StepId"]
    if len(nodes) > 1 or step == V7_MONITOR[0]:
        need(step == V7_MONITOR[0] and len(nodes) == 39 and NODE in nodes and
             fields["NodeList"] == V7_MONITOR[5] and fields["State"] == "COMPLETED" and
             fields.get("Name") == V7_MONITOR[1] and fields.get("TRES") == V7_MONITOR[6],
             "EXACT_V7_ONLY_MATCHING_TERMINAL_39_NODE_CONTROLLER_ROW")
