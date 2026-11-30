V6_SCOPE = "14e39eff7c604b4ca6fa80e5e6aea8aa"
V6_STAGE = "1e138a241b9066749d1b5ef58156ba64a6f2b582d1998ecc65e7490df2fd4feb"
V6_PREVIEW = "4c54f241b7849ed047a6ed7647ddbbe4697456f167732a8b1812ec78fe617422"
V6_STAGE_ROW = ["1103606.5979", "gemma-usgs72-resume21-14e39eff7c60-stage", "COMPLETED", "0:0", "4",
                NODE, "cpu=2,mem=8G,node=1", "2026-11-30T06:51:25", "2026-11-30T06:51:29"]
EMPTY = "EMPTY_AFTER_NATURAL_TERMINAL"
LIVE = "OBSERVED_HOLDER_RELEASE"


def standstill_pins(release, owner, row, now, *, independent=True):
    wave = release["standby_request"]
    pins = release["original_standby_SHA256"]
    need(type(wave) is str and re.fullmatch(r"[0-9a-f]{32}", wave) and
         type(pins) is dict and set(pins) == {"submission", "expected", "worker", "terminal"} and
         all(type(pin) is str and HEX.fullmatch(pin) for pin in pins.values()),
         "EXACT_ORIGINAL_NATURAL_HOLDER_RECEIPT_PINS")
    label = f"training80-dcu-standby-{wave[:12]}-{NODE}"
    need(row[1] == label and tres(row[6]) == {"cpu": "8", "gres/dcu": "8", "mem": "16G", "node": "1"} and
         int(NUMBERED.fullmatch(row[0])[1]) >= int(NUMBERED.fullmatch(LAST_OBSERVED_HOLDER)[1]),
         "EXACT_ORIGINAL_NATURAL_EIGHT_CARD_ROW")
    root = R / "results" / ("training80-dcu-standby-" + wave)
    def owned(path, pin, cap):
        info = owner.canonical(path, stat.S_ISREG)
        need(info.st_uid == UID and not stat.S_IMODE(info.st_mode) & 0o022, "EXACT_OWNER_STANDBY_FILE")
        return owner.document(path, pin, cap)

    submission = owned(root / "submission-receipt.json", pins["submission"], 64 << 10)
    expected = owned(root / NODE / "expected.json", pins["expected"], 16 << 10)
    worker = owned(root / NODE / "worker.json", pins["worker"], 16 << 10)
    terminal = owned(root / NODE / "terminal.json", pins["terminal"], 16 << 10)
    records = [record for record in submission["submit_records"] if record["node"] == NODE]
    seconds, pci = expected["seconds"], expected["pci"]
    need(submission["request"] == wave and submission["synthetic"] is True and
         len(records) == 1 and records[0]["parent"] == PARENT and records[0]["label"] == label and
         records[0]["worker_seconds"] == seconds and
         (expected["node"], expected["parent"], expected["label"], expected["request"]) == (NODE, PARENT, label, wave) and
         (worker["node"], worker["step"], worker["synthetic"]) == (NODE, row[0], True) and
         type(worker["worker_pid"]) is int and worker["worker_pid"] > 1 and
         len(pci) == len(set(pci)) == 8 and sorted(worker["pci"]) == sorted(pci) and
         (not independent or sorted(release["post_physical"]["pci"]) == sorted(pci)) and
         (terminal["node"], terminal["step"], terminal["state"]) == (NODE, row[0], "WORKER_RETURNED"),
         "EXACT_NATURAL_STANDBY_ACCOUNTABLE_WORKER_IDENTITY")
    need(type(seconds) is int and 120 <= seconds <= 10800 and
         all(type(item) in (int, float) and math.isfinite(item) for item in (worker["epoch"], terminal["epoch"])) and
         utc(row[7]) - 1 <= worker["epoch"] <= worker["epoch"] + seconds <= terminal["epoch"] <= utc(row[8]) + 1 and
         terminal["epoch"] <= now + 1, "EXACT_NATURAL_STANDBY_WORKER_DEADLINE")
    need(release["no_incumbent_signal"] is True and "holder_observed_running_row" not in release and
         "holder_live_witness_SHA256" not in release, "EXACT_NO_SIGNAL_NO_SYNTHETIC_RUNNING_CLAIM")
    return pins["terminal"], sorted(pci)


def validate_empty_grant(grant):
    need(REQUEST == V6_SCOPE and STAGE_SHA == V6_STAGE and STAGE_ROW == V6_STAGE_ROW and
         PREFLIGHT_SHA == V6_PREVIEW and PORT == 49353 and
         HEX.fullmatch(grant["holder_terminal_SHA256"]) and HEX.fullmatch(grant["holder_release_SHA256"]) and
         "holder_live_witness_SHA256" not in grant, "EXACT_5979_NATURAL_EMPTY_ADMISSION_SCOPE")


def select_release(release, grant, owner, port, terminal, now, static_receipt):
    kind = grant.get("custody_kind", LIVE)
    observed = release["post_physical"]
    if kind == EMPTY and observed.get("custody_observation_kind") == "EMPTY_NODE_AFTER_ORIGINAL_TERMINAL":
        # The snapshot itself used the unchanged pre-style KFD/FD/PCI/port contract.
        # It witnessed an already closed foreign step and therefore never asserts reaping it.
        actual_physical = owner.physical
        proxy = SimpleNamespace(physical=lambda data, run, phase: actual_physical(data, run, "pre"))
        holder, post, shape = verify_release(release, proxy, port, terminal, now)
        need(post[1] == "gemma-resume21-vacancy-" + release["observation_request"][:12] and
             tres(post[6]) == {"cpu": "2", "mem": "2G", "node": "1"} and
             observed["original_holder_step"] == holder[0] and observed["original_holder_live_PIDs"] == [] and
             observed["original_holder_terminal_SHA256"] == grant["holder_terminal_SHA256"] and
             "held_reaped" not in observed and "owned_registry_present" not in observed,
             "EXACT_VACANCY_INDEPENDENT_FORMER_SCOPE_SCAN")
    else:
        holder, post, shape = verify_release(release, owner, port, terminal, now)
    need(kind in (LIVE, EMPTY), "EXACT_TYPED_ADMISSION_CUSTODY")
    if kind == LIVE:
        need(release.get("custody_kind", LIVE) == LIVE, "EXACT_TYPED_LIVE_RELEASE")
        verify_holder_witness(release, grant, now)
        need(static_receipt["installed_epoch"] <= utc(holder[8]) + 1, "STATIC_HOST_PROOF_BEFORE_HOLDER_RELEASE")
        provenance = dict(custody_kind=LIVE, holder_live_witness_SHA256=grant["holder_live_witness_SHA256"])
        return holder, post, shape, provenance
    validate_empty_grant(grant)
    need(release["custody_kind"] == EMPTY and release["request"] == REQUEST and release["parent"] == PARENT and
         release["node"] == NODE and release["stage_SHA256"] == STAGE_SHA and release["preflight_SHA256"] == PREFLIGHT_SHA and
         holder[0] == grant["bound_holder_step"] and
         release["holder_owner_SHA256"] == grant["holder_owner_SHA256"] == release["original_standby_SHA256"]["expected"] and
         release["original_standby_SHA256"]["worker"] == grant["holder_worker_SHA256"],
         "EXACT_EMPTY_RELEASE_SCOPE_AND_GRANT")
    terminal_pin, _ = standstill_pins(release, owner, holder, now)
    known = release["known_zero_GRES_rows"]
    need(type(known) is list and len(known) <= 32 and all(type(row) is list and len(row) == 9 and
         all(type(field) is str for field in row) and row[5] == NODE and
         (row[2:4] == ["COMPLETED", "0:0"] or
          (row[0] == PARENT + ".5976" and row[2:4] == ["FAILED", "2:0"])) and
         set(tres(row[6])) == {"cpu", "mem", "node"} and tres(row[6])["node"] == "1" and
         row_closed(row, terminal, now) >= utc(holder[8]) and utc(row[7]) >= utc(holder[8]) for row in known),
         "EXACT_ATTESTED_PRIOR_ZERO_GRES_ROWS")
    floor = int(NUMBERED.fullmatch(holder[0])[1])
    need(len({row[0] for row in [holder, post, *known]}) == len(known) + 2 and
         all(int(NUMBERED.fullmatch(row[0])[1]) > floor and utc(row[8]) <= utc(post[7]) for row in known) and
         (int(NUMBERED.fullmatch(STAGE_ROW[0])[1]) <= floor or STAGE_ROW in known) and
         terminal_pin == grant["holder_terminal_SHA256"] and
         0 <= now - utc(post[8]) <= 300 and static_receipt["installed_epoch"] <= utc(post[7]) + 1,
         "EXACT_NATURAL_SOURCE_STATIC_AND_RECENT_INDEPENDENT_POST")
    return holder, post, shape, dict(custody_kind=EMPTY, holder_terminal_SHA256=terminal_pin)


def admission_site(clock, controller, base, holder, post, allowed, query, release, provenance):
    if provenance["custody_kind"] == LIVE:
        return check_site(clock, controller, base, holder, post, allowed, query)

    # Reuse the existing live allocation/squeue/controller/terminal checks over one
    # coherent accounting view. Apply the extra exact-row census to that same view.
    rows = []
    original = controller.rows
    def capture(active_clock):
        rows.extend(original(active_clock))
        return rows
    controller.rows = capture
    try:
        check_site(clock, controller, base, holder, post, allowed, query)
    finally:
        controller.rows = original
    floor = int(NUMBERED.fullmatch(holder[0])[1])
    accepted = {row[0]: row for row in [post, *release["known_zero_GRES_rows"], *([allowed] if allowed else [])]}
    actual = {}
    for row in rows:
        match = NUMBERED.fullmatch(row[0])
        if match is None or int(match[1]) <= floor:
            continue
        if NODE in hosts(row[5], clock, query):
            need(row[0] in accepted and row == accepted[row[0]] and row[0] not in actual,
                 "EXACT_EMPTY_CENSUS_NO_UNATTESTED_OR_CHANGED_NUMBERED_STEP")
            actual[row[0]] = row
    need(actual == accepted, "EXACT_EMPTY_CENSUS_ALL_ATTESTED_ROWS_PRESENT")
    # scontrol can retain terminal records. Ignore only the exact history/role
    # already admitted above; unknown target steps are rejected even if terminal.
    for line in query(["scontrol", "show", "step", PARENT, "--oneliner"], clock).splitlines():
        fields = field_map(line, " ")
        step = fields["StepId"]
        if step in (PARENT + ".batch", PARENT + ".extern"):
            continue
        match = NUMBERED.fullmatch(step)
        need(match is not None and "NodeList" in fields and "State" in fields, "EXACT_EMPTY_CONTROLLER_STEP_SCHEMA")
        if NODE in hosts(fields["NodeList"], clock, query):
            need(fields["State"] in base.slurm_accounting.TERMINAL and
                 ((int(match[1]) < floor) or (step == holder[0] and fields["State"] == "COMPLETED") or
                  (step in accepted and fields["State"] == accepted[step][2])),
                 "EXACT_EMPTY_CONTROLLER_NO_NEW_OR_UNKNOWN_STEP")
    queue = query(["squeue", "--steps", "-h", "-j", PARENT, "-o", "%i|%N"], clock)
    need(all(NODE not in hosts(placement, clock, query)
             for _, placement in base.contract.parse_step_membership(queue)), "EXACT_EMPTY_FINAL_SQUEUE_NODE")


def vacancy_observer(args, owner, base, query=run_query):
    step = on_step(False)
    need(REQUEST == V6_SCOPE and STAGE_SHA == V6_STAGE and STAGE_ROW == V6_STAGE_ROW and
         PREFLIGHT_SHA == V6_PREVIEW and PORT == 49353 and
         re.fullmatch(r"[0-9a-f]{32}", args.observation) and args.observation != REQUEST,
         "EXACT_STAGED_VACANCY_OBSERVER")
    proof = owner.document(args.holder_evidence, args.holder_evidence_sha, 64 << 10)
    holder = proof["holder_row"]
    need(type(holder) is list and len(holder) == 9 and all(type(field) is str for field in holder) and
         NUMBERED.fullmatch(holder[0]) and holder[0] != step, "EXACT_VACANCY_ORIGINAL_HANDLE")
    clock = base.contract.Clock(time.time())
    actual = accounting(clock, [holder[0]], query, since="2026-11-22T00:00:00")
    need(proof["request"] == REQUEST and proof["custody_kind"] == EMPTY and holder[0] != step and
         holder[5] == NODE and holder[2:4] == ["COMPLETED", "0:0"] and actual == [holder],
         "EXACT_INDEPENDENT_CURRENT_ORIGINAL_TERMINAL")
    row_closed(holder, base.slurm_accounting.is_terminal, time.time())
    terminal_pin, pci = standstill_pins(proof, owner, holder, time.time(), independent=False)
    base.snapshot.NODE = NODE
    value = base.snapshot.snapshot(False)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", PORT))
    leftover = sorted(set(step_leftovers(holder[0])))
    need(not leftover, "EXACT_FORMER_HOLDER_NO_LIVE_SCOPE_PROCESSES")
    value.update(request_id=args.observation, phase="pre", master_port=PORT, master_port_available=True,
                 custody_observation_kind="EMPTY_NODE_AFTER_ORIGINAL_TERMINAL", original_holder_step=holder[0],
                 original_holder_live_PIDs=leftover, original_holder_terminal_SHA256=terminal_pin)
    shape = dict(request=args.observation, boot_id=value["boot_id"], port=PORT, pci=pci)
    need(owner.physical(value, shape, "pre") == step, "EXACT_VACANCY_OBSERVER_NUMBERED_AND_CLEAR")
    return value


def persist_custody(path, raw):
    with path.open("xb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())


def read_custody(data, run, authority, owner, clock, base, query):
    kind = data.get("custody_kind", LIVE)
    need(kind in (LIVE, EMPTY) and run.get("custody_kind", LIVE) == kind and
         HEX.fullmatch(data["holder_release_SHA256"]) and
         data["holder_release_SHA256"] == run["holder_release_SHA256"], "INDEPENDENT_TYPED_CUSTODY_BINDING")
    if kind == LIVE:
        return kind
    pinned = owner.document(authority / "empty-custody.json", data["holder_release_SHA256"], 64 << 10)
    grant = dict(custody_kind=kind, bound_holder_step=pinned["holder_row"][0],
                 holder_release_SHA256=data["holder_release_SHA256"], holder_terminal_SHA256=data["holder_terminal_SHA256"],
                 holder_owner_SHA256=pinned["holder_owner_SHA256"], holder_worker_SHA256=pinned["original_standby_SHA256"]["worker"])
    holder, post, shape, provenance = select_release(pinned, grant, owner, PORT, base.slurm_accounting.is_terminal,
                                                      data["epoch"], static_proof(owner))
    need(provenance["holder_terminal_SHA256"] == run["holder_terminal_SHA256"] and
         all(run[key] == shape[key] for key in ("boot_id", "pci", "port")) and
         data["epoch"] == run["epoch"], "INDEPENDENT_NATURAL_CUSTODY_PROVENANCE")
    expected = [holder, post, *pinned["known_zero_GRES_rows"]]
    actual = accounting(clock, [row[0] for row in expected], query, since="2026-11-22T00:00:00")
    need(sorted(actual) == sorted(expected), "INDEPENDENT_CUSTODY_UTC_ACCOUNTING")
    return kind
