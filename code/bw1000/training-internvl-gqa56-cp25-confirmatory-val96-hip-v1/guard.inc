OLD = R / "training-internvl-gqa-val96-paired-hip-v3"
CPU_ROW = [
    "1103606.5378", "training-internvl-gqa56-cp25-confirmatory-val96-native-cpu-chunked-closure-v3",
    "COMPLETED", "0:0", "28", NODE, "cpu=4,mem=8G,node=1",
    "2026-11-28T17:14:46", "2026-11-28T17:15:14",
]


def prior_evidence():
    need(account("1103606.5378") == [CPU_ROW], "Actual new native CPU terminal differs")
    data.read(INPUTS.parent / "verified-upload.json", 65536, UPLOAD_PIN)
    prompts = data.inputs(INPUTS, native.INPUT_SHA)
    native.prior_input_proof(INPUT_PROOF, prompts)
    old = read(OLD / "outcome.json", 65536,
               "a5cb1110bdab17f28dda15fbf615345becd221bfa2561f153963c79b83c110c7")
    clean = read(OLD / "post-devices.json", 65536,
                 "fe96f585be655358bbcb2bc09899ca0ca0442cadb2793bf0cb22a1744359c287")
    gpu = account("1103606.4444")
    post = account("1103606.4445")
    need(terminal(gpu) and terminal(post) and gpu[0][2:7] ==
         ["COMPLETED", "0:0", "86", NODE, "cpu=48,gres/dcu=8,mem=224000M,node=1"]
         and post[0][2:7] == ["COMPLETED", "0:0", "1", NODE, "cpu=2,mem=4G,node=1"]
         and gpu[0][1] == "training-internvl-gqa-val96-paired-hip-v3-gpu"
         and post[0][1] == "training-internvl-gqa-val96-paired-hip-v3-post"
         and old["request"] == "8a65a847659c47c497ebd8e1508a958b"
         and old["actual_step"] == gpu[0][0] and old["post_step"] == clean["step"] == post[0][0]
         and old["fresh_clean_post"] is True and clean["full_fd_inventory_performed"] is True
         and clean["kfd_holder_count"] == 0, "Previous scope must be consumed and clean")
    data.read(CHECKPOINT.parents[1] / "checkpoint-25-files.json", 65536, native.INVENTORY_SHA)


def prepare_controller(epoch):
    need(WORK == R / LABEL and epoch <= time.time() <= epoch + 65, "Fresh scoped preparation")
    prior_evidence()
    save("prepare-intent.json", {"request": REQUEST, "epoch": epoch})
    prepare = launch_phase("prepare", epoch)
    prepare_raw = data.read(WORK / "prepare-devices.json", 65536)
    save("prepare-complete.json", {"request": REQUEST, "step": prepare["step"],
                                   "observed_epoch": time.time(), "prepare_SHA256": data.digest(prepare_raw)})
    return 0


def root_released(epoch):
    need(WORK == R / LABEL and epoch <= time.time() <= epoch + 65, "Fresh scoped launch")
    claim = read(WORK / "original-claim.json")
    raw = data.read(WORK / "handoff.json", 8192, claim["private_deployment_SHA256"])
    grant = json.loads(raw)
    need(claim["request"] == grant["request"] == REQUEST and claim["experiment"] == LABEL
         and claim["root_GPU_GO"] is True and claim["formal_domain_delivery"] is False
         and claim["resources"] == {"CPU": 48, "memory_MiB": 224000, "DCUs": 8}
         and claim["source_manifest_SHA256"] == data.digest(data.read(HERE / "SOURCE.json", 65536))
         and 0 <= time.time() - grant["issued_epoch"] <= 65, "Exact current root authority required")
    done = read(WORK / "prepare-complete.json", 65536, grant["prepare_complete_SHA256"])
    prepared = read(WORK / "prepare-devices.json", 65536, done["prepare_SHA256"])
    ready_rows = account(prepared["step"])
    need(done["request"] == REQUEST and done["step"] == prepared["step"]
         and 0 <= grant["issued_epoch"] - done["observed_epoch"] <= 600
         and terminal(ready_rows) and ready_rows[0][1] == LABEL + "-prepare"
         and ready_rows[0][2:4] == ["COMPLETED", "0:0"] and ready_rows[0][5] == NODE
         and set(ready_rows[0][6].split(",")) == {"cpu=2", "mem=4G", "node=1"},
         "Actual prior source/placement preparation required")
    need(prepared["node"] == NODE and len(set(prepared["pci"])) == 8
         and prepared["cpu_sha"] == native.PROCESSED_INPUT_SHA
         and prepared["model_views"] == 20 and prepared["mount_members"] == 18,
         "New original-model and CPU-input qualification differs")
    step = grant["standby_step"]
    request = grant["standby_request"]
    need(re.fullmatch(PARENT + r"\.\d+", step) and re.fullmatch("[0-9a-f]{32}", request),
         "Invalid designated holder identity")
    label = "training80-dcu-standby-" + request[:12] + "-" + NODE
    directory = R / ("training80-dcu-standby-" + request) / NODE
    expected = read(directory / "expected.json", 65536, grant["standby_expected_sha"])
    worker = read(directory / "worker.json", 65536, grant["standby_worker_sha"])
    rows = account(step)
    need(terminal(rows) and rows[0] == grant["standby_terminal_row"]
         and rows[0][1:4] == [label, "COMPLETED", "0:0"]
         and rows[0][5:7] == [NODE, "cpu=8,gres/dcu=8,mem=16G,node=1"]
         and expected["label"] == label and expected["parent"] == PARENT
         and expected["node"] == worker["node"] == NODE and worker["step"] == step
         and worker["synthetic"] is True and sorted(worker["pci"]) == sorted(expected["pci"]) == prepared["pci"],
         "Designated owned standby must be completed")
    ended = datetime.fromisoformat(rows[0][8]).replace(tzinfo=timezone.utc).timestamp()
    need(done["observed_epoch"] <= ended + 1 and ended <= grant["issued_epoch"] + 1
         and placement() == ({}, set()), "Standby return chronology or live placement differs")
    need(not account(PARENT, LABEL + "-gpu"), "This GPU scope was already consumed")
    prior_evidence()
    return prepared


def prediction_denominator(step, summary, merge_error):
    counts = {arm: Counter() for arm in data.ARMS}
    for rank in range(8):
        folder = WORK / f"rank-{rank}"
        try:
            witness = read(folder / "device.json")
            owned = (witness["step"], witness["request"], witness["rank"]) == (step, REQUEST, rank)
        except (OSError, ValueError, KeyError, TypeError):
            owned = False
        for arm in data.ARMS:
            for slot in native.rank_slots(rank, 8):
                status = "missing"
                if owned:
                    try:
                        row = read(folder / f"{arm}-{slot:03d}.json", 65536)
                        candidate = row["status"]
                        if row["slot"] == slot and candidate in {"cap", "eos", "error", "missing"}:
                            status = candidate
                    except (OSError, ValueError, KeyError, TypeError):
                        pass
                counts[arm][status] += 1
    return {"request": REQUEST, "step": step, "planned": 192, "gold_read": False,
            "sealed": summary is not None, "merge_error": merge_error,
            "counts": {arm: dict(count) for arm, count in counts.items()}}


def independent_terminal():
    gpu = account(PARENT, LABEL + "-gpu")
    post = account(PARENT, LABEL + "-post")
    need(terminal(gpu) and terminal(post) and gpu[0][5] == post[0][5] == NODE
         and set(gpu[0][6].split(",")) == {"cpu=48", "gres/dcu=8", "mem=224000M", "node=1"}
         and post[0][2:4] == ["COMPLETED", "0:0"]
         and set(post[0][6].split(",")) == {"cpu=2", "mem=4G", "node=1"}
         and post[0][7] >= gpu[0][8], "Exact terminal GPU and independent post required")
    before = read(WORK / "pre-devices.json")
    after = read(WORK / "post-devices.json")
    need(after["step"] == post[0][0] and before["pci"] == after["pci"]
         and before["boot_id"] == after["boot_id"] and after["kfd_holder_count"] == 0
         and after["full_fd_inventory_performed"] is True, "Independent physical return differs")
    result = read(WORK / "outcome.json")
    need(result["request"] == REQUEST and result["actual_step"] == gpu[0][0]
         and result["post_step"] == post[0][0] and result["gold_read"] is False,
         "Outcome identity differs")
    denominator = read(WORK / "prediction-denominator.json")
    need(denominator["request"] == REQUEST and denominator["step"] == gpu[0][0]
         and denominator["planned"] == 192 and set(denominator["counts"]) == set(data.ARMS)
         and all(sum(group.values()) == 96 for group in denominator["counts"].values()),
         "Full failure denominator required")
    if result["sealed_paired_predictions"] is not None:
        need(gpu[0][2:4] == ["COMPLETED", "0:0"] and denominator["sealed"] is True,
             "Successful seal cannot precede actual GPU completion")
    print(json.dumps({"request": REQUEST, "gpu_accounting": gpu[0], "post_accounting": post[0],
                      "physical_released": True, "counts": denominator["counts"],
                      "prediction_seal": result["sealed_paired_predictions"],
                      "gold_read": False}, sort_keys=True), flush=True)
    return 0
