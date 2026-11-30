def warmup_actual():
    root = RESULTS / ("vizwiz-native-warmup-cpu-" + WARM_REQUEST)
    path = root / ("worker-" + WARM_REQUEST) / "result.json"
    actual = document(path, 16384, WARM_WORKER)
    need(actual["request"] == WARM_REQUEST and actual["step"] == WARM_ROW[0] and actual["passed"] is True and
         actual["source_manifest_SHA256"] == WARM_SOURCE_MANIFEST and
         actual["GPU_GO"] is actual["training_ready"] is False and actual["actual_optimizer_updates"] == 0 and
         actual["actual_model_loads"] == 0 and actual["native_scheduler_call_chain"] ==
         ["SwiftMixin", "OptimizerCallback", "HFTrainer", "HFGetScheduler", "HFCosineScheduler"],
         "EXACT_ORIGINAL_6155_CPU_NATIVE_SCHEDULER_PROOF")
    need(actual["warmup"] == dict(effective_warmup_steps=1, explicit_integer_override=False, nominal_steps=25,
         warmup_ratio=.03, warmup_steps_representation="migrated_ratio_float", warmup_steps_stored=.03) and
         actual["scheduler"]["LR_before_update_positions_1_2_3"] == [0.0, .0001, 9.957224306869053e-05] and
         actual["scheduler"]["dummy_parameter_changed"] is False and actual["scheduler"]["optimizer_step_calls"] == 0 and
         actual["scheduler"]["scheduler_only_advances"] == 2, "EXACT_ACTUAL_ZERO_UPDATED_LR_POSITIONS")


def qualify_overlay(proof, request):
    worker, row = proof["worker"], proof["row"]
    probe = worker["probe_request"]
    need(UUID.fullmatch(probe) and probe != request and probe not in (WARM_REQUEST, NEUTRAL_REQUEST, OLD_SCOPE,
         "c96ef5de64904da7a94590da15e57ff6") and
         worker == dict(passed=True, probe_request=probe, authority_alias=str(AUTHORITY_ALIAS),
                        disjoint_authority_readonly=True, output_writable=True, source_manifest_SHA256=COMPUTE_SHA,
                        input_binding_SHA256=INPUT_SHA, observer_SHA256=OBS_SHA, verified_overlays=5,
                        actual_model_loads=0, actual_optimizer_updates=0, GPU_GO=False) and
         type(row) is list and len(row) == 9 and NUMBERED.fullmatch(row[0]) and
         int(NUMBERED.fullmatch(row[0])[1]) > 6155 and row[1:4] ==
         ["vizwiz-warmup-overlay-preflight-" + probe[:12], "COMPLETED", "0:0"] and row[5] == NODE and
         tres(row[6]) in ({"cpu": "2", "mem": "8G", "node": "1"}, {"cpu": "2", "mem": "8192M", "node": "1"}),
         "EXACT_FUTURE_INDEPENDENT_OVERLAY_CPU_ROW_AND_WORKER")
    end(row, lambda item: item[2:4] == ["COMPLETED", "0:0"], time.time())
    pin = proof["stdout_SHA256"]
    need(HEX.fullmatch(pin), "EXACT_OVERLAY_ORIGINAL_STDOUT_PIN")
    raw = read(scope(probe) / "overlay-preflight.stdout", 16384, pin, private=True)
    need(json.loads(raw.decode().splitlines()[-1]) == worker, "EXACT_OVERLAY_ORIGINAL_STDOUT_WORKER")
    return row


def require_qualification_accounting(clock, overlay):
    expected = (WARM_ROW, overlay)
    need(sorted(accounting(clock, [row[0] for row in expected])) == sorted(expected),
         "EXACT_CURRENT_6155_AND_NEW_OVERLAY_UTC_ACCOUNTING")


def holder_after_overlay(release, request, terminal, overlay, now):
    holder, pci = handoff(release, request, terminal, now)
    need(int(NUMBERED.fullmatch(holder[0])[1]) >= 6146, "EXACT_CURRENT_6146_OR_LATER_OWNED_HOLDER")
    if release["kind"] == "OBSERVED_OWNED_SYNTHETIC_RELEASE":
        need(utc(overlay[8]) <= release["signal"]["epoch"], "QUALIFIED_OVERLAY_BEFORE_INTENTIONAL_OWNED_RELEASE")
    return holder, pci


def overlay_argv(request, fixture_authority, fixture_pre):
    need(HEX.fullmatch(fixture_authority) and HEX.fullmatch(fixture_pre) and fixture_authority != fixture_pre,
         "EXACT_DISTINCT_PROBE_FIXTURE_PINS")
    argv = mount_args(request, fixture_authority, fixture_pre)
    need(argv.count("--rocm") == 1, "EXACT_PROD_MOUNT_REFERENCE")
    argv.remove("--rocm")
    prefix, sep, _ = argv[-1].partition("exec /usr/bin/python3")
    need(sep and argv[-1].count("exec /usr/bin/python3") == 1, "EXACT_PROD_GUEST_SHELL")
    argv[-1] = prefix + "export CUDA_VISIBLE_DEVICES=-1 HIP_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1; exec "
    argv[-1] += shlex.join(["/usr/bin/python3", "-B", "-u", "/check/worker.py", "verify-authority-mount",
                           "--manifest-sha", COMPUTE_SHA, "--probe-request", request, "--authority-sha",
                           fixture_authority, "--pre-sha", fixture_pre])
    return argv
