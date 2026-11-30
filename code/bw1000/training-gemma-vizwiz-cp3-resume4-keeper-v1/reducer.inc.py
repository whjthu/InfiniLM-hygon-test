def reducer(root, request, clock, binding, binding_sha):
    entry = root / "native/entry.json"
    if entry.is_file():
        data = document(entry, private=True)
        need(data["request"] == request and data["observer_SHA256"] == CP4_OBS_SHA
             and data["resume4_inputs_SHA256"] == binding_sha and HEX.fullmatch(data["config_SHA256"])
             and data["planned_rank_forward_occurrences"] == 32 and data["planned_optimizer_updates"] == 1
             and data["planned_native_checkpoint"] == 4, "EXACT_WORKER_CP4_ENTRY_AND_CONFIG")
    output = root / "terminal-reduction.json"
    argv = [HOST, "-I", "-S", "-B", str(PACKAGE / "cp4_reduce.py"), "--binding", str(binding),
            "--binding-sha", binding_sha, "--request", request, "--train", str(root / "native/train"), "--output", str(output)]
    proc = subprocess.run(argv, capture_output=True, timeout=min(45, clock.left(WHOLE, 3)), check=False)
    raw = read(output, 2 << 20)
    result = json.loads(raw)
    need(result["request"] == request and result["planned_ranks"] == 8
         and result["planned_forward_occurrences"] == 32 and result["planned_optimizer_boundaries"] == 1,
         "EXACT_CP4_REDUCTION_DENOMINATOR")
    return dict(attempted=True, GPU_witness_entry_present=entry.is_file(), returncode=proc.returncode,
                SHA256=sha256(raw).hexdigest(), native_training_contract_passed=entry.is_file()
                and proc.returncode == 0 and result["native_training_contract_passed"] is True)
