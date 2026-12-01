"""Resume the two distinct CP22 Muon states through the original nominal endpoint."""
from hashlib import sha256
import math

import cp22_ancestry as old
from pair import CACHE_SHA, CP20, CP20_PIN, ROOT, apply_muon, delta, need, pinned, write


PARENT, NODE = "1103606", "f13r3n13"
PRIOR_REQUEST = "2d8d640bf6624854be44c80b5d655c79"
PRIOR_GPU, PRIOR_READER = "1103606.6417", "1103606.6439"
PRIOR_LABEL = "training-hunyuanvideo-t09-cp22-pair-" + PRIOR_REQUEST[:12]
PRIOR_RUN = ROOT / "results" / PRIOR_LABEL
PRIOR_ARMS = PRIOR_RUN / "outputs/hunyuanvideo-1.5/train" / PRIOR_LABEL / "step22-paired"
PRIOR_SUMMARY = "e713074d8802072a869a806ac531996ac656ac8c4ada8d1b3bc71eee6b68baec"
PRIOR_TERMINAL = "5d36ff0a93ddbc12548408f953017ea33218fc36c4977909c8ec8103f2a31841"
READBACK_SHA = "749a636dd18f4b2f4d510c117b85807893122dcd11e0f00c8a1e2fc5527368fb"
LABEL = "training-hunyuanvideo-t09-cp25-pair-"
ARM_PINS = {
    "native_rate": (7479771, "8c5ac1e4133df156dc473c7a294abe259b8b1d1622b5bbb0b62113b4671cf226"),
    "half_rate": (7479771, "885810169f3e09e330d6c54c9d2483c15c201952114c97903df54deb64982cff"),
}
STEPS = (23, 24, 25)
PLANNED = len(STEPS) * len(ARM_PINS)
LR = old.LR
SAMPLED = old.SAMPLED
integrity = old.integrity
read_json = old.read_json


def coordinate(step):
    need(step in STEPS, "EXACT_NATIVE_STEP_IN_CP23_TO25_WINDOW")
    return dict(global_optimizer_step=step, measured_step=step - 5, cache_cursor=0)


def source_proofs(archive_path):
    source = read_json(archive_path, 32768, READBACK_SHA)
    reader = source["verified_readback"]
    terminal = read_json(PRIOR_RUN / "independent-terminal.json", 32768, PRIOR_TERMINAL)
    summary = read_json(PRIOR_ARMS / "summary.json", 32768, PRIOR_SUMMARY)
    need(source["accounting"][:4] == [PRIOR_READER, "training-hunyuanvideo-t09-cp22-readback", "COMPLETED", "0:0"]
         and reader["native_step"] == PRIOR_GPU and reader["independent_reader_step"] == PRIOR_READER
         and reader["count"] == 2 and reader["without_device_init"] is True and reader["device_restore_verified"] is False
         and terminal["request"] == PRIOR_REQUEST and terminal["gpu"][0] == PRIOR_GPU
         and terminal["post"][0] == "1103606.6418" and terminal["passed"] is terminal["independent_post_clear"] is True
         and terminal["summary_SHA256"] == PRIOR_SUMMARY and terminal["actual_updates"] == 2
         and summary["implementation"]["request"] == PRIOR_REQUEST
         and summary["implementation"]["actual_gpu_step"] == PRIOR_GPU
         and summary["step"] == 22 and summary["valid_arms"] == 2 and summary["nominal_steps"] == 25
         and summary["ending_adapters_differ"] is reader["ending_adapters_differ"] is True,
         "EXACT_6417_GPU_6418_POST_6439_INDEPENDENT_CP22")
    for arm, pin in ARM_PINS.items():
        record, proof = summary["arms"][arm], reader["arms"][arm]
        need((record["checkpoint_bytes"], record["checkpoint_SHA256"]) ==
             (proof["checkpoint_bytes"], proof["checkpoint_SHA256"]) == pin
             and record["arm"] == arm and record["global_step"] == proof["global_step"] == 22
             and record["cache_SHA256"] == CACHE_SHA and record["applied_lr"] == [LR],
             "EXACT_CP22_ARM_MAPPING_AND_CACHE")
        pinned(PRIOR_ARMS / arm / "checkpoint-22/state.pt", pin[0], pin)
    pinned(CP20, CP20_PIN[0], CP20_PIN)
    ancestry = read_json(old.PRIOR_ARMS / "summary.json", 32768, old.PRIOR_SUMMARY_PIN)
    return summary, ancestry


def load_arm(provider, base, summary, ancestry, arm):
    pin = ARM_PINS[arm]
    path = PRIOR_ARMS / arm / "checkpoint-22/state.pt"
    pinned(path, pin[0], pin)
    payload = provider.load_checkpoint(path)
    pinned(path, pin[0], pin)
    incoming21 = old.input_contract(provider, base, ancestry["diagnostic_source"], arm)
    incoming22 = old.output_contract(provider, base, incoming21, summary["implementation"], arm)
    integrity(provider, payload, incoming22, 22)
    row = summary["arms"][arm]
    need(provider.next_coordinate(payload["metadata"]) == coordinate(23)
         and payload["adapter_sha256"] == row["ending_adapter_SHA256"]
         and provider.tree_sha256(payload["state"]["optimizer"]) == row["ending_optimizer_SHA256"]
         and provider.tree_sha256(payload["rng"]) == row["ending_RNG_SHA256"]
         and [group["lr"] for group in payload["state"]["optimizer"]["param_groups"]] == [LR],
         "EXACT_6417_PER_ARM_NATIVE_MUON_RNG_AND_NEXT_CURSOR")
    provider.common.validate_rng(payload["rng"], incoming22["device_ids"], native=False)
    return payload, incoming22


def output_contract(provider, base, incoming, impl, arm):
    return old.related_contract(provider, base, dict(original=base["identity"]["dependencies"],
        parent_dependencies=incoming["identity"]["dependencies"], parent_checkpoint_SHA256=ARM_PINS[arm][1],
        diagnostic=impl, arm=arm, factor=1., continued_steps=list(STEPS)))


def journal_record(arm, step):
    return dict(global_step=step, arm=arm, factor=1., applied_lr=[LR], coordinate=coordinate(step))


def peer_inputs(left, right):
    need(all(left[key] == right[key] for key in SAMPLED), "EXACT_SAME_INPUT_TIMESTEP_NOISE_AND_SAMPLING_RNG")


def next_update(optimizer, trace, synchronize):
    peer = trace["peer"]
    if peer is not None:
        peer_inputs(trace, peer)
    journal = trace["journal"]
    record = journal_record(trace["arm"], trace["step"])
    need([group["lr"] for group in optimizer.param_groups] == [LR] and LR > 0, "EXACT_COMMON_NATIVE_POSITIVE_MUON_LR")
    write(journal / "optimizer-intent.json", record)
    trace["applied_lr"] = apply_muon(optimizer, 1., (LR,))
    synchronize()
    write(journal / "optimizer-returned.json", record)


def join(records):
    need(set(records) == set(ARM_PINS), "EXACT_TWO_CP22_LINEAGES")
    first, second = (records[arm] for arm in ARM_PINS)
    need(first["starting_adapter_SHA256"] != second["starting_adapter_SHA256"]
         and first["input_checkpoint_SHA256"] == ARM_PINS["native_rate"][1]
         and second["input_checkpoint_SHA256"] == ARM_PINS["half_rate"][1],
         "EXACT_DISTINCT_CP22_ARM_BINDING")
    for arm in records.values():
        weights = [arm["starting_adapter_SHA256"], *(row["ending_adapter_SHA256"] for row in arm["steps"])]
        need(weights[-1] == arm["ending_adapter_SHA256"]
             and weights[:-1] == [row["starting_adapter_SHA256"] for row in arm["steps"]],
             "EXACT_PER_ARM_CONSECUTIVE_ADAPTER_BOUNDARIES")
    for a, b, step in zip(first["steps"], second["steps"], STEPS, strict=True):
        need(a["coordinate"] == b["coordinate"] == coordinate(step)
             and a["global_step"] == b["global_step"] == step
             and a["cache_SHA256"] == b["cache_SHA256"] == CACHE_SHA and a["applied_lr"] == b["applied_lr"] == [LR]
             and a["ending_RNG_SHA256"] == b["ending_RNG_SHA256"],
             "EXACT_PAIRED_NATIVE_STEP_CACHE_AND_RNG_BOUNDARIES")
        peer_inputs(a, b)
    return first["ending_adapter_SHA256"] != second["ending_adapter_SHA256"]


def run_pair(provider, original, base, model, optimizer, train_step, output, implementation, prior, ancestry):
    integrity(provider, original, base, 20)
    need((base["warmup_steps"], base["max_steps"], base["total_global_steps"]) == (5, 20, 25)
         and base["data_order"] == [CACHE_SHA], "EXACT_NATIVE_5_PLUS_20_ONE_CACHE")
    arms = {arm: load_arm(provider, base, prior, ancestry, arm) for arm in ARM_PINS}
    need(len({provider.tree_sha256(payload["rng"]) for payload, _ in arms.values()}) == 1,
         "EXACT_SHARED_CP22_RNG_WITH_PER_ARM_MUON_STATE")
    frozen = {name: (id(p), p._version) for name, p in model.named_parameters() if not p.requires_grad}
    output.mkdir(mode=0o700)
    write(output / "pair-intent.json", dict(request=implementation["request"], planned_arms=list(ARM_PINS),
          planned_updates=PLANNED, nominal_steps=25, planned_steps=list(STEPS)))
    records, end_weights = {}, {}
    for arm, (start, incoming) in arms.items():
        folder = output / arm
        folder.mkdir(mode=0o700)
        provider.restore_checkpoint(start, incoming, model, optimizer)
        provider.assert_restored_boundary(start, incoming, model, optimizer)
        binding = output_contract(provider, base, incoming, implementation, arm)
        previous, rows = start, []
        for index, step in enumerate(STEPS):
            journal = folder / f"step-{step}"
            journal.mkdir(mode=0o700)
            trace = dict(arm=arm, step=step, journal=journal,
                         peer=records["native_rate"]["steps"][index] if arm == "half_rate" else None)
            try:
                need(provider.next_coordinate(previous["metadata"]) == coordinate(step),
                     "EXACT_NATIVE_LIVE_STEP_CURSOR")
                observed = train_step(step, trace)
                need(observed["global_step"] == step and math.isfinite(observed["loss"])
                     and math.isfinite(observed["grad_norm"]) and observed["grad_norm"] > 0
                     and trace["before_sampling_RNG_SHA256"] == provider.tree_sha256(previous["rng"])
                     and {n: (id(p), p._version) for n, p in model.named_parameters()
                          if not p.requires_grad} == frozen, "EXACT_FINITE_ORIGINAL_MUON_UPDATE_AND_UNCHANGED_BASE")
                ending = provider.make_payload(contract=binding, global_step=step, model=model, optimizer=optimizer)
                expected_next = coordinate(step + 1) if step < 25 else None
                need(provider.next_coordinate(ending["metadata"]) == expected_next, "EXACT_NEXT_CURSOR_OR_END")
                change = delta(previous["state"]["trainable"], ending["state"]["trainable"])
                need(change["changed_elements"] > 0 and math.isfinite(change["L2"]) and change["L2"] > 0,
                     "EXACT_FINITE_POSITIVE_PARAMETER_CHANGE")
                row = dict({key: value for key, value in trace.items() if key.endswith("_SHA256")},
                    global_step=step, coordinate=coordinate(step), cache_SHA256=CACHE_SHA,
                    applied_lr=list(trace["applied_lr"]), loss=observed["loss"], grad_norm=observed["grad_norm"],
                    starting_adapter_SHA256=previous["adapter_sha256"], ending_adapter_SHA256=ending["adapter_sha256"],
                    ending_RNG_SHA256=provider.tree_sha256(ending["rng"]),
                    starting_optimizer_SHA256=provider.tree_sha256(previous["state"]["optimizer"]),
                    ending_optimizer_SHA256=provider.tree_sha256(ending["state"]["optimizer"]), delta=change)
                write(journal / "result.json", row)
                rows.append(row)
                previous = ending
            except Exception as error:
                write(journal / "failure.json", dict(type=type(error).__name__,
                     optimizer_called_unknown=(journal / "optimizer-intent.json").is_file()
                     and not (journal / "optimizer-returned.json").is_file(),
                     message_SHA256=sha256(str(error).encode()).hexdigest()))
                raise
        path = folder / "checkpoint-25/state.pt"
        path.parent.mkdir(mode=0o700)
        provider.save_atomic(path, previous)
        reopened = provider.load_checkpoint(path)
        provider.validate_checkpoint(reopened, binding, model, optimizer, native_rng=True)
        need(provider.tree_sha256(reopened) == provider.tree_sha256(previous), "EXACT_NATIVE_CP25_SAME_PROCESS_REOPEN")
        record = dict(arm=arm, steps=rows, input_checkpoint_SHA256=ARM_PINS[arm][1],
                      starting_adapter_SHA256=start["adapter_sha256"], ending_adapter_SHA256=previous["adapter_sha256"],
                      checkpoint_SHA256=provider.file_sha256(path), checkpoint_bytes=path.stat().st_size)
        write(folder / "result.json", record)
        records[arm] = record
        end_weights[arm] = previous["state"]["trainable"]
    differs = join(records)
    distance = (delta(end_weights["native_rate"], end_weights["half_rate"]) if differs
                else dict(L2=0., changed_elements=0, trainable_tensors=len(end_weights["native_rate"])))
    result = dict(planned_arms=2, planned_updates=PLANNED, valid_arms=2, nominal_steps=25,
                  steps=list(STEPS), implementation=implementation, arms=records, ending_adapters_differ=differs,
                  ending_adapter_distance=distance,
                  domain_effect_verified=False)
    write(output / "summary.json", result)
    return result
