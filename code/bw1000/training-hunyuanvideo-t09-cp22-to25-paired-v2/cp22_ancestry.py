"""Exact original CP21 lineage and one native update per arm."""
from copy import deepcopy
from hashlib import sha256
import json
import math
from pathlib import Path

from pair import CACHE_SHA, CP20, CP20_PIN, ROOT, apply_muon, delta, need, pinned, write


PARENT, NODE = "1103606", "f13r3n13"
PRIOR_REQUEST, PRIOR_GPU, PRIOR_READER = "5fa3146bb23d492db044073fafedc0a2", "1103606.6309", "1103606.6311"
PRIOR_LABEL = "training-hunyuanvideo-t09-cp21-pair-5fa3146bb23d"
PRIOR_RUN = ROOT / "results" / PRIOR_LABEL
PRIOR_ARMS = PRIOR_RUN / "outputs/hunyuanvideo-1.5/train" / PRIOR_LABEL / "step21-paired"
PRIOR_CPU_PIN = "538a0665dd9a6adcd654e3f385f748009769bc784246740984efad392649d77c"
PRIOR_TERMINAL_PIN = "d5cfa5c63e7d918d35c7f0f761863bc8de7e5ab00ab541bc6dfc3b5cd5fbb672"
PRIOR_SUMMARY_PIN = "c1d16a581abc31347ec9a159f39677b77a9a821938a5fa4a83620263667da3ce"
ARM_PINS = {
    "native_rate": (7479771, "36d67f31063e65d2e2ee3266cb11b2493a456da0fef41f7f11d35be3a7b579cf"),
    "half_rate": (7479771, "fad6ba43f73502a633b8d92d2c3d96f088f264766ee795467a795822dc889d6e"),
}
ARM_FACTORS = {"native_rate": 1., "half_rate": .5}
NEXT = dict(global_optimizer_step=22, measured_step=17, cache_cursor=0)
AFTER = dict(global_optimizer_step=23, measured_step=18, cache_cursor=0)
LR = 1e-5
SAMPLED = ("model_operands_SHA256", "timestep_SHA256", "noise_SHA256",
           "before_sampling_RNG_SHA256", "after_sampling_RNG_SHA256")


def read_json(path, limit, expected=None):
    raw, (_, digest) = pinned(path, limit)
    need(expected is None or digest == expected, "EXACT_CP22_INPUT_DIGEST")
    return json.loads(raw)


def arm_path(arm):
    return PRIOR_ARMS / arm / "checkpoint-21/state.pt"


def source_proofs(cpu_path):
    need(cpu_path.is_absolute() and cpu_path.is_relative_to(ROOT), "EXACT_ORIGINAL_CPU_READ_PATH")
    terminal = read_json(PRIOR_RUN / "independent-terminal.json", 32768, PRIOR_TERMINAL_PIN)
    summary = read_json(PRIOR_ARMS / "summary.json", 32768, PRIOR_SUMMARY_PIN)
    cpu = read_json(cpu_path, 32768, PRIOR_CPU_PIN)
    need(terminal["request_id"] == cpu["request"] == PRIOR_REQUEST
         and terminal["passed"] is terminal["independent_release"] is cpu["passed"] is True
         and terminal["planned_updates"] == terminal["completed_updates"] == cpu["independent_CP21_files"] == 2
         and terminal["native"]["actual_GPU_step"] == cpu["original_GPU_step"] == PRIOR_GPU
         and terminal["native"]["summary_pin"]["SHA256"] == PRIOR_SUMMARY_PIN
         and cpu["actual_zero_GRES_step"] == PRIOR_READER and cpu["actual_optimizer_updates"] == 0
         and cpu["device_restore_verified"] is False and summary["valid_arms"] == 2
         and summary["step"] == 21 and summary["nominal_training_steps"] == 25
         and summary["diagnostic_source"]["request"] == PRIOR_REQUEST
         and summary["diagnostic_source"]["actual_gpu_step"] == PRIOR_GPU,
         "EXACT_PRIOR_INDEPENDENT_GPU_AND_CPU_ANCESTRY")
    pinned(CP20, CP20_PIN[0], CP20_PIN)
    for arm, pin in ARM_PINS.items():
        prior = summary["arms"][arm]
        observed = cpu["arms"][arm]
        need((prior["checkpoint_bytes"], prior["checkpoint_SHA256"]) ==
             (observed["checkpoint_bytes"], observed["checkpoint_SHA256"]) == pin
             and observed["global_step"] == 21 and observed["device_state_applied"] is False
             and prior["ending_adapter_SHA256"] == observed["adapter_SHA256"]
             and prior["ending_RNG_SHA256"] == observed["rng_SHA256"]
             and prior["applied_lr"] == [LR * ARM_FACTORS[arm]], "EXACT_ORIGINAL_CP21_ARM_PIN_AND_LINEAGE")
        pinned(arm_path(arm), pin[0], pin)
    return summary, cpu


def related_contract(provider, base, identity):
    value = deepcopy(base)
    value["identity"]["dependencies"] = provider.json_sha256(identity)
    return value


def input_contract(provider, original, old_implementation, arm):
    return related_contract(provider, original, dict(original=original["identity"]["dependencies"],
                            diagnostic=old_implementation, arm=arm, factor=ARM_FACTORS[arm]))


def output_contract(provider, original, incoming, implementation, arm):
    return related_contract(provider, original, dict(original=original["identity"]["dependencies"],
                            parent_dependencies=incoming["identity"]["dependencies"],
                            parent_checkpoint_SHA256=ARM_PINS[arm][1], diagnostic=implementation, arm=arm, factor=1.))


def integrity(provider, payload, contract, step):
    need(set(payload) == {"metadata", "state", "rng", "adapter_sha256", "integrity_sha256"}
         and payload["metadata"] == provider.boundary_metadata(contract, step)
         and payload["integrity_sha256"] == provider.tree_sha256(
             {key: item for key, item in payload.items() if key != "integrity_sha256"})
         and payload["adapter_sha256"] == provider.tree_sha256(payload["state"]["trainable"]),
         "EXACT_NATIVE_FULL_STATE_INTEGRITY_AND_COORDINATE")


def load_arm(provider, original, prior, cpu, arm):
    path, pin = arm_path(arm), ARM_PINS[arm]
    pinned(path, pin[0], pin)
    payload = provider.load_checkpoint(path)
    pinned(path, pin[0], pin)
    contract = input_contract(provider, original, prior["diagnostic_source"], arm)
    integrity(provider, payload, contract, 21)
    state, audit = payload["state"], cpu["arms"][arm]
    need(provider.next_coordinate(payload["metadata"]) == NEXT
         and payload["adapter_sha256"] == audit["adapter_SHA256"]
         and provider.tree_sha256(state["optimizer"]) == audit["optimizer_SHA256"]
         and provider.tree_sha256(payload["rng"]) == audit["rng_SHA256"]
         and [group["lr"] for group in state["optimizer"]["param_groups"]] == [LR],
         "EXACT_6311_ARTIFACT_AND_NATIVE_STEP22_CURSOR")
    return payload, contract


def next_step22(optimizer, trace, synchronize):
    peer = trace["prior_arm"]
    need(peer is None or all(trace[key] == peer[key] for key in SAMPLED), "EXACT_STEP22_INPUTS_BEFORE_SECOND_UPDATE")
    journal = trace["journal"]
    record = dict(global_step=22, arm=trace["arm"], factor=1., applied_lr=[LR])
    write(journal / "optimizer-intent.json", record)
    trace["applied_lr"] = apply_muon(optimizer, 1., (LR,))
    synchronize()
    write(journal / "optimizer-returned.json", record)


def join(records):
    first, second = (records[arm] for arm in ARM_PINS)
    equal = ("coordinate", "cache_SHA256", "applied_lr", "ending_RNG_SHA256", *SAMPLED)
    need(all(first[key] == second[key] for key in equal)
         and first["coordinate"] == NEXT and first["cache_SHA256"] == CACHE_SHA and first["applied_lr"] == [LR]
         and first["starting_adapter_SHA256"] != second["starting_adapter_SHA256"],
         "SAME_STEP22_ACTUAL_INPUTS_RNG_RATE_AND_DISTINCT_ORIGINAL_LINEAGE")
    return first["ending_adapter_SHA256"] != second["ending_adapter_SHA256"]


def run_pair(provider, original, base, model, optimizer, train_step, output, implementation, prior, cpu):
    integrity(provider, original, base, 20)
    need((base["warmup_steps"], base["max_steps"], base["total_global_steps"]) == (5, 20, 25)
         and base["data_order"] == [CACHE_SHA], "EXACT_ORIGINAL_NATIVE_SCHEDULE_AND_CACHE")
    arms = {arm: load_arm(provider, base, prior, cpu, arm) for arm in ARM_PINS}
    need(all(provider.tree_sha256(payload["rng"]) == cpu["arms"]["native_rate"]["rng_SHA256"]
             and provider.tree_sha256(payload["state"]["optimizer"]) == cpu["arms"]["native_rate"]["optimizer_SHA256"]
             for payload, _ in arms.values()), "EXACT_SHARED_CP21_MUON_STATE_AND_RNG")
    frozen = {name: (id(param), param._version) for name, param in model.named_parameters() if not param.requires_grad}
    output.mkdir(mode=0o700)
    write(output / "pair-intent.json", dict(request=implementation["request"], planned_arms=list(ARM_PINS),
          planned_updates=2, nominal_steps=25, step=22, ancestry={arm: value[1] for arm, value in ARM_PINS.items()}))
    records = {}
    for arm, (payload, incoming) in arms.items():
        folder = output / arm
        folder.mkdir(mode=0o700)
        try:
            provider.restore_checkpoint(payload, incoming, model, optimizer)
            provider.assert_restored_boundary(payload, incoming, model, optimizer)
            trace = dict(arm=arm, journal=folder, prior_arm=records.get("native_rate"))
            observed = train_step(22, trace)
            need(observed["global_step"] == 22 and math.isfinite(observed["loss"]) and
                 math.isfinite(observed["grad_norm"]) and observed["grad_norm"] > 0
                 and {name: (id(param), param._version) for name, param in model.named_parameters()
                      if not param.requires_grad} == frozen
                 and trace["before_sampling_RNG_SHA256"] == provider.tree_sha256(payload["rng"]),
                 "EXACT_NATIVE_STEP22_AND_RESTORED_RNG")
            contract = output_contract(provider, base, incoming, implementation, arm)
            ending = provider.make_payload(contract=contract, global_step=22, model=model, optimizer=optimizer)
            need(provider.next_coordinate(ending["metadata"]) == AFTER, "EXACT_CP22_NEXT_COORDINATE")
            path = folder / "checkpoint-22/state.pt"
            path.parent.mkdir(mode=0o700)
            provider.save_atomic(path, ending)
            reopened = provider.load_checkpoint(path)
            provider.validate_checkpoint(reopened, contract, model, optimizer, native_rng=True)
            need(provider.tree_sha256(reopened) == provider.tree_sha256(ending), "EXACT_NATIVE_CP22_REOPEN")
            record = dict({key: value for key, value in trace.items() if key.endswith("_SHA256")},
                          arm=arm, factor=1., global_step=22, coordinate=NEXT, cache_SHA256=CACHE_SHA,
                          applied_lr=list(trace["applied_lr"]), loss=observed["loss"], grad_norm=observed["grad_norm"],
                          input_checkpoint_SHA256=ARM_PINS[arm][1], starting_adapter_SHA256=payload["adapter_sha256"],
                          ending_adapter_SHA256=ending["adapter_sha256"], ending_RNG_SHA256=provider.tree_sha256(ending["rng"]),
                          starting_optimizer_SHA256=provider.tree_sha256(payload["state"]["optimizer"]),
                          ending_optimizer_SHA256=provider.tree_sha256(ending["state"]["optimizer"]),
                          delta=delta(payload["state"]["trainable"], ending["state"]["trainable"]),
                          checkpoint_SHA256=provider.file_sha256(path), checkpoint_bytes=path.stat().st_size)
            write(folder / "result.json", record)
            records[arm] = record
        except Exception as error:
            write(folder / "failure.json", dict(type=type(error).__name__,
                  optimizer_called_unknown=(folder / "optimizer-intent.json").is_file()
                  and not (folder / "optimizer-returned.json").is_file(),
                  optimizer_returned=(folder / "optimizer-returned.json").is_file(),
                  message_SHA256=sha256(str(error).encode()).hexdigest()))
            raise
    result = dict(planned_arms=2, planned_updates=2, valid_arms=2, nominal_steps=25,
                  step=22, implementation=implementation, arms=records, ending_adapters_differ=join(records),
                  domain_effect_verified=False)
    write(output / "summary.json", result)
    return result
