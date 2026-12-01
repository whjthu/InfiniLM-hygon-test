"""One zero-GRES comparison of fresh, reconstructed and untouched sampler state."""
import argparse
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys


V2 = Path("/cp4-prebind")
PINS = {"prebind.py": (18155, "afb43ee59cb241160114ace648c9c8dfb3a416221f081812cec92f3f2171d7bf"),
        "device_boundary.py": (4273, "5f25a18828ab88e5bc514884251d7d648b5963a778630adc0b6622ab30eeaef9")}
PRIOR_PIN = "97e43247d104bffbf8756330dd796703acc45cf0cd0081e76c15ece1782f67a9"
PRIOR_STEP = "1194900.3754"
PRIOR_IDS = {"e2ab010331d8435baee1908e1a91af51", "508c98c14f174a68be9dc6f8cd269d7e"}
ARMS = ("reference", "unchanged", "injected")
FIELDS = {"role", "pixels", "tokens", "original_sizes", "crop_top_lefts"}
ARTIFACT_LIMIT = 64 << 10
TIMEOUT = 90


def require(ok, error):
    if not ok:
        raise ValueError(error)


def write(path, raw):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as file:
        file.write(raw)
        file.flush()
        os.fsync(file.fileno())


def load_v2():
    raw = {}
    for name, (size, digest) in PINS.items():
        path = V2 / name
        with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW), "rb") as file:
            info = os.fstat(file.fileno())
            require(stat.S_ISREG(info.st_mode) and path.resolve(strict=True) == path
                    and os.fstatvfs(file.fileno()).f_flag & os.ST_RDONLY and info.st_size == size,
                    "EXACT_READONLY_V2_SOURCE")
            raw[name] = file.read(size + 1)
        require(len(raw[name]) == size and sha256(raw[name]).hexdigest() == digest, "EXACT_V2_SOURCE_PIN")
    for filename in ("device_boundary.py", "prebind.py"):
        name = filename.removesuffix(".py")
        require(name not in sys.modules, "EXACT_FRESH_V2_MODULE")
        spec = importlib.util.spec_from_file_location(name, V2 / filename)
        require(spec is not None, "EXACT_V2_MODULE_SPEC")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        exec(compile(raw[filename], str(V2 / filename), "exec"), module.__dict__)
    return sys.modules["prebind"], raw["prebind.py"]


def context_source(raw):
    """Keep original guards, native loader and restore, replacing only the probe tail."""
    text = raw.decode()
    start, stop = "\ndef run(args):\n", "    def exposure(iterator, mapping):\n"
    end_create = "        return loader, generator, lambda image: normalize(center(resize(image)))\n"
    install = "    loader, generator, transform = create()\n"
    require(text.count(start) == text.count(stop) == 1, "EXACT_V2_CONTEXT_ANCHORS")
    body = text.split(start, 1)[1].split(stop, 1)[0]
    require(body.count(end_create) == body.count(install) == 1
            and "device_boundary.restore(accelerator)" in body
            and "EXACT_CPU_RNG_RESTORED_AND_GENERATOR_UNCHANGED" in body,
            "EXACT_V2_RESTORE_AND_LOADER_CONTEXT")
    body = body.replace(end_create, end_create.replace("return loader", "return raw_loader, loader"))
    body = body.replace(install, install.replace("    loader", "    raw_loader, loader"))
    return ("def context(args):\n" + body
            + "    return (step, members, verified, torch, np, accelerator, raw_loader, loader, generator,\n"
              "            transform, device_boundary, data, match_native_view, epoch, skip)\n")


def loader_binding(raw, loader, generator):
    sampler = loader.batch_sampler.sampler
    base = loader.base_dataloader
    synchronized = getattr(loader, "synchronized_generator", None)
    base_generator = base.generator
    require(raw.generator is raw.sampler.generator is sampler.generator is generator
            and base.batch_sampler is loader.batch_sampler
            and (synchronized is None or synchronized is generator)
            and (base_generator is None or base_generator is generator),
            "EXACT_PREPARED_LOADER_CONSUMES_ONE_PRIVATE_GENERATOR")
    return dict(prepared_sampler_is_raw_sampler=sampler is raw.sampler,
                synchronized_generator="same" if synchronized is generator else "none",
                prepared_worker_seed_generator="same" if base_generator is generator else "none")


def position(loader):
    return dict(iteration=loader.iteration, sampler_epoch=getattr(loader.batch_sampler.sampler, "epoch", None))


def cpu_state(v2, torch, np, accelerator, loader):
    live = np.random.get_state()
    numpy = [live[0], sha256(live[1].tobytes()).hexdigest(), *live[2:]]
    return dict(torch_cpu=v2.fingerprint(torch, torch.get_rng_state()),
                python_SHA256=sha256(v2.wire(v2.random.getstate())).hexdigest(),
                numpy_SHA256=sha256(v2.wire(numpy)).hexdigest(),
                accelerator_step=accelerator.step, loader=position(loader))


def state_bytes(torch, generator):
    state = generator.get_state()
    require(state.device.type == "cpu" and state.dtype is torch.uint8 and state.ndim == 1
            and 0 < state.numel() <= ARTIFACT_LIMIT, "EXACT_BOUNDED_NATIVE_CPU_GENERATOR_STATE")
    return state.contiguous().numpy().tobytes()


def compare(left, right):
    require(type(left) is dict and type(right) is dict and set(left) == set(right) == FIELDS,
            "EXACT_FULL_V2_PROJECTION_DICTIONARIES")
    return {key: left[key] == right[key] for key in sorted(FIELDS)}


def verdict(v2, old, records):
    ref, control, injected = (records[arm] for arm in ARMS)
    against_ref = compare(injected["first"], ref["first"])
    replay_control = compare(control["first"], old["resumed_first"])
    replay_ref = compare(ref["first"], old["uninterrupted_metadata_first"])
    raw_drift = compare(control["first"], ref["first"])
    gates = dict(reference_replays_epoch0=[row["role"] for row in ref["exhausted_epoch0"]] == v2.PAST_ROLES,
                 same_prepared_generator_binding=ref["generator_binding"] == control["generator_binding"]
                 == injected["generator_binding"],
                 independent_processes=len({item["pid"] for item in records.values()}) == 3,
                 same_starting_global_RNG_and_position=ref["starting_cpu_state"] == control["starting_cpu_state"]
                 == injected["starting_cpu_state"],
                 same_global_RNG_and_position_at_resume=control["starting_cpu_state"]
                 == control["cpu_before_iterator"] == injected["cpu_before_iterator"],
                 starts_from_same_private_state=ref["starting_private_generator"]
                 == control["starting_private_generator"] == injected["starting_private_generator"],
                 unchanged_keeps_original_state=control["starting_private_generator"]
                 == control["generator_before_iterator"],
                 only_injected_uses_candidate=ref["generator_at_handoff"] == ref["generator_before_iterator"]
                 == injected["generator_before_iterator"] != control["generator_before_iterator"])
    valid = (all(gates.values()) and all(replay_ref.values()) and all(replay_control.values())
             and not all(raw_drift.values()))
    return dict(outcome=("MATCHED_NOMINAL_REFERENCE" if valid and all(against_ref.values())
                         else "INCONCLUSIVE_SINGLE_VARIABLE_CANDIDATE"),
                injected_vs_continuous=against_ref, unchanged_vs_continuous=raw_drift,
                unchanged_vs_original3754=replay_control, reference_vs_original3754=replay_ref, checks=gates,
                historical_private_generator_state_known=False, gpu_training_qualified=False)


def arm(args, v2, source, root):
    namespace = dict(vars(v2))
    exec(compile(context_source(source), str(V2 / "prebind.py"), "exec"), namespace)
    args.work = root / args.arm
    (step, members, providers, torch, np, accelerator, raw, loader, generator, transform, device,
     data, match, epoch, skip) = namespace["context"](args)
    proof = loader_binding(raw, loader, generator)
    start = cpu_state(v2, torch, np, accelerator, loader)
    start_generator = sha256(state_bytes(torch, generator)).hexdigest()
    extra = {}

    def projection(batch):
        return v2.project(torch, batch, data, transform, match)

    if args.arm == "reference":
        first_epoch = [projection(batch) for batch in loader]
        require(len(first_epoch) == 3 and loader.iteration == 1, "EXACT_FULL_EPOCH0_STOP_ITERATION")
        candidate = state_bytes(torch, generator)
        digest = sha256(candidate).hexdigest()
        write(root / "sampler-state.private.bin", candidate)
        extra = dict(exhausted_epoch0=first_epoch, generator_at_handoff=digest,
                     generator_bytes=len(candidate))
    elif args.arm == "injected":
        ref_path = root / "reference.json"
        ref = json.loads(ref_path.read_bytes())
        require((ref["arm"], ref["request"], ref["scope"], ref["step"]) ==
                ("reference", args.request, args.scope, step), "EXACT_REFERENCE_ARM_ORIGIN")
        candidate, _ = v2.binding(root / "sampler-state.private.bin",
                                  dict(bytes=ref["generator_bytes"], SHA256=ref["generator_at_handoff"]),
                                  ARTIFACT_LIMIT, readonly=False)
        require(len(candidate) == len(state_bytes(torch, generator)), "EXACT_CPU_GENERATOR_NATIVE_LAYOUT")
        generator.set_state(torch.frombuffer(bytearray(candidate), dtype=torch.uint8))
        require(state_bytes(torch, generator) == candidate, "EXACT_PRIVATE_GENERATOR_ROUNDTRIP")

    before = cpu_state(v2, torch, np, accelerator, loader)
    if args.arm != "reference":
        require(before == start, "EXACT_GLOBAL_CPU_RNG_STEP_AND_LOADER_UNCHANGED")
    else:
        require(before["loader"]["iteration"] == 1, "EXACT_NEXT_REFERENCE_ITERATOR_POSITION")
    generator_before = sha256(state_bytes(torch, generator)).hexdigest()
    device.verify()
    iterator = iter(loader)
    try:
        first = projection(next(iterator))
        at_first = position(loader)
    finally:
        iterator.close()
    result = dict(arm=args.arm, request=args.request, scope=args.scope, step=step, pid=os.getpid(),
                  starting_cpu_state=start, starting_private_generator=start_generator,
                  cpu_before_iterator=before, generator_before_iterator=generator_before,
                  generator_after_first_iterator=sha256(state_bytes(torch, generator)).hexdigest(),
                  loader_at_first=at_first, loader_after_close=position(loader), generator_binding=proof,
                  first=first, cp3_members=members, providers=providers, logical_epoch=epoch,
                  skipped_batches=skip, workers=2, actual_optimizer_updates=0, device_boundary=device.verify(),
                  **extra)
    write(root / (args.arm + ".json"), v2.wire(result))


def run(args, v2):
    step = v2.zero_scope()
    require(int(step.split(".")[1]) > 3754 and args.request != args.scope
            and all(re.fullmatch("[a-f0-9]{32}", item) for item in (args.request, args.scope))
            and not {args.request, args.scope} & (PRIOR_IDS | v2.NONREPLAY),
            "EXACT_NEW_ZERO_GRES_AFTER_3754")
    raw, _ = v2.binding(args.original_probe, PRIOR_PIN, ARTIFACT_LIMIT)
    old = json.loads(raw)
    require({old["probe_request"], old["scope"]} == PRIOR_IDS
            and old["actual_zero_GRES_step"] == PRIOR_STEP and old["input_drift"] is True
            and old["uninterrupted_metadata_first_epoch"] == v2.PAST_ROLES
            and old["resumed_first"]["role"] == "view-02-rgb.png"
            and old["uninterrupted_metadata_first"]["role"] == "view-00-rgb.png"
            and sys.modules["device_boundary"].valid_receipt(old["device_boundary"]),
            "EXACT_ORIGINAL3754_UNCHANGED_INPUT_DRIFT")
    root = args.work
    require(root.is_absolute() and root.parent.resolve(strict=True) == root.parent,
            "EXACT_CANONICAL_CONTINUITY_OUTPUT_PARENT")
    root.mkdir(mode=0o700)
    records, outcomes = {}, {}
    for name in ARMS:
        argv = [sys.executable, "-B", "-u", str(Path(__file__).resolve()), *sys.argv[1:], "--arm", name]
        with (root / (name + ".log")).open("xb") as log:
            try:
                child = subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                try:
                    code = child.wait(timeout=TIMEOUT)
                except subprocess.TimeoutExpired:
                    # The new session contains only this diagnostic child and its own loader workers.
                    import signal
                    try:
                        os.killpg(child.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    child.wait(timeout=10)
                    code = "TIMEOUT"
            except OSError:
                code = "CHILD_SPAWN_FAILED"
        outcomes[name] = code
        if code != 0:
            break
        path = root / (name + ".json")
        require(path.stat().st_size <= ARTIFACT_LIMIT, "EXACT_BOUNDED_ARM_RECEIPT")
        record = json.loads(path.read_bytes())
        require((record["arm"], record["request"], record["scope"], record["step"], record["pid"]) ==
                (name, args.request, args.scope, step, child.pid)
                and sys.modules["device_boundary"].valid_receipt(record["device_boundary"])
                and record["actual_optimizer_updates"] == 0, "EXACT_OWNED_ARM_RECEIPT")
        records[name] = record
    for name in ARMS:
        outcomes.setdefault(name, "NOT_RUN")
    result = dict(request=args.request, scope=args.scope, step=step, planned_arms=list(ARMS), outcomes=outcomes,
                  original_probe_SHA256=PRIOR_PIN, actual_optimizer_updates=0, nominal_steps=25)
    if len(records) == len(ARMS):
        result.update(verdict(v2, old, records))
    else:
        result.update(outcome="INCOMPLETE_ZERO_GRES_EXPERIMENT", historical_private_generator_state_known=False,
                      gpu_training_qualified=False)
    result["records"] = records
    payload = v2.wire(result)
    write(root / "continuity.json", payload)
    print(json.dumps(dict(step=step, request=args.request, result_SHA256=sha256(payload).hexdigest(),
                          outcome=result["outcome"], actual_optimizer_updates=0)), flush=True)
    return 0 if len(records) == len(ARMS) else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("request", "scope", "pipeline-manifest-sha"):
        parser.add_argument("--" + key, required=True)
    for key in ("trainer", "checkpoint", "original-result", "input", "pipeline", "pipeline-manifest",
                "original-probe", "work"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--arm", choices=ARMS, help=argparse.SUPPRESS)
    options = parser.parse_args()
    v2, source = load_v2()
    if options.arm:
        require(int(v2.zero_scope().split(".")[1]) > 3754
                and not {options.request, options.scope} & PRIOR_IDS, "EXACT_NEW_ZERO_GRES_AFTER_3754")
        arm(options, v2, source, options.work)
    else:
        sys.exit(run(options, v2))
