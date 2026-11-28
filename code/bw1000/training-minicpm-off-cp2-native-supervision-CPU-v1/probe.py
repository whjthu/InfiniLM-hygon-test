"""Read only the exact MiniCPM training slots through the native CPU supervision boundaries."""
import argparse
from copy import copy, deepcopy
from hashlib import sha256
import inspect
import json
import os
from pathlib import Path
import re
import signal
import sys
import tempfile
import time
from types import SimpleNamespace

import order
import providers

HERE = Path(__file__).resolve().parent
OLD_REQUEST = "155bcec83ed742c281824998e3f9607b"
PREVIOUS = order.R / "results" / ("training-minicpm-off-cp2-order-" + OLD_REQUEST)
PREVIOUS_PIN = "99a963affdbf4bf2aa7b57ee4d9dcc4d6738c2520714782376bfa3bb8c596f21"
METHODS = {"_prepare_inputs": ("seq2seq_trainer.py", 101),
           "get_use_logits_to_keep": ("mixin.py", 210),
           "prepare_logits_to_keep": ("mixin.py", 1179)}
SEQ_SHA = "28fe9cb927390ad423add8b98411a90fb2d1c801ead124b354802bdd0779ecf6"
IGNORE = -100


def need(ok, code):
    if not ok:
        raise ValueError(code)


def previous_rows():
    result = json.loads(order.read(PREVIOUS / "result.json", PREVIOUS_PIN, exact=1681))
    need(result["request"] == OLD_REQUEST and result["step"] == "1103606.5356" and result["passed"] is True
         and result["reconstructed_prefix"] == 64 and result["observed_ranks"] == 8
         and result["historic_tokens_checked"] == 64 and result["historic_tokens_matches"] == 0
         and result["actual_GPU"] == result["model_loads"] == result["optimizer_updates"] == 0,
         "EXACT_5356_ORIGINAL_RESULT")
    need(len(result["rank_private_SHA256"]) == 8, "EXACT_5356_EIGHT_RANK_PINS")
    output = []
    for rank, pin in enumerate(result["rank_private_SHA256"]):
        value = json.loads(order.read(PREVIOUS / f"rank-{rank}.private.json", pin, 16384))
        need(value["rank"] == rank and len(value["slots"]) == 12, "EXACT_5356_RANK_SCOPE")
        output.append(value)
    return output


def prefix(priors, logical_to_physical, typed):
    planned = []
    for rank, prior in enumerate(priors):
        need(prior["order_SHA256"] == order.digest(order.wire(logical_to_physical)), "EXACT_ORIGINAL_SHUFFLE_PROOF")
        for ordinal, row in enumerate(prior["slots"][:8], 1):
            logical, physical = row["logical"], row["physical"]
            need(type(logical) is type(physical) is int and 0 <= logical < 800 and 0 <= physical < 800
                 and logical_to_physical[logical] == physical and physical % 6 + 1 == row["source_ordinal"]
                 and typed[physical] == row["typed_SHA256"], "EXACT_REAL_ARROW_OCCURRENCE")
            planned.append(dict(rank=rank, micro=ordinal, **row))
    need(len(planned) == len({row["physical"] for row in planned}) == 64
         and {row["source_ordinal"] for row in planned} == set(range(1, 7)), "EXACT_64_OF_SIX_SOURCE_ROWS")
    return planned


def original_counters():
    facts = {}
    for rank, pin in enumerate(order.RANK_PINS):
        file = order.RUN / "continuous/train/minicpm-usgs-witness" / f"rank-{rank:02d}" / "result.json"
        value = json.loads(order.read(file, pin["SHA256"], exact=pin["bytes"]))
        need(value["request"] == order.OFF_REQUEST and value["rank"] == rank and value["world_size"] == 8
             and value["completed_global_step"] == 2 and len(value["inputs"]) == 8, "EXACT_4484_RANK_RECEIPT")
        for ordinal, row in enumerate(value["inputs"], 1):
            need(row["ordinal"] == ordinal and row["global_step"] == (ordinal - 1)//4
                 and order.HEX.fullmatch(row["full_input"]["SHA256"]), "EXACT_4484_INPUT_RECEIPT")
            tok = row["tokens"]
            width, count = tok["padded_input_tokens"], tok["shifted_supervised_tokens"]
            need(type(width) is type(count) is int and 0 < count < width <= 4096, "ORIGINAL_GPU_TOKEN_COUNT")
            facts[rank, ordinal] = {"length": width, "shifted_supervised": count,
                                    "full_input_SHA256": row["full_input"]["SHA256"],
                                    "effective_positions_SHA256": None}
    return facts


def original_cpu_counters():
    header = json.loads(order.read(order.CPU6 / "worker-result.json",
                    "839ac443deb900103175835b5db9ba08702ca854c52659bd68b890cb5545b6b1", exact=1453))
    pin = header["native_identities"]
    records = json.loads(order.read(order.CPU6 / "native-identities-private.json", pin["SHA256"],
                                    512 << 10, exact=pin["bytes"]))
    need([row["ordinal"] for row in records] == list(range(1, 7)), "EXACT_4479_SIX_NATIVE_SOURCE_SIGNATURES")
    return {row["ordinal"]: {"length": row["length"], "shifted_supervised": row["shifted_supervised_tokens"]}
            for row in records}


def sequence(value):
    if hasattr(value, "tolist"):
        value = value.tolist()
    if type(value) is list and len(value) == 1 and type(value[0]) is list:
        value = value[0]
    need(type(value) is list and 1 < len(value) <= 4096 and all(type(x) is int for x in value),
         "EXACT_SINGLE_SAMPLE_LABEL_SEQUENCE")
    return value


def mask(value):
    labels = sequence(value)
    idx = [index for index in range(1, len(labels)) if labels[index] != IGNORE]
    return dict(length=len(labels), shifted_supervised=len(idx),
                effective_positions_SHA256=order.digest(order.wire(idx)))


def observed_prepared(prepared, before):
    visible = sequence(prepared["labels"])
    full = sequence(before["labels"])
    selector = prepared.get("logits_to_keep")
    if hasattr(selector, "tolist"):
        selector = selector.tolist()
    if isinstance(selector, list) and all(type(x) is bool for x in selector):
        need(len(selector) == len(full), "EXACT_NATIVE_BOOLEAN_SELECTOR_EXTENT")
        pos = [j for j, value in enumerate(selector) if value]
    elif type(selector) is int and 0 <= selector <= len(full):
        pos = list(range(len(full) - selector if selector else 0, len(full)))
    elif selector is None:
        pos = list(range(len(full)))
    else:
        raise ValueError("UNKNOWN_NATIVE_LOGIT_SELECTOR")
    need(len(pos) == len(visible) and pos[-1] < len(full), "NATIVE_LABEL_SELECTOR_DIMENSIONS_DISAGREE")
    active = [pos[i - 1] + 1 for i in range(1, len(visible)) if visible[i] != IGNORE]
    original = [i for i in range(1, len(full)) if full[i] != IGNORE]
    return {**mask(visible), "input_length": len(sequence(prepared["input_ids"])),
            "original_coordinate_positions_SHA256": order.digest(order.wire(active)),
            "original_positions_preserved": active == original,
            "causal_targets_preserved": all(0 < pos[i - 1] + 1 < len(full)
                 and visible[i] == full[pos[i - 1] + 1] for i in range(1, len(visible)) if visible[i] != IGNORE)}


def original_parse(cls, original_command, scratch):
    holder = object.__new__(cls)
    args = holder._parse_args(order.cpu_args(original_command, scratch))
    need(args.training_args.use_cpu is args.training_args.bf16 is True
         and args.template == "minicpmv4_6" and args.max_length == 4096 and args.max_pixels == 262144
         and args.padding_side == "right" and args.padding_free is args.packing is False
         and args.per_device_train_batch_size == 1 and args.gradient_accumulation_steps == 4
         and args.dataloader_num_workers == 4 and args.seed == args.data_seed == 42
         and args.dataset_shuffle is True and args.split_dataset_ratio == 0 and not args.val_dataset,
         "EXACT_CURRENT_CPU_PARSE_FROM_ORIGINAL_PLAN")
    holder.args = args
    return holder, args


def native_template(torch, holder, args):
    from swift.model import get_model_processor
    import transformers

    model, processor = get_model_processor(str(order.PROCESSOR), model_type="minicpmv4_6", load_model=False,
          download_model=False, device_map="cpu", attn_impl="sdpa", torch_dtype=torch.bfloat16)
    need(model is None and processor.model_meta.template == "minicpmv4_6", "EXACT_METADATA_ONLY_PROCESSOR")
    holder.processor = processor
    holder.model = None
    setup = holder._prepare_template
    setup_proof = providers.function_chain(setup)
    setup()
    template = holder.template
    need(template.mode == "train", "ACTUAL_SWIFT_TRAIN_TEMPLATE_MODE")
    config = processor.model_info.config
    names = config.architectures
    need(config.model_type == "minicpmv4_6" and isinstance(names, list) and len(names) == 1
         and re.fullmatch("[A-Za-z][A-Za-z0-9_]+", names[0]), "EXACT_ORIGINAL_MODEL_ARCHITECTURE_METADATA")
    owner = getattr(transformers, names[0])
    need(isinstance(owner, type) and issubclass(owner, torch.nn.Module)
         and owner.__module__.startswith("transformers.models.minicpmv4_6.")
         and processor.model_meta.is_multimodal is True and processor.model_info.is_moe_model is False,
         "EXACT_CURRENT_REGISTERED_MINICPM_FORWARD_OWNER")
    forward = owner.forward
    forward_proof = providers.function_chain(forward)
    signature = inspect.signature(forward)

    def never_forward(*_args, **_kwargs):
        raise PermissionError("NATIVE_FORWARD_IS_DISABLED")

    # Native Swift only inspects the method's signature. The reachable implementation is a raising sentinel.
    never_forward.__signature__ = signature
    capability = SimpleNamespace(forward=never_forward, model_meta=processor.model_meta, model_info=processor.model_info)
    need(template.sequence_parallel_size == 1 and template.template_meta.template_type == "minicpmv4_6",
         "EXACT_CURRENT_TRAINING_TEMPLATE")
    proof = {"get_model_processor": providers.function_chain(get_model_processor), "swift_template_setup": setup_proof,
             "encode": providers.function_chain(template.encode), "collator": providers.function_chain(template.data_collator),
             "forward_callable": forward_proof, "arch": names[0], "logits_to_keep_parameter": "logits_to_keep" in signature.parameters}
    return template, capability, proof


def active_trainer():
    from swift.trainers import Seq2SeqTrainer
    order.read(order.SWIFT / "trainers/seq2seq_trainer.py", SEQ_SHA, exact=12688)
    methods = {name: getattr(Seq2SeqTrainer, name) for name in METHODS}
    proof = {}
    for name, fn in methods.items():
        file, line = METHODS[name]
        rows, at = inspect.getsourcelines(fn)
        need(Path(inspect.getsourcefile(fn)) == order.SWIFT / "trainers" / file and at == line,
             "EXACT_ACTIVE_SWIFT_TRAINER_METHOD")
        proof[name] = dict(method=providers.function_chain(fn), line=at,
                           body_SHA256=sha256("".join(rows).encode()).hexdigest())
    return Seq2SeqTrainer, methods, proof


def prepare(torch, trainer_type, methods, template, capability, batch, option, tuner):
    trainer = object.__new__(trainer_type)
    trainer.args = SimpleNamespace(use_logits_to_keep=option, tuner_backend=tuner, device=torch.device("cpu"))
    trainer.template = template
    trainer.model = capability
    trainer.is_deepspeed_enabled = False
    trainer.compute_loss_func = None
    by_code = {fn.__code__: name for name, fn in methods.items()}
    called, decisions = [], []
    def track(frame, event, arg):
        name = by_code.get(frame.f_code)
        if name and event == "call":
            called.append(name)
        if name == "get_use_logits_to_keep" and event == "return":
            decisions.append(arg)
    old = sys.getprofile()
    try:
        sys.setprofile(track)
        value = trainer._prepare_inputs(deepcopy(batch))
    finally:
        sys.setprofile(old)
    need(len(decisions) == 1 and type(decisions[0]) is bool
         and called == ["_prepare_inputs", "get_use_logits_to_keep"] + (["prepare_logits_to_keep"] if decisions[0] else []),
         "ACTUAL_NATIVE_TRAINER_PREPARE_AND_DECISION")
    return value, decisions[0]



def execute(args, output, ledger, report, scratch):
    old_scope, step = order.target_scope(args)
    del old_scope
    report["step"] = step
    need(os.statvfs(PREVIOUS).f_flag & os.ST_RDONLY, "ORIGINAL_5356_RESULT_MOUNT_READONLY")
    old, command, cursor = order.original_ingress()
    need(cursor["epoch_index"] == 0 and cursor["microbatches_to_skip"] == 8, "EXACT_ORIGINAL_CP2_CURSOR")
    original_args = json.loads(order.read(order.CP2 / "args.json", order.CP2_METADATA["args.json"]["SHA256"], exact=16812))
    report["original_saved_argument_fields"] = {
        key: {"present": key in original_args, "value": original_args.get(key)}
        for key in ("loss_scale", "use_logits_to_keep", "truncation_strategy", "template", "tuner_backend")
    }
    prior = previous_rows()
    original = original_counters()
    cpu6 = original_cpu_counters()
    for path in (Path("/wheels/swift"), Path("/wheels/transformers")):
        need(os.statvfs(path).f_flag & os.ST_RDONLY, "CURRENT_PINNED_WHEEL_MOUNTS_READONLY")
    providers.verify_wheels()
    order.assert_no_device_fd()
    torch = order.torch_guard()
    load = order.resolve_providers()
    cls = load["sft"].SwiftSft
    holder, parsed = original_parse(cls, command, scratch)
    datasets = []
    for shuffled in (False, True):
        replay = copy(parsed)
        replay.dataset_shuffle = shuffled
        holder.args = replay
        dataset, val = cls._get_dataset(holder)
        need(val is None, "NO_BLIND_OR_DEV_DATA")
        datasets.append(dataset)
    permutation, typed, _, table = order.arrow(*datasets, old)
    planned = prefix(prior, permutation, typed)
    report["full_physical_Arrow_rows_verified"] = len(permutation)
    report["historical_position_fingerprints_available"] = False
    holder.args = parsed
    template, capability, proof = native_template(torch, holder, parsed)
    trainer, methods, trainer_proof = active_trainer()
    report["current_provider_SHA256"] = order.put(output / "providers.private.json",
                                                 {"model_setup": proof, "trainer": trainer_proof})
    option = parsed.training_args.use_logits_to_keep
    tuner = parsed.training_args.tuner_backend
    need(option is None or type(option) is bool, "EXACT_CURRENT_LOGITS_OPTION_TYPE")
    need(tuner == "peft", "EXACT_ORIGINAL_PEFT_TRAINER_OPTION")
    report["current_options"] = {"use_logits_to_keep": option, "loss_scale": parsed.loss_scale,
                                 "template": parsed.template, "forward_has_logits_to_keep": proof["logits_to_keep_parameter"]}
    need(not torch.cuda.is_initialized(), "MODEL_AND_DEVICE_EXCLUDED_BEFORE_SLOT_PROCESSING")
    for sample in planned:
        key = sample["rank"], sample["micro"]
        slot = ledger[key]
        slot.update(source_ordinal=sample["source_ordinal"], physical=sample["physical"],
                    historic_GPU=original[key], historic_CPU6=cpu6[sample["source_ordinal"]], state="error")
        try:
            physical = sample["physical"]
            raw = {name: table.column(name)[physical].as_py() for name in ("messages", "images")}
            row = order.projected(raw)
            need(order.digest(order.wire(row)) == sample["typed_SHA256"], "EXACT_NATIVE_SLOT_ROW")
            row["dataset"] = table.column("dataset")[physical].as_py()
            if "id" in table.column_names:
                row["id"] = table.column("id")[physical].as_py()
            slot["phase"] = "encode"
            encoded = template.encode(row)
            slot["encode"] = mask(encoded["labels"])
            slot["encode"]["input_length"] = len(sequence(encoded["input_ids"]))
            slot["phase"] = "collate"
            batch = template.data_collator([encoded])
            slot["collate"] = mask(batch["labels"])
            slot["collate"]["input_length"] = len(sequence(batch["input_ids"]))
            need(tuple(batch["input_ids"].shape) == (1, slot["collate"]["input_length"])
                 and tuple(batch["labels"].shape) == (1, slot["collate"]["length"])
                 and batch["input_ids"].device.type == batch["labels"].device.type == "cpu",
                 "REAL_CPU_SINGLETON_COLLATOR")
            slot["phase"] = "prepare_inputs"
            prepared, decision = prepare(torch, trainer, methods, template, capability, batch, option, tuner)
            slot["trainer"] = {**mask(prepared["labels"]), "input_length": len(sequence(prepared["input_ids"])),
                               "logits_to_keep_effective": decision}
            slot["trainer"].update(observed_prepared(prepared, batch))
            slot["state"] = "observed"
        except TimeoutError:
            raise
        except Exception as exc:
            slot["error"] = order.details(exc, slot.get("phase", "arrow_slot"))
        order.put(output / f"r{sample['rank']}-{sample['micro']}.private.json", slot)
    order.assert_no_device_fd()
    need(not torch.cuda.is_initialized(), "NO_TORCH_GPU_INIT_AT_TERMINAL")


def counts(ledger):
    stages = ("encode", "collate", "trainer")
    groups = {}
    for stage in stages:
        available = [slot for slot in ledger.values() if stage in slot]
        matching = [slot for slot in available if slot[stage]["input_length"] == slot["historic_GPU"]["length"]
                    and slot[stage]["shifted_supervised"] == slot["historic_GPU"]["shifted_supervised"]]
        minus_four = [slot for slot in available if slot[stage]["input_length"] == slot["historic_GPU"]["length"]
                      and slot[stage]["shifted_supervised"] - slot["historic_GPU"]["shifted_supervised"] == 4]
        cpu6 = [slot for slot in available if slot[stage]["input_length"] == slot["historic_CPU6"]["length"]
                and slot[stage]["shifted_supervised"] == slot["historic_CPU6"]["shifted_supervised"]]
        groups[stage] = dict(observed=len(available), planned=64, historic_count_pair_equal=len(matching),
                             CPU_has_four_more_supervised=len(minus_four), original_4479_count_pair_equal=len(cpu6))
    return groups


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("request", "node", "parent", "manifest-sha"):
        cli.add_argument("--" + name, required=True)
    cli.add_argument("--budget", type=int, default=240)
    args = cli.parse_args()
    need(args.request != OLD_REQUEST and 30 <= args.budget <= 300, "NEW_SCOPE_AND_BOUNDED_BUDGET")
    order.target_scope(args)
    files = json.loads(order.read(HERE / "SOURCE_FILES.json", args.manifest_sha, 8192))
    need(set(files) == {"probe.py", "order.py", "providers.py"}, "EXACT_SUPERVISION_SOURCE_CLOSURE")
    for name, pin in files.items():
        order.read(HERE / name, pin["SHA256"], exact=pin["bytes"])
    output = order.R / "results" / ("training-minicpm-off-supervision-" + args.request)
    os.umask(0o077)
    output.mkdir(mode=0o700)
    ledger = {(rank, slot): {"rank": rank, "micro": slot, "state": "missing"}
              for rank in range(8) for slot in range(1, 9)}
    report = dict(request=args.request, planned=64, source_rows=6, source_5356_SHA256=PREVIOUS_PIN,
                  model_loads=0, model_forward=0, actual_GPU=0, optimizer_updates=0,
                  gold_or_blind_read=False, historic_producer_equivalence_verified=False,
                  confirmed_historical_mask_positions=0, training_GO=False, passed=False)
    def expire(*_unused):
        raise TimeoutError("EXACT_NATIVE_SUPERVISION_BUDGET")
    signal.signal(signal.SIGALRM, expire)
    signal.alarm(args.budget)
    try:
        with tempfile.TemporaryDirectory(prefix="mp-mask-", dir="/tmp") as name:
            scratch = Path(name)
            for key, suffix in (("TMPDIR", ""), ("HF_HOME", "hf"), ("HF_DATASETS_CACHE", "datasets"),
                                ("MODELSCOPE_CACHE", "modelscope"), ("HF_MODULES_CACHE", "modules"),
                                ("XDG_CACHE_HOME", "xdg")):
                os.environ[key] = str(scratch / suffix)
            os.environ.update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                              TOKENIZERS_PARALLELISM="false")
            execute(args, output, ledger, report, scratch)
        report["passed"] = all(slot["state"] == "observed" for slot in ledger.values())
    except BaseException as exc:
        report["failure"] = order.details(exc, "scope")
    finally:
        signal.alarm(0)
    report["observed"] = sum(slot["state"] == "observed" for slot in ledger.values())
    report["errors"] = sum(slot["state"] == "error" for slot in ledger.values())
    report["missing"] = sum(slot["state"] == "missing" for slot in ledger.values())
    report["stages"] = counts(ledger)
    report["private_denominator_SHA256"] = order.put(output / "64-slots.private.json", list(ledger.values()))
    pin = order.put(output / "result.json", report)
    print(json.dumps({key: report[key] for key in ("request", "planned", "observed", "errors", "missing", "passed", "stages")}
                     | {"result_SHA256": pin}, sort_keys=True), flush=True)
    return 0 if report["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
