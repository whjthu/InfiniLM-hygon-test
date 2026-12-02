"""Extend the qualified Qwen TextVQA recipe to 25 optimizer steps and native saves."""

from argparse import ArgumentParser
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED


PREVIOUS = "d08d790049f79229568a0dc39e9c5fb02677702c79c2b9133df1415fa4c79e43"
CHECKPOINT_CHECK = '''def checkpoint_inventory(train):
    """Verify that the original checkpoint schedule persisted complete state files."""
    expected = {f"checkpoint-{step}" for step in CHECKPOINT_STEPS}
    checkpoints = {path.name: path for path in train.glob("checkpoint-*")}
    need(set(checkpoints) <= expected, "UNEXPECTED_QWEN_CHECKPOINT_STEP")
    required = {"adapter_model.safetensors", "adapter_config.json", "optimizer.pt",
                "scheduler.pt", "trainer_state.json"} | {f"rng_state_{rank}.pth" for rank in range(WORLD)}
    result = {}
    for step in CHECKPOINT_STEPS:
        name = f"checkpoint-{step}"
        if name not in checkpoints:
            continue
        path = checkpoints[name]
        need(path.is_dir() and not path.is_symlink(), "EXACT_NATIVE_CHECKPOINT_DIRECTORY")
        sizes = {}
        for member in sorted(required):
            entry = path / member
            need(entry.is_file() and not entry.is_symlink() and entry.stat().st_size > 0,
                 "INCOMPLETE_QWEN_CHECKPOINT_STATE")
            sizes[member] = entry.stat().st_size
        state = json.loads(read(path / "trainer_state.json", 1 << 20))
        need(state["global_step"] == step and state["max_steps"] == NOMINAL_STEPS,
             "EXACT_QWEN_CHECKPOINT_TRAINER_STATE")
        result[name] = sizes
    return result


'''


def pin(data):
    return {"bytes": len(data), "SHA256": sha256(data).hexdigest()}


def replace(source, old, new, count=1):
    if source.count(old) != count:
        raise ValueError(f"Unexpected source occurrence count for {old!r}")
    return source.replace(old, new)


def render(raw):
    if pin(raw)["SHA256"] != PREVIOUS:
        raise ValueError("Expected the qualified Qwen MIOpen package")
    with ZipFile(BytesIO(raw)) as archive:
        names = archive.namelist()
        manifest = json.loads(archive.read("PACKET.json"))
        if len(names) != len(manifest["files"]) + 1 or set(names) != {"PACKET.json", *manifest["files"]}:
            raise ValueError("Unexpected original packet members")
        files = {name: archive.read(name) for name in manifest["files"]}
    if any(pin(data) != manifest["files"][name] for name, data in files.items()):
        raise ValueError("An original member differs from its manifest")

    def update(name, pairs):
        source = files[name].decode()
        for pair in pairs:
            source = replace(source, *pair)
        data = source.encode()
        compile(data, name, "exec")
        files[name] = data
        manifest["files"][name] = pin(data)

    update("contract.py", [
        ("NATIVE,GPU,WHOLE,INSIDE=1320,1500,1720,1380\n",
         "NATIVE,GPU,WHOLE,INSIDE=1320,1500,1720,1380\n"
         "CONTINUOUS_UPDATES = 25\nCHECKPOINT_STEPS = (10, 20, 25)\n"),
    ])
    update("trainer/evidence.py", [
        ("import re\n", "import re\n\nfrom contract import CONTINUOUS_UPDATES\n"),
        ("41, 8, 4, 25, 2", "41, 8, 4, CONTINUOUS_UPDATES, CONTINUOUS_UPDATES"),
        ("for step in (1,2):", "for step in range(1, OBSERVED_UPDATES + 1):"),
    ])
    update("trainer/prepare.py", [
        ("from evidence import (", "from contract import CONTINUOUS_UPDATES\n\nfrom evidence import ("),
        ('    argv.extend(["--save_strategy","no"])',
         '    need(argv[value(argv, "--save_steps")] == "10" and argv[value(argv, "--save_total_limit")] == "3"\n'
         '         and "--save_only_model" not in argv, "EXACT_ORIGINAL_NATIVE_SAVE_CONFIGURATION")\n'
         '    argv.extend(["--save_strategy", "steps"])'),
        ("planned_optimizer_updates=2", "planned_optimizer_updates=CONTINUOUS_UPDATES"),
    ])
    update("trainer/street_updates.py", [
        ("from contract import check_compute_cache", "from contract import CHECKPOINT_STEPS, CONTINUOUS_UPDATES, check_compute_cache"),
        ("planned_updates=2", "planned_updates=CONTINUOUS_UPDATES"),
        ("old<2", "old<CONTINUOUS_UPDATES"),
        ("self.updates<2", "self.updates<CONTINUOUS_UPDATES", 2),
        ("            if self.updates==2:\n                control.should_training_stop=True\n"
         "                control.should_save=False\n                control.should_evaluate=False",
         "            control.should_save = self.updates in CHECKPOINT_STEPS\n"
         "            if self.updates == CONTINUOUS_UPDATES:\n                control.should_training_stop = True"),
        ("self.updates==state.global_step==2", "self.updates==state.global_step==CONTINUOUS_UPDATES"),
        ("EXACT_TWO_OBSERVED_UPDATES_AND_NOMINAL25_REQUIRED", "EXACT_ORIGINAL_CONTINUOUS_WINDOW_REQUIRED"),
        ("global_step=2,batches=", "global_step=CONTINUOUS_UPDATES,batches="),
        ("actual_optimizer_updates_observed=2", "actual_optimizer_updates_observed=CONTINUOUS_UPDATES"),
    ])
    update("trainer/native_entry.py", [
        ("OBSERVED_UPDATES, WORLD", "NOMINAL_STEPS, OBSERVED_UPDATES, WORLD"),
        ("from contract import check_compute_cache, compute_environment",
         "from contract import CHECKPOINT_STEPS, check_compute_cache, compute_environment"),
        ("final[\"actual_optimizer_updates_observed\"]==2", "final[\"actual_optimizer_updates_observed\"]==OBSERVED_UPDATES"),
        ("set(records)=={1,2}", "set(records)==set(range(1, OBSERVED_UPDATES + 1))"),
        ("def run_owned(", CHECKPOINT_CHECK + "def run_owned("),
        ("planned_updates=2", "planned_updates=OBSERVED_UPDATES"),
        ("planned_optimizer_updates=2", "planned_optimizer_updates=OBSERVED_UPDATES", 2),
        ('    status.update(request=args.request,',
         '    try:\n'
         '        status["checkpoint_state_files"] = checkpoint_inventory(root / "train")\n'
         '    except (ValueError, OSError, KeyError, TypeError) as error:\n'
         '        status["checkpoint_state_error_type"] = type(error).__name__\n'
         '    status.update(request=args.request,'),
        ('         and observed.get("qualified_nonzero_update") is not None))',
         '         and observed.get("qualified_nonzero_update") is not None\n'
         '         and len(status.get("checkpoint_state_files", {})) == len(CHECKPOINT_STEPS)))'),
    ])
    update("owner.py", [
        ("from device import scope_module", "from contract import CHECKPOINT_STEPS, CONTINUOUS_UPDATES\nfrom device import scope_module"),
        ('gate="import sys;sys.path.insert(0,sys.argv[1]);import prepare;assert len(prepare.stage_proof())==41"',
         'gate=("import sys;from pathlib import Path;trainer=Path(sys.argv[1]);"\n'
         '          "sys.path[:0]=[str(trainer),str(trainer.parent)];"\n'
         '          "import contract,prepare;assert Path(contract.__file__).parent==trainer.parent;"\n'
         '          "assert len(prepare.stage_proof())==41")'),
        ('            read=runpy.run_path(str(sources/"native_entry.py"),run_name="_verified_independent_native_read")["capture"]\n'
         '            observed=read(run/"capture")',
         '            native=runpy.run_path(str(sources/"native_entry.py"),run_name="_verified_independent_native_read")\n'
         '            observed=native["capture"](run/"capture")\n'
         '            checkpoints=native["checkpoint_inventory"](run/"train")'),
        ('producer["planned_optimizer_updates"]==2', 'producer["planned_optimizer_updates"]==CONTINUOUS_UPDATES'),
        ('and producer["replay_allowed"] is False and producer["observed"]==observed,',
         'and producer["replay_allowed"] is False and producer["observed"]==observed\n'
         '             and producer["checkpoint_state_files"] == checkpoints,'),
        ('and observed["native_sampler_verified_all_original_rows"] and observed["qualified_nonzero_update"] in (1,2)):',
         'and observed["native_sampler_verified_all_original_rows"] and observed["qualified_nonzero_update"] is not None\n'
         '                 and len(checkpoints) == len(CHECKPOINT_STEPS)\n'
         '                 and len(observed["updates"]) == CONTINUOUS_UPDATES):'),
        ('hashes.update(first_nonzero_update=observed["qualified_nonzero_update"],',
         'hashes.update(saved_checkpoints=list(CHECKPOINT_STEPS), checkpoint_metadata_SHA256=digest(encode(checkpoints)),\n'
         '                first_nonzero_update=observed["qualified_nonzero_update"],'),
        ("planned_optimizer_updates=2", "planned_optimizer_updates=CONTINUOUS_UPDATES", 2),
        ('"planned_optimizer_updates":2', '"planned_optimizer_updates":CONTINUOUS_UPDATES'),
    ])
    files["PACKET.json"] = (json.dumps(manifest, sort_keys=True, ensure_ascii=False, allow_nan=False,
                                      separators=(",", ":")) + "\n").encode()
    output = BytesIO()
    with ZipFile(output, "w", compression=ZIP_DEFLATED) as archive:
        for name in names:
            archive.writestr(name, files[name])
    return output.getvalue(), pin(files["PACKET.json"])["SHA256"]


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    packet, manifest = render(args.source.read_bytes())
    with args.output.open("xb") as stream:
        stream.write(packet)
    print(json.dumps(dict(packet=pin(packet), manifest_SHA256=manifest), sort_keys=True))
