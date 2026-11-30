"""Render the production CP2-to-CP3 one-step LR experiment over exactly .5746."""
import argparse
from hashlib import sha256
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
BASE = REPO / "local-only/minicpm-off-5725-resume25-v1-rendered"
RELOAD = HERE.parent / "training-minicpm-off-5725-resume25-v1/reload_resume.py"
BASE_SHA = "4188fda5b057fb4a69a9aa74ebbb88db1cf14a2f21fd2ee1d57af37403900580"
RELOAD_SHA = "eb26da908123a019da937085b1fe7a3d5ef8c9581b28ff5f9ec5364112367782"
ARCHIVE_SHA = "265cde3dcc9334dcc9ad0000a0d55644920fb13dbcc53aeeaf0b8c0b72e6e11a"
ARCHIVE = REPO / "results/bw1000/2026-11-30/training-minicpm-5746-archived-update3-lr-control.json"
BLOCKED = ("5be85fdaad2d4dfba7b6d08f2b0063df", "e4f813cd3661443a896f56ff19dbb02c")


def pin(raw):
    return dict(bytes=len(raw), SHA256=sha256(raw).hexdigest())


def verify(path, digest):
    body = path.read_bytes()
    if pin(body)["SHA256"] != digest:
        raise ValueError("EXACT_ORIGINAL_5746_SOURCE_OR_ARCHIVE")
    return body


def swap(text, before, after):
    if text.count(before) != 1:
        raise ValueError("EXACT_BASELINE_SOURCE_ANCHOR: " + before[:100])
    return text.replace(before, after, 1)


def control():
    data = json.loads(verify(ARCHIVE, ARCHIVE_SHA))
    actual = data["project_evidence"]
    if (actual["source"] != "1103606.5746" or actual["source_scope"] != BLOCKED[0] or
        actual["independent_compare_passed"] is not True or actual["learning_rate"] != 4e-5 or
        actual["delta_L2"] != .10008236026016265 or [row[0] for row in actual["pins"]] != list(range(8)) or
        len({row[1] for row in actual["pins"]}) != 1 or
        actual["pins"][0][1] != "0eaf2a31a04bd9fed6a7ccdfddc00bf9eebf264bf6a279e7d0e5cf53b4b9439d"):
        raise ValueError("EXACT_ARCHIVED_LR_CONTROL_EVIDENCE")


def callback(text):
    helper = (HERE / "half_lr.py").read_text(encoding="utf-8")
    text = swap(text, "class OffResumeWitness", helper[helper.index("from copy import"):].rstrip() + "\n\n\nclass OffResumeWitness")
    text = swap(text, '                "Unexpected native continuation cursor or checkpoint cadence")',
                '''                "Unexpected native continuation cursor or checkpoint cadence")
        self.witness.stop_step = 3
        self.witness.diagnostic_stop_step = 3
        self.witness.planned_inputs = 4
        self.witness.expected_saved = [3]
        self.witness.plan.update(diagnostic_stop_global_step=3, declared_observation_updates=1,
                                 declared_observation_micro_forwards=4, expected_saved_checkpoints=[3])
        self.witness.progress()''')
    text = swap(text, "        self.updated = 2\n        self.step_hooks",
                "        self.updated = 2\n        self.half_lr = HalfLRStep(self.optimizer, self.trainer.lr_scheduler)\n        self.step_hooks")
    text = swap(text, '        require(optimizer is self.optimizer and self.updated == current and self.pending is None',
                '        require(current == 2 and optimizer is self.optimizer and self.updated == current and self.pending is None')
    start, stop = text.index("            groups = [float("), text.index("\n\n    def after_update")
    text = text[:start] + '''            self.first_before = cpu(self.named)
            start = fingerprint(self.first_before)
            require(start["finite"] and start["SHA256"] == BASELINE_BEFORE, "Original archived starting adapter differs")
            self.half_lr.arm(optimizer, current)
            self.witness.write("update-3-intent.json", dict(step=3, before=start, lr=[CANDIDATE_LR],
                                                           restored_control_lr=[CONTROL_LR]))''' + text[stop:]
    text = swap(text, '        if next_step == 3:\n            after = cpu(self.named)',
                '''        if next_step == 3:
            self.half_lr.raw_return(optimizer, next_step)
            require(len(optimizer.state) == 372 and all(
                float(optimizer.state[param]["step"]) == 3 for param in optimizer.param_groups[0]["params"]),
                "Exactly 372 restored AdamW slots must advance from 2 to 3")
            after = cpu(self.named)''')
    text = swap(text, '''        if state.global_step == 25:
            control.should_save = True''',
                '''        require(state.global_step == 3, "Unexpected continuation beyond step 3")
        receipt = self.half_lr.scheduler_return(state.global_step)
        self.witness.write("update-3-ordered-lr.json", receipt)
        require(len(self.witness.steps) == 1 and len(self.witness.outputs) == 4,
                "Checkpoint requires one complete native update and all four local forwards")
        self.witness.diagnostic_stop_requested = True
        control.should_save = True
        control.should_training_stop = True
        self.witness.progress()''')
    text = swap(text, "        for hook in self.step_hooks:", "        self.half_lr.close()\n        for hook in self.step_hooks:")
    return text


def render():
    control()
    manifest = json.loads(verify(BASE / "SOURCE_FILES.json", BASE_SHA))["files"]
    base = {name:verify(BASE/name, v["SHA256"]) for name,v in manifest.items()}
    if not all(pin(body) == manifest[name] for name, body in base.items()):
        raise ValueError("EXACT_ACTUAL_STAGE_MEMBERS")
    values = {name: raw.decode() for name, raw in base.items()
              if name in ("resume_binding.py","resume_callback.py","resume_runtime.py","resume_render.py","stage.py")}
    binding = values["resume_binding.py"]
    for before, after in (
        ('CALLBACK = "minicpm_off_5725_resume25"', 'CALLBACK = "minicpm_off_5725_half_lr_step3"'),
        ('checkpoint_steps=[10, 20, 25],', 'checkpoint_steps=[3],'),
        ('first_update=3, last_update=25, planned_optimizer_updates=23,',
         'first_update=3, last_update=3, planned_optimizer_updates=1, baseline_archive_SHA256='+repr(ARCHIVE_SHA)+','),
        ('planned_microbatches_per_rank=92, planned_native_forwards=736','planned_microbatches_per_rank=4, planned_native_forwards=32'),
    ):
        binding = swap(binding,before,after)
    handler = values["resume_render.py"]
    for before, after in (
        ('"expected=92"', '"expected=4"'), ('"steps==list(range(3,26))"', '"steps==[3]"'),
        ('"value[\'native_resume_window_complete\'] is True"',
         '"value[\'completed_global_step\']==3 and value[\'declared_observation_window_complete\'] is True"'),
        ('"value[\'saved_checkpoints\']==[10,20,25]"', '"value[\'saved_checkpoints\']==[3]"'),
        ('"planned_updates=23,"', '"planned_updates=1,"'), ('"planned_micro_per_rank=92,"', '"planned_micro_per_rank=4,"'),
        ('"planned_total_optimizer_updates=23,planned_native_forwards=736,planned_arms=[\'resumed\']"',
         '"planned_total_optimizer_updates=1,planned_native_forwards=32,planned_arms=[\'resumed\']"'),
        ('"for step in (10,20,25):checkpoint_inventory(RUN,arm,step,budget)"',
         '"checkpoint_inventory(RUN,arm,3,budget)"'),
        ("RUN/'off-resume25.json'", "RUN/'off-cp3-half-lr.json'"),
        ('"planned_native_forwards=736, planned_updates=23"', '"planned_native_forwards=32, planned_updates=1"'),
        ('"off-resume25.json"', '"off-cp3-half-lr.json"'),
        ("recovery['native_forwards']==736 and recovery['actual_optimizer_updates']==23",
         "recovery['native_forwards']==32 and recovery['actual_optimizer_updates']==1"),
    ):
        handler = swap(handler,before,after)
    stage = swap(values["stage.py"], "planned_native_forwards=736, planned_optimizer_updates=23",
                 "planned_native_forwards=32, planned_optimizer_updates=1")
    # The old exact production prefix is retained. A fresh scope may never point back to either original.
    stage = swap(stage, '    scope = check_scope(json.loads(scope_raw))',
                 '    scope = check_scope(json.loads(scope_raw))\n'
                 f'    need(scope["request"] not in {BLOCKED!r}, "EXACT_NO_BASELINE_OR_PRODUCER_REPLAY")\n'
                 '    need((scope["parent"], scope["node"]) == ("1103606", "f13r1n19"), "EXACT_HALF_LR_PLACEMENT")')
    runtime = values["resume_runtime.py"].split("def outcome(",1)[0]
    runtime += ('BASELINE_ARCHIVE_SHA = '+repr(ARCHIVE_SHA) +
                '\nBASELINE_BEFORE = "0eaf2a31a04bd9fed6a7ccdfddc00bf9eebf264bf6a279e7d0e5cf53b4b9439d"\n'
                'BASELINE_DELTA = .10008236026016265\n\n\n' + (HERE/"outcome.inc.py").read_text(encoding="utf-8") + "\n")
    base.update({"resume_binding.py":binding.encode(), "resume_callback.py":callback(values["resume_callback.py"]).encode(),
                 "resume_runtime.py":runtime.encode(), "resume_render.py":handler.encode(), "stage.py":stage.encode()})
    for name, body in base.items():
        if name.endswith(".py"):
            compile(body, name, "exec")
    return {**base, "SOURCE_FILES.json":(json.dumps({"files":{n:pin(b) for n,b in base.items()}},
                            sort_keys=True,separators=(",", ":"))+"\n").encode()}


def reader():
    text = verify(RELOAD, RELOAD_SHA).decode()
    start, stop = text.index("ANCILLARY ="), text.index("def readback(")
    text = text[:start] + 'ANCILLARY = {"README.md", "additional_config.json", "training_args.bin"}\n\n\n' + text[stop:]
    for before, after in (
        ('"off-resume25.json"', '"off-cp3-half-lr.json"'),
        ('for checkpoint_step in (10, 20, 25):','for checkpoint_step in (3,):'),
        ('all(file_pin(ckpt / name, 1 << 20) == expected for name, expected in ANCILLARY.items())',
         'set(native["ancillary"]) == ANCILLARY and all(file_pin(ckpt / name, 1 << 20) ==\n'
         '                    native["ancillary"][name] for name in ANCILLARY)'),
    ):
        text=swap(text,before,after)
    compile(text,"reload_resume.py","exec")
    return text.encode()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--reader",type=Path,required=True)
    args=parser.parse_args()
    files,independent=render(),reader()
    args.out.mkdir(mode=0o700)
    for name, raw in files.items():
        with (args.out/name).open("xb") as f:
            f.write(raw)
    with args.reader.open("xb") as f:
        f.write(independent)
    print(json.dumps(dict(manifest=pin(files["SOURCE_FILES.json"]),members=len(files)-1,
                          independent_reader=pin(independent),GPU_GO=False),sort_keys=True))


if __name__=="__main__":
    main()
