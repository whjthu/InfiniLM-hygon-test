"""Render the guarded CP4 callback and derived observer from the actual v5 bytes."""
import argparse
from hashlib import sha256
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
OBS = "e4ca655cd0b128024f098a3aa2fcfcb9bd8d47d395316bf39ea6d6f0a0c0a1ba"


def once(text, old, new):
    if text.count(old) != 1:
        raise ValueError("EXACT_NATIVE_V5_OBSERVER_SOURCE_ANCHOR: " + old[:70])
    return text.replace(old, new, 1)


def observer(raw):
    if sha256(raw).hexdigest() != OBS:
        raise ValueError("EXACT_ACTUAL_6289_V5_OBSERVER")
    text = raw.decode()
    text = once(text, "class Observer:", """from vlm.runtime.vizwiz_cp4_inputs import LR4, LR_AFTER4
from vlm.runtime.vizwiz_cp4_resume_runtime import ResumeCursor, attach_skip, qualify_update


class Observer:""")
    edits = (
        ('        self.initial_count = scheduler.state_dict()["_step_count"]\n'
         '        need(self.initial_count == 1, "EXACT_FRESH_NATIVE_SCHEDULER_COUNT")\n'
         '        self.observe(0)',
         '        self.initial_count = 1\n'
         '        self.observe(3)'),
        ('        rate = (*EXPECTED_STEP_RATES, EXPECTED_NEXT_RATE)[completed]',
         '        rate = {3: LR4, 4: LR_AFTER4}[completed]'),
        ('        self.cursor = Cursor(proof, lineage, callback.rank)',
         '        original_cursor = Cursor(proof, lineage, callback.rank)\n'
         '        self.cursor = ResumeCursor(config["resume4_binding"], callback.rank, loader)\n'
         '        need(self.cursor.order == original_cursor.order and\n'
         '             [item["logical"] for item in self.cursor.expected[:12]] == original_cursor.plan,\n'
         '             "EXACT_APPROVED_6072_FIRST12_AND_FOUR_RETAINED_PLAN")'),
        ('need(type(self.optimizer) is torch.optim.AdamW and not self.optimizer.state',
         'need(type(self.optimizer) is torch.optim.AdamW and self.optimizer.state'),
        ('        self.scheduler_owner = NativeSchedulerOwner(self.trainer, self.optimizer, torch)',
         '        self.scheduler_owner = NativeSchedulerOwner(self.trainer, self.optimizer, torch)\n'
         '        self.detach_skip = attach_skip(self.trainer, self.cursor, bound_source, config["accelerate_skip_SHA256"])'),
        ('            return self.cursor.watch(iterator) if instance is self.sampler else iterator',
         '            return self.cursor.watch(iterator) if instance is self.cursor.actual_sampler else iterator'),
        ('        step = len(self.three) + 1', '        step = len(self.three) + 4'),
        ('and step in (1, 2, 3) and self.trainer.state.global_step == step-1',
         'and step == 4 and self.trainer.state.global_step == step-1'),
        ('self.cursor.consumed == len(self.cb.inputs) == len(self.cb.outputs) == step*4',
         'self.cursor.consumed == len(self.cb.inputs) == len(self.cb.outputs) == 4'),
        ('        qualify_step(step, counters, rates, gradient, delta)',
         '        qualify_update(step, counters, rates, gradient, delta)'),
        ('    def detach(self):\n        cls = type(self.sampler)',
         '    def detach(self):\n        self.detach_skip()\n        cls = type(self.sampler)'),
    )
    for old, new in edits:
        text = once(text, old, new)
    return text.encode()


def render(original, output):
    values = {"vizwiz_cp4_observer.py": observer(original.read_bytes()),
              "gemma_vizwiz_resume4.py": (HERE / "callback.py").read_bytes(),
              "vizwiz_cp4_resume_runtime.py": (HERE / "resume_runtime.py").read_bytes(),
              "vizwiz_cp4_inputs.py": (HERE / "freeze_inputs.py").read_bytes()}
    for name, raw in values.items():
        compile(raw, name, "exec")
    output.mkdir(mode=0o700)
    for name, raw in values.items():
        with (output / name).open("xb") as stream:
            stream.write(raw)
    mf = (json.dumps({n: {"bytes": len(raw), "SHA256": sha256(raw).hexdigest()} for n, raw in values.items()},
                     sort_keys=True) + "\n").encode()
    with (output / "SOURCE_FILES.json").open("xb") as stream:
        stream.write(mf)
    return sha256(mf).hexdigest()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--original-v5-observer", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    print(render(args.original_v5_observer, args.out))
