"""Render new VizWiz source while verifying all unchanged frozen dependencies."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OLD = HERE.with_name("training-gemma-vizwiz-two-updates-source-v1")
BASE = HERE.with_name("training-gemma-usgs72-fresh-initial-domain25-v1")
ALIGNMENT = HERE.with_name("training-gemma-usgs-r120-logits-compare64-cpu-v1")
PREP = "4230cccaf632dfa4cc6fded3bb52deb7b18c7b81b38cff727252e7dc92b6d4be"
CALLBACK = "167cd49754992a7a0d71c0f46a5013d59254a7485af458bf4a5191b4c428afea"
INDEX = "f0f181c029d8f63f0e56b2aa84958daeb241a38d4342356951311aa7a55b0469"
ALIGN = "7f2c7ff4a9e92bc54320558b3f473d95d5bcff52bb28554d461606f38b980a03"


def digest(raw):
    return sha256(raw).hexdigest()


def source(path, pin):
    raw = path.read_bytes()
    if digest(raw) != pin:
        raise ValueError("Frozen source changed: " + path.name)
    return raw


def once(text, old, new):
    if text.count(old) != 1:
        raise ValueError("Frozen VizWiz anchor differs: " + old[:85])
    return text.replace(old, new, 1)


def render():
    prep = OLD / "prepare.py"
    ns = {"__name__": "_frozen_vizwiz", "__file__": str(prep)}
    exec(compile(source(prep, PREP), str(prep), "exec"), ns)
    text = ns["render_callback"](source(BASE / "gemma_domain_continuous.py", CALLBACK))
    text = once(text, "from vlm.runtime.gemma_vizwiz_two_updates_inputs import load_index, identify",
                "from vlm.runtime.gemma_vizwiz_two_updates_inputs import load_index\n"
                "from vlm.runtime.vizwiz3_runtime_observer import Observer, need\n"
                "from vlm.runtime.vizwiz3_contract import final_updates")
    text = text.replace("GemmaVizWizTwoUpdates", "GemmaVizWizThreeUpdates")
    text = once(text, 'KEY = "gemma_vizwiz_two_updates_witness"', 'KEY = "gemma_vizwiz_three_updates_witness"')
    text = once(text, "UPDATES = 2", "UPDATES = 3")
    text = once(text, '        self.hooks = [self.model.register_forward_pre_hook(self.before, with_kwargs=True),',
                '        self.observer = Observer(self, args, kwargs["train_dataloader"], config, torch)\n'
                '        self.hooks = [self.model.register_forward_pre_hook(self.before, with_kwargs=True),')
    text = once(text, '        source_line = identify(kwargs, self.source_index)\n'
                      '        self.inputs.append(dict(ordinal=index + 1, global_step=step, source_line_SHA256=source_line,',
                '        input_witness = self.observer.forward(argv, kwargs)\n'
                '        self.inputs.append(dict(ordinal=index + 1, global_step=step, **input_witness,')
    text = once(text, 'planned_updates=25, planned_microbatches=100,', 'planned_updates=UPDATES, planned_microbatches=UPDATES*4,')
    text = once(text, '        self.steps.append(update)', '''        need(len(self.observer.three) == step, "EXACT_REAL_ADAMW_STEP_RETURN")
        actual = self.observer.three[step-1]
        need(actual["global_step"] == step and actual["learning_rates"] == rates
             and (actual["delta"]["changed_elements"] > 0) == update["adapter_changed"]
             and self.trainer.accelerator.optimizer_step_was_skipped is False, "ACTUAL_STEP_AND_ADAPTER_AGREE")
        update["native_optimizer_step"] = actual
        self.steps.append(update)''')
    text = once(text, "unexpected checkpoint during the two-update VizWiz witness", "unexpected checkpoint during the three-update VizWiz witness")
    text = once(text, "incomplete Gemma VizWiz two-update witness", "incomplete Gemma VizWiz three-update witness")
    text = once(text, '''        changing_steps = [step["global_step"] for step in self.steps
                          if not step["zero_learning_rate"] and step["adapter_changed"]]''',
                '''        self.observer.detach()
        changing_steps = final_updates(self.observer.three)
        need(self.observer.cursor.consumed == 12, "EXACT_TWELVE_REAL_FORWARDS_PER_RANK")''')
    text = once(text, "parameter_update_passed=bool(changing_steps)", "parameter_update_passed=changing_steps == [2, 3],"
                " expected_total_forward_occurrences=96")
    files = {
        "gemma_vizwiz_three_updates.py": text.encode(),
        "gemma_vizwiz_two_updates_inputs.py": source(OLD / "gemma_vizwiz_two_updates_inputs.py", INDEX),
        "vizwiz3_alignment.py": source(ALIGNMENT / "alignment.py", ALIGN),
        "vizwiz3_contract.py": (HERE / "contract.py").read_bytes(),
        "vizwiz3_runtime_observer.py": (HERE / "runtime_observer.py").read_bytes(),
    }
    for name, raw in files.items():
        compile(raw, name, "exec")
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    files = render()
    manifest = (json.dumps({key: {"bytes": len(value), "SHA256": digest(value)} for key, value in files.items()},
                           sort_keys=True, indent=2) + "\n").encode()
    args.output.mkdir(mode=0o700)
    for name, raw in {**files, "SOURCE_FILES.json": manifest}.items():
        with (args.output / name).open("xb") as handle:
            handle.write(raw)
    print(digest(manifest))


if __name__ == "__main__":
    main()
