"""Render the exact native SDXL ratchet continuation from original CP1."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import runpy


HERE = Path(__file__).resolve().parent
BASE = HERE.with_name("training-sdxl-ratchet-native-first-update-v1")
EVIDENCE = HERE.parents[2] / "results/bw1000/2026-11-30/specialized-sdxl-ratchet-5777-native-first-update-and-independent-readback.json"
EVIDENCE_PIN = "f0b3953c37e9b5e061442e54f7154d885cefe5f25425a399821ea512aa322d44"


def pin(raw):
    return {"bytes": len(raw), "SHA256": sha256(raw).hexdigest()}


def change(source, old, new):
    if source.count(old) != 1:
        raise ValueError("frozen ratchet anchor differs: " + old[:65])
    return source.replace(old, new, 1)


def original_transforms():
    original = HERE.with_name("training-sdxl-cc0-native-first-update-v1")
    manifest = (original / "SOURCE_FILES.json").read_bytes()
    actual = (original / "run.py").read_bytes()
    if (sha256(manifest).hexdigest() != "43ea65b262207ee619aaff20e087e1c241ece9483042e3ece3e789c83ccc4563"
            or pin(actual) != json.loads(manifest)["run.py"]):
        raise ValueError("original first-update transform differs")
    text = actual.decode()
    bindings = [line for line in text.splitlines() if line.startswith(("TRAINER_SHA = ", "BACKEND_SHA = "))]
    return ('import ast\nfrom hashlib import sha256\nfrom sdxl_cc0_witness import require\n'
            + "\n".join(bindings) + "\n\n"
            + text[text.index("def replace_once("):text.index("def assets(")]).encode()


def render():
    if pin((BASE / "bundle.py").read_bytes())["SHA256"] != "805a159f615876da957a9f4c2dc612181cf6d818ce2bb1c09a9030b5f16ecbdd":
        raise ValueError("original ratchet bundle changed")
    evidence = EVIDENCE.read_bytes()
    if pin(evidence)["SHA256"] != EVIDENCE_PIN:
        raise ValueError("original first-update outcome changed")
    proof = json.loads(evidence)["independent_readback"]
    if proof["one_device"]["step"] != "1103606.5777" or not proof["full_fd_census_clean"]:
        raise ValueError("original CP1 custody is incomplete")
    files = runpy.run_path(str(BASE / "bundle.py"))["render"]()
    result = files["run.py"].decode()
    start = result.index("def trainer_delta(")
    end = result.index("def assets(", start)
    result = result[:start] + "from transforms import trainer_delta, backend_delta\n\n\n" + result[end:]
    result = change(result, 'from ratchet_input import dataset\n',
                    'from ratchet_input import dataset\nfrom resume_contract import bind, seal\n')
    result = change(result, 'dict(request=args.request, planned_updates=1, nominal_steps=25)',
                    'dict(request=args.request, planned_updates=2, nominal_steps=25)')
    result = change(result, '        phase = "DATA"\n        dataset(args.input, args.work / "input")',
                    '        phase = "DATA"\n        cp1 = bind()\n        dataset(args.input, args.work / "input")')
    result = change(result, '        sys.path.insert(0, str(args.framework))',
                    '        overlay.with_name("ORIGINAL-5777.json").write_bytes(Path(__file__).with_name("ORIGINAL-5777.json").read_bytes())\n'
                    '        sys.path.insert(0, str(args.framework))')
    result = change(result, 'dict(CONFIG, train_data_dir=str(args.work / "input"))',
                    'dict(CONFIG, train_data_dir=str(args.work / "input"), resume_from_checkpoint=str(cp1))')
    start = result.index('        checkpoint = out / "checkpoint-1"')
    end = result.index('    except Exception as error:', start)
    result = result[:start] + '''        continuation = seal(out, result["metrics"], namespace["_adapter_tensor_identity"])
        exclusive(args.work / "result.json",
                  dict(continuation, request=args.request, state="NATIVE_RATCHET_CP3_PASS"))
''' + result[end:]
    start = result.index('        receipts = {name:')
    end = result.index('        return 2', start)
    result = result[:start] + '''        complete = [step for step in (2, 3) if (args.work / "native" / f"adamw-{step}.json").is_file()]
        exclusive(args.work / "result.json", dict(request=args.request, state="FAILED",
                  planned_updates=2, witnessed_optimizer_updates=len(complete), phase=phase,
                  error_type=type(error).__name__, error_SHA256=sha256(str(error).encode()).hexdigest(),
                  formal_domain_credit=0))
''' + result[end:]
    witness = files["sdxl_cc0_witness.py"].decode()
    replacements = (
        ('args.train_text_encoder, args.resume_from_checkpoint, args.gradient_checkpointing,',
         'args.train_text_encoder, args.gradient_checkpointing,'),
        ('and args.center_crop and args.prediction_type is None, "EXACT_FIRST_UPDATE_RECIPE")',
         'and args.center_crop and args.prediction_type is None\n'
         '                and args.resume_from_checkpoint == "/original-state/checkpoint-1", "EXACT_CONTINUATION_RECIPE")'),
        ('        self.data = Path(args.train_data_dir)\n', '        self.data = Path(args.train_data_dir)\n'
         '        self.step = 1\n        self.views = set()\n'),
        ('        shapes = {"pixels"', '        require(role in {"view-00-rgb.png", "view-01-rgb.png"}\n'
         '                and role not in self.views, "EXPECTED_UNSEEN_RATCHET_VIEW")\n'
         '        self.views.add(role)\n        shapes = {"pixels"'),
        ('exclusive(self.out / "before-forward.json", self.forward)',
         'exclusive(self.out / f"before-forward-{self.step + 1}.json", self.forward)'),
        ('type(native) is torch.optim.AdamW and not native.state and len(native.param_groups) == 1',
         'type(native) is torch.optim.AdamW and native.state and len(native.param_groups) == 1'),
        ('"EXACT_FRESH_LORA_ADAMW_OWNERSHIP"', '"EXACT_RESUMED_LORA_ADAMW_OWNERSHIP"'),
        ('        self.loss_operands =', '        require({id(value) for name, value in self.named if name in self.grad_names}\n'
         '                == {id(value) for value in native.state}\n'
         '                and all(int(slot["step"].item()) == self.step for slot in native.state.values()),\n'
         '                "EXACT_CURRENT_ADAMW_SLOTS")\n        self.loss_operands ='),
        ('exclusive(self.out / "before-adamw.json",', 'exclusive(self.out / f"before-adamw-{self.step + 1}.json",'),
        ('int(native.state[value]["step"].item()) == 1', 'int(native.state[value]["step"].item()) == self.step + 1'),
        ('        exclusive(self.out / "first-adamw.json", dict(actual_optimizer_updates=1, skipped=False,',
         '        self.step += 1\n        exclusive(self.out / f"adamw-{self.step}.json", dict(global_step=self.step, skipped=False,'),
    )
    for old, new in replacements:
        witness = change(witness, old, new)
    anchor = "\n\ndef digest(mapping):"
    witness = change(witness, anchor, "\n" + (HERE / "witness.inc.py").read_text(encoding="utf-8") + anchor)
    device = files["device.py"].decode()
    device = change(device, 'job == "1103606"', 'job == "1194900"')
    device = change(device, '== "f13r1n19"', '== "f12r3n03"')
    files.update({"run.py": result.encode(), "sdxl_cc0_witness.py": witness.encode(), "device.py": device.encode(),
                  "transforms.py": (HERE / "transforms.py").read_bytes(),
                  "original_delta.py": original_transforms(), "resume_contract.py": (HERE / "resume_contract.py").read_bytes(),
                  "ORIGINAL-5777.json": (json.dumps({"files": proof["checkpoint_files"],
                                                    "adapter_after_SHA256": proof["witness"]["after_SHA256"]},
                                                   sort_keys=True) + "\n").encode()})
    for name, raw in files.items():
        if name.endswith(".py"):
            compile(raw, name, "exec")
    files["SOURCE_FILES.json"] = (json.dumps(
        {name: pin(raw) for name, raw in files.items() if name != "SOURCE_FILES.json"}, sort_keys=True) + "\n").encode()
    return files


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", required=True, type=Path)
    args = cli.parse_args()
    data = render()
    args.out.mkdir(mode=0o700)
    for name, raw in data.items():
        with (args.out / name).open("xb") as target:
            target.write(raw)
    print(json.dumps({"manifest": pin(data["SOURCE_FILES.json"]), "members": len(data) - 1}))
