"""Stage the two-cell worker through the exact existing teacher-forced HOST owner."""
import argparse
from hashlib import sha256
from pathlib import Path
import re
from types import ModuleType


HERE = Path(__file__).resolve().parent
OWNER_SHA = "0af1c72bc2bea654ffc1b56623e878438cc1e748904c9beb313ff8180b4aad26"
WORKER_SHA = "05da40727d84090aaac35d60c941ea8cea815a9ae5ae9f6c772fbf1b2583ce02"
BLOCKED = ("6da514c15e7a42aa9b03bbd0a8215c39", "a813eefbc0a6")


def owner_factory(path):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != OWNER_SHA:
        raise ValueError("EXACT_ORIGINAL_5840_OWNER_SOURCE")
    module = ModuleType("frozen_teacher_forced_owner")
    module.__file__ = str(path)
    exec(compile(raw, str(path), "exec"), vars(module))
    module.WORKER_SHA = WORKER_SHA
    report = (HERE / "host_report.inc.py").read_text(encoding="utf-8")
    compile("def check():\n" + report, "<same-prefix HOST observer>", "exec")
    module.REPORT = report
    base = module.derive

    def derive(prior):
        text = base(prior).decode()
        for old, new in (
            ('return "llava-clevr-teacher-forced-eos-v1-" + request[:12]',
             'return "llava-clevr-same-prefix-eos-v1-" + request[:12]'),
            ("planned=128, accounting=", "planned=2, accounting="),
            ("planned=128, diagnostic_GO=False, known_gpu_step",
             "planned=2, diagnostic_GO=False, known_gpu_step"),
        ):
            text = module.replace_once(text, old, new)
        compile(text, "<same-prefix HOST owner>", "exec")
        return text.encode()

    module.derive = derive
    return module


def stage(source, request, worker):
    if re.fullmatch(r"[a-f0-9]{32}", request) is None or any(request.startswith(item) for item in BLOCKED):
        raise ValueError("EXACT_FRESH_SAME_PREFIX_DIAGNOSTIC_REQUEST")
    return owner_factory(source).stage(request, worker)


if __name__ == "__main__":
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original-owner", type=Path, required=True)
    parser.add_argument("--request", required=True)
    parser.add_argument("--worker", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(stage(args.original_owner, args.request, args.worker), sort_keys=True))
