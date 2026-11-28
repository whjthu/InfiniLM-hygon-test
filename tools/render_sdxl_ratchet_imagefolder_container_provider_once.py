"""Use the datasets provider that is installed in the qualified SDXL image."""
from hashlib import sha256
from pathlib import Path
import shlex


BASE = "d2940547a52bab7b4ff49a305800b1cb3b6620a41dba9788a6f18e474749b84b"
PROVIDER_ROOT = "/usr/local/lib/python3.10/dist-packages"
PROVIDERS = {
    "datasets/__init__.py": "b11333b1b8251b87d336b544df6621e3d2c919ba7900ca17717f250d05d58574",
    "datasets/load.py": "2c9701179fe7d5a35683511c862b5bb53eb6ee6e304de33ccc098bc7d403b830",
    "datasets/packaged_modules/imagefolder/imagefolder.py":
        "5293157bc4d4c9acb31ec5527ca379c225dc73de1075a98cbf16ae238a05770e",
}


def render(repo):
    path = Path(repo) / "tools/run_sdxl_ratchet_native_imagefolder_cpu_once.py"
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != BASE:
        raise ValueError("The original SDXL intake carrier changed")
    command = (
        "from pathlib import Path; from hashlib import sha256; "
        f"p=Path({PROVIDER_ROOT!r}); "
        f"assert all(sha256((p / n).read_bytes()).hexdigest()==h for n,h in {PROVIDERS!r}.items())"
    )
    old_shell = '"ROCR_VISIBLE_DEVICES=-1 PYTHONPATH=/training-runtime/site; "'
    new_shell = repr("ROCR_VISIBLE_DEVICES=-1 PYTHONPATH=/training-runtime/site; python3 -B -c "
                     + shlex.quote(command) + "; ")
    old_input = '"--holdout-plan /source/evidence/PLAN.json --input /ratchet-input"'
    new_input = repr("--holdout-plan /source/evidence/PLAN.json --input /ratchet-input --provider-root "
                     + PROVIDER_ROOT)
    for old, new in ((old_shell, new_shell), (old_input, new_input)):
        if raw.count(old.encode()) != 1:
            raise ValueError("Expected one frozen guest command anchor")
        raw = raw.replace(old.encode(), new.encode())
    compile(raw, "<SDXL ImageFolder provider-bound receiver>", "exec")
    return raw
