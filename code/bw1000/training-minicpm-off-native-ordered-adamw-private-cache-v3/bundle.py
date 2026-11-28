"""Carry the .5503/.5514 private scratch/cache layout into the exact fresh v2 producer."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
V2 = HERE.parent / "training-minicpm-off-native-ordered-adamw-two-updates-v2"
V2_BUNDLE = "f09fa04eb4c0797c4e95fa1682547f628c7cbccc3bf61846fb5546158d656988"
V2_MANIFEST = "da8c6061ae5a9e3ff6d7f1b4c016a5095fedb97d01f59c4e13b7284de70db5c9"
CACHE_SOURCE = HERE.parent / "training-minicpm-off-cp2-to-cp3-native-v5" / "render.py"
CACHE_SHA = "dc34329f39086425af54201ca12b8841a38d8a8a3ccc64e61b823fce402d5e72"
CACHE_STAGE = CACHE_SOURCE.with_name("stage.py")
STAGE_SHA = "c1678c84a8cf2d0ac4648b230c26764e2d6ad16fccb30890b5254a88e3917c11"
NAMESPACE = "training-minicpm-off-order2-cache-"


def load(path, pin):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != pin:
        raise ValueError(f"Frozen source pin differs: {path.name}")
    return raw


def base():
    path = V2 / "bundle.py"
    scope = {"__name__": "frozen_order_v2", "__file__": str(path)}
    exec(compile(load(path, V2_BUNDLE), str(path), "exec"), scope)
    files = scope["render"]()
    if sha256(files.pop("SOURCE_FILES.json")).hexdigest() != V2_MANIFEST:
        raise ValueError("Frozen ordered-optimizer v2 closure changed")
    load(CACHE_SOURCE, CACHE_SHA)
    load(CACHE_STAGE, STAGE_SHA)
    return files, scope["patch"]


def render():
    files, patch = base()
    files["stage.py"] = patch(files["stage.py"], (
        ('"reload_cp2.py", "ordered_optimizer.py")', '"reload_cp2.py", "ordered_optimizer.py", "cache_route.py")'),
        ('    run.mkdir(mode=0o700)', '''    run.mkdir(mode=0o700)
    scratch = run / "native-scratch"
    scratch.mkdir(mode=0o700)
    for directory in ("tmp", "var-tmp"):
        (scratch / directory).mkdir(mode=0o700)'''),
    ))
    files["render_worker.py"] = patch(files["render_worker.py"], (
        ('"training-minicpm-off-order2-"', f'"{NAMESPACE}"'),
        ('\'reload_cp2.py\',\'ordered_optimizer.py\')', '\'reload_cp2.py\',\'ordered_optimizer.py\',\'cache_route.py\')'),
        ('\'reload_cp2.py\',\'ordered_optimizer.py\'}}', '\'reload_cp2.py\',\'ordered_optimizer.py\',\'cache_route.py\'}}'),
        ('    source = change(source, "expected=100 if arm==\'continuous\' else 20",',
         '''    source = change(source, "    env=dict(os.environ,**plan['environment_overrides'])",
                    """    from cache_route import ENV, check_environment
    need(not (set(ENV) | {'HUGGINGFACE_HUB_CACHE','TRANSFORMERS_CACHE'}) & set(plan['environment_overrides']),
         'OFF_PRIVATE_CACHE_PLAN_OVERRIDE')
    env=dict(os.environ,**plan['environment_overrides'])
    check_environment(env)""")
    source = change(source, "expected=100 if arm=='continuous' else 20",'''),
    ))
    files["ordered_optimizer.py"] = patch(files["ordered_optimizer.py"], (
        ('"training-minicpm-off-order2-"', f'"{NAMESPACE}"'),
    ))
    files["render_owner.py"] = patch(files["render_owner.py"], (
        ("    own=Path(__file__).resolve()", '''    helper=RUN/'src/cache_route.py'
    need(pin(helper,small(helper,stage['overlay']['cache_route.py']['SHA256']))['SHA256']
         ==stage['overlay']['cache_route.py']['SHA256'],'OFF_CACHE_HELPER_STAGE_PIN')
    for directory in (RUN/'native-scratch', RUN/'native-scratch/tmp', RUN/'native-scratch/var-tmp'):
        info=directory.lstat()
        need(directory.resolve(strict=True)==directory and directory.is_dir()
             and info.st_uid==os.getuid() and info.st_mode & 0o7777==0o700,
             'OFF_CACHE_PRIVATE_SCRATCH_STAGE')
    need(not any((RUN/'native-scratch/tmp').iterdir()) and not any((RUN/'native-scratch/var-tmp').iterdir())
         and not (RUN/'native-cache-route.json').exists(),'OFF_CACHE_NEW_COLD_STAGE')
    own=Path(__file__).resolve()'''),
        ('    a = source.index("def original_membership(")', '''    source = change(source, "'exec', '--rocm', '--no-home'", "'exec', '--contain', '--rocm', '--no-home'")
    source = change(source, "    binds = ((RUN, RUN, 'rw'),",
                    """    binds = ((RUN/'native-scratch/tmp', '/tmp', 'rw'),
             (RUN/'native-scratch/var-tmp', '/var/tmp', 'rw'), (RUN, RUN, 'rw'),
             (RUN/'framework', None, 'ro'), (RUN/'src', None, 'ro'), (RUN/'view', None, 'ro'),""")
    source = change(source, "OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1; ",
                   "OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TMPDIR=/tmp TMP=/tmp TEMP=/tmp; "
                   "export HF_HOME=/tmp/cp3-cache/hf HF_DATASETS_CACHE=/tmp/cp3-cache/datasets "
                   "HF_HUB_CACHE=/tmp/cp3-cache/hub HF_MODULES_CACHE=/tmp/cp3-cache/modules "
                   "XDG_CACHE_HOME=/tmp/cp3-cache/xdg MODELSCOPE_CACHE=/tmp/cp3-cache/modelscope HF_DATASETS_OFFLINE=1; ")
    source = change(source, "             'LEFT=$(python3 -B -c '",
                    """             'python3 -I -S -B ' + shlex.quote(str(RUN/'src/cache_route.py')) + ' '
             + shlex.quote(str(RUN)) + ' ' + shlex.quote(REQUEST) + '; '
             'LEFT=$(python3 -B -c '""")
    a = source.index("def original_membership(")'''),
    ))
    files["cache_route.py"] = (HERE / "cache_route.py").read_bytes()
    files["HANDOFF.md"] = (HERE / "HANDOFF.md").read_bytes()
    for name, raw in files.items():
        if name.endswith(".py"):
            compile(raw, name, "exec")
    mf = {name: {"bytes": len(raw), "SHA256": sha256(raw).hexdigest()} for name, raw in files.items()}
    return {**files, "SOURCE_FILES.json": (json.dumps({"files": mf}, sort_keys=True, separators=(",", ":")) + "\n").encode()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    files = render()
    args.output.mkdir(mode=0o700)
    for name, data in files.items():
        with (args.output / name).open("xb") as out:
            out.write(data)
    print(sha256(files["SOURCE_FILES.json"]).hexdigest())


if __name__ == "__main__":
    main()
