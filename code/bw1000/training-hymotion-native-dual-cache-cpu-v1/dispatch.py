"""Bind the existing zero-GRES launcher to the longer dual-encoder cache workload."""

import ast
from hashlib import sha256
from types import ModuleType


ORIGINAL = "c85893e5d0b2ca9d68e73a67190748a0ead6b783d085b4834487364d50c1ca69"


def derive(raw):
    if sha256(raw).hexdigest() != ORIGINAL:
        raise ValueError("exact qualified zero-GRES launcher required")
    source = raw.decode("utf8")
    replacements = (
        ('CONTAINER = ROOT / "containers/dtk26-sandbox-r1"',
         'CONTAINER = ROOT / "containers/dtk26-sandbox-r1"\n'
         'QWEN = Path("/public/home/aclsylqidf/shared/Qwen3-8B")\n'
         'GEOMETRY = ROOT / "results/hymotion-wooden-native-cpu-fefb78971780/source"\n'
         'FRAMEWORK = ROOT / "results/training-qwen-a68952c-swift-initial-CPU-v1/framework"'),
        ('"1103606", "f13r1n14", 4, 0', '"1103606", "f13r1n14", 8, 0'),
        ('"hymotion-cliptext-native-"', '"hymotion-dual-cache-native-"'),
        ('worker_deadline=epoch + 220', 'worker_deadline=epoch + 650'),
        ('HY_MOTION_CLIP_PATH="/input-clip", PYTHONPATH=',
         'HY_MOTION_CLIP_PATH="/input-clip", HY_MOTION_QWEN_PATH="/input-qwen", PYTHONPATH='),
        ('OMP_NUM_THREADS="2"', 'OMP_NUM_THREADS="8"'),
        ('"--cpus-per-task=4", "--mem=8192M"', '"--cpus-per-task=8", "--mem=40960M"'),
        ('"--time=00:04:00"', '"--time=00:12:00"'),
        ('(MODEL, "/input-clip", "ro"), (RUNTIME, "/training-runtime", "ro"),',
         '(MODEL, "/input-clip", "ro"), (RUNTIME, "/training-runtime", "ro"),\n'
         '                              (QWEN, "/input-qwen", "ro"), (GEOMETRY, "/frozen-geometry", "ro"),\n'
         '                              (FRAMEWORK, "/framework", "ro"),'),
        ('claim["asset_receipt"]', 'claim["clip_receipt"]'),
        ('claim["asset_files"]["model.safetensors"]["bytes"]', 'claim["clip_model"]["bytes"]'),
        ('(RUNTIME / "site", CONTAINER, Path("/opt/hyhal"))',
         '(RUNTIME / "site", CONTAINER, Path("/opt/hyhal"), QWEN, GEOMETRY, FRAMEWORK / "generation/src")'),
    )
    for old, new in replacements:
        if source.count(old) != 1:
            raise ValueError("exact existing launcher anchor differs")
        source = source.replace(old, new, 1)
    ast.parse(source, feature_version=(3, 10))
    return source


def launch(original, claim, worker, members, excluded):
    if claim["memory_MiB"] != 40960 or claim["step_seconds"] != 720 or claim["work_seconds"] != 650:
        raise ValueError("frozen zero-GRES budget required")
    if claim.get("upstream_files") != claim.get("members"):
        raise ValueError("frozen member manifest must bind every worker input")
    launcher = ModuleType("native_dual_cache_zero_gres")
    exec(compile(derive(original), "qualified_cpu_dispatch.py", "exec"), vars(launcher))
    return launcher.launch(claim, worker, members, excluded)
