"""Apply the VizWiz loader diagnostic to the qualified zero-card launcher."""
from hashlib import sha256
from pathlib import Path


MANIFEST = "afd3db743586a2dbb705a6bc2171572a5845f292d93f83da97af500b1898233f"
ROOT = Path(__file__).resolve().parents[1]


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError("EXACT_QUALIFIED_VIZWIZ_LAUNCH_ANCHOR")
    return text.replace(old, new)


def render():
    original = ROOT / "training-gemma-vizwiz-native-arrow-800-CPU-v4" / "launch_arrow.py"
    source = original.read_bytes()
    text = source.decode()
    text = replace_once(text, 'MANIFEST = "547d528573d449ba78688fe9eb4630eeb7b144b8f26d6e13c3ddc11b8de6e5de"',
                        f'MANIFEST = "{MANIFEST}"')
    text = replace_once(text, '"probe.py", "sampler_v6.py"}',
                        '"probe.py", "sampler_v6.py", "diagnostic.py", "scalar.py"}')
    text = replace_once(text, 'run = RESULTS / ("vizwiz-arrow-v4-" + request)',
                        'run = RESULTS / ("vizwiz-live-loader-cpu-" + request)')
    text = replace_once(text, 'label = "vizwiz-arrow-v4-" + request[:12]',
                        'label = "vizwiz-live-loader-cpu-" + request[:12]')
    text = replace_once(text, '    argv = command(run, label, request)',
                        '    argv = command(run, label, request)\n    argv.insert(2, "--chdir=/")')
    text = replace_once(text, '"failure", "actual_model_loaded", "actual_optimizer_updates", "training_ready")',
                        '"failure", "actual_model_loaded", "actual_optimizer_updates", "training_ready", '
                        '"reports", "missing_geometry_ranks", "actual_loader_iterated", "actual_collator_calls", '
                        '"observed_live_GPU_trainer_instance")')
    compile(text, str(original), "exec")
    return text, sha256(source).hexdigest()
