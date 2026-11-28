"""Render the exact one-shot MiniCPM v7 receiver from the frozen v6 carrier."""
from hashlib import sha256
from pathlib import Path
from runpy import run_path


V6_RENDERER = "923ad80403e64cd007c05976caa285c0c98dff2cf5003029dcfed639664b6ed9"
V6_MANIFEST = "1b045a01de901f9cee73aa0d31eb5117bd7498dac39fd3d003a797837050765e"
V7_MANIFEST = "be89a7aac59d7b42e87aa564de682e88f2886befe6ef6af28ed645142ae31216"


def render(repo):
    path = Path(repo) / "tools/render_minicpm_cp2_native_adamw_cpu_v6_once.py"
    if sha256(path.read_bytes()).hexdigest() != V6_RENDERER:
        raise ValueError("Frozen v6 renderer differs")
    raw = run_path(str(path))["render"](repo)
    replacements = (
        (V6_MANIFEST, V7_MANIFEST, 1),
        ("minicpm-cp2-adamw-identity-v6-", "minicpm-cp2-adamw-identity-v7-", 3),
        ("and len(raw) == 8", "and len(raw) == 9", 1),
    )
    for old, new, count in replacements:
        before, after = old.encode(), new.encode()
        if raw.count(before) != count:
            raise ValueError("Frozen receiver anchor differs")
        raw = raw.replace(before, after)
    compile(raw, "<MiniCPM v7 target receiver>", "exec")
    return raw
