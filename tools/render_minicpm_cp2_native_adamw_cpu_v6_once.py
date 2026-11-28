"""Render the exact one-shot MiniCPM v6 receiver from its qualified v5 carrier."""
from hashlib import sha256
from pathlib import Path


V5_RECEIVER = "ee7c42af58be7345e54de9d38fd16b352ff64a85967352e9755e8c5f2ea4dfd5"
V5_MANIFEST = "eb4f77f1f570d82532d3497bf6e07b5e7d2e735017b2f60fe98aec455f6c7ca3"
V6_MANIFEST = "1b045a01de901f9cee73aa0d31eb5117bd7498dac39fd3d003a797837050765e"


def render(repo):
    path = Path(repo) / "tools/run_minicpm_cp2_native_adamw_cpu_v5_once.py"
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != V5_RECEIVER:
        raise ValueError("Frozen v5 carrier differs")
    replacements = (
        (V5_MANIFEST, V6_MANIFEST, 1),
        ("minicpm-cp2-adamw-identity-v5-", "minicpm-cp2-adamw-identity-v6-", 3),
        ("and len(raw) == 7", "and len(raw) == 8", 1),
        ('"native-training-activation.json", "saved-optimizer-projection.json")',
         '"native-training-activation.json", "saved-optimizer-projection.json", "native-target-semantics.json")', 1),
    )
    for old, new, count in replacements:
        before, after = old.encode(), new.encode()
        if raw.count(before) != count:
            raise ValueError("Frozen receiver anchor differs")
        raw = raw.replace(before, after)
    compile(raw, "<MiniCPM v6 target receiver>", "exec")
    return raw
