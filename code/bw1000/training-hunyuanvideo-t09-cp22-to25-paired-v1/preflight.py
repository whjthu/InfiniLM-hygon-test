"""Revalidate actual CP22 custody without launching Slurm, importing torch, or opening models."""
from hashlib import sha256
import json
from pathlib import Path

from contract import CACHE, REQUEST
from pair import CACHE_SHA, need, pinned
import promotion


HERE = Path(__file__).resolve().parent


def run():
    manifest = json.loads((HERE / "SOURCE_FILES.json").read_bytes())
    for name in ("promotion.py", "pair.py", "cp22_ancestry.py", "HOLDOUT-CANDIDATES.json", "cp22-readback-6439.json"):
        raw, value = pinned(HERE / name, 64 << 10)
        need(manifest["files"][name] == dict(bytes=value[0], SHA256=value[1]), "EXACT_PREFLIGHT_SCOPE_MEMBER")
    pinned(Path(CACHE), 3521630, (3521630, CACHE_SHA))
    summary, _ = promotion.source_proofs(HERE / "cp22-readback-6439.json")
    return dict(request=REQUEST, verified_CP22=dict(promotion.ARM_PINS), original_step=summary["step"],
                candidate_placement=f"{promotion.PARENT}/{promotion.NODE}", GPU_GO=False,
                actual_Slurm_steps=0, actual_updates=0, mathematical_measurements=False,
                holdout_evidence_SHA256=sha256((HERE / "HOLDOUT-CANDIDATES.json").read_bytes()).hexdigest(),
                holdout_cache_family_overlap=None)


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True, allow_nan=False), flush=True)
