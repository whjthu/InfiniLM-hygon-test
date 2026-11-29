"""Run prospective SDXL CLIP and produce two local-only blinded review bundles."""

import json
from pathlib import Path
import sys
from types import SimpleNamespace

from plan import digest, put, read, wire
from review_pack import prepare
from score_cpu import run


def assess(request):
    scope = Path("/score-scope")
    output = Path("/score-out")
    generation = Path("/seven-generation")
    plan = scope / "PLAN.json"
    terminal = scope / "terminal.json"
    terminal_sha = digest(read(terminal, 48 << 10))
    run(SimpleNamespace(plan=plan, terminal=terminal, terminal_sha=terminal_sha, generation=generation,
                        weights=Path("/clip-runtime/ViT-B-32.pt"), provider=Path("/clip-runtime/provider"),
                        output=output / "clip.json"))
    score = json.loads(read(output / "clip.json", 64 << 10))
    review = prepare(output / "review", generation, plan, terminal, terminal_sha)
    put(output / "result.json", wire(dict(request=request, score=score, review=review,
                                          primary_human_outcome_observed=False, formal_domain_credit=0)))


if __name__ == "__main__":
    assess(sys.argv[1])
