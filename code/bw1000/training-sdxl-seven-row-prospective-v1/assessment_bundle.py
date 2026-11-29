"""Package the established CPU CLIP scorer and separate anonymous review forms."""

from bundle import HERE, RECENT, exact, replace


GENERATION = "sdxl-seven-prospective-0e789c69218a4fcb9bfaa6d836e50a95"
PROJECT = HERE.parents[2]


def score_source():
    prior = HERE.parent / "training-sdxl-cc0-cp25-clip-score-v2" / "score_cpu.py"
    raw = exact(prior, "59feca66365c73431a963ad8500bba5c0a42a4579139d9ee40f8bc5663552772").decode()
    edits = (
        ('worker["planned_slots"] == 12 and worker["planned_pairs"] == 6',
         'worker["planned_slots"] == plan["planned_slots"] and worker["planned_pairs"] == plan["planned_pairs"]'),
        ("len(rows) == 12", 'len(rows) == plan["planned_slots"]'),
        ("for i in range(6)]", 'for i in range(plan["planned_pairs"])]'),
        ("rows[index+6]", 'rows[index + plan["planned_pairs"]]'),
        ("planned_slots=12, planned_pairs=6,", 'planned_slots=plan["planned_slots"], planned_pairs=plan["planned_pairs"],'),
        ("incomplete_pairs=6-len(results)", 'incomplete_pairs=plan["planned_pairs"]-len(results)'),
        ("if all(per_family.values()) else None", 'if len(results) == plan["planned_pairs"] else None'),
    )
    for old, new in edits:
        raw = replace(raw, old, new)
    return raw.encode()


def owner_source():
    runner = exact(RECENT / "score_owner.py", "247d9b9c6aee77f70ddac15a5db3a5bda3ccdedf1e1126a8572d738da901ab16").decode()
    start, end = runner.index("CANDIDATE ="), runner.index("CLIP =")
    runner = runner[:start] + f'CANDIDATE = ROOT / "results/{GENERATION}/durable/once"\n' + runner[end:]
    start, end = runner.index("NAMES ="), runner.index("def need(")
    runner = runner[:start] + '''NAMES = {"score_owner.py", "run_assessment.py", "score_cpu.py", "renderer.py", "review_pack.py",
         "plan.py", "roster.py", "PLAN.json", "terminal.json", "base_owner.py", "placement.py"}


''' + runner[end:]
    runner = replace(runner, "sdxl-seven-clip-", "sdxl-prospective-assessment-", 3)
    # POSIX tempfile names and Slurm labels may differ from the namespace.
    runner = replace(runner, '(OLD, "/old-generation", "ro"), ', "")
    runner = replace(runner, '/score-scope/score.py "$1"', '/score-scope/run_assessment.py "$1"')
    runner = replace(runner, 'planned_pairs=6', 'planned_pairs=12')
    runner = replace(runner, 'passed=result["counts"] == {"scored": 6, "error": 0, "missing": 0}',
                     'passed=result["score"]["evaluated_pairs"] == 12 and result["review"]["planned_ratings"] == 48')
    return runner.encode()


def bundle_assessment():
    renderer = exact(PROJECT / "tools/render_sdxl_blind_review.py",
                     "7b9daa7d640c312f5c36a2293b956c231d0b5e43a6d148fa8c284dfabbb70cdf").decode()
    renderer = replace(renderer, 'len(slots) != 12', 'len(slots) != 24')
    renderer = replace(renderer, 'twelve sealed slots', 'twenty-four sealed slots')
    return {"score_owner.py": owner_source(), "score_cpu.py": score_source(), "renderer.py": renderer.encode(),
            "review_pack.py": (HERE / "review_pack.py").read_bytes(),
            "run_assessment.py": (HERE / "run_assessment.py").read_bytes()}
