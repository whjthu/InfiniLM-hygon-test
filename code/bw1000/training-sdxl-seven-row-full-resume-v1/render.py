"""Build the seven-row runner from the pinned working native 25+5 runner."""

from hashlib import sha256
from pathlib import Path


HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "training-sdxl-cc0-four-row-full-resume-hip-v1"
BASE = {
    "run.py": "5c06c20b4fa649fe4acc4e8ac1d07ad3b207710fbc4b7e27bb17d984b464fecd",
    "derive.py": "39c07525a6fcd696aff5f016ed34343315ea1fb446ef75da6c7a6cff67157445",
}


def render():
    sources = {name: (PREVIOUS / name).read_bytes() for name in BASE}
    if {name: sha256(raw).hexdigest() for name, raw in sources.items()} != BASE:
        raise ValueError("Original source differs from the working four-row run")
    source = sources["run.py"].decode()
    substitutions = (
        ("Train the four .2766 SDXL rows", "Train the seven frozen SDXL rows"),
        ("import train4", "import input_binding as train4"),
        ("args.four_proof", "args.input_proof"),
        ("train4.bind_data(args.input, args.input_proof, decode=True)",
         "train4.bind_data(args.input, args.input_proof, args.input_proof_sha, decode=True)"),
        ("input_2766_SHA256=train4.ARCHIVE, input_2766_rows=len(records),",
         "input_archives_SHA256=list(train4.ARCHIVES), input_receipt_SHA256=args.input_proof_sha, "
         "input_tree_SHA256=data['tree_sha256'], input_rows=len(records),"),
        ('launch.add_argument("--four-proof", type=Path, required=True)',
         'launch.add_argument("--input-proof", type=Path, required=True)\n'
         '    launch.add_argument("--input-proof-sha", required=True)'),
    )
    for original, new in substitutions:
        expected_count = 2 if original == "args.four_proof" else 1
        if source.count(original) != expected_count:
            raise ValueError(f"Exact prior runner anchor differs: {original}")
        source = source.replace(original, new)
    compile(source, "run.py", "exec")
    return dict(sources, **{"run.py": source.encode(), "input_binding.py": (HERE / "input_binding.py").read_bytes()})
