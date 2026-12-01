"""Bind the original three-arm TUM Dev24 scorer to the independently read CP11s."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
INDEX = "coordination/training/vggt-tum-cross-camera-controller-files-v1.json"
INDEX_SHA = "f224f502dc9b5755182f458591e47cf5214f7484dc0c0480d4028d5dade0a910"
SCORER = "tools/score_vggt_tum_cross_camera_dev.py"
INPUT_SHA = "3e6401b9b3adc9d6516f8c75c33b827bcf71dcf0e20ccc258f75e8235b2affa6"
READBACK = "results/bw1000/2026-12-02/training-vggt-n01-6946-two-cp11-independent-readback.json"
READBACK_SHA = "c88341606d2f2b5ff25ec8a68cf7ca7248bda5b57d48d3d4a7becca6b415d68f"
LIVE_BACKEND_SHA = "762fc0d74a6ebb3ebbd052a8bdfbe302477a518a6868ec322bd89ef07e16c998"
MEMBERS = (
    SCORER,
    "tools/audit_vggt_tum_cross_camera_dev.py",
    "tools/bind_vggt_tum_cross_camera_heads.py",
    "tools/bind_vggt_tum_dev_rgb.py",
    "tools/plan_vggt_tum_public_dev_trajectories.py",
    "code/bw1000/training-domain-pilot-v1/score_vggt_tum_pair.py",
)


def digest(raw):
    return sha256(raw).hexdigest()


def read(root, relative, wanted):
    raw = (root / relative).read_bytes()
    if digest(raw) != wanted:
        raise ValueError("Pinned VGGT source or evidence differs: " + relative)
    return raw


def replace(source, original, new):
    if source.count(original) != 1:
        raise ValueError("Exact scorer source anchor changed: " + original)
    return source.replace(original, new)


def render_scorer(source, distribution_version=False):
    source = replace(source, "import ARMS, HEAD, is_sha",
                     'import is_sha\n\nARMS = ("native11", "half11")\n'
                     + f'INPUT_SHA = {INPUT_SHA!r}\nREADBACK_SHA = {READBACK_SHA!r}')
    source = replace(source, "49bfe39b7aa6a14df9fdf1dda73e6db00836a81d2806012b312c16b2d3fbed6c",
                     LIVE_BACKEND_SHA)
    if distribution_version:
        source = replace(source, "import io\n", "import io\nfrom importlib.metadata import version\n")
        source = replace(source, """    if (torch.__version__ != TORCH_VERSION or torch.version.hip != HIP_VERSION
            or sha(read_bounded(Path(vggt_training.__file__), 512 * 1024)) != BACKEND_SHA):
        raise ValueError("expected the pinned VGGT backend and Torch/HIP runtime")""", """    actual = (version("torch"), torch.version.hip,
              sha(read_bounded(Path(vggt_training.__file__), 512 * 1024)))
    if actual != (TORCH_VERSION, HIP_VERSION, BACKEND_SHA):
        raise ValueError(f"VGGT runtime identity differs: torch={actual[0]!r}, hip={actual[1]!r}, backend={actual[2]}")
    print(json.dumps(dict(torch_distribution=actual[0], torch_module=str(torch.__version__),
                          hip=actual[1], backend_SHA256=actual[2])), flush=True)""")
    left = source.index("def read_heads(")
    right = source.index("def summarize(", left)
    source = source[:left] + '''def read_heads(path, wanted):
    if wanted != READBACK_SHA:
        raise ValueError("Expected the original independent CP11 readback")
    proof = pinned_json(path, wanted)
    result = proof["result"]
    if (proof["accounting"][:4] != ["1103606.6946", "vggt-cp11-read-95c36f5e5e85", "COMPLETED", "0:0"]
            or result["reader"] != "1103606.6946" or result["original_gpu"] != "1103606.6944"
            or result["independent_checkpoints"] != 2 or not result["zero_dcu"]):
        raise ValueError("Original independent CP11 result differs")
    heads = {}
    for arm, key in zip(ARMS, ("native", "half"), strict=True):
        item = result["arms"][key]
        if (item["state"]["global_step"] != 11 or item["bytes"] != 2594191443
                or not all(is_sha(item[field]) for field in ("head_after_SHA256", "checkpoint_SHA256"))):
            raise ValueError("Original CP11 arm file or native state identity differs")
        heads[arm] = item
    return heads


''' + source[right:]
    source = replace(source, "def load_pinned_state(torch, path, expected, expected_size=None):",
                     "def load_pinned_state(torch, path, expected, expected_size=None, *, weights_only=True):")
    source = replace(source, "map_location=\"cpu\", weights_only=True)",
                     'map_location="cpu", weights_only=weights_only)')
    source = replace(source, 'roots = {"alternate25": args.alternate, "lowlr25": args.lowlr}',
                     'roots = {"native11": args.native, "half11": args.half}')
    source = replace(source, "heads[arm], roots[arm] / HEAD", "heads[arm], roots[arm]")
    source = replace(source, '''            state = load_pinned_state(torch, path, proof["file_SHA256"], proof["head_bytes_stat"])
            model.camera_head.load_state_dict(state, strict=True)
            del state''', '''            # Exact bytes were independently read from this owned CP11 before evaluation.
            checkpoint = load_pinned_state(torch, path, proof["checkpoint_SHA256"], proof["bytes"],
                                           weights_only=False)
            state = checkpoint["state"]["camera_head"]
            if vggt_training.resume_common.tree_sha256(state) != proof["state"]["model_SHA256"]:
                raise ValueError("Restored camera tensor tree differs")
            model.camera_head.load_state_dict(state, strict=True)
            del state, checkpoint''')
    source = replace(source, 'heads[arm]["module_SHA256"]', 'heads[arm]["head_after_SHA256"]')
    source = replace(source, '"head-authority", "alternate", "lowlr"', '"head-authority", "native", "half"')
    source = replace(source, "    heads = read_heads(args.head_authority, args.head_authority_sha)",
                     '    if args.inputs_sha != INPUT_SHA or len(rows) != 24 or len(cases) != 22:\n'
                     '        raise ValueError("Original Dev24 denominator changed")\n'
                     '    heads = read_heads(args.head_authority, args.head_authority_sha)')
    return source


def derive(output, root=ROOT, *, distribution_version=False):
    index = json.loads(read(root, INDEX, INDEX_SHA))
    files = {name: read(root, name, index[name]) for name in MEMBERS}
    files[SCORER] = render_scorer(files[SCORER].decode(), distribution_version).encode()
    for name, raw in files.items():
        compile(raw, name, "exec")
    files["proof/cp11.json"] = read(root, READBACK, READBACK_SHA)
    manifest = (json.dumps({name: digest(raw) for name, raw in files.items()}, sort_keys=True) + "\n").encode()
    output.mkdir(mode=0o700)
    for name, raw in {**files, "SOURCE_FILES.json": manifest}.items():
        path = output / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(raw)
    return digest(manifest)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--distribution-version", action="store_true")
    args = parser.parse_args()
    print(derive(args.output, distribution_version=args.distribution_version))
