"""Generate paired caption supervision for original educational graph diagrams."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from itertools import combinations
import json
from math import dist
from pathlib import Path
import random
import subprocess
from tempfile import TemporaryDirectory


ANCHORS = ((256, 68), (351, 91), (421, 161), (444, 256), (421, 351), (351, 421),
           (256, 444), (161, 421), (91, 351), (68, 256), (91, 161), (161, 91))
COLORS = {
    "red": ((204, 36, 44), (232, 56, 32)),
    "blue": ((26, 91, 215), (43, 115, 242)),
    "green": ((27, 151, 63), (29, 182, 76)),
    "purple": ((137, 53, 199), (155, 64, 221)),
}
SHAPES = ("circle", "square", "diamond")
PERIMETER = ((0, 1), (1, 2), (2, 3), (0, 3))
PATTERNS = [tuple(edge for index, edge in enumerate(PERIMETER) if index != missing) for missing in range(4)]
PATTERNS.append(PERIMETER)


def jsonline(row):
    return json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"


def partition(seed):
    layouts = list(combinations(range(len(ANCHORS)), 4))
    random.Random(seed).shuffle(layouts)
    return {"train": (layouts[:64], 20), "dev": (layouts[64:72], 4), "test": (layouts[72:80], 4)}


def example(layout, pattern, variant, seed):
    picker = random.Random(f"{seed}/{layout}/{pattern}/{variant}")
    names = list(COLORS)
    picker.shuffle(names)
    shapes = [picker.choice(SHAPES) for _ in names]
    points = [(ANCHORS[i][0] + picker.randint(-11, 11), ANCHORS[i][1] + picker.randint(-11, 11)) for i in layout]
    shades = [picker.choice(COLORS[name]) for name in names]
    edges = PATTERNS[pattern]
    paper = picker.choice(((255, 255, 255), (250, 250, 248), (254, 250, 240)))
    radius, thickness = picker.randint(17, 25), picker.randint(5, 9)
    radius = min(radius, int(0.19 * min(dist(a, b) for a, b in combinations(points, 2))))
    named = [[names[a], names[b]] for a, b in edges]
    descriptions = [f"a {color} {shape}" for color, shape in zip(names, shapes)]
    control = "A clean educational diagram on a pale background with four nodes: " + ", ".join(descriptions) + "."
    explicit = control + " Dark straight links join " + "; ".join(f"{a} to {b}" for a, b in named) + "."
    return dict(points=points, shades=shades, shapes=shapes, edges=edges, paper=paper, radius=radius,
                thickness=thickness, names=names, named_edges=named, control=control, explicit=explicit)


def draw(row):
    from PIL import Image, ImageDraw

    image = Image.new("RGB", (512, 512), row["paper"])
    pen = ImageDraw.Draw(image)
    for a, b in row["edges"]:
        pen.line([row["points"][a], row["points"][b]], fill=(35, 35, 39), width=row["thickness"])
    r = row["radius"]
    for (x, y), shade, shape in zip(row["points"], row["shades"], row["shapes"]):
        box = (x-r, y-r, x+r, y+r)
        if shape == "circle":
            pen.ellipse(box, fill=shade)
        elif shape == "square":
            pen.rectangle(box, fill=shade)
        else:
            pen.polygon([(x, y-r), (x+r, y), (x, y+r), (x-r, y)], fill=shade)
    return image


def release(output, seed, admission):
    from PIL import __version__ as pillow_version

    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    if not output.parent.is_dir():
        raise ValueError("The output parent must exist on shared storage")
    with TemporaryDirectory(prefix=".graph-diagrams-", dir=output.parent) as building:
        root = Path(building) / "release"
        (root / "images").mkdir(parents=True)
        hashes = set()
        counts = Counter()
        with (root / "structured.jsonl").open("x", encoding="utf-8", newline="\n") as structured, \
             (root / "control.jsonl").open("x", encoding="utf-8", newline="\n") as base, \
             (root / "holdout.jsonl").open("x", encoding="utf-8", newline="\n") as holdout:
            for split, (layouts, variants) in partition(seed).items():
                for layout in layouts:
                    for pattern in range(len(PATTERNS)):
                        group = "graph-" + "-".join(map(str, layout)) + f"/shape-{pattern}"
                        for variant in range(variants):
                            ident = group.replace("/", "-") + f"-{variant:02d}"
                            relative = f"images/{ident}.png"
                            data = example(layout, pattern, variant, seed)
                            image = root / relative
                            with image.open("xb") as stream:
                                draw(data).save(stream, format="PNG", compress_level=1)
                            image_sha = sha256(image.read_bytes()).hexdigest()
                            if image_sha in hashes:
                                raise ValueError("Duplicate diagram bytes")
                            hashes.add(image_sha)
                            counts[split] += 1
                            row = dict(id=ident, group=group, split=split, file=relative, sha256=image_sha,
                                       source="Original programmatically drawn educational diagram",
                                       license="Project-authored media; no third-party media or fonts")
                            structured.write(jsonline(dict(row, caption=data['explicit'])))
                            test_caption = data["explicit"] if split != "train" else data["control"]
                            base.write(jsonline(dict(row, caption=test_caption)))
                            if split != "train":
                                holdout.write(jsonline(dict(id=ident, split=split, group=group, prompt=data["explicit"],
                                                           edges=data["named_edges"], generation_seed=seed+len(hashes),
                                                           reference_sha256=image_sha)))
        pins = {name: sha256((root/name).read_bytes()).hexdigest()
                for name in ("structured.jsonl", "control.jsonl", "holdout.jsonl")}
        admitted = {}
        for arm in ("structured", "control"):
            index = root / f"{arm}.jsonl"
            proof = admission.admit(root, index, pins[index.name], "long", root / f"{arm}.admitted.json")
            proof["data_root"] = str(output)
            admission.write(root / f"{arm}.admitted.json", proof)
            admitted[arm] = proof
            pins[f"{arm}.admitted.json"] = sha256((root/f"{arm}.admitted.json").read_bytes()).hexdigest()
        for split in ("train", "dev", "test"):
            left, right = (admitted[arm][split] for arm in ("structured", "control"))
            if (len(left) != len(right) or any({k:v for k,v in a.items() if k != "caption"}
                    != {k:v for k,v in b.items() if k != "caption"} or (a['caption'] == b['caption']) != (split != "train")
                    for a,b in zip(left, right))):
                raise ValueError("Expected the same inputs and training-only caption difference")
        result = {"schema": 1, "seed": seed, "pillow_version": pillow_version, "counts": dict(counts),
                  "group_summary": admitted["structured"]["counts"], "sha256": pins, "original_media": True,
                  "data_root": str(output), "no_third_party_media_fonts_or_weights": True}
        admission.write(root / "receipt.json", result)
        root.rename(output)
    return result


def main():
    import importlib.util

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--admission-source", type=Path, required=True)
    parser.add_argument("--admission-sha", required=True)
    args = parser.parse_args()
    output = args.output.absolute()
    fs = subprocess.check_output(["findmnt", "-n", "-o", "FSTYPE", "--target", str(output.parent)], text=True).strip()
    if fs not in {"afs", "openafs", "nfs", "nfs4"}:
        raise ValueError("Expected AFS or NFS for real corpus generation")
    if sha256(args.admission_source.read_bytes()).hexdigest() != args.admission_sha:
        raise ValueError("Admission source bytes differ")
    spec = importlib.util.spec_from_file_location("sdxl_admission", args.admission_source)
    admission = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(admission)
    print(jsonline(release(output, args.seed, admission)), end="")


if __name__ == "__main__":
    main()
