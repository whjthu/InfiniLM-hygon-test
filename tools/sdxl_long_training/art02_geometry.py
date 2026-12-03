"""Build original classroom object-count and position illustrations for ART-02."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import asdict, dataclass
import json
from math import cos, pi, sin
from pathlib import Path
from random import Random
import sys
from tempfile import TemporaryDirectory

from PIL import Image, ImageColor, ImageDraw

from data import digest, identity, rows, write


SIZE = 512
PLANS = {"train": (6400, 320), "dev": (512, 32), "test": (512, 32)}
COLORS = {"red": "#c63237", "blue": "#2358ad", "green": "#188358", "orange": "#d57219"}
POSITIONS = ("left", "right", "top", "bottom")
SHAPES = ("circle", "square", "triangle", "hexagon")
BACKGROUNDS = {"clean white": (251, 252, 253), "warm ivory": (252, 245, 228), "pale gray": (236, 241, 245)}
USAGE = "project-original-internal-research"
SIDES = {"square": 4, "triangle": 3, "hexagon": 6}
RGB = tuple(ImageColor.getrgb(value) for value in COLORS.values())


@dataclass(frozen=True)
class Glyph:
    kind: str
    color: str
    position: str
    x: int
    y: int
    radius: int


def scene(rng, count, arrangement, camera, background):
    kind, other_kind = rng.sample(SHAPES, 2)
    color, other_color = rng.sample(sorted(COLORS), 2)
    named = POSITIONS[arrangement]
    opposing = POSITIONS[arrangement ^ 1]
    vertical = arrangement >= 2
    cluster, other = ((158, 358) if arrangement % 2 == 0 else (358, 158))
    primary = []
    for index in range(count):
        center = 256 + (2 * index - count + 1) * 42
        bias = rng.randint(-8, 8)
        x, y = (center + bias, cluster) if vertical else (cluster, center + bias)
        primary.append(Glyph(kind, color, named, x, y, rng.randint(25, 31)))
    x, y = (235 + camera, other) if vertical else (other, 235 + camera)
    objects = primary + [Glyph(other_kind, other_color, opposing, x, y, rng.randint(26, 34))]
    prompt = (f"A clean classroom illustration on a {background} background. "
              f"Exactly {count} {color} {kind}{'s' if count != 1 else ''} on the {named} and "
              f"exactly one {other_color} {other_kind} on the {opposing}. "
              "Solid shapes with white space between them. No labels, arrows, grid or other objects.")
    return objects, prompt


def picture(objects, background, path):
    scale = 2
    raster = Image.new("RGB", (SIZE * scale, SIZE * scale), background)
    draw = ImageDraw.Draw(raster)
    for g in objects:
        x, y, radius = g.x * scale, g.y * scale, g.radius * scale
        if g.kind == "circle":
            draw.ellipse((x-radius,y-radius,x+radius,y+radius), fill=COLORS[g.color])
        else:
            sides = SIDES[g.kind]
            start = pi / 4 if sides == 4 else -pi / 2
            corners = [(round(x+radius*cos(start+2*pi*i/sides)),round(y+radius*sin(start+2*pi*i/sides)))
                       for i in range(sides)]
            draw.polygon(corners, fill=COLORS[g.color])
    raster.resize((SIZE,SIZE),Image.Resampling.LANCZOS).save(path,format="PNG")


def colored_centroids(path):
    """Find foreground components near the four benchmark colors."""
    with Image.open(path) as image:
        if image.size != (SIZE, SIZE):
            raise ValueError("Expected the frozen 512-pixel output size")
        pixels = image.convert("RGB").getdata()
        canvas = bytearray(SIZE * SIZE)
        for i, pixel in enumerate(pixels):
            if max(pixel) - min(pixel) < 58:
                continue
            distances = [sum((a-b)**2 for a,b in zip(pixel,color,strict=True)) for color in RGB]
            index = distances.index(min(distances))
            if distances[index] <= 65**2:
                canvas[i] = index + 1
    centers = []
    names = tuple(COLORS)
    for i, color in enumerate(canvas):
        if color == 0:
            continue
        todo = [i]
        canvas[i] = 0
        extent_x = extent_y = area = 0
        while todo:
            current = todo.pop()
            x,y = current % SIZE,current // SIZE
            extent_x += x
            extent_y += y
            area += 1
            neighbors = (
                current-1 if x else current, current+1 if x < SIZE-1 else current,
                current-SIZE if y else current, current+SIZE if y < SIZE-1 else current,
            )
            for other in neighbors:
                if canvas[other] == color:
                    canvas[other] = 0
                    todo.append(other)
        if area >= 160:
            centers.append((names[color-1],extent_x/area,extent_y/area))
    return centers


def judge(path, gold):
    centers = colored_centroids(path)
    axis = "x" if gold["objects"][0]["position"] in {"left","right"} else "y"
    names = ("left","right") if axis=="x" else ("top","bottom")
    detected = Counter()
    for color,x,y in centers:
        coordinate = x if axis=="x" else y
        detected[(color,names[coordinate>=SIZE/2])] += 1
    expected = Counter((obj["color"],obj["position"]) for obj in gold["objects"])
    return {"id":gold["id"],"count":len(centers),"expected_count":sum(expected.values()),
            "count_exact":len(centers)==sum(expected.values()),"color_and_position_exact":detected==expected}


def evaluate(gold, gold_sha, predictions, predictions_sha, image_root, expected_cases):
    if digest(gold) != gold_sha or digest(predictions) != predictions_sha:
        raise ValueError("The locked geometry evaluation inputs have changed")
    image_root = image_root.resolve(strict=True)
    expected, attempts = rows(gold), rows(predictions)
    all_ids = {item["id"] for item in expected}
    actual = {item["id"]:item for item in attempts}
    if (len(expected) != expected_cases or len(all_ids) != expected_cases
            or {item["split"] for item in expected} != {"test"}
            or len(actual) != len(attempts) or not actual.keys() <= all_ids):
        raise ValueError("Test roster or submitted IDs differ from the fixed cohort")
    outcomes = []
    for answer in expected:
        ident = answer["id"]
        attempt = actual.get(ident)
        outcome = dict(id=ident,group=answer["group"],count_exact=False,color_and_position_exact=False,status="missing")
        if attempt:
            outcome["status"] = "render_failed"
            if attempt["status"] == "ok":
                image = (image_root/attempt["file"]).resolve()
                if not image.is_relative_to(image_root):
                    raise ValueError("Rendered output escaped its root")
                outcome["status"] = "missing_image"
                if image.is_file():
                    if digest(image)!=attempt["sha256"]:
                        raise ValueError("Rendered output differs from its frozen bytes")
                    try:
                        outcome.update(judge(image,answer),status="scored")
                    except (OSError,ValueError):
                        outcome["status"] = "invalid_image"
        outcomes.append(outcome)
    return dict(schema=1,planned=expected_cases,roster_sha256=gold_sha,prediction_sha256=predictions_sha,
                count_exact=sum(row["count_exact"] for row in outcomes),
                color_and_position_exact=sum(row["color_and_position_exact"] for row in outcomes),
                outcomes=dict(Counter(row["status"] for row in outcomes)),rows=outcomes,
                scope="Palette color, visible component count and half-frame position; silhouette class is not scored.")


def build(public, private, seed, sizes):
    if any(p.exists() or p.is_symlink() for p in (public,private)) or public.is_relative_to(private) or private.is_relative_to(public):
        raise ValueError("Use fresh, disjoint public and private dataset roots")
    if any(count < groups or groups <= 0 for count, groups in sizes.values()):
        raise ValueError("Every template group needs at least one illustration")
    with (TemporaryDirectory(dir=public.parent,prefix=".art02-source-") as ptmp,
          TemporaryDirectory(dir=private.parent,prefix=".art02-key-") as gtmp):
        stage = Path(ptmp)/"release"
        gold = Path(gtmp)/"private"
        stage.mkdir()
        gold.mkdir(mode=0o700)
        (stage/"media").mkdir()
        rows, planned = [], {}
        hashes = set()
        for split,(count,groups) in sizes.items():
            split_index = tuple(PLANS).index(split)
            separate = []
            for index in range(count):
                family = index % groups
                group = f"art02-{split}-family-{family:04d}"
                template = Random(identity([seed,group]))
                angle = template.randrange(4)
                camera = 3 * template.randint(-20,20) + split_index
                n = 1 + (index//groups+family)%4
                background = template.choice(tuple(BACKGROUNDS))
                ident = identity([seed,group,index//groups])[:24]
                rng = Random(identity([seed,group,ident]))
                objects,caption=scene(rng,n,angle,camera,background)
                name=f"media/{ident}.png"
                picture(objects,BACKGROUNDS[background],stage/name)
                img_pin=digest(stage/name)
                if img_pin in hashes:
                    raise ValueError("Exact raster repeated; fix renderer before release")
                hashes.add(img_pin)
                rows.append(dict(id=ident,group=group,split=split,caption=caption,file=name,sha256=img_pin,
                                 source="project-original-rendered-art02",license=USAGE))
                separate.append(dict(id=ident,group=group,split=split,
                                     objects=[asdict(g) for g in objects]))
            file=gold/f"{split}.gold.jsonl"
            with file.open("x",encoding="utf-8",newline="\n") as f:
                for line in separate:
                    f.write(json.dumps(line,sort_keys=True)+"\n")
            planned[split]={"rows":count,"groups":groups,"gold_sha256":digest(file)}
        manifest=stage/"manifest.jsonl"
        with manifest.open("x",encoding="utf-8",newline="\n") as f:
            for item in rows:
                f.write(json.dumps(item,sort_keys=True)+"\n")
        review={"schema":1,"seed":seed,"license":USAGE,"width":SIZE,"height":SIZE,
                "manifest_sha256":digest(manifest),"splits":planned,
                "split_rule":"Independent layout seeds and disjoint offset classes. Shapes and palette are shared.",
                "artifacts":"Original flat silhouettes with count and position, no text or connecting lines."}
        write(stage/"receipt.json",review)
        stage.rename(public)
        gold.rename(private)
    return review


def main():
    m=ArgumentParser(description=__doc__)
    sub=m.add_subparsers(dest="phase",required=True)
    create=sub.add_parser("build")
    create.add_argument("public",type=Path)
    create.add_argument("private",type=Path)
    create.add_argument("--seed",type=int,default=271204)
    score=sub.add_parser("score")
    for arg in ("gold","predictions","images","output"):
        score.add_argument(arg,type=Path)
    score.add_argument("--gold-sha",required=True)
    score.add_argument("--predictions-sha",required=True)
    score.add_argument("--cases",type=int,default=512)
    a=m.parse_args()
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    from training_pipeline_contracts import need_shared_storage
    if a.phase=="build":
        for parent in (a.public.parent,a.private.parent):
            need_shared_storage(parent.resolve(strict=True))
        result=build(a.public.resolve(),a.private.resolve(),a.seed,PLANS)
    else:
        need_shared_storage(a.output.parent.resolve(strict=True))
        result=evaluate(a.gold,a.gold_sha,a.predictions,a.predictions_sha,a.images.resolve(strict=True),a.cases)
        with a.output.open("x",encoding="utf-8",newline="\n") as f:
            json.dump(result,f,sort_keys=True)
            f.write("\n")
    print(json.dumps({k:v for k,v in result.items() if k!="rows"},sort_keys=True))


if __name__=="__main__":
    main()
