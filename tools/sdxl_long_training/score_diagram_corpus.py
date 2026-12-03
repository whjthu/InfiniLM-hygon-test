"""Compare predicted educational graph connectivity on a frozen holdout."""

from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
from itertools import combinations
import json
from math import hypot
from pathlib import Path
import random


COLORS = ("blue", "green", "purple", "red")
ALL_EDGES = tuple(combinations(COLORS, 2))
SIDE = 192


class UnrecognizedNodes(ValueError):
    """The image does not contain four uniquely localized nodes."""


def color(r, g, b):
    if max(r, g, b) < 100 or max(r, g, b) - min(r, g, b) < 55:
        return None
    if r > 1.45 * g and r > 1.35 * b:
        return "red"
    if b > 1.55 * r and b > 1.35 * g:
        return "blue"
    if g > 1.45 * r and g > 1.35 * b:
        return "green"
    if r > 1.45 * g and b > 1.45 * g and 0.48 <= r / b <= 0.95:
        return "purple"
    return None


def regions(pixels):
    from collections import deque

    centers = {}
    for name, active in pixels.items():
        components = []
        unseen = active.copy()
        while unseen:
            first = unseen.pop()
            component = [first]
            queue = deque([first])
            while queue:
                x, y = queue.popleft()
                for pt in ((x-1, y), (x+1, y), (x, y-1), (x, y+1)):
                    if pt in unseen:
                        unseen.remove(pt)
                        component.append(pt)
                        queue.append(pt)
            if len(component) >= 16:
                components.append(component)
        components.sort(key=len, reverse=True)
        if not components or len(components) > 1 and len(components[1]) >= 0.35 * len(components[0]):
            return None
        points = components[0]
        centers[name] = tuple(sum(axis)/len(points) for axis in zip(*points))
    return centers if set(centers) == set(COLORS) else None


def connected(image, left, right):
    x, y = left
    dx, dy = right[0]-x, right[1]-y
    distance = hypot(dx,dy)
    if distance < 10:
        raise UnrecognizedNodes("Detected nodes are not separated")
    perpendicular = (-dy/distance, dx/distance)
    hit = 0
    for i in range(25):
        t = 0.28 + 0.44 * i / 24
        for offset in (-1, 0, 1):
            px = round(x + t*dx + offset*perpendicular[0])
            py = round(y + t*dy + offset*perpendicular[1])
            rgb = image[px, py]
            if max(rgb) < 120 and max(rgb) - min(rgb) < 36:
                hit += 1
                break
    return hit >= 18


def detected_edges(im):
    from PIL import Image

    data = im.convert("RGB").resize((SIDE,SIDE),Image.Resampling.BOX)
    pixels = data.load()
    by_color = defaultdict(set)
    for y in range(SIDE):
        for x in range(SIDE):
            label = color(*pixels[x,y])
            if label:
                by_color[label].add((x,y))
    centers = regions(by_color)
    if centers is None:
        raise UnrecognizedNodes("Cannot identify the four distinct colored nodes")
    return {edge for edge in ALL_EDGES if connected(pixels, *(centers[name] for name in edge))}


def json_rows(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def id_index(rows):
    index = {row["id"]: row for row in rows}
    if len(index) != len(rows):
        raise ValueError("Duplicate evaluation ID")
    return index


def score_row(root, expected, prediction):
    from PIL import Image

    if prediction is None:
        return {"exact": False, "score": 0.0, "nodes_detected": False, "reason": "missing"}
    if prediction.get("status", "ok") != "ok":
        return {"exact": False, "score": 0.0, "nodes_detected": False, "reason": "generation_failed"}
    try:
        path = (root / prediction["file"]).resolve()
        if not path.is_relative_to(root) or sha256(path.read_bytes()).hexdigest() != prediction["sha256"]:
            raise ValueError("Image path or bytes differ")
        with Image.open(path) as im:
            actual = detected_edges(im)
    except UnrecognizedNodes:
        return {"exact": False, "score": 0.0, "nodes_detected": False, "reason": "unrecognized_nodes"}
    except (KeyError, OSError, ValueError):
        return {"exact": False, "score": 0.0, "nodes_detected": False, "reason": "invalid"}
    tp = len(expected & actual)
    return {"exact": expected == actual, "score": 2*tp/(len(expected)+len(actual)), "nodes_detected": True,
            "reason": None, "detected_edges": sorted(actual)}


def compare(holdout, candidate, control):
    expected = id_index([row for row in json_rows(holdout) if row["split"] == "test"])
    if not expected:
        raise ValueError("Missing test cases")
    roots = [path.resolve().parent for path in (candidate, control)]
    tables = [id_index(json_rows(path)) for path in (candidate, control)]
    if any(table.keys() - expected.keys() for table in tables):
        raise ValueError("Unexpected additional prediction ID")
    output = []
    groups = defaultdict(list)
    for key, row in expected.items():
        edges = {tuple(sorted(edge)) for edge in row["edges"]}
        if not edges or not edges <= set(ALL_EDGES):
            raise ValueError("Invalid reference graph edges")
        a,b = [score_row(root, edges, table.get(key)) for root,table in zip(roots, tables)]
        groups[row["group"]].append(int(a["exact"]) - int(b["exact"]))
        output.append({"id": key, "group": row["group"], "expected_edges": sorted(edges), "candidate": a, "control": b})
    rng = random.Random(20261204)
    aggregates = [sum(pair)/len(pair) for pair in groups.values()]
    boot = sorted(sum(rng.choices(aggregates,k=len(aggregates)))/len(aggregates) for _ in range(5000))
    result = {"rows": output, "n": len(output), "groups": len(groups),
              "exact_delta_group_bootstrap_95": [boot[125],boot[4874]]}
    for arm in ("candidate", "control"):
        details = [row[arm] for row in output]
        result[arm] = {"exact": sum(row["exact"] for row in details)/len(details),
                       "edge_f1": sum(row["score"] for row in details)/len(details),
                       "nodes_detected": sum(row["nodes_detected"] for row in details),
                       "missing_or_invalid": sum(row["reason"] is not None for row in details), "by_edge_count": {}}
        for size in sorted({len(row["expected_edges"]) for row in output}):
            strata = [row[arm] for row in output if len(row["expected_edges"]) == size]
            result[arm]["by_edge_count"][size] = {"n": len(strata),
                                                "exact": sum(row["exact"] for row in strata)/len(strata)}
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("holdout", "candidate", "control", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--holdout-sha", required=True)
    args = parser.parse_args()
    if sha256(args.holdout.read_bytes()).hexdigest() != args.holdout_sha:
        raise ValueError("Frozen holdout plan differs")
    result = compare(args.holdout, args.candidate, args.control)
    with args.output.open("x",encoding="utf-8",newline="\n") as stream:
        json.dump(result,stream,allow_nan=False,sort_keys=True)
        stream.write("\n")


if __name__ == "__main__":
    main()
