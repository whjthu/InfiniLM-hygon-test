"""Render a structurally different blind confirmation suite for table header paths."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

from PIL import Image, ImageDraw, ImageFont


PARENTS = ("Units", "Returns", "Hours", "Orders", "Travel", "Revenue", "Seats", "Permits")
QUARTERS = ("Q1", "Q2", "Q3", "Q4")
REGIONS = ("North", "South", "East", "West", "Center", "Hill", "Coast")
STYLES = (
    ("#fbf5e9", "#d8b88d", "#ece2cc", "#f4e8d2", "#624c39", "#192231"),
    ("#eef3fe", "#b7d3eb", "#dce8f7", "#f7f9ff", "#36485e", "#14233a"),
    ("#f1f5eb", "#bbd9b4", "#dfe9ce", "#edf1e2", "#3d5a47", "#10221c"),
)


def digest(path):
    with path.open("rb") as stream:
        return sha256(stream.read()).hexdigest()


def identity(*parts):
    return sha256(":".join(map(str, parts)).encode()).hexdigest()


def write_rows(path, rows):
    with path.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n")
    return digest(path)


def render(font, layout_id, art, stage_path):
    layout = Random(identity("external-table-layout-v1", layout_id))
    example = Random(identity("external-table-example-v1", layout_id, art))
    parents = layout.sample(PARENTS, 3)
    counts = layout.sample([1, 2, 3], 3)
    repeated_child = layout.choice(QUARTERS)
    remaining = [q for q in QUARTERS if q != repeated_child]
    child_groups = [layout.sample([repeated_child, *layout.sample(remaining, count - 1)], count)
                    for count in counts]
    width = layout.sample(range(94, 158, 3), 7)
    y0, x0 = layout.randint(12, 26), layout.randint(9, 24)
    heights = [layout.randint(35, 52), layout.randint(32, 44)]
    row_names = example.sample(REGIONS, layout.randint(3, 6))
    heights.extend(layout.randrange(36, 50) for _ in row_names)
    xs, ys = [x0], [y0]
    for value in width:
        xs.append(xs[-1] + value)
    for value in heights:
        ys.append(ys[-1] + value)
    paper, band, heading, striped, outline, ink = STYLES[layout_id % len(STYLES)]
    image = Image.new("RGB", (xs[-1] + x0 + 1, ys[-1] + y0 + 1), paper)
    draw = ImageDraw.Draw(image)

    def cell(col, row, text, fill, span=1, left=False):
        x1, x2 = xs[col], xs[col + span]
        y1, y2 = ys[row], ys[row + 1]
        draw.rectangle((x1, y1, x2, y2), fill=fill, outline=outline)
        x = x1 + 8 if left else (x1 + x2) // 2
        draw.text((x, (y1 + y2) // 2), str(text), font=font, fill=ink, anchor="lm" if left else "mm")

    cell(0, 0, "Region", band, left=True)
    cell(0, 1, "", heading)
    col = 1
    for parent, leaves in zip(parents, child_groups, strict=True):
        cell(col, 0, parent, band, len(leaves), left=(layout_id % 2 == 0))
        for leaf in leaves:
            cell(col, 1, leaf, heading)
            col += 1
    columns = [(parent, leaf) for parent, leaves in zip(parents, child_groups, strict=True) for leaf in leaves]
    values = example.sample(range(31, 9999), len(row_names) * len(columns))
    for row, name in enumerate(row_names):
        cell(0, row + 2, name, heading, left=True)
        for index in range(len(columns)):
            cell(index + 1, row + 2, values[row * len(columns) + index], striped if row % 2 else paper)
    image.save(stage_path)
    expected_parent, negative_parent = example.sample(parents, 2)
    column = columns.index((expected_parent, repeated_child))
    number = values[example.randrange(len(row_names)) * len(columns) + column]
    expected = f"{expected_parent} / {repeated_child}"
    negative = f"{negative_parent} / {repeated_child}"
    return number, expected, negative, counts, width


def produce(project, output, lineage, lineage_digest, font, font_digest, groups=32, repeats=4):
    project = project.resolve(strict=True)
    output, lineage = output.resolve(), lineage.resolve(strict=True)
    if (output.exists() or not output.is_relative_to(project) or not lineage.is_relative_to(project)
            or not 1 <= groups <= 100 or not 1 <= repeats <= 16
            or digest(lineage) != lineage_digest or digest(font) != font_digest):
        raise ValueError("The separate confirmation suite requires a fresh output and exact font and source receipt")
    font = ImageFont.truetype(str(font), 20)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".table-confirmation-") as temp:
        stage = Path(temp) / output.name
        (stage / "public/images").mkdir(parents=True, mode=0o700)
        (stage / "private").mkdir(mode=0o700)
        tests, gold, media = [], [], []
        for group in range(groups):
            stable_group = f"external-table-v1-{group:03}"
            for example in range(repeats):
                stem = f"{stable_group}-{example:02}.png"
                relative = Path("public/images") / stem
                generated = stage / relative
                value, correct, incorrect, sizes, widths = render(font, group, example, generated)
                image = str(output / relative)
                pair = identity("external-table-pair-v1", group, example)
                for label, answers in (("A", (correct, incorrect)), ("B", (incorrect, correct))):
                    body = (f"<image>\nThe unique value {value} appears in this table. Which full merged-header path labels its column?"
                            f"\nA. {answers[0]}\nB. {answers[1]}\nAnswer only A or B.")
                    row_id = identity(pair, label)
                    tests.append({"id": row_id, "images": [image], "messages": [{"role": "user", "content": body}]})
                    gold.append({"id": row_id, "group": stable_group, "pair": pair, "choice": label})
                media.append({"image": image, "sha256": digest(generated), "layout": stable_group,
                              "child_counts": sizes, "column_widths_pixels": widths, "style": group % len(STYLES)})
        if len({entry["sha256"] for entry in media}) != groups * repeats:
            raise ValueError("An independent layout unexpectedly produced duplicate media")
        path = stage / "private/gold.jsonl"
        gold_sha = write_rows(path, gold)
        path.chmod(0o600)
        receipt = {
            "schema": 1, "layout_namespace": "external-table-v1", "lineage_sha256": lineage_digest,
            "font_sha256": font_digest, "split": "evaluation_only", "groups": groups, "images": len(media),
            "rows": len(tests), "each_example_has_1_2_and_3_child_columns": True,
            "unequal_column_widths": True, "style_families": len(STYLES),
            "same_leaf_different_parent": True, "identical_suite_for_both_arms": True,
            "public_prompts_sha256": write_rows(stage / "public/test.jsonl", tests),
            "media_sha256": write_rows(stage / "public/media.jsonl", media), "private_gold_sha256": gold_sha,
        }
        (stage / "receipt.json").write_text(json.dumps(receipt, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
        stage.rename(output)
    return receipt


def main():
    parser = ArgumentParser(description=__doc__)
    for path in ("project", "output", "lineage", "font"):
        parser.add_argument("--" + path, type=Path, required=True)
    parser.add_argument("--lineage-sha256", required=True)
    parser.add_argument("--font-sha256", required=True)
    args = parser.parse_args()
    print(json.dumps(produce(args.project, args.output, args.lineage, args.lineage_sha256,
                            args.font, args.font_sha256), sort_keys=True))


if __name__ == "__main__":
    main()
