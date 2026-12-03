"""Generate original editable slides and score image-to-slide reconstruction."""

from argparse import ArgumentParser
from hashlib import sha256
from io import BytesIO
import json
from math import isfinite
import os
from pathlib import Path
import random
import re
import subprocess
from tempfile import TemporaryDirectory, gettempdir
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


SPLITS = ("train", "dev", "test")
DEFAULT_CONFIG = {
    "seed": 9026, "width": 1280, "height": 720,
    "families": {"train": 96, "dev": 12, "test": 12},
    "slides": {"train": 12000, "dev": 1000, "test": 1000},
}
PALETTES = (("#182D42", "#277469", "#EDF6F4"), ("#29304C", "#654B9D", "#F3EFFA"),
            ("#3D2A3F", "#A7505E", "#FCF0EF"), ("#283540", "#436D9A", "#EFF4FA"))
TOPICS = ("Workshop attendance", "Reading practice", "Lesson completion", "Team rehearsal",
          "Document review", "Research planning", "Project milestones", "Design feedback")
PROMPT = (
    "<image>\nReconstruct this slide as an editable slide JSON. Return only JSON with canvas "
    "{width,height,background} and an elements array. Each element has id, kind and box "
    "[left,top,width,height] in source image pixels. Use these section IDs: title, summary, "
    "detail, footer. Text elements include text, font_px and color. A table contains cells "
    "(including headers), color and accent. A bar chart contains labels, values, series, "
    "maximum, color and accent. Preserve visible content and layout."
)


def canonical(item):
    return (json.dumps(item, sort_keys=True, ensure_ascii=False, allow_nan=False,
                       separators=(",", ":")) + "\n").encode("utf-8")


def digest(raw):
    return sha256(raw).hexdigest()


def records(path):
    with path.open(encoding="utf-8-sig") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def rng(seed, *keys):
    return random.Random(int(digest(canonical([seed, *keys])), 16))


def layouts(config):
    width, height, seed = (config[x] for x in ("width", "height", "seed"))
    if (not all(type(x) is int for x in (height, width, seed)) or
            not (960 <= width <= 1920 and 540 <= height <= 1080) or width * 9 != height * 16):
        raise ValueError("Choose a 16:9 canvas between 960x540 and 1920x1080 and an integer seed")
    counts, slides = config["families"], config["slides"]
    if (set(counts) != set(SPLITS) or set(slides) != set(SPLITS) or
            any(type(v) is not int or v < 1 for v in (*counts.values(), *slides.values())) or
            any(slides[s] < counts[s] for s in SPLITS) or sum(counts.values()) > 500 or
            sum(slides.values()) > 50_000):
        raise ValueError("Freeze positive split family and slide counts within the supported size")
    family_keys = list(range(sum(counts.values())))
    rng(seed, "family-order").shuffle(family_keys)
    offset = 0
    seen = set()
    for split in SPLITS:
        minimum, extra = divmod(slides[split],counts[split])
        for within, family in enumerate(family_keys[offset:offset + counts[split]]):
            f = rng(seed, "layout", family)
            margin = f.randrange(52, 86)
            top = f.randrange(36, 65)
            gap = f.randrange(28, 46)
            title_h, footer_h = 82, 50
            detail_top = top + title_h + 30
            main_h = 720 - detail_top - footer_h - 50
            summary_width = f.randrange(310, 425)
            detail_width = 1280 - 2 * margin - gap - summary_width
            summary_side = f.choice(("left", "right"))
            detail_left = margin if summary_side == "right" else margin + summary_width + gap
            summary_left = margin if summary_side == "left" else margin + detail_width + gap
            boxes = {
                "title": [margin, top, 1280 - 2 * margin, title_h],
                "summary": [summary_left, detail_top + f.randrange(0, 20), summary_width, main_h - 20],
                "detail": [detail_left, detail_top, detail_width, main_h],
                "footer": [margin, 720 - margin // 2 - footer_h, 1280 - 2 * margin, footer_h],
            }
            boxes = {key: [round(v * width / 1280) for v in val] for key, val in boxes.items()}
            identity = digest(canonical(boxes))
            if identity in seen:
                raise ValueError("Duplicate rendered template geometry. Change the generation seed.")
            seen.add(identity)
            yield split, family, identity, boxes, f.choice(PALETTES), minimum + int(within < extra)
        offset += counts[split]


def slide(config, family, sample, boxes, palette):
    f = rng(config["seed"], "content", family, sample)
    color, accent, background = palette
    topic = f.choice(TOPICS)
    values = f.sample(range(14, 93), 4)
    labels = ["Week 1", "Week 2", "Week 3", "Week 4"]
    peak = labels[values.index(max(values))]
    earliest = labels[0]
    kind = "table" if (family + sample) % 2 == 0 else "bar"
    detail = dict(id="detail", kind=kind, box=boxes["detail"], color=color, accent=accent)
    if kind == "table":
        detail["cells"] = [["Period", "Count"], *[[label, str(v)] for label, v in zip(labels, values)]]
    else:
        detail.update(labels=labels, values=values, series="Count", maximum=100)
    factor = config["width"] / 1280
    return {"canvas": dict(width=config["width"], height=config["height"], background=background),
            "elements": [
                dict(id="title", kind="text", box=boxes["title"], text=topic,
                     font_px=round(49 * factor), color=color),
                dict(id="summary", kind="text", box=boxes["summary"],
                     text=f"Highest count\n{peak}: {max(values)}\n\nStarting count\n{earliest}: {values[0]}",
                     font_px=round(32 * factor), color=color),
                detail,
                dict(id="footer", kind="text", box=boxes["footer"],
                     text="Practice brief", font_px=round(22 * factor), color=accent),
            ]}


def write_png(document, font, target):
    from PIL import Image, ImageDraw, ImageFont

    size = (document["canvas"]["width"],document["canvas"]["height"])
    image = Image.new("RGB", size, document["canvas"]["background"])
    draw = ImageDraw.Draw(image)
    for item in document["elements"]:
        x,y,w,h = item["box"]
        color = item["color"]
        face = ImageFont.truetype(str(font), item.get("font_px", max(14, round(size[0] / 53))))
        if item["kind"] == "text":
            extent = draw.multiline_textbbox((x,y),item["text"],font=face,spacing=5)
            if extent[2]>x+w or extent[3]>y+h:
                raise ValueError(f"Text overflows {item['id']} in the screenshot")
            draw.multiline_text((x,y),item["text"],fill=color,font=face,spacing=5)
        elif item["kind"] == "table":
            cells = item["cells"]
            for i,row in enumerate(cells):
                for j,value in enumerate(row):
                    x0,x1 = x+j*w/len(row),x+(j+1)*w/len(row)
                    y0,y1 = y+i*h/len(cells),y+(i+1)*h/len(cells)
                    draw.rectangle((x0,y0,x1-2,y1-2),fill=item["accent"] if i == 0 else "#FFFFFF")
                    draw.text((x0+13,(y0+y1)/2),value,font=face,fill="#FFFFFF" if i == 0 else color,anchor="lm")
        else:
            left,right = x + 35, x + w - 18
            baseline, ceiling = y+h-42, y+18
            step = (right-left)/len(item["values"])
            draw.line((left,baseline,right,baseline),fill=color,width=2)
            draw.text((left,ceiling),item["series"],font=face,fill=color)
            for i,(label,value) in enumerate(zip(item["labels"],item["values"])):
                middle = left + (i+.5)*step
                bar_top = baseline - (baseline-ceiling-30)*value/item["maximum"]
                draw.rectangle((middle-step*.27,bar_top,middle+step*.27,baseline-1),fill=item["accent"])
                draw.text((middle,bar_top-4),str(value),font=face,fill=color,anchor="mb")
                draw.text((middle,baseline+9),label,font=face,fill=color,anchor="mt")
    image.save(target,format="PNG")


def canonical_zip(raw):
    """Freeze ZIP timestamps, including the embedded chart workbook."""
    output = BytesIO()
    with ZipFile(BytesIO(raw)) as archive, ZipFile(output,"w",ZIP_DEFLATED) as result:
        for name in sorted(archive.namelist()):
            data = archive.read(name)
            if name.endswith(".xlsx"):
                data = canonical_zip(data)
            elif name == "docProps/core.xml":
                data = re.sub(rb"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z", b"2026-01-01T00:00:00Z", data)
            info = ZipInfo(name, date_time=(2026,1,1,0,0,0))
            result.writestr(info,data,compress_type=ZIP_DEFLATED)
    return output.getvalue()


def write_pptx(document, font, target):
    from PIL import ImageFont
    from pptx import Presentation
    from pptx.chart.data import CategoryChartData
    from pptx.dml.color import RGBColor
    from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION
    from pptx.util import Emu, Pt

    font_name = ImageFont.truetype(str(font),24).getname()[0]
    deck = Presentation()
    canvas = document["canvas"]
    deck.slide_width,deck.slide_height = Emu(canvas["width"] * 9525),Emu(canvas["height"] * 9525)
    page = deck.slides.add_slide(deck.slide_layouts[6])

    def paint(value):
        return RGBColor.from_string(value[1:].upper())

    def style(paragraph,fontsize,value):
        paragraph.font.name = font_name
        paragraph.font.size = Pt(fontsize * .75)
        paragraph.font.color.rgb = paint(value)
        paragraph.space_after = Pt(0)

    page.background.fill.solid()
    page.background.fill.fore_color.rgb = paint(canvas["background"])
    for item in document["elements"]:
        box = [Emu(px * 9525) for px in item["box"]]
        color = item["color"]
        if item["kind"] == "text":
            shape = page.shapes.add_textbox(*box)
            frame = shape.text_frame
            frame.margin_left = frame.margin_right = frame.margin_top = frame.margin_bottom = Emu(0)
            frame.text = item["text"]
            for paragraph in frame.paragraphs:
                style(paragraph,item["font_px"],color)
        elif item["kind"] == "table":
            cells = item["cells"]
            shape = page.shapes.add_table(len(cells),len(cells[0]),*box)
            for i,row in enumerate(cells):
                for j,text in enumerate(row):
                    cell = shape.table.cell(i,j)
                    cell.text = text
                    cell.fill.solid()
                    cell.fill.fore_color.rgb = paint(item["accent"] if i == 0 else "#FFFFFF")
                    style(cell.text_frame.paragraphs[0],canvas["width"]/53,
                          "#FFFFFF" if i == 0 else color)
        else:
            data = CategoryChartData()
            data.categories = item["labels"]
            data.add_series(item["series"],item["values"])
            shape = page.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED,*box,data)
            chart = shape.chart
            chart.has_legend = False
            chart.has_title = True
            chart.chart_title.text_frame.text = item["series"]
            chart.value_axis.minimum_scale = 0
            chart.value_axis.maximum_scale = item["maximum"]
            chart.plots[0].has_data_labels = True
            chart.plots[0].data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
            fill = chart.series[0].format.fill
            fill.solid()
            fill.fore_color.rgb = paint(item["accent"])
        shape.name = item["id"]
    raw = BytesIO()
    deck.save(raw)
    target.write_bytes(canonical_zip(raw.getvalue()))


def shared(path):
    if os.name != "posix":
        raise ValueError("Normal generation runs only on the project shared filesystem")
    fs = subprocess.check_output(["findmnt","-n","-o","FSTYPE","-T",str(path)],
                                 text=True,timeout=8).strip()
    if fs not in {"afs","openafs","nfs","nfs4"}:
        raise ValueError("Normal generation runs only on AFS/NFS")


def generate(config, public, private, font, *, fixture=False):
    plan = list(layouts(config))
    counts = {s:sum(n for split,_,_,_,_,n in plan if split == s) for s in SPLITS}
    if public.is_symlink() or private.is_symlink():
        raise ValueError("Output directories cannot be symbolic links")
    public, private = public.resolve(), private.resolve()
    if public == private or public.is_relative_to(private) or private.is_relative_to(public):
        raise ValueError("Put inference and private gold into disjoint directory trees")
    for target in (public,private):
        if target.exists() or target.is_symlink() or not target.parent.is_dir():
            raise ValueError("Choose unused output directories with existing parents")
        if not fixture:
            shared(target.parent)
    if fixture and (sum(counts.values())>12 or not all(
            target.is_relative_to(Path(gettempdir()).resolve()) for target in (public,private))):
        raise ValueError("The local fixture is limited to twelve slides in the system temporary directory")
    font_sha = digest(font.read_bytes())
    with (
        TemporaryDirectory(dir=public.parent,prefix=".ppt-public-") as pub_tmp,
        TemporaryDirectory(dir=private.parent,prefix=".ppt-gold-") as gold_tmp,
    ):
        pub_stage,gold_stage = Path(pub_tmp)/"data",Path(gold_tmp)/"data"
        pub_stage.mkdir()
        gold_stage.mkdir(mode=0o700)
        (pub_stage/"images").mkdir()
        (gold_stage/"semantics").mkdir()
        (gold_stage/"pptx").mkdir()
        public_rows = {s:[] for s in SPLITS}
        gold, assets = [], []
        for split,family,layout_id,boxes,palette,number in plan:
            for sample in range(number):
                ident = digest(canonical([config["seed"],family,sample,"ppt-editable-v1"]))[:24]
                document = slide(config,family,sample,boxes,palette)
                image = pub_stage/"images"/f"{ident}.png"
                meaning = gold_stage/"semantics"/f"{ident}.json"
                deck = gold_stage/"pptx"/f"{ident}.pptx"
                write_png(document,font,image)
                write_pptx(document,font,deck)
                meaning.write_bytes(canonical(document))
                messages = [dict(role="user",content=PROMPT)]
                example = dict(images=[str(public/"images"/image.name)],messages=messages)
                if split == "test":
                    example["id"] = ident
                else:
                    messages.append(dict(role="assistant",content=canonical(document).decode().strip()))
                public_rows[split].append(example)
                assets.append(dict(id=ident,split=split,image_sha256=digest(image.read_bytes())))
                gold.append(dict(id=ident,split=split,family=f"family-{family:04d}",layout_sha256=layout_id,
                                 semantics_sha256=digest(meaning.read_bytes()),pptx_sha256=digest(deck.read_bytes()),
                                 semantics=document))
        for split in SPLITS:
            (pub_stage/f"{split}.jsonl").write_bytes(b"".join(map(canonical,public_rows[split])))
        (pub_stage/"images.jsonl").write_bytes(b"".join(map(canonical,assets)))
        for split in SPLITS:
            (gold_stage/f"{split}.gold.jsonl").write_bytes(b"".join(canonical(row) for row in gold if row["split"]==split))
        report = dict(schema=1, counts=counts, families=config["families"], font_sha256=font_sha,
                      family_composition=[dict(split=s,family=f"family-{i:04d}",layout_sha256=k,slides=n)
                                          for s,i,k,_,_,n in plan],
                      config_sha256=digest(canonical(config)),
                      public_files={f.name:digest(f.read_bytes()) for f in pub_stage.glob("*.jsonl")})
        (gold_stage/"receipt.json").write_bytes(canonical(report))
        gold_stage.rename(private)
        pub_stage.rename(public)
    return report


def area(box):
    return box[2]*box[3]


def intersection(a,b):
    width = max(0,min(a[0]+a[2],b[0]+b[2])-max(a[0],b[0]))
    height = max(0,min(a[1]+a[3],b[1]+b[3])-max(a[1],b[1]))
    return width * height


def assess(expected, response):
    if isinstance(response,str):
        response = json.loads(response)
    if not isinstance(response,dict) or not isinstance(response.get("elements"),list):
        raise ValueError("Expected a slide JSON object")
    got = {}
    for item in response["elements"]:
        key = item["id"]
        box = item["box"]
        if (not isinstance(key,str) or key in got or not isinstance(box,list) or len(box)!=4 or
                any(type(v) not in (int,float) or not isfinite(v) for v in box) or
                any(v <= 0 for v in box[2:])):
            raise ValueError("Element identifiers and bounding boxes must be valid and unique")
        got[key] = item
    w,h = (expected["canvas"][key] for key in ("width","height"))
    metrics = dict(content=0, style=0, element_kind=0,bbox_iou=0.,overflow=0,overlap=0)
    count = len(expected["elements"])
    for ref in expected["elements"]:
        item = got.get(ref["id"])
        if not item or item.get("kind") != ref["kind"]:
            continue
        metrics["element_kind"] += 1
        keys = {"text":("text",),"table":("cells",),"bar":("series","labels","values","maximum")}[ref["kind"]]
        metrics["content"] += all(item.get(key)==ref[key] for key in keys)
        style_keys = ("color","font_px") if ref["kind"] == "text" else ("color","accent")
        metrics["style"] += all(item.get(key)==ref[key] for key in style_keys)
        a,b = ref["box"],item["box"]
        match = intersection(a,b)
        metrics["bbox_iou"] += match/(area(a)+area(b)-match)
    extras = len(set(got)-{item["id"] for item in expected["elements"]})
    for key in ("content","style","element_kind","bbox_iou"):
        metrics[key] /= count + extras
    boxes = [item["box"] for item in got.values()]
    metrics["overflow"] = sum(x<0 or y<0 or x+width>w or y+height>h for x,y,width,height in boxes)
    metrics["overlap"] = sum(intersection(a,b) > 0 for i,a in enumerate(boxes) for b in boxes[i+1:])
    metrics["canvas_exact"] = response.get("canvas")==expected["canvas"]
    metrics["exact_slide"] = (metrics["content"] == metrics["style"] == metrics["element_kind"] == metrics["bbox_iou"] == 1
                              and metrics["canvas_exact"] and not metrics["overflow"] and not metrics["overlap"])
    return metrics


def score(gold, predictions):
    answers = records(gold)
    if not answers or len({row["id"] for row in answers})!=len(answers) or any(
            row["split"]!="test" for row in answers):
        raise ValueError("The scorer expects the private independent test gold roster")
    result = {}
    for row in records(predictions):
        if row["id"] in result:
            raise ValueError("Duplicate prediction identifier")
        result[row["id"]] = row.get("prediction",row.get("response"))
    supplied = set(result)
    rows_out = []
    for answer in answers:
        ident = answer["id"]
        metrics = None
        if ident in result:
            try:
                metrics = assess(answer["semantics"],result.pop(ident))
            except (TypeError,KeyError,OverflowError,ValueError):
                pass
        rows_out.append(dict(id=ident,outcome=("ok" if metrics else "invalid" if ident in supplied else "missing"),
                             **(metrics or dict(content=0,style=0,element_kind=0,bbox_iou=0,overflow=0,
                                                overlap=0,canvas_exact=False,exact_slide=False))))
    return dict(planned=len(answers), unexpected_prediction_ids=sorted(result),
                **{k:sum(row[k] for row in rows_out)/len(answers) for k in
                   ("content","style","element_kind","bbox_iou","canvas_exact","exact_slide")},
                details=rows_out)


def main():
    parser = ArgumentParser(description=__doc__)
    phases = parser.add_subparsers(dest="phase",required=True)
    phases.add_parser("default-config")
    make = phases.add_parser("generate")
    for key in ("config","public","private","font"):
        make.add_argument(key,type=Path)
    make.add_argument("--fixture",action="store_true")
    judge = phases.add_parser("score")
    for key in ("gold","predictions","result"):
        judge.add_argument(key,type=Path)
    args = parser.parse_args()
    if args.phase=="default-config":
        result = DEFAULT_CONFIG
    elif args.phase=="generate":
        result = generate(json.loads(args.config.read_bytes()),args.public.absolute(),args.private.absolute(),
                          args.font.resolve(strict=True),fixture=args.fixture)
    else:
        result = score(args.gold,args.predictions)
        with args.result.open("xb") as stream:
            stream.write(canonical(result))
    print(canonical({k:v for k,v in result.items() if k not in ("details","family_composition")}).decode().strip())


if __name__ == "__main__":
    main()
