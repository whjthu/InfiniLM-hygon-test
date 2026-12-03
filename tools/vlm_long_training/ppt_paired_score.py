"""Compare two frozen blind PPT-01 prediction arms and check native editability."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from io import BytesIO
from math import isfinite
import json
from pathlib import Path
from random import Random
import re

from ppt_editable import assess, canonical, records, write_pptx


class InMemoryPresentation:
    def __init__(self):
        self.content = b""

    def write_bytes(self, raw):
        self.content = raw


def check_native(document, font):
    from pptx import Presentation

    for item in document["elements"]:
        if (item["kind"] not in {"text","table","bar"}
                or any(type(n) is not int for n in item["box"])
                or not re.fullmatch(r"#[0-9a-fA-F]{6}",item["color"])):
            return False
        if item["kind"]=="table" and (not 2<=len(item["cells"])<=12 or
                not all(len(line)==len(item["cells"][0]) and 2<=len(line)<=6 and
                        all(isinstance(s,str) and len(s)<=160 for s in line) for line in item["cells"])):
            return False
        if item["kind"]=="bar" and (not 2<=len(item["values"])==len(item["labels"])<=10 or
                any(type(value) not in (int,float) or not isfinite(value) for value in item["values"])):
            return False
    if not 1<=len(document["elements"])<=12:
        return False
    output = InMemoryPresentation()
    write_pptx(document,font,output)
    parsed = Presentation(BytesIO(output.content))
    expected = {item["id"]:item["kind"] for item in document["elements"]}
    actual = {}
    for shape in parsed.slides[0].shapes:
        actual[shape.name] = ("table" if shape.has_table else "bar" if shape.has_chart else
                              "text" if shape.has_text_frame else "unsupported")
    return expected==actual and len(parsed.slides)==1


def item_score(gold, witness, font):
    target = gold["semantics"]
    kind = next(e["kind"] for e in target["elements"] if e["id"]=="detail")
    score = dict(id=gold["id"],family=gold["family"],expected_detail=kind,format=0,editable=0,detail_exact=0,
                 exact_slide=0,bbox_iou=0,content=0,style=0,overlap=0,overflow=0,status="missing")
    if witness is None:
        return score
    if witness.get("finish_reason")!="stop" or not witness.get("prediction"):
        score["status"] = "cap" if witness.get("finish_reason")=="length" else "failed"
        return score
    score["status"] = "invalid"
    try:
        document = json.loads(witness["prediction"]) if isinstance(witness["prediction"],str) else witness["prediction"]
        canvas = document["canvas"]
        if (set(document)!={"canvas","elements"} or set(canvas)!={"width","height","background"} or
                any(type(canvas[key]) is not int or canvas[key]<=0 for key in ("width","height")) or
                not re.fullmatch(r"#[0-9a-fA-F]{6}",canvas["background"]) or
                any(item.get("kind") not in {"text","table","bar"} for item in document["elements"])):
            raise ValueError("Expected the frozen slide schema")
        metrics = assess(target,document)
        score.update(format=1,status="ok",**{key:metrics[key] for key in
                     ("exact_slide","bbox_iou","content","style","overlap","overflow")})
        ref = next(e for e in target["elements"] if e["id"]=="detail")
        actual = next((e for e in document["elements"] if e["id"]=="detail"),{})
        fields = ("cells",) if kind=="table" else ("labels","values","series","maximum")
        score["detail_exact"] = int(actual.get("kind")==kind and all(actual.get(key)==ref[key] for key in fields))
        if metrics["canvas_exact"] and not metrics["overflow"] and not metrics["overlap"]:
            score["editable"] = int(check_native(document,font))
    except (AttributeError,IndexError,KeyError,OverflowError,TypeError,ValueError):
        pass
    return score


def paired(gold_path, prediction_root, receipt_sha, gold_sha, font):
    receipt_bytes = (prediction_root/"prediction-receipt.json").read_bytes()
    if sha256(receipt_bytes).hexdigest()!=receipt_sha:
        raise ValueError("Independent scoring must use the exact frozen prediction receipt")
    receipt = json.loads(receipt_bytes)
    if (receipt["gold_read"] is not False or receipt["arms"]!=["base","candidate"]
            or receipt["sample_count"]!=64 or receipt["cap"]!=1024):
        raise ValueError("Expected matched exact blind arms and fixed cap")
    if sha256(gold_path.read_bytes()).hexdigest()!=gold_sha:
        raise ValueError("The original independent gold SHA differs")
    gold = {row["id"]:row for row in records(gold_path)}
    if len(gold)!=64 or any(row["split"]!="test" for row in gold.values()) or len(
            {row["family"] for row in gold.values()})!=8:
        raise ValueError("Expected all original blind pages and eight untouched families")
    arms, sums = {}, {}
    for arm in receipt["arms"]:
        target = prediction_root/f"{arm}.jsonl"
        if sha256(target.read_bytes()).hexdigest()!=receipt["predictions_sha256"][arm]:
            raise ValueError("Original arm bytes differ")
        observed = records(target)
        mapped = {row["id"]:row for row in observed}
        if len(mapped)!=len(observed) or not mapped.keys() <= gold.keys():
            raise ValueError("Duplicate or foreign prediction identifiers")
        rows = [item_score(gold[key],mapped.get(key),font) for key in gold]
        arms[arm] = rows
        metrics = ("format","editable","detail_exact","exact_slide","bbox_iou","content","style")
        sums[arm] = {key:sum(row[key] for row in rows)/len(rows) for key in metrics}
        sums[arm]["outcomes"] = dict(Counter(row["status"] for row in rows))
        sums[arm]["detail_by_kind"] = {kind:sum(x["detail_exact"] for x in rows if x["expected_detail"]==kind)
                                      for kind in ("table","bar")}
    families = {}
    for base,candidate in zip(arms["base"],arms["candidate"]):
        families.setdefault(base["family"],[]).append(candidate["exact_slide"]-base["exact_slide"])
    group_deltas = [sum(v)/len(v) for _,v in sorted(families.items())]
    r = Random(9026)
    bootstrap = sorted(sum(r.choices(group_deltas,k=len(group_deltas)))/len(group_deltas) for _ in range(2000))
    return dict(schema=1,planned=64,families=8,receipt_sha256=receipt_sha,gold_sha256=gold_sha,summaries=sums,per_arm=arms,
                detail_denominators=dict(Counter(row["expected_detail"] for row in arms["base"])),
                exact_delta_95_percent_group_bootstrap=[bootstrap[50],bootstrap[1949]])


def main():
    ap = ArgumentParser(description=__doc__)
    for name in ("gold","predictions","font","output"):
        ap.add_argument(name,type=Path)
    ap.add_argument("--receipt-sha",required=True)
    ap.add_argument("--gold-sha",required=True)
    a = ap.parse_args()
    result = paired(a.gold,a.predictions,a.receipt_sha,a.gold_sha,a.font)
    with a.output.open("xb") as f:
        f.write(canonical(result))
    print(canonical({k:v for k,v in result.items() if k!="per_arm"}).decode().strip())


if __name__=="__main__":
    main()
