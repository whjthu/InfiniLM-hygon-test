"""Bind the original editable PPT corpus to the existing Qwen Swift JPEG runner."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from ppt_editable import canonical, records, shared


CONTRACT = "ppt01-editable-qwen-jpeg-v1"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def adapt(source, output, *, pins, train_limit, dev_limit, require_shared=True):
    from PIL import Image
    import math

    source,output = source.resolve(strict=True),output.resolve()
    if output.exists() or source.is_relative_to(output) or output.is_relative_to(source):
        raise ValueError("Place new Qwen data below its own job directory")
    if require_shared:
        shared(source)
        shared(output.parent)
    for name,expected in pins.items():
        if digest(source/name)!=expected:
            raise ValueError(f"Original PPT source changed: {name}")
    media = {}
    for row in records(source/"images.jsonl"):
        if row["id"] in media:
            raise ValueError("Repeated image identifier")
        media[row["id"]] = row
    limits = {"train":train_limit,"dev":dev_limit}
    seen = set()
    summary = {}
    with TemporaryDirectory(dir=output.parent,prefix=".ppt-qwen-") as work:
        stage = Path(work)/"job"
        data = stage/"data"
        (data/"images").mkdir(parents=True)
        for split in ("train","dev"):
            source_rows = records(source/f"{split}.jsonl")
            ordered = sorted(source_rows,key=lambda row:digest_assigned_id(row["images"][0]))
            chosen = ordered if limits[split] is None else ordered[:limits[split]]
            if not chosen or limits[split] is not None and len(chosen)!=limits[split]:
                raise ValueError(f"Zero or insufficient original pages in {split}")
            adapted, JPEGs = [], []
            for record in chosen:
                image, = map(Path,record["images"])
                identity = image.stem
                if (not re.fullmatch(r"[a-f0-9]{24}",identity) or image.parent!=source/"images"
                        or not image.resolve(strict=True).is_relative_to(source)
                        or set(record)!={"images","messages"}
                        or [row["role"] for row in record["messages"]]!=["user","assistant"]
                        or record["messages"][0]["content"].count("<image>")!=1
                        or media[identity]["split"]!=split or digest(image)!=media[identity]["image_sha256"]):
                    raise ValueError("The frozen PPT source, image or supervision changed")
                new = identity[:16]+".jpg"
                if new in seen:
                    raise ValueError("16-character native filename collision")
                seen.add(new)
                target = data/"images"/new
                with Image.open(image,formats=("PNG",)) as opened:
                    rgb = opened.convert("RGB")
                    rgb.save(target,format="JPEG",quality=98,subsampling=0,optimize=False)
                    with Image.open(target,formats=("JPEG",)) as reopened:
                        if reopened.size != opened.size:
                            raise ValueError("Actual JPEG resolution changed")
                        from PIL import ImageChops, ImageStat
                        rms = ImageStat.Stat(ImageChops.difference(rgb,reopened.convert("RGB"))).rms
                        error = math.sqrt(sum(v*v for v in rms)/3)
                        if error > 3:
                            raise ValueError("Qwen JPEG view introduces excessive pixel error")
                dest = output/"data"/"images"/new
                adapted.append(dict(images=[str(dest)],messages=record["messages"]))
                JPEGs.append(dict(id=identity,png_sha256=media[identity]["image_sha256"],jpeg_name=new,
                                  jpeg_sha256=digest(target),rms_pixel_error=error))
            (data/f"{split}.jsonl").write_bytes(b"".join(map(canonical,adapted)))
            (data/f"{split}.media.jsonl").write_bytes(b"".join(map(canonical,JPEGs)))
            summary[split] = len(adapted)
        receipt = dict(schema=1,contract=CONTRACT,rows=summary,images=summary,source_pins=pins,
                       jsonl_sha256={split:digest(data/f"{split}.jsonl") for split in summary},
                       media_sha256={split:digest(data/f"{split}.media.jsonl") for split in summary})
        metadata = data/"data.json"
        metadata.write_bytes(canonical(receipt))
        dataset = dict(data_manifest_sha256=digest(metadata),data_manifest_contract=CONTRACT,
                       display=dict(title="Qwen3-VL · 可编辑教学幻灯片",
                                    method="截图到可编辑幻灯片结构的图文监督",
                                    name="PPT-01 原创教学幻灯片",version="ppt01-editable-jpeg-v1"))
        (stage/"dataset-contract.json").write_bytes(canonical(dataset))
        stage.rename(output)
    return dict(receipt,**dataset)


def digest_assigned_id(image):
    return sha256(Path(image).stem.encode()).digest()


def main():
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("source",type=Path)
    ap.add_argument("output",type=Path)
    for name in ("train","dev"):
        ap.add_argument("--"+name,type=int)
    for name in ("train","dev","images"):
        ap.add_argument("--"+name+"-sha",required=True)
    a = ap.parse_args()
    if any(n is not None and n < 1 for n in (a.train,a.dev)):
        ap.error("Dataset subset sizes must be positive")
    pins = {name+".jsonl":getattr(a,name+"_sha") for name in ("train","dev","images")}
    print(canonical(adapt(a.source,a.output,pins=pins,train_limit=a.train,dev_limit=a.dev)).decode().strip())


if __name__ == "__main__":
    main()
