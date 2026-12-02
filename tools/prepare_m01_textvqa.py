"""Prepare the public TextVQA baseline for Qwen M01 on shared storage."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import ssl
import subprocess
from time import sleep
import unicodedata
from urllib.request import Request, urlopen
from zipfile import ZipFile

from cluster_node_heartbeat import write_snapshot
from training_pipeline_contracts import need


ROOT = "https://dl.fbaipublicfiles.com/textvqa/"
ASSETS = {
    "train.json": ("data/TextVQA_0.5.1_train.json", 21634937, "95f5c407db56cba56a177799dcd685a7cc0ec7c0d851b59910acf7786d31b68a"),
    "dev.json": ("data/TextVQA_0.5.1_val.json", 3116162, "4ceb5aadc1a41719d0a3e4dfdf06838bcfee1db569a9a65ee67d31c99893081d"),
    "media.zip": ("images/train_val_images.zip", 7072297970, "ecf35005640d0708eae185aab1c0a10f89b2db7420b29185a1ed92a8f4290498"),
}
IMAGE = re.compile(r"[0-9a-f]{16}")


def file_hash(path):
    with path.open("rb") as stream:
        return sha256_stream(stream)


def sha256_stream(stream):
    hasher = sha256()
    while block := stream.read(1 << 20):
        hasher.update(block)
    return hasher.hexdigest()


def shared(path):
    fs = subprocess.check_output(["findmnt", "-n", "-o", "FSTYPE", "--target", str(path)], text=True).strip()
    need(fs in {"afs", "openafs", "nfs", "nfs4"}, f"需要远端共享盘，当前文件系统为 {fs}")


def fetch(cache, name, ssl_context):
    import fcntl
    suffix, size, digest = ASSETS[name]
    path = cache / name
    temporary = path.with_suffix(path.suffix + ".download")
    with path.with_suffix(path.suffix + ".lock").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        if path.is_file() and path.stat().st_size == size and file_hash(path) == digest:
            return path
        saved = temporary.stat().st_size if temporary.is_file() else 0
        need(0 <= saved <= size, f"{name} 已缓存的分段数据超出文件范围")
        need(shutil.disk_usage(cache).free >= size - saved, f"共享盘空间不足，{name} 仍需 {size-saved} 字节")
        increment = 8 << 20
        with temporary.open("ab") as target:
            while saved < size:
                end = min(size, saved + increment)-1
                request = Request(ROOT + suffix, headers={"Range": f"bytes={saved}-{end}", "Accept-Encoding": "identity"})
                for retry in range(3):
                    try:
                        with urlopen(request, context=ssl_context, timeout=25) as response:
                            need(response.status == 206 and response.headers.get("Content-Range") == f"bytes {saved}-{end}/{size}",
                                 f"{name} 未提供请求的精确分段 {saved}-{end}")
                            block = response.read(end-saved+2)
                            if len(block) != end-saved+1:
                                raise OSError(f"{name} 在 {saved} 字节处收到不完整分段")
                        break
                    except OSError:
                        if retry == 2:
                            raise
                        sleep(2**retry)
                target.write(block)
                target.flush()
                saved = end+1
                if saved == size or saved % (64 << 20) == 0:
                    print(json.dumps({"asset": name, "received": saved, "bytes": size}), flush=True)
        need(file_hash(temporary) == digest, f"{name} 分段完成，整文件 SHA 校验失败")
        temporary.replace(path)
    return path


def examples(file):
    rows = json.loads(file.read_bytes())["data"]
    for row in rows:
        need(IMAGE.fullmatch(row["image_id"]), "TextVQA image_id 不合法")
        choices = Counter(" ".join(unicodedata.normalize("NFKC", v).casefold().split()) for v in row["answers"] if v.strip())
        top = choices.most_common(2)
        if top and top[0][1] >= 3 and (len(top) == 1 or top[0][1] > top[1][1]):
            if "<image>" not in row["question"] and "<image>" not in top[0][0]:
                yield row["image_id"], row["question"], top[0][0], row["question_id"]


def build(run, train, dev, media):
    """Join the published splits to exact image IDs and exclude cross-split duplicates."""
    run.mkdir(parents=True, exist_ok=True)
    images = run / "images"
    images.mkdir(exist_ok=True)
    splits = {"train": list(examples(train)), "dev": list(examples(dev))}
    training_ids = {r[0] for r in splits["train"]}
    dev_ids = {r[0] for r in splits["dev"]}
    need(not training_ids.intersection(dev_ids), "训练与开发集存在相同图像 ID")
    ids = training_ids | dev_ids
    with ZipFile(media) as archive:
        files = {}
        for item in archive.infolist():
            name = PurePosixPath(item.filename).name
            stem = Path(name).stem
            if stem in ids and Path(name).suffix.lower() in {".jpg", ".jpeg", ".png"}:
                need(stem not in files, f"媒体归档有重复图像 ID：{stem}")
                files[stem] = item
        missing = ids - files.keys()
        need(not missing, f"媒体归档缺 {len(missing)} 张图")
        paths, digests = {}, {}
        for ident in sorted(ids):
            item = files[ident]
            target = images / (ident + Path(item.filename).suffix.lower())
            raw = archive.read(item)
            digest = sha256(raw).hexdigest()
            if not target.exists() or file_hash(target) != digest:
                target.write_bytes(raw)
            paths[ident], digests[ident] = target, digest
    dev_hashes = {digests[ident] for ident in dev_ids}
    manifest = {"schema": 1, "source": "TextVQA 0.5.1", "rows": {}, "images": {}, "jsonl_sha256": {}}
    for split, rows in splits.items():
        used = set()
        destination = run / (split + ".jsonl")
        temporary = destination.with_suffix(".jsonl.partial")
        count, excluded = 0, 0
        with temporary.open("w", encoding="utf-8", newline="\n") as stream:
            for ident, question, answer, _ in rows:
                if split == "train" and digests[ident] in dev_hashes:
                    excluded += 1
                    continue
                item = {"images": [str(paths[ident])], "messages": [
                    {"role": "user", "content": "<image>\n" + question}, {"role": "assistant", "content": answer}]}
                stream.write(json.dumps(item, ensure_ascii=False) + "\n")
                count += 1
                used.add(ident)
        need(count > 0, f"{split} 没有有效训练格式样本")
        temporary.replace(destination)
        manifest["rows"][split], manifest["images"][split] = count, len(used)
        manifest["jsonl_sha256"][split] = file_hash(destination)
        manifest[f"{split}_cross_split_duplicate_rows"] = excluded
    write_snapshot(run / "data.json", manifest)
    return manifest


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--ca-file", type=Path)
    args = parser.parse_args()
    for path in (args.output, args.cache):
        path.mkdir(parents=True, exist_ok=True)
        shared(path)
    saved = args.output / "data.json"
    if saved.is_file():
        receipt = json.loads(saved.read_bytes())
        if all((args.output / f"{split}.jsonl").is_file() and
               file_hash(args.output / f"{split}.jsonl") == receipt["jsonl_sha256"][split] for split in ("train", "dev")):
            print(json.dumps(receipt, ensure_ascii=False))
            return
    context = ssl.create_default_context(cafile=str(args.ca_file) if args.ca_file else None)
    sources = [fetch(args.cache.resolve(), name, context) for name in ASSETS]
    print(json.dumps(build(args.output.resolve(), *sources), ensure_ascii=False))


if __name__ == "__main__":
    main()
