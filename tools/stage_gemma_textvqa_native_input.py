"""Publish the complete answerless TextVQA plan against the actual target images."""

import argparse
from base64 import b64encode
from hashlib import sha256
import json
from pathlib import Path
import re
from uuid import uuid4

from run_hygon_bound_payload import document, send
from stage_sdxl_official_text_encoder import save, transport


REPO = Path(__file__).resolve().parents[1]
LOCAL = REPO / 'local-only'
NAMESPACE = 'gemma-textvqa-val5000-native-input-e03a9c3516e1-v1'
PLAN_SHA = 'e03a9c3516e1fd542035bbcf03ff2d71fdb4dae7358cf1aa7eaa07261ec0e965'
MEDIA_MANIFEST = '388a384f576c2e7d599f5475a7ff44fbdc7b6eebfec9a4581168184b7e099f3e'
CONTRACT = ('gemma-textvqa-val5000-adapter-preflight-v1/contract.py',
            '85268183847c9af8a5a9d444eaf4fe19cd8df19149ffd77d046c3298132752c7')
INPUTS = {
    'identities': ('training-qwen-generic-public-holdout-v1/TEXTVQA_VAL_051_IDENTITIES.json',
                   'c3e42949ca5d35b655995e4991d8f73a12f12f8da7d1428881f1258d3e0b1886'),
    'questions': ('training-qwen-generic-public-holdout-v1/TEXTVQA_VAL_051_QUESTIONS_WITHOUT_ANSWERS.json',
                  '1d247d3e670aebfd02508383239c48d3a97514e2f0dc37712ae7946f18c4387c'),
    'media': ('gemma-textvqa-val5000-actual-answerless-native-plan-v1/media-for-inference.private.json',
              '25d43517b313e1a7d23dcec8107d0c9eb107597b0a471d98aac2f2c600845f3a'),
    'batches': ('gemma-textvqa-val5000-target-transfer-v1/PLAN.json',
                '7ca159f8d2268b836b5d641c190bea7fd01fd5c32dfeff1fe70f47019e9469e9'),
}


REMOTE = r'''
from base64 import b64decode
from hashlib import sha256
import json, os, signal, sys
from pathlib import Path

def timeout(*_):
    raise TimeoutError("native input verification budget expired")

signal.signal(signal.SIGALRM, timeout)
signal.setitimer(signal.ITIMER_REAL, 135)
incoming = Path("/public/home/aclsylqidf/hygon-inference-refactor-20261014/incoming")
media_root = incoming / ("gemma-textvqa-val5000-media-" + MANIFEST[:16])
out = incoming / NAMESPACE
temporary = out.with_name(out.name + ".incomplete")
need(media_root.resolve(strict=True) == media_root and media_root.stat().st_uid == os.getuid(),
     "VERIFY_CANONICAL_MEDIA_ROOT")
need(not os.path.lexists(out) and not os.path.lexists(temporary), "ORIGINAL_STAGE_EXISTS_RECONCILE")
packet = json.load(sys.stdin)
need(isinstance(packet, dict) and set(packet) == set(PINS), "EXACT_ANSWERLESS_PACKET")
data = {}
for name, expected in PINS.items():
    raw = b64decode(packet[name], validate=True)
    need(0 < len(raw) <= 2 << 20 and sha(raw) == expected, "FROZEN_ANSWERLESS_BYTES_" + name)
    data[name] = raw
plan = input_plan(identities(data["identities"]), document(data["questions"]), document(data["media"]))
need(sha(packed(plan)) == PLAN_SHA, "FROZEN_ORDERED_INPUT_PLAN_SHA")
batches = document(data["batches"])
need([x["index"] for x in batches] == list(range(74)), "EXACT_ALL_MEDIA_BATCHES")
media = {}
media_bytes = 0
for row in batches:
    folder = media_root / f'batch-{row["index"]:03d}'
    need(folder.resolve(strict=True) == folder and folder.stat().st_uid == os.getuid(), "EXACT_BATCH_PATH")
    raw = (folder / "BATCH.json").read_bytes()
    need(0 < len(raw) <= 64 << 10 and sha(raw) == row["roster_SHA256"], "EXACT_ORIGINAL_BATCH_ROSTER")
    roster = document(raw)
    need(roster["manifest_SHA256"] == MANIFEST and roster["index"] == row["index"]
         and len(roster["rows"]) == row["images"], "ORIGINAL_ROSTER_SCOPE")
    size = 0
    for item in roster["rows"]:
        name = item["name"]
        need(re.fullmatch(r"[a-f0-9]{16}\.jpg", name) and name not in media
             and 0 < item["bytes"] <= 6 << 20, "EXACT_UNIQUE_MEDIA_MEMBER")
        path = folder / name
        need(path.resolve(strict=True) == path, "EXACT_ORIGINAL_IMAGE_PATH")
        with path.open("rb") as f:
            start = os.fstat(f.fileno())
            binary = f.read(item["bytes"] + 1)
            end = os.fstat(f.fileno())
        need(len(binary) == item["bytes"] == start.st_size and sha(binary) == item["SHA256"]
             and (start.st_ino,start.st_size,start.st_mtime_ns,start.st_ctime_ns)
               == (end.st_ino,end.st_size,end.st_mtime_ns,end.st_ctime_ns), "INDEPENDENT_TARGET_IMAGE_SHA")
        media[name] = dict(relative_path=name, origin=path.relative_to(media_root).as_posix(),
                           bytes=item["bytes"], SHA256=item["SHA256"], inode=start.st_ino,
                           changed_ns=start.st_ctime_ns, modified_ns=start.st_mtime_ns)
        size += item["bytes"]
    need(row["media_bytes"] == size, "ORIGINAL_BATCH_BYTE_SUM")
    media_bytes += size
need(len(media) == 3166 and media_bytes == 916425313, "FULL_MEDIA_DENOMINATOR")
resolved = []
for qid, question, image in plan:
    target = media[image["relative_path"]]
    need((target["bytes"],target["SHA256"]) == (image["bytes"],image["SHA256"]), "INPUT_MEDIA_BINDING_DIFFERS")
    resolved.append((qid, question, image))
body = packed(dict(schema="GEMMA_TEXTVQA_NATIVE_TARGET_INPUT_V1", canonical_PLAN_SHA256=PLAN_SHA,
                   media_root=str(out / "images"), rows=resolved))
summary = dict(request=REQUEST, schema="GEMMA_TEXTVQA_NATIVE_TARGET_STAGE_V1", namespace=NAMESPACE,
               input_plan_SHA256=PLAN_SHA, native_target_plan_SHA256=sha(body), native_target_plan_bytes=len(body),
               questions=len(resolved), independently_rehashed_images=len(media), independently_rehashed_bytes=media_bytes,
               original_batches=len(batches), native_flat_image_links=len(media),
               extra_image_payload_bytes=0, input_member_SHA256={k:PINS[k] for k in ("identities","questions","media")},
               gold_rows=0, GPU_steps=0, model_loads=0)
temporary.mkdir(mode=0o700)
view = temporary / "images"
view.mkdir(mode=0o700)
for name, image in media.items():
    source = media_root / image["origin"]
    before = source.lstat()
    need(before.st_ino == image["inode"] and before.st_size == image["bytes"]
         and (before.st_ctime_ns,before.st_mtime_ns) == (image["changed_ns"],image["modified_ns"])
         and source.resolve(strict=True) == source, "VERIFIED_IMAGE_REPLACED_BEFORE_LINK")
    os.link(source, view / name)
    link = (view / name).lstat()
    need((link.st_dev,link.st_ino,link.st_size) == (before.st_dev,before.st_ino,before.st_size), "NATIVE_MEDIA_LINK_IDENTITY")
for path, blob in (("input-plan.json", body), ("receipt.json", packed(summary)),
                   *((name + ".json", data[name]) for name in ("identities","questions","media"))):
    with (temporary/path).open("xb") as f:
        f.write(blob)
        f.flush()
        os.fsync(f.fileno())
for folder in (view, temporary):
    dir_fd = os.open(folder, os.O_DIRECTORY)
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)
os.rename(temporary, out)
parent = os.open(incoming, os.O_DIRECTORY)
try:
    os.fsync(parent)
finally:
    os.close(parent)
signal.setitimer(signal.ITIMER_REAL, 0)
print(json.dumps(summary, sort_keys=True), flush=True)
'''


def read_pair(pair):
    name, digest = pair
    raw = (LOCAL / name).read_bytes()
    if not 0 < len(raw) <= 2 << 20 or sha256(raw).hexdigest() != digest:
        raise ValueError(f'Frozen answerless input differs: {Path(name).name}')
    return raw


def prepare(request):
    code = read_pair(CONTRACT)
    values = {name: read_pair(pair) for name, pair in INPUTS.items()}
    context = dict(REQUEST=request, NAMESPACE=NAMESPACE, MANIFEST=MEDIA_MANIFEST, PLAN_SHA=PLAN_SHA,
                   PINS={name: pair[1] for name, pair in INPUTS.items()})
    source = code.decode() + '\n' + '\n'.join(f'{key}={value!r}' for key, value in context.items()) + '\n' + REMOTE
    compile(source, '<target Gemma answerless input verification>', 'exec')
    return source, document({name: b64encode(blob).decode('ascii') for name, blob in values.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--publication', required=True)
    args = parser.parse_args()
    if not re.fullmatch('[0-9a-f]{40}', args.publication):
        parser.error('expected the exact source publication')
    request = uuid4().hex
    source, payload = prepare(request)
    journal = LOCAL / f'gemma-textvqa-native-input-{request}'
    journal.mkdir()
    save(journal/'intent.json', document(dict(request=request, publication=args.publication,
        namespace=NAMESPACE, canonical_PLAN_SHA256=PLAN_SHA, gold_rows=0)))
    result = send(transport(), request=request, program=source, data=payload, packet_cap=10 << 20,
                  send_token=journal/'send.json', authority_seconds=22, write_seconds=75, outcome_seconds=155)
    save(journal/'transport.json', document(result))
    reply = result.get('response')
    if result['remote_outcome'] != 'RESPONSE_OBSERVED' or not isinstance(reply,dict) or reply.get('input_plan_SHA256') != PLAN_SHA:
        raise RuntimeError(f'{request} requires exact target-stage reconciliation')
    print(json.dumps(reply, sort_keys=True), flush=True)


if __name__ == '__main__':
    main()
