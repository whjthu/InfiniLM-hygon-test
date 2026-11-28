"""Stage the frozen InternVL CP25 holdout in bounded, acknowledged parts."""

import argparse
from base64 import b64decode
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path, PurePosixPath
import subprocess
from uuid import uuid4

import stage_internvl_cp25_confirmatory_val96 as original
import stage_sdxl_official_text_encoder as transfer
from run_hygon_bound_payload import digest, document, send


LABEL = original.STAGE_LABEL.removesuffix("-v1") + "-chunked-v2"
CPU_LABEL = original.CPU_LABEL.removesuffix("-v1") + "-chunked-closure-v3"
CPU_DEPENDENCY = "internvl_gqa_miopen_home.py"
ROOT = PurePosixPath("/public/home/aclsylqidf/hygon-inference-refactor-20261014/results")
BLOCK = 2 << 20
NAMESPACE = LABEL + "-parts"
LOCAL = original.LOCAL

INIT = r"""
if any(os.path.lexists(path) for path in (original, final, dest)):
    raise ValueError('EXISTING_SOURCE_OR_DESTINATION')
plan = sys.stdin.buffer.read(16385)
if not (0 < len(plan) <= 16384 and pin(plan) == PLAN_PIN):
    raise ValueError('FROZEN_PART_PLAN_EXTENT_OR_SHA')
if json.loads(plan)['archive_SHA256'] != PACKET_SHA:
    raise ValueError('FROZEN_ARCHIVE_SHA')
os.umask(0o077)
dest.mkdir(mode=0o700)
save(dest/'plan.json', plan)
reply(state='INIT')
"""

ASSEMBLE = r"""
from io import BytesIO, TextIOWrapper

assert not any(os.path.lexists(path) for path in (original, final, dest/'assembly-intent.json'))
plan = (dest/'plan.json').read_bytes()
assert pin(plan) == PLAN_PIN
recipe = json.loads(plan)
assert recipe['archive_SHA256'] == PACKET_SHA and recipe['archive_bytes'] == PACKET_BYTES
parts = []
offset = 0
for index, row in enumerate(recipe['chunks']):
    assert row['index'] == index and row['offset'] == offset and 0 < row['bytes'] <= BLOCK
    stem = f'part-{index:03d}'
    part = dest / (stem + '.bin')
    receipt = dest / (stem + '.json')
    assert not os.path.lexists(dest / (stem + '.incomplete'))
    assert part.is_file() and part.resolve(strict=True) == part and part.stat().st_size == row['bytes']
    assert receipt.is_file() and receipt.resolve(strict=True) == receipt and receipt.stat().st_size <= 4096
    ack = json.loads(receipt.read_bytes())
    assert (ack['plan_sha256'], ack['state'], ack['index'], ack['bytes'], ack['sha256']) == (
        PLAN_PIN, 'PART', index, row['bytes'], row['sha256'])
    chunk = part.read_bytes()
    assert len(chunk) == row['bytes'] and pin(chunk) == row['sha256']
    parts.append(chunk)
    offset += len(chunk)
packet = b''.join(parts)
assert offset == len(packet) == PACKET_BYTES and pin(packet) == PACKET_SHA
save(dest/'assembly-intent.json', doc(dict(request=REQUEST, archive_SHA256=PACKET_SHA, plan_sha256=PLAN_PIN)))
sys.stdin = TextIOWrapper(BytesIO(packet), encoding='utf-8')
"""

STATUS = r"""
present = []
if dest.is_dir():
    raw = (dest/'plan.json').read_bytes()
    assert 0 < len(raw) <= 16384 and pin(raw) == PLAN_PIN
    for index, row in enumerate(json.loads(raw)['chunks']):
        stem = f'part-{index:03d}'
        part = dest/(stem+'.bin')
        ack = dest/(stem+'.json')
        if part.is_file() and ack.is_file() and part.stat().st_size == row['bytes'] and ack.stat().st_size <= 4096:
            if pin(part.read_bytes()) == row['sha256'] and json.loads(ack.read_bytes())['plan_sha256'] == PLAN_PIN:
                present.append(index)
receipt = final/'verified-upload.json'
result = None
if receipt.is_file():
    assert receipt.resolve(strict=True) == receipt and 0 < receipt.stat().st_size <= 8192
    raw = receipt.read_bytes()
    result = json.loads(raw)
    expected = dict(archive_SHA256=PACKET_SHA, input_SHA256=INPUT_SHA, files_read_back=98,
                    gold_included=False, images=96, rc=0, compute_native_executed=False)
    assert all(result[key] == value for key, value in expected.items())
    result['receipt_SHA256'] = pin(raw)
reply(state='STATUS', original_present=os.path.lexists(original), parts=present,
      parts_scope=os.path.lexists(dest), intent=(dest/'assembly-intent.json').is_file(), receipt=result)
"""


def packet_plan(packet):
    chunks = [packet[i:i + BLOCK] for i in range(0, len(packet), BLOCK)]
    expected = [dict(index=i, offset=i * BLOCK, bytes=len(chunk), sha256=digest(chunk))
                for i, chunk in enumerate(chunks)]
    plan = document(dict(archive_SHA256=original.PACKET_SHA, archive_bytes=original.PACKET_BYTES,
                         namespace=NAMESPACE, chunks=expected))
    return chunks, plan


def program(mode, request, plan_sha, publication, index=None):
    values = dict(REQUEST=request, PLAN_PIN=plan_sha, ROOT=str(ROOT), NAMESPACE=NAMESPACE,
                  ORIGINAL_LABEL=original.STAGE_LABEL, LABEL=LABEL, BLOCK=BLOCK, INDEX=index,
                  PACKET_SHA=original.PACKET_SHA, PACKET_BYTES=original.PACKET_BYTES,
                  INPUT_SHA=original.INPUT_SHA, INPUT_BYTES=original.INPUT_BYTES,
                  PUBLICATION=publication)
    template = {"init": INIT, "part": transfer.PART, "assemble": ASSEMBLE + original.upload.REMOTE,
                "status": STATUS}[mode]
    source = transfer.BASE + "\noriginal=Path(ROOT)/ORIGINAL_LABEL\nfinal=Path(ROOT)/LABEL\n" + template
    # Keep a typed terminal reply even if an operation fails before it can write its receipt.
    # The operation-specific source retains its own exception and namespace policy.
    wrapped = "try:\n" + "\n".join("    " + line if line else line for line in source.splitlines()) + r"""
except (OSError, ValueError, AssertionError, KeyError) as error:
    import errno, traceback
    guard = str(error) if type(error) is ValueError and str(error).isupper() else None
    print(json.dumps(dict(request=REQUEST, rc=1, error_type=type(error).__name__, guard=guard,
                          error_errno=errno.errorcode.get(getattr(error,'errno',None)),
                          line=traceback.extract_tb(error.__traceback__)[-1].lineno,
                          detail_SHA256=pin(str(error).encode())),sort_keys=True),flush=True)
"""
    return original.bindings(values, wrapped)


def run_call(ssh, mode, plan_sha, publication, data=b"", index=None):
    request = uuid4().hex
    tag = LOCAL / f"internvl-cp25-val96-chunked-{mode}-{request}"
    result = send(ssh, request=request, program=program(mode, request, plan_sha, publication, index),
                  data=data, send_token=tag.with_name(tag.name + "-send.json"),
                  packet_cap=5 << 20, write_seconds=45, outcome_seconds=60)
    transfer.save(tag.with_suffix(".json"), document(result))
    response = result.get("response") or {}
    print(json.dumps(dict(mode=mode, index=index, source=request, outcome=result["remote_outcome"],
                          response=response), sort_keys=True), flush=True)
    if result["remote_outcome"] != "RESPONSE_OBSERVED" or response.get("rc") != 0:
        raise RuntimeError("Reconcile the exact original operation before continuing")
    return response


def cpu_package(request, publication, upload_pin):
    original.STAGE_LABEL = LABEL
    original.CPU_LABEL = CPU_LABEL
    original.CPU_REQUEST = request
    if CPU_DEPENDENCY not in original.cpu.MEMBERS:
        original.cpu.MEMBERS += (CPU_DEPENDENCY,)
    return original.cpu_package(publication, upload_pin)


def cpu_probe(ssh, receipt, publication):
    request = uuid4().hex
    program, data = cpu_package(request, publication, receipt["receipt_SHA256"])
    result_path = LOCAL / f"internvl-cp25-val96-chunked-cpu-{request}"
    result = send(ssh, request=request, program=program, data=data,
                  send_token=result_path.with_name(result_path.name + "-send.json"), outcome_seconds=224)
    transfer.save(result_path.with_suffix(".json"), document(result))
    response = result.get("response") or {}
    print(json.dumps(dict(mode="cpu", source=request, outcome=result["remote_outcome"],
                          response=response), sort_keys=True), flush=True)
    if (result["remote_outcome"] != "RESPONSE_OBSERVED" or response.get("rc") != 0
            or response.get("CPU_native_rows") != 96 or response.get("GPU_GO") is not False):
        raise RuntimeError("Reconcile the original numbered CPU probe before continuing")


def verify_sources(publication):
    original.verify_publication(publication)
    for path in (Path(__file__), Path(transfer.__file__), original.cpu.SOURCE / CPU_DEPENDENCY):
        path = path.resolve()
        relative = path.relative_to(original.REPO).as_posix()
        published = subprocess.check_output(
            ["git", "-c", f"safe.directory={original.REPO.as_posix()}", "show", f"{publication}:{relative}"],
            cwd=original.REPO)
        if published != path.read_bytes().replace(b"\r\n", b"\n"):
            raise ValueError(f"Published chunk source differs for {relative}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check", "transfer", "status", "cpu"))
    parser.add_argument("--publication", default="0" * 40)
    args = parser.parse_args()
    packet = original.public_packet()
    chunks, plan = packet_plan(packet)
    plan_sha = digest(plan)
    if args.mode == "check":
        if not isinstance(ROOT, PurePosixPath) or not ROOT.is_absolute() or "\\" in ROOT.as_posix():
            raise ValueError("Remote staging directory must retain its POSIX representation")
        for mode in ("init", "part", "assemble", "status"):
            program(mode, "0" * 32, plan_sha, args.publication, 0)
        _, data = cpu_package("0" * 32, args.publication, "0" * 64)
        sources = json.loads(data)["files"]
        helper = b64decode(sources[CPU_DEPENDENCY], validate=True)
        if helper != (original.cpu.SOURCE / CPU_DEPENDENCY).read_text(encoding="utf-8").encode():
            raise ValueError("Exact native CPU dependency is required")
        print(json.dumps(dict(parts=len(chunks), plan_SHA256=plan_sha, archive_SHA256=digest(packet),
                              bytes=len(packet), gold_included=False, network=False,
                              cpu_source_members=len(sources), cpu_helper_SHA256=digest(helper)), sort_keys=True))
        return

    verify_sources(args.publication)
    ssh = transfer.transport()
    check = run_call(ssh, "status", plan_sha, args.publication)
    if args.mode == "status":
        return
    if args.mode == "cpu":
        if check["parts"] != list(range(len(chunks))) or not check["receipt"] or not check["intent"]:
            raise ValueError("The fully acknowledged successor is required")
        cpu_probe(ssh, check["receipt"], args.publication)
        return
    if check["original_present"] or check["parts_scope"] or check["receipt"] or check["intent"]:
        raise ValueError("An existing original or successor stage requires reconciliation")
    run_call(ssh, "init", plan_sha, args.publication, plan)
    with ThreadPoolExecutor(max_workers=2) as pool:
        for start in range(0, len(chunks), 2):
            batch = [pool.submit(run_call, ssh, "part", plan_sha, args.publication, chunk, index)
                     for index, chunk in enumerate(chunks[start:start + 2], start)]
            for future in batch:
                future.result()
    completed = run_call(ssh, "assemble", plan_sha, args.publication)
    checked = run_call(ssh, "status", plan_sha, args.publication)
    if checked["parts"] != list(range(len(chunks))) or checked["receipt"] != completed:
        raise ValueError("Independent readback and staged result differ")


if __name__ == "__main__":
    main()
