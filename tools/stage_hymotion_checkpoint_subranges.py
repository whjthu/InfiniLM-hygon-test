"""Commit a verified checkpoint range using independently acknowledged 4 MiB parts."""

import argparse
import json
from pathlib import Path
import re
import time
from uuid import uuid4

import run_hygon_bound_payload as bound
import stage_sdxl_official_text_encoder as route
import transfer_hymotion_official_base as whole


PART_BYTES = 4 << 20
RECEIVER = r'''
from io import BytesIO
from hashlib import sha256
import json, os, sys
from pathlib import Path

phase = "setup"
try:
    root = Path(ROOT) / "HY-Motion-1.0"
    staging = root / (".range-" + str(OFFSET))
    count = stage.segment_length(SPEC, OFFSET)
    amount = (count + PART_BYTES - 1) // PART_BYTES

    def pin(raw):
        return sha256(raw).hexdigest()

    def read_part(index, expected):
        path = staging / f"part-{index:02d}"
        n = min(PART_BYTES, count - index * PART_BYTES)
        stage.need(path.is_file() and not path.is_symlink() and path.stat().st_size == n,
                   "missing or invalid part")
        data = path.read_bytes()
        stage.need(pin(data) == expected, "stored part SHA differs")
        return data

    def rebind_shared_mount(state):
        # st_dev is assigned by the login host. Retain the inode and prove
        # the complete ledger prefix before updating this checkpoint's host ID.
        with stage.payload_open(root, os.O_RDONLY) as file:
            before = os.fstat(file.fileno())
            if [before.st_dev, before.st_ino] == state["file"]:
                return False
            stage.need(before.st_ino == state["file"][1] and before.st_uid == os.getuid()
                       and before.st_size == state["confirmed_bytes"] and not state["sealed"],
                       "cross-mount inode, owner or size differs")
            for segment in state["segments"]:
                block = file.read(segment["bytes"])
                stage.need(len(block) == segment["bytes"] and pin(block) == segment["SHA256"],
                           "cross-mount committed prefix SHA differs")
            def identity(info):
                return (info.st_dev, info.st_ino, info.st_uid, info.st_size, info.st_mode,
                        info.st_ctime_ns, info.st_mtime_ns)
            stage.need(identity(before) == identity(os.fstat(file.fileno()))
                       == identity((root / "payload.partial").lstat()), "cross-mount file changed during verification")
        state["file"] = [before.st_dev, before.st_ino]
        stage.checkpoint(root, state)
        return True

    if OP == "assemble":
        phase = "inspect_ledger"
        with stage.locked(root):
            state = stage.load(root, SPEC)
            stage.need(state["confirmed_bytes"] == OFFSET and not state["sealed"], "target range moved")
            stage.need(staging.resolve(strict=True) == staging and len(PINS) == amount, "part staging differs")
            phase = "read_parts"
            data = b"".join(read_part(i, checksum) for i, checksum in enumerate(PINS))
            stage.need(len(data) == count and pin(data) == WHOLE_PIN, "joined range SHA differs")
            phase = "rebind_verified_shared_mount"
            # Windows local fixture runs on a single device. The production
            # receiver only uses the mount reconciliation on the target POSIX host.
            rebound = os.name == "posix" and rebind_shared_mount(state)
        phase = "commit_range"
        result = stage.append(root, SPEC, OFFSET, WHOLE_PIN, BytesIO(data))
        response = dict(state="COMMITTED", shared_mount_rebound=rebound, **result)
        try:
            with stage.locked(root):
                for i, checksum in enumerate(PINS):
                    read_part(i, checksum)
                    (staging / f"part-{i:02d}").unlink()
                stage.sync_dir(staging)
        except (OSError, ValueError) as cleanup_error:
            response["cleanup_error_type"] = type(cleanup_error).__name__
    else:
        with stage.locked(root):
            state = stage.load(root, SPEC)
            stage.need(state["confirmed_bytes"] == OFFSET and not state["sealed"], "target range moved")
            present = []
            if os.path.lexists(staging):
                stage.need(staging.is_dir() and staging.resolve(strict=True) == staging, "part staging linked")
                for i, expected in enumerate(PINS):
                    if os.path.lexists(staging / f"part-{i:02d}"):
                        read_part(i, expected)
                        present.append(i)
            if OP == "part":
                stage.need(len(PINS) == amount and INDEX not in present and 0 <= INDEX < amount,
                           "part is already committed or index is wrong")
                n = min(PART_BYTES, count - INDEX * PART_BYTES)
                raw = sys.stdin.buffer.read(n + 1)
                stage.need(len(raw) == n and pin(raw) == PINS[INDEX], "wrong part bytes")
                staging.mkdir(mode=0o700, exist_ok=True)
                with stage.NamedTemporaryFile(dir=staging, prefix="receiving-", delete=False) as stream:
                    tmp = Path(stream.name)
                    try:
                        stream.write(raw)
                        stream.flush()
                        os.fsync(stream.fileno())
                        stream.close()
                        os.link(tmp, staging / f"part-{INDEX:02d}")
                        stage.sync_dir(staging)
                    finally:
                        tmp.unlink(missing_ok=True)
                response = dict(state="PART", index=INDEX, bytes=n, sha256=PINS[INDEX])
            else:
                response = dict(state="INSPECTED", present_parts=present)
except Exception as error:
    known = {
        "target range moved", "part staging differs", "missing or invalid part", "stored part SHA differs",
        "short, overlong or different segment", "last committed segment changed", "bounded stage checkpoint exceeded",
        "staging payload identity changed or committed bytes were lost", "original segment SHA required",
        "cross-mount inode, owner or size differs", "cross-mount committed prefix SHA differs",
        "cross-mount file changed during verification", "joined range SHA differs",
        "Invalid file descriptor", "I/O operation on closed file.",
    }
    response = dict(state="REFUSED", phase=phase, error_type=type(error).__name__,
                    known_reason=str(error) if str(error) in known else None)
print(json.dumps(dict(response, request=REQUEST, offset=OFFSET), sort_keys=True), flush=True)
'''


def run(offset, max_parts, publication):
    deadline = time.monotonic() + 650
    source = Path(whole.stage.__file__).read_bytes()
    whole.stage.need(whole.digest(source) == whole.STAGE_SHA256, 'existing receiver bytes differ')
    data = whole.source_range(whole.SPEC, offset, deadline)
    parts = [data[i:i + PART_BYTES] for i in range(0, len(data), PART_BYTES)]
    pins = [whole.digest(part) for part in parts]
    whole_pin = whole.digest(data)
    ssh = route.transport()
    run_path = whole.REPO / 'local-only' / f'hymotion-subranges-{uuid4().hex}'
    run_path.mkdir()

    def target_once(operation, index, payload):
        remaining = deadline - time.monotonic()
        whole.stage.need(remaining > 30, 'range relay budget expired')
        request = uuid4().hex
        context = dict(ROOT=whole.ROOT, SPEC=whole.SPEC, REQUEST=request, OFFSET=offset,
                       OP=operation, INDEX=index, WHOLE_PIN=whole_pin, PINS=pins, PART_BYTES=PART_BYTES)
        program = 'import types\nstage=types.ModuleType("frozen_stage")\n'
        program += f'stage.__file__="/tmp/hymotion_stage.py"\nexec(compile({source!r},stage.__file__,"exec"),vars(stage))\n'
        program += '\n'.join(f'{name}={value!r}' for name, value in context.items()) + '\n' + RECEIVER
        intent = dict(request=request, publication=publication, operation=operation, offset=offset,
                      index=index, range_sha256=whole_pin)
        whole.save(run_path / f'{request}-intent.json', intent)
        result = bound.send(ssh, request=request, program=program, data=payload, packet_cap=10 << 20,
                            send_token=run_path / f'{request}-send.json', authority_seconds=22,
                            write_seconds=min(110, remaining - 25), outcome_seconds=22)
        whole.save(run_path / f'{request}-result.json', result)
        return result

    def target(operation, index=None, payload=b''):
        for _ in range(3):
            result = target_once(operation, index, payload)
            if result['remote_outcome'] != 'PAYLOAD_NOT_SENT' or result['payload_send_attempted'] is not False:
                break
        request = result['request']
        if result['remote_outcome'] != 'RESPONSE_OBSERVED':
            raise RuntimeError(f'{operation} {request} {result["remote_outcome"]}; inspect before continuing')
        response = result['response']
        print(json.dumps(response, sort_keys=True), flush=True)
        whole.stage.need(response['offset'] == offset and response['state'] != 'REFUSED',
                         f'{operation} {request} did not pass on target')
        return response

    before = target('inspect')
    whole.stage.need(before['state'] == 'INSPECTED', 'target did not confirm part scope')
    missing = sorted(set(range(len(parts))) - set(before['present_parts']))
    for index in missing[:max_parts]:
        received = target('part', index=index, payload=parts[index])
        whole.stage.need((received['state'], received['index'], received['sha256']) ==
                         ('PART', index, pins[index]), 'part receipt differs')
    if len(missing) <= max_parts:
        result = target('assemble')
        whole.stage.need(result['state'] == 'COMMITTED' and result['segment_SHA256'] == whole_pin
                         and result['confirmed_bytes'] == offset + len(data), 'range commit receipt differs')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--offset', required=True, type=int)
    parser.add_argument('--max-parts', type=int, choices=range(1, 9), default=2)
    parser.add_argument('--publication', required=True)
    args = parser.parse_args()
    if not re.fullmatch('[0-9a-f]{40}', args.publication):
        parser.error('expected the exact source publication')
    run(args.offset, args.max_parts, args.publication)
