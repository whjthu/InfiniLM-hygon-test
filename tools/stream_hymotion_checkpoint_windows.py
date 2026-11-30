"""Append sequential publisher ranges over one authenticated, finite SSH session."""

import argparse
import ast
from hashlib import sha256
import json
from pathlib import Path
import re
import shlex
import struct
import subprocess
from threading import Timer
import time
from uuid import uuid4

import stage_hymotion_checkpoint_subranges as parts
from stage_sdxl_official_text_encoder import transport
import transfer_hymotion_official_base as base


RECEIVER = r'''
from hashlib import sha256
from io import BytesIO
import json, os, signal, sys
from pathlib import Path

def pin(data):
    return sha256(data).hexdigest()

def reply(**values):
    print(json.dumps(dict(request=REQUEST, **values), sort_keys=True), flush=True)

def expired(*_):
    raise TimeoutError("checkpoint stream deadline")

signal.signal(signal.SIGALRM, expired)
signal.setitimer(signal.ITIMER_REAL, BUDGET)
root = Path(ROOT) / "HY-Motion-1.0"
stage.need(os.getuid() == 154459 and root.resolve(strict=True) == root, "target authority differs")
with stage.locked(root):
    state = stage.load(root, SPEC)
    stage.need(not state["sealed"] and state["confirmed_bytes"] == OFFSET, "target ledger moved")
    rebound = rebind_shared_mount(state)
    with stage.payload_open(root, os.O_RDONLY) as current:
        stage.need(stage.check_file(current, state) == OFFSET, "target physical prefix differs")

reply(event="READY", offset=OFFSET, windows=WINDOWS, shared_mount_rebound=rebound)
offset = OFFSET
for _ in range(WINDOWS):
    part_scope = root / (".range-" + str(offset))
    stage.need(not os.path.lexists(part_scope) or
               (part_scope.resolve(strict=True) == part_scope and not any(part_scope.iterdir())),
               "separately staged parts exist at this offset")
    line = sys.stdin.buffer.readline(513)
    stage.need(0 < len(line) <= 512 and line.endswith(b"\n"), "short or oversized range envelope")
    frame = json.loads(line)
    count = stage.segment_length(SPEC, offset)
    stage.need(set(frame) == {"offset", "bytes", "sha256"} and frame["offset"] == offset
               and frame["bytes"] == count and isinstance(frame["sha256"], str),
               "range envelope differs from the durable prefix")
    payload = sys.stdin.buffer.read(count)
    result = stage.append(root, SPEC, offset, frame["sha256"], BytesIO(payload))
    offset = result["confirmed_bytes"]
    reply(event="COMMITTED", **result)
    if offset == SPEC["bytes"]:
        break
signal.setitimer(signal.ITIMER_REAL, 0)
reply(event="FINISHED", offset=offset)
'''


def packet(request, offset, windows, budget):
    source = Path(base.stage.__file__).read_bytes()
    base.stage.need(sha256(source).hexdigest() == base.STAGE_SHA256, 'durable ledger source differs')
    tree = ast.parse(parts.RECEIVER)
    helper, = [node for node in ast.walk(tree)
               if isinstance(node, ast.FunctionDef) and node.name == 'rebind_shared_mount']
    code = ast.get_source_segment(parts.RECEIVER, helper)
    bindings = dict(REQUEST=request, OFFSET=offset, WINDOWS=windows, BUDGET=budget,
                    ROOT=base.ROOT, SPEC=base.SPEC)
    program = 'import types\nstage=types.ModuleType("hymotion_stage")\n'
    program += f'stage.__file__="/tmp/hymotion_stage.py"\nexec(compile({source!r},stage.__file__,"exec"),vars(stage))\n'
    program += '\n'.join(f'{k}={v!r}' for k, v in bindings.items()) + '\n' + code + '\n' + RECEIVER
    raw = program.encode()
    base.stage.need(len(raw) <= 32768, 'receiver program exceeds the existing bootstrap envelope')
    return struct.pack('<Q', len(raw)) + raw


def start(offset, windows, budget, publication):
    base.stage.segment_length(base.SPEC, offset)
    request = uuid4().hex
    journal = base.REPO / 'local-only' / f'hymotion-binary-stream-{request}'
    journal.mkdir()
    base.save(journal / 'intent.json', dict(request=request, publication=publication, offset=offset,
              windows=windows, budget_seconds=budget))
    envelope = packet(request, offset, windows, budget)
    command = [*transport(), shlex.join(base.REMOTE_COMMAND)]
    deadline = time.monotonic() + budget
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as ssh:
        def kill_owned_ssh():
            if ssh.poll() is None:
                ssh.kill()

        def write(body):
            base.stage.need(ssh.stdin.write(body) == len(body), 'short local pipe write')
            ssh.stdin.flush()

        def read(event):
            data = ssh.stdout.readline(8193)
            base.stage.need(0 < len(data) <= 8192, f'{request} missing {event} reply; reconcile the ledger')
            row = json.loads(data)
            base.stage.need(row.get('request') == request and row.get('event') == event,
                            f'{request} wrong {event} reply; reconcile the ledger')
            return row

        timer = Timer(budget, kill_owned_ssh)
        timer.daemon = True
        timer.start()
        try:
            write(envelope)
            ready = read('READY')
            base.stage.need((ready['offset'], ready['windows']) == (offset, windows), 'admitted scope differs')
            base.save(journal / 'ready.json', ready)
            print(json.dumps(ready, sort_keys=True), flush=True)
            for _ in range(windows):
                chunk = base.source_range(base.SPEC, offset, deadline)
                header = dict(offset=offset, bytes=len(chunk), sha256=sha256(chunk).hexdigest())
                base.save(journal / f'{offset}-send-intent.json', header)
                write((json.dumps(header) + '\n').encode())
                write(chunk)
                receipt = read('COMMITTED')
                base.stage.need((receipt['offset'], receipt['raw_bytes'], receipt['segment_SHA256'],
                                 receipt['confirmed_bytes']) ==
                                (offset, len(chunk), header['sha256'], offset + len(chunk)), 'commit receipt differs')
                base.save(journal / f'{offset}-commit.json', receipt)
                print(json.dumps(receipt, sort_keys=True), flush=True)
                offset = receipt['confirmed_bytes']
                if offset == base.SPEC['bytes']:
                    break
            done = read('FINISHED')
            base.stage.need(done['offset'] == offset, 'terminal ledger offset differs')
            ssh.stdin.close()
            base.stage.need(ssh.wait(timeout=5) == 0, 'SSH exit differs after final receipt')
            base.save(journal / 'finished.json', done)
        except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
            base.save(journal / 'unresolved.json', dict(request=request, last_acknowledged_offset=offset,
                      error_type=type(error).__name__, outcome='RECONCILE_ORIGINAL_LEDGER'))
            kill_owned_ssh()
            raise RuntimeError(f'{request} stopped at acknowledged offset {offset}; reconcile before continuing') from None
        finally:
            timer.cancel()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--offset', required=True, type=int)
    parser.add_argument('--publication', required=True)
    parser.add_argument('--windows', type=int, choices=range(1, 9), default=2)
    parser.add_argument('--budget', type=int, default=360)
    args = parser.parse_args()
    if not re.fullmatch('[0-9a-f]{40}', args.publication) or not 90 <= args.budget <= 900:
        parser.error('expected an exact publication and a bounded session budget')
    start(args.offset, args.windows, args.budget, args.publication)
