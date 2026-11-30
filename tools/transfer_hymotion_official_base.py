"""Stage the fixed Tencent HY-Motion checkpoint without a workstation copy."""

import hashlib
import json
from pathlib import Path
import shlex
import struct
import subprocess
import time
from types import ModuleType
from uuid import uuid4

import stage_internvl_weight_segment as stage
from stream_internvl_public_segment import REMOTE_COMMAND, STAGE_SHA256, save
from transfer_zimage_runtime_segment import source_range


REPO = Path(__file__).resolve().parents[1]
REVISION = 'dd989ddfe3196e9aa81b11cbff904d03d7b93953'
ROOT = '/public/home/aclsylqidf/hygon-inference-refactor-20261014/candidates/training-hymotion-official-base-v1'
SPEC = dict(
    file_id=1,
    filename='latest.ckpt',
    bytes=4171703514,
    SHA256='4fa91c6085f30c49bccda150b28d6c8d0887dc07e6d5d4ec0055482732635f10',
    segment_bytes=32 << 20,
    publisher_URL=f'https://huggingface.co/tencent/HY-Motion-1.0/resolve/{REVISION}/HY-Motion-1.0/latest.ckpt',
)
CONFIG = 'code/bw1000/training-hymotion-A100-transformer-meta-CPU-v1/model-config.yml'
CONFIG_SHA = 'ed90095c0d6a8032520ebdd14a2294adb43a19916dd84d4751e36dcecb5c6427'
TRANSPORT_SHA = '530f4d14b026abf79ed82887ad95490242ac436c7f8e05ed6f32908553e106bd'


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def target_program(request, operation, allowance, offset, checksum, config):
    source = Path(stage.__file__).read_bytes()
    stage.need(digest(source) == STAGE_SHA256, 'frozen durable stage source differs')
    args = repr((ROOT, SPEC, request, operation, allowance, offset, checksum, CONFIG_SHA, config))
    receiver = f'''
base, spec, request, operation, allowance, offset, checksum, config_sha, config = {args}
signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError("receiver deadline")))
signal.setitimer(signal.ITIMER_REAL, allowance)
base = Path(base)
root = base / "HY-Motion-1.0"
if operation == "inspect" and not os.path.lexists(root):
    result = dict(confirmed_bytes=0, segment_count=0, whole_file_qualified_at_seal=False, state="ABSENT")
elif operation == "initialize":
    base.mkdir(mode=0o700, exist_ok=True)
    initialize(root, spec)
    result = inspect(root, spec)
elif operation == "append":
    result = append(root, spec, offset, checksum, sys.stdin.buffer)
else:
    result = inspect(root, spec)
    if operation == "publish":
        need(len(config) == 956 and sha256(config).hexdigest() == config_sha, "unexpected original config")
        if not result["whole_file_qualified_at_seal"]:
            seal(root, spec)
        config_path = root / "config.yml"
        with locked(root):
            if not os.path.lexists(config_path):
                with NamedTemporaryFile(dir=root, prefix="config-", delete=False) as f:
                    temporary = Path(f.name)
                    try:
                        f.write(config)
                        f.flush()
                        os.fsync(f.fileno())
                        f.close()
                        os.link(temporary, config_path)
                        sync_dir(root)
                    finally:
                        temporary.unlink(missing_ok=True)
            need(not config_path.is_symlink() and config_path.is_file() and config_path.read_bytes() == config,
                 "installed config differs")
        result = dict(inspect(root, spec), checkpoint_sha256=spec["SHA256"], config_sha256=config_sha)
signal.setitimer(signal.ITIMER_REAL, 0)
print(json.dumps(dict(result, request=request, operation=operation), allow_nan=False))
'''
    program = b'__name__="hymotion_transfer_receiver"\n__file__="/tmp/hymotion_transfer_receiver.py"\n'
    program += source + receiver.encode()
    stage.need(len(program) <= 32768, 'receiver exceeds frozen transport envelope')
    return struct.pack('<Q', len(program)) + program


def transport():
    path = REPO / 'local-only/run-minicpm-sdpa-target-asset-preflight-original.py'
    source = path.read_bytes()
    stage.need(digest(source) == TRANSPORT_SHA, 'existing authorized SSH binding differs')
    module = ModuleType('pinned_scnet_transport')
    module.__file__ = str(path)
    exec(compile(source, str(path), 'exec'), vars(module))
    return [*module.ssh(REPO.parent), shlex.join(REMOTE_COMMAND)]


def relay(expected_offset, windows, publication, budget, exchange, log_root):
    deadline = time.monotonic() + budget
    request = uuid4().hex
    directory = log_root / request
    directory.mkdir()

    def target(operation, *, offset=None, data=b'', config=b''):
        remaining = min(180, deadline - time.monotonic())
        stage.need(remaining > 0, 'relay budget expired')
        checksum = digest(data) if operation == 'append' else None
        attempt = f'{operation}-{offset}' if operation == 'append' else operation
        prefix = target_program(request, operation, remaining, offset, checksum, config)
        if operation != 'inspect':
            save(directory / f'{attempt}-intent.json', dict(request=request, publication=publication,
                 operation=operation, offset=offset, bytes=len(data), sha256=checksum))
        try:
            response = exchange(prefix + data, remaining)
        except (OSError, subprocess.SubprocessError) as error:
            save(directory / f'{attempt}-transport.json', dict(phase=operation, offset=offset,
                 error_type=type(error).__name__, remote_outcome='UNKNOWN'))
            raise RuntimeError(f'{request} {operation} unresolved; inspect the existing ledger') from None
        if response.returncode != 0 or not 0 < len(response.stdout) <= 8192:
            # SSH verbose output includes the full command and local key path.
            last_error = next((line for line in reversed(response.stderr.splitlines())
                               if line.count(b': ') and not line.startswith((b'debug', b'OpenSSH_'))), b'')
            save(directory / f'{attempt}-transport.json', dict(phase=operation, offset=offset,
                 transport_rc=response.returncode, stdout_bytes=len(response.stdout),
                 stdout_sha256=digest(response.stdout), stderr_sha256=digest(response.stderr),
                 target_deadline=b'TimeoutError: receiver deadline' in last_error,
                 receiver_short_or_invalid_range=b'short, overlong or different segment' in last_error,
                 remote_outcome='UNKNOWN'))
            raise RuntimeError(f'{request} {operation} unresolved; inspect the existing ledger')
        receipt = json.loads(response.stdout)
        stage.need((receipt['request'], receipt['operation']) == (request, operation), 'wrong target receipt')
        save(directory / f'{attempt}-receipt.json', receipt)
        return receipt

    current = target('inspect')
    if expected_offset is None:
        return current
    stage.need(current['confirmed_bytes'] == expected_offset, 'confirmed prefix differs from requested offset')
    config = (REPO / CONFIG).read_bytes()
    stage.need(len(config) == 956 and digest(config) == CONFIG_SHA, 'pinned model config differs')
    if expected_offset == SPEC['bytes']:
        result = target('publish', config=config)
        stage.need(result['whole_file_qualified_at_seal'] and result['checkpoint_sha256'] == SPEC['SHA256']
                   and result['config_sha256'] == CONFIG_SHA, 'target publication receipt differs')
        return result
    offset = expected_offset
    for _ in range(windows):
        data = source_range(SPEC, offset, deadline)
        if current.get('state') == 'ABSENT':
            current = target('initialize')
            stage.need(current['confirmed_bytes'] == 0, 'target namespace was not empty')
        current = target('append', offset=offset, data=data)
        stage.need((current['offset'], current['raw_bytes'], current['segment_SHA256'],
                    current['confirmed_bytes'], current['whole_file_qualified']) ==
                   (offset, len(data), digest(data), offset + len(data), False), 'durable target receipt differs')
        offset = current['confirmed_bytes']
        if offset == SPEC['bytes']:
            break
    return current


def main():
    import argparse
    import re
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--expected-offset', type=int)
    parser.add_argument('--windows', type=int, default=1, choices=range(1, 9))
    parser.add_argument('--publication', required=True)
    parser.add_argument('--budget', type=int, default=120)
    args = parser.parse_args()
    stage.need(re.fullmatch('[0-9a-f]{40}', args.publication) and 30 <= args.budget <= 420,
               'expected the immutable source publication and a finite budget')
    if args.expected_offset is not None and args.expected_offset != SPEC['bytes']:
        stage.segment_length(SPEC, args.expected_offset)
    command = transport()
    def exchange(body, remaining):
        return subprocess.run(command, input=body, capture_output=True, timeout=remaining)
    result = relay(args.expected_offset, args.windows, args.publication, args.budget, exchange, REPO / 'local-only')
    print(json.dumps(result, sort_keys=True))


if __name__ == '__main__':
    main()
