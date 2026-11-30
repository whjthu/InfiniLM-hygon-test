"""Retry a frozen standby transport only when SSH failed before authentication."""

import argparse
from hashlib import sha256
import os
from pathlib import Path
import re
import subprocess
import time

from tuning_queue import user_held_nodes


REPO = Path(__file__).resolve().parents[1]
FROZEN = REPO.parent / 'run-dcu-standby-cycle-20261123.ps1'
FROZEN_SHA256 = '04f2bef937f98b35a29c0bfce7c199e56e049e001a0a5b92ecbf12878a358c73'


def key_exchange_closed(process):
    stderr = (process.stderr or b'').lower()
    return (process.returncode == 255
            and b'kex_exchange_identification: connection closed by remote host' in stderr
            and b'authenticated to ' not in stderr and b'sending command:' not in stderr)


def ssh_before_authority(argv, *, input, capture_output, timeout, cutoff=None, execute=subprocess.run):
    deadline = time.monotonic() + timeout
    freshest = deadline if cutoff is None else min(deadline, cutoff)
    prior = None
    for _ in range(3):
        if time.monotonic() >= freshest:
            if prior is not None:
                return prior
            raise TimeoutError('standby credential attempt would exceed the device-admission window')
        prior = execute(argv, input=input, capture_output=capture_output,
                        timeout=max(0.01, freshest - time.monotonic()))
        if not key_exchange_closed(prior):
            return prior
    return prior


def frozen_program():
    raw = FROZEN.read_bytes()
    if sha256(raw).hexdigest() != FROZEN_SHA256:
        raise ValueError('frozen standby entrypoint differs')
    source = raw.decode('utf-8-sig').replace('\r\n', '\n').split("\n@'\n", 1)[1].split("\n'@ | & ", 1)[0]
    before = 'a=subprocess.run(inner+[shlex.join(probe_command)],'
    dispatch = 'q=subprocess.run(inner+[command],input=transport_body,capture_output=True,timeout=120)'
    for anchor in (before, dispatch):
        if source.count(anchor) != 1:
            raise ValueError('frozen SSH callsites differ')
    source = source.replace(before, 'a=ssh_before_authority(inner+[shlex.join(probe_command)],')
    source = source.replace(dispatch, 'q=ssh_before_authority(inner+[command],input=transport_body,capture_output=True,timeout=120,cutoff=cutoff)')
    return compile(source, '<frozen standby with pre-authentication retry>', 'exec')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('nodes', nargs='+')
    args = parser.parse_args()
    nodes = set(args.nodes)
    if (len(args.nodes) != len(nodes) or not 1 <= len(nodes) <= 8 or nodes & user_held_nodes()
            or not all(re.fullmatch(r'f[0-9]{2}r[0-9]+n[0-9]{2}', node) for node in nodes)):
        parser.error('expected 1 to 8 unique project nodes outside both reservations')
    program = frozen_program()
    os.environ['HYGON_STANDBY_VIA_COMPUTE'] = '1'
    os.environ['HYGON_STANDBY_ONLY_NODES'] = ' '.join(args.nodes)
    os.chdir(REPO.parent)
    exec(program, dict(__name__='__main__', ssh_before_authority=ssh_before_authority))


if __name__ == '__main__':
    main()
