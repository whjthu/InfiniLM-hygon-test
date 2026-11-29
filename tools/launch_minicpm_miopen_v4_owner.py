"""Single dispatch of a verified MiniCPM MIOpen v4 owner through the bound login."""

from base64 import b64decode
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import time


ROOT = Path('/public/home/aclsylqidf/hygon-inference-refactor-20261014')
HOST_PYTHON = '/usr/local/python3.12/bin/python3'
PARENT = '1103606'
NODE = 'f13r1n19'
UID = 154459
SCHEMA = 'training80.minicpm-miopen-v4-owner.v1'


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def document(value):
    return (json.dumps(value, sort_keys=True, allow_nan=False) + '\n').encode()


def digest(data):
    return sha256(data).hexdigest()


def put(path, value):
    data = document(value)
    with path.open('xb') as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    return digest(data)


def exact(path, expected, cap=256 << 10):
    before = path.lstat()
    check(path.resolve(strict=True) == path and stat.S_ISREG(before.st_mode)
          and before.st_uid == os.getuid() and 0 < before.st_size <= cap, 'unowned or invalid input')
    with path.open('rb') as stream:
        data = stream.read(cap + 1)
    check(len(data) == before.st_size and digest(data) == expected, 'input digest differs')
    return data


def hex_string(value, size):
    return isinstance(value, str) and re.fullmatch(rf'[0-9a-f]{{{size}}}', value) is not None


def authenticate(data, transport, claim_sha, claim_commit):
    check(hex_string(claim_commit, 40) and hex_string(transport, 32), 'missing publication binding')
    packet = json.loads(data)
    check(set(packet) == {'claim', 'ordinary_roster', 'parent_layout'}, 'unexpected packet member')
    members = {name: b64decode(raw, validate=True) for name, raw in packet.items()}
    check(digest(members['claim']) == claim_sha, 'published claim differs')
    claim = json.loads(members['claim'])
    check((claim['schema'], claim['transport_request'], claim['parent'], claim['node'])
          == (SCHEMA, transport, PARENT, NODE), 'claim scope differs')
    check(claim['root_GO'] is claim['GPU_GO'] is claim['training_GO'] is True
          and claim['physical_cards'] == 8 and claim['planned_optimizer_updates'] == 2,
          'training authority differs')
    check(hex_string(claim['scope'], 32) and claim['scope'] != transport and type(claim['port']) is int
          and 1024 < claim['port'] < 65536, 'invalid frozen scope or port')
    for name in ('scope_SHA256', 'terminal_SHA256', 'ready_SHA256', 'stage_SHA256', 'owner_SHA256',
                 'source_manifest_SHA256', 'ordinary_roster_SHA256', 'parent_layout_SHA256'):
        check(hex_string(claim[name], 64), 'invalid claim digest')
    check(hex_string(claim['source_publication'], 40), 'invalid source publication')
    roster = json.loads(members['ordinary_roster'])
    layout = json.loads(members['parent_layout'])
    check(digest(members['ordinary_roster']) == claim['ordinary_roster_SHA256']
          and digest(members['parent_layout']) == claim['parent_layout_SHA256'], 'allocation evidence differs')
    entries = [(p['predecessor']['parent'], p['predecessor']['node']) for p in roster['policies']]
    check(len(entries) == len(set(entries)) == 53 and all(node != NODE for _, node in entries)
          and roster['active_signaling'] is False
          and all(not p['allow_live_controls'] for p in roster['policies']), 'ordinary roster includes target')
    members = [n for group in layout['groups'].values() for n in group['allocations'][PARENT]]
    check(len(members) == len(set(members)) == 40 and NODE in layout['groups']['T05']['allocations'][PARENT],
          'target is outside the original training inventory')
    return claim, set(members)


def verify_stage(claim):
    scope = claim['scope']
    ticket = ROOT / 'incoming' / ('minicpm-off-order2-miopen-host-stage-' + scope)
    stage = ROOT / 'results' / ('training-minicpm-off-order2-miopen-' + scope[:12])
    terminal = json.loads(exact(ticket / 'terminal.json', claim['terminal_SHA256']))
    ready = json.loads(exact(stage / 'asset-stage-complete.json', claim['ready_SHA256']))
    record = json.loads(exact(stage / 'asset-stage-record.json', claim['stage_SHA256']))
    scoped = json.loads(exact(stage / 'off-scope.json', claim['scope_SHA256']))
    exact(stage / 'owner.py', claim['owner_SHA256'])
    check(set(ready['target']) == {'worker.py', 'snapshot.py', 'owned_processes.py'}, 'wrong target worker set')
    for name, pin in ready['target'].items():
        exact(stage / 'target-worker' / name, pin['SHA256'])
    check(terminal['state'] == 'HOST_STAGE_COMPLETE' and terminal['scope'] == ready['request'] == record['request']
          == scoped['request'] == scope and terminal['stage_rc'] == 0 and not terminal['gpu_launch_attempted']
          and terminal['stage_result']['asset_stage_complete_SHA256'] == claim['ready_SHA256']
          and ready['stage']['SHA256'] == claim['stage_SHA256'] and ready['owner']['SHA256'] == claim['owner_SHA256']
          and ready['scope_SHA256'] == claim['scope_SHA256']
          and (record['node'], record['parent'], record['port']) == (NODE, PARENT, claim['port'])
          and (record['actual_GPU_steps'], record['actual_optimizer_updates']) == (0, 0)
          and scoped['source_manifest_SHA256'] == claim['source_manifest_SHA256'], 'stage identity differs')
    for name in ('training-intent.json', 'training-outcome.json', 'before.json', 'after.json', 'worker-config.json',
                 'worker-assigned.json', 'worker-outcome.json', 'native-cache-route.json'):
        check(not os.path.lexists(stage / name), 'prior owner evidence exists')
    return stage, ticket


def fields(line):
    return dict(part.split('=', 1) for part in line.split() if '=' in part)


def check_allocation(expected):
    deadline = time.monotonic() + 25
    env = {**os.environ, 'TZ': 'UTC', 'LC_ALL': 'C'}
    def query(*args):
        left = deadline - time.monotonic()
        check(left > 0, 'allocation check expired')
        raw = subprocess.check_output(args, env=env, timeout=min(7, left))
        check(0 < len(raw) <= 1048576, 'unbounded or empty scheduler output')
        return raw.decode().splitlines()

    def members(expression):
        if re.fullmatch(r'f\d{2}r\d+n\d{2}', expression):
            return {expression}
        return set(query('scontrol', 'show', 'hostnames', expression))

    (row,) = query('scontrol', 'show', 'job', PARENT, '-o')
    job = fields(row)
    (queue,) = query('squeue', '-h', '-j', PARENT, '-o', '%i|%T|%N')
    jobid, state, nodes = queue.split('|')
    check(job['JobId'] == jobid == PARENT and job['JobState'] == state == 'RUNNING'
          and job['UserId'].endswith(f'({UID})') and job['NumNodes'] == '40'
          and 'gres/dcu=320' in job['AllocTRES'].split(',')
          and members(job['NodeList']) == members(nodes) == expected, 'parent membership differs')
    for line in query('scontrol', 'show', 'step', PARENT, '-o'):
        step = fields(line)
        if re.fullmatch(PARENT + r'\.\d+', step['StepId']):
            check(NODE not in members(step['NodeList']), 'target already has a numbered step')
    for line in query('squeue', '--steps', '-h', '-j', PARENT, '-o', '%i|%N'):
        step, nodes = line.split('|')
        if step not in (PARENT + '.batch', PARENT + '.extern'):
            check(NODE not in members(nodes), 'target already has a queued step')


def launch(payload, transport, claim_sha, commit):
    check(os.getuid() == UID, 'wrong project identity')
    claim, expected = authenticate(payload, transport, claim_sha, commit)
    stage, ticket = verify_stage(claim)
    check_allocation(expected)
    once = ticket / 'gpu-owner-once'
    once.mkdir(mode=0o700)
    state = {'request': transport, 'scope': claim['scope'], 'publication': commit,
             'claim_SHA256': claim_sha, 'state': 'OWNER_NOT_SPAWNED'}
    put(once / 'intent.json', state)
    try:
        observed = time.time()
        authority = {'request': claim['scope'], 'parent': PARENT, 'node': NODE, 'port': claim['port'],
                     'publication': claim['source_publication'], 'asset_stage_complete_SHA256': claim['ready_SHA256'],
                     'source_manifest_SHA256': claim['source_manifest_SHA256'], 'scope_SHA256': claim['scope_SHA256'],
                     'root_GO': True, 'GPU_GO': True, 'training_GO': True, 'ordinary_excluded': True,
                     'no_prior_numbered_holder': True, 'observed_epoch': observed, 'expires_epoch': observed + 65}
        authority_path = once / 'owner-authority.json'
        authority_sha = put(authority_path, authority)
        command = [HOST_PYTHON, '-B', str(stage / 'owner.py'), '--stage-sha', claim['ready_SHA256'],
                   '--source-sha', claim['source_manifest_SHA256'], '--publication', claim['source_publication'],
                   '--authority', str(authority_path), '--authority-sha', authority_sha]
        env = {**os.environ, 'TZ': 'UTC', 'LC_ALL': 'C', 'PYTHONNOUSERSITE': '1', 'PYTHONDONTWRITEBYTECODE': '1'}
        env.pop('PYTHONPATH', None)
        with (once / 'stdout.log').open('xb') as out, (once / 'stderr.log').open('xb') as err:
            state['state'] = 'OWNER_SPAWN_ATTEMPTED'
            put(once / 'attempt.json', state)
            process = subprocess.Popen(command, cwd=stage, stdin=subprocess.DEVNULL,
                                       stdout=out, stderr=err, env=env, start_new_session=True)
            state.update(state='OWNER_PID_SAVED', owner_pid=process.pid)
            try:
                proc = (Path('/proc') / str(process.pid) / 'stat').read_text().rsplit(')', 1)[1].split()
                state['owner_startticks'] = int(proc[19])
                state['owner_boot_SHA256'] = digest(Path('/proc/sys/kernel/random/boot_id').read_bytes())
            except (FileNotFoundError, ProcessLookupError):
                state['owner_startticks'] = None
            state['immediate_owner_rc'] = process.poll()
    except (OSError, ValueError, IndexError, subprocess.SubprocessError) as exc:
        state.update(error_type=type(exc).__name__, error_SHA256=digest(str(exc).encode()))
    state['receipt_SHA256'] = put(once / 'launch-receipt.json', state)
    return state


if __name__ == '__main__':
    payload = sys.stdin.buffer.read(220001)
    check(0 < len(payload) <= 220000, 'unbounded launch packet')
    print(json.dumps(launch(payload, *BINDING), sort_keys=True), flush=True)
