"""Refill a released node alongside one identified CPU-only full-hour observer."""

from hashlib import sha256
from datetime import datetime
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time


ROOT = Path('/public/home/aclsylqidf/hygon-inference-refactor-20261014')
PYTHON = '/usr/local/python3.12/bin/python3'
HEX32 = re.compile(r'[0-9a-f]{32}')
HEX64 = re.compile(r'[0-9a-f]{64}')
PCI = re.compile(r'[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]')
NODE = re.compile(r'f[0-9]{2}r[0-9]+n[0-9]{2}')
COUNTS = {'1103606': 39, '1194900': 40}
HOLD = 'f12r2n10'
MEMORY = {39: {'9.75G', '9984M'}, 40: {'10G', '10240M'}}
ACCOUNTING = 'JobIDRaw,JobName%100,State,ExitCode,ElapsedRaw,NodeList,AllocTRES,Start,End'
COLLECTOR_MEMBERS = {'collect_training80_dispatch_snapshot.py', 'read_training_slurm_membership.py',
                     'sample_training80_busy.py', 'training_dispatch_allocation.py', 'tuning_queue.py'}
CONTROLLER_SHA = 'be504e7670b40d77e503c60c93d76bf2a75003768d764d54884c5f8272976bba'
WORKER_SHA = 'dc8820e17b8d4d2886325c6093ad8884e6a5a1085e0eedd40eb53cfb12235059'


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(path, expected, cap=65536):
    require(path.is_file() and not path.is_symlink() and path.stat().st_uid == os.getuid()
            and path.resolve(strict=True) == path.absolute(), 'exact project-owned evidence path required')
    with path.open('rb') as stream:
        raw = stream.read(cap + 1)
    require(0 < len(raw) <= cap and sha256(raw).hexdigest() == expected, 'evidence bytes differ')
    return raw


def save(path, obj):
    raw = (json.dumps(obj, sort_keys=True, allow_nan=False) + '\n').encode()
    with path.open('xb') as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    return sha256(raw).hexdigest()


def query(*argv):
    env = dict(os.environ, TZ='UTC')
    result = subprocess.run(argv, stdin=subprocess.DEVNULL, capture_output=True, check=True, timeout=7, env=env)
    require(len(result.stdout) <= 262144 and not result.stderr, 'Slurm response exceeds bound or emitted stderr')
    return result.stdout.decode().splitlines()


def fields(line):
    pairs = [part.split('=', 1) for part in line.split() if '=' in part]
    value = dict(pairs)
    require(len(value) == len(pairs), 'duplicate scheduler field')
    return value


def members(expression, run):
    nodes = [expression] if NODE.fullmatch(expression) else run('scontrol', 'show', 'hostnames', expression)
    require(nodes and len(set(nodes)) == len(nodes) and all(NODE.fullmatch(n) for n in nodes),
            'unresolved or duplicate node expression')
    return set(nodes)


def account(step, run):
    rows = [r for line in run('sacct', '-nP', '-j', step, '-o', ACCOUNTING)
            if (r := line.split('|'))[0] == step]
    require(len(rows) <= 1 and all(len(row) == 9 for row in rows), 'ambiguous exact accounting')
    return rows[0] if rows else None


def zero_tres(raw, count):
    terms = raw.split(',')
    return len(terms) == 3 and any(set(terms) == {f'cpu={count}', f'node={count}', f'mem={memory}'}
                                  for memory in MEMORY[count])


def terminal_predecessor(plan, run=query):
    row = account(plan['predecessor'], run)
    require(row and row[1] == plan['predecessor_label']
            and row[2:4] == ['COMPLETED', '0:0'] and row[5:7] == [plan['node'], 'cpu=8,gres/dcu=8,mem=16G,node=1']
            and row[8] not in ('', 'Unknown'), 'predecessor has not naturally completed on this node')
    return row


def colocated(plan, expected, *, run=query, uid=None):
    parent, node = plan['parent'], plan['node']
    permitted = plan['observer_step']
    name = f"training80-long-busy-{plan['observer_request']}-{parent}"
    count = COUNTS[parent]
    [row] = run('scontrol', 'show', 'job', parent, '--oneliner')
    job = fields(row)
    require(job.get('JobId') == parent and job.get('JobState') == 'RUNNING'
            and job.get('UserId', '').endswith(f'({os.getuid() if uid is None else uid})')
            and 'gres/dcu=320' in job.get('AllocTRES', '').split(','), 'parent ownership or resources differ')
    pool = members(job['NodeList'], run)
    require(pool == expected | ({HOLD} if parent == '1103606' else set()) and node in expected
            and len(expected) == count and HOLD not in expected, 'target or observer roster differs')
    local = {}
    actual_steps = set()
    lines = run('scontrol', 'show', 'step', parent, '--oneliner')
    require(lines, 'step inventory unavailable')
    for line in lines:
        row = fields(line)
        step = row['StepId']
        if step in (parent + '.batch', parent + '.extern'):
            continue
        require(re.fullmatch(re.escape(parent) + r'\.[0-9]+', step) and step not in actual_steps,
                'unknown or duplicate controller step')
        actual_steps.add(step)
        assigned = members(row['NodeList'], run)
        require(len(assigned) == int(row['Nodes']) and assigned <= pool, 'step placement differs')
        if node not in assigned:
            continue
        require(step == permitted and row['State'] == 'RUNNING' and row.get('Name') == name
                and assigned == expected and row.get('CPUs') == row.get('Tasks') == str(count)
                and row.get('UserId') == str(os.getuid() if uid is None else uid)
                and zero_tres(row.get('TRES', ''), count), 'non-observer or overlapping step on target')
        local[step] = {'name': name, 'TRES': row['TRES'], 'nodes': sorted(assigned)}
    require(set(local) == {permitted}, 'bound zero-GRES observer is no longer live')
    accounting = account(permitted, run)
    require(accounting and accounting[1:4] == [name, 'RUNNING', '0:0']
            and members(accounting[5], run) == expected and zero_tres(accounting[6], count)
            and accounting[8] in ('', 'Unknown'), 'observer controller and accounting differ')
    seen = set()
    for line in run('squeue', '--steps', '-h', '-j', parent, '-o', '%i|%j|%N'):
        step, label, expression = line.split('|')
        if step in (parent + '.batch', parent + '.extern'):
            continue
        require(re.fullmatch(re.escape(parent) + r'\.[0-9]+', step) and step not in seen,
                'unknown or duplicate queue step')
        seen.add(step)
        assigned = members(expression, run)
        require(assigned <= pool, 'queue placement escaped the parent')
        if node in assigned or step == permitted:
            require(step == permitted and label == name and assigned == expected,
                    'queue shows another holder or contradicts the observed step')
    local[permitted]['queue_row_observed'] = permitted in seen
    return local


def validate(plan):
    require(plan['parent'] in {'1103606', '1194900'} and NODE.fullmatch(plan['node'])
            and HEX32.fullmatch(plan['request']) and HEX32.fullmatch(plan['observer_request'])
            and plan['request'] != plan['observer_request'], 'bad request scope')
    for field in ('ready_SHA256', 'observer_launch_SHA256', 'observer_intent_SHA256',
                  'observer_parent_controller_SHA256', 'protection_SHA256'):
        require(HEX64.fullmatch(plan[field]), 'missing exact observer or dispatch protection binding')
    require(plan['controller_SHA256'] == CONTROLLER_SHA and plan['worker_SHA256'] == WORKER_SHA
            and set(plan['collector_SHA256']) == COLLECTOR_MEMBERS
            and all(HEX64.fullmatch(digest) for digest in plan['collector_SHA256'].values()),
            'wrong frozen standby or incomplete collector closure')
    pattern = re.escape(plan['parent']) + r'\.[0-9]+'
    require(re.fullmatch(pattern, plan['predecessor']) and re.fullmatch(pattern, plan['observer_step'])
            and plan['predecessor'] != plan['observer_step'] and plan['seconds'] == 10800,
            'invalid bounded resource scope')
    require(re.fullmatch(r'training80-dcu-standby-[0-9a-f]{12}-' + re.escape(plan['node']),
                         plan['predecessor_label']), 'wrong predecessor label')
    ports = plan['ports']
    require(type(ports) is list and 0 < len(ports) <= 8
            and all(type(p) is int and 1 <= p <= 65535 for p in ports) and ports == sorted(set(ports)),
            'explicit unique ports are required')
    pcis = plan['pci']
    require(len(pcis) == len(set(pcis)) == 8 and all(PCI.fullmatch(pci) for pci in pcis), 'invalid PCI pins')
    expiry = datetime.fromisoformat(plan['submit_by_UTC'])
    require(expiry.utcoffset() is not None, 'submission deadline needs a timezone')
    return expiry.timestamp()


def live_process(pid, start, required):
    require(type(pid) is type(start) is int and pid > 1 and start > 0, 'invalid observer process identity')
    path = Path('/proc') / str(pid)
    line = (path / 'stat').read_text().rsplit(')', 1)[1].split()
    argv = (path / 'cmdline').read_bytes().decode().rstrip('\x00').split('\x00')
    require(path.stat().st_uid == os.getuid() and line[0] not in {'Z', 'X'} and int(line[19]) == start
            and set(required) <= set(argv), 'observer PID, start time or command changed')


def observer_binding(plan, check_process=live_process):
    request, parent = plan['observer_request'], plan['parent']
    output = ROOT / 'results' / ('training80-long-busy-' + request)
    stage = ROOT / 'incoming' / ('training79-driver-hour-' + request)
    ready = json.loads(read(output / 'ready.json', plan['ready_SHA256']))
    intent = json.loads(read(output / 'host-intent.json', plan['observer_intent_SHA256']))
    launch = json.loads(read(stage / 'launch.json', plan['observer_launch_SHA256']))
    child = json.loads(read(output / (parent + '.controller.json'), plan['observer_parent_controller_SHA256']))
    roots = {(r['request'], r['controller_PID']) for r in (ready, intent, launch)}
    require(len(roots) == 1 and (request, launch['controller_PID']) in roots
            and intent['controller_start_ticks'] == ready['controller_start_ticks'] == launch['start_ticks']
            and launch['stage'] == stage.name and launch['output'] == output.name
            and launch['no_GPU_steps_requested'] is True and intent['GPU_requested'] == 0
            and ready['ready_nodes'] == 79 and ready['startup_failure'] is None
            and set(ready['actual_READY_steps']) == set(ready['processes']) == set(intent['parents']) == set(COUNTS)
            and ready['actual_READY_steps'][parent] == plan['observer_step']
            and child == dict(ready['processes'][parent], parent=parent),
            'observer launch, intention, Ready or parent controller differ')
    rosters = intent['parents']
    require(all(type(rosters[p]) is list and len(set(rosters[p])) == len(rosters[p]) == n
                and all(NODE.fullmatch(node) for node in rosters[p]) for p, n in COUNTS.items())
            and len(set(rosters['1103606']) | set(rosters['1194900'])) == 79
            and all(HOLD not in rosters[p] for p in COUNTS)
            and all(intent['labels'][p] == f'training80-long-busy-{request}-{p}' for p in COUNTS)
            and type(intent['hard_deadline_monotonic_ns']) is int
            and time.monotonic_ns() < intent['hard_deadline_monotonic_ns'],
            'observer roster, label or original deadline differs')
    runner = stage / 'run_training80_busy_long_host.py'
    read(runner, launch['plan']['source_SHA256'][runner.name])
    check_process(launch['controller_PID'], launch['start_ticks'], (str(runner), 'run', request))
    check_process(child['PID'], child['start_ticks'], ('--jobid=' + parent, '--gres=none', request))
    return set(rosters[parent])


def probe(plan, staged_collector):
    request = plan['request']
    argv = ['srun', '--threads=1', '--jobid=' + plan['parent'], '--job-name=training80-coexist-probe-' + request[:12],
            '--exact', '--immediate=5', '--chdir=/', '--nodes=1', '--ntasks=1', '--nodelist=' + plan['node'], '--cpus-per-task=1',
            '--mem=256M', '--gres=none', '--time=00:01:00', '--kill-on-bad-exit=1', PYTHON, '-B',
            str(staged_collector), 'node', request, plan['parent'], json.dumps(plan['ports'])]
    env = {key: value for key, value in os.environ.items() if key not in {'SLURM_OVERLAP', 'SRUN_OVERLAP'}}
    result = subprocess.run(argv, stdin=subprocess.DEVNULL, capture_output=True, check=True, timeout=12, env=env)
    require(0 < len(result.stdout) <= 4096, 'missing bounded CPU device probe')
    row = json.loads(result.stdout)
    require(row['parent'] == plan['parent'] and row['request_id'] == request and row['node'] == plan['node']
            and row['observer_uid'] == os.getuid() and re.fullmatch(re.escape(plan['parent']) + r'\.[0-9]+', row['step'])
            and 'probe_error' not in row and sorted(row['PCIs']) == sorted(plan['pci'])
            and row['ports_checked'] == plan['ports'] and row['occupied_requested_ports'] == []
            and type(row['kfd_process_count']) is int and type(row['own_device_fd_process_count']) is int
            and row['kfd_process_count'] == row['own_device_fd_process_count'] == 0,
            'physical device admission failed')
    return row, sha256(result.stdout).hexdigest()


def probe_terminal(plan, row, predecessor, run=query):
    until = time.monotonic() + 10
    while time.monotonic() < until:
        observed = account(row['step'], run)
        if observed and observed[2] not in {'PENDING', 'RUNNING', 'COMPLETING'}:
            break
        time.sleep(.5)
    else:
        raise ValueError('zero-GRES probe terminal accounting unavailable')
    require(observed[1:4] == ['training80-coexist-probe-' + plan['request'][:12], 'COMPLETED', '0:0']
            and observed[5:7] == [plan['node'], 'cpu=1,mem=256M,node=1']
            and observed[7] >= predecessor[8] and observed[8] not in {'', 'Unknown'},
            'wrong zero-GRES post-predecessor probe accounting')
    return observed


def execute(plan, here, publication):
    import fcntl

    expiry = validate(plan)
    require(re.fullmatch(r'[0-9a-f]{40}', publication) and here.name == 'training80-observer-refill-' + plan['request'],
            'wrong published scope')
    protection = json.loads(read(here / 'protected-nodes.json', plan['protection_SHA256']))
    require(protection['request'] == plan['request'] and type(protection['nodes']) is list
            and HEX32.fullmatch(protection['inventory_request'])
            and all(NODE.fullmatch(n) for n in protection['nodes'])
            and {HOLD, 'f12r2n13'} <= set(protection['nodes'])
            and plan['node'] not in protection['nodes'], 'node is protected or dispatch proof is missing')
    collector_root = ROOT / 'results' / ('training80-replacement-admission-' + plan['collector_stage'])
    require(HEX32.fullmatch(plan['collector_stage']), 'invalid collector stage identity')
    for name, pin in plan['collector_SHA256'].items():
        require(re.fullmatch(r'[a-z0-9_]+\.py', name), 'invalid collector member')
        read(collector_root / name, pin)
    controller = read(here / 'controller.py', plan['controller_SHA256'])
    worker = read(here / 'worker.py', plan['worker_SHA256'])
    implementation = {'__name__': 'pinned_standby_controller'}
    exec(compile(controller, str(here / 'controller.py'), 'exec'), implementation)
    target = ROOT / 'results' / ('training80-dcu-standby-' + plan['request'])
    with (ROOT / 'results/.training80-dcu-standby.lock').open('ab') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(time.time() < expiry, 'original submission deadline passed')
        require(not target.exists() and not target.is_symlink(), 'original standby result exists')
        save(here / 'INTENT.json', {'request': plan['request'], 'publication': publication, 'replay_allowed': False})
        predecessor = terminal_predecessor(plan)
        expected = observer_binding(plan)
        before = colocated(plan, expected)
        checked, raw_sha = probe(plan, collector_root / 'collect_training80_dispatch_snapshot.py')
        probe_row = probe_terminal(plan, checked, predecessor)
        require(observer_binding(plan) == expected and colocated(plan, expected) == before,
                'placement changed after physical probe')
        require(time.time() < expiry, 'original submission deadline passed after probe')
        admission = save(here / 'admission.json', {'terminal_predecessor': predecessor, 'permitted_observer': before,
                         'device_probe': checked, 'device_probe_accounting': probe_row,
                         'raw_probe_SHA256': raw_sha, 'epoch': time.time()})
        target.mkdir(mode=0o700)
        implementation['write'](target, 'intent.json', {'request': plan['request'], 'publication': publication,
                                'synthetic': True, 'nodes': [plan['node']], 'seconds': plan['seconds'],
                                'epoch': time.time(), 'admission_SHA256': admission, 'replay_allowed': False})
        with (target / 'worker.py').open('xb') as stream:
            stream.write(worker)
        result = implementation['spawn'](target, plan['node'], {'parent': plan['parent'], 'pci': plan['pci']},
                                         plan['seconds'], plan['request'])
        response = {'request': plan['request'], 'publication': publication, 'synthetic': True,
                    'submit_records': [result], 'launch_failures': [], 'card_steps_observed': 0,
                    'admission_SHA256': admission, 'observer_step': plan['observer_step']}
        implementation['write'](target, 'submission-receipt.json', response)
        print(json.dumps(response, sort_keys=True))


if __name__ == '__main__':
    stage = Path(__file__).resolve().parent
    require(sys.flags.isolated and sys.flags.dont_write_bytecode and len(sys.argv) == 3, 'isolated once launch required')
    os.umask(0o077)
    execute(json.loads(read(stage / 'claim.json', sys.argv[1])), stage, sys.argv[2])
