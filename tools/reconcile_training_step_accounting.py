"""Reconcile numbered Slurm steps without joining on the step number alone."""

from collections import defaultdict
from datetime import datetime
import os
import re
import subprocess


COLUMNS = ('JobIDRaw', 'JobName%120', 'State', 'ExitCode', 'NodeList%200', 'AllocTRES%200', 'Start', 'End')
TERMINAL = {'BOOT_FAIL', 'CANCELLED', 'COMPLETED', 'DEADLINE', 'FAILED', 'NODE_FAIL',
            'OUT_OF_MEMORY', 'PREEMPTED', 'REVOKED', 'TIMEOUT'}


def step_state(value):
    return value.split(' ', 1)[0]


def iso_second(value):
    if not re.fullmatch(r'\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d', value):
        return False
    try:
        datetime.fromisoformat(value)
    except ValueError:
        return False
    return True


def step_fields(line):
    return dict(field.split('=', 1) for field in line.split() if '=' in field)


def exact_node(value):
    return re.fullmatch(r'f\d{2}r\d+n\d{2}', value) is not None


def match_timeout_rows(parent, targets, controller, accounting):
    """Record both sources. A missing or mismatched row supplies no terminal proof."""
    wanted = set(targets)
    local = defaultdict(list)
    for line in controller:
        row = step_fields(line)
        if re.fullmatch(parent + r'\.\d+', row.get('StepId', '')):
            local[row['StepId']].append(row)

    matching = defaultdict(list)
    for line in accounting:
        values = line.split('|')
        if values[0] not in local:
            continue
        if len(values) != len(COLUMNS):
            raise ValueError('incomplete accounting row for a controller step')
        matching[values[0]].append(dict(zip((c.split('%')[0] for c in COLUMNS), values, strict=True)))

    observations = []
    for handle, rows in sorted(local.items()):
        for step in rows:
            node = step.get('NodeList', '')
            if node not in wanted or step.get('State') != 'TIMEOUT':
                continue
            label, start = step.get('Name', ''), step.get('StartTime', '')
            proof = dict(handle=handle, node=node, name=label, controller_start=start,
                         controller_rows=len(rows), accounting_rows=matching[handle], terminal=False)
            if not label or step.get('Nodes') != '1' or not iso_second(start):
                proof['status'] = 'CONTROLLER_IDENTITY_INCOMPLETE'
                observations.append(proof)
                continue
            same = [row for row in matching[handle] if
                    (row['JobName'], row['NodeList'], row['Start']) == (label, node, start)]
            if len(same) != 1:
                proof['status'] = ('AMBIGUOUS_EXACT_ACCOUNTING' if same else
                                   'ACCOUNTING_IDENTITY_MISMATCH' if matching[handle] else 'ACCOUNTING_MISSING')
            else:
                row, = same
                state = step_state(row['State'])
                terminal = (state in TERMINAL and iso_second(row['End']) and row['End'] >= start
                            and re.fullmatch(r'\d+:\d+', row['ExitCode']) is not None)
                proof.update(status='EXACT_TERMINAL' if terminal else 'EXACT_ROW_UNCONFIRMED_TERMINAL',
                             matched_accounting_state=state, terminal=terminal)
            observations.append(proof)
    return observations


def read_timeout_ledger(roster, newest_window_start, *, run=subprocess.run):
    """Read the exact project placements; never probe devices or release a step."""
    if not iso_second(newest_window_start) or not roster:
        raise ValueError('expected a nonempty roster and explicit UTC accounting start')

    env = dict(os.environ, TZ='UTC', LC_ALL='C')

    def lines(*argv):
        process = run(argv, env=env, text=True, capture_output=True, timeout=15, check=True)
        if process.stderr or len(process.stdout) > 2 << 20:
            raise ValueError('scheduler response is noisy or oversized')
        return process.stdout.splitlines()

    report = {}
    seen = set()
    for parent, target_nodes in roster.items():
        targets = set(target_nodes)
        if (not re.fullmatch(r'\d+', parent) or not targets or targets & seen
                or len(targets) != len(target_nodes) or not all(map(exact_node, targets))):
            raise ValueError('ambiguous parent or node roster')
        seen.update(targets)
        job, = map(step_fields, lines('scontrol', 'show', 'job', parent, '--oneliner'))
        if (job.get('JobId') != parent or job.get('JobState') != 'RUNNING'
                or not job.get('UserId', '').endswith(f'({os.getuid()})')):
            raise ValueError('parent is not an active owned allocation')
        membership = set(lines('scontrol', 'show', 'hostnames', job['NodeList']))
        if not targets <= membership:
            raise ValueError('explicit nodes differ from actual parent placement')
        ctl = lines('scontrol', 'show', 'step', parent, '--oneliner')
        acct = lines('sacct', '-nP', '-j', parent, '--duplicates', '-S', newest_window_start,
                     '-o', ','.join(COLUMNS))
        report[parent] = dict(requested_nodes=sorted(targets),
                              timeout_rows=match_timeout_rows(parent, targets, ctl, acct))
    return report
