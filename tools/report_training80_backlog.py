"""Report 80-node coverage and prioritize evidence-bound work for the dispatcher."""

import argparse
import ast
from collections import Counter
from contextlib import closing
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import sqlite3
import time

from record_qwen_usgs_dev80_absence import JOB as DEV80_JOB, NODES as DEV80_NODES, read_record as dev80_absence
from training_dispatch_allocation import (DEVICE_RECEIPT_KINDS, REPLACEMENT_KIND, REPLACEMENT_LEDGER,
                                          SURVIVOR_KIND, SURVIVOR_LEDGER, allocation, stale_step_projection,
                                          survivor_placements)
from tuning_queue import (ACTIVE, DIRECT_CLOSED_STATES, DIRECT_STAGE, SNAPSHOT_MAX_AGE_S, TRAINING80_LEDGER,
                          digest, training80_inventory, user_held_nodes)
from verify_training80_manifest import verify_package_members


REPO = Path(__file__).resolve().parents[1]
BACKLOG = REPO / 'coordination' / 'training' / 'training80-backlog-v1.json'
QUEUE_DB = REPO / 'local-only' / 'tuning' / 'queue.sqlite3'
KINDS = ('training', 'validation', 'inference', 'operator', 'data')
STATES = ('blocked', 'reconcile', 'ready', 'submitted', 'terminal')
PRIORITY = {kind: index for index, kind in enumerate(KINDS)}
# The completed GLM .941 run used a 33-digit ID. Its original identity and
# workload must remain in the deduplication index after the write gate is fixed.
GLM941_ORIGINAL_REQUEST = '93148263aba346dda17b534d419d81c83'
GLM941_TERMINAL_SHA256 = '240dcb8986383f3d786264a96828f008062f977ecc72feba1343a0508c726628'


def need(condition, message):
    if not condition:
        raise ValueError(message)


def hex_value(value, length):
    return isinstance(value, str) and re.fullmatch(f'[0-9a-f]{{{length}}}', value) is not None


def file_bytes(repo, relative, prefixes):
    need(isinstance(relative, str) and relative.startswith(prefixes) and '\\' not in relative,
         'evidence is outside its permitted repository directories')
    path = (repo / relative).resolve()
    need(any(path.is_relative_to(repo / prefix) for prefix in prefixes) and path.is_file(),
         'evidence did not resolve to a known repository file')
    need(path.stat().st_size <= 1024 * 1024, 'evidence document exceeds the bounded size')
    return path.read_bytes()


def pin_file(repo, reference, prefixes):
    raw = file_bytes(repo, reference['path'], prefixes)
    need(hex_value(reference['SHA256'], 64) and sha256(raw).hexdigest() == reference['SHA256'],
         'candidate evidence SHA256 differs')
    return raw


def has_original_intent(repo, marker_names):
    need(type(marker_names) is list and bool(marker_names), 'missing exact attempted-run sentinels')
    present = False
    for name in marker_names:
        need(isinstance(name, str) and name.startswith('local-only/') and '\\' not in name,
             'attempt receipt must be an exact local-only file')
        marker = (repo / name).resolve()
        need(marker.is_relative_to(repo / 'local-only'), 'attempt receipt escaped its repository scope')
        try:
            marker.stat()
        except FileNotFoundError:
            continue
        present = True
    return present


def read_original_holds(repo, jobs, known_nodes, holds=()):
    """Read direct launch holds even when they have no SQLite reservation."""
    records = {}
    marker_errors = {}
    resolved = {}
    states = direct_request_states(holds)
    durable_nodes = {row['direct_request']: set(row['nodes']) for row in holds if 'direct_request' in row}
    for job in jobs:
        ident, state, placement = (job[key] for key in ('id', 'state', 'placement'))
        request = direct_request(job)
        direct_state = states.get(request)
        if (direct_state in DIRECT_CLOSED_STATES or
                (direct_state in ACTIVE and durable_nodes[request] == set(placement))):
            continue
        if ident == DEV80_JOB and state == 'reconcile':
            try:
                need(job['kind'] == 'validation' and placement == dict.fromkeys(DEV80_NODES.values(), 1)
                     and 'launch' not in job and all(node in known_nodes for node in placement),
                     'original Dev80 hold scope differs')
                proof = dev80_absence(repo)
                if proof is not None:
                    resolved[ident] = proof
                    continue
            except (KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
                marker_errors[ident] = str(error)
        if state == 'ready' or (state == 'blocked' and 'attempt_receipts' in job):
            try:
                markers = job['launch']['attempt_receipts'] if state == 'ready' else job['attempt_receipts']
                if not has_original_intent(repo, markers):
                    continue
                state = 'reconcile'
            except (KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
                state = 'unverified_attempt_markers'
                marker_errors[ident] = str(error)
        if state in ('reconcile', 'submitted', 'unverified_attempt_markers'):
            need(placement and all(node in known_nodes for node in placement), 'unknown original placement')
            records[ident] = dict(state=state, nodes=sorted(placement))
    return records, marker_errors, resolved


def invocation(repo, job):
    """Check entry-point syntax while leaving imports and transport to the coordinator."""
    repo = repo.resolve()
    launch = job['launch']
    path = launch['launcher']['path']
    raw = pin_file(repo, launch['launcher'], ('code/bw1000/', 'tools/'))
    tree = ast.parse(raw, filename=path)
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'main']
    if len(functions) != 1:
        return None
    signature = functions[0].args
    if signature.posonlyargs or signature.kwonlyargs or signature.vararg or signature.kwarg:
        return None
    arguments = tuple(arg.arg for arg in signature.args)
    if arguments == ('publication', 'transport') and not signature.defaults:
        return dict(kind='coordinator_callback', entry='main', arguments=[launch['publication_commit']],
                    injected_keyword='transport')
    if (arguments == ('publication', 'request', 'transport') and len(signature.defaults) == 1 and
            isinstance(signature.defaults[0], ast.Constant) and signature.defaults[0].value is None):
        return dict(kind='coordinator_callback', entry='main',
                    arguments=[launch['publication_commit'], launch['request']], injected_keyword='transport')
    if arguments == ('publication', 'claim_sha256', 'request') and not signature.defaults:
        flags = ('--publication', '--claim-sha256', '--request-id')
        cli_args = {node.args[0].value for node in ast.walk(tree) if isinstance(node, ast.Call) and
                    isinstance(node.func, ast.Attribute) and node.func.attr == 'add_argument' and node.args and
                    isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str)}
        if cli_args == set(flags):
            return dict(kind='authenticated_host_python', arguments=[flags[0], launch['publication_commit'],
                        flags[1], launch['claim']['SHA256'], flags[2], launch['request']])
    return None


def fleet_view(snapshot, now, boot_anchor, ledger_path):
    ledger_raw = ledger_path.read_bytes()
    kind, groups, covered = allocation(ledger_raw)
    snapshot_kind = snapshot.get('snapshot_kind')
    is_device_receipt = snapshot_kind in DEVICE_RECEIPT_KINDS
    need(not is_device_receipt or snapshot_kind == kind, 'dispatch receipt and allocation scope differ')
    membership = snapshot['membership'] if is_device_receipt else snapshot
    ledger_sha = sha256(ledger_raw).hexdigest()
    need(membership.get('ledger_SHA256') == ledger_sha or
         (not is_device_receipt and membership.get('ledger_SHA256') is None),
         'membership ledger SHA256 differs')
    need(set(membership['parents']) == groups.keys() and membership['distinct_nodes'] == len(covered) and
         membership['allocated_DCU'] == len(covered) * 8, 'membership differs from the expected allocation')
    nodes = {}
    for parent, observation in membership['parents'].items():
        groups = observation['coverage_by_group_and_node']
        for zone, rows in groups.items():
            for node, row in rows.items():
                need(node not in nodes and covered.get(node) == (parent, zone), 'membership node or zone differs')
                nodes[node] = dict(zone=zone, parent=parent, membership=row['state'], admission='unverified',
                                   numbered_step_assigned_DCU_bounds=row['numbered_step_assigned_DCU_bounds'])
    need(set(nodes) == set(covered), 'missing membership nodes')
    receipt = snapshot.get('local_receipt')
    fresh = False
    if is_device_receipt and receipt:
        need(snapshot.get('complete') is True and snapshot.get('total_cards') == len(covered) * 8 and
             hex_value(receipt.get('raw_response_SHA256'), 64) and receipt.get('request_id') == snapshot.get('request_id') and
             digest({key: value for key, value in snapshot.items() if key != 'local_receipt'}) == receipt['payload_SHA256'],
             'collector identity or payload differs')
        clocks = [receipt[key] for key in ('received_monotonic', 'roundtrip_s', 'boot_epoch_anchor')]
        need(all(type(clock) in (float, int) and math.isfinite(clock) for clock in clocks),
             'collector receipt clock is invalid')
        received, roundtrip, anchor = clocks
        fresh = (abs(boot_anchor - anchor) < 2 and now >= received and roundtrip >= 0 and
                 now - received + roundtrip <= SNAPSHOT_MAX_AGE_S)
        if fresh:
            placements = (survivor_placements(membership, snapshot['nodes'], covered) if kind == SURVIVOR_KIND
                          else training80_inventory(snapshot))
            physical_probe_only = stale_step_projection(snapshot)
            for node, (zone, parent, slurm_clear) in placements.items():
                probe = snapshot['nodes'][node]
                pci = probe['PCIs']
                need(probe['zone'] == zone and probe['parent'] == parent and len(pci) == len(set(pci)) == 8,
                     'collector PCI or node placement differs')
                clean = all(probe.get(key) is True for key in
                            ('device_probe_observed', 'KFD_clean', 'PID_clean', 'membership_valid'))
                if slurm_clear and probe['active_steps'] == [] and clean:
                    nodes[node]['admission'] = 'clear'
                elif (physical_probe_only.get(node, {}).get('physical_probe_witness_complete') is True
                      and clean and probe.get('ports_clean') is True):
                    nodes[node]['admission'] = 'physical_probe_only'
    return membership, nodes, fresh


def verify_launch(repo, job):
    launch = job['launch']
    need(hex_value(launch['publication_commit'], 40) and hex_value(launch['request'], 32) and
         hex_value(launch['workload_SHA256'], 64), 'invalid launch identity')
    claim = json.loads(pin_file(repo, launch['claim'], ('code/bw1000/', 'coordination/tasks/')))
    need(claim.get('request', claim.get('request_id')) == launch['request'] and
         claim.get(launch['authorization_key']) is True and
         launch['authorization_key'] in ('GPU_GO', 'operator_GO', 'training_GO', 'Model_GO', 'model_GO'),
         'published claim does not authorize this exact request')
    pin_file(repo, launch['launcher'], ('code/bw1000/', 'tools/'))
    package = Path(launch['manifest']['path']).parent
    package_refs = [ref for ref in (launch['claim'], launch['launcher']) if Path(ref['path']).is_relative_to(package)]
    verify_package_members(repo, launch['manifest'], required_files=package_refs)
    bindings = {
        'publication_receipt': dict(state='PUBLISHED_MATCHED', publication_commit=launch['publication_commit'],
                                    claim_SHA256=launch['claim']['SHA256'], manifest_SHA256=launch['manifest']['SHA256'],
                                    launcher_SHA256=launch['launcher']['SHA256']),
        'prerequisite_receipt': dict(state='TARGET_PREREQUISITES_VERIFIED', workload_SHA256=launch['workload_SHA256'],
                                     placement=job['placement'], required_ports=launch['required_ports'],
                                     min_updates=job.get('min_updates')),
        'original_request_receipt': dict(state='REMOTE_UNSTARTED_VERIFIED', original_namespace_absent=True,
                                         accounting_label_matches=0, prior_invocation=False),
    }
    for field, expected in bindings.items():
        raw = pin_file(repo, launch[field], ('analysis/bw1000/', 'results/bw1000/', 'local-only/'))
        expected['request'] = launch['request']
        value = json.loads(raw)
        need(all(key in value and type(value[key]) is type(item) and value[key] == item
                 for key, item in expected.items()), f'{field} does not close the exact dispatch prerequisite')
    return 'reconcile' if has_original_intent(repo, launch['attempt_receipts']) else 'ready'


def replacement_parent_matches(repo, job, owners):
    moved = {node for node in job['placement'] if owners.get(node) == '1194900'}
    if not moved:
        return True
    claim = json.loads(pin_file(repo, job['launch']['claim'], ('code/bw1000/', 'coordination/tasks/')))
    return str(claim.get('parent')) == '1194900' and moved == set(job['placement'])


def queue_holds(connection):
    """Read active reservations and durable direct request and workload identities."""
    marks = ','.join('?' for _ in ACTIVE)
    fields = {row[1] for row in connection.execute('PRAGMA table_info(runs)')}
    direct_columns = {'stage', 'handle'} <= fields
    extra_fields = ',stage,handle' if direct_columns else ''
    has_binding = direct_columns and 'binding' in fields
    has_result = has_binding and 'result' in fields
    if has_binding:
        extra_fields += ',binding'
    if has_result:
        extra_fields += ',result'
    include_closed = ' OR (stage=? AND state IN (?,?))' if direct_columns else ''
    bindings = (*ACTIVE, DIRECT_STAGE, *DIRECT_CLOSED_STATES) if direct_columns else ACTIVE
    rows = connection.execute(f'SELECT id,state,nodes{extra_fields} FROM runs WHERE state IN ({marks})'
                              + include_closed, bindings)
    result = []
    for run, state, raw_nodes, *extra in rows:
        nodes = json.loads(raw_nodes)
        need(isinstance(nodes, list) and all(isinstance(node, str) for node in nodes), 'queue nodes malformed')
        row = dict(run=run, state=state, nodes=nodes if state in ACTIVE else [])
        if extra and extra[0] == DIRECT_STAGE:
            handle = json.loads(extra[1])
            request = handle.get('request_id')
            if not hex_value(request, 32):
                terminal = json.loads(extra[3] or 'null') if has_result else None
                need(state == 'TERMINAL' and request == GLM941_ORIGINAL_REQUEST
                     and run == digest(dict(stage=DIRECT_STAGE, request=request))
                     and isinstance(terminal, dict) and terminal.get('request_id') == request
                     and terminal.get('evidence_SHA256') == GLM941_TERMINAL_SHA256
                     and terminal.get('terminal') is True and terminal.get('post_clean') is True,
                     'direct handoff request identity missing')
            row['direct_request'] = request
            if has_binding:
                binding = json.loads(extra[2])
                if 'workload_SHA256' in binding:
                    work = binding['workload_SHA256']
                    need(hex_value(work, 64) and binding.get('request') == request,
                         'durable direct workload differs from its original request')
                    row['direct_workload_SHA256'] = work
        result.append(row)
    return result


def read_queue_holds(path):
    path = path.resolve(strict=True)
    with closing(sqlite3.connect(path.as_uri() + '?mode=ro', uri=True)) as connection:
        return queue_holds(connection)


def direct_request_states(holds):
    rows = [row for row in holds if 'direct_request' in row]
    states = {row['direct_request']: row['state'] for row in rows}
    need(len(states) == len(rows), 'duplicate durable direct request')
    return states


def direct_request(job):
    return job.get('direct_request', job.get('cpu_request', job.get('launch', {}).get('request')))


def direct_launch_state(job, states):
    return states.get(direct_request(job))


def direct_workloads(holds):
    workloads = {}
    recorded = (row for row in holds
                if 'direct_workload_SHA256' in row and row['state'] != 'RETIRED_PRELAUNCH')
    for row in sorted(recorded, key=lambda item: item['run']):
        workloads.setdefault(row['direct_workload_SHA256'], []).append(
            dict(run=row['run'], request=row['direct_request'], state=row['state']))
    return workloads


def prior_workload_claims(job, workloads):
    launch = job.get('launch', {})
    return [row for row in workloads.get(launch.get('workload_SHA256'), ()) if row['request'] != launch.get('request')]


def plan(snapshot, backlog, *, repo=REPO, ledger_path=None, holds=(), now=None, boot_anchor=None):
    repo = repo.resolve()
    now = time.monotonic() if now is None else now
    boot_anchor = time.time() - time.monotonic() if boot_anchor is None else boot_anchor
    if ledger_path is None:
        ledger_path = {SURVIVOR_KIND: SURVIVOR_LEDGER, REPLACEMENT_KIND: REPLACEMENT_LEDGER}.get(
            snapshot.get('snapshot_kind'), TRAINING80_LEDGER)
    membership, nodes, fresh = fleet_view(snapshot, now, boot_anchor, ledger_path)
    known_nodes = set(nodes)
    known_nodes.update(allocation(TRAINING80_LEDGER.read_bytes())[2])
    owners = {node: row['parent'] for node, row in nodes.items()}
    minimum = backlog['minimum_ready_training']
    need(type(minimum) is int and minimum >= 5, 'minimum ready training must be at least five')
    identities, workload_ids, request_ids, rows, proposed = set(), set(), set(), [], []
    occupied = set()
    queue_held = ({node for item in holds for node in item['nodes'] if node in nodes}
                  | (user_held_nodes(repo) & nodes.keys()))
    ordered = sorted(backlog['items'], key=lambda job: (PRIORITY[job['kind']], job['priority'], job['id']))
    direct_states = direct_request_states(holds)
    workloads = direct_workloads(holds)
    prior_claims = {}
    original_holds, marker_errors, resolved = read_original_holds(repo, ordered, known_nodes, holds)
    for job in ordered:
        ident, kind, state = (job[key] for key in ('id', 'kind', 'state'))
        need(ident not in identities and state in STATES and type(job['priority']) is int and
             job['priority'] >= 0 and isinstance(job['next_action'], str) and job['next_action'].strip(),
             'duplicate candidate or invalid state/priority/next action')
        identities.add(ident)
        placement = job['placement']
        wanted = set(placement)
        cpu_prerequisite = job.get('cpu_prerequisite') is True
        minimum_cards = 0 if cpu_prerequisite else 1
        need(all(name in known_nodes and type(cards) is int and minimum_cards <= cards <= 8
                 for name, cards in placement.items()) and wanted, 'candidate requires explicit known nodes and device counts')
        if cpu_prerequisite:
            need(kind == 'validation' and state != 'ready' and not any(placement.values()) and 'launch' not in job,
                 'CPU prerequisites are read-only in the GPU backlog')
        if 'cpu_request' in job:
            need(cpu_prerequisite and hex_value(job['cpu_request'], 32) and job['cpu_request'] not in request_ids,
                 'invalid or duplicate CPU prerequisite request')
            request_ids.add(job['cpu_request'])
        row = dict(id=ident, case=job.get('case'), kind=kind, candidate_state=state, placement=placement,
                   requested_DCU=sum(placement.values()), next_action=job['next_action'])
        unavailable = wanted.difference(nodes)
        if unavailable:
            row['nodes_outside_live_allocation'] = sorted(unavailable)
        if 'direct_request' in job:
            request = job['direct_request']
            need(kind in ('training', 'validation', 'operator') and state != 'ready' and not cpu_prerequisite
                 and 'cpu_request' not in job and 'launch' not in job
                 and bool(job.get('attempt_receipts')) and hex_value(request, 32) and request not in request_ids,
                 'invalid or duplicate direct device request')
            request_ids.add(request)
            row['request'] = request
        if kind == 'training':
            need(isinstance(job.get('case'), str) and job['case'].startswith('T') and
                 type(job['min_updates']) is int and job['min_updates'] >= 1,
                 'only positive planned optimizer updates qualify as training')
        if 'launch' in job:
            launch = job['launch']
            work, request = launch['workload_SHA256'], launch['request']
            need(work not in workload_ids and request not in request_ids, 'duplicate semantic scope or launch request')
            workload_ids.add(work)
            request_ids.add(request)
            row['request'] = request
        prior_direct = direct_launch_state(job, direct_states)
        prior_scope = prior_workload_claims(job, workloads) if state == 'ready' and prior_direct is None else []
        if prior_direct == 'TERMINAL':
            state = 'terminal'
        elif prior_direct == 'RETIRED_PRELAUNCH':
            state = 'verified_not_submitted'
            row['replay_allowed'] = False
        elif prior_direct == 'SUBMITTED':
            state = 'submitted'
        elif prior_direct is not None:
            state = 'reconcile'
        try:
            if 'evidence' in job:
                row['evidence'] = job['evidence']
                pin_file(repo, job['evidence'], ('coordination/tasks/', 'analysis/bw1000/', 'results/bw1000/', 'local-only/'))
            if ident in marker_errors:
                raise ValueError(marker_errors[ident])
            if state == 'reconcile' and ident in resolved:
                state = 'verified_not_submitted'
                row['request'] = resolved[ident]['request']
                row['replay_allowed'] = False
            if state == 'blocked' and ident in original_holds:
                state = original_holds[ident]['state']
            if state == 'ready' and ident not in original_holds and prior_scope:
                prior_claims[ident] = prior_scope
                state = 'reconcile'
                row['replay_allowed'] = False
            elif state == 'ready':
                state = original_holds[ident]['state'] if ident in original_holds else verify_launch(repo, job)
                if state == 'reconcile':
                    original_holds[ident] = dict(state=state, nodes=sorted(wanted))
                if state == 'ready':
                    command = invocation(repo, job)
                    if command is None:
                        state = 'manual_launcher_binding_required'
                    elif unavailable or not replacement_parent_matches(repo, job, owners):
                        state = 'awaiting_current_allocation'
                    else:
                        row['invocation'] = command
        except (OSError, ValueError, SyntaxError) as exc:
            state = 'invalid_launch_evidence'
            row['launch_evidence_error'] = str(exc)
        row['candidate_state'] = state
        row['dispatch_state'] = 'original_workload_already_claimed' if ident in prior_claims else state
        rows.append(row)

    held = queue_held | {node for record in original_holds.values() for node in record['nodes']}
    for job, row in zip(ordered, rows):
        ident = row['id']
        wanted = set(row['placement'])
        state = row['candidate_state']
        if state == 'ready':
            probe = snapshot.get('nodes', {})
            ports = set(job['launch']['required_ports'])
            need(all(type(port) is int and 1 <= port <= 65535 for port in ports), 'invalid requested socket port')
            if held.intersection(wanted):
                row['dispatch_state'] = 'awaiting_original_queue_release'
            elif not fresh:
                row['dispatch_state'] = 'awaiting_fresh_device_receipt'
            elif any(nodes[name]['admission'] != 'clear' or not isinstance(probe[name]['ports_checked'], list) or
                     not isinstance(probe[name]['occupied_ports'], list) or
                     not ports <= set(probe[name]['ports_checked']) or
                     ports.intersection(probe[name]['occupied_ports']) for name in wanted):
                row['dispatch_state'] = 'awaiting_device_or_port_clearance'
            elif occupied.intersection(wanted):
                row['dispatch_state'] = 'awaiting_nonoverlapping_nodes'
            else:
                row['dispatch_state'] = 'proposed_for_root'
                occupied.update(wanted)
                proposed.append(ident)
    training = [row for row in rows if row['kind'] == 'training']
    training_states = Counter(row['candidate_state'] for row in training)
    dispatch_states = Counter(row['dispatch_state'] for row in training)
    ready_training = training_states['ready']
    ready_to_dispatch = dispatch_states['proposed_for_root']
    training_pipeline = dict(ready_to_dispatch=ready_to_dispatch,
        ready_waiting_for_resources=ready_training - ready_to_dispatch,
        needs_preparation=training_states['blocked'] + training_states['manual_launcher_binding_required'],
        needs_reconciliation=training_states['reconcile'], invalid_evidence=training_states['invalid_launch_evidence'],
        recorded_submitted=training_states['submitted'], recorded_terminal=training_states['terminal'])
    if len(nodes) == 40 or training_states['awaiting_current_allocation']:
        training_pipeline['outside_live_allocation'] = training_states['awaiting_current_allocation']
    # A proposed dispatch consumes one verified entry. Start replenishment
    # against that post-dispatch balance, while keeping proposals eligible.
    after_proposed_dispatch = ready_training - ready_to_dispatch
    prepare_shortfall = max(0, minimum - after_proposed_dispatch)
    dispatchable_shortfall = max(0, minimum - ready_to_dispatch)
    # Verified jobs can all be tied to the same node or blocked by a hold.
    # Keep replacement candidates visible while their placement is resolved.
    preparation_slots = max(prepare_shortfall, dispatchable_shortfall)
    preparation_states = {
        'blocked', 'manual_launcher_binding_required', 'awaiting_current_allocation', 'invalid_launch_evidence',
    }
    preparation = [
        dict(id=row['id'], case=row['case'], state=row['candidate_state'], next_action=row['next_action'])
        for row in training if row['candidate_state'] in preparation_states
    ]
    reserve_order = backlog.get('reserve_preparation_order', [])
    training_ids = {row['id'] for row in training}
    need(isinstance(reserve_order, list) and all(isinstance(ident, str) and ident in training_ids
         for ident in reserve_order) and len(set(reserve_order)) == len(reserve_order),
         'reserve preparation order must contain unique registered training IDs')
    reserve_rank = {ident: index for index, ident in enumerate(reserve_order)}
    preparation.sort(key=lambda row: reserve_rank.get(row['id'], len(reserve_rank)))
    supply = dict(
        declared_ready=sum(job['kind'] == 'training' and job['state'] == 'ready' for job in ordered),
        verified_unsubmitted=ready_training,
        dispatchable_now=ready_to_dispatch,
        minimum=minimum,
        dispatchable_shortfall=dispatchable_shortfall,
        verified_waiting_by_dispatch_state=dict(Counter(
            row['dispatch_state'] for row in training
            if row['candidate_state'] == 'ready' and row['dispatch_state'] != 'proposed_for_root'
        )),
        verified_remaining_if_proposals_submit=after_proposed_dispatch,
        preparations_needed_to_restore_minimum=prepare_shortfall,
        preparation_slots=preparation_slots,
        preparation_queue=preparation[:preparation_slots],
        preparation_backups=preparation[preparation_slots:preparation_slots + 2],
        original_reconciliation=[row['id'] for row in training if row['candidate_state'] == 'reconcile'],
    )
    groups = {}
    for node, value in sorted(nodes.items()):
        group = groups.setdefault(value['zone'], {}).setdefault(value['parent'], {})
        if node in occupied:
            state = 'proposed_for_root'
        elif node in queue_held:
            state = 'queue_held'
        elif node in held:
            state = 'original_launch_held'
        else:
            state = value['admission']
        group.setdefault(state, []).append(node)
    return dict(observed_epoch=membership['observed_epoch'], fleet_nodes=len(nodes),
                allocated_DCU=membership['allocated_DCU'],
                numbered_step_membership_counts=dict(Counter(node['membership'] for node in nodes.values())),
                minimum_numbered_step_assigned_DCU=membership['minimum_numbered_step_assigned_DCU'],
                maximum_numbered_step_assigned_DCU=membership['maximum_numbered_step_assigned_DCU'],
                minimum_running_numbered_step_assigned_DCU=membership.get('minimum_running_numbered_step_assigned_DCU'),
                maximum_running_numbered_step_assigned_DCU=membership.get('maximum_running_numbered_step_assigned_DCU'),
                measured_busy_percent=None, fresh_device_receipt=fresh, admission_clear_nodes=sum(
                    node['admission'] == 'clear' for node in nodes.values()),
                device_probe_scope=snapshot.get('device_probe_scope') if fresh else None,
                device_admitted_unheld_DCU_lower_bound=(sum(node['admission'] == 'clear' and name not in held
                                                            for name, node in nodes.items()) * 8 if fresh else None),
                outstanding_training_ready=ready_training, minimum_training_ready=minimum,
                training_pipeline=training_pipeline, training_supply=supply,
                training_ready_deficit=max(0, minimum - ready_training),
                blocked_or_reconciliation_training=training_states['blocked'] + training_states['reconcile'],
                proposed_for_root=proposed, proposed_DCU=sum(row['requested_DCU'] for row in rows
                    if row['dispatch_state'] == 'proposed_for_root'),
                proposed_nodes=sorted(occupied), queue_held_nodes=sorted(queue_held),
                original_launch_holds=original_holds, verified_original_non_submissions=resolved,
                prior_workload_claims=prior_claims,
                admission_by_zone_and_parent=groups,
                actual_submitted_DCU=0, advisory=True, rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('snapshot', type=Path, help='original membership or authenticated collector receipt')
    parser.add_argument('--backlog', type=Path, default=BACKLOG)
    parser.add_argument('--queue-db', type=Path, default=QUEUE_DB)
    parser.add_argument('--ledger', type=Path, help='allocation ledger for a membership-only receipt')
    args = parser.parse_args()
    snapshot = json.loads(args.snapshot.read_bytes())
    holds = read_queue_holds(args.queue_db)
    result = plan(snapshot, json.loads(args.backlog.read_bytes()), holds=holds, ledger_path=args.ledger)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
