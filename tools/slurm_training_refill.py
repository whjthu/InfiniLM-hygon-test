"""Prepare, admit and submit a published queue of exact Slurm training scopes."""

from argparse import ArgumentParser
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
from time import monotonic, sleep

from dispatch_domain_training_batch import (ResourcesBusy, admit, command, digest, dispatch, hostnames,
                                            output_started, read, slurm_fields, stage, under,
                                            validate_allocation)
from publish_training_queue import publish, stock


def accounting(case):
    rows = command('sacct', '-nP', '-S', case['accounting_start'], '-j', case['parent'],
                   '-o', 'JobIDRaw,State,ExitCode,JobName%110').splitlines()
    matches = [row.split('|', maxsplit=3) for row in rows if row.split('|')[-1].strip() == case['native_label']]
    if not matches:
        return None
    item, = matches
    step, state, exit_code, _ = item
    if not re.fullmatch(re.escape(case['parent']) + r'\.[0-9]+', step):
        raise ValueError('Expected one exact numbered native training step')
    return dict(step=step, state=state, exit_code=exit_code)


def reconcile(project, home, key, case):
    closure = project / 'control/training-submission-queue/superseded' / f'{key}.json'
    if closure.is_file():
        receipt = read(closure)
        step = receipt.get('step', '')
        if (receipt.get('id') != key or receipt.get('status') != 'SUPERSEDED_BY_COMPLETED_NATIVE_STEP'
                or not isinstance(step, str) or not re.fullmatch(r'[0-9]+\.[0-9]+', step)
                or not any(isinstance(row, str) and row.startswith(f'{step}|COMPLETED|0:0|')
                           for row in receipt.get('native', []))):
            raise ValueError('The superseded queue entry lacks consistent native terminal evidence')
        return dict(status='NATIVE_OBSERVED', native=dict(step=step, state='COMPLETED', exit_code='0:0'))
    existing = accounting(case)
    if existing:
        return dict(status='NATIVE_OBSERVED', native=existing)
    if (home / f'{key}-intent.json').exists() or output_started(under(project, case['output']), case['trainer']):
        return dict(status='AWAITING_NATIVE_ACCOUNTING')
    return None


def prepare(project, home, key, case):
    recipe = home / f'{key}-refill-preflight.json'
    if recipe.exists():
        entry = read(recipe)
        if entry['case'] != case or digest(under(project, entry['preflight'])) != entry['preflight_sha256']:
            raise ValueError('Original staged preflight differs from this exact candidate')
        if datetime.fromisoformat(entry['valid_until']) > datetime.now(timezone.utc):
            return entry
    entry = stage(project, home, {key: case})[key]
    completed = datetime.now(timezone.utc)
    entry.update(preflight_observed_at=completed.isoformat(), valid_until=(completed + timedelta(hours=2)).isoformat())
    publish(recipe, entry)
    return entry


def classify(project, home, plan):
    jobs = plan['jobs']
    results, candidates = {}, {}
    for key in sorted(jobs, key=lambda name: (jobs[name]['priority'], name)):
        case = jobs[key]
        record = dict(goal=case['goal'], cards=case['cards'], parent=case['parent'], nodes=case['nodes'],
                      minutes=case['minutes'], input_sha256=case['dataset_sha256'],
                      first_evidence=case['first_evidence'], compatibility='whole_nodes',
                      production_scope=case['production_inventory'])
        results[key] = record
        try:
            if native := reconcile(project, home, key, case):
                record.update(native)
                continue
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            record.update(status='ACCOUNTING_UNAVAILABLE', reason=str(error))
            continue
        try:
            pilot = case['pilot_evidence']
            if digest(under(project, pilot['path'])) != pilot['sha256']:
                raise ValueError('Original pilot engineering or training evidence changed')
            entry = prepare(project, home, key, case)
            raw = json.dumps(case, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode()
            record.update(preflight_sha256=entry['preflight_sha256'], valid_until=entry['valid_until'],
                          recipe_sha256=sha256(raw).hexdigest(), pilot_sha256=pilot['sha256'],
                          preflight_reference=under(project, entry['preflight']).relative_to(project).as_posix())
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            record.update(status='PREFLIGHT_FAILED', reason=str(error))
            continue
        try:
            admit(home, case)
        except ResourcesBusy as error:
            record.update(status='WAITING_RESOURCES', reason=str(error))
        except (OSError, KeyError, ValueError, subprocess.SubprocessError) as error:
            record.update(status='ADMISSION_FAILED', reason=str(error))
        else:
            record['status'] = 'READY'
            candidates[key] = entry
    return results, candidates


def cycle(project, home, plan, approvals, commit=None, limit=1):
    results, candidates = classify(project, home, plan)
    if commit is not None:
        selected, reserved = 0, set()
        for key, entry in candidates.items():
            if selected >= limit:
                break
            case = entry['case']
            if approvals.get(key) != entry['preflight_sha256']:
                continue
            if datetime.fromisoformat(entry['valid_until']) <= datetime.now(timezone.utc):
                results[key].update(status='PREFLIGHT_EXPIRED', reason='预检已过期，下一轮重新核对。')
                continue
            placement = set(case['nodes'])
            if placement & reserved:
                continue
            prior = reconcile(project, home, key, case)
            if prior:
                results[key].update(prior)
                continue
            try:
                require_full_data_use(project, case)
            except (OSError, ValueError, KeyError) as error:
                results[key].update(status='DATA_USE_BLOCKED', reason=str(error))
                continue
            outcome = dispatch(project, home, {key: entry}, commit)[key]
            results[key].update(status=outcome['state'], launch=outcome)
            if outcome['state'] == 'LAUNCHER_STARTED':
                reserved |= placement
                selected += 1
    for key, record in results.items():
        record['review_passed'] = bool(record.get('preflight_sha256') and
                                       approvals.get(key) == record['preflight_sha256'])
    return dict(schema='infiniops.slurm-training-refill/v1', observed_at=datetime.now(timezone.utc).isoformat(), entries=results)


def requested_layout(case):
    nodes = case.get('nodes')
    if (not isinstance(nodes, list) or not nodes or any(not isinstance(node, str) or not node for node in nodes)
            or len(set(nodes)) != len(nodes)):
        return {}
    layout = dict(scheduler='slurm', nodes=nodes)
    if case.get('parent'):
        layout['parent_allocation'] = case['parent']
    # This dispatcher admits whole eight-card nodes. Keep the explicit roster even
    # for planned or blocked cases whose card request has not passed admission.
    if case['cards'] == 8 * len(nodes):
        layout['cards_per_node'] = 8
    return dict(requested_nodes=len(nodes), layout=layout)


def require_full_data_use(project, case):
    data_use = case.get("data_use", {})
    authorization = data_use.get("full_scope_receipt")
    if "full_scope_review_needed" in data_use and (data_use["full_scope_review_needed"] is not False or not authorization):
        raise ValueError("The data-use review does not cover the full training dose")
    if authorization:
        receipt = under(project, authorization["path"])
        if digest(receipt) != authorization["sha256"]:
            raise ValueError("The full-dose data-use evidence changed")
        decision = read(receipt)
        frozen = decision.get("frozen_training", {})
        dose = decision.get("dose", {})
        if (decision.get("decision") != "authorized_for_requested_dose"
                or (decision.get("formal_training_authorized") is not True
                    and decision.get("internal_research_full_dose_authorized") is not True)
                or frozen.get("receipt_sha256") != case["dataset_sha256"]
                or not case.get("train_sha256") or frozen.get("manifest_sha256") != case["train_sha256"]
                or dose.get("devices") != case["cards"] or dose.get("nodes") != len(case["nodes"])
                or dose.get("optimizer_updates") != case["steps"] or dose.get("effective_batch") != case["global_batch"]
                or dose.get("sample_presentations") != case["steps"] * case["global_batch"]):
            raise ValueError("The data-use decision does not approve this frozen training input and exact dose")


def acceptance_ticket(project, home, key, case, plan_sha, approved_preflight, approval_sha, approval_end, now):
    """Validate a complete review without touching Slurm or writing an acceptance."""
    if not approval_sha or approval_end <= now:
        raise ValueError("Acceptance requires a current review of the exact plan")
    if (project / 'control/training-submission-queue/superseded' / f'{key}.json').is_file():
        raise ValueError('This queue entry already has a superseding terminal step')
    layout = requested_layout(case)
    if not case["production_inventory"] or not layout or layout["layout"].get("cards_per_node") != 8:
        raise ValueError("Acceptance requires a real full-dose training and its reviewed whole-node layout")
    require_full_data_use(project, case)
    if (home / f"{key}-intent.json").exists() or ("output" in case and
            output_started(under(project, case["output"]), case["trainer"])):
        raise ValueError("The original submission already started; reconcile it before accepting")
    entry = read(home / f"{key}-refill-preflight.json")
    proof = under(project, entry["preflight"])
    pilot = case["pilot_evidence"]
    if (entry["case"] != case or entry["preflight_sha256"] != approved_preflight
            or digest(proof) != approved_preflight or digest(under(project, pilot["path"])) != pilot["sha256"]):
        raise ValueError("Acceptance requires that the reviewed preflight and pilot still match")
    valid_until = min(approval_end, datetime.fromisoformat(entry["valid_until"]))
    if valid_until <= now:
        raise ValueError("Acceptance evidence has expired")
    recipe = json.dumps(case, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()
    return dict(acceptance_id=sha256(f"{plan_sha}:{key}".encode()).hexdigest(), stable_id=key, plan_sha256=plan_sha,
                input_sha256=case["dataset_sha256"], recipe_sha256=sha256(recipe).hexdigest(),
                preflight_sha256=approved_preflight,
                preflight_reference=proof.relative_to(project).as_posix(), pilot_sha256=pilot["sha256"],
                approval_sha256=approval_sha, valid_until=valid_until.isoformat(), **layout)


def accept_reviewed(project, home, plan, plan_sha, approvals, approval_sha, approval_end):
    """Persist verified intent without calling Slurm or reserving a device."""
    now = datetime.now(timezone.utc)
    if not approvals:
        raise ValueError("Acceptance requires a current review of the exact plan")
    results = {}
    ledger = home / "accepted"
    for key, approved_preflight in sorted(approvals.items()):
        case = plan["jobs"][key]
        validate_allocation(home, case)
        ticket = acceptance_ticket(project, home, key, case, plan_sha, approved_preflight,
                                   approval_sha, approval_end, now)
        target = ledger / f'{ticket["acceptance_id"]}.json'
        if target.exists():
            original = read(target)
            if {k: original.get(k) for k in ticket} != ticket:
                raise ValueError("A stable acceptance cannot be rebound to different evidence")
        else:
            original = dict(ticket, accepted_at=now.isoformat())
            publish(target, original)
        results[key] = original
    return dict(schema="infiniops.slurm-training-acceptance/v1", observed_at=now.isoformat(), entries=results)


def mark_reviewed_inventory(project, home, plan, plan_sha, snapshot, approvals, approval_sha, approval_end):
    now = datetime.fromisoformat(snapshot["observed_at"])
    for key, approved_preflight in approvals.items():
        outcome = snapshot["entries"][key]
        if outcome["status"] not in {"READY", "WAITING_RESOURCES"} or not outcome.get("review_passed"):
            continue
        try:
            ticket = acceptance_ticket(project, home, key, plan["jobs"][key], plan_sha, approved_preflight,
                                       approval_sha, approval_end, now)
        except (OSError, ValueError, KeyError) as error:
            outcome["acceptance_check_error"] = str(error)
            continue
        if (home / "accepted" / f'{ticket["acceptance_id"]}.json').is_file():
            outcome["acceptance_recorded"] = True
        else:
            outcome["acceptance_checked"] = True


def board_acceptance(current, plan, accepted, project, home):
    received = accepted["entries"]
    entries = [row for row in current["entries"] if row["id"] not in received]
    for key, ticket in received.items():
        case = plan["jobs"][key]
        receipt = home / "accepted" / (ticket["acceptance_id"] + ".json")
        evidence = dict(request_id=ticket["acceptance_id"], accepted_at=ticket["accepted_at"],
                        recipe_sha256=ticket["recipe_sha256"], receipt_sha256=digest(receipt),
                        evidence=receipt.relative_to(project).as_posix())
        entries.append(dict(id=key, title=case["title"], state="accepted", kind="training",
                            requested_cards=case["cards"], priority=case["priority"], **requested_layout(case),
                            acceptance=evidence, observed_at=accepted["observed_at"],
                            reason="执行器已接单，等待所需节点和原作业锁释放。"))
    return dict(current, observed_at=accepted["observed_at"], entries=entries)


def accepted_records(home, plan_sha, approvals, approval_sha):
    eligible = {}
    now = datetime.now(timezone.utc)
    for key, pin in approvals.items():
        identity = sha256(f"{plan_sha}:{key}".encode()).hexdigest()
        path = home / "accepted" / f"{identity}.json"
        if not path.is_file():
            continue
        record = read(path)
        if (record["acceptance_id"] == identity and record["plan_sha256"] == plan_sha
                and record["preflight_sha256"] == pin and record["approval_sha256"] == approval_sha
                and datetime.fromisoformat(record["valid_until"]) > now):
            eligible[key] = record
    return eligible


def inventory(plan, snapshot):
    nodes = set()
    for parent in plan['owned_parents']:
        if not re.fullmatch(r'[0-9]+', parent):
            raise ValueError('Unnumbered parent allocation in the published plan')
        live = slurm_fields(command('scontrol', 'show', 'job', '-o', parent))
        if live.get('JobState') == 'RUNNING' and live.get('UserId', '').endswith(f'({os.getuid()})'):
            nodes.update(hostnames(live['NodeList']))
    observed = datetime.fromisoformat(snapshot['observed_at'])
    ready = {key: r for key, r in snapshot['entries'].items() if r['status'] in {'READY', 'WAITING_RESOURCES'}
             and r.get('valid_until') and datetime.fromisoformat(r['valid_until']) > observed and not r.get('native')}
    production = {key: r for key, r in ready.items() if r['production_scope'] and not r.get('acceptance_recorded')}
    approved = [key for key, r in production.items() if r.get('acceptance_checked')]
    approved_waiting = [key for key, r in production.items()
                        if r.get('acceptance_checked') and r['status'] == 'WAITING_RESOURCES']
    requested_nodes = {key: requested_layout(plan['jobs'][key]).get('requested_nodes') for key in approved}
    unresolved = [key for key, count in requested_nodes.items() if count is None]
    lower_bound = sum(count for count in requested_nodes.values() if count is not None)
    target = len(nodes) * 3
    configured_target = plan.get('ready_card_target', 0)
    if type(configured_target) is not int or configured_target < 0:
        raise ValueError('Ready card target must be a nonnegative integer')
    target_cards = max(target * 8, configured_target)
    ready_cards = sum(plan['jobs'][key]['cards'] for key in approved)
    return dict(owned_nodes=len(nodes), inventory_unit='nodes', desired_ready=target,
                approved_ready=None if unresolved else lower_bound,
                approved_ready_nodes_lower_bound=lower_bound, unresolved_node_requests=unresolved,
                owned_cards=len(nodes)*8, desired_ready_cards=target_cards, approved_ready_cards=ready_cards,
                ready_card_deficit=max(0, target_cards-ready_cards),
                approved_ready_tasks=len(approved),
                ready_to_start_cards=sum(plan['jobs'][key]['cards'] for key in approved if key not in approved_waiting),
                approved_waiting_tasks=len(approved_waiting),
                approved_waiting_cards=sum(plan['jobs'][key]['cards'] for key in approved_waiting),
                pending_review=len(production) - len(approved),
                accepted_waiting_tasks=sum(bool(r.get('acceptance_recorded')) for r in ready.values()),
                verified_nonproduction=sum(r['status'] == 'READY' and not r['production_scope'] for r in ready.values()),
                deficit=None if unresolved and lower_bound < target else max(0, target - lower_bound))


def board_projection(current, plan, snapshot, approval_sha256=None, approval_end=None):
    covered = snapshot['entries']
    existing = {item['id']: item for item in current['entries']}
    projected = [item for item in current['entries'] if item['id'] not in covered]
    for key, outcome in covered.items():
        state = outcome['status']
        native = outcome.get('native')
        if native and native['state'] not in {'PENDING', 'CONFIGURING'}:
            continue
        case = plan['jobs'][key]
        row = dict(id=key, title=case['title'], requested_cards=case['cards'], priority=case['priority'],
                   **requested_layout(case))
        acceptance = existing.get(key, {}).get('acceptance')
        if native:
            row.update(state='submitted', workload_id=native['step'], reason='原生步骤已提交，等待启动。')
            if acceptance:
                row['acceptance'] = acceptance
        elif acceptance:
            row.update(state='accepted', kind='training', acceptance=acceptance,
                       observed_at=snapshot['observed_at'],
                       reason=outcome.get('reason') or '执行器已接单，等待原生步骤。')
        elif state in {'READY', 'WAITING_RESOURCES'} and outcome.get('acceptance_checked') and approval_sha256:
            row.update(state='ready', kind='training', observed_at=snapshot['observed_at'],
                       scheduler_ready=state == 'READY',
                       readiness=dict(inputs_sha256=outcome['input_sha256'], recipe_sha256=outcome['recipe_sha256'],
                                      pilot_sha256=outcome['pilot_sha256'], approval_sha256=approval_sha256,
                                      evidence=outcome['preflight_reference'], expected_result=case['goal'],
                                      max_runtime_seconds=case['minutes']*60,
                                      valid_until=min(datetime.fromisoformat(outcome['valid_until']), approval_end).isoformat()))
            if state == 'WAITING_RESOURCES':
                row['reason'] = '执行器可立即接单。' + (outcome.get('reason') or '启动需等待可兼容的 Slurm 节点。')
        elif state in {'READY', 'WAITING_RESOURCES'} and case.get('data_use', {}).get('full_scope_review_needed') is True:
            row.update(state='blocked', reason='现有数据用途只覆盖短验，完整训练范围尚待核验。')
        elif state == 'READY':
            row.update(state='planned', reason='数据和作业预检通过，待单项审核。')
        elif state in {'LAUNCHER_STARTED', 'AWAITING_NATIVE_ACCOUNTING'}:
            row.update(state='planned', reason='原提交已启动，等待 Slurm 步号。')
        elif state == 'WAITING_RESOURCES':
            row.update(state='planned', reason='等待可兼容的 Slurm 节点。')
        else:
            row.update(state='blocked', reason=outcome.get('reason') or outcome.get('launch', {}).get('reason') or state)
        projected.append(row)
    return dict(current, observed_at=snapshot['observed_at'], entries=projected)


def main():
    import fcntl

    parser = ArgumentParser(description=__doc__)
    for key in ('project', 'home', 'plan'):
        parser.add_argument(key, type=Path)
    parser.add_argument('--sha256', required=True)
    parser.add_argument('--published-commit')
    parser.add_argument('--approval', type=Path)
    parser.add_argument('--limit', type=int, default=1)
    parser.add_argument('--publish-board', action='store_true')
    parser.add_argument('--watch-seconds', type=int, default=0)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--accept-only', action='store_true')
    mode.add_argument('--consume-accepted', action='store_true')
    args = parser.parse_args()
    project, home, path = (p.resolve(strict=True) for p in (args.project, args.home, args.plan))
    if not home.is_relative_to(project) or not path.is_relative_to(home) or digest(path) != args.sha256:
        raise ValueError('Published refill request or namespace differs')
    if (args.limit < 1 or args.watch_seconds < 0 or args.published_commit is not None and args.approval is None
            or args.published_commit is not None and not re.fullmatch(r'[a-f0-9]{40}', args.published_commit)):
        raise ValueError('Submission requires an explicit review and a published commit')
    if args.accept_only and (args.approval is None or args.published_commit or args.watch_seconds):
        raise ValueError('Acceptance-only is a one-shot operation with review and without submission')
    if args.consume_accepted and (args.approval is None or not args.published_commit):
        raise ValueError('Dispatch from acceptance requires both the review and the published commit')
    plan = read(path)
    if plan['schema'] != 1 or not all(re.fullmatch(r'[a-z0-9]+(?:-[a-z0-9]+)*', k) for k in plan['jobs']):
        raise ValueError('Unknown queue schema or unsafe candidate ID')
    for name, checksum in plan['refill_files'].items():
        if digest(under(home, name)) != checksum:
            raise ValueError('Staged refill program or reservation manifest changed')
    control = project / 'control/training-submission-queue'
    control.mkdir(parents=True, exist_ok=True)
    while True:
        started = monotonic()
        approvals, approval_sha256, approval_end = {}, None, None
        if args.approval and args.approval.is_file():
            raw = args.approval.resolve(strict=True).read_bytes()
            decision = json.loads(raw)
            accepted = decision['accepted_preflight_sha256']
            if (decision['plan_sha256'] != args.sha256 or not accepted or not accepted.keys() <= plan['jobs'].keys()
                    or not all(re.fullmatch(r'[a-f0-9]{64}', pin) for pin in accepted.values())):
                raise ValueError('Approval must explicitly cover a nonempty subset of this exact published plan')
            approval_end = datetime.fromisoformat(decision['valid_until'])
            if approval_end > datetime.now(timezone.utc):
                approvals, approval_sha256 = accepted, sha256(raw).hexdigest()
        with (control / '.publisher-lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if args.accept_only:
                accepted = accept_reviewed(project, home, plan, args.sha256, approvals, approval_sha256, approval_end)
                if args.publish_board:
                    board = control / 'latest.json'
                    publish(board, board_acceptance(read(board), plan, accepted, project, home))
                print(json.dumps(accepted, ensure_ascii=False, allow_nan=False), flush=True)
                return
            tickets = accepted_records(home, args.sha256, approvals, approval_sha256)
            if args.consume_accepted:
                approvals = {key: ticket["preflight_sha256"] for key, ticket in tickets.items()}
            snapshot = cycle(project, home, plan, approvals, args.published_commit, args.limit)
            mark_reviewed_inventory(project, home, plan, args.sha256, snapshot, approvals, approval_sha256, approval_end)
            snapshot['stock'] = inventory(plan, snapshot)
            publish(home / 'latest.json', snapshot)
            if args.publish_board:
                board = control / 'latest.json'
                projected = board_projection(read(board), plan, snapshot, approval_sha256, approval_end)
                waiting = {key: ticket for key, ticket in tickets.items()
                           if snapshot["entries"][key]["status"] == "WAITING_RESOURCES"}
                if waiting:
                    projected = board_acceptance(projected, plan, dict(observed_at=snapshot["observed_at"], entries=waiting),
                                                 project, home)
                publish(board, projected)
                consolidated = stock(projected, datetime.fromisoformat(snapshot['observed_at']),
                                     snapshot['stock']['owned_cards'], plan.get('ready_card_target', 0))
                consolidated['queue_sha256'] = digest(board)
                publish(control / 'inventory.json', consolidated)
        print(json.dumps(snapshot, ensure_ascii=False, allow_nan=False), flush=True)
        if not args.watch_seconds:
            return
        sleep(max(0, args.watch_seconds - (monotonic() - started)))


if __name__ == '__main__':
    main()
