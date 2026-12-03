"""Verify admission and scheduler reconciliation without invoking Slurm."""

from pathlib import Path
from datetime import datetime, timezone
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import patch

import dispatch_domain_training_batch as batch
import slurm_training_refill as refill


class RefillTests(TestCase):
    def test_owned_current_lease_can_accept_even_with_occupied_devices(self):
        holds = {'state': 'RELEASED_BY_USER', 'nodes': ['n01']}
        parent = 'JobState=RUNNING UserId=owner(4242) EndTime=2099-01-01T00:00:00 NodeList=n01'
        state = 'NodeName=n01 State=MIXED'
        case = {'parent': '1', 'nodes': ['n01'], 'cards': 8, 'minutes': 90}
        occupied = {'State': 'RUNNING', 'TRES': 'cpu=1,gres/dcu=8,mem=224000M', 'NodeList': 'n01'}
        with (patch.object(batch.os, 'getuid', return_value=4242, create=True),
              patch.object(batch, 'read', return_value=holds),
              patch.object(batch, 'command', side_effect=[parent, state, parent, state,
                                                            parent.replace('2099-', '2000-')]) as command,
              patch.object(batch, 'hostnames', return_value={'n01'}),
              patch.object(batch, 'slurm_steps', return_value=[occupied]) as steps):
            batch.validate_allocation(Path('.'), case)
            steps.assert_not_called()
            with self.assertRaises(batch.ResourcesBusy):
                batch.admit(Path('.'), case)
            with self.assertRaisesRegex(ValueError, 'expires'):
                batch.validate_allocation(Path('.'), case)
            self.assertEqual(command.call_args_list[0].args[:4], ('env', 'TZ=UTC', 'LC_ALL=C', 'scontrol'))

    def test_consolidated_stock_excludes_busy_stale_native_and_duplicate_arms(self):
        now = datetime(2099, 1, 1, tzinfo=timezone.utc)
        proof = dict(inputs_sha256='1'*64, recipe_sha256='2'*64, pilot_sha256='3'*64,
                     approval_sha256='4'*64, evidence='proof.json', valid_until='2099-01-02T00:00:00+00:00')
        ready = dict(state='ready', kind='training', requested_cards=64, observed_at=now.isoformat(),
                     readiness=proof)
        ready_queue = dict(schema='model-playground.training-queue/v1', instance_id='hpc-review',
                           observed_at=now.isoformat(), entries=[
                               dict(ready, id='current'),
                               dict(ready, id='alternate-topology'),
                               dict(ready, id='busy', state='approved_waiting'),
                               dict(ready, id='expired', readiness=dict(proof, valid_until=now.isoformat())),
                               dict(ready, id='has-native', workload_id='1.8'),
                               dict(ready, id='already-accepted', state='accepted'),
                               dict(ready, id='preflight-only', kind='preflight')])
        result = refill.stock(ready_queue, now, 640, 2000)
        self.assertEqual(result['ready_training_ids'], ['current'])
        self.assertEqual(result['ready_card_deficit'], 1936)
        self.assertEqual(result['approved_waiting_cards'], 64)
        self.assertEqual(result['excluded'], {'alternate-topology': 'duplicate_input_and_recipe',
                                             'expired': 'expired_or_invalid_observation',
                                             'has-native': 'incomplete_or_already_handed_off'})
        self.assertEqual(refill.stock(ready_queue, now, 800, 2000)['target_ready_cards'], 2400)

    def test_pinned_denial_or_short_use_cannot_authorize_full_training(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            p = root / 'data-use.json'
            case = dict(dataset_sha256='a'*64, train_sha256='b'*64, cards=8, nodes=['one'], steps=192, global_batch=32)
            full = dict(frozen_training={'receipt_sha256': 'a'*64, 'manifest_sha256': 'b'*64},
                        dose=dict(nodes=1, devices=8, optimizer_updates=192, effective_batch=32, sample_presentations=6144))
            candidates = [dict(full, decision='held_not_authorized_for_requested_dose', formal_training_authorized=False),
                          dict(data_use_two_optimizer_updates=True, dataset_receipt_sha256='a'*64, train_sha256='b'*64,
                               formal_training_authorized=False, two_update_limit={'updates': 2, 'effective_batch': 32}),
                          dict(full, decision='authorized_for_requested_dose', internal_research_full_dose_authorized=True)]
            for i, receipt in enumerate(candidates):
                refill.publish(p, receipt)
                case['data_use'] = {'full_scope_review_needed': False,
                                    'full_scope_receipt': {'path': p.name, 'sha256': refill.digest(p)}}
                if i < 2:
                    with self.assertRaisesRegex(ValueError, 'does not approve'):
                        refill.require_full_data_use(root, case)
                else:
                    refill.require_full_data_use(root, case)
            case['global_batch'] = 64
            with self.assertRaisesRegex(ValueError, 'exact dose'):
                refill.require_full_data_use(root, case)

    def test_superseded_terminal_entry_cannot_be_scheduled_again(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / 'control/training-submission-queue/superseded'
            folder.mkdir(parents=True)
            refill.publish(folder / 'old-scope.json', {'id': 'old-scope',
                           'status': 'SUPERSEDED_BY_COMPLETED_NATIVE_STEP', 'step': '1.5',
                           'native': ['1.5|COMPLETED|0:0|00:01:42|replacement']})
            with patch.object(refill, 'accounting') as accounting:
                result = refill.reconcile(root, root, 'old-scope', {})
            accounting.assert_not_called()
            self.assertEqual(result['native'], {'step': '1.5', 'state': 'COMPLETED', 'exit_code': '0:0'})

    def test_busy_layout_still_prepares_reviewable_input_proof(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            pilot = root / 'existing-pilot.json'
            pilot.write_text('pilot evidence', encoding='utf-8')
            preflight = root / 'preflight.json'
            preflight.write_text('code and dataset independently validated', encoding='utf-8')
            case = dict(goal='Full training', priority=1, cards=8, parent='1', nodes=['n01'], minutes=90,
                        dataset_sha256='a' * 64, first_evidence='first optimizer update', production_inventory=True,
                        pilot_evidence={'path': pilot.name, 'sha256': refill.digest(pilot)})
            entry = dict(preflight=preflight.name, preflight_sha256=refill.digest(preflight),
                         valid_until='2099-01-01T00:00:00+00:00')
            calls = []
            def prepare(*args):
                calls.append('evidence')
                return entry
            def admit(*args):
                calls.append('devices')
                raise refill.ResourcesBusy('所需节点有 GPU 作业。')
            with (patch.object(refill, 'reconcile', return_value=None), patch.object(refill, 'prepare', prepare),
                  patch.object(refill, 'admit', admit)):
                status, ready = refill.classify(root, root, {'jobs': {'scope': case}})
            self.assertEqual(calls, ['evidence', 'devices'])
            self.assertEqual(status['scope']['status'], 'WAITING_RESOURCES')
            self.assertEqual(status['scope']['preflight_sha256'], entry['preflight_sha256'])
            self.assertEqual(ready, {})
            with (patch.object(refill, 'reconcile', return_value=None),
                  patch.object(refill, 'prepare', return_value=entry),
                  patch.object(refill, 'admit', side_effect=ValueError('The allocation has expired'))):
                denied, _ = refill.classify(root, root, {'jobs': {'scope': case}})
            self.assertEqual(denied['scope']['status'], 'ADMISSION_FAILED')

    def test_review_is_bound_to_preflight_and_recheck_runs_before_submission(self):
        entry = {'case': {'nodes': ['n01']}, 'preflight_sha256': 'proof',
                 'valid_until': '2099-01-01T00:00:00+00:00'}
        results = {'example': {'status': 'READY', 'preflight_sha256': 'proof'}}
        plan = {'jobs': {'example': entry['case']}}
        with (patch.object(refill, 'classify', return_value=(results, {'example': entry})),
              patch.object(refill, 'dispatch') as dispatch,
              patch.object(refill, 'reconcile', return_value=None) as reconcile):
            refill.cycle(Path('.'), Path('.'), plan, {'example': 'old-proof'}, 'commit')
            dispatch.assert_not_called()
            reconcile.assert_not_called()
            reconcile.return_value = dict(status='NATIVE_OBSERVED', native={'step': '4.5', 'state': 'RUNNING'})
            result = refill.cycle(Path('.'), Path('.'), plan, {'example': 'proof'}, 'commit')
            self.assertEqual(result['entries']['example']['native']['step'], '4.5')
            dispatch.assert_not_called()

    def test_projection_preserves_other_entries_and_drops_native_running(self):
        pending = {'id': 'other', 'state': 'blocked'}
        plan = {'jobs': {'scope': dict(title='Scope', cards=64, priority=1, parent='1',
                                      nodes=[f'n{i}' for i in range(8)])}}
        current = {'entries': [pending, {'id': 'scope', 'state': 'planned'}]}
        snapshot = {'observed_at': 'now', 'entries': {'scope': {
            'status': 'NATIVE_OBSERVED', 'native': {'step': '1.2', 'state': 'RUNNING'}}}}
        self.assertEqual(refill.board_projection(current, plan, snapshot)['entries'], [pending])
        snapshot['entries']['scope']['native']['state'] = 'PENDING'
        entries = refill.board_projection(current, plan, snapshot)['entries']
        self.assertEqual(entries[1]['workload_id'], '1.2')
        self.assertEqual(entries[1]['state'], 'submitted')
        self.assertEqual(entries[1]['requested_nodes'], 8)
        self.assertEqual(entries[1]['layout']['cards_per_node'], 8)
        self.assertEqual(entries[1]['layout']['parent_allocation'], '1')

    def test_ready_requires_approval_and_emits_four_pins(self):
        case = dict(title='Scope', cards=64, priority=1, minutes=90, goal='Goal',
                    production_inventory=True, nodes=[f'n{i}' for i in range(8)])
        proof = dict(status='WAITING_RESOURCES', review_passed=True, acceptance_checked=True, input_sha256='1'*64, recipe_sha256='2'*64,
                     pilot_sha256='3'*64, preflight_reference='results/proof.json',
                     valid_until='2099-01-01T00:00:00+00:00')
        snapshot = dict(observed_at='now', entries={'scope': proof})
        plan = dict(jobs={'scope': case})
        base = dict(entries=[])
        self.assertEqual(refill.board_projection(base, plan, snapshot)['entries'][0]['state'], 'planned')
        expiry = datetime(2098, 1, 1, tzinfo=timezone.utc)
        verified, = refill.board_projection(base, plan, snapshot, '4'*64, expiry)['entries']
        self.assertEqual(verified['state'], 'ready')
        self.assertIs(verified['scheduler_ready'], False)
        self.assertEqual(verified['requested_nodes'], 8)
        self.assertEqual(verified['readiness']['approval_sha256'], '4'*64)
        self.assertEqual(verified['readiness']['valid_until'], expiry.isoformat())
        proof['status'] = 'READY'
        ready, = refill.board_projection(base, plan, snapshot, '4'*64, expiry)['entries']
        self.assertEqual(ready['state'], 'ready')
        self.assertIs(ready['scheduler_ready'], True)
        self.assertEqual(ready['readiness'], verified['readiness'])

    def test_inventory_counts_required_nodes_and_excludes_pilots_running_and_expired_jobs(self):
        names = {'small': 8, 'large': 47, 'pilot': 16, 'running': 32, 'expired': 8, 'review': 2}
        plan = {'owned_parents': ['1'], 'jobs': {
            key: {'nodes': [f'n{i}' for i in range(count)], 'cards': count * 8} for key, count in names.items()},
                'ready_card_target': 2000}
        entries = {key: {'status': 'READY', 'valid_until': '2099-01-02T00:00:00+00:00',
                         'production_scope': key != 'pilot', 'review_passed': key != 'review',
                         'acceptance_checked': key not in {'pilot', 'review'}} for key in names}
        entries['large']['status'] = 'WAITING_RESOURCES'
        entries['running']['native'] = {'step': '1.4', 'state': 'RUNNING'}
        entries['expired']['valid_until'] = '2098-12-01T00:00:00+00:00'
        snapshot = dict(observed_at='2099-01-01T00:00:00+00:00', entries=entries)
        job = 'JobState=RUNNING UserId=owner(4242) NodeList=group'
        with (patch.object(refill.os, 'getuid', return_value=4242, create=True),
              patch.object(refill, 'command', return_value=job),
              patch.object(refill, 'hostnames', return_value={f'n{i}' for i in range(80)})):
            counts = refill.inventory(plan, snapshot)
        self.assertEqual(counts['desired_ready'], 240)
        self.assertEqual(counts['approved_ready'], 55)
        self.assertEqual(counts['approved_ready_tasks'], 2)
        self.assertEqual(counts['ready_to_start_cards'], 64)
        self.assertEqual(counts['approved_waiting_tasks'], 1)
        self.assertEqual(counts['approved_waiting_cards'], 376)
        self.assertEqual(counts['deficit'], 185)
        self.assertEqual(counts['desired_ready_cards'], 2000)
        self.assertEqual(counts['approved_ready_cards'], 440)
        self.assertEqual(counts['ready_card_deficit'], 1560)
        self.assertEqual(counts['verified_nonproduction'], 1)

    def test_accept_twice_without_slurm_then_launch_only_after_resource_release(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            home = root / "queue"
            home.mkdir()
            pilot, preflight = root / "pilot.json", root / "preflight.json"
            pilot.write_text("pilot", encoding="utf-8")
            preflight.write_text("original verification", encoding="utf-8")
            case = dict(production_inventory=True, parent="1", cards=8, nodes=["n01"], title="A real plan",
                        goal="Train the real model", priority=1, minutes=90,
                        dataset_sha256="1"*64, pilot_evidence=dict(path="pilot.json", sha256=refill.digest(pilot)))
            entry = dict(case=case, preflight="preflight.json", preflight_sha256=refill.digest(preflight),
                         valid_until="2099-01-01T00:00:00+00:00")
            refill.publish(home / "job-refill-preflight.json", entry)
            plan, approvals = dict(jobs=dict(job=case)), dict(job=entry["preflight_sha256"])
            expiry = datetime(2098, 1, 1, tzinfo=timezone.utc)
            with (patch.object(refill, "command") as scheduler, patch.object(refill, "admit") as admit,
                  patch.object(refill, "validate_allocation") as validate_allocation,
                  patch.object(refill, "dispatch") as dispatch):
                snapshot = {'observed_at': '2097-01-01T00:00:00+00:00', 'entries': {'job': {
                    'status': 'WAITING_RESOURCES', 'review_passed': True}}}
                refill.mark_reviewed_inventory(root, home, plan, 'p'*64, snapshot, approvals, 'a'*64, expiry)
                self.assertTrue(snapshot['entries']['job']['acceptance_checked'])
                self.assertFalse((home / 'accepted').exists())
                one = refill.accept_reviewed(root, home, plan, "p"*64, approvals, "a"*64, expiry)
                two = refill.accept_reviewed(root, home, plan, "p"*64, approvals, "a"*64, expiry)
                self.assertEqual(one["entries"], two["entries"])
                self.assertEqual(validate_allocation.call_count, 2)
                del snapshot['entries']['job']['acceptance_checked']
                refill.mark_reviewed_inventory(root, home, plan, 'p'*64, snapshot, approvals, 'a'*64, expiry)
                self.assertNotIn('acceptance_checked', snapshot['entries']['job'])
                self.assertEqual(len(list((home / "accepted").glob("*.json"))), 1)
                waiting, = refill.board_acceptance(dict(entries=[]), plan, two, root, home)["entries"]
                self.assertEqual(waiting["state"], "accepted")
                self.assertEqual(waiting["requested_nodes"], 1)
                self.assertEqual(waiting["acceptance"]["request_id"], one["entries"]["job"]["acceptance_id"])
                self.assertEqual(waiting["acceptance"]["receipt_sha256"], refill.digest(root / waiting["acceptance"]["evidence"]))
                self.assertNotIn("workload_id", waiting)
                scheduler.assert_not_called()
                admit.assert_not_called()
                dispatch.assert_not_called()
                case['data_use'] = {'full_scope_review_needed': True}
                outcome = {'status': 'WAITING_RESOURCES', 'review_passed': True}
                blocked = {'observed_at': '2097-01-01T00:00:00+00:00', 'entries': {'job': outcome}}
                refill.mark_reviewed_inventory(root, home, plan, 'p'*64, blocked, approvals, 'a'*64, expiry)
                self.assertNotIn('acceptance_checked', outcome)
                self.assertEqual(refill.board_projection({'entries': []}, plan, blocked, 'a'*64, expiry)['entries'][0]['state'], 'blocked')
                del case['data_use']
            tickets = refill.accepted_records(home, "p"*64, approvals, "a"*64)
            approved = {key: ticket["preflight_sha256"] for key, ticket in tickets.items()}
            ready = dict(status="READY", preflight_sha256=entry["preflight_sha256"])
            cases = [({"job": dict(status="WAITING_RESOURCES")}, {}), ({"job": ready}, {"job": entry}),
                     ({"job": ready}, {"job": entry})]
            with (patch.object(refill, "classify", side_effect=cases),
                  patch.object(refill, "reconcile", side_effect=[None, {"status": "NATIVE_OBSERVED",
                                                                      "native": {"step": "1.2", "state": "RUNNING"}}]),
                  patch.object(refill, "dispatch", return_value={"job": {"state": "LAUNCHER_STARTED"}}) as dispatch):
                refill.cycle(root, home, plan, approved, "commit")
                dispatch.assert_not_called()
                refill.cycle(root, home, plan, approved, "commit")
                refill.cycle(root, home, plan, approved, "commit")
                dispatch.assert_called_once()

if __name__ == '__main__':
    main()
