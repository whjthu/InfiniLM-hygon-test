"""Verify admission and scheduler reconciliation without invoking Slurm."""

from pathlib import Path
from datetime import datetime, timezone
from unittest import TestCase, main
from unittest.mock import patch

import slurm_training_refill as refill


class RefillTests(TestCase):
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
        proof = dict(status='READY', review_passed=True, input_sha256='1'*64, recipe_sha256='2'*64,
                     pilot_sha256='3'*64, preflight_reference='results/proof.json',
                     valid_until='2099-01-01T00:00:00+00:00')
        snapshot = dict(observed_at='now', entries={'scope': proof})
        plan = dict(jobs={'scope': case})
        base = dict(entries=[])
        self.assertEqual(refill.board_projection(base, plan, snapshot)['entries'][0]['state'], 'planned')
        expiry = datetime(2098, 1, 1, tzinfo=timezone.utc)
        verified, = refill.board_projection(base, plan, snapshot, '4'*64, expiry)['entries']
        self.assertEqual(verified['state'], 'ready')
        self.assertEqual(verified['requested_nodes'], 8)
        self.assertEqual(verified['readiness']['approval_sha256'], '4'*64)
        self.assertEqual(verified['readiness']['valid_until'], expiry.isoformat())

    def test_inventory_counts_required_nodes_and_excludes_pilots_running_and_expired_jobs(self):
        names = {'small': 8, 'large': 47, 'pilot': 16, 'running': 32, 'expired': 8, 'review': 2}
        plan = {'owned_parents': ['1'], 'jobs': {
            key: {'nodes': [f'n{i}' for i in range(count)], 'cards': count * 8} for key, count in names.items()}}
        entries = {key: {'status': 'READY', 'valid_until': '2099-01-02T00:00:00+00:00',
                         'production_scope': key != 'pilot', 'review_passed': key != 'review'} for key in names}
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
        self.assertEqual(counts['deficit'], 185)
        self.assertEqual(counts['verified_nonproduction'], 1)

if __name__ == '__main__':
    main()
