"""Regression coverage for precise sampler coexistence and a retained raw holder gate."""
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import run_training80_standby_with_observer_once as refill


REQUEST = 'ab' * 16
UID = 154459


class Controller:
    def __init__(self, parent):
        self.parent = parent
        self.nodes = {f'f13r1n{i:02}' for i in range(1, refill.COUNTS[parent] + 1)}
        self.pool = self.nodes | ({refill.HOLD} if parent == '1103606' else set())
        self.step = parent + '.100'
        self.name = f'training80-long-busy-{REQUEST}-{parent}'
        self.tres = ('cpu=39,mem=9984M,node=39' if parent == '1103606'
                     else 'cpu=40,mem=10G,node=40')
        self.plan = dict(parent=parent, node='f13r1n01', observer_step=self.step, observer_request=REQUEST)
        self.extra = []
        self.state = 'RUNNING'
        self.user = str(UID)
        self.account_name = self.name
        self.observed_placement = 'observer'
        self.queue = [f'{self.step}|{self.name}|observer']

    def __call__(self, *argv):
        match argv[:3]:
            case ('scontrol', 'show', 'job'):
                return [f'JobId={self.parent} JobState=RUNNING UserId=own({UID}) NodeList=pool AllocTRES=gres/dcu=320']
            case ('scontrol', 'show', 'hostnames'):
                return sorted({'pool': self.pool, 'observer': self.nodes}[argv[3]])
            case ('scontrol', 'show', 'step'):
                n = len(self.nodes)
                return [f'StepId={self.step} Name={self.name} NodeList={self.observed_placement} Nodes={n} '
                        f'State={self.state} UserId={self.user} CPUs={n} Tasks={n} TRES={self.tres}', *self.extra]
            case ('sacct', '-nP', '-j'):
                return [f'{self.step}|{self.account_name}|RUNNING|0:0|12|observer|{self.tres}|2026-12-01T16:00:00|Unknown']
            case ('squeue', '--steps', '-h'):
                return self.queue
            case _:
                raise AssertionError(argv)

    def read(self):
        return refill.colocated(self.plan, self.nodes, run=self, uid=UID)


class CoexistenceTest(unittest.TestCase):
    def test_only_exact_observers_on_both_parent_sizes(self):
        for parent in refill.COUNTS:
            cluster = Controller(parent)
            row, = cluster.read().values()
            self.assertEqual(cluster.nodes, set(row['nodes']))
            self.assertTrue(row['queue_row_observed'])
            cluster.queue = []
            # squeue omission is recorded; the two exact authoritative rows still match.
            self.assertFalse(cluster.read()[cluster.step]['queue_row_observed'])

    def test_refuses_wrong_owner_or_step_and_any_gres(self):
        for changes in (dict(user='17'), dict(state='COMPLETED'),
                        dict(account_name='lookalike'), dict(observed_placement='pool'),
                        dict(tres='cpu=39,mem=9984M,node=39,gres/dcu=1')):
            with self.subTest(changes=changes):
                cluster = Controller('1103606')
                cluster.__dict__.update(changes)
                with self.assertRaises(ValueError):
                    cluster.read()

    def test_extra_numbered_cpu_or_gpu_and_queue_only_owner_block(self):
        for gres in ('', ',gres/dcu=8'):
            cluster = Controller('1103606')
            cluster.extra = ['StepId=1103606.900 Name=other NodeList=f13r1n01 Nodes=1 State=RUNNING '
                             f'UserId={UID} CPUs=1 Tasks=1 TRES=cpu=1,mem=1G,node=1{gres}']
            with self.assertRaises(ValueError):
                cluster.read()
        cluster = Controller('1103606')
        cluster.queue.append('1103606.900|other|f13r1n01')
        with self.assertRaises(ValueError):
            cluster.read()

    def test_replaced_or_duplicate_observer_handle_blocks(self):
        cluster = Controller('1103606')
        cluster.step = '1103606.101'
        with self.assertRaises(ValueError):
            cluster.read()
        cluster = Controller('1103606')
        cluster.extra = cluster('scontrol', 'show', 'step')
        with self.assertRaises(ValueError):
            cluster.read()

    def test_ready_is_bound_to_original_host_processes(self):
        parents = {p: [f'f{i}r1n{n:02}' for n in range(1, count + 1)]
                   for i, (p, count) in enumerate(refill.COUNTS.items(), 13)}
        labels = {p: f'training80-long-busy-{REQUEST}-{p}' for p in parents}
        processes = {p: dict(PID=i, start_ticks=i + 1) for i, p in enumerate(parents, 14)}
        stage = 'training79-driver-hour-' + REQUEST
        result = 'training80-long-busy-' + REQUEST
        base = dict(request=REQUEST, controller_PID=20, controller_start_ticks=21)
        files = {
            'ready.json': dict(base, actual_READY_steps={p: p + '.100' for p in parents},
                               processes=processes, ready_nodes=79, startup_failure=None),
            'host-intent.json': dict(base, parents=parents, labels=labels, GPU_requested=0,
                                    hard_deadline_monotonic_ns=500),
            'launch.json': dict(request=REQUEST, controller_PID=20, start_ticks=21, stage=stage, output=result,
                                no_GPU_steps_requested=True, plan={'source_SHA256': {'run_training80_busy_long_host.py': 'a'*64}}),
            '1103606.controller.json': dict(processes['1103606'], parent='1103606'),
        }
        plan = dict(observer_request=REQUEST, parent='1103606', observer_step='1103606.100',
                    ready_SHA256='b'*64, observer_intent_SHA256='c'*64, observer_launch_SHA256='d'*64,
                    observer_parent_controller_SHA256='e'*64)

        def read(path, pin):
            return json.dumps(files[path.name]).encode() if path.name in files else b'pinned source'

        calls = []
        with patch.object(refill, 'ROOT', Path('/project')), patch.object(refill, 'read', read), \
             patch.object(refill.time, 'monotonic_ns', lambda: 100):
            self.assertEqual(refill.observer_binding(plan, lambda *args: calls.append(args)), set(parents['1103606']))
            self.assertEqual([(a[0], a[1]) for a in calls], [(20, 21), (14, 15)])
            self.assertIn('--gres=none', calls[1][2])
            files['1103606.controller.json']['start_ticks'] += 1
            with self.assertRaises(ValueError):
                refill.observer_binding(plan, lambda *args: calls.append(args))


if __name__ == '__main__':
    unittest.main()
