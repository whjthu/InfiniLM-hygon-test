import unittest

from reconcile_training_step_accounting import match_timeout_rows


STEP = '1194900.3077'
START = '2026-11-29T17:27:00'
END = '2026-11-29T17:28:00'
NODES = ('f12r3n09', 'f12r3n10')


def controller(node, label, start=START):
    return f'StepId={STEP} Name={label} NodeList={node} Nodes=1 StartTime={start} State=TIMEOUT'


def accounting(node, label, start=START, end=END, state='TIMEOUT'):
    return f'{STEP}|{label}|{state}|0:0|{node}|cpu=1,mem=256M,node=1|{start}|{end}'


class TestStepAccounting(unittest.TestCase):
    def check(self, readings):
        ctl = [controller(NODES[0], 'first'), controller(NODES[1], 'second', END)]
        rows = match_timeout_rows('1194900', NODES, ctl, readings)
        self.assertEqual([row['controller_rows'] for row in rows], [2, 2])
        return [(row['status'], row['terminal']) for row in rows]

    def test_shared_step_number_does_not_copy_other_node_state(self):
        self.assertEqual(self.check([accounting(NODES[1], 'second', END, 'Unknown', 'RUNNING')]),
                         [('ACCOUNTING_IDENTITY_MISMATCH', False), ('EXACT_ROW_UNCONFIRMED_TERMINAL', False)])

    def test_exact_cancelled_state_requires_end_time(self):
        self.assertEqual(self.check([accounting(NODES[0], 'first', state='CANCELLED by 0'),
                                     accounting(NODES[1], 'second', END, 'Unknown', 'CANCELLED')]),
                         [('EXACT_TERMINAL', True), ('EXACT_ROW_UNCONFIRMED_TERMINAL', False)])

    def test_same_node_and_name_with_different_start_cannot_match(self):
        self.assertEqual(self.check([accounting(NODES[0], 'first', END)]),
                         [('ACCOUNTING_IDENTITY_MISMATCH', False), ('ACCOUNTING_IDENTITY_MISMATCH', False)])

    def test_duplicate_exact_match_is_ambiguous(self):
        self.assertEqual(self.check([accounting(NODES[0], 'first')] * 2),
                         [('AMBIGUOUS_EXACT_ACCOUNTING', False), ('ACCOUNTING_IDENTITY_MISMATCH', False)])

    def test_missing_accounting_does_not_grant_terminal(self):
        self.assertEqual(self.check([]), [('ACCOUNTING_MISSING', False)] * 2)


if __name__ == '__main__':
    unittest.main()
