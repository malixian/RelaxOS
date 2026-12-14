"""CPU-only checks for asynchronous MACE work and lease boundaries."""
from types import SimpleNamespace
import unittest

from relaxos.adapters.mace_runner import MACELease


class MACELeaseTests(unittest.TestCase):
    def setUp(self):
        self.events = []
        client = MACELease.__new__(MACELease)
        self.client = client
        client.control = bytearray(2)
        client.rank, client.workers = 0, 1
        client.prediction_factor = 1
        client.remaining = client.credit = client.deadline = client.saved = 0
        client.stats = dict(model_calls=0, fast_path_calls=0, lease_wait_seconds=0,
                            lease_requests=0, lease_topups=0, graph_atoms_total=0)
        stream = SimpleNamespace(synchronize=lambda: self.events.append('sync'))
        client.torch = SimpleNamespace(cuda=SimpleNamespace(
            current_stream=lambda: stream, memory_reserved=lambda: 0))
        client.save = lambda: None

        def send(op, **fields):
            self.assertFalse(client.control[1])
            self.events.append(op)
            client.control[0] = 0
            if op == 'lease':
                return dict(action='grant', credit=fields['peak'], calls=8, duration=2)
            return dict(action='ready')

        client.send = send

    def compute(self, actual=1):
        with self.client.evaluation(100, 2):
            self.assertTrue(self.client.control[1])
            self.events.append('neighbors')
            self.client.ensure_peak(actual)
            self.assertTrue(self.client.control[1])
            self.events.append('mlip')

    def test_reuse_defers_sync_until_yield_and_idle(self):
        self.compute()
        self.assertEqual(self.events[-2:], ['sync', 'warm_done'])
        self.compute()
        self.events.clear()
        self.compute()
        self.assertEqual(self.events, ['neighbors', 'mlip'])
        self.client.control[0] = 2
        self.compute()
        self.client.idle()
        self.assertEqual(self.events[2:], ['sync', 'lease', 'neighbors', 'mlip', 'sync', 'idle'])
        self.assertEqual(self.client.stats['graph_atoms_total'], 400)

    def test_growth_reacquires_before_mlip_and_errors_clear_busy(self):
        self.compute(actual=4)
        self.assertEqual(self.events[self.events.index('neighbors'):],
                         ['neighbors', 'sync', 'lease', 'mlip', 'sync', 'warm_done'])
        self.assertEqual(self.client.stats['lease_topups'], 1)
        with self.assertRaisesRegex(ValueError, 'bad graph'):
            with self.client.evaluation(100, 2):
                raise ValueError('bad graph')
        self.assertFalse(self.client.control[1])
