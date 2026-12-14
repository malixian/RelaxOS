"""Dynamic GPU startup alongside production, with a deterministic board reader."""
import json
import tempfile
import threading
import unittest
from multiprocessing import Pipe
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from relaxos.gpu import GPUResource
from relaxos.server import LeaseServer


class StartupCreditTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.used = 3

        def read():
            return SimpleNamespace(used=int(self.used * 2**30), total=20 * 2**30)

        # Exercise the real request handler and its lock on Windows as well as Linux.
        with patch('relaxos.server.Listener'), patch.object(LeaseServer, 'accept'), \
                patch.object(LeaseServer, 'sample'):
            self.server = LeaseServer(root/'socket', b'key', root, workers=4, limit=19,
                                      guard=1, dynamic=True, elastic=True, memory_provider=read)
        self.addCleanup(self.server.finish)
        self.gpu = GPUResource.__new__(GPUResource)
        self.gpu.manager = self.server
        self.request(0, 'register', reserved=1)
        self.assertEqual(self.request(0, 'lease', reserved=1, peak=7), 'grant')
        self.server.control[4] = 1

    def request(self, rank, operation, reserved=0, **kwargs):
        with self.server.condition:
            return self.server.handle(dict(pid=100+rank, rank=rank, reserved=reserved,
                                           allocated=0, operation=operation, **kwargs))['action']

    def test_warmup_credit_becomes_resident_without_recalibrating_in_flight(self):
        ledger = self.server.ledger
        self.assertAlmostEqual(ledger.committed, 9.25)
        self.assertTrue(self.gpu.try_reserve_startup(1, 4))
        self.assertFalse(self.gpu.try_reserve_startup(2, 3))
        self.used = 10
        self.assertEqual(self.request(1, 'register'), 'ready')
        self.assertEqual(ledger.external, 2.25)
        self.assertAlmostEqual(ledger.committed, 13.25)
        self.assertFalse(ledger.can_fit(101, 8.25, self.used))  # Real usage is still a floor.
        self.assertEqual(self.request(1, 'lease', reserved=.25, peak=3), 'grant')
        self.assertAlmostEqual(ledger.committed, 13.25)
        self.assertEqual(self.request(1, 'warm_done', reserved=1), 'ready')
        self.assertEqual(self.request(1, 'idle', reserved=1), 'ready')
        self.gpu.finish_startup(1)
        self.assertAlmostEqual(ledger.committed, 13.25)
        self.assertEqual(ledger.credits, {100: 7})
        # A second startup before the next drained barrier still pays for the first.
        self.assertFalse(self.gpu.try_reserve_startup(2, 4))
        self.assertTrue(self.gpu.try_reserve_startup(2, 3))
        self.assertAlmostEqual(ledger.committed, 16.25)
        self.gpu.finish_startup(2)
        self.assertAlmostEqual(ledger.committed, 13.25)
        self.server.control[4] = 0
        self.request(0, 'idle', reserved=2)
        self.used = 6
        self.assertAlmostEqual(self.gpu.snapshot()['committed_gib'], 6.25)
        self.assertAlmostEqual(ledger.external, 3.25)

    def test_reservation_guards_registration_and_idle_barrier(self):
        with self.assertRaises(RuntimeError):
            self.request(1, 'register')
        self.assertTrue(self.gpu.try_reserve_startup(1, 4))
        self.server.control[4] = 0
        self.request(0, 'idle', reserved=1)
        with self.assertRaises(RuntimeError):
            self.gpu.snapshot()
        with self.assertRaises(RuntimeError):
            self.request(2, 'register')
        self.gpu.finish_startup(1)  # The process failed before registering.
        self.assertEqual(self.gpu.snapshot()['committed_gib'], 3.25)
        self.assertEqual(self.request(1, 'register'), 'ready')

    def test_denials_leave_no_charge_and_never_displace_production(self):
        for rank, size in ((-1, 1), (4, 1), (1, float('nan')), (1, 0)):
            with self.assertRaises(ValueError):
                self.gpu.try_reserve_startup(rank, size)
        self.assertFalse(self.gpu.try_reserve_startup(0, 1))
        self.assertFalse(self.gpu.try_reserve_startup(1, 8))  # Outstanding credits.
        self.used = 15
        self.assertFalse(self.gpu.try_reserve_startup(1, 3))  # Physical floor.
        self.used = 3
        self.server.gate.level = 1
        self.assertFalse(self.gpu.try_reserve_startup(1, 1))
        self.server.gate.level = 0
        self.server.waiters[102] = {}
        self.assertFalse(self.gpu.try_reserve_startup(1, 1))
        self.assertEqual(self.server.ledger.committed, 9.25)
        self.assertEqual(self.server.ledger.credits, {100: 7})

    def test_disconnect_clears_rank_before_reuse(self):
        self.assertTrue(self.gpu.try_reserve_startup(1, 4))
        self.request(1, 'register')
        self.server.control[1] = 2
        with self.assertRaises(TimeoutError):
            self.gpu.wait_for_exit(1, 0)
        # Exercise the same cleanup path as a dropped socket during startup.
        with self.server.condition:
            self.server.disconnect(101)
        self.gpu.wait_for_exit(1, .1)
        self.gpu.finish_startup(1)
        self.assertEqual(self.server.ledger.committed, 9.25)
        self.assertEqual(self.server.control[1], 0)
        previous = self.server.root/'lease_stats_rank1.json'
        previous.write_text(json.dumps(dict(model_calls=1, fast_path_calls=0)))
        self.assertTrue(self.gpu.try_reserve_startup(1, 4))
        self.assertEqual(self.request(1, 'register'), 'ready')
        self.assertFalse(previous.exists())
        self.assertEqual(len(list(self.server.root.glob('lease_stats_rank1_*.json'))), 1)
        self.request(1, 'idle', reserved=1)
        self.gpu.finish_startup(1)

    def test_pressure_after_reservation_rejects_only_unstarted_work(self):
        for stage in ('register', 'lease'):
            with self.subTest(stage=stage):
                self.used = 5
                self.assertTrue(self.gpu.try_reserve_startup(1, 4))
                if stage == 'lease':
                    self.assertEqual(self.request(1, 'register'), 'ready')
                self.used = 17.5
                self.assertEqual(self.request(1, stage, peak=2), 'error')
                self.assertFalse(self.server.waiters)
                self.assertEqual(self.server.ledger.credits, {100: 7})
                with self.server.condition:
                    self.server.disconnect(101)
                self.gpu.finish_startup(1)
        self.assertEqual(self.server.counts['startup_cancellations'], 2)
        self.server.log.flush()
        events = [json.loads(line)['event'] for line in
                  (self.server.root/'lease_events.jsonl').read_text().splitlines()]
        self.assertNotIn('error', events)
        self.assertEqual(events.count('startup_cancelled'), 2)

    def test_cancelled_socket_wakes_a_blocked_topup_and_unregisters(self):
        # A duplex pipe drives the actual server thread on Windows and Unix.
        self.assertTrue(self.gpu.try_reserve_startup(1, 4))
        client, endpoint = Pipe()
        thread = threading.Thread(target=self.server.serve, args=(endpoint,), daemon=True)
        thread.start()

        def send(op, peak=2):
            client.send(dict(operation=op, rank=1, pid=101, reserved=1, allocated=1, peak=peak))

        try:
            send('register')
            self.assertTrue(client.poll(2))
            self.assertEqual(client.recv()['action'], 'ready')
            send('lease')
            self.assertTrue(client.poll(2))
            self.assertEqual(client.recv()['action'], 'grant')
            send('lease', peak=30)
            self.assertFalse(client.poll(.1))
            with self.server.condition:
                self.assertIn(101, self.server.waiters)
        finally:
            client.close()
            thread.join(2)
        self.assertFalse(thread.is_alive())
        self.gpu.wait_for_exit(1, .1)
        self.gpu.finish_startup(1)
        self.assertFalse(self.server.waiters)
        self.assertEqual(self.server.ledger.credits, {100: 7})


if __name__ == '__main__':
    unittest.main()
