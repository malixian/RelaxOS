"""Exercise the real CPU worker pool with one transient board-pressure event."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pool_fixtures import Memory
from relaxos.elastic import ElasticPool


class TransientPressure(Memory):
    def __init__(self):
        self.epochs = 0
        self.peak = 20

    def update_prediction(self, factor):
        # Called at the drained epoch boundary. The board is already cool at
        # the snapshot, but a short-lived peak in epoch two must still count.
        self.epochs += 1
        if self.epochs == 2:
            self.peak = 75

    def snapshot(self):
        peak, self.peak = self.peak, 20
        return dict(used_gib=20, peak_used_gib=peak, total_gib=80, committed_gib=20,
                    free_budget_gib=54, residents={}, throttles=int(self.epochs >= 2),
                    pressure_level=0)


class ElasticRecoveryTests(unittest.TestCase):
    def test_shed_then_reactivate_same_processes_above_ten(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            pool = ElasticPool('pool_fixtures:ProfileRunner', TransientPressure(), root,
                               context={'trace': str(root/'trace')}, ceiling=11,
                               initial_workers=10, initial_atoms=512)
            items = [dict(id=str(i), natoms=400, edges=1000, angles=0) for i in range(1200)]
            # Keep simulated per-worker throughput constant. Real process
            # launch, dispatch, result validation, policy and cleanup all run.
            with patch('relaxos.elastic.median', return_value=1.0):
                summary = pool.run(items)
            events = [json.loads(line) for line in (root/'pool_events.jsonl').read_text().splitlines()]
            rows = [json.loads(line) for line in (root/'results.jsonl').read_text().splitlines()]
            epochs = [event for event in events if event['event'] == 'epoch_done']
            self.assertEqual([e['active'] for e in epochs[:2]], [10, 11])
            self.assertTrue(epochs[1]['pressure'])
            self.assertLess(epochs[2]['active'], 10)
            self.assertLess(epochs[2]['atom_target'], 512)
            self.assertIn(11, [e['active'] for e in epochs[3:]])

            # Results are appended only when a cohort finishes, and epochs
            # drain completely, so partitioning by completed count is exact.
            offset = 0
            active_pids = []
            for e in epochs:
                end = offset + e['completed']
                pids = {row['pid'] for row in rows[offset:end]}
                self.assertEqual(len(pids), e['active'])
                active_pids.append(pids)
                offset = end
            self.assertTrue(active_pids[2] < active_pids[1])
            self.assertIn(active_pids[1], active_pids[3:])
            self.assertEqual(summary['workers_started'], 11)
            self.assertEqual(sorted(int(row['id']) for row in rows), list(range(len(items))))
            self.assertFalse(any(worker.is_alive() for worker in pool.processes))
