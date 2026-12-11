import json
import multiprocessing
import tempfile
import unittest
from pathlib import Path

from relaxos.pool import AdaptivePool
from pool_fixtures import Memory


class PoolTests(unittest.TestCase):
    def items(self, count):
        return [dict(id=str(i), path=str(i), natoms=100, edges=1000, angles=3000)
                for i in range(count)]

    def test_serial_initialization_persistent_reuse_and_complete_results(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pool = AdaptivePool('pool_fixtures:Runner', Memory(), root,
                                context=dict(trace=str(root/'trace'),idle_handshake=True), ceiling=2)
            summary = pool.run(self.items(40))
            rows = [json.loads(x) for x in (root/'results.jsonl').read_text().splitlines()]
            events = [json.loads(x) for x in (root/'trace').read_text().splitlines()]
            init = [x['event'] for x in events if x['event'].startswith('init_')]
            self.assertEqual(init, ['init_start', 'init_end', 'init_start', 'init_end'])
            self.assertEqual({x['id'] for x in rows}, {str(i) for i in range(40)})
            self.assertEqual(len(rows), 40)
            self.assertTrue(any(x['calls'] > 1 for x in rows))
            self.assertTrue(any(x['refill'] > 1 for x in rows))
            self.assertEqual(summary['completed'], 40)
            scheduling=[json.loads(x) for x in (root/'pool_events.jsonl').read_text().splitlines()]
            first=next(x for x in scheduling if x['event']=='dispatch')
            self.assertGreater(first['max_atoms'],100)
            self.assertFalse(any(p.is_alive() for p in pool.processes))

    def test_failed_worker_is_reaped_and_completed_output_is_retained(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            items = self.items(16)
            items[8]['id'] = 'fail'
            pool = AdaptivePool('pool_fixtures:Runner', Memory(), root,
                                context=dict(trace=str(root/'trace')), ceiling=1)
            with self.assertRaisesRegex(RuntimeError, 'intentional task failure'):
                pool.run(items)
            self.assertTrue((root/'results.jsonl').read_text())
            self.assertFalse(any(p.is_alive() for p in pool.processes))
            self.assertEqual(json.loads((root/'pool_summary.json').read_text())['status'], 'failed')

    def test_missing_results_fail_instead_of_silently_dropping_inputs(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            pool=AdaptivePool('pool_fixtures:Runner', Memory(), root,
                              context=dict(trace=str(root/'trace'), missing_result=True), ceiling=1)
            with self.assertRaisesRegex(RuntimeError, 'coverage'):
                pool.run(self.items(5))
            self.assertFalse(any(p.is_alive() for p in pool.processes))

    def test_initialization_failure_reaps_child(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            pool=AdaptivePool('pool_fixtures:Runner', Memory(), root,
                              context=dict(trace=str(root/'trace'), fail_init=True))
            with self.assertRaisesRegex(RuntimeError, 'initialization failure'):
                pool.run(self.items(5))
            self.assertFalse(any(p.is_alive() for p in pool.processes))

    def test_duplicate_ids_are_rejected_before_launch(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            pool=AdaptivePool('pool_fixtures:Runner', Memory(), root)
            with self.assertRaises(ValueError):pool.run(self.items(1)*2)
            self.assertEqual(pool.processes, [])

    def test_tail_is_shared_instead_of_leaving_new_worker_unused(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            items=self.items(60)
            for item in items[18:]:
                item.update(natoms=1,edges=10,angles=30)
            pool=AdaptivePool('pool_fixtures:Runner',Memory(),root,
                              context=dict(trace=str(root/'trace')),ceiling=2)
            summary=pool.run(items)
            rows=[json.loads(x) for x in (root/'results.jsonl').read_text().splitlines()]
            self.assertEqual(summary['workers_started'],2)
            self.assertEqual(len({x['pid'] for x in rows}),2)


if __name__ == '__main__':
    unittest.main()
