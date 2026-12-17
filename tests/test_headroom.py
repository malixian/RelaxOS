"""Exercise adaptive board margins with the real scheduler and CPU workers."""
from io import StringIO
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from pool_fixtures import Memory, ProfileRunner
from relaxos.elastic import ElasticPool, ElasticPolicy
from relaxos.performance import Estimate, PerformanceModel


class Underpredicted(ProfileRunner):
    def run(self, items, config):
        result = super().run(items, config)
        result['metrics']['peak_allocated_gib'] = 1.8
        return result


class BusyBoard(Memory):
    def update_prediction(self, factor):
        self.busy = True

    def snapshot(self):
        snap = super().snapshot()
        if getattr(self, 'busy', False):
            snap.update(used_gib=13., free_budget_gib=1.5)
        return snap


class RetryOnWarmup(ProfileRunner):
    def profile(self, items, config):
        return dict(peak_allocated_gib=.3, num_alloc_retries=1)


class HeadroomTests(unittest.TestCase):
    def test_probe_alloc_retries_limit_concurrent_startups(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            pool = ElasticPool('test_headroom:RetryOnWarmup', Memory(), root,
                               context={'trace': str(root/'trace')}, ceiling=4,
                               initial_workers=4, initial_atoms=128, adaptive_guard=True)
            pool.run([dict(id=str(i), natoms=60, edges=200, angles=0) for i in range(40)])
            events = [json.loads(line) for line in (root/'pool_events.jsonl').read_text().splitlines()]
            bootstrap = next(e for e in events if e['event'] == 'bootstrap_target')
            # 3 extra workers need 8.25 GiB, between 80% and 85% of the free 10 GiB.
            self.assertEqual(bootstrap['target'], 3)
            self.assertLessEqual(bootstrap['guard']['limit'], .80)

    def test_underprediction_sheds_workers_earlier_only_when_enabled(self):
        for enabled in (False, True):
            with self.subTest(adaptive=enabled), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                options = {'adaptive_guard': True} if enabled else {}
                pool = ElasticPool('test_headroom:Underpredicted', BusyBoard(), root,
                                   context={'trace': str(root/'trace')}, ceiling=2,
                                   initial_workers=2, initial_atoms=128, **options)
                items = [dict(id=str(i), natoms=60, edges=200, angles=0) for i in range(96)]
                pool.run(items)
                events = [json.loads(line) for line in (root/'pool_events.jsonl').read_text().splitlines()]
                first = next(e for e in events if e['event'] == 'epoch_done')
                self.assertEqual(first['active'], 2)
                self.assertEqual(first['next_active'], 1 if enabled else 2)
                if enabled:
                    self.assertGreater(first['guard']['undercount_gib'], 2.)
                    self.assertLess(first['guard']['limit'], .81)
                else:
                    self.assertNotIn('guard', first)
                self.assertEqual(len(pool.completed), 96)

    def test_pressure_and_cooled_spikes_reduce_margin_on_same_relative_scale(self):
        for total in (16., 80.):
            guard = ElasticPolicy(2, 512, 4, adaptive_guard=True).guard
            snap = dict(total_gib=total, used_gib=total*.50, free_budget_gib=total*.4)
            guard.update(snap, total*.50, True, 1)
            self.assertLessEqual(guard.limit, .80)
            guard.update(snap, total*.75, False, 1)
            self.assertAlmostEqual(guard.limit, .75)
            for missing in (None, 0., float('nan'), -1.):
                for _ in range(3):
                    guard.record(2., missing)
                    guard.update(snap, total*.50, False, 1)
            self.assertAlmostEqual(guard.limit, .75, msg='Missing measurements cannot justify growth')
            for _ in range(20):
                guard.record(2., 1.)
                guard.update(snap, total*.50, False, 1)
            self.assertGreater(guard.limit, .85)
            self.assertLess(guard.limit, .88)
            snap['free_budget_gib'] = .25
            self.assertEqual(guard.room(snap, total*.50), .25)

    def test_profile_choice_and_standby_both_honor_the_lower_ceiling(self):
        profile = PerformanceModel('gpu', 'mace', {(1, 256, 'mix'): Estimate(20, 3),
                                                   (2, 512, 'mix'): Estimate(50, 9)}, {})
        with tempfile.TemporaryDirectory() as folder:
            pool = ElasticPool('pool_fixtures:ProfileRunner', Memory(), folder, ceiling=2,
                               performance=profile, max_standby=1, adaptive_guard=True)
            pool.events = StringIO()
            snap = dict(used_gib=4., total_gib=16., free_budget_gib=10., residents={})
            items = [dict(natoms=32, edges=100, angles=0)]*200
            pool._seed(items, snap)
            self.assertEqual(pool.policy.active, 2)
            pool.policy.guard.record(1., 4.)
            pool.policy.guard.update(snap, 4., False, 1)
            pool._seed(items, snap)
            self.assertEqual(pool.policy.active, 1)
            worker = dict(process=SimpleNamespace(pid=1), memory=dict(reserved_gib=1., peak_gib=1.))
            plan = dict(items=items[:4], predicted_gib=.5)
            pool.standby.cost = 8.5
            pool.standby._plan({0:(worker, plan, 0)}, items, snap)
            self.assertEqual(pool.standby.target, 1)
            pool.remaining_atoms = 6400
            pool.cold_seconds = 0.
            snap['used_gib'] = 12.5
            event = pool._adjust(10., snap, 12.5, True, False, False, items, 1)
            self.assertLess(event['headroom_gib'], 0)
            self.assertEqual(pool.policy.reason, 'pressure')
