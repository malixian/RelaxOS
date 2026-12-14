"""Exercise asynchronous startup using real processes and deterministic IPC."""
import json
import os
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest

from relaxos.elastic import ElasticPool
from relaxos.run_mace import model_cache
from relaxos.standby import standby_target


class Probe:
    def __init__(self, context):
        self.context = context
        self.rank = context['rank']
        self.marker = Path(context['marker'])

    def memory(self):
        return dict(reserved_gib=.5, peak_gib=1.)

    def profile(self, items, config):
        if self.rank:
            if self.context.get('fail'):
                raise RuntimeError('speculative profile failed')
            if self.context.get('temporary_pressure') and not self.marker.exists():
                self.marker.touch()
                raise RuntimeError('Background startup cancelled: GPU memory pressure')
            self.marker.touch()
        return {}

    def run(self, items, config):
        if '_profile_steps' in config:
            raise RuntimeError('Contaminated production batch')
        if items[0]['id'] == '0' and self.context.get('handshake'):
            end = time.monotonic() + 5
            while not self.marker.exists():
                if time.monotonic() > end:
                    raise RuntimeError('Warmup did not overlap production')
                time.sleep(.005)
            time.sleep(.05)
        return dict(rows=[dict(id=x['id'], pid=os.getpid()) for x in items])

    def close(self):
        pass


class Resource:
    def __init__(self, deny=False, pressure=False):
        self.reserved = None
        self.deny = deny
        self.pressure = pressure
        self.exits = []
        self.epochs = 0
        self.requests = []

    def environment(self, rank):
        return {}

    def try_reserve_startup(self, rank, gib):
        if self.reserved is not None:
            raise RuntimeError('Overlapping starts')
        self.requests.append(rank)
        if self.deny:
            return False
        self.reserved = rank
        return True

    def finish_startup(self, rank):
        if rank != self.reserved:
            raise RuntimeError('Reservation mismatch')
        self.reserved = None

    def snapshot(self):
        if self.reserved is not None:
            raise RuntimeError('Unsafe calibration while starting')
        return dict(used_gib=5, total_gib=80, free_budget_gib=65, residents={},
                    peak_used_gib=76 if self.pressure and self.epochs == 1 else 5)

    def update_prediction(self, factor):
        self.epochs += 1

    def wait_for_exit(self, rank, timeout):
        self.exits.append(rank)


class StandbyTests(unittest.TestCase):
    def test_sizing_bounds(self):
        args = dict(limit=2, active=10, available_slots=6, remaining=6500, issued=1700,
                    headroom=22, cost=6, wave_seconds=58, startup_seconds=16)
        for expected, overrides in [(2, {}), (1, dict(headroom=8)), (0, dict(remaining=60)),
                                     (1, dict(available_slots=1)), (0, dict(headroom=4)),
                                     (0, dict(wave_seconds=10)), (1, dict(wave_seconds=None)),
                                     (1, dict(remaining=1700))]:
            self.assertEqual(standby_target(**{**args, **overrides}), expected)

    def test_high_peak_of_one_worker_is_not_charged_to_everyone(self):
        pool = self.make(Resource())
        pool.policy.active, pool.policy.ceiling = 11, 16
        # A mixed-reservation wave with one historical outlier. Forecasting
        # 5.28 GiB for all 11 slots would suppress both eligible warm starts.
        pool.reservation = 5.28
        planner = pool.standby
        planner.cost, planner.wave_seconds, planner.startup_seconds = 7.83, 75., 16.
        pool.emit = lambda *args, **kwargs: None
        snapshot = dict(used_gib=40.2, total_gib=79.65, free_budget_gib=33., residents={})
        busy = {}
        for rank in range(11):
            mem = 5.28 if rank == 0 else .41 if rank == 10 else 2.75
            worker = dict(memory=dict(reserved_gib=mem, peak_gib=mem),
                          process=SimpleNamespace(pid=rank))
            busy[rank] = (worker, dict(items=range(160), predicted_gib=1.97), 0)
        pool.workers = [w for w, _, _ in busy.values()]
        planner._plan(busy, range(6500), snapshot)
        self.assertEqual(planner.target, 13)
        snapshot['free_budget_gib'] = 8.
        planner._plan(busy, range(6500), snapshot)
        self.assertEqual(planner.target, 11)

    def test_private_cache_lifetime(self):
        with model_cache(False) as directory:
            self.assertIsNone(directory)
        with model_cache(True) as directory:
            path = Path(directory)
            if os.name == 'posix':
                self.assertFalse(path.stat().st_mode & 0o077)
            (path / 'example').write_text('test')
        self.assertFalse(path.exists())

    def make(self, resource, **context):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.pool = ElasticPool('test_standby:Probe', resource, root,
                                context=dict(marker=str(root/'warm'), **context),
                                ceiling=2, initial_workers=1, initial_atoms=100,
                                max_standby=2, timeout=10)
        self.items = [dict(id=str(i), natoms=100, edges=600, angles=0) for i in range(80)]
        return self.pool

    def records(self, filename='pool_events.jsonl'):
        return [json.loads(x) for x in (self.pool.root/filename).read_text().splitlines()]

    def test_promotion_reuses_warm_pid_and_preserves_coverage(self):
        resource = Resource()
        pool = self.make(resource, handshake=True)
        pool.run(self.items)
        events = self.records()
        names = [x['event'] for x in events]
        self.assertLess(names.index('dispatch'), names.index('standby_start'))
        self.assertLess(names.index('standby_ready'), names.index('cohort_done'))
        hot = next(x for x in events if x['event']=='standby_promoted')
        rows = self.records('results.jsonl')
        self.assertEqual({x['pid'] for x in rows if x['worker_rank']==1}, {hot['pid']})
        self.assertEqual(sorted(int(x['id']) for x in rows), list(range(80)))
        self.assertEqual(resource.requests, [1])
        self.assertIsNone(resource.reserved)
        self.assertFalse(any(p.is_alive() for p in pool.processes))

    def test_denied_start_does_not_become_synchronous(self):
        resource = Resource(deny=True)
        summary = self.make(resource).run(self.items)
        self.assertTrue(resource.requests)
        self.assertEqual(summary['workers_started'], 1)
        self.assertEqual(summary['completed'], 80)

    def test_short_tail_skips_startup(self):
        resource = Resource()
        summary = self.make(resource).run(self.items[:16])
        self.assertFalse(resource.requests)
        self.assertEqual(summary['workers_started'], 1)

    def test_cancelled_startup_can_retry_next_wave(self):
        resource = Resource()
        pool = self.make(resource, temporary_pressure=True, handshake=True)
        summary = pool.run(self.items)
        names = [x['event'] for x in self.records()]
        self.assertEqual(resource.requests, [1, 1])
        self.assertEqual(names.count('standby_cancelled'), 1)
        self.assertEqual(names.count('standby_promoted'), 1)
        self.assertEqual(summary['completed'], 80)
        self.assertEqual(summary['workers_started'], 3)
        self.assertFalse(any(p.is_alive() for p in pool.processes))

    def test_unrelated_production_failure_propagates(self):
        resource = Resource()
        pool = self.make(resource)
        from unittest.mock import patch
        with patch.object(pool, '_save_result', side_effect=RuntimeError('cohort failed')):
            with self.assertRaisesRegex(RuntimeError, 'cohort failed'):
                pool.run(self.items)
        self.assertIsNone(resource.reserved)
        self.assertFalse(any(p.is_alive() for p in pool.processes))

    def test_pressure_retires_only_speculative_worker(self):
        resource = Resource(pressure=True)
        summary = self.make(resource, handshake=True).run(self.items)
        self.assertIn(1, resource.exits)
        self.assertEqual(summary['completed'], 80)
        self.assertFalse(any(p.is_alive() for p in self.pool.processes))

    def test_failure_releases_reservation_and_processes(self):
        resource = Resource()
        pool = self.make(resource, fail=True)
        summary = pool.run(self.items)
        self.assertEqual(summary['completed'], len(self.items))
        failure, = [x for x in self.records() if x['event'] == 'standby_failed']
        self.assertIn('speculative profile failed', failure['error'])
        self.assertIsNone(resource.reserved)
        self.assertEqual(resource.exits, [1])
        self.assertFalse(any(p.is_alive() for p in pool.processes))
