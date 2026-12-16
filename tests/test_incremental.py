"""Barrier-level regression tests for cached worker reuse and short peaks."""
import tempfile
import unittest
from types import SimpleNamespace

from pool_fixtures import Memory
from relaxos.elastic import ElasticPool
from relaxos.joint import resident_growth
from relaxos.standby import Standby
from test_joint import model


def worker(pid, reserved, allocated, atoms=512):
    return dict(process=SimpleNamespace(pid=pid),
                memory=dict(reserved_gib=reserved, peak_gib=60),
                last_allocated_gib=allocated, last_atoms=atoms)


class IncrementTests(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.pool = ElasticPool('pool_fixtures:ProfileRunner', Memory(), root.name,
                                ceiling=4, initial_workers=2, initial_atoms=512,
                                performance=model(), max_standby=0)
        self.pool.startup_gib = 1.
        self.pool.remaining_atoms = 50000
        self.pool.cold_seconds = 100.
        self.pool.workers = [worker(10, 20, 8), worker(11, 35, 8), worker(12, 6, 1)]
        self.snap = dict(used_gib=46.7, total_gib=80., free_budget_gib=26.,
                         residents={10:22.8, 11:21.3, 12:6.})
        self.pending = [dict(natoms=32, edges=150, angles=0)]*164

    def adjust(self, high, pressure=False, fits=True):
        return self.pool._adjust(100., self.snap, high, fits, pressure, False,
                                 self.pending, self.pool.policy.active)

    def test_matris_parked_rank_without_standby_uses_barrier_reservation(self):
        p = self.pool.policy
        p.active, p.atoms = 1, 409
        growth = self.pool._worker_increment(self.snap, 19., 53.06)
        self.assertTrue(growth['reuse_worker'])
        self.assertAlmostEqual(growth['candidate_resident_gib'], 21.3)
        self.assertAlmostEqual(growth['worker_increment_gib'], .5)
        # Idle trimming invalidates its last returned reservation.
        self.snap['residents'][11] = 0
        self.assertAlmostEqual(self.pool._worker_increment(
            self.snap, 19., 53.06)['worker_increment_gib'], 21.4)
        self.snap['residents'].pop(11)
        self.assertAlmostEqual(self.pool._worker_increment(
            self.snap, 19., 53.06)['worker_increment_gib'], 21.4)

    def test_cold_starts_and_other_workers_deficits_remain_charged(self):
        self.pool.workers.pop()
        self.snap['residents'][10] = 2.
        self.snap['residents'][11] = 30.
        growth = self.pool._worker_increment(self.snap, 10., 31.)
        self.assertFalse(growth['reuse_worker'])
        self.assertAlmostEqual(growth['active_growth_gib'], 9.)
        self.assertAlmostEqual(growth['worker_increment_gib'], 40.)

    def test_parked_worker_returns_at_a_larger_batch(self):
        self.pool.policy.atoms = 800
        for w in self.pool.workers[:2]:
            w['last_atoms'] = 800
        self.snap['residents'][12] = 5.
        growth = self.pool._worker_increment(self.snap, 2., 31.)
        self.assertAlmostEqual(growth['worker_increment_gib'], .5+5.*(800/512-1))

    def test_no_speculative_restart_during_peak_hold(self):
        self.pool.emit = lambda *args, **kwargs: None
        standby = Standby(self.pool, 1)
        standby.cost = 1.
        plan = dict(items=self.pending[:4], predicted_gib=1.)
        busy = {i:(worker(i, 1., 1.), plan, None) for i in (10,11)}
        for w, _, _ in busy.values():
            w['memory']['peak_gib'] = 1.
        for reason, expected in [('hold',3), ('hold_peak',2)]:
            self.pool.policy.reason = reason
            standby._plan(busy, self.pending, self.snap)
            self.assertEqual(standby.target, expected)

    def test_reserved_peak_and_live_allocated_are_distinct(self):
        w = worker(17, 7., 1.)
        self.assertEqual(resident_growth(w, {17:5.}, 2., 512), 0.)
        self.assertAlmostEqual(resident_growth(w, {17:.1}, 1., 512), 1.15)
        self.assertAlmostEqual(resident_growth(w, {17:5.}, 2., 640), 1.25)

    def test_measured_gib_used_for_both_axis_selection_and_admission(self):
        self.pool.worker_growth = self.pool._worker_increment(self.snap, 2, 40)
        rec = self.adjust(47.)
        self.assertEqual(self.pool.policy.reason, 'probe_workers')
        self.assertEqual(rec['growth_gib']['workers'], .5)
        self.assertAlmostEqual(rec['growth_gib']['atoms'], .25*(22.8+21.3))
        self.assertEqual(rec['proposals'][0]['extra_gib'], .5)
        self.assertEqual(self.pool.policy.active, 3)

    def test_batch_growth_requires_room_across_all_active_workers(self):
        self.snap['free_budget_gib'] = 3.
        rec = self.adjust(47., fits=False)
        self.assertGreater(rec['growth_gib']['atoms'], rec['headroom_gib'])
        self.assertEqual(self.pool.policy.reason, 'hold')

    def test_one_cooled_spike_holds_but_two_force_contraction(self):
        self.snap['used_gib'] = 62.
        self.adjust(68.71)
        p = self.pool.policy
        self.assertEqual((p.active,p.atoms,p.reason), (2,512,'hold_peak'))
        self.adjust(68.71)
        self.assertEqual((p.active,p.reason), (1,'pressure'))

    def test_sustained_or_live_pressure_has_priority(self):
        for high, used, pressure in [(68.2,65.,False), (70.5,62.,False), (68.2,62.,True)]:
            with self.subTest(high=high, used=used):
                self.pool.policy.active = 2
                self.pool.policy.pressure_level = self.pool.policy.cooldown = 0
                self.snap['used_gib'] = used
                self.adjust(high,pressure)
                self.assertEqual(self.pool.policy.reason, 'pressure')
                self.assertEqual(self.pool.policy.active, 1)
