from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace

from pool_fixtures import Memory, ProfileRunner
from relaxos.elastic import ElasticPool
from relaxos.joint import BatchMonitor, JointScheduler
from relaxos.performance import PerformanceModel, Estimate


def policy():
    return SimpleNamespace(active=2, atoms=512, min_atoms=256, max_atoms=1024, ceiling=4,
                           axis='workers', reason='initial', cooldown=0)


def model():
    grid = {(p,b,'mix'): Estimate(p*b, p*b/256)
            for p in range(1,5) for b in (256,512,1024)}
    return PerformanceModel('test','mace',grid,{(2,512): Estimate(700,4)})


class RefillRunner(ProfileRunner):
    def run(self, items, config):
        result = super().run(items, config)
        result['metrics'].update(model_calls=1, atom_steps=config['max_atoms'])
        return result


class JointTests(unittest.TestCase):
    def test_pressure_recovery_at_smallest_measured_shape(self):
        with tempfile.TemporaryDirectory() as d:
            profile = model()
            profile.history = {(4, 256): Estimate(1000, 4)}
            pool = ElasticPool('test_joint:RefillRunner', Memory(), Path(d),
                               ceiling=4, performance=profile)
            pool.events = StringIO()
            items = [dict(id=str(i), natoms=32, edges=50, angles=0) for i in range(200)]
            pool._seed(items, Memory().snapshot())
            p = pool.policy
            p.observe(500, .86, False)
            self.assertEqual((p.active, p.atoms), (3, 256))
            p.observe(500, .45, False)
            pool.joint.observe(p, 500, fill=.9, refill_cost=0, tail=False, allow_worker=True,
                               headroom=10, remaining=6400, cold_seconds=0)
            self.assertIsNotNone(pool.joint.trial)

    def test_partial_dispatch_is_not_counted_as_a_trial(self):
        p = policy()
        p.atoms = 256
        j = JointScheduler(model())
        opts = dict(fill=.90, refill_cost=0, tail=False, allow_worker=True,
                    headroom=10, remaining=50000, cold_seconds=0)
        j.observe(p, 600, **opts, mean_atoms=115, constrained=True)
        self.assertEqual(p.reason, 'limited')
        self.assertEqual(j.observed, {})
        j.observe(p, 600, **opts, mean_atoms=230)
        self.assertIsNotNone(j.trial)

    def test_resource_limits_and_worker_startup_filter_trials(self):
        opts = dict(fill=.95, refill_cost=0, tail=False, allow_worker=True,
                    headroom=.01, remaining=50000, cold_seconds=0)
        p = policy()
        j = JointScheduler(model())
        j.observe(p, 700, **opts)
        self.assertEqual((p.active, p.atoms, p.reason), (2, 512, 'hold'))
        opts.update(headroom=10, cold_seconds=5000, atom_limit=512)
        j.observe(p, 700, **opts)
        self.assertEqual(p.reason, 'hold')
        opts.update(cold_seconds=0)
        j.observe(p, 700, **opts)
        self.assertEqual((p.active, p.atoms), (3, 512))
        opts.update(allow_worker=False)
        j.observe(p, 750, **opts)
        self.assertIsNone(j.trial)
        self.assertEqual(p.active, 3)

    def test_pool_uses_feedback_for_next_dispatch_and_preserves_ids(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            pool = ElasticPool('test_joint:RefillRunner', Memory(), root, ceiling=3,
                               context={'trace': str(root/'trace')}, performance=model())
            pool.cohort_batches = 2
            items = [dict(id=str(i), natoms=64, edges=150, angles=0) for i in range(160)]
            pool.run(items)
            events = [json.loads(x) for x in (root/'pool_events.jsonl').read_text().splitlines()]
            seed = next(e for e in events if e['event'] == 'profile_choice')
            self.assertEqual((seed['source'], seed['workers'], seed['atoms']), ('history', 2, 512))
            epochs = [e for e in events if e['event'] == 'epoch_done']
            self.assertEqual(epochs[0]['reason'], 'probe_refill')
            self.assertEqual(epochs[-1]['reason'], 'tail')
            rows = [json.loads(x) for x in (root/'results.jsonl').read_text().splitlines()]
            self.assertIn(2, {r['refill'] for r in rows})
            self.assertEqual(sorted(int(r['id']) for r in rows), list(range(len(items))))
            self.assertFalse(any(x.is_alive() for x in pool.processes))

    def test_weighted_fill_uses_actual_dispatch_limits(self):
        mon = BatchMonitor()
        mon.add(512, {'model_calls':2,'atom_steps':768,'refill_fraction':.2}, 3)
        mon.add(256, {'model_calls':1,'atom_steps':192,'refill_fraction':0}, 1)
        self.assertAlmostEqual(mon.fill,.75)
        self.assertAlmostEqual(mon.refill_cost,.15)
        self.assertEqual(mon.mean_atoms,320)

    def test_choose_history_but_obey_memory_and_available_work(self):
        j = JointScheduler(model())
        budget = lambda b: 1
        self.assertEqual(j.choose(4,30000,20,budget,1), (2,512))
        self.assertEqual(j.choose(4,30000,2,budget,1)[0],1)
        self.assertEqual(j.choose(4,300,20,budget,1),(1,256))
        self.assertIsNone(j.choose(4,30000,.1,budget,1))

    def test_fill_controls_axis_and_regression_rolls_back(self):
        j = JointScheduler(model())
        p = policy()
        opts = dict(fill=.5,refill_cost=0,tail=False,allow_worker=False,headroom=10,
                    remaining=50000,cold_seconds=0)
        j.observe(p,700,**opts)
        self.assertLess(p.atoms,512)
        for _ in range(2):
            j.observe(p,500,**opts)
        self.assertEqual((p.active,p.atoms),(2,512))
        self.assertEqual(p.reason,'rollback')

    def test_refill_and_tail(self):
        p = policy()
        j = JointScheduler(model())
        opts = dict(fill=.93,refill_cost=.18,tail=False,allow_worker=True,headroom=10,
                    remaining=50000,cold_seconds=0)
        j.observe(p,700,**opts)
        self.assertEqual(j.refill,2)
        self.assertEqual((p.active,p.atoms),(2,512))
        j.observe(p,740,**dict(opts,tail=True))
        self.assertEqual((p.active,p.atoms),(2,512))
        j.reset()
        self.assertEqual(j.refill,1)
        self.assertIsNone(j.trial)
