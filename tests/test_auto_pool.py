import json
import tempfile
import unittest
from pathlib import Path

from pool_fixtures import Memory, ProfileRunner
from test_profiles import device
from relaxos.profiles import ProfileStore, identity


class Meter(ProfileRunner):
    """A CPU workload with disposable profiling and real process/pipe traffic."""

    def profile(self, items, config):
        self.event('profile', steps=config['_profile_steps'])
        return dict(atom_steps=sum(x['natoms'] for x in items)*config['_profile_steps'],
                    peak_allocated_gib=.9, model_calls=config['_profile_steps'])

    def run(self, items, config):
        result = super().run(items,config)
        result['metrics'].update(atom_steps=sum(x['natoms'] for x in items), model_calls=4)
        return result


class LargeCacheMeter(Meter):
    """A large single-worker probe leaves reserved blocks on its owner only."""
    def profile(self, items, config):
        self.peak = 8 if config['max_atoms']==2048 else 1
        return super().profile(items,config)

    def memory(self):
        return dict(reserved_gib=getattr(self,'peak',1), peak_gib=getattr(self,'peak',1))


class AutoTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.store=ProfileStore(self.root/'profiles',identity(device(),'chgnet',None))
        self.items=[dict(id=str(i),natoms=64,edges=450,angles=0) for i in range(72)]

    def launch(self, name, refresh=False, memory=None, runner='Meter'):
        from relaxos.automatic import AutoPool
        pool=AutoPool('test_auto_pool:'+runner,memory or Memory(),self.root/name,
                      context={'trace':str(self.root/'trace')},ceiling=2,
                      store=self.store, refresh=refresh, start_method='spawn')
        pool.cohort_batches=2
        result=pool.run(self.items)
        self.assertEqual(result['completed'],len(self.items))
        def read(file):
            return [json.loads(x)for x in (self.root/name/file).read_text().splitlines()]
        rows=read('results.jsonl')
        self.assertCountEqual((r['id'] for r in rows),(r['id'] for r in self.items))
        return read('pool_events.jsonl')

    def test_cold_calibration_then_warm_hit_and_refresh(self):
        cold=self.launch('cold')
        points=[e for e in cold if e['event']=='calibration_point']
        self.assertEqual(points[0]['workers'],1)
        self.assertEqual(max(x['workers']for x in points),2)
        self.assertGreater(len(set(x['atoms']for x in points)),1)
        self.assertTrue(all(e['rate']>0 and e['peak']>0 for e in points))
        self.assertTrue(self.store.path.exists())
        self.assertTrue(any(e['event']=='profile_choice' for e in cold))
        warm=self.launch('warm')
        self.assertTrue(any(e['event']=='profile_hit'for e in warm))
        self.assertFalse(any(e['event']=='calibration_point' for e in warm))
        self.assertTrue(any(e['event']=='calibration_point'for e in self.launch('refresh',True)))

    def test_sparse_small_batch_still_probes_larger_concurrent_batches(self):
        for x in self.items:
            x['natoms'] = 144
        points = {(e['workers'],e['atoms']) for e in self.launch('sparse')
                  if e['event']=='calibration_point'}
        self.assertNotIn((2,256),points)
        self.assertIn((2,512),points)

    def test_input_limited_grid_is_not_reused_for_larger_supply(self):
        for x in self.items:
            x['natoms'] = 64
        self.items[1]['natoms'] = 2048
        self.launch('partial')
        self.assertIsNone(self.store.load(2))
        self.assertIsNotNone(self.store.load(1))

    def test_measured_intermediate_config_can_seed_a_new_run(self):
        from relaxos.performance import Estimate
        self.store.save({(1,512):Estimate(300,3),(2,512):Estimate(500,5),
                         (1,1024):Estimate(400,4),(2,1024):Estimate(550,6)},2,1)
        self.store.update([dict(p=2,b=640,rate=660,peak=5)],1)
        choice = next(e for e in self.launch('feedback') if e['event']=='profile_choice')
        self.assertEqual((choice['workers'],choice['atoms'],choice['source']),(2,640,'history'))

    def test_short_inventory_ranks_only_launchable_configurations(self):
        from relaxos.performance import Estimate
        self.store.save({(2,2048):Estimate(20000,6), (2,512):Estimate(4000,5)},2,1)
        events=self.launch('limited')
        choice=next(e for e in events if e['event']=='profile_choice')
        self.assertEqual((choice['workers'],choice['atoms']),(2,512))
        self.assertEqual(next(e for e in events if e['event']=='bootstrap_target')['target'],2)

    def test_hot_worker_credit_is_bounded_per_process(self):
        from relaxos.automatic import AutoPool
        from types import SimpleNamespace
        p=AutoPool('unused',Memory(),self.root/'task',store=self.store,ceiling=4)
        p.workers=[dict(process=SimpleNamespace(pid=i)) for i in range(3)]
        self.assertEqual(p._startup_capacity(4, 2., 3., {1:10.,2:1.}),3)
        self.assertEqual(p._startup_capacity(4, 2., 3., {1:10.}),2)
        self.assertEqual(p._startup_capacity(4, 7., 3., {}),3)

    def test_large_probe_reservation_not_charged_to_new_small_probes(self):
        events = self.launch('cached',runner='LargeCacheMeter')
        points = {(e['workers'],e['atoms']) for e in events if e['event']=='calibration_point'}
        self.assertIn((1,2048),points)
        self.assertIn((2,256),points)

    def test_budget_stops_before_more_initializations(self):
        class Tight(Memory):
            def snapshot(self):
                return dict(super().snapshot(),free_budget_gib=1.2)
        self.items=self.items[:10]
        for x in self.items:
            x['natoms']=100
        events=self.launch('tight',memory=Tight())
        self.assertEqual(sum(e['event']=='ready'for e in events),1)

    def test_insufficient_budget_leaves_no_fake_measurement(self):
        class Full(Memory):
            def snapshot(self):
                return dict(super().snapshot(),free_budget_gib=.01)
        with self.assertRaisesRegex(RuntimeError,'budget'):
            self.launch('failed', memory=Full())
        self.assertFalse(self.store.path.exists())

    def test_probe_never_uses_partial_waves_as_full_group_measurements(self):
        from relaxos.automatic import observations
        records=[dict(event='epoch_done',active=2,atom_target=512,rate=530,remaining=33,
                      limited=False,pressure=False,refill=1,reason='hold',
                      memory=dict(used_gib=5,peak_used_gib=9))]
        for changes in [dict(pressure=True),dict(remaining=0),dict(limited=True),
                        dict(reason='tail'),dict(refill=4)]:
            records.append({**records[0],**changes})
        self.assertEqual(observations(records),[dict(p=2,b=512,rate=530,peak=9)])
