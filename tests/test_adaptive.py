import math
import unittest
import itertools

from relaxos.adaptive import GraphCost, RefillPolicy, PoolPolicy, plan_cohort, bootstrap_capacity,forecast_cohort_peak


class AdaptiveTests(unittest.TestCase):
    def test_stale_wave_observations_do_not_compound(self):
        model = GraphCost()
        for _ in range(10):
            model.observe(4, 5, dispatch_factor=1)
        self.assertEqual(model.factor, 1.25)
        model.observe(5, 6, dispatch_factor=1.25)
        self.assertEqual(model.factor, 1.5)
        model.observe(4, 5, dispatch_factor=1)
        self.assertEqual(model.factor, 1.5)

    def test_staffing_forecast_uses_finite_planned_cohorts(self):
        model=GraphCost((0,0,1,1),0)
        items=[self.item('a',1,1000,3000),self.item('b',100,0,0),
               self.item('c',1,1000,3000),self.item('d',100,0,0)]
        self.assertAlmostEqual(forecast_cohort_peak(items,100,2,model),.75)
    def test_bounded_graph_density_does_not_duplicate_one_dense_crystal(self):
        items=[self.item(str(i),1,0,0) for i in range(100)]
        items[0].update(edges=1000,angles=3000)
        model=GraphCost((0,0,1,1),0)
        old=plan_cohort(items,1,model)
        new=plan_cohort(items,1,model,bound_items=True,lookahead=128)
        self.assertEqual(old['max_atoms'],1)
        self.assertEqual(new['max_atoms'],100)
        self.assertLessEqual(new['predicted_gib'],1)

    def test_bounded_plan_upper_bounds_every_possible_subset(self):
        items=[self.item('a',1,10,40),self.item('b',2,20,20),
               self.item('c',3,30,50),self.item('d',4,40,30)]
        model=GraphCost((0,0,10,10),0)
        plan=plan_cohort(items,.4,model,bound_items=True)
        for size in range(1,len(plan['items'])+1):
            for subset in itertools.combinations(plan['items'],size):
                atoms=sum(x['natoms'] for x in subset)
                if atoms<=plan['max_atoms']:
                    predicted=model.predict(atoms,sum(x['edges'] for x in subset),sum(x['angles'] for x in subset))
                    self.assertLessEqual(predicted,plan['predicted_gib']+1e-9)
                    self.assertLessEqual(predicted,.4+1e-9)
    def test_bootstrap_counts_context_and_existing_first_worker(self):
        self.assertEqual(bootstrap_capacity(free=70,resident=3,predicted=7.3,
            observed=3,context=1.3,ceiling=32,useful_workers=40),8)
        self.assertEqual(bootstrap_capacity(free=1,resident=1,predicted=7.3,
            observed=3,context=1.3,ceiling=32,useful_workers=40),1)

    def test_large_cohorts_amortize_tail_without_increasing_simultaneous_atoms(self):
        items=[self.item(str(i)) for i in range(200)]
        short=plan_cohort(items,3,GraphCost(),500)
        long=plan_cohort(items,3,GraphCost(),500,cohort_batches=16,lookahead=256)
        self.assertGreater(len(long['items']),len(short['items']))
        self.assertEqual(long['max_atoms'],short['max_atoms'])
    def item(self, name, atoms=100, edges=1000, angles=3000):
        return dict(id=name, path=name, natoms=atoms, edges=edges, angles=angles)

    def test_denser_graphs_reduce_atom_budget(self):
        model = GraphCost((0.1, 0, 1, 1), 0)
        sparse = plan_cohort([self.item(str(i)) for i in range(20)], 2, model)
        dense = plan_cohort([self.item(str(i), angles=6000) for i in range(20)], 2, model)
        self.assertGreater(sparse['max_atoms'], dense['max_atoms'])
        self.assertLessEqual(model.predict(100, 1000, 6000), 2)

    def test_oversized_structure_is_not_forced_into_a_batch(self):
        self.assertIsNone(plan_cohort([self.item('large', angles=1000000)], 1, GraphCost()))

    def test_later_dense_structure_does_not_block_a_fitting_prefix(self):
        items = [self.item('sparse', 100, 100, 100), self.item('dense', 1, 1000, 3000)]
        plan = plan_cohort(items, 1, GraphCost())
        self.assertIsNotNone(plan)
        self.assertEqual([x['id'] for x in plan['items']], ['sparse'])

    def test_reject_nonfinite_or_negative_features(self):
        for value in (math.nan, math.inf, -1):
            with self.assertRaises(ValueError):
                plan_cohort([self.item('bad', angles=value)], 5, GraphCost())

    def test_refill_uses_cost_occupancy_and_pressure(self):
        p = RefillPolicy()
        self.assertEqual(p.update(.2, .95, False), 2)
        self.assertEqual(p.update(.2, .95, False), 4)
        self.assertEqual(p.update(.02, .4, False), 2)
        self.assertEqual(p.update(.02, .9, True), 4)

    def test_expansion_reverts_if_aggregate_throughput_falls(self):
        p = PoolPolicy(ceiling=8)
        self.assertEqual(p.observe(100, True), 2)
        self.assertEqual(p.observe(80, True), 1)
        self.assertEqual(p.observe(100, True), 1)

    def test_no_expansion_without_memory_or_on_tail(self):
        p = PoolPolicy(8)
        self.assertEqual(p.observe(100, False), 1)
        self.assertFalse(p.growing)
        self.assertEqual(p.observe(100, True, tail=True), 1)

    def test_stable_pool_reprobes_and_pressure_reduces_active_workers(self):
        p=PoolPolicy(8)
        self.assertEqual(p.observe(100,True),2)
        self.assertEqual(p.observe(80,True),1)
        for _ in range(6):
            target=p.observe(100,True)
        self.assertGreater(target,1)
        self.assertEqual(p.observe(100,True,pressure=True),1)

    def test_reaching_cpu_ceiling_still_allows_batch_tuning(self):
        p=PoolPolicy(1)
        for rate in (100,120,140):
            self.assertEqual(p.observe(rate,True),1)
            self.assertFalse(p.growing)

    def test_cohort_covers_prefix_and_atom_cap_respects_density(self):
        items = [self.item(str(i)) for i in range(20)]
        model = GraphCost()
        plan = plan_cohort(items, 3, model)
        self.assertEqual(plan['items'], items[:len(plan['items'])])
        n = plan['max_atoms']
        self.assertLessEqual(model.predict(n, n * 10, n * 30), 3 + 1e-9)


if __name__ == '__main__':
    unittest.main()
