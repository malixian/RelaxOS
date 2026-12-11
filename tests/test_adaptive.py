import math
import unittest

from relaxos.adaptive import GraphCost, RefillPolicy, PoolPolicy, plan_cohort


class AdaptiveTests(unittest.TestCase):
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
