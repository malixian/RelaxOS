import unittest
from relaxos.budget import LeaseBudget, PressureGate, ReclaimPolicy,choose_yield


class PressureGateTests(unittest.TestCase):
    def test_pressure_limits_live_work_then_recovers_only_after_sustained_headroom(self):
        gate = PressureGate()
        gate.update(60, 80, 12)
        self.assertIsNone(gate.cap)
        gate.update(71, 80, 12)
        self.assertEqual(gate.cap, 9)
        # A persistent signal should not compound reductions as leases drain.
        for _ in range(10):
            gate.update(72, 80, 9)
        self.assertEqual(gate.cap, 9)
        gate.update(75, 80, 12)
        self.assertEqual(gate.cap, 6)
        for _ in range(4):
            gate.update(60, 80, 12)
        self.assertEqual(gate.cap, 6)
        gate.update(74, 80, 12)
        for _ in range(5):
            gate.update(60, 80, 12)
        self.assertIsNone(gate.cap)
        self.assertEqual(gate.level, 0)

    def test_single_worker_still_has_a_slot_but_cannot_bypass_hard_budget(self):
        gate = PressureGate()
        gate.update(76, 80, 1)
        self.assertEqual(gate.cap, 1)
        ledger = LeaseBudget(76, 1, 0)
        self.assertFalse(ledger.try_lease(1, 3, 1, .5, actual_used=76))

class BudgetTests(unittest.TestCase):
    def test_growth_covered_by_lease_is_not_charged_twice(self):
        b=LeaseBudget(20,1,3);b.report(1,1,.1);b.report(2,1,.1)
        self.assertTrue(b.try_lease(1,7,1,.1))
        self.assertEqual(b.committed,11)
        # Actual growth within the credit does not become extra external usage.
        b.report(1,5,4)
        self.assertEqual(b.committed,11)
        self.assertTrue(b.try_lease(2,8,1,.1))
        self.assertEqual(b.committed,18)
    def test_returning_lease_keeps_cache_charged(self):
        b=LeaseBudget(12,1,2);b.report(1,1,.1);b.report(2,1,.1)
        self.assertTrue(b.try_lease(1,7,1,.1))
        b.drop_lease(1,7,.1)
        self.assertFalse(b.try_lease(2,4,1,.1))
        b.report(1,.1,.1)
        self.assertTrue(b.try_lease(2,4,1,.1))
    def test_renewal_can_shrink_credit_but_not_resident_cache(self):
        b=LeaseBudget(20,1,2);b.report(1,1,.1)
        self.assertTrue(b.try_lease(1,8,1,.1))
        self.assertTrue(b.try_lease(1,3,5,.1))
        self.assertEqual(b.credits[1],5)
    def test_denied_renewal_does_not_retain_future_growth_credit(self):
        b=LeaseBudget(12,1,2);b.report(1,1,.1);b.report(2,1,.1)
        self.assertTrue(b.try_lease(1,7,1,.1))
        self.assertFalse(b.try_lease(1,10,1,.1))
        self.assertNotIn(1,b.credits)
        self.assertEqual(b.committed,4)
    def test_disconnect_removes_worker(self):
        b=LeaseBudget(20,1,2);b.report(1,3,.1);b.try_lease(1,5,3,.1)
        b.remove(1);self.assertEqual(b.committed,2)
    def test_actual_usage_is_a_floor_not_a_second_growth_charge(self):
        b=LeaseBudget(20,1,3);b.report(1,1,.1);b.report(2,1,.1)
        self.assertTrue(b.try_lease(1,7,1,.1))
        self.assertTrue(b.try_lease(2,8,1,.1,actual_used=9))
    def test_unexpected_actual_usage_blocks_extra_growth(self):
        b=LeaseBudget(20,1,3);b.report(1,1,.1);b.report(2,1,.1)
        b.try_lease(1,7,1,.1)
        self.assertFalse(b.try_lease(2,8,1,.1,actual_used=15))
    def test_invalid_metrics_are_rejected(self):
        b=LeaseBudget(20,1,2)
        for r,a in [(float('nan'),0),(-1,0),(1,2)]:
            with self.assertRaises(ValueError):b.report(1,r,a)

class ReclaimTests(unittest.TestCase):
    def test_no_reclaim_without_pressure(self):
        p=ReclaimPolicy(cooldown=15,min_reclaim=1)
        self.assertIsNone(p.choose({1:(6,.1)},{1:5},False,100,set()))
    def test_selects_cache_with_least_near_term_reuse(self):
        p=ReclaimPolicy(cooldown=15,min_reclaim=1)
        self.assertEqual(p.choose({1:(6,.1),2:(5,.1)},{1:5.5,2:1},True,100,set()),2)
    def test_cooldown_and_outstanding_trim_are_respected(self):
        p=ReclaimPolicy(cooldown=15,min_reclaim=1);p.mark(1,100)
        self.assertIsNone(p.choose({1:(6,.1)},{1:1},True,110,set()))
        self.assertIsNone(p.choose({1:(6,.1)},{1:1},True,120,{1}))
        self.assertEqual(p.choose({1:(6,.1)},{1:1},True,120,set()),1)

class YieldTests(unittest.TestCase):
    def test_no_yield_when_only_resident_cache_is_charged(self):
        self.assertIsNone(choose_yield({1:4},{1:4},{1:0},set(),{}))
    def test_only_largest_unused_commitment_is_selected(self):
        self.assertEqual(choose_yield({1:5,2:6},{1:4,2:3},{1:0,2:0},set(),{}),2)
    def test_pending_yield_prevents_broadcast(self):
        self.assertIsNone(choose_yield({1:5,2:6},{1:4,2:3},{1:2,2:0},set(),{}))
    def test_waiters_and_pending_trim_are_not_selected(self):
        self.assertIsNone(choose_yield({1:5,2:6},{1:4,2:3},{1:0,2:1},{1},{}))

if __name__=='__main__':unittest.main()
