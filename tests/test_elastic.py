import json
import tempfile
import unittest
from pathlib import Path

from pool_fixtures import Memory
from relaxos.elastic import ElasticPool, ElasticPolicy


class ElasticTests(unittest.TestCase):
    def test_pressure_plateau_does_not_repeatedly_shrink(self):
        p = ElasticPolicy(12, 512, 16)
        p.observe(10, .89, False, pressure=True)
        reduced = p.active, p.atoms
        for _ in range(12):
            p.observe(10, .86, False, pressure=True)
        self.assertEqual((p.active, p.atoms), reduced)
        p.observe(10, .94, False, pressure=True)
        self.assertLess(p.active, reduced[0])
        for _ in range(10):
            p.observe(10, .82, True)
        self.assertGreaterEqual(p.atoms, 256)
        p.observe(10, .57, True)
        before = p.active
        p.observe(10, .57, True)
        self.assertGreater(p.active, before)

    def test_expand_hold_under_pressure_then_recover(self):
        p = ElasticPolicy(10, 512, 16)
        p.observe(10, .52, True)
        self.assertEqual((p.active, p.atoms), (11, 512))
        p.observe(11, .6, True)
        self.assertEqual(p.active, 12)
        p.observe(12, .91, True)
        self.assertLess(p.active, 11)
        self.assertLess(p.atoms, 512)
        reduced = p.active
        p.observe(12, .72, True)
        self.assertEqual(p.active, reduced)
        for i in range(6):
            p.observe(12+i, .52, True)
        self.assertGreater(p.active, 10)

    def test_high_water_and_budget_can_veto_growth(self):
        p = ElasticPolicy(10, 512, 16)
        p.observe(10, .45, False)
        self.assertEqual((p.active,p.atoms), (10,512))
        p.observe(11, .83, True)
        self.assertEqual((p.active,p.atoms), (10,512))
        p.observe(12, .65, True, pressure=True)
        self.assertLess(p.active, 10)

    def test_revert_bad_worker_then_try_atoms_and_revert(self):
        p = ElasticPolicy(10, 512, 16)
        for r in (10, 9, 9):
            p.observe(r, .5, True)
        self.assertEqual((p.active,p.atoms), (10,512))
        p.observe(10, .5, True)
        self.assertEqual((p.active,p.atoms), (10,640))
        for r in (8,8):
            p.observe(r,.5,True)
        self.assertEqual((p.active,p.atoms), (10,512))

    def test_tail_never_starts_more_workers(self):
        p = ElasticPolicy(10,512,16)
        p.observe(10,.3,True,tail=True)
        self.assertEqual((p.active,p.atoms),(10,512))

    def test_process_lifecycle_keeps_coverage(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            pool=ElasticPool('pool_fixtures:ProfileRunner',Memory(),root,
                context={'trace':str(root/'trace')},ceiling=3,initial_workers=2,initial_atoms=128)
            items=[dict(id=str(i),natoms=60,edges=200,angles=0) for i in range(240)]
            summary=pool.run(items)
            rows=[json.loads(x) for x in (root/'results.jsonl').read_text().splitlines()]
            self.assertEqual(summary['workers_started'],3)
            self.assertEqual(sorted(int(x['id']) for x in rows),list(range(240)))
            self.assertEqual({x['refill'] for x in rows},{1})
            self.assertFalse(any(x.is_alive() for x in pool.processes))
