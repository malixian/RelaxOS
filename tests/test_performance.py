import csv
import json
import tempfile
import unittest
from pathlib import Path

from relaxos.performance import Estimate, PerformanceModel


def point(p, b, rate, peak, density='mix', model='mace'):
    return dict(model=model, p=p, b=b, atoms_s=rate, board_peak=peak, density=density)


class PerformanceTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.profile = Path(tmp.name)/'profile.json'
        self.history = Path(tmp.name)/'combined.csv'
        self.rows = [
            point(4, 512, 40, 8), point(2, 128, 5, 1), point(2, 512, 20, 4),
            point(4, 128, 10, 2), point(2, 512, 7, 15, 'high'),
            point(4, 512, 14, 30, 'high'), point(2, 128, 2, 7, model='matris'),
        ]

    def load(self, **kwargs):
        self.profile.write_text(json.dumps(dict(gpu='H100', entries=self.rows)), 'utf-8-sig')
        return PerformanceModel.from_files(self.profile, **kwargs)

    def test_lookup_is_model_specific_and_keeps_density_separate(self):
        data = self.load()
        self.assertEqual((data.gpu, data.model), ('H100', 'mace'))
        self.assertEqual(data.points, ((2, 128), (2, 512), (4, 128), (4, 512)))
        self.assertEqual(data.predict(2, 512), Estimate(20, 4))
        self.assertEqual(data.predict(2, 512, 'high'), Estimate(7, 15))
        self.assertIsNone(data.predict(3, 512, 'high'))
        self.assertIsNone(data.predict(2, 512, 'low'))
        self.assertEqual(self.load(model='matris').predict(2, 128), Estimate(2, 7))
        self.assertEqual(data.history, {})

    def test_interpolation_requires_two_bracketing_rows(self):
        self.rows.append(point(6, 128, 14, 4))
        data = self.load()
        self.assertAlmostEqual(data.predict(2, 256).rate, 10)
        self.assertAlmostEqual(data.predict(2, 256).memory, 2)
        self.assertAlmostEqual(data.predict(3, 256).rate, 15)
        self.assertAlmostEqual(data.predict(3, 256).memory, 3)
        self.assertIsNone(data.predict(5, 256))
        self.assertIsNone(data.predict(4, 1024))
        self.assertIsNone(data.predict(1, 512))
        self.assertIsNone(data.predict(7, 128))

    def test_invalid_queries_never_seed_a_search(self):
        self.rows.append(dict(point(2, 1024, 30, 7), status='pruned'))
        data = self.load()
        self.assertNotIn((2, 1024), data.points)
        self.assertIsNone(data.predict(2, 768))
        for p, b in [(True, 256), (2.5, 256), (4, None), (4, float('nan')), (4, 0)]:
            with self.subTest(p=p, b=b):
                self.assertIsNone(data.predict(p, b))

    def test_invalid_rows_or_schema(self):
        with self.assertRaises(ValueError):
            self.load(model='unknown')
        for row in (self.rows[0], point(False, 512, 1, 1), point(1, 0, 1, 1),
                    point(1, 2, float('inf'), 1), point(1, 2, 1, -1)):
            with self.subTest(row=row), self.assertRaises(ValueError):
                self.rows.append(row)
                self.load()
            self.rows.pop()
        for profile in ([], {}, {'gpu': 'H100', 'entries': [None]}):
            self.profile.write_text(json.dumps(profile))
            with self.assertRaises(ValueError):
                PerformanceModel.from_files(self.profile)

    def test_history_uses_work_rate_and_net_peak_only_for_valid_rows(self):
        with self.history.open('w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow('model p b status rate atom_steps_s peak_net board_peak'.split())
            writer.writerows([
                ['mace', 2, 512, 'ok', 1, 17, 9, 19],
                ['matris', 2, 512, 'ok', 2, 25, 10, 20],
                ['mace', 2, 128, 'allocator_cap', 1, 8, 9, 19],
                ['mace', 4, 128, 'ok', 1, 'nan', 9, 19],
                ['mace', 4, 512, 'ok', 1, 12, '', 19],
                ['mace', 0, 512, 'ok', 1, 12, 9, 19],
            ])
        data = self.load(history=self.history)
        self.assertEqual(data.history, {(2, 512): Estimate(17, 9)})
        self.assertFalse(data.allowed(2, 128))
        self.assertFalse(data.allowed(4, 256))
        self.assertTrue(data.allowed(2, 512))
        self.assertTrue(data.allowed(1, 512))
        self.assertEqual(data.predict(2, 512), Estimate(20, 4))
        self.history.write_text('model,p,b,status,rate,board_peak\n')
        with self.assertRaises(ValueError):
            self.load(history=self.history)

    def test_history_keeps_workloads_separate(self):
        self.history.write_text('model,p,b,status,atom_steps_s,peak_net,n\n'
                                'mace,2,512,ok,17,9,160\n'
                                'mace,2,512,ok,20,10,512\n')
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            self.load(history=self.history)
