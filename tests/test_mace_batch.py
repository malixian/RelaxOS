"""Compare mixed-size, zero-pressure Frechet batches against pinned NVALCHEMI."""
from importlib import util
from pathlib import Path
import unittest


@unittest.skipUnless(util.find_spec('torch'), 'Requires CPU torch')
class BatchedFrechetTests(unittest.TestCase):
    def test_decode_and_pullback_match_independent_crystals(self):
        import torch
        from relaxos.adapters.mace_batch import decode_geometry

        # The standalone module has no CUDA side effects. Also support installed
        # NVALCHEMI when there is no adjacent integration checkout.
        path = (Path(__file__).resolve().parents[2] / 'nvalchemi-toolkit-integration'
                / 'nvalchemi/dynamics/filters/frechet.py')
        if not path.exists():
            spec = util.find_spec('nvalchemi')
            if not spec or not spec.origin:
                self.skipTest('Requires NVALCHEMI Frechet reference')
            path = Path(spec.origin).parent / 'dynamics/filters/frechet.py'
        if not path.is_file():
            self.skipTest('Requires NVALCHEMI Frechet reference')
        spec = util.spec_from_file_location('frechet_reference', path)
        reference = util.module_from_spec(spec)
        spec.loader.exec_module(reference)
        rng = torch.Generator().manual_seed(42)
        def rand(*shape):
            return torch.randn(*shape, generator=rng, dtype=torch.float64)

        for sizes in ((1,), (7, 2, 3, 13), (2, 7, 3, 13), (7, 2, 3, 13)):
            cells = 5 * torch.eye(3).double() + rand(len(sizes), 3, 3) / 2
            q = [rand(n + 3, 3) for n in sizes]
            q[0][-3:] = 0
            f = [rand(n, 3).float() for n in sizes]
            s = rand(len(sizes), 3, 3).float()
            s = (s + s.transpose(-1, -2)) / 2
            ref = [reference.decode(x, h) for x, h in zip(q, cells)]
            expected = torch.cat([reference.pullback(x, cell, force.double(), stress.double())
                                  for x, (_, cell, _), force, stress in zip(q, ref, f, s)])
            with torch.no_grad():
                view = decode_geometry(torch.cat(q), cells, [n+3 for n in sizes])
                actual = view.pullback(torch.cat(f), s)
            self.assertFalse(actual.requires_grad)
            torch.testing.assert_close(view.xyz, torch.cat([x[0] for x in ref]), atol=1e-11, rtol=1e-11)
            torch.testing.assert_close(view.cell, torch.stack([x[1] for x in ref]), atol=1e-11, rtol=1e-11)
            torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)

    @unittest.skipUnless(util.find_spec('nvalchemi'), 'Requires native NVALCHEMI Batch')
    def test_batch_excludes_virtual_nodes_and_keeps_cell_order(self):
        from types import SimpleNamespace
        import torch
        from relaxos.adapters.mace_batch import decode_batch

        data = SimpleNamespace(positions=torch.zeros(9, 3), atomic_numbers=torch.arange(9),
                               cell=torch.eye(3).repeat(2, 1, 1), pbc=torch.ones(2, 3).bool())
        batch, _ = decode_batch(data, [4, 5])
        self.assertEqual(batch.atomic_numbers.tolist(), [0, 4, 5])
        self.assertEqual(batch.batch_idx.tolist(), [0, 1, 1])
        self.assertEqual(batch.batch_ptr.tolist(), [0, 1, 3])
        self.assertEqual(batch.num_nodes, 3)
        self.assertEqual(batch.num_graphs, 2)
        torch.testing.assert_close(batch.cell, data.cell)
