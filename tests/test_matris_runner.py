"""CPU-only MatRIS topology, startup and memory-accounting checks."""

from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from relaxos.adapters import matris_runner as matris


class MatRISRunnerTests(unittest.TestCase):
    def test_metadata_matches_ordered_angles_including_cutoff(self):
        # At center 0 there are two short bonds and one exactly at cutoff.
        # Only the first bond can lie at cutoff, giving 2 * (3 - 1) angles.
        atoms = [1, 2, 3]
        read = Mock(return_value=atoms)
        neighbors = Mock(return_value=([0, 0, 0, 0, 1, 1, 2], [1, 2, 4, 5, 3, 3, 4]))
        with patch.dict('sys.modules', {
                'ase.io': SimpleNamespace(read=read),
                'ase.neighborlist': SimpleNamespace(neighbor_list=neighbors)}):
            item = matris.graph_metadata((42, Path('x.cif')))
        self.assertEqual(item, dict(id='42', path='x.cif', natoms=3, edges=7, angles=6))
        neighbors.assert_called_once_with('id', atoms, 6.0, self_interaction=False)
        self.assertEqual(matris._angle_count(2, [], []), 0)

    def test_prediction_covers_static_4m_fp32_reference(self):
        cost = matris.matris_cost()
        # (atoms, directed edges, directed angles, peak CUDA tensors GiB).
        for n, e, a, peak in [(128, 6168, 31388, 1.35), (512, 13952, 25856, 1.53),
                              (512, 24672, 125552, 5.02), (512, 37632, 287424, 10.29),
                              (4096, 197376, 1004416, 38.84)]:
            self.assertGreater(cost.predict(n, e, a), peak)

    def test_live_graph_topup_precedes_efs_and_uses_all_systems(self):
        calls = []
        cost = matris.matris_cost()
        graphs = [SimpleNamespace(atomic_number=range(n), atom_graph=range(e),
                                  line_graph=range(a))
                  for n, e, a in [(32, 872, 1616), (32, 2352, 17964)]]
        client = SimpleNamespace(ensure_peak=calls.append)
        result = {'e': object(), 'f': object(), 's': object()}

        def model(batch, **opts):
            self.assertIs(batch, graphs)
            self.assertEqual(calls, [cost.predict(64, 3224, 19580)])
            self.assertEqual(opts, dict(task='efs', mode='fast', tf32=False))
            return result

        self.assertIs(matris._evaluate(model, graphs, client, cost, mode='fast', tf32=False),
                      result)

    def test_ungranted_topup_skips_model(self):
        client = Mock()
        client.ensure_peak.side_effect = RuntimeError('lease denied')
        model = Mock()
        graph = SimpleNamespace(atomic_number=[1], atom_graph=[], line_graph=[])
        with self.assertRaisesRegex(RuntimeError, 'lease denied'):
            matris._evaluate(model, [graph], client, matris.matris_cost())
        model.assert_not_called()

    def test_unsupported_or_missing_settings_fail_before_gpu_import(self):
        with self.assertRaisesRegex(ValueError, 'batched_frechet'):
            matris.MatRISRunner(dict(batched_frechet=False))
        with patch.dict('os.environ', MATRIS_CHECKPOINT=''):
            with self.assertRaisesRegex(ValueError, 'MATRIS_CHECKPOINT'):
                matris.MatRISRunner({})

    def test_reject_mace_estimator_and_release_client(self):
        client = Mock()
        client.model = dict(coefficients_GiB=[.15, .12, .18, 0],
                            train_max_positive_residual_GiB=.12)
        with patch.dict('os.environ', MATRIS_CHECKPOINT='matris.pth'), \
                patch.dict('sys.modules', {'torch': Mock()}), \
                patch.object(matris, 'MACELease', return_value=client):
            with self.assertRaisesRegex(ValueError, 'angle-aware'):
                matris.MatRISRunner(dict(batched_frechet=True))
        client.close.assert_called_once_with()
