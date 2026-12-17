"""CPU tests for FastEq prerequisites, physical batches and Frechet termination."""
from contextlib import contextmanager
import os
from pathlib import Path
import shlex
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from relaxos.adapters import hip_mace
from relaxos.prepare_hip import configure, publish


class HipMaceTests(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, {'FASTEQ_CODEGEN_BACKEND': 'native', 'FASTEQ_INFERENCE': '1'})
        env.start()
        self.addCleanup(env.stop)

    def test_non_native_backend_or_disabled_inference_fail_before_gpu_import(self):
        with patch.dict(os.environ, {'FASTEQ_CODEGEN_BACKEND': 'triton'}):
            with self.assertRaisesRegex(RuntimeError, 'FASTEQ_CODEGEN_BACKEND'):
                hip_mace.validate_hip_mace()
        with patch.dict(os.environ, {'FASTEQ_INFERENCE': '0'}):
            with self.assertRaisesRegex(RuntimeError, 'FASTEQ_INFERENCE'):
                hip_mace.validate_hip_mace()

    def test_cpu_preflight_accepts_installed_libraries_and_rejects_mixed_cache(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules):
            root = Path(tmp)
            (root/'CELL_SCAN').mkdir()
            (root/'CELL_SCAN'/'scan.so').touch()
            (root/'CELL_FILL').mkdir()
            (root/'CELL_FILL'/'fill.so').touch()
            os.environ.update(NVALCHEMI_HIP_CELL_SCAN_BUILD_DIR=str(root/'CELL_SCAN'),
                              NVALCHEMI_HIP_CELL_FILL_BUILD_DIR=str(root/'CELL_FILL'))
            # This pure Python external loader supplies the component list. The actual
            # NVALCHEMI, torch and FastEq packages are unavailable in CPU-only CI.
            neighbors = SimpleNamespace(NEIGHBOR_MODULES=[
                ('CELL_SCAN', '_scan', 'scan'), ('CELL_FILL', '_fill', 'fill')])
            sys.modules['mace_native_neighbors'] = neighbors
            with patch('importlib.util.find_spec', return_value=object()):
                hip_mace.validate_hip_mace()
                os.environ['NVALCHEMI_HIP_CELL_FILL_BUILD_DIR'] = str(root/'CELL_SCAN')
                with self.assertRaisesRegex(RuntimeError, 'CELL_FILL'):
                    hip_mace.validate_hip_mace()
                os.environ['NVALCHEMI_HIP_CELL_FILL_BUILD_DIR'] = str(root/'CELL_FILL')
                (root/'CELL_FILL'/'fill.so').unlink()
                with self.assertRaisesRegex(RuntimeError, 'fill.so'):
                    hip_mace.validate_hip_mace()

    def test_preflight_reports_missing_packages_without_touching_gpu(self):
        def installed(name):
            return None if name in ('fasteq', 'mace_batched_geometry') else object()

        with patch('importlib.util.find_spec', side_effect=installed):
            with self.assertRaises(RuntimeError) as exc:
                hip_mace.validate_hip_mace()
        self.assertIn('fasteq', str(exc.exception))
        self.assertIn('mace_batched_geometry', str(exc.exception))

    def test_refuse_cuda_or_multiple_hip_devices_before_leasing(self):
        for hip, count in [(None, 1), ('7.2', 0), ('7.2', 2)]:
            torch = SimpleNamespace(version=SimpleNamespace(hip=hip),
                                    cuda=SimpleNamespace(device_count=lambda: count))
            with self.subTest(hip=hip, n=count), patch.dict(sys.modules, torch=torch):
                with self.assertRaisesRegex(RuntimeError, 'HIP'):
                    hip_mace.HygonRunner({'checkpoint': 'mace.model'})

    def test_physical_atoms_and_real_edges_get_separate_lease_checks(self):
        from relaxos.adaptive import GraphCost

        class Base:
            def __init__(self, device):
                self.physical_model = SimpleNamespace(register_forward_pre_hook=self.set_hook)

            def eval(self):
                return self

            def set_hook(self, hook):
                self.hook = hook

            def forward(self, data):
                graph = SimpleNamespace(positions=SimpleNamespace(shape=(512, 3)),
                                        neighbor_list=SimpleNamespace(shape=(10000, 2)))
                self.hook(self.physical_model, [graph])
                return 'energy'

        base = SimpleNamespace(make_adapter=None)

        def install(max_atoms):
            base.make_adapter = lambda path, backend: Base if backend == 'fasteq' else None

        log = []

        @contextmanager
        def credit(atoms, estimate):
            log.append((atoms, estimate))
            yield

        client = SimpleNamespace(evaluation=credit, ensure_peak=log.append)
        modules = dict(mace_catl_model=base, mace_batched_adapter=SimpleNamespace(install=install))
        with patch.dict(sys.modules, modules):
            model = hip_mace.make_model('mace.model', client, GraphCost((0., 1., 2., 0.), 0.))
            self.assertIsNone(base.make_adapter)
            model.estimate = 1.
            model.atom_cap = 512
            batch = SimpleNamespace(num_graphs=2, positions=SimpleNamespace(shape=(518, 3)))
            self.assertEqual(model.forward(batch), 'energy')
            self.assertEqual(log, [(512, 1.), 4.0])
            model.atom_cap = 511
            with self.assertRaisesRegex(RuntimeError, 'cap'):
                model.forward(batch)

    def test_profile_has_independent_step_limit_and_rejects_oversized_atom_budget(self):
        runner = hip_mace.HygonRunner.__new__(hip_mace.HygonRunner)
        runner.layout_max_atoms = 2048
        runner.step_limit = 100
        items = [{'natoms': 13}]
        config = {'max_atoms': 512, 'refill': 1, '_profile_steps': 3}
        self.assertEqual(runner._limits(items, config), (512, 100))
        self.assertEqual(runner._limits(items, dict(config, _warmup_steps=3)), (512, 3))
        with self.assertRaises(ValueError):
            runner.profile(items, dict(config, max_atoms=2049))
        with self.assertRaises(ValueError):
            runner.profile(items, dict(config, _profile_steps=0))
        with self.assertRaises(ValueError):
            runner.run(items, dict(config, max_atoms=12))

    def test_reject_inconsistent_terminal_reason_and_nonfinite_outputs(self):
        item = dict(id='s', path='s.cif', natoms=2)
        row = hip_mace._result_row(item, 4, 1, -6, .09, 8)
        self.assertEqual(row['energy_per_atom_eV'], -3.)
        self.assertTrue(row['converged'])
        self.assertFalse(hip_mace._result_row(item, 8, 2, 0, .1, 8)['converged'])
        for steps, reason, energy, fmax in [(8, 1, -4, .1), (2, 2, -4, .2),
                                           (2, 1, float('nan'), .01), (8, 2, -4, float('inf')),
                                           (3, 3, -4, .1), (9, 1, -4, .01)]:
            with self.assertRaises(ValueError):
                hip_mace._result_row(item, steps, reason, energy, fmax, 8)

    def test_build_directory_is_isolated_and_exported_paths_are_quoted(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp).resolve() / "run one"
            components = [('CELL_SCAN', '_scan', 'scan'), ('CELL_FILL', '_fill', 'fill')]
            env = configure(cache, components, 'gfx936')
            self.assertEqual(env['PYTORCH_ROCM_ARCH'], 'gfx936')
            self.assertEqual(env['FASTEQ_CODEGEN_BACKEND'], 'native')
            self.assertEqual(env['FASTEQ_INFERENCE'], '1')
            scan = cache/'neighbor_build'/'CELL_SCAN'
            fill = cache/'neighbor_build'/'CELL_FILL'
            self.assertEqual(Path(env['NVALCHEMI_HIP_CELL_SCAN_BUILD_DIR']), scan)
            self.assertEqual(Path(env['NVALCHEMI_HIP_CELL_FILL_BUILD_DIR']), fill)
            self.assertTrue(scan.is_dir() and fill.is_dir())
            self.assertTrue(Path(env['FASTEQ_JIT_CACHE_DIR']).is_dir())
            self.assertFalse((cache / 'env.sh').exists(), 'No unverified environment published')
            publish(cache, env)
            commands = (cache/'env.sh').read_text().splitlines()
            self.assertIn(['export', 'NVALCHEMI_HIP_CELL_SCAN_BUILD_DIR=' + str(scan)],
                          [shlex.split(line) for line in commands])

    def test_compiler_cannot_write_outside_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                configure(Path(tmp) / 'cache', [('../../outside', '_scan', 'scan')], 'gfx936')
            self.assertFalse((Path(tmp)/'outside').exists())
