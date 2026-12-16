"""Check CPU CLI wiring without creating a CUDA context or starting workers."""
import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from relaxos import run_mace
from relaxos.adapters import matris_runner
from relaxos.performance import Estimate


class ProfileCliTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        self.out = root/'out'
        self.manifest = root/'manifest.json'
        self.manifest.write_text('["one.cif"]')
        self.checkpoint = root/'model'
        self.checkpoint.touch()
        self.profile = root/'profile.json'
        self.profile.write_text(json.dumps(dict(gpu='H100', entries=[
            dict(model=name, p=2, b=512, density='mix', atoms_s=50, board_peak=10)
            for name in ('mace', 'matris')])))
        self.history = root/'history.csv'
        self.history.write_text('model,p,b,status,atom_steps_s,peak_net\nmatris,2,512,ok,35,12\n')
        env = patch.dict(os.environ, {})
        env.start()
        self.addCleanup(env.stop)
        for name in ('ElasticPool', 'GPUResource'):
            mocker = patch.object(run_mace, name)
            setattr(self, name, mocker.start())
            self.addCleanup(mocker.stop)
        self.ElasticPool.return_value.run.return_value = {}

    def invoke(self, *extra):
        args = ['--manifest', str(self.manifest), '--output', str(self.out),
                '--checkpoint', str(self.checkpoint)]
        with redirect_stdout(io.StringIO()):
            run_mace.main(args + list(map(str, extra)))
        self.GPUResource.return_value.close.assert_called_once_with()
        call = self.ElasticPool.call_args
        self.assertIs(self.GPUResource.call_args.kwargs['model'], call.kwargs['model'])
        return call.args[0], call.kwargs

    def test_mace_without_profile_keeps_original_defaults(self):
        with patch.object(run_mace, 'prepare_mace', return_value=[]) as prepare:
            name, opts = self.invoke()
        prepare.assert_called_once_with(self.manifest)
        self.assertEqual(name, 'relaxos.adapters.mace_runner:MACERunner')
        self.assertEqual(os.environ['MACE_CHECKPOINT'], str(self.checkpoint.resolve()))
        self.assertIsNone(opts.get('performance'))
        self.assertFalse(opts['context']['batched_frechet'])
        self.assertEqual((opts['initial_workers'], opts['initial_atoms'], opts['max_standby']),
                         (10, 512, 2))

    def test_matris_loads_profile_history_and_angle_cost(self):
        with patch.object(matris_runner, 'graph_metadata', return_value={'angles': 123}):
            name, opts = self.invoke('--model', 'matris', '--profile', self.profile,
                                     '--history', self.history)
        self.assertEqual(name, 'relaxos.adapters.matris_runner:MatRISRunner')
        self.assertEqual(os.environ['MATRIS_CHECKPOINT'], str(self.checkpoint.resolve()))
        self.ElasticPool.return_value.run.assert_called_once_with([{'angles': 123}])
        self.assertEqual(opts['model'].coefficients, matris_runner.matris_cost().coefficients)
        self.assertEqual((opts['initial_workers'], opts['initial_atoms'], opts['max_standby']),
                         (2, 1024, 0))
        self.assertTrue(opts['context']['batched_frechet'])
        self.assertIsNone(opts['context']['model_cache_dir'])
        self.assertEqual(opts['performance'].model, 'matris')
        self.assertEqual(opts['performance'].history, {(2, 512): Estimate(35, 12)})

    def test_mace_profile_optional_history_and_explicit_limits(self):
        with patch.object(run_mace, 'prepare_mace', return_value=[]):
            _, opts = self.invoke('--model', 'mace', '--initial-workers', 5, '--initial-atoms', 256,
                                  '--max-standby', 0, '--profile', self.profile)
        self.assertEqual((opts['initial_workers'], opts['initial_atoms'], opts['max_standby']),
                         (5, 256, 0))
        self.assertEqual(opts['performance'].model, 'mace')
        self.assertEqual(opts['performance'].history, {})

    def test_bad_arguments_do_not_create_gpu_resources(self):
        for extra, message in [(('--history', self.history), '--history requires --profile'),
                               (('--profile', self.manifest), 'entries'),
                               (('--initial-workers', 0), 'must be positive')]:
            with self.subTest(extra=extra), redirect_stderr(io.StringIO()) as err:
                with self.assertRaises(SystemExit) as raised:
                    self.invoke(*extra)
                self.assertEqual(raised.exception.code, 2)
                self.assertIn(message, err.getvalue())
        self.GPUResource.assert_not_called()
        self.assertFalse(self.out.exists())
