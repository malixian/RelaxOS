import io
import json
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch
import os

from test_profiles import device
from relaxos import pool


class AutoCommandTests(unittest.TestCase):
    def test_guard_must_run_before_starting_model(self):
        from multiprocessing import Pipe
        import sys
        with patch.dict(os.environ, {}), patch.dict(sys.modules, torch=None):
            c, child = Pipe()
            try:
                pool._worker_main(child, 'should_not_load:Runner', {},
                                  {'RELAXOS_EXPECTED_DEVICE_UUID':'this-card'})
                self.assertIn('torch',c.recv()['error'])
            finally:
                c.close()
                child.close()

    def test_sorted_input_limiting_and_no_duplicate_manifest(self):
        from relaxos.run import paths
        with tempfile.TemporaryDirectory() as root:
            d=Path(root)
            for n in ('b.cif','a.cif','ignored.txt'):
                (d/n).touch()
            self.assertEqual(paths(d,None,1),[str((d/'a.cif').resolve())])
            (d/'manifest.json').write_text(json.dumps(['a.cif','./a.cif']))
            with self.assertRaisesRegex(ValueError,'duplicate'):
                paths(None,d/'manifest.json',None)

    def test_all_cuda_models_count_new_allocator_retries_only(self):
        from relaxos.adapters.chgnet_runner import allocator_deltas
        self.assertEqual(allocator_deltas({'num_ooms': 3, 'num_alloc_retries': 5},
                                          {'num_ooms': 3, 'num_alloc_retries': 6}),
                         {'num_ooms': 0, 'num_alloc_retries': 1})
        self.assertEqual(allocator_deltas({},{}),{'num_ooms': 0, 'num_alloc_retries': 0})

    def test_native_backend_matrix(self):
        from relaxos.run import adapter
        from relaxos.adapters import hip_mace
        with patch.object(hip_mace,'validate_hip_mace'):
            self.assertIn('hip_mace:HygonRunner',adapter('mace',device())[0])
        for unsupported in ('matris','chgnet'):
            with self.assertRaisesRegex(ValueError, 'HIP'):
                adapter(unsupported,device())
        for name in ('mace','matris','chgnet'):
            factory,cost=adapter(name,device(backend='cuda'))
            self.assertIn(name+'_runner:',factory)
            self.assertGreater(cost.predict(128,500,0),0)

    def test_cuda_workers_use_current_run_options_over_stale_forkserver_environment(self):
        from relaxos import run
        from relaxos.adapters import mace_runner, matris_runner
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root/'a.cif').touch()
            weights = root/'current.model'
            weights.touch()
            for model, module, runner in [('mace', mace_runner, mace_runner.MACERunner),
                                          ('matris', matris_runner, matris_runner.MatRISRunner)]:
                with self.subTest(model=model), patch.dict(os.environ, MATRIS_MODE='fast',
                        MATRIS_GRAPH_BACKEND='cuda'), patch.object(run, 'AutoPool') as pool_cls, \
                        patch.object(run, 'detect_device', return_value=device(backend='cuda')), \
                        patch.object(run, 'create_resource'), patch.object(run, '_prepare', return_value=[]), \
                        redirect_stdout(io.StringIO()):
                    pool_cls.return_value.run.return_value = {}
                    run.main(['--model', model, '--input-dir', directory, '--output', str(root/model),
                              '--checkpoint', str(weights), '--ceiling', '1'])
                    context = pool_cls.call_args.kwargs['context']
                    client = Mock(rank=0, model=dict(coefficients_GiB=[.15,.1,.27,.34],
                                                     train_max_positive_residual_GiB=.25))
                    os.environ.update(MACE_CHECKPOINT='old', MATRIS_CHECKPOINT='old',
                                      MATRIS_MODE='old_mode', MATRIS_GRAPH_BACKEND='old_backend')
                    with patch.dict('sys.modules', torch=Mock()), patch.object(module, 'MACELease',
                            return_value=client), patch.object(module, '_make_model') as make:
                        runner(context)
                        options = make.call_args.kwargs
                        self.assertEqual(options['checkpoint'], str(weights.resolve()))
                        if model=='matris':
                            self.assertEqual((options['mode'], options['graph_backend']), ('fast','cuda'))
                        runner({})
                        legacy = make.call_args.kwargs
                        self.assertEqual(legacy['checkpoint'], 'old')
                        if model=='matris':
                            self.assertEqual((legacy['mode'],legacy['graph_backend']),
                                             ('old_mode','old_backend'))

    def test_bad_checkpoint_never_creates_results(self):
        from relaxos.run import main
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            (root/'a.cif').touch()
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                main(['--input-dir',d,'--checkpoint',str(root/'absent'),'--output',str(root/'out')])
            self.assertFalse((root/'out').exists())
