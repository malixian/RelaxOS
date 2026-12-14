"""Exercise the conversion cache without requiring Torch, MACE or CUDA."""

import os
from pathlib import Path
import pickle
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from relaxos.adapters.mace_cache import load_mace


class _Convolution:
    def forward(self, inputs):
        return inputs

    def __getstate__(self):
        # Mimic cuEq dropping the instance-level forward when serialized.
        return {}


def _bind(layer):
    layer.forward = lambda node_feats, edge_attrs, tp_weights, edge_index: edge_index


class _Model:
    def __init__(self):
        self.device = 'cuda:0'
        self.interactions = [SimpleNamespace(conv_tp=_Convolution()) for _ in range(2)]
        for layer in self.interactions:
            _bind(layer.conv_tp)

    def parameters(self):
        yield SimpleNamespace(dtype='fp32')

    def to(self, device):
        self.device = device
        return self


class _Wrapper:
    def __init__(self, model, train=False):
        self.model = model
        self.train = train

    def eval(self):
        return self


class MACECacheTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)
        self.checkpoint = self.path / 'original.model'
        self.checkpoint.write_bytes(b'mace')
        self.cache = self.path / 'cache'
        self.cache.mkdir(mode=0o700)
        self.torch = SimpleNamespace(
            save=pickle.dump, load=Mock(side_effect=lambda f, **kw: pickle.load(f)),
            cuda=SimpleNamespace(OutOfMemoryError=MemoryError),
            device=str, set_default_dtype=Mock(), float32='fp32')
        self.convert = Mock(side_effect=lambda *a, **kw: _Wrapper(_Model()))
        constructor = Mock(side_effect=_Wrapper, from_checkpoint=self.convert)
        self.fusion = Mock(side_effect=_bind)
        modules = patch.dict(sys.modules, {
            'torch': self.torch, 'cuequivariance_ops_torch': SimpleNamespace(),
            'nvalchemi.models.mace': SimpleNamespace(
                MACEWrapper=constructor, _mace_uses_cueq=lambda m: isinstance(m, _Model)),
            'mace.modules.wrapper_ops': SimpleNamespace(with_cueq_conv_fusion=self.fusion),
        })
        modules.start()
        self.addCleanup(modules.stop)

    def load(self, rank):
        stats = {}
        wrapper = load_mace(self.checkpoint, directory=self.cache, rank=rank, stats=stats)
        self.assertGreaterEqual(stats['model_cache_seconds'], 0)
        return wrapper, stats

    def test_publish_then_restore_private_models_with_fused_forward(self):
        first, published = self.load(0)
        self.assertEqual(published['model_cache'], 'published')
        for rank in (1, 2):
            restored, stats = self.load(rank)
            self.assertEqual(stats['model_cache'], 'hit')
            self.assertEqual(stats['model_cache_rebound'], 2)
            self.assertIsNot(first.model, restored.model)
            self.assertEqual(restored.model.device, 'cuda:0')
            self.assertFalse(restored.train)
            for layer in restored.model.interactions:
                self.assertEqual(layer.conv_tp.forward(None, None, None, 123), 123)
        self.convert.assert_called_once_with(
            self.checkpoint, device='cuda:0', dtype='fp32', enable_cueq=True, compile_model=False)
        self.assertEqual(self.torch.load.call_args.kwargs['map_location'], 'cpu')

    def test_disabled_missing_changed_and_corrupt_never_deserialize(self):
        stats = {}
        load_mace(self.checkpoint, stats=stats)
        self.assertEqual(stats['model_cache'], 'disabled')
        self.assertEqual(self.load(1)[1]['model_cache_error'], 'FileNotFoundError')
        self.load(0)
        self.checkpoint.write_bytes(b'other')
        self.assertEqual(self.load(2)[1]['model_cache_error'], 'FileNotFoundError')
        self.checkpoint.write_bytes(b'mace')
        next(self.cache.iterdir()).write_bytes(b'corrupted')
        self.assertEqual(self.load(3)[1]['model_cache_error'], 'ValueError')
        self.torch.load.assert_not_called()

    def test_failed_publication_does_not_leave_partial_cache(self):
        with patch('relaxos.adapters.mace_cache.os.replace', side_effect=OSError):
            wrapper, stats = self.load(0)
        self.assertEqual(stats['model_cache'], 'fallback')
        self.assertIsInstance(wrapper.model, _Model)
        self.assertEqual(list(self.cache.iterdir()), [])

    def test_failed_rebind_uses_fresh_model(self):
        self.load(0)
        self.fusion.side_effect = None
        _, stats = self.load(1)
        self.assertEqual(stats['model_cache'], 'fallback')
        self.assertEqual(stats['model_cache_error'], 'ValueError')
        self.assertEqual(self.convert.call_count, 2)

    def test_placement_failure_does_not_retry(self):
        self.load(0)
        with patch.object(_Model, 'to', side_effect=RuntimeError('device failure')):
            with self.assertRaisesRegex(RuntimeError, 'device failure'):
                self.load(1)
        self.convert.assert_called_once()

    @unittest.skipUnless(os.name == 'posix', 'POSIX directory modes')
    def test_non_private_directory_rejected_before_unpickle(self):
        self.load(0)
        self.cache.chmod(0o755)
        _, stats = self.load(1)
        self.assertEqual(stats['model_cache_error'], 'PermissionError')
        self.torch.load.assert_not_called()
