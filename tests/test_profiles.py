import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from relaxos import performance


def device(**changes):
    fields = dict(backend='hip', device='BW1000 64G', arch='gfx936',
                  total_bytes=64*2**30, torch='2.10', runtime='7.2',
                  driver='7', dtk='26.10', index=0, uuid='card-0')
    return {**fields, **changes}


class ProfileTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.ckpt = self.root/'weights'
        self.ckpt.write_bytes(b'v1')

    def store(self, card=None, **extra):
        from relaxos.profiles import ProfileStore, identity
        key = identity(card or device(), 'mace', self.ckpt)
        return ProfileStore(self.root, {**key, **extra})

    def test_matris_mode_and_graph_backend_partition_only_matris(self):
        from relaxos.profiles import ProfileStore, identity
        card = device(backend='cuda')
        def profile(model):
            return ProfileStore(self.root, identity(card, model, self.ckpt)).path
        with patch.dict(os.environ):
            os.environ.pop('MATRIS_MODE', None)
            os.environ.pop('MATRIS_GRAPH_BACKEND', None)
            default = profile('matris')
            mace = profile('mace')
            os.environ.update(MATRIS_MODE='fast', MATRIS_GRAPH_BACKEND='cuda')
            self.assertEqual(profile('matris'), default)
            for key, value in [('MATRIS_MODE','reference'), ('MATRIS_GRAPH_BACKEND','cpu')]:
                with self.subTest(key=key), patch.dict(os.environ, {key:value}):
                    self.assertNotEqual(profile('matris'), default)
                    self.assertEqual(profile('mace'), mace)

    def test_same_hardware_reuses_without_sharing_across_incompatible_devices(self):
        self.assertTrue(hasattr(performance.PerformanceModel, 'from_data'))
        store = self.store()
        self.assertIsNone(store.load(4))
        store.save({(4, 512): performance.Estimate(1600, 18)}, 4, 1.2)
        other = self.store(device(index=3, uuid='other-card'))
        profile, factor = other.load(4)
        self.assertEqual(profile.predict(4,512).rate,1600)
        self.assertEqual(factor,1.2)
        self.assertIsNone(store.load(8))  # insufficient exploration for larger pool
        for change in [dict(arch='gfx942'), dict(driver='8'), dict(torch='2.11'),
                       dict(total_bytes=32*2**30), dict(backend='cuda'), dict(dtk='26.04')]:
            with self.subTest(change=change):
                self.assertIsNone(self.store(device(**change)).load(4))
        self.assertIsNone(self.store(precision='fp64').load(4))
        self.ckpt.write_bytes(b'v2')
        self.assertIsNone(self.store().load(4))

    def test_local_source_changes_invalidate_unversioned_runtime(self):
        from relaxos import profiles
        adapters = self.root/'adapters'
        adapters.mkdir()
        entry = adapters/'mace_catl_model.py'
        entry.write_text('one')
        with patch('sys.path', [str(adapters)]):
            key1 = self.store().key
            entry.write_text('two')
            key2 = self.store().key
        self.assertNotEqual(key1, key2)
        self.assertNotIn(str(self.root),json.dumps(key2))

    def test_invalid_metadata_or_corrupt_file_triggers_new_probe(self):
        store = self.store()
        store.save({(1, 512): performance.Estimate(1600, 18)}, 1, 1)
        data = json.loads(store.path.read_text())
        for bad in ['{', 'null', json.dumps({**data, 'identity': {}}),
                    json.dumps({**data,'entries':[]}),json.dumps({**data,'factor':-1})]:
            store.path.write_text(bad)
            self.assertIsNone(store.load(1))
        self.assertFalse(any(p.suffix=='.tmp' for p in store.path.parent.iterdir()))

    def test_feedback_is_merged_and_bad_or_partial_waves_are_excluded(self):
        store = self.store()
        store.save({(2,512):performance.Estimate(1600,10)},2,1)
        rows = [dict(p=2,b=512,rate=1300,peak=13),dict(p=2,b=512,rate=1500,peak=11)]
        for row in rows:
            self.store().update([row],1.25)
        p,f = store.load(2)
        self.assertEqual(p.history[2,512],performance.Estimate(1400,13))
        self.assertEqual(f,1.25)
        self.assertEqual(p.predict(2,512).rate,1600)
        self.assertNotIn(str(self.ckpt),store.path.read_text())
