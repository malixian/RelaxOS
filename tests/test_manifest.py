"""Optional native CPU metadata test; no CUDA context is created."""
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

from relaxos.run_chgnet import prepare_manifest


@unittest.skipUnless(importlib.util.find_spec('ase') and importlib.util.find_spec('chgnet'),
                     'Scientific CPU dependencies not installed')
class ManifestTests(unittest.TestCase):
    def test_parallel_metadata_preserves_order_features_and_cpu_only_execution(self):
        from ase.build import bulk
        from ase.io import write
        import torch

        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            for i in range(4):write(root/f'{i}.cif',bulk('Cu','fcc',a=3.6+i*.01))
            manifest=root/'manifest.json'
            manifest.write_text(json.dumps([f'{i}.cif' for i in range(4)]))
            serial=prepare_manifest(manifest,workers=1)
            parallel=prepare_manifest(manifest,workers=2)
            self.assertEqual(serial,parallel)
            self.assertEqual([x['id'] for x in parallel],['0','1','2','3'])
            self.assertTrue(all(x['edges']>0 and x['angles']>0 for x in parallel))
            self.assertFalse(torch.cuda.is_initialized())
