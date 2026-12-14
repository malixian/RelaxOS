"""Optional native CPU metadata test; no CUDA context is created."""
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

from relaxos.run_chgnet import prepare_manifest
from relaxos.run_mace import prepare_mace


@unittest.skipUnless(importlib.util.find_spec('ase') and importlib.util.find_spec('chgnet'),
                     'Scientific CPU dependencies not installed')
class ManifestTests(unittest.TestCase):
    def test_mace_uses_periodic_six_angstrom_graph_without_virtual_nodes(self):
        from ase import Atoms
        from ase.io import write
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            # A single atom has six periodic images at 5.5 A, none at 6.5 A.
            for a in (5.5, 6.5):
                write(root/f'{a}.cif', Atoms('Cu', cell=[a]*3, pbc=True))
            manifest = root/'paths.json'
            manifest.write_text(json.dumps(['5.5.cif', '6.5.cif']))
            rows = prepare_mace(manifest, workers=2)
            self.assertEqual([(x['natoms'], x['edges'], x['angles']) for x in rows],
                             [(1, 6, 0), (1, 0, 0)])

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
