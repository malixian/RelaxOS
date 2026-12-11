"""Optional CPU integration probe; requires scientific extras, creates no CUDA context."""
import json
import tempfile
from pathlib import Path

from relaxos.pool import AdaptivePool
from pool_fixtures import Memory


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as directory:
        root=Path(directory)
        pool=AdaptivePool('pool_fixtures:TorchProfileRunner',Memory(),root,
            context=dict(trace=str(root/'trace')),ceiling=2,start_method='forkserver',
            preload=('relaxos._torch_preload',))
        items=[dict(id=str(i),natoms=100,edges=1000,angles=3000) for i in range(80)]
        print(json.dumps(pool.run(items)))
