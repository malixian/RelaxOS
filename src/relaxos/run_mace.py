"""Run elastic MACE-MP-0 medium (cuEquivariance, FP32) on one GPU."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import tempfile

from .adaptive import GraphCost
from .elastic import ElasticPool
from .gpu import GPUResource
from .pool import cpu_capacity


@contextmanager
def model_cache(enabled):
    """One private cache per pool, cleaned up after all GPU children exit."""
    if not enabled:
        yield None
        return
    shared = Path('/dev/shm')
    try:
        directory = (shared if shared.is_dir() and os.access(shared, os.W_OK)
                     and shutil.disk_usage(shared).free >= 64 * 2**20 else None)
        cache = tempfile.TemporaryDirectory(prefix='relaxos_mace_', dir=directory)
    except OSError:
        cache = tempfile.TemporaryDirectory(prefix='relaxos_mace_')
    with cache as path:
        yield path


def graph_metadata(entry):
    from ase.io import read
    from ase.neighborlist import neighbor_list

    index, path = entry
    atoms = read(path)
    edges = neighbor_list('i', atoms, 6.0, self_interaction=False)
    return dict(id=str(index), path=str(path), natoms=len(atoms), edges=len(edges), angles=0)


def prepare_mace(manifest, workers=None):
    manifest = Path(manifest).resolve()
    paths = json.loads(manifest.read_text())
    if not isinstance(paths, list) or not paths or not all(isinstance(x, str) for x in paths):
        raise ValueError('Expected a nonempty JSON array of CIF paths')
    work = enumerate((manifest.parent / x).resolve() for x in paths)
    if workers is None:
        workers = min(8, cpu_capacity(), max(1, len(paths)//128))
    if workers == 1:
        return list(map(graph_metadata, work))
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('spawn')) as executor:
        return list(executor.map(graph_metadata, work, chunksize=max(1, len(paths)//(4*workers))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--initial-workers', type=int, default=10)
    parser.add_argument('--initial-atoms', type=int, default=512)
    parser.add_argument('--ceiling', type=int, default=16)
    parser.add_argument('--max-standby', type=int, default=2,
                        help='Maximum speculative workers within --ceiling (0 for synchronous growth)')
    parser.add_argument('--no-model-cache', action='store_true',
                        help='Convert the checkpoint independently in every GPU process')
    parser.add_argument('--batched-frechet', action='store_true')
    args = parser.parse_args()
    if min(args.initial_workers, args.initial_atoms, args.ceiling) < 1:
        parser.error('Worker and atom limits must be positive')
    if args.max_standby < 0:
        parser.error('Expected a nonnegative standby limit')
    if not args.checkpoint.is_file():
        parser.error('Supply a local MACE-MP-0 medium checkpoint')
    if args.output.exists() and any(args.output.iterdir()):
        parser.error('Use an empty output directory')
    os.environ['MACE_CHECKPOINT'] = str(args.checkpoint.resolve())
    items = prepare_mace(args.manifest)
    args.output.mkdir(exist_ok=True, parents=True)
    (args.output/'prepared_manifest.json').write_text(json.dumps(items))
    # H100 starting estimate, units per 512 physical atoms and 10k directed edges.
    cost = GraphCost((.15, .12, .18, 0), .12)
    ceiling = min(args.ceiling, cpu_capacity())
    resource = GPUResource(args.output, gpu=args.gpu, model=cost, ceiling=ceiling, elastic=True)
    try:
        with model_cache(not args.no_model_cache and ceiling > 1) as cache_dir:
            pool = ElasticPool('relaxos.adapters.mace_runner:MACERunner', resource, args.output,
                               context=dict(batched_frechet=args.batched_frechet,
                                            model_cache_dir=cache_dir),
                               ceiling=ceiling, model=cost, start_method='forkserver',
                               preload=('torch', 'numpy', 'ase.io'),
                               initial_workers=args.initial_workers, initial_atoms=args.initial_atoms,
                               max_standby=args.max_standby)
            print(json.dumps(pool.run(items), indent=2))
    finally:
        resource.close()


if __name__ == '__main__':
    main()
