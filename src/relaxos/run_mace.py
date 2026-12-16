"""Run elastic MACE-MP-0 medium (cuEquivariance) or MatRIS 4M on one GPU."""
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
from .performance import PerformanceModel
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
    return _prepare_graphs(manifest, graph_metadata, workers)


def _prepare_graphs(manifest, metadata, workers=None):
    manifest = Path(manifest).resolve()
    paths = json.loads(manifest.read_text())
    if not isinstance(paths, list) or not paths or not all(isinstance(x, str) for x in paths):
        raise ValueError('Expected a nonempty JSON array of CIF paths')
    work = enumerate((manifest.parent / x).resolve() for x in paths)
    if workers is None:
        workers = min(8, cpu_capacity(), max(1, len(paths)//128))
    if workers == 1:
        return list(map(metadata, work))
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('spawn')) as executor:
        return list(executor.map(metadata, work, chunksize=max(1, len(paths)//(4*workers))))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=('mace', 'matris'), default='mace')
    parser.add_argument('--profile', type=Path, help='Static MLIP profile.json for this GPU')
    parser.add_argument('--history', type=Path,
                        help='Optional full-relaxation combined.csv for --profile')
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--initial-workers', type=int, help='Default 10 for MACE, 2 for MatRIS')
    parser.add_argument('--initial-atoms', type=int, help='Default 512 for MACE, 1024 for MatRIS')
    parser.add_argument('--ceiling', type=int, default=16)
    parser.add_argument('--max-standby', type=int,
                        help='Speculative worker limit (MACE 2, MatRIS 0 for synchronous growth)')
    parser.add_argument('--no-model-cache', action='store_true',
                        help='Convert the checkpoint independently in every GPU process')
    parser.add_argument('--batched-frechet', action='store_true', help='Always enabled for MatRIS')
    args = parser.parse_args(argv)
    matris = args.model == 'matris'
    if args.initial_workers is None:
        args.initial_workers = 2 if matris else 10
    if args.initial_atoms is None:
        args.initial_atoms = 1024 if matris else 512
    if args.max_standby is None:
        args.max_standby = 0 if matris else 2
    if args.history and not args.profile:
        parser.error('--history requires --profile')
    if min(args.initial_workers, args.initial_atoms, args.ceiling) < 1:
        parser.error('Worker and atom limits must be positive')
    if args.max_standby < 0:
        parser.error('Expected a nonnegative standby limit')
    if not args.checkpoint.is_file():
        parser.error(f'Supply a local {args.model} checkpoint')
    if args.output.exists() and any(args.output.iterdir()):
        parser.error('Use an empty output directory')
    options = {}
    if args.profile:
        try:
            options['performance'] = PerformanceModel.from_files(
                args.profile, model=args.model, history=args.history)
        except (ValueError, OSError) as exc:
            parser.error(f'Cannot load performance data: {exc}')
    if matris:
        from .adapters import matris_runner

        os.environ['MATRIS_CHECKPOINT'] = str(args.checkpoint.resolve())
        items = _prepare_graphs(args.manifest, matris_runner.graph_metadata)
        runner = 'relaxos.adapters.matris_runner:MatRISRunner'
        cost = matris_runner.matris_cost()
    else:
        os.environ['MACE_CHECKPOINT'] = str(args.checkpoint.resolve())
        items = prepare_mace(args.manifest)
        runner = 'relaxos.adapters.mace_runner:MACERunner'
        # H100 starting estimate, units per 512 physical atoms and 10k directed edges.
        cost = GraphCost((.15, .12, .18, 0), .12)
    args.output.mkdir(exist_ok=True, parents=True)
    (args.output/'prepared_manifest.json').write_text(json.dumps(items))
    ceiling = min(args.ceiling, cpu_capacity())
    resource = GPUResource(args.output, gpu=args.gpu, model=cost, ceiling=ceiling, elastic=True)
    try:
        with model_cache(not matris and not args.no_model_cache and ceiling > 1) as cache_dir:
            pool = ElasticPool(runner, resource, args.output,
                               context=dict(batched_frechet=matris or args.batched_frechet,
                                            model_cache_dir=cache_dir),
                               ceiling=ceiling, model=cost, start_method='forkserver',
                               preload=('torch', 'numpy', 'ase.io'),
                               initial_workers=args.initial_workers, initial_atoms=args.initial_atoms,
                               max_standby=args.max_standby, **options)
            print(json.dumps(pool.run(items), indent=2))
    finally:
        resource.close()


if __name__ == '__main__':
    main()
