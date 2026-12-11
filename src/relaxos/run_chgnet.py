"""Run CHGNet with automatically selected worker count, atom budget and refill."""

import argparse
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .adaptive import GraphCost
from .pool import AdaptivePool,cpu_capacity


_converter=None


def _prepare_one(entry):
    global _converter
    from ase.io import read
    from chgnet.graph.converter import CrystalGraphConverter
    from pymatgen.core import Structure

    if _converter is None:_converter=CrystalGraphConverter(on_isolated_atoms='error')
    index,path=entry
    atoms=read(path)
    structure=Structure(atoms.cell.array,atoms.numbers,atoms.positions,coords_are_cartesian=True)
    graph=_converter(structure)
    return dict(id=str(index),path=path,natoms=len(atoms),edges=len(graph.atom_graph),angles=len(graph.bond_graph))


def prepare_manifest(manifest,workers=None):
    """Measure original graph features on CPU; preserve order, no cell compression."""
    source = json.loads(Path(manifest).read_text())
    if not isinstance(source, list) or not source:
        raise ValueError('Manifest must be a nonempty JSON list of CIF paths')
    paths=[]
    for path in source:
        path = Path(path)
        if not path.is_absolute():
            path = Path(manifest).resolve().parent/path
        paths.append(str(path.resolve()))
    workers=workers if workers is not None else min(8,cpu_capacity(),max(1,len(paths)//128))
    if workers<1:raise ValueError('Invalid metadata worker count')
    if workers==1:return [_prepare_one(x) for x in enumerate(paths)]
    method='forkserver' if 'forkserver' in multiprocessing.get_all_start_methods() else 'spawn'
    context=multiprocessing.get_context(method)
    if method=='forkserver':context.set_forkserver_preload(['relaxos._torch_preload'])
    with ProcessPoolExecutor(max_workers=workers,mp_context=context) as executor:
        return list(executor.map(_prepare_one,enumerate(paths),chunksize=max(1,len(paths)//(workers*4))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--estimator', type=Path, help='Optional graph memory calibration JSON')
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error('Use a fresh output directory')
    model = GraphCost()
    if args.estimator:
        calibration = json.loads(args.estimator.read_text())['graph_model']
        model = GraphCost(calibration['coefficients_GiB'], calibration['train_max_positive_residual_GiB'])
    print('Preparing initial CHGNet graph metadata on CPU...', flush=True)
    items = prepare_manifest(args.manifest)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output/'prepared_manifest.json').write_text(json.dumps(items, indent=2))
    from .gpu import GPUResource

    resource = GPUResource(args.output, gpu=args.gpu, model=model)
    try:
        pool = AdaptivePool('relaxos.adapters.chgnet_runner:CHGNetRunner', resource,
                            args.output, ceiling=resource.ceiling, model=model,
                            start_method='forkserver' if 'forkserver' in multiprocessing.get_all_start_methods() else 'spawn',
                            preload=('relaxos._torch_preload',))
        summary = pool.run(items)
        print(json.dumps(summary, indent=2), flush=True)
    finally:
        resource.close()


if __name__ == '__main__':
    main()
