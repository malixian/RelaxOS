"""Run CHGNet with automatically selected worker count, atom budget and refill."""

import argparse
import json
from pathlib import Path

from .adaptive import GraphCost
from .pool import AdaptivePool


def prepare_manifest(manifest):
    """Measure initial graph features on CPU; no synthetic cell compression."""
    from ase.io import read
    from chgnet.graph.converter import CrystalGraphConverter
    from pymatgen.core import Structure

    source = json.loads(Path(manifest).read_text())
    if not isinstance(source, list) or not source:
        raise ValueError('Manifest must be a nonempty JSON list of CIF paths')
    converter = CrystalGraphConverter(on_isolated_atoms='error')
    items = []
    for index, path in enumerate(source):
        path = Path(path)
        if not path.is_absolute():
            path = Path(manifest).resolve().parent/path
        atoms = read(path)
        structure = Structure(atoms.cell.array, atoms.numbers, atoms.positions, coords_are_cartesian=True)
        graph = converter(structure)
        items.append(dict(id=str(index), path=str(path.resolve()), natoms=len(atoms),
                          edges=len(graph.atom_graph), angles=len(graph.bond_graph)))
    return items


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
                            args.output, ceiling=resource.ceiling, model=model)
        summary = pool.run(items)
        print(json.dumps(summary, indent=2), flush=True)
    finally:
        resource.close()


if __name__ == '__main__':
    main()
