"""MatRIS 4M with live NVALCHEMI graphs, FIRE and batched Frechet cell forces.

The controller can import graph_metadata and matris_cost without initializing
CUDA. Use the same cost for GPUResource and ElasticPool. Legacy launchers
can supply the local checkpoint via MATRIS_CHECKPOINT.
"""

import os
import time

from ..adaptive import GraphCost
from .mace_runner import MACELease, MACERunner


PAIR_CUTOFF = 6.0
LINE_CUTOFF = 4.0


def matris_options():
    """Resolve the same defaults for profile identity and legacy workers."""
    return dict(mode=os.environ.get('MATRIS_MODE', 'fast'),
                graph_backend=os.environ.get('MATRIS_GRAPH_BACKEND', 'cuda'))


def matris_cost():
    """H100 FP32 E/F/S starting estimate, before GraphCost's safety margin.

    Units are GiB per intercept, 512 atoms, 10k directed edges, and 10k
    directed angles. Calibrated conservatively against the 4M static sweep.
    Variable-cell graphs can grow; the lease is checked on each live graph.
    """
    return GraphCost((.15, .10, .27, .34), residual=.25)


def _angle_count(natoms, centers, distances):
    # Match MatRIS build_graph_tensors_gpu: first edge <= cutoff, second
    # edge < cutoff, same edge excluded. Distinct periodic images count.
    inclusive = [0] * natoms
    strict = [0] * natoms
    for i, distance in zip(centers, distances):
        if distance <= LINE_CUTOFF:
            inclusive[i] += 1
            if distance < LINE_CUTOFF:
                strict[i] += 1
    return sum((n - 1) * m for n, m in zip(inclusive, strict))


def graph_metadata(entry):
    """Compute initial graph sizes for one (index, CIF path) pair on CPU."""
    from ase.io import read
    from ase.neighborlist import neighbor_list

    index, path = entry
    atoms = read(path)
    centers, distances = neighbor_list('id', atoms, PAIR_CUTOFF, self_interaction=False)
    return dict(id=str(index), path=str(path), natoms=len(atoms), edges=len(centers),
                angles=_angle_count(len(atoms), centers, distances))


def _evaluate(model, graphs, client, cost, **kwargs):
    """Top up the lease with the actual topology before entering autograd."""
    atoms = sum(len(g.atomic_number) for g in graphs)
    edges = sum(len(g.atom_graph) for g in graphs)
    angles = sum(len(g.line_graph) for g in graphs)
    client.ensure_peak(cost.predict(atoms, edges, angles))
    return model(graphs, task='efs', **kwargs)


def _make_model(client, cost, stats, *, checkpoint, mode, graph_backend):
    import torch
    from ase import units
    from nvalchemi.models.base import BaseModelMixin, ModelConfig
    from nvalchemi.models.matris import MatRISWrapper
    from nvalchemi.neighbors import compute_neighbors
    from .mace_batch import decode_batch

    class StressBridge(torch.nn.Module):
        """Preserve MatRISWrapper's E/F normalization while requesting stress."""

        def __init__(self, model):
            super().__init__()
            self.model = model
            self.is_intensive = model.is_intensive
            self.stress = None

        def forward(self, graphs, *, task, **kwargs):
            if task != 'ef':
                raise ValueError(f'Unexpected MatRISWrapper task {task!r}')
            result = _evaluate(self.model, graphs, client, cost, **kwargs)
            # MatRIS returns tensile-positive GPa. Pullback expects eV/Angstrom^3.
            self.stress = torch.stack(result['s']).detach() * units.GPa
            return result

    class MatRISFrechet(torch.nn.Module, BaseModelMixin):
        def __init__(self):
            super().__init__()
            self.inner = MatRISWrapper.from_checkpoint(
                model_name=checkpoint, device='cuda:0',
                mode=mode, graph_backend=graph_backend, skin=0.0).eval()
            if (self.inner.cutoff, self.inner.line_cutoff) != (PAIR_CUTOFF, LINE_CUTOFF):
                raise ValueError('MatRIS checkpoint cutoffs disagree with graph metadata')
            base = self.inner.model
            base.requires_grad_(False)
            if not all(p.is_cuda and p.dtype == torch.float32 for p in base.parameters()):
                raise RuntimeError('Expected MatRIS FP32 CUDA parameters')
            self.inner.model = StressBridge(base)
            self.model_config = ModelConfig(
                outputs=frozenset({'energy', 'forces'}), active_outputs={'energy', 'forces'},
                autograd_outputs=frozenset(), autograd_inputs=frozenset(),
                required_inputs=frozenset({'cell'}), supports_pbc=True, needs_pbc=True,
                neighbor_config=None)
            stats.update(model_cache='disabled', mode=mode, graph_backend=graph_backend,
                         pairwise_cutoff=self.inner.cutoff,
                         three_body_cutoff=self.inner.line_cutoff)

        @property
        def embedding_shapes(self):
            return {}

        def compute_embeddings(self, *args, **kwargs):
            raise NotImplementedError

        def physical_efs(self, batch):
            compute_neighbors(batch, config=self.inner.model_config.neighbor_config)
            bridge = self.inner.model
            try:
                with torch.enable_grad():
                    result = self.inner(batch)
                stress = bridge.stress
                if stress is None or stress.shape != (batch.num_graphs, 3, 3):
                    raise ValueError('Invalid MatRIS stress output')
                return result['energy'].detach(), result['forces'].detach(), stress
            finally:
                bridge.stress = None

        def forward(self, data, **kwargs):
            self.adapt_input(data, **kwargs)
            counts = data.num_nodes_per_graph.tolist()
            atoms = sum(counts) - 3 * len(counts)
            with client.evaluation(atoms, self.estimate):
                batch, geometry = decode_batch(data, counts)
                energy, cartesian, stress = self.physical_efs(batch)
                forces = geometry.pullback(cartesian, stress)
                return self.adapt_output(dict(energy=energy.double(), forces=forces), data)

    return MatRISFrechet().eval()


class MatRISRunner(MACERunner):
    """Use the same worker accounting and Frechet optimizer as the MACE adapter."""

    def __init__(self, context):
        if not context.get('batched_frechet', True):
            raise ValueError('MatRIS requires batched_frechet=True')
        checkpoint = context.get('checkpoint') or os.environ.get('MATRIS_CHECKPOINT')
        if not checkpoint:
            raise ValueError('Supply a local MATRIS_CHECKPOINT')
        import torch

        self.torch = torch
        torch.set_num_threads(1)
        torch.manual_seed(0)
        self.client = MACELease()
        try:
            calibration = self.client.model
            self.cost = GraphCost(calibration['coefficients_GiB'],
                                  calibration['train_max_positive_residual_GiB'])
            if self.cost.coefficients[3] <= 0:
                raise ValueError('MatRIS requires an angle-aware estimator; use matris_cost()')
            start = time.perf_counter()
            self.model_stats = {}
            options = context.get('matris_options') or matris_options()
            self.model = _make_model(self.client, self.cost, self.model_stats,
                                     checkpoint=checkpoint, **options)
            self.model_stats['model_init_seconds'] = time.perf_counter() - start
            self.client.stats.update(self.model_stats)
        except BaseException:
            self.client.close()
            raise
