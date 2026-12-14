"""MACE-MP cuEquivariance runner for NVALCHEMI FIRE and Frechet coordinates."""

from contextlib import contextmanager
import os
import time

from ..adaptive import GraphCost, _item_bound
from ..client import LeaseClient
from .chgnet_runner import CHGNetRunner
from .mace_cache import load_mace


class MACELease(LeaseClient):
    """Keep credit across asynchronous forwards, fencing before it can be reused elsewhere."""

    def __init__(self):
        super().__init__()
        self.stats.update(lease_topups=0, graph_atoms_total=0)

    def _fence(self):
        self.torch.cuda.current_stream().synchronize()

    @contextmanager
    def evaluation(self, atoms, estimate):
        # Both estimates passed to this class exclude the manager's correction.
        peak = estimate * self.prediction_factor
        flag = self.control[self.rank]
        if flag == 1:
            self.trim()  # synchronizes before reporting the reduced reservation
        reserved = self.torch.cuda.memory_reserved() / 2**30
        if (not flag and self.remaining > 0 and time.monotonic() < self.deadline
                and max(peak, reserved) <= self.credit):
            self.stats['fast_path_calls'] += 1
        else:
            self._fence()
            self.acquire(peak)
        self.remaining -= 1
        self.stats['model_calls'] += 1
        self.stats['graph_atoms_total'] += atoms
        busy = self.workers + self.rank
        self.control[busy] = 1
        try:
            yield
        finally:
            self.control[busy] = 0
        # MACERunner uses the dynamic server, where the first call completes
        # registration without waiting for workers still to be created.
        if self.stats['model_calls'] == 1:
            self._fence()
            if self.send('warm_done')['action'] != 'ready':
                raise RuntimeError('MACE warmup requires the dynamic manager')
            self.credit = self.deadline = self.remaining = 0
            self.save()
        elif time.monotonic() - self.saved > 5:
            self.save()

    def ensure_peak(self, estimate):
        """Top up after real edges are known, before autograd work starts."""
        peak = estimate * self.prediction_factor
        if max(peak, self.torch.cuda.memory_reserved() / 2**30) <= self.credit:
            return
        self._fence()
        busy = self.workers + self.rank
        self.control[busy] = 0
        # acquire reports current reserved/allocated, including the live graph.
        self.acquire(peak)
        self.remaining -= 1
        self.stats['lease_topups'] += 1
        self.control[busy] = 1

    def close(self):
        if not self.closed:
            try:
                self._fence()
            finally:
                super().close()


def _make_model(client, cost, batched=False, *, cache_dir=None, rank=0, stats=None):
    # Importing NVALCHEMI can initialize Warp. Only run this in a GPU worker.
    import torch
    from nvalchemi.data import AtomicData, Batch
    from nvalchemi.dynamics.filters.frechet import decode, pullback
    from nvalchemi.models.base import BaseModelMixin, ModelConfig
    from nvalchemi.neighbors import compute_neighbors
    from .mace_batch import decode_batch

    class MACEFrechet(torch.nn.Module, BaseModelMixin):
        def __init__(self):
            super().__init__()
            self.inner = load_mace(os.environ['MACE_CHECKPOINT'], directory=cache_dir,
                                   rank=rank, stats=stats)
            self.inner.model_config.active_outputs = {'energy', 'forces', 'stress'}
            self.model_config = ModelConfig(
                outputs=frozenset({'energy', 'forces'}), active_outputs={'energy', 'forces'},
                autograd_outputs=frozenset(), autograd_inputs=frozenset(),
                required_inputs=frozenset({'cell'}), supports_pbc=True, needs_pbc=True,
                neighbor_config=None)

        @property
        def embedding_shapes(self):
            return {}

        def compute_embeddings(self, *args, **kwargs):
            raise NotImplementedError

        @staticmethod
        def independent(data, counts):
            physical, geometries = [], []
            start = 0
            for i, count in enumerate(counts):
                q = data.positions[start:start+count].detach().double()
                xyz, cell, _ = decode(q, data.cell[i].double())
                physical.append(AtomicData(
                    positions=xyz.float(), atomic_numbers=data.atomic_numbers[start:start+count-3],
                    cell=cell.float()[None], pbc=data.pbc[i:i+1]))
                geometries.append((q, cell))
                start += count

            def project(cartesian, stress):
                forces, start = [], 0
                for i, (q, cell) in enumerate(geometries):
                    n = q.shape[0] - 3
                    forces.append(pullback(q, cell, cartesian[start:start+n].detach().double(),
                                           stress[i].detach().double()))
                    start += n
                return torch.cat(forces)

            return Batch.from_data_list(physical, device=data.device), project

        def forward(self, data, **kwargs):
            self.adapt_input(data, **kwargs)
            counts = data.num_nodes_per_graph.tolist()
            atoms = sum(counts) - 3 * len(counts)
            with client.evaluation(atoms, self.estimate):
                if batched:
                    batch, geometry = decode_batch(data, counts)
                    project = geometry.pullback
                else:
                    batch, project = self.independent(data, counts)
                compute_neighbors(batch, config=self.inner.model_config.neighbor_config)
                # Native COO is [edges, 2]. No CHGNet-style explicit angle graph.
                client.ensure_peak(cost.predict(atoms, batch.neighbor_list.shape[0], 0))
                with torch.enable_grad():
                    result = self.inner(batch)
                forces = project(result['forces'], result['stress'])
                return self.adapt_output(dict(energy=result['energy'].detach().double(),
                                              forces=forces), data)

    return MACEFrechet().eval()


class MACERunner(CHGNetRunner):
    """Reuse the native sampler, optimizer, convergence checks and result sink."""

    def __init__(self, context):
        import torch

        self.torch = torch
        torch.set_num_threads(1)
        torch.manual_seed(0)
        self.client = MACELease()
        calibration = self.client.model
        self.cost = GraphCost(calibration['coefficients_GiB'],
                              calibration['train_max_positive_residual_GiB'])
        try:
            start = time.perf_counter()
            self.model_stats = {}
            self.model = _make_model(
                self.client, self.cost, context.get('batched_frechet', False),
                cache_dir=context.get('model_cache_dir'), rank=self.client.rank,
                stats=self.model_stats)
            self.model_stats['model_init_seconds'] = time.perf_counter() - start
            self.client.stats.update(self.model_stats)
        except BaseException:
            self.client.close()
            raise

    def memory(self):
        return {**super().memory(), **self.model_stats}

    def run(self, items, config):
        # Cover any allowed subset of this cohort at the initial geometries.
        # The 10% cushion absorbs modest changes during variable-cell relaxation.
        self.model.estimate = 1.1 * _item_bound(items, self.cost)(config['max_atoms'])
        before = dict(self.client.stats)
        counters = ('num_ooms', 'num_alloc_retries')
        cuda = self.torch.cuda
        previous = cuda.memory_stats()
        result = super().run(items, config)
        current = cuda.memory_stats()
        result['metrics'].update({k: current.get(k, 0)-previous.get(k, 0) for k in counters})
        result['metrics'].update(
            atom_steps=self.client.stats['graph_atoms_total']-before['graph_atoms_total'],
            peak_reserved_gib=cuda.max_memory_reserved()/2**30,
            lease_topups=self.client.stats['lease_topups']-before['lease_topups'])
        return result
