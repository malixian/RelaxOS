"""RelaxOS persistent worker for the native HIP/FastEq MACE workflow."""
import importlib.util
import math
import os
from pathlib import Path
import time

from ..adaptive import GraphCost, _item_bound
from .chgnet_runner import CHGNetRunner, allocator_deltas
from .mace_runner import MACELease

MAX_ATOMS = 2048  # Validated physical layout ceiling, independent of the current batch.
FMAX = 0.1


def validate_hip_mace():
    """Check the installed Hygon probes and prebuilt neighbors before spawning.

    Only the external neighbor manifest is imported here. It uses the Python
    standard library. Actual GPU, model and shared library loads stay in workers.
    """
    backend = os.environ.get('FASTEQ_CODEGEN_BACKEND', 'native').strip().lower()
    if backend not in ('native', 'hip', 'cpp', 'cuda'):
        raise RuntimeError('Set FASTEQ_CODEGEN_BACKEND=native for HIP MACE')
    if os.environ.get('FASTEQ_INFERENCE', '1').strip().lower() not in ('1', 'true', 'on', 'yes'):
        raise RuntimeError('Set FASTEQ_INFERENCE=1 for HIP MACE')
    required = ('torch', 'ase', 'mace', 'nvalchemi', 'nvalchemiops', 'fasteq', 'triton',
                'cuequivariance', 'cuequivariance_torch', 'mace_native_neighbors',
                'mace_catl_model', 'mace_batched_adapter', 'mace_batched_geometry')
    missing = [name for name in required if importlib.util.find_spec(name) is None]
    if missing:
        raise RuntimeError('Check the HIP environment and alchemi_hygon probes on PYTHONPATH. '
                           'Missing packages: ' + ', '.join(missing))
    from mace_native_neighbors import NEIGHBOR_MODULES

    root = os.environ.get('NVALCHEMI_HIP_CELL_SCAN_BUILD_DIR')
    setup = 'Run python -m relaxos.prepare_hip and source hip_cache/env.sh'
    if not root:
        raise RuntimeError('Missing NVALCHEMI_HIP_CELL_SCAN_BUILD_DIR. ' + setup)
    base = Path(root).resolve().parent
    for component, _, name in NEIGHBOR_MODULES:
        variable = f'NVALCHEMI_HIP_{component}_BUILD_DIR'
        folder = os.environ.get(variable)
        if not folder or Path(folder).resolve() != base / component:
            raise RuntimeError(f'Missing or mismatched {variable}. {setup}')
        library = base / component / (name + '.so')
        if not library.is_file():
            raise RuntimeError(f'Missing HIP neighbor library {library}. {setup}')


def _result_row(item, updates, reason, energy, force, steps):
    if (reason not in (1, 2) or not math.isfinite(force) or force < 0 or
            not math.isfinite(energy) or (force < FMAX) != (reason == 1)
            or not 0 <= updates <= steps or (reason == 2 and updates != steps)):
        raise ValueError(f"Invalid terminal state for {item['id']}: {reason}, {updates}, {force}")
    return dict(id=item['id'], original_filename=item['path'], natoms=item['natoms'],
                energy=energy, energy_per_atom_eV=energy/item['natoms'], fmax=force,
                steps=int(updates), converged=(reason == 1))


def make_model(checkpoint, lease, cost, layout_max_atoms=MAX_ATOMS):
    import mace_batched_adapter
    import mace_catl_model

    # The installed factory is process-local. Its layout limit is an upper
    # bound only. The sampler receives the actual per-cohort atom budget.
    original = mace_catl_model.make_adapter
    try:
        mace_batched_adapter.install(max_atoms=layout_max_atoms)
        adapter = mace_catl_model.make_adapter(checkpoint, "fasteq")
    finally:
        mace_catl_model.make_adapter = original

    class LeasedAdapter(adapter):
        def forward(self, data, **kwargs):
            atoms = data.positions.shape[0] - 3 * data.num_graphs
            if not 0 < atoms <= self.atom_cap:
                raise RuntimeError(f"Physical batch {atoms} exceeds cap {self.atom_cap}")
            with lease.evaluation(atoms, self.estimate):
                return super().forward(data, **kwargs)

    def pre_forward(module, args):
        # Physical HIP graph is now available, before MLIP autograd starts.
        batch = args[0]
        lease.ensure_peak(cost.predict(batch.positions.shape[0], batch.neighbor_list.shape[0], 0))

    model = LeasedAdapter(device="cuda:0").eval()
    model.physical_model.register_forward_pre_hook(pre_forward)
    return model


class HygonRunner(CHGNetRunner):
    """One FastEq model per worker. The process and model survive batch changes."""

    def __init__(self, context):
        import torch

        if not getattr(torch.version, 'hip', None) or torch.cuda.device_count() != 1:
            raise RuntimeError("Expected one visible HIP DCU")
        self.torch = torch
        self.layout_max_atoms = int(context.get('layout_max_atoms', MAX_ATOMS))
        self.step_limit = int(context.get('step_limit', 100))
        if min(self.step_limit, self.layout_max_atoms) < 1:
            raise ValueError('Positive step_limit and layout_max_atoms required')
        os.environ.setdefault('FASTEQ_CODEGEN_BACKEND', 'native')
        os.environ.setdefault('FASTEQ_INFERENCE', '1')
        os.environ.setdefault('FASTEQ_UNIFORM1D_PARALLEL_COMPILE', '0')
        torch.set_num_threads(int(context.get("torch_threads", 1)))
        torch._dynamo.config.disable = True
        torch.manual_seed(0)
        self.client = MACELease()
        try:
            start = time.perf_counter()
            cal = self.client.model
            self.cost = GraphCost(cal["coefficients_GiB"], cal["train_max_positive_residual_GiB"])
            self.model = make_model(context["checkpoint"], self.client, self.cost,
                                    self.layout_max_atoms)
            runtime = self.model.runtime
            if (runtime.get("backend") != "fasteq" or runtime.get("neighbor_backend") != "hip"
                    or runtime.get("model_dtype") != "torch.float32"):
                raise RuntimeError("Expected a native FastEq FP32 model with HIP neighbors")
            self.model_stats = dict(model_init_seconds=time.perf_counter()-start,
                                    checkpoint_sha256=self.model.runtime["checkpoint_sha256"],
                                    backend="fasteq", neighbor_backend="hip")
            self.client.stats.update(self.model_stats)
        except BaseException:
            self.client.close()
            raise

    def memory(self):
        return {**super().memory(), **self.model_stats}

    def _limits(self, items, config):
        cap = config['max_atoms']
        steps = config.get('_warmup_steps', self.step_limit)
        if (not items or type(cap) is not int or not 0 < cap <= self.layout_max_atoms
                or any(not 0 < item['natoms'] <= cap for item in items)):
            raise ValueError(f'Invalid physical batch. Expected 1..{self.layout_max_atoms} atoms')
        if type(steps) is not int or steps < 1:
            raise ValueError('Expected a positive step limit')
        return cap, steps

    def run(self, items, config):
        cap, steps = self._limits(items, config)
        from ase.io import read
        from nvalchemi.data import AtomicData
        from nvalchemi.dynamics import FusedStage
        from nvalchemi.dynamics.base import DynamicsStage
        from nvalchemi.dynamics.optimizers.ase_fire import ASECompatibleFIRE
        from nvalchemi.dynamics.sampler import SizeAwareSampler
        from nvalchemi.dynamics.sinks import HostMemory

        torch, cuda = self.torch, self.torch.cuda
        self.model.atom_cap = cap
        self.model.estimate = 1.10 * _item_bound(items, self.cost)(cap)
        systems, rows = [], []
        for i, item in enumerate(items):
            atoms = read(item["path"])
            n = len(atoms)
            if n != item["natoms"] or not atoms.pbc.all() or n > cap:
                raise ValueError(f"Unexpected CIF metadata for {item['id']}")
            q = torch.cat((torch.tensor(atoms.positions, dtype=torch.float64),
                           torch.zeros(3, 3, dtype=torch.float64)))
            data = AtomicData(positions=q,
                              atomic_numbers=torch.tensor([*atoms.numbers, 1, 1, 1]),
                              atomic_masses=torch.ones(n+3, dtype=q.dtype),
                              velocities=torch.zeros_like(q), forces=torch.zeros_like(q),
                              energy=torch.zeros(1, 1, dtype=q.dtype),
                              cell=torch.tensor(atoms.cell.array, dtype=q.dtype)[None],
                              pbc=torch.ones(1, 3, dtype=torch.bool))
            for key, value in (("source_index", i), ("relax_steps", 0), ("exit_reason", 0)):
                data.add_system_property(key, torch.tensor([[value]], dtype=torch.long))
            data.add_system_property("generalized_fmax", torch.tensor([[float("inf")]], dtype=q.dtype))
            systems.append(data)

        class Dataset:
            def __len__(self):
                return len(systems)

            def get_metadata(self, i):
                return items[i]["natoms"], 0

            def __getitem__(self, i):
                return systems[i].clone(), {}

        class PhysicalSampler(SizeAwareSampler):
            def get_batch_atom_counts(self, batch):
                return batch.num_nodes_per_graph - 3

        class Sink(HostMemory):
            def write(self, batch, mask=None):
                # Copy scalar outputs only. No output CIFs or device tensors
                # accumulate across tasks in this persistent worker.
                fields = (batch.source_index, batch.relax_steps, batch.exit_reason,
                          batch.energy, batch.generalized_fmax)
                selected = torch.cat([x.reshape(-1, 1).double() for x in fields], dim=1)
                if mask is not None:
                    selected = selected[mask.reshape(-1).bool()]
                for index, updates, reason, energy, force in selected.tolist():
                    item = items[int(index)]
                    rows.append(_result_row(item, updates, reason, energy, force, steps))

        class CountSteps:
            stage = DynamicsStage.BEFORE_STEP
            frequency = 1

            def __call__(self, ctx, stage):
                b = ctx.batch
                b.relax_steps[b.status.flatten() == 0] += 1

        class Evaluate:
            stage = DynamicsStage.AFTER_COMPUTE
            frequency = 1

            def __call__(self, ctx, stage):
                b = ctx.batch
                values = torch.zeros(b.num_graphs, device=b.device, dtype=b.positions.dtype)
                values.scatter_reduce_(0, b.batch_idx.long(), b.forces.norm(dim=-1), reduce="amax")
                active = b.status.flatten() == 0
                b.generalized_fmax[active, 0] = values[active]
                finite = torch.isfinite(values) & torch.isfinite(b.energy.flatten())
                reasons = torch.where(~finite, 3, torch.where(values < FMAX, 1,
                                      torch.where(b.relax_steps.flatten() >= steps, 2, 0)))
                finished = active & (reasons > 0)
                b.exit_reason[finished, 0] = reasons[finished]
                b.status[finished, 0] = 1

        refill_seconds = 0.

        class Stage(FusedStage):
            def refill_check(self, batch, exit_status):
                nonlocal refill_seconds
                t = time.perf_counter()
                try:
                    return super().refill_check(batch, exit_status)
                finally:
                    refill_seconds += time.perf_counter()-t

        sampler = PhysicalSampler(Dataset(), max_atoms=cap, shuffle=False)
        fire = ASECompatibleFIRE(model=self.model, dt=.1, backend="torch_reference", device_type="cuda")
        stage = Stage([(0, fire)], sampler=sampler, sinks=[Sink(capacity=len(items))],
                      refill_frequency=config["refill"], device_type="cuda")
        stage.register_hook(CountSteps())
        stage.register_hook(Evaluate())
        before = dict(self.client.stats)
        prev_fast = self.model.fasteq_calls
        old = cuda.memory_stats()
        cuda.reset_peak_memory_stats()
        began = time.perf_counter()
        result = stage.run(batch=sampler.build_initial_batch().to("cuda:0"),
                           n_steps=steps*len(items)+1)
        cuda.synchronize()
        elapsed = time.perf_counter()-began
        new = cuda.memory_stats()
        if (result is not None or len(rows) != len(items) or
                {r["id"] for r in rows} != {i["id"] for i in items}):
            raise RuntimeError(f"Incomplete cohort: {len(rows)}/{len(items)} rows")

        def diff(k):
            return self.client.stats[k]-before[k]

        fast = self.model.fasteq_calls - prev_fast
        calls, work = diff("model_calls"), diff("graph_atoms_total")
        if calls < 1 or fast < 1 or not 0 < work <= cap*calls:
            raise RuntimeError("Missing FastEq work or invalid batch accounting")
        self.client.stats["fasteq_calls"] = self.model.fasteq_calls
        metrics = dict(atom_steps=work, model_calls=calls, iterations=stage.step_count,
                       steps=sum(r["steps"] for r in rows), fasteq_calls=fast,
                       refill_fraction=min(1., refill_seconds/max(elapsed, 1e-9)),
                       occupancy=work/(cap*calls), pressure=diff("lease_wait_seconds") > elapsed*.1,
                       lease_wait_seconds=diff("lease_wait_seconds"), lease_topups=diff("lease_topups"),
                       peak_allocated_gib=cuda.max_memory_allocated()/2**30,
                       peak_reserved_gib=cuda.max_memory_reserved()/2**30)
        metrics.update(allocator_deltas(old, new))
        return dict(rows=rows, metrics=metrics)
