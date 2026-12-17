"""Persistent CHGNet runner using the existing NVALCHEMI FIRE/Frechet backend."""

import copy
import gc
import time


def allocator_deltas(before, after):
    """Report allocator pressure for this probe or cohort, excluding older work."""
    return {k: after.get(k, 0)-before.get(k, 0) for k in ('num_ooms', 'num_alloc_retries')}


class CHGNetRunner:
    def __init__(self, context):
        import torch
        from .nvalchemi import CHGNetFrechet

        self.torch = torch
        torch.set_num_threads(1)
        torch.manual_seed(0)
        self.model = CHGNetFrechet(device='cuda:0').eval()
        self.client = self.model.lease_manager

    def memory(self):
        return dict(reserved_gib=self.torch.cuda.memory_reserved()/2**30,
                    peak_gib=self.torch.cuda.max_memory_reserved()/2**30)

    def idle(self):
        gc.collect()
        self.client.idle()

    def service_idle(self):
        self.client.service_idle()

    def close(self):
        self.client.close()

    def profile(self,items,config):
        # Fresh data and a disposable optimizer; these rows are never published.
        # Production calls never receive _warmup_steps and retain max_steps=100.
        return self.run(items,dict(config,_warmup_steps=config.get('_profile_steps',5)))['metrics']

    def run(self, items, config):
        from ase.io import read
        from nvalchemi.data import AtomicData
        from nvalchemi.dynamics import ConvergenceHook, FusedStage, HostMemory, SizeAwareSampler
        from nvalchemi.dynamics.optimizers.ase_fire import ASECompatibleFIRE

        torch = self.torch
        data = []
        for index, item in enumerate(items):
            atoms = read(item['path'])
            if len(atoms) != item['natoms']:
                raise ValueError('Structure changed after graph metadata preparation')
            positions = torch.cat((torch.tensor(atoms.positions, dtype=torch.float64),
                                   torch.zeros(3, 3, dtype=torch.float64)))
            datum = AtomicData(positions=positions,
                atomic_numbers=torch.cat((torch.tensor(atoms.numbers), torch.ones(3, dtype=torch.long))),
                atomic_masses=torch.ones(len(atoms)+3, dtype=torch.float64),
                cell=torch.tensor(atoms.cell.array, dtype=torch.float64)[None],
                pbc=torch.tensor(atoms.pbc)[None], forces=torch.zeros_like(positions),
                velocities=torch.zeros_like(positions), energy=torch.zeros(1, 1, dtype=torch.float64))
            datum.add_system_property('file_index', torch.tensor([[index]], dtype=torch.long))
            data.append(datum)

        class Dataset:
            def __len__(self):
                return len(data)

            def get_metadata(self, i):
                # Include the three generalized cell nodes in native sampler
                # accounting; max_atoms below adds three only once per batch.
                return items[i]['natoms']+3, 0

            def __getitem__(self, i):
                return copy.deepcopy(data[i]).to('cuda:0'), {}

        rows = []

        class Sink(HostMemory):
            def __init__(self):
                super().__init__(len(items))

            def __len__(self):
                return 0

            def write(self, batch, mask=None):
                norms = batch.forces.norm(dim=-1)
                fmax = torch.zeros(batch.num_graphs, device=norms.device, dtype=norms.dtype)
                fmax.scatter_reduce_(0, batch.batch_idx.long(), norms, reduce='amax', include_self=True)
                selected = torch.where(mask)[0] if mask is not None else torch.arange(batch.num_graphs)
                for j in selected.tolist():
                    item = items[int(batch.file_index.view(-1)[j])]
                    energy, force = float(batch.energy.view(-1)[j]), float(fmax[j])
                    rows.append(dict(id=item['id'], original_filename=item['path'], natoms=item['natoms'],
                        energy=energy, energy_per_atom_eV=energy/item['natoms'],
                        fmax=force, converged=force < .1))

        refill_seconds = 0

        class Stage(FusedStage):
            def refill_check(self, batch, exit_status):
                nonlocal refill_seconds
                begun = time.perf_counter()
                # Ephemeral neighbor edges cannot survive resized graph selection.
                batch._storage.groups.pop('edges', None)
                try:
                    return super().refill_check(batch, exit_status)
                finally:
                    refill_seconds += time.perf_counter()-begun

        sampler = SizeAwareSampler(Dataset(), max_atoms=config['max_atoms']+3, shuffle=False)
        fire = ASECompatibleFIRE(model=self.model, dt=.1, n_steps=config.get('_warmup_steps',100),
                                 convergence_hook=ConvergenceHook.from_fmax(.1))
        stage = Stage([(0, fire)], sampler=sampler, sinks=[Sink()], refill_frequency=config['refill'])
        before = dict(self.client.stats)
        previous = torch.cuda.memory_stats()
        torch.cuda.reset_peak_memory_stats()
        begun = time.perf_counter()
        stage.run()
        torch.cuda.current_stream().synchronize()
        seconds = time.perf_counter()-begun
        calls = self.client.stats['model_calls']-before['model_calls']
        atoms_seen = self.client.stats.get('graph_atoms_total', 0)-before.get('graph_atoms_total', 0)
        lease_wait = self.client.stats['lease_wait_seconds']-before['lease_wait_seconds']
        metrics = dict(atom_steps=atoms_seen, refill_fraction=min(1, refill_seconds/max(seconds, 1e-9)),
            occupancy=min(1, atoms_seen/max(1, calls*config['max_atoms'])),
            pressure=lease_wait > seconds*.1, peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
            model_calls=calls, lease_wait_seconds=lease_wait, iterations=stage.step_count)
        metrics.update(allocator_deltas(previous, torch.cuda.memory_stats()))
        return dict(rows=rows, metrics=metrics)
