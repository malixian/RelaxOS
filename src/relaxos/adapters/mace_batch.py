"""Vectorized, zero-pressure NVALCHEMI Frechet coordinates for MACE."""

from dataclasses import dataclass
from functools import lru_cache

import torch


@dataclass(frozen=True)
class _Layout:
    sizes: tuple
    atoms: torch.Tensor
    strain: torch.Tensor
    owner: torch.Tensor
    scale: torch.Tensor


@lru_cache(maxsize=8)
def _layout(counts, device):
    """Cache only indices, never geometry, topology, or autograd state."""
    sizes = tuple(n - 3 for n in counts)
    if not sizes or min(sizes) < 1:
        raise ValueError('Expected at least one physical atom and three cell nodes per graph')
    atoms, strain, owner = [], [], []
    start = 0
    for graph, n in enumerate(sizes):
        atoms.extend(range(start, start+n))
        strain.extend(range(start+n, start+n+3))
        owner.extend([graph] * n)
        start += n + 3
    return _Layout(sizes, torch.tensor(atoms, device=device), torch.tensor(strain, device=device),
                   torch.tensor(owner, device=device),
                   torch.tensor(sizes, dtype=torch.float64, device=device)[:, None, None])


@dataclass
class Geometry:
    layout: _Layout
    xyz: torch.Tensor
    cell: torch.Tensor
    log_deformation: torch.Tensor
    deformation: torch.Tensor

    def pullback(self, forces, stress):
        """Convert Cartesian forces and tensile-positive eV/A³ stress to FIRE coordinates."""
        layout = self.layout
        F = self.deformation.detach()
        volume = torch.linalg.det(self.cell).abs()[:, None, None]
        gradient = (volume * stress.detach().double()) @ torch.linalg.inv(F).transpose(1, 2)
        # Each graph has independent log-strain variables, so one batched VJP
        # gives the same per-crystal derivative as separate scalar contractions.
        with torch.enable_grad():
            dEdL, = torch.autograd.grad(self.deformation, self.log_deformation, gradient)
        cartesian = torch.bmm(forces.detach().double().unsqueeze(1), F[layout.owner]).squeeze(1)
        output = cartesian.new_empty((cartesian.size(0) + layout.strain.numel(), 3))
        output.index_copy_(0, layout.atoms, cartesian)
        output.index_copy_(0, layout.strain, (-dEdL / layout.scale).reshape(-1, 3))
        return output


def decode_geometry(positions, reference_cell, counts):
    """Decode flattened generalized nodes, retaining only the exponential's VJP."""
    layout = _layout(tuple(counts), positions.device)
    q = positions.detach().double()
    with torch.enable_grad():
        log_F = (q[layout.strain].reshape(-1, 3, 3) / layout.scale).requires_grad_(True)
        F = torch.matrix_exp(log_F)
    physical = F.detach()
    xyz = torch.bmm(physical[layout.owner], q[layout.atoms].unsqueeze(2)).squeeze(2)
    cell = reference_cell.detach().double() @ physical.transpose(1, 2)
    return Geometry(layout, xyz, cell, log_F, F)


def decode_batch(data, counts):
    """Construct a native contiguous physical Batch without per-crystal AtomicData."""
    from nvalchemi.data import Batch
    from nvalchemi.data.level_storage import (
        LevelSchema, MultiLevelStorage, SegmentedLevelStorage, UniformLevelStorage,
    )

    geometry = decode_geometry(data.positions, data.cell, counts)
    layout = geometry.layout
    device = geometry.xyz.device
    schema = LevelSchema()
    nodes = dict(positions=geometry.xyz.float(), atomic_numbers=data.atomic_numbers[layout.atoms])
    systems = dict(cell=geometry.cell.float(), pbc=data.pbc)
    groups = dict(
        atoms=SegmentedLevelStorage(data=nodes, device=device, attr_map=schema, validate=False,
                                    segment_lengths=list(layout.sizes), batch_idx=layout.owner),
        system=UniformLevelStorage(data=systems, device=device, attr_map=schema, validate=False),
    )
    storage = MultiLevelStorage(groups=groups, attr_map=schema, validate=False)
    keys = dict(node=set(nodes), system=set(systems), edge=set())
    return Batch(storage=storage, keys=keys, device=device), geometry
