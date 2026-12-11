"""CPU-only imports for a fresh Linux forkserver; never initialize CUDA here.

This module is opt-in for the GPU CLI, not imported by the core CPU library.
Model construction, CUDA contexts, allocators and scientific work remain local
to each forkserver child. Keep the preload process single-threaded for CPU ops.
"""

import torch

torch.set_num_threads(1)

import numpy  # noqa: E402,F401
import ase.io  # noqa: E402,F401
import pymatgen.core  # noqa: E402,F401
import chgnet.model.model  # noqa: E402,F401

if torch.cuda.is_initialized():
    raise RuntimeError('CPU preload must not initialize CUDA')
