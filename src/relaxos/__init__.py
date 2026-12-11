"""Resource-aware memory leases for multi-process atomistic relaxation.

GPU dependencies are loaded only when a client or a hardware-backed server is
constructed. The accounting policy and CPU transport tests work without CUDA.
"""

from .budget import LeaseBudget, ReclaimPolicy, choose_yield
from .client import LeaseClient
from .server import LeaseServer

__version__ = "0.1.0"
__all__ = ["LeaseBudget", "ReclaimPolicy", "choose_yield", "LeaseClient", "LeaseServer"]
