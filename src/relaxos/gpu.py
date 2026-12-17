"""CUDA/NVML and HIP resources sharing the same lease transport."""

import json
import secrets
import tempfile
from pathlib import Path
from types import SimpleNamespace

from .hardware import detect_device, verify_worker_device
from .pool import cpu_capacity
from .adaptive import GraphCost
from .server import LeaseServer


__all__ = ['GPUResource', 'HIPResource', 'create_resource', 'detect_device', 'verify_worker_device']


class GPUResource:
    """NVIDIA resource. Direct construction without a device retains NVML indexing."""

    def __init__(self, root, gpu=0, model=None, ceiling=None, elastic=False, *, device=None):
        model = model or GraphCost()
        self.nvml = None
        self.closed = False
        self.ipc = None
        self.manager = None
        try:
            self.ceiling = ceiling or cpu_capacity()
            self.root = Path(root).resolve()
            self.root.mkdir(parents=True, exist_ok=True)
            if (self.root/'control.bin').exists():
                raise FileExistsError('Use a fresh GPU run directory')
            read_memory = self._memory_provider(gpu, device)
            total = read_memory().total / 2**30
            if device is not None:
                if device['uuid'] != self.uuid:
                    raise RuntimeError('GPU identity changed between detection and resource creation')
                self.visibility = dict(device['visibility'], RELAXOS_EXPECTED_DEVICE_UUID=self.uuid)
            self.key = secrets.token_bytes(32)
            self.ipc = tempfile.TemporaryDirectory(prefix='relaxos_')
            self.socket = str(Path(self.ipc.name)/'lease.sock')
            self.manager = LeaseServer(self.socket, self.key, self.root, workers=self.ceiling,
                limit=total*.95, guard=max(1, total*.02), memory_provider=read_memory, dynamic=True,
                elastic=elastic)
            estimator = dict(graph_model=dict(coefficients_GiB=list(model.coefficients),
                train_max_positive_residual_GiB=model.residual))
            self.estimator = self.root/'estimator.json'
            self.estimator.write_text(json.dumps(estimator, indent=2))
        except BaseException:
            self.close()
            raise

    def _memory_provider(self, gpu, device):
        import pynvml

        pynvml.nvmlInit()
        self.nvml = pynvml
        if device is None:
            handle = pynvml.nvmlDeviceGetHandleByIndex(gpu)
        else:
            # Logical CUDA ordinals can differ from NVML physical indices.
            handle = pynvml.nvmlDeviceGetHandleByUUID(device['uuid'])
        uuid = pynvml.nvmlDeviceGetUUID(handle)
        self.uuid = uuid.decode() if isinstance(uuid, bytes) else uuid
        return lambda: pynvml.nvmlDeviceGetMemoryInfo(handle)

    def snapshot(self):
        return self.manager.quiescent_snapshot()

    def try_reserve_startup(self, rank, gib):
        """Reserve the full context, model and warmup envelope before spawn."""
        return self.manager.try_reserve_startup(rank, gib)

    def finish_startup(self, rank):
        """Release after the warmup idles, or after a failed worker exits."""
        self.manager.finish_startup(rank)

    def wait_for_exit(self, rank, timeout):
        """Wait after join until the lease endpoint has released the slot."""
        with self.manager.condition:
            if not self.manager.condition.wait_for(
                    lambda: rank not in self.manager.registered.values(), timeout=timeout):
                raise TimeoutError(f'GPU worker {rank} did not unregister')

    def environment(self, rank):
        visibility = getattr(self, 'visibility', {'CUDA_VISIBLE_DEVICES': self.uuid})
        return dict(visibility, MATRIS_BENCHMARK_DIR=str(self.root),
                    MATRIS_RANK=str(rank), MATRIS_WORLD_SIZE=str(self.ceiling),
                    MANAGED_SOCKET=self.socket, MANAGED_KEY=self.key.hex(),
                    MEMORY_ESTIMATOR=str(self.estimator))

    def update_prediction(self, factor):
        with self.manager.condition:
            self.manager.prediction_factor=max(self.manager.prediction_factor,factor)

    def close(self):
        if self.closed:
            return
        self.closed = True
        try:
            if self.manager is not None:
                self.manager.finish()
                self.manager = None
        finally:
            if self.ipc is not None:
                self.ipc.cleanup()
            if self.nvml is not None:
                self.nvml.nvmlShutdown()


class HIPResource(GPUResource):
    """Use HIP PyTorch memory readings, including in the background sampler."""

    def __init__(self, root, gpu=0, model=None, ceiling=None, elastic=False, *, device=None):
        if device is None:
            device = detect_device(gpu, 'hip')
        super().__init__(root, gpu, model, ceiling, elastic, device=device)

    def _memory_provider(self, gpu, device):
        import torch

        index = device['index']
        self.uuid = detect_device(index, 'hip')['uuid']

        def memory():
            free, total = torch.cuda.mem_get_info(index)
            return SimpleNamespace(free=free, used=total-free, total=total)

        return memory


def create_resource(root, *, device, model, ceiling, elastic=True):
    """Bind the lease manager and all worker masks to one discovered device."""
    resource = {'hip': HIPResource, 'cuda': GPUResource}.get(device['backend'])
    if resource is None:
        raise ValueError(f"Unsupported GPU backend: {device['backend']}")
    return resource(root, device=device, model=model, ceiling=ceiling, elastic=elastic)
