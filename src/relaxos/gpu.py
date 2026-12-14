"""NVML resource and lease transport for a single dynamically managed GPU."""

import json
import secrets
import tempfile
from pathlib import Path

from .pool import cpu_capacity
from .adaptive import GraphCost
from .server import LeaseServer


class GPUResource:
    def __init__(self, root, gpu=0, model=None, ceiling=None, elastic=False):
        import pynvml

        model = model or GraphCost()
        pynvml.nvmlInit()
        self.nvml = pynvml
        self.closed = False
        self.ipc = None
        self.manager = None
        try:
            device = pynvml.nvmlDeviceGetHandleByIndex(gpu)
            total = pynvml.nvmlDeviceGetMemoryInfo(device).total / 2**30
            self.ceiling = ceiling or cpu_capacity()
            self.root = Path(root).resolve()
            self.root.mkdir(parents=True, exist_ok=True)
            if (self.root/'control.bin').exists():
                raise FileExistsError('Use a fresh GPU run directory')
            self.key = secrets.token_bytes(32)
            self.ipc = tempfile.TemporaryDirectory(prefix='relaxos_')
            self.socket = str(Path(self.ipc.name)/'lease.sock')
            self.manager = LeaseServer(self.socket, self.key, self.root, workers=self.ceiling,
                limit=total*.95, guard=max(1, total*.02), gpu_index=gpu, dynamic=True,
                elastic=elastic)
            uuid = pynvml.nvmlDeviceGetUUID(device)
            self.uuid = uuid.decode() if isinstance(uuid, bytes) else uuid
            estimator = dict(graph_model=dict(coefficients_GiB=list(model.coefficients),
                train_max_positive_residual_GiB=model.residual))
            self.estimator = self.root/'estimator.json'
            self.estimator.write_text(json.dumps(estimator, indent=2))
        except BaseException:
            self.close()
            raise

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
        return dict(CUDA_VISIBLE_DEVICES=self.uuid, MATRIS_BENCHMARK_DIR=str(self.root),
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
            self.nvml.nvmlShutdown()
