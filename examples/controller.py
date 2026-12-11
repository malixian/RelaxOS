"""Launch an existing managed worker; configure MPS separately if needed."""

import argparse
import os
import secrets
import signal
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path

from relaxos import LeaseServer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=0, help="Physical NVML GPU index")
    parser.add_argument("--workers", type=int, default=14)
    parser.add_argument("--limit-gib", type=float, default=68)
    parser.add_argument("--guard-gib", type=float, default=1.5)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--estimator", type=Path, required=True)
    parser.add_argument("worker", nargs=argparse.REMAINDER, help="Worker Python file and arguments")
    args = parser.parse_args()
    worker = args.worker[1:] if args.worker[:1] == ["--"] else args.worker
    if not worker or not Path(worker[0]).is_file():
        parser.error("Provide an existing worker Python file after --")
    if args.workers < 1 or args.gpu < 0 or not 0 <= args.guard_gib < args.limit_gib:
        parser.error("Invalid worker count, GPU index, or memory budget")
    if not args.estimator.is_file():
        parser.error("The estimator JSON file must exist")
    root = args.run_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    if (root / "control.bin").exists():
        parser.error("Use a fresh run directory; control.bin already exists")

    def stop(_signum, _frame):
        raise KeyboardInterrupt

    previous_handler = signal.signal(signal.SIGTERM, stop)
    jobs = []
    manager = None
    try:
        with tempfile.TemporaryDirectory(prefix="relaxos_") as ipc, ExitStack() as logs:
            socket = str(Path(ipc) / "manager.sock")
            key = secrets.token_bytes(32)
            try:
                manager = LeaseServer(
                    socket,
                    key,
                    root,
                    workers=args.workers,
                    limit=args.limit_gib,
                    guard=args.guard_gib,
                    gpu_index=args.gpu,
                )
                uuid = manager.nvml.nvmlDeviceGetUUID(manager.device)
                if isinstance(uuid, bytes):
                    uuid = uuid.decode()
                for rank in range(args.workers):
                    env = dict(
                        os.environ,
                        CUDA_VISIBLE_DEVICES=uuid,
                        MATRIS_BENCHMARK_DIR=str(root),
                        MATRIS_RANK=str(rank),
                        MATRIS_WORLD_SIZE=str(args.workers),
                        MANAGED_SOCKET=socket,
                        MANAGED_KEY=key.hex(),
                        MEMORY_ESTIMATOR=str(args.estimator.resolve()),
                    )
                    log = logs.enter_context((root / f"worker{rank}.log").open("w"))
                    jobs.append(
                        subprocess.Popen(
                            [sys.executable, *worker],
                            env=env,
                            stdout=log,
                            stderr=subprocess.STDOUT,
                            stdin=subprocess.DEVNULL,
                        )
                    )
                while any(job.poll() is None for job in jobs):
                    if any(job.poll() not in (None, 0) for job in jobs):
                        raise RuntimeError(f"Worker failed; inspect {root}")
                    time.sleep(0.2)
                if any(job.returncode != 0 for job in jobs):
                    raise RuntimeError(f"Worker failed; inspect {root}")
            finally:
                for job in jobs:
                    if job.poll() is None:
                        job.terminate()
                        try:
                            job.wait(timeout=10)
                        except subprocess.TimeoutExpired:
                            job.kill()
                            job.wait()
                if manager is not None:
                    manager.finish()
            if not manager.counts.get("model_calls"):
                raise RuntimeError("No managed model calls recorded; check the worker's adapter")
    finally:
        signal.signal(signal.SIGTERM, previous_handler)


if __name__ == "__main__":
    main()
