# RelaxOS

**Resource-aware GPU memory management for multi-process crystal relaxation.**

RelaxOS coordinates GPU memory across independent relaxation workers using
short-lived memory leases, graph-cost estimates, and cooperative cache reclamation.
It is an experimental orchestration layer above the scientific optimizer and MLIP.

The current implementation provides:

- Single-counted accounting for resident caches and committed model peaks.
- Reusable leases with a local fast path between model calls.
- Blocking admission notifications instead of client retry polling.
- Background NVML sampling and shared control flags.
- Pressure-triggered cache reclamation at completed model boundaries.
- Targeted credit yield rather than interrupting every worker.
- An optional CHGNet/Frechet adapter for the tested NVALCHEMI fork.
- An [elastic MACE pool](docs/elastic-mace.md) that converts cuEq weights once
  per run and prewarms spare workers during relaxation when GPU headroom permits.
- An optional [profile-guided scheduler](docs/joint-scheduler.md) for MACE and
  MatRIS that adjusts concurrency, atom budgets and refill intervals using
  measured relaxation throughput, batch fill and available GPU memory.

## System architecture

![RelaxOS scheduler dispatching CIFs to GPU workers that share a memory budget managed by one lease server](docs/images/architecture.svg)

The [adaptive CHGNet pool](docs/adaptive-pool.md) and the
[elastic MACE pool](docs/elastic-mace.md) use the same two control loops.

- **Between rounds**, the scheduler uses graph features, measured throughput
  and available GPU memory to choose the active worker count and each worker's
  atom budget (`max_atoms`).
- **During relaxation**, each worker reuses a valid memory lease or requests
  one from the GPU's `LeaseServer`. The server samples GPU memory every 100 ms
  through NVML. Under pressure, workers can yield their leases or release
  unused cache between model calls.

As workers finish groups of crystals, the scheduler checks the result IDs
against the assigned inputs and appends the rows to `results.jsonl`.

## Installation

Use Python 3.10+; GPU execution requires Linux, an NVIDIA GPU and a compatible
CUDA-enabled PyTorch installation. The tested GPU environment used Python 3.12,
PyTorch 2.13.0+cu130 and H100 80GB.

```bash
git clone https://github.com/malixian/RelaxOS.git
cd RelaxOS
python -m pip install -e .
```

Install the GPU dependencies in the same environment as your relaxation worker:

```bash
python -m pip install -e '.[gpu]'
```

The CHGNet adapter additionally requires CHGNet and a NVALCHEMI installation that
provides `nvalchemi.models.chgnet_frechet.CHGNetFrechet`. The tested implementation
was [malixian/nvalchemi-toolkit at b42edc8](https://github.com/malixian/nvalchemi-toolkit/tree/b42edc839bd388bd2f27d69267f7636bbd0e438b).
Install the appropriate CUDA PyTorch build and scientific backend for your system.

## Integration

For automatic worker count, atom budget and refill selection, see the
[adaptive CHGNet pool](docs/adaptive-pool.md). The fixed-worker example below
remains supported.

Start one `LeaseServer` for a GPU, then launch the configured number of independent
workers. Each worker uses the managed adapter in place of its existing model class:

```python
from relaxos.adapters.nvalchemi import CHGNetFrechet

model = CHGNetFrechet(device="cuda:0").eval()
# Continue with your existing NVALCHEMI dataset and FIRE/Frechet pipeline.
```

See [the controller example](examples/controller.py) for launching an existing
worker script. It accepts the worker command as separate arguments and leaves the
dataset, optimizer, `max_atoms` and `refill` configuration to that worker:

```bash
python examples/controller.py \
  --gpu 0 --workers 14 --limit-gib 68 --guard-gib 1.5 \
  --run-dir runs/example \
  --estimator examples/chgnet_h100_estimator.json \
  -- your_worker.py 512 1 2576
```

Enable MPS separately if your workload benefits from it. RelaxOS does not start or
change a system MPS service. Use a unique run directory for each launch; it may be
prepared with the input manifest expected by your worker before starting.

The adapter currently retains the experimental worker environment contract:

| Variable | Meaning |
| --- | --- |
| `MATRIS_BENCHMARK_DIR` | Shared run directory; also contains `control.bin` and worker statistics. |
| `MATRIS_RANK` | Unique worker rank, from zero. |
| `MATRIS_WORLD_SIZE` | Exact number of expected workers. |
| `MANAGED_SOCKET` | Manager's short Unix-domain socket path. |
| `MANAGED_KEY` | Per-run authentication key, encoded as hexadecimal. |
| `MEMORY_ESTIMATOR` | JSON graph-cost calibration file. |

The example controller sets these variables. Do not place real authentication
values in configuration files. The key authenticates the local IPC session.

## Accounting and control

At quiescent registration and warmup barriers, the manager calibrates non-PyTorch
overhead. Each worker is charged its resident reservation or its leased peak,
whichever is larger. Actual board usage acts as a floor, rather than being added
again as a second charge for growth already covered by a lease.

The example CHGNet estimator uses atoms, edges and angle records as features.
The coefficients are model- and hardware-specific. They are not universal memory
requirements, and a predicted budget is not an allocator-enforced limit.

A worker can reuse a lease while its next graph and reservation fit the lease,
its lifetime has not expired, and no pressure flag is pending. Cache reclamation
and credit changes happen at completed model boundaries. The CHGNet adapter
relies on native CHGNet's CPU e/f/s outputs; it must not be reused unchanged for
a backend that returns asynchronous CUDA outputs.

## Validation

CPU tests require no PyTorch installation or GPU:

```bash
python -m unittest discover -s tests -v
python -O -m unittest discover -s tests -v
```

The real Unix-domain IPC tests run on Linux and are skipped on Windows. They cover
registration, warmup cooperation under pressure, blocking admission and wakeup.

In a fresh same-environment experiment with 2,576 crystals, 14 workers,
`max_atoms=512` and `refill=1`, the final manager lowered sampled memory peak by
about 4.1%, with relaxation time increasing by about 1.5%. See
[benchmark settings and limitations](docs/benchmark.md).

## Experimental scope

Memory estimates, sampling and safety margins cannot guarantee that OOM never
occurs. Keep backend-specific completion semantics and calibrations under test.
All configured workers must participate in initialization and warmup.

Changes in parallel execution can alter numerical trajectories. Resource tests
do not establish per-structure energy or convergence equivalence. Check scientific
results before adopting a configuration for production calculations.
