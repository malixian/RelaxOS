# RelaxOS

**Resource-aware GPU memory management for multi-process crystal relaxation.**

RelaxOS schedules crystal relaxations on one GPU. It selects how many
workers run at once, how many atoms each can process per batch and how often
each worker refills its batch. Each process owns a model instance. All
processes share a GPU memory budget.

## System architecture

The [automatic entry point](#automatic-configuration) runs on NVIDIA CUDA
or Hygon HIP. Solid arrows show work and settings. Dashed arrows show
feedback within a run and measurements saved for future runs.

![RelaxOS reuses or measures a performance profile, schedules CIF batches and coordinates persistent workers through one GPU memory manager.](docs/images/architecture.svg)

- **At startup**, RelaxOS looks in [`profiles/`](profiles/README.md) for a
  matching GPU, software stack, model and checkpoint. If the profile is
  missing, invalid or too small for the requested worker capacity, short
  probes measure throughput and peak memory. On both paths the scheduler
  checks available memory after warmup. It may activate fewer workers than
  the profile recommends.
- **Between rounds**, the [scheduler](docs/joint-scheduler.md) uses graph
  size, throughput, batch fill, refill cost and memory pressure to adjust
  the active worker count, `max_atoms` and `refill`. Graph estimates use atom
  and edge counts, plus angles for CHGNet and MatRIS.
- **Before each model call**, workers reuse valid memory leases or request new
  ones from the GPU's `LeaseServer`. It samples memory every 100 ms through
  NVML on CUDA or PyTorch on HIP. Under pressure it can queue requests and
  ask individual workers to release unused cache between calls.
- **As results arrive**, the scheduler checks crystal IDs against the assigned
  inputs and writes production results to `results.jsonl`. Probes never
  contribute result rows. After a successful run, RelaxOS updates
  `profile.json` with eligible round measurements and the memory safety factor.

The [adaptive CHGNet pool](docs/adaptive-pool.md) and
[elastic MACE pool](docs/elastic-mace.md) also use the lease server. On CUDA,
the MACE pool can share a single cuEq conversion across workers and prewarm
standby processes when memory permits.

## Installation

Use Python 3.10+ on Linux with a compatible PyTorch build. The automatic entry
point supports NVIDIA CUDA and Hygon HIP. The original CUDA setup used Python
3.12, PyTorch 2.13.0+cu130 and an H100 80GB.

```bash
git clone https://github.com/malixian/RelaxOS.git
cd RelaxOS
python -m pip install -e .
```

For CUDA, install GPU dependencies in your worker environment.

```bash
python -m pip install -e '.[gpu]'
```

The CHGNet adapter additionally requires CHGNet and a NVALCHEMI installation that
provides `nvalchemi.models.chgnet_frechet.CHGNetFrechet`. The tested implementation
was [malixian/nvalchemi-toolkit at b42edc8](https://github.com/malixian/nvalchemi-toolkit/tree/b42edc839bd388bd2f27d69267f7636bbd0e438b).
For Hygon, keep the vendor HIP PyTorch build and follow the
[FastEq and native neighbor setup](profiles/README.md#hip-setup).

## Automatic configuration

In an environment with the appropriate NVALCHEMI fork and model installed,
run the same command on either platform.

```bash
python -m relaxos.run --model mace --checkpoint /models/mace.model \
  --input-dir /data/structures_cif --gpu 0 --output runs/first
```

The first run measures disposable short relaxations on the selected device.
For a second run, supply a fresh output directory. Matching devices reuse
measurements from [profiles/](profiles/README.md). Only the production run
writes crystal results. Use `--refresh-profile` for a new calibration.
The original `run_mace` and `run_chgnet` commands retain their defaults.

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
