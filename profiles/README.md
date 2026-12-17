# Automatic configuration

`python -m relaxos.run` uses one visible accelerator and an independent
pool of workers. Each child checks that it sees the device selected by
the controller before allocating a model. The `--gpu` number is relative
to any inherited visibility mask. Set `--backend cuda` or `--backend hip`
to reject accidental use of another runtime. The default detects the
installed PyTorch build.

| Platform | Memory sampler | Models |
| --- | --- | --- |
| Linux, NVIDIA CUDA | NVML by UUID | MACE + cuEquivariance, MatRIS 4M, CHGNet |
| Linux, Hygon HIP | PyTorch HIP memory info | MACE + native FastEq |

GPU checks of this entry point covered MACE on an H100 80GB and a BW1000
64G, plus MatRIS 4M and CHGNet on the H100. Each platform needs a
compatible model stack.
A request for an unsupported backend and model combination stops before
creating the pool. The older commands continue to use their CUDA paths.

## Run

```bash
python -m relaxos.run --input-dir /data/structures_cif --model mace \
  --checkpoint /models/mace.model --gpu 0 --output runs/run1
python -m relaxos.run --input-dir /data/structures_cif --model mace \
  --checkpoint /models/mace.model --gpu 0 --output runs/run2
```

* Supply a directory of CIFs, or `--manifest paths.json` containing an
  ordered JSON array of file names relative to that manifest. A directory
  is sorted by file name. `--limit N` reads only the first N files.
* MACE and MatRIS take local weights from `--checkpoint` or the corresponding
  `MACE_CHECKPOINT` or `MATRIS_CHECKPOINT` variable. CHGNet uses the installed
  model's default weights.
* `--ceiling` bounds process count (default 16, additionally CPU limited).
  `--probe-steps` bounds each calibration trajectory (default 8). Production
  uses FIRE, Frechet cell coordinates, a maximum of 100 updates and a 0.1
  force tolerance. The automatic path supports crystals of up to 2,048 atoms.
* Use a new output directory for each run. Inspect `device.json`,
  `pool_events.jsonl`, `pool_summary.json`, `lease_events.jsonl` and
  `results.jsonl`. The run directory contains paths and device IDs.
  Keep it separate from the shared profiles directory.

## CUDA setup

Install the CUDA build of PyTorch and NVML bindings, ASE, the NVALCHEMI
fork that supplies the corresponding adapters and the model dependencies.
For MatRIS, the source checkout containing `matris/model` must be importable
in both the manager and worker processes. Native CUDA graph compilation
also requires the CUDA toolkit, a compatible C++ compiler and Ninja on
`PATH`. The cache key includes `MATRIS_MODE` (default `fast`) and
`MATRIS_GRAPH_BACKEND` (default `cuda`).

```bash
python -m relaxos.run --model chgnet --input-dir /data/structures_cif \
  --gpu 0 --output runs/chgnet
python -m relaxos.run --model matris --input-dir /data/structures_cif \
  --checkpoint /models/MatRIS_4M_MatPES_PBEv2.pth.tar --gpu 0 --output runs/matris
```

## HIP setup

Use a DTK environment with HIP PyTorch, MACE, ASE, FastEq, rocEquivarience,
cuEquivariance, Triton and the compatible alchemi_hygon sources. Include the
framework, ops and probes directories in `PYTHONPATH`. The latter supplies
`mace_catl_model`, `mace_batched_adapter`, `mace_batched_geometry` and
`mace_native_neighbors`. The Python package alone does not supply these
external backends. For a new install, with the compiler and dependencies
available, build the native neighbors once per compatible software stack.

```bash
source /opt/dtk/env.sh
export PYTHONPATH="$HYGON_ROOT/probes:$HYGON_ROOT/packages/framework:$HYGON_ROOT/packages/ops:$PYTHONPATH"
export CXX=/opt/dtk/llvm/bin/clang++
python -m relaxos.prepare_hip --cache-dir ./hip_cache
source ./hip_cache/env.sh
```

Set `HYGON_ROOT` to the path to the alchemi_hygon checkout before running
these commands. An existing environment with matching prebuilt HIP libraries
can source its own cache environment directly. Use a fresh compiler cache when
changing architectures or ABI versions. FastEq may still compile kernels on
the first forward and backward pass.

## Storage and selection

A checkout or editable install uses the project's `profiles/` directory.
A regular installed wheel uses `./profiles/` relative to the working directory.
Specify `--profiles-dir PATH` to override this. The directory must be writable.
Each hardware and model signature owns a separate directory with a
`profile.json` and a writer lock. Generated data stays out of Git by default.

* The signature includes backend, device name, architecture, memory capacity,
  runtime, driver, DTK, PyTorch, compute libraries, force model, checkpoint
  digest, precision and probe protocol. The device ordinal and UUID are
  excluded so identical cards can reuse data. Missing distribution versions
  fall back to a source digest when discoverable. Use `--refresh-profile`
  after local binary changes or substantial workload changes.
* The JSON stores measured worker counts (`p`), physical atom budgets (`b`),
  atom steps per second, sampled board peaks in GiB, a graph memory safety
  factor and comparable production observations. Writes are locked and published
  by atomic replacement. The cache contains no CIFs, energies or model weights.
* On a miss the first worker warms up before measuring a short series of
  progressively larger batches and worker groups. Input supply and memory
  headroom bound the search. A small run can trigger a wider calibration
  later when more workers are useful. Probes use fresh optimizer states and
  reuse the warmed processes where possible. A cache hit skips this grid
  search and still runs the normal startup check.
* The graph estimator starts with model and backend priors. During probes and
  production, an underestimate raises its multiplicative safety factor.
  The automatic pool adjusts the 85% soft memory target within 75–87% using
  prediction errors, peak fluctuations and pressure. The hard lease budget
  and per-call admission checks remain independent. OOM is still possible.
* The [joint scheduler](../docs/joint-scheduler.md) compares feasible points.
  Within 3% of the best predicted rate it prefers the lower memory estimate.
  At drained wave boundaries it can adjust worker count, atom budget and
  refill interval. Production history excludes short tails, constrained runs,
  pressure and other refill settings so it remains comparable with the probes.
  A measured intermediate configuration within the calibration range can
  seed the next run. Inspect `profile_calibrated` or `profile_hit` for cache
  status and `profile_choice` for the initial recommendation. The actual
  worker count and budgets appear in `bootstrap_target` and `dispatch`.
  Small inputs can favor fewer workers because each needs enough work
  for several batches.
* The initial calibration can dominate a small job. One automatic invocation
  operates on one device. To run on multiple devices use separate invocations
  with distinct outputs and partition the input explicitly.
