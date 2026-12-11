# Adaptive CHGNet pool

The pool automatically selects active worker count, max_atoms, and refill frequency.
It uses the existing physical-call lease gate; it does not change FIRE equations.
The current scientific backend is
[malixian/nvalchemi-toolkit, mlx_dev](https://github.com/malixian/nvalchemi-toolkit/tree/mlx_dev),
validated at `b42edc839bd388bd2f27d69267f7636bbd0e438b`.

## Run

Install RelaxOS into the environment containing the `mlx_dev` checkout, CHGNet,
ASE, and matching NVALCHEMI dependencies. Ensure that checkout takes precedence
over any other installed NVALCHEMI version. For example:

```bash
git clone --branch mlx_dev https://github.com/malixian/nvalchemi-toolkit.git
python -m pip install -e ./nvalchemi-toolkit
python -m pip install -e ./RelaxOS
python -m relaxos.run_chgnet \
  --manifest /data/manifest.json --output /data/runs/adaptive-001 --gpu 0
```

The manifest is a JSON array of CIF paths. Relative paths resolve against its
directory. No worker count, atom cap, or refill setting is required. Use a fresh
output directory. Start MPS separately if desired; this command does not change
system GPU configuration. The default graph calibration is experimental CHGNet
on H100; use `--estimator calibration.json` for another measured calibration.

## How decisions are made

1. CPU preprocessing measures each original structure's atoms, directed edges,
   and angle records using CHGNet's native graph converter. No cell compression
   or synthetic geometry is used. Isolated-atom conversion errors are surfaced.
   Metadata conversion uses up to eight CPU workers for larger inputs, preserving
   order. The CPU preload server is reused for subsequent GPU workers.
2. One worker loads its model and registers immediately. Dynamic mode
   does not wait for unstarted pool slots. Initial atom capacity comes from the
   graph-cost model within 10% of current free budget, rather than a fixed 512.
   A disposable five-step warmup estimates allocation. The staffing forecast uses
   finite candidate-window graph costs, observed peak, CUDA overhead, CPU ceiling,
   and useful dataset parallelism. Additional workers initialize serially and
   receive only a one-step kernel warmup; these results are never published.
3. Profiled workers receive cohorts of at most sixteen atom budgets, with a
   lookahead of 256 structures. NVALCHEMI's native inflight sampler operates
   inside each cohort. A fractional-knapsack upper bound on initial predicted
   graph cost counts each candidate crystal at most once; rare dense crystals
   are not extrapolated as infinite copies across the whole atom budget. The
   native sampler and physical-call leases still bound each actual evaluation.
   The three generalized cell nodes are included in native bookkeeping separately.
   Generic runners without `profile()` retain four-budget cohorts and gradual growth.
4. An observation epoch dispatches up to twice the active-worker count in
   cohorts, reusing each available worker as soon as its cohort finishes. Input
   shares account for all remaining task slots, including workers still busy,
   so fast workers cannot consume the entire tail prematurely. At the
   epoch end all work drains, allocator reports become fresh, and NVML overhead
   is recalibrated. No new model initializes concurrently with existing work.
5. If feature-weighted aggregate throughput improves and initialization fits,
   one additional worker initializes. Its estimated startup requirement is the
   largest observed startup usage with 25% margin plus 0.25 GiB. Regressions
   reduce active count; initialized models stay hot. A stable pool retries
   expansion after five observation epochs, subject to memory and remaining work.
6. Batch budget is each active worker's resident reservation plus its share of
   remaining global headroom. Resident reservations of idle hot workers remain
   charged. When growth is stopped, atom targets increase gradually without
   exceeding graph budget; pressure reduces them and active worker count. If a
   structure cannot fit, concurrency falls before an explicit single-worker error.
7. Refill feedback changes the **number of optimizer steps between refill
   checks**, starting at one. It increases when refill overhead exceeds 10% and
   occupancy exceeds 80%, or under admission pressure; occupancy below 70% makes
   checks more frequent. Internal frequency bounds are 1–16. Changes apply to
   the next cohort; ongoing optimizers retain their state to completion.

The GPU limit is 95% of board capacity, with an additional guard of the larger
of 1 GiB or 2% of board capacity. CPU affinity supplies a pool safety ceiling
(one slot per two available CPU cores). These are internal conservative defaults,
not guarantees or calibrated optima. Only one worker initializes at a time.

The GPU CLI uses Linux `forkserver` with CPU-only PyTorch/ASE/CHGNet module
preloading. Models, CUDA contexts, Warp runtime, and allocators initialize in each
child. NVALCHEMI modules are deliberately not preloaded: nvalchemiops initializes
Warp at import. Core generic pools still default to `spawn`, needing no Torch.
Preload configuration is process-global and must be selected before a forkserver
starts; the standalone CLI arranges this. Embedding in another host application
requires coordinating its existing multiprocessing context.

Online observed peaks can increase the prediction safety factor. The factor is
also sent through the physical-call lease protocol, so batch planning and model
admission use the same correction. Hot standby workers service pressure flags
every 100 ms without routine RPC traffic or routine empty_cache calls.

## Outputs

| File | Contents |
| --- | --- |
| `prepared_manifest.json` | Stable input IDs, paths, original graph features |
| `results.jsonl` | Completed energies, eV/atom, generalized fmax, convergence, worker rank |
| `pool_events.jsonl` | Initialization, dispatch, chosen max_atoms/refill/budget, epoch decisions |
| `lease_events.jsonl` | Admissions, reclamations, and 100 ms board memory samples |
| `pool_summary.json` | Completion/error status, elapsed time, workers initialized |
| `manager_summary.json` | Model-call lease and reclamation statistics |

Results are flushed and fsynced after each fully validated cohort. Missing,
duplicate, or nonfinite result rows stop the run. Worker errors preserve completed
cohorts and are propagated; owned child processes are joined/terminated as needed.

## Scope and limitations

- Native CHGNet 0.3.0 weights, FIRE dt=0.1, per-structure max_steps=100,
  FrechetCellFilter generalized coordinates, fmax=0.1, zero external pressure.
- The first implementation adjusts batch/refill between completed cohorts, not
  during a structure's optimization. Epoch draining and model initialization
  count towards wall time and can reduce throughput on small datasets.
- Different cohorts have different computational difficulty. Graph-weighted
  throughput is a heuristic; the hill climb does not prove an optimal setting.
- Initial graph density can change during relaxation. Physical leases, margins,
  and upward peak correction mitigate prediction errors but cannot guarantee no OOM.
- Finite-window cost bounds are upper bounds for the calibrated affine predictor
  on those initial graphs, not hard bounds on real VRAM. Staffing forecasts do not
  cover every possible future shifted window or relaxed geometry.
- No CPU model offload, mid-optimizer checkpoint/restart, transparent OOM replay,
  final relaxed CIF export, or crash-resume is implemented in this version.
  Energy results alone are not a restart checkpoint.
- Backend graph changes, isolated atoms, and scientific exceptions remain visible.
  Numerical equivalence and speedup versus the fixed 14-worker baseline require
  separate matched-input experiments.

## Historical initial validation (before throughput optimization)

On H100 80GB, the initial implementation completed the first 128 inputs from the
previous 2,576-structure dataset using the exact `mlx_dev` commit above:

| Measurement | Result |
| --- | --- |
| Completed unique, finite energy/fmax rows | 128 / 128 |
| Automatically initialized workers | 2, serial initialization |
| Actual result distribution | rank 0: 111; rank 1: 17 |
| Automatically selected max_atoms | 379 |
| Refill frequency selected by feedback | 1 (refill overhead stayed below 1%) |
| Pool wall time including initialization and teardown | 135.94 s |
| Sampled board memory peak / mean | 7.01 / 4.30 GiB |
| Board sampling interval | 100 ms |
| OOM / manager errors | 0 / 0 |
| Generalized fmax below 0.1 | 64 / 128 |

Pool wall time excludes initial CPU manifest/graph preparation. The command did
not start MPS. After all child processes exited, the selected board reported
0 MiB used. This small functional smoke validates integration and cleanup, not
the best worker count, full-dataset speedup, or scientific equivalence.

The original 39-test Linux suite passed normally and with `python -O`; the four real
Unix IPC tests skip on Windows. Tests cover serial initialization, persistent
reuse, idle pressure cooperation, dynamic admission, graph-density planning,
refill feedback, re-probing, failures, and exact result coverage.

See [matched full-dataset throughput validation](throughput.md) for current results.
