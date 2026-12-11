# Matched throughput validation

## Setup

All four runs used the same H100 80GB board, 2,576 original CIFs verified against
the same SHA-256 manifest, CHGNet 0.3.0 weights, PyTorch 2.13.0+cu130, NVALCHEMI
[mlx_dev at b42edc8](https://github.com/malixian/nvalchemi-toolkit/tree/b42edc839bd388bd2f27d69267f7636bbd0e438b),
the same on-disk caches and a separately scoped MPS daemon. No production
optimizer changes: FIRE dt=0.1, max_steps=100, Frechet generalized coordinates,
fmax=0.1, zero pressure. No energy-threshold filtering.

The fixed reference used the original unmodified worker with 8 processes,
max_atoms=512, refill=1. Adaptive settings below were selected automatically;
neither 8/10 workers nor the atom caps were supplied to the adaptive CLI.

## Measurements

| Run | Workers | Atom caps | End-to-end seconds | Relaxation span seconds | Peak board GiB |
| --- | ---: | --- | ---: | ---: | ---: |
| Original fixed reference | 8 | 512 | 353.43 | 341.56 | 42.16 |
| First bootstrap implementation | 8 | 397–436 | 534.93 | 451.55 | 35.89 |
| Preload, balanced tails, finite candidate bounds | 8 | 535 | 396.39 | 346.12 | 42.26 |
| Tuned automatic staffing and short repeat warmups | 10 | 426–433 | **371.39** | **316.06** | **45.14** |

The selected version is 5.08% slower end-to-end than the fixed reference, and
7.47% faster over the relaxation span. Its peak is 7.07% higher, while mean board
usage is 37.37 GiB versus 38.14 GiB (2.02% lower). It is not a dominance result
over the hand-selected fixed configuration, nor a claim of universal speedup.

The first full adaptive attempt is retained to expose the failed tradeoff. Its
tail assignment left workers idle while a few others processed oversized final
cohorts. Correcting task-slot reservation and graph bounds removed this effect.
The selected version is approximately 30.6% faster than that first full attempt.

End-to-end time runs from benchmark launch through worker/controller exit,
including data preparation, imports, serial model initialization and warmup. It
excludes final MPS teardown and post-run result validation in both variants.
Relaxation span runs from the first production dispatch/start to the final
production completion. Adaptive dispatch spans also include per-cohort CIF loads.
These are single matched trials; small differences can vary across runs.

Board memory was sampled every 100 ms, so peaks are sampled rather than exact
allocator maxima. All runs produced 2,576 unique finite energy/fmax rows and
exited normally. The chosen board returned to 0 MiB after worker/MPS teardown.

## Why the implementation changed

1. **Bootstrap without waiting for a full relaxation.** The first worker runs a
   disposable five-step profile; subsequent same-model workers need only one
   warmup step. Production never inherits these settings. A finite-cohort graph
   forecast, observed allocation, context cost and dataset parallelism determine
   initial staffing, instead of assuming infinite repeats of a rare dense graph.
2. **Share CPU imports, initialize GPUs serially.** A fresh Linux forkserver
   preloads CPU-only Torch/ASE/CHGNet modules. Ordered CPU metadata conversion is
   parallel and reuses this server. Each GPU worker still creates its own model,
   CUDA context and allocator. A guarded probe found nvalchemiops calls wp.init()
   at import, so NVALCHEMI/Warp runtime is deliberately not preloaded into a parent
   that will fork. This leaves a real serial initialization cost.
3. **Bound the finite candidate set.** For the nonnegative affine graph model,
   fractional knapsack gives an upper bound over all subsets of the actual
   candidates with at most the selected atom count. Each candidate is available
   once. It avoids applying a rare one-atom crystal's density to hundreds of
   fictitious copies. It remains a prediction for initial graphs, not a real
   VRAM hard limit or guarantee about relaxed geometry.
4. **Amortize tails without starving workers.** Larger native sampler cohorts
   reduce repeated optimizer tails. Shares reserve input for all remaining task
   slots, not only workers idle at that moment. Physical-call leases, hot-idle
   cache cooperation, and upward prediction correction remain active.

For the selected run, startup through first production dispatch took 49.16 s;
the relaxation span took 316.06 s. Summed lease wait across all workers was
2.54 worker-seconds, and refill overhead stayed below 1%, so adaptive refill
correctly stayed at 1. Remaining cold-start cost is significant on 2,576 inputs;
it must not be hidden by reporting only steady-state compute time.

## Scientific output checks

| Measurement | Fixed reference | Selected adaptive version |
| --- | ---: | ---: |
| Complete finite results | 2,576 | 2,576 |
| Generalized fmax below 0.1 | 1,392 | 1,390 |
| Energy MAE vs fixed reference, meV/atom | — | 3.9925 |
| Median absolute difference, meV/atom | — | 0.000954 |
| Both runs converged | — | 1,357 |
| MAE on both-converged subset, meV/atom | — | 0.3269 |

The maximum energy discrepancy is 310.95 meV/atom; the whole dataset is not
numerically equivalent. The small median must not hide optimization outliers or
the different convergence counts under max_steps=100. No OOM or manager error
was observed, but this does not guarantee no OOM on other graphs or models.

## Verification

48 Linux tests pass both normally and with python -O. Tests include real Unix
IPC, serial profile/bootstrap, no warmup-setting leakage into production,
forkserver lifecycle, ordered CPU metadata parity, finite-set graph upper bounds
checked against all subsets of small fixtures, fair tail reservation and failures.
An additional Torch CPU preload probe verifies child tensor execution with no
inherited CUDA state. Actual CUDA forkserver execution was exercised by the
complete GPU trials above. Local src hashes match all 12 GPU-tested source files.
