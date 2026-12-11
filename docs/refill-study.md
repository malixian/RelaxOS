# Refill: memory and throughput study

Larger refill intervals did not provide reliable VRAM savings on this CHGNet path.
Refill=1 avoids retained-finished work; 2–4 are throughput candidates, while 8–16
add work and cache reservation without a clear benefit. A first-pass timing gain
must not be treated as stable: the paired repeats were 353.30 s at refill=1 and
350.40 s at refill=4, only about 0.8% apart.

## Controlled experiment

CHGNet 0.3.0 weights, NVALCHEMI `mlx_dev@b42edc8`, H100 80GB, MPS, 8 independent workers, max_atoms=512, all 2,576 original matched CIFs. FIRE dt=0.1, Frechet generalized coordinates, fmax=0.1, per-structure max_steps=100, zero pressure, no initial-energy filtering. Only refill frequency changes. These are original fixed-worker NVAL runs, not the adaptive RelaxOS pool.

First-pass execution order was 1, 8, 2, 16, 4. Refill=1 and the fastest first-pass alternative were repeated. Repeats are a noise check, not a statistical proof of an optimum. All cases use identical instrumentation, the same warmed on-disk cache paths, worker source and input hashes. Production RelaxOS behavior was not changed by this study.

## Timing and board memory

Relaxation time excludes imports/model warmup. Memory peaks are sampled at 100 ms. Mean board memory uses the common interval where all eight workers are still active. Time ranges show individual full-run observations; point values have one run.

| Refill interval | Runs | Mean relaxation s | Observed time range s | Board peak range GiB | Mean board GiB | Finished atom work % |
| ---: | ---: | ---: | --- | --- | ---: | ---: |
| 1 | 2 | 365.27 | 353.30–377.24 | 41.34–42.96 | 40.47 | 0.00 |
| 2 | 1 | 352.78 | 352.78 | 42.78 | 41.20 | 0.84 |
| 4 | 2 | 351.20 | 350.40–351.99 | 43.66–43.95 | 42.19 | 2.46 |
| 8 | 1 | 375.35 | 375.35 | 43.47 | 41.87 | 3.62 |
| 16 | 1 | 387.92 | 387.92 | 45.42 | 43.64 | 9.70 |

![Refill performance and memory](images/refill_performance.png)

Dots show individual full runs; connected timing values are per-refill means. Board peak curves average the sampled peak of each run, while the table retains the full observed range.

Finished atom work counts actual model evaluations of atoms in structures whose optimization has already ended (converged or reached 100 updates), but which have not yet been removed. It is an atom-weighted work fraction, not an exact GPU-time fraction.

## Where the memory goes

Torch quantities below sum per-process sampled means over the same all-active interval. They are not simultaneous hard maxima. Reserved-minus-allocated is reusable cache; inactive_split is a fragmentation-related allocator metric inside that cache, not a synonym for all unused reserved memory.

| Refill | Live Torch allocated GiB | Torch reserved GiB | Unused cache GiB | Inactive-split GiB |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 4.140 | 33.884 | 29.744 | 0.297 |
| 2 | 4.182 | 34.620 | 30.438 | 0.301 |
| 4 | 4.228 | 35.614 | 31.386 | 0.307 |
| 8 | 4.160 | 35.292 | 31.132 | 0.310 |
| 16 | 4.170 | 37.083 | 32.914 | 0.308 |

![Allocator memory composition](images/refill_memory.png)

The board-minus-Torch-reserved residual includes CUDA/MPS/Warp/driver allocations and sampling differences. It must not all be labeled Torch fragmentation. Membership changes and changing relaxed geometries both alter graph/tensor shapes; less frequent refill does not remove graph-density-driven allocation variation.

## Work and parallel tails

| Refill | Mean model calls | Refill segment % of worker time | Repeated calls per input atom after finish | Mean tail s after first worker finishes |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 15327 | 0.649 | 0.000 | 47.97 |
| 2 | 15500 | 0.596 | 0.740 | 30.75 |
| 4 | 15730 | 0.530 | 2.206 | 23.20 |
| 8 | 15920 | 0.447 | 3.288 | 56.82 |
| 16 | 16936 | 0.350 | 9.398 | 37.57 |

![Timing and useful work](images/refill_timing.png)

Whole-run makespan is determined by the slowest worker, not summed worker time. Batch packing and terminal-tail balance can improve a single makespan even while total model work grows. Refill timing is host wall time around the refill segment and includes its necessary synchronizations; it is not isolated CUDA kernel time. The monitoring overhead and MPS timing differences mean these numbers should not be mixed with older uninstrumented 353-second measurements to infer refill effects.

## Implementation explains the tradeoff

- The [run loop](https://github.com/malixian/nvalchemi-toolkit/blob/b42edc839bd388bd2f27d69267f7636bbd0e438b/nvalchemi/dynamics/base.py#L5060) checks refill every r optimizer-loop steps. It does not multiply per-structure max_steps by r.
- [refill_check](https://github.com/malixian/nvalchemi-toolkit/blob/b42edc839bd388bd2f27d69267f7636bbd0e438b/nvalchemi/dynamics/base.py#L3305) returns the same batch cheaply if none have finished. Thus refill=1 does not rebuild the batch on every iteration.
- The [model call](https://github.com/malixian/nvalchemi-toolkit/blob/b42edc839bd388bd2f27d69267f7636bbd0e438b/nvalchemi/dynamics/base.py#L3015) receives the entire batch. The active mask preserves finished coordinates/outputs, but does not remove those inputs from CHGNet. Retained finished structures still incur graph conversion, model and generalized-force work.
- A larger interval defers removal/admission and may change which structures fit together. It can reduce checking/compaction frequency and alter tails, but does not directly lower model size or impose a VRAM limit. Refill does not by itself reduce the per-optimization-step MLIP call frequency.
- A finished structure can remain until the next check, up to r-1 further loop steps. Average delay need not be (r-1)/2: completion timing, 100-step termination and force-priming timing can be aligned with the check cadence.

## Scientific output and validity

Energy differences below are against this study's refill=1/run1, not against DFT or an external reference. The refill=1 repeat estimates same-setting parallel trajectory variability.

| Refill / repeat | Complete rows | Converged | Energy MAE meV/atom | Both-converged MAE meV/atom |
| --- | ---: | ---: | ---: | ---: |
| 1 / 1 | 2576 | 1392 | 0.0000 | 0.0000 |
| 1 / 2 | 2576 | 1395 | 3.5968 | 0.5430 |
| 2 / 1 | 2576 | 1393 | 3.9377 | 0.1682 |
| 4 / 1 | 2576 | 1400 | 3.9574 | 0.2902 |
| 4 / 2 | 2576 | 1393 | 3.6003 | 0.4034 |
| 8 / 1 | 2576 | 1391 | 3.6534 | 0.3723 |
| 16 / 1 | 2576 | 1391 | 3.5657 | 0.2301 |

Every completed run has exact input coverage, finite energy/fmax values, zero observed allocator OOMs/retries and no foreign GPU PIDs in the audit. Model graph atom counts were checked against the GPU batch atom counters. No result-equivalence claim follows from equal counts or unchanged optimizer parameters.

The same-setting refill=1 repeat already differs by 3.5968 meV/atom from run1,
comparable to the cross-refill whole-dataset differences. Those differences must
not all be attributed to refill, or interpreted as model error against a trusted
reference. Batch composition and parallel floating-point optimization trajectories
under max_steps=100 contribute to this variability.

## Implications for RelaxOS

Treat small refill values as the first candidates for this CHGNet path: 1 favors immediate removal and low retained work; 2–4 can be tested for throughput/tail balance. The study does not support increasing to 8–16 merely to save VRAM, and does not establish a unique optimum.

The current [RefillPolicy](../src/relaxos/adaptive.py) increases frequency under admission pressure. These results motivate reviewing that unconditional pressure response: max_atoms, active worker count and cooperative cache budgets are the primary memory controls. The current runner's occupancy counts all batch atoms, including finished ones; active occupancy or useful-work measurements would provide a better signal when exploring larger refill intervals.

These fixed-worker results must not be transferred as a guaranteed speedup to the adaptive pool, whose shared queue and cohort packing already change tail balance. Its generalized-cell sampler bookkeeping is also more conservative than the original fixed worker's physical-atom metadata. Other models, atom limits, GPU architectures and mostly-GPU output paths may have different refill costs.
