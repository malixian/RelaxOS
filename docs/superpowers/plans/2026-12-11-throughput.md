# Throughput optimization

The user requested continuing toward the fixed 8-worker, max_atoms=512 baseline,
while preserving automatic worker/batch/refill choices and serial initialization.

## Diagnosis and experiment

The previous 128-input smoke lacked MPS. Its first 94 results were processed by
one worker before the second initialized. Each four-batch cohort also creates a
fresh optimizer tail, unlike one continuous sampler over a large fixed partition.
Previous historical 8-worker timings came from another environment, so rerun the
unmodified worker with 8 workers, atoms512, refill1 on the same H100 GPU7, exact
GitHub mlx_dev b42edc8, same 2576 input hashes, cache, MPS and PyTorch2.13.

## Implementation

- [x] Add a short, disposable warmup profile to persistent runners. The native
  runner profiles a separate five-step copy, never changes production max_steps100.
- [x] Use observed and graph-predicted memory to bootstrap several workers early,
  one initialization and warmup at a time; bound by CPU and useful dataset work.
  Keep the original gradual behavior for runners without a profiling interface.
- [x] Distribute global graph budgets after bootstrap. Use larger native sampler
  cohorts (16 batch budgets, lookahead256) to amortize tails and preserve refill.
- [x] Test serial bootstrap, memory refusal, result coverage and failures first;
  retain the fixed-mode lease regressions.
- [x] Compare full 2576 results, wall time, sampled board peaks and scientific
  output differences. If the hypothesis fails, retain evidence and investigate.

No automatic push. No change to production FIRE equations, pressure0, fmax0.1,
or max_steps100. A sampled no-OOM run does not establish universal OOM avoidance.

## Execution record

- Fixed matched reference: 353.43 s wall / 341.56 s relaxation span / 42.16 GiB peak.
- First full attempt: 534.93 s, low board utilization from tail starvation. Kept
  as evidence instead of presenting a failed experiment as an optimization.
- CPU-only forkserver preloading, ordered parallel metadata, finite-candidate
  graph bounds and fair remaining-slot shares: 396.39 s, 8 automatic workers.
- Staffing forecast over actual planned cohorts and one-step repeat warmups:
  371.39 s, 10 automatic workers, atoms426–433, refill1; compute span316.06 s.
- Selected version remains 5.08% slower end-to-end; compute is 7.47% faster, peak
  memory 7.07% higher. All 2,576 finite/unique, no OOM, GPU cleared to 0 MiB.
- Scientific differences quantified separately: whole-data MAE 3.9925 meV/atom,
  both-converged MAE 0.3269; convergence 1,390 versus 1,392. No equivalence claim.
- Independent reviews found no blockers. Tests 48/48 normal and optimized Linux;
  local source hashes exactly match the GPU-tested snapshot.
