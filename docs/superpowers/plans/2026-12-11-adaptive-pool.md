# Adaptive process pool implementation plan

**Goal:** Implement the previously discussed serially initialized persistent GPU
pool, dynamic batch memory budgets, and adaptive refill without requiring users
to choose a worker count, max_atoms, or refill frequency.

**Architecture:** A spawn-based pool retains initialized runners and dispatches
bounded cohorts from a shared controller queue. Initialization happens only while
all workers are quiescent. Existing physical-call leases remain the final gate.
The controller adapts budgets and refill between fully completed cohorts, never
interrupting an optimizer or restarting an unfinished structure to resize a batch.

**Tech stack:** Python standard library, NVML/PyTorch, existing CHGNet/NVALCHEMI fork.

## Constraints and decisions

- Preserve the original fixed-worker lease mode and its tests.
- Dynamic registration must not wait for unstarted pool slots.
- Pool capacity is a CPU-derived safety ceiling, not an eager launch count.
- Start one worker, observe completed work, then drain before serial expansion.
- Compare whole-epoch work/second; retain hot idle workers after a failed expansion.
- Account for hot idle workers' resident GPU allocations when assigning budgets.
- Adapt max_atoms from graph density and budget; never force an oversized item in.
- Adapt refill at cohort boundaries from refill cost and occupancy (frequency is
  optimizer steps between refill checks, not a refill count).
- Record input IDs and results durably, reject duplicates or missing results.
- On worker/OOM failure stop safely and retain completed results; transparent
  mid-optimizer checkpoint/OOM replay is outside this first version.
- Initialization and worker calls have timeouts and teardown joins/kills only
  owned processes. No system MPS changes and no automatic GitHub push.

## Review focus

Startup deadlocks; double-counted cache budgets; nonfinite metadata; tail draining
and duplicate results; worker initialization failures and leaked child processes.

## Tasks

- [x] Test and implement graph budget planning, refill feedback, expansion policy.
- [x] Test and implement dynamic lease registration, idle reporting and calibration.
- [x] Test real spawn workers for persistent reuse, serial initialization, downscale,
      failure cleanup, and result coverage. Implement controller and durable output.
- [x] Implement CHGNet runner and CLI; test real NVALCHEMI interface on Linux.
- [x] Run full regression tests, review lifecycle/resource handling, document limits
      and observed smoke-test results.

## Execution record

- Native implementation in a dedicated RelaxOS feature branch; user explicitly
  requested implementation of the design discussed in this chat.
- Test-first cycles covered policy, real spawn lifecycle and Linux IPC. Final
  Linux suite: 39 tests pass both normally and with `python -O`.
- Independent review found idle-worker pressure handling and blocked expansion
  preventing batch growth; both fixed with regression coverage. Ceiling and
  tail-sharing regressions were also reproduced and fixed.
- Exact requested backend: GitHub mlx_dev at b42edc8, clean independent checkout.
- Final 128-structure H100 smoke: 128 unique finite results, 2 actual computing
  workers, 135.94 s pool wall time, sampled board peak 7.01 GiB, no OOM. GPU
  returned to 0 MiB after teardown. Full-dataset speedup/MAE remain unmeasured.
