# Profile-guided crystal relaxation

Enable this policy on a single GPU by passing `--profile`. Omit it to run the
original elastic policy. Follow the [elastic setup](elastic-mace.md) for the
NVALCHEMI fork, MPS and input manifest. The MatRIS path additionally needs the
MatRIS 4M package, a compatible local checkpoint and GPU graph kernels.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m relaxos.run_mace \
  --model mace --manifest paths.json --checkpoint /models/mace-medium.model \
  --profile profile.json --history mace.csv --batched-frechet \
  --gpu 0 --ceiling 16 --output runs/mace-guided

OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m relaxos.run_mace \
  --model matris --manifest paths.json --checkpoint /models/MatRIS_4M_MatPES_PBEv2.pth.tar \
  --profile profile.json --history matris.csv \
  --gpu 0 --ceiling 4 --output runs/matris-guided
```

## Supplying measurements

Use a profile measured on a comparable GPU with the same model, precision,
graph backend and force/stress outputs. The GPU label is recorded for auditing,
and compatibility must be checked by the caller. A minimal example follows
with illustrative numbers.

```json
{
  "gpu": "example GPU",
  "entries": [
    {"model":"mace","p":2,"b":256,"density":"mix","atoms_s":13000,"board_peak":3.0},
    {"model":"mace","p":2,"b":512,"density":"mix","atoms_s":22000,"board_peak":4.0},
    {"model":"mace","p":4,"b":256,"density":"mix","atoms_s":21000,"board_peak":5.0},
    {"model":"mace","p":4,"b":512,"density":"mix","atoms_s":35000,"board_peak":6.0}
  ]
}
```

Here `p` is the active worker count, `b` the physical atom budget per worker,
`atoms_s` the combined static inference rate and `board_peak` the board peak in
GiB. The mixed-density grid supports interpolation inside the measured range.
For full relaxation provide an optional CSV with one comparable successful
measurement per point. Use aggregate physical atom-steps/s and peak GiB after
subtracting concurrent external allocations.

```csv
model,p,b,status,atom_steps_s,peak_net
mace,2,256,ok,5900,4.5
mace,2,512,ok,8900,6.5
mace,4,512,allocator_cap,,
```

## Decisions and audit trail

- A profiled start takes precedence over the initial settings. The scheduler
  ranks feasible measured relaxation points first, then static points if
  none qualify. It considers input supply, the worker ceiling, graph memory
  and startup overhead. A one-worker fallback is available. Known OOM and
  allocator-cap points constrain growth. The first worker runs a short probe
  before additional workers start.
- At each drained wave, physical fill equals the sum of all real atoms seen
  across model calls divided by the sum of their dispatched atom limits.
  Three generalized cell coordinates per structure use sampler slots. They
  do not count toward the physical numerator. A wave serving fewer workers
  or less than 98% of requested capacity pauses trial evaluation.
- Above 80% fill with more than 10% of worker time in refill checks, the
  scheduler tries doubling the refill interval up to 8. Below 70% it restores
  interval 1 first, then tests a 20% smaller atom budget when possible.
  Refill is the number of optimizer steps between refill checks.
- Otherwise it estimates the gain from one more worker or a 25% larger atom
  target by scaling current throughput by the local static rate ratio.
  Measured rates for revisited shapes take precedence. Feasible candidates
  are ranked by gain per extra GiB, with a 0.25 GiB denominator floor.
  A cold worker must be able to repay startup within the remaining work
  even under the optimistic assumption of 100 steps per remaining atom.
- A change needs a 2% throughput improvement. Two weak comparable waves
  roll it back and block that configuration for the run. A short tail
  suspends tuning. Live memory lease checks take priority. Memory forecasts
  and sampled peaks cannot guarantee zero OOM.

## Incremental memory and pressure

At a drained wave boundary the GPU snapshot already includes the CUDA
contexts and caches of all resident processes. For a parked or prewarmed
worker, RelaxOS estimates the additional storage above that PID's current
allocator reservation. This also applies to synchronous pools with
`--max-standby 0`. A missing PID has zero reusable credit. An old high-water
mark for reserved memory can include a large idle cache and is unsuitable
as an estimate of live tensors.

For each worker the minimum target is the larger of the next graph forecast
with the adapter's 10% margin and the previous peak allocation with 25%
slack. The allocation estimate scales up for a larger atom limit. Batch
growth also budgets for the current reservation to grow in proportion to
the new limit, including parked workers returning at a larger batch size.
The scheduler adds only each worker's positive shortfall.
A worker trial includes any deficits of the existing active workers and
0.5 GiB of extra headroom for the candidate. Cold starts retain a full
startup and warmup budget. The scheduler uses the estimated incremental
cost to admit and rank trials. For batch growth the static profile delta
is also a lower bound.

The 85% board limit still caps proposed growth and triggers cache management.
An isolated peak from 85% to below 88% holds the current configuration for
one wave if usage has already fallen below 80% at the barrier and there is
no live pressure. Speculative starts pause during that wave.
Repeated peaks, sustained occupancy and explicit pressure
signals retain the contraction path. The live lease server and its emergency
limits are unchanged. This policy is enabled only with a performance profile.

Read `profile_choice`, `bootstrap_target`, `dispatch`, `cohort_done` and
`epoch_done` from `pool_events.jsonl`. The latter reports the current and next
settings, reason, measured fill, mean physical batch, refill time fraction,
limited-capacity flag and candidate gains. For eligible trials, `growth_gib`
records the incremental estimates, `headroom_gib` the permitted growth, and
`candidate_resident_gib` the next worker's current reservation.
`hold_peak` marks a cooled transient peak. A planned target takes effect on
the next dispatch. Use the first production dispatch through the last cohort
completion to measure crystals/s. Report initialization separately. Full
relaxation results appear in `results.jsonl`. Compare output coverage, forces,
convergence and energy on identical input IDs when changing batching.
