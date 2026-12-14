# Elastic MACE relaxation

Use a single NVIDIA GPU on Linux with the [tested NVALCHEMI fork](https://github.com/malixian/nvalchemi-toolkit/tree/b42edc839bd388bd2f27d69267f7636bbd0e438b), ASE, MACE, PyTorch, Warp, NVML and compatible cuEquivariance CUDA operators. MPS is external to the CLI. Use a fresh output directory and provide a JSON list of absolute CIF paths or paths relative to the manifest.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m relaxos.run_mace \
  --manifest paths.json --checkpoint /models/2023-12-03-mace-128-L1_epoch-199.model \
  --gpu 7 --initial-workers 10 --initial-atoms 512 --ceiling 16 \
  --batched-frechet --output runs/mace-01
```

This adapter targets MACE-MP-0 medium with a 6 Å cutoff and FP32 cuEquivariance, without torch.compile. FIRE uses dt=0.1, 100 steps and a 0.1 generalized force threshold with zero-pressure Frechet cell relaxation. The three virtual cell nodes per crystal are excluded from the physical graph. Native sampler metadata counts these nodes, so the effective physical batch can be smaller than the requested target. Refill is fixed at 1 for this experiment. Each worker builds and retains its own model.

The optional `--batched-frechet` path decodes the log-strain matrices together in FP64 and packs a contiguous physical batch for MACE. A single vector-Jacobian product projects the stresses back to the independent cell degrees of freedom. The cache holds up to eight index layouts. Positions, topology and gradients are recomputed. Omit the flag to use the reference per-crystal NVALCHEMI transformations.

## Two control intervals

* Before building neighbors the worker requests a reusable memory lease. The prediction includes a fixed term, physical atom count and directed edge count. Once the graph exists, the worker checks actual edge count before calling MACE and requests more credit if needed. CUDA work is fenced before relinquishing or changing credit. The fast path can reuse credit for up to eight calls or one second. A 100 ms NVML monitor can set yield and cache-reclamation flags between calls. At 88% and 93% board occupancy, the target outstanding lease counts are respectively 75% and 50% of demand when pressure started, rounded down to at least one. No running kernel is interrupted. Five cooler samples allow recovery, with separate thresholds for high and critical pressure.
* At each drained wave the controller accounts for all resident models, including hot standbys. The first worker is measured independently. Initial starts after that are grouped in sets of at most four within the predicted budget. The tuning signal is the smaller of two rates, the median worker atom-step rate times the number of jobs and total atom-steps divided by the wave duration. This accounts for stragglers. Below 80% board usage, an expansion must also fit within a projected 85% peak and the remaining byte budget. A trial adds one worker. Two observations with less than 2% improvement cause rollback and switch the next trial to the other parameter. Atom trials grow by 25% up to twice the initial target.
* A pressure event or a board peak of at least 85% reduces the active target to 85% of its previous value. At 90% occupancy the controller reduces it to 70%. Each reduction also decreases the atom target by 20% down to half the initial value. Sustained pressure at the same level holds those settings. After cooling below 80%, the controller waits one wave before resuming trials. Idle workers keep their models and service cache requests. A short tail suppresses expansion.

The graph-cost seed in `run_mace.py` was chosen from one H100 calibration. It includes slack and is not a universal model or a guarantee against OOM. The planner also uses a slowly decaying maximum of observed allocator reservations for expansion decisions. Actual graph changes, asynchronous GPU allocations and other processes can exceed forecasts. Sampling can miss short peaks. If a worker fails the run stops, retaining complete cohorts. There is no mid-trajectory restart.

Admission charges the larger of board usage and estimated committed bytes, then adds incremental growth and a guard of max(1 GiB, 2% of capacity). The result must fit under 95% of device capacity. A warm standby remains in this accounting. Under critical pressure, if a waiting request cannot proceed and regular reclamation finds no eligible cache of at least 1 GiB, the manager can request smaller trims down to 0.05 GiB, one request at a time with a two-second minimum gap. The controller also records the prediction factor at dispatch. Multiple workers reporting the same 25% underestimate now raise the factor once to 1.25 from 1.0.

## Evidence

`results.jsonl` stores completed cohorts by stable input ID. `pool_events.jsonl` records the requested and effective atom budgets, per-wave decisions and telemetry. `lease_events.jsonl` and `manager_summary.json` distinguish memory pressure, blocked requests and cache trims. Use completed structures divided by the time from first production dispatch to last cohort completion to compare relaxation throughput. Include intermediate worker starts in that time. The controller's atom-step rate is a tuning signal and is not a count of finished crystals per second.

## H100 benchmark on 2026-12-13

We used the same ordered 10,000 files from the first shard, with 376,492 physical atoms, on one H100 with 79.65 GiB visible and a private MPS server. The harness verified CIF hashes, the MACE checkpoint and the clean NVALCHEMI checkout at `b42edc83`. Software included PyTorch 2.13.0+cu130, MACE 0.3.15 and cuEquivariance 0.11.1. Every row was retained. A completed trajectory may have reached the step limit without satisfying the force criterion.

| Run | Active target | Relaxation (s) | Crystals/s | Wall (s) | Peak GiB | Converged |
|---|---|---:|---:|---:|---:|---:|
| Earlier RelaxOS | 8 → 9 → 8 | 876.47 | 11.41 | 1,045.18 | 33.14 | 4,258 |
| Earlier unmanaged 10 × 512 | 10 | 579.01 | 17.27 | 595.26 | 54.37 | 4,260 |
| First elastic version, scalar Frechet | 10 → 13 | 619.52 | 16.14 | 699.76 | 62.90 | 4,271 |
| Same code, batched Frechet with growth disabled | 10 | 389.92 | 25.65 | 470.35 | 50.12 | 4,256 |
| Elastic, batched Frechet | 10 → 13 | 416.95 | 23.98 | 496.82 | 58.97 | 4,258 |

The earlier RelaxOS wall time includes 30.46 s of graph metadata preparation. Other runs reused that metadata. The elastic harness performed five disposable warmup steps on the first worker and one on each subsequent worker, including any started after dispatch. The earlier unmanaged baseline used a different launch procedure and data partition, without separate warmup. The CLI above prepares its own graph metadata and has a lighter CPU preload list. Wall times include startup and shutdown. Peaks are sampled board usage, with NVML for RelaxOS and nvidia-smi for the unmanaged run. These are single runs, so small differences can be timing noise.

The batched elastic run took 78.60 s to first dispatch. It used 10, 11, 12, 13, 13 and 13 workers across six waves. The three worker additions contributed most of the 55.34 s between waves. There were 72 cohorts, all dispatched with a 512-atom target and refill 1. The first 13-worker wave did not improve the tuning signal by 2%, and the next observation came with only 443 inputs left. Expansion stopped at the tail. Average board usage during relaxation was 48.12 GiB. The manager observed 13 concurrent leases, zero blocked requests, zero trims and zero pressure events. There were no reported allocator retries or OOM events.

### Controlled comparison

The two batched runs used identical SHA-256 digests for all 16 Python source files, all inputs and the checkpoint. The control harness set `pool.policy.ceiling = 10` and `pool.policy.max_atoms = 512` before calling `pool.run`. This disabled upward trials while retaining the memory manager and the ability to shed load. Both runs used 512 and refill 1 throughout. The control had no pressure events, allocator retries or OOMs.

| Timing component | Fixed at 10 | Elastic 10 → 13 |
|---|---:|---:|
| Startup to first dispatch | 79.33 s | 78.60 s |
| Total time inside waves | 389.90 s | 361.61 s |
| Total time between waves | 0.02 s | 55.34 s |
| Physical atom-steps evaluated | 34,831,631 | 34,826,522 |
| Mean board use during relaxation | 44.33 GiB | 48.12 GiB |

The elastic run saved 28.29 s inside waves but spent an extra 55.32 s between waves. Overall it took 27.03 s longer, delivered 6.48% lower relaxation throughput and used 8.85 GiB more peak memory. For this workload, keep the 10-worker cap with batched Frechet for best observed elapsed time. To benefit from expansion at this scale, the scheduler would need to hide or avoid at least 27.03 s of overhead at the observed compute rates. The 38.87% throughput improvement over the earlier unmanaged baseline includes other changes such as batched Frechet.

### Numerical checks

The two Frechet paths were tested on 38 crystals across four batches, including nonzero log strains. Physical inputs to MACE matched exactly in this check. Reusing the same model outputs, the maximum absolute difference between projected generalized forces was 1.40 × 10⁻⁹. Independent FP32 calls can differ even on a repeated reference run, especially on heavily distorted structures. This check does not imply bitwise agreement of complete trajectories.

The two batched runs both converged on 4,223 files, with an energy MAE of 0.2627 meV/atom on that subset. Convergence labels differed on 68 files. The all-file MAE was 5.09 × 10¹² meV/atom, dominated by divergent outputs. For 799 batched elastic files the absolute final energy exceeded 100 eV/atom. None converged.

Against the earlier unmanaged run, the batched elastic run had 4,227 common converged files, an MAE of 0.2513 meV/atom on those files and 64 differing convergence labels. Of the 799 extreme files, 795 were also extreme in the unmanaged run. Including all trajectories gives an MAE of 2.60 × 10¹² meV/atom against that run. All comparisons measure differences between implementations. There is no DFT reference in this experiment.

### Pressure checks

The 10,000-file runs remained below the pressure thresholds. In a separate run, two real GPU workers processed 96 inputs while only the pressure gate saw 89% occupancy for three seconds. Actual measured board peak was 5.51 GiB. The grant count in use went from two to one and back to two. The manager recorded one pressure-triggered yield, 13 total yields including queue fairness, and 13 blocked requests. All 96 rows completed. There was no artificial allocation and no real near-OOM stress test. The controller lowered the *next* worker and atom targets to 1 and 409 at the last boundary. Those targets were not dispatched in this single-wave diagnostic.

A CPU process-pool test with synthetic memory feedback verified 10 → 11 → 7 → 11 active workers, using the same process IDs after recovery. A Linux socket test covered sub-GiB cache reclamation above 93%. All 65 Linux tests passed. The Windows suite passed 54 tests and skipped 11 platform-specific tests. The concurrency correction for stale forecasts and the critical small-cache fallback were added after the timed elastic runs, then validated by the suite and the 96-input GPU run. Neither condition occurred during the timed batched elastic run.
