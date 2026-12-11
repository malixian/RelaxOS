# CHGNet memory-management benchmark

These are single fresh trials in the same environment on the same H100 80GB GPU.
They must not be mixed directly with earlier experiments on other nodes or
PyTorch versions.

## Settings

- 2,576 identical input crystals, verified by SHA256 before execution.
- 14 independent worker processes on one GPU, with MPS enabled.
- Physical `max_atoms=512`, `refill=1`.
- CHGNet package 0.4.2, model weights 0.3.0.
- NVALCHEMI snapshot b42edc839bd388bd2f27d69267f7636bbd0e438b.
- FIRE + FrechetCellFilter, up to 100 steps, fmax 0.1, external pressure zero.
- Python 3.12, PyTorch 2.13.0+cu130, toolkit-ops 0.5.0, Warp 1.16.0,
  PhysicsNeMo 2.2.0 and TensorDict 0.14.0.
- Manager budget 68 GiB, guard 1.5 GiB, leases up to one second/eight calls.
- Steady-state per-worker reclaim cooldown 15 seconds, at least two seconds
  between global reclaim requests.

## Results

| Metric | Original | Lease manager v1 | Targeted-yield manager v2 |
| --- | ---: | ---: | ---: |
| Completed structures | 2,576 | 2,576 | 2,576 |
| Sampled board peak, GiB | 68.0566 | 65.4082 | 65.2695 |
| Common-interval board mean, GiB | 66.1047 | 63.2659 | 63.4384 |
| Relaxation makespan, seconds | 237.8615 | 250.6956 | 241.4601 |
| Sampled end-to-end duration, seconds | 250.1768 | 266.1890 | 256.1657 |
| Converged structures | 1,410 | 1,407 | 1,395 |
| Total stage iterations | 15,626 | 15,591 | 15,620 |
| Allocator OOMs / retries | 0 / 0 | 0 / 0 | 0 / 0 |
| Active cache-reclaim calls | 0 | 4 | 4 |
| Local lease fast-path fraction | — | 68.72% | 75.66% |

Final v2 versus original: peak memory **-4.10%**, relaxation duration **+1.51%**,
end-to-end duration **+2.39%**. This is near parity in one experiment, not proof
of zero overhead or a statistically established speed ratio.

## Measurement limits

Board usage was sampled approximately every 100 ms; shorter peaks can be missed.
Worker allocator telemetry was sampled approximately every 50 ms. The mean uses
the interval where all workers were relaxing; end-to-end duration includes launch
and worker teardown. No unexpected GPU compute processes were observed in the
recorded process streams.

The control-plane counters distinguish held leases from physical model calls.
`denials` counts blocked lease requests, not repeated 10 ms client polling.
The model-activity peak in the manager summary is sampled, not a CUDA kernel
concurrency trace.

All results were finite, but convergence counts differed. Numerical equivalence
and the cause of trajectory differences were not established by this resource
benchmark. The performance and memory results apply to these inputs and settings;
the larger 700k-structure dataset was not tested with this version.
