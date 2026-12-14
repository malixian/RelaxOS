# Elastic MACE scheduling implementation plan

**Goal** Test elastic concurrency above ten on the same first 10,000 CIFs without giving up physical admission control.

**Architecture** Opt-in ElasticPool with one-dimensional trials at drained boundaries, persistent hot workers and an independent, faster lease gate driven by board pressure. Keep native FIRE, Frechet and FP32 MACE-MP-0 medium.

**Tech stack** Python multiprocessing, NVML, torch, NVALCHEMI mlx_dev and cuEquivariance.

- [x] Exercise low/high/recovered memory and falling throughput with CPU policy tests, including hot standby reuse, graph bounds and coverage.
- [x] Implement the opt-in scheduler in elastic.py and reusable pool lifecycle hooks. Keep legacy behavior by default.
- [x] Cover graph construction and MLIP with a CUDA-aware lease and add a pressure limit to server.py. Exercise actual IPC against simulated NVML readings.
- [x] Run the suite locally and on Linux. Verify H100, backend, checkpoint, inputs and private MPS in a short smoke run.
- [x] Run 10,000 structures. Check unique finite rows, OOM counters, worker and batch history, board peaks, throughput and convergence against both previous baselines.
