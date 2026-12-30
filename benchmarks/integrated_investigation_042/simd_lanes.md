# Configurable CPU SIMD in the local library

The `simd_lanes` option applies to shared-parameter initial-condition batches. Independent stepping remains the default. See the [solver guide](../../README_OBE_SOLVER.md#optional-simd-across-initial-states) and [raw samples](simd_lanes.json).

## Eight-worker throughput

DOPRI5, eight workers, six warmed repetitions per case. Times in ms include the batch call, packed input conversion to lanes, segmented boundary handling and unpacking full complex densities at 11 checkpoints. One-microsecond windows and deterministic initial mixtures follow the [original fixture protocol](README.md). Each paired ratio divides the independent time by the grouped time. Brackets show the interquartile range. The order alternated with rotation. The first 32-state RC screen overlapped a release build, so the table uses its dedicated repeat. Both runs are in the JSON. The confirmation uses the final release build after simplifying the lane dispatch and kernel guard.

| System | States | Independent ms | 2 lanes | 4 lanes | 8 lanes |
|---|---:|---:|---:|---:|---:|
| r2_eom | 16 | 68.8 | 1.15 [1.12, 1.15] | 0.69 [0.64, 0.73] | 0.21 [0.21, 0.22] |
| r2_eom | 32 | 133.4 | 1.16 [1.14, 1.18] | 1.20 [1.17, 1.23] | 0.44 [0.42, 0.46] |
| cu1 | 16 | 42.2 | 1.15 [1.10, 1.24] | 0.95 [0.94, 0.96] | 0.40 [0.34, 0.41] |
| cu1 | 32 | 75.2 | 1.19 [1.18, 1.20] | 1.47 [1.44, 1.48] | 0.66 [0.64, 0.68] |
| state_cleanup_1 | 16 | 50.1 | 1.28 [1.19, 1.35] | 0.84 [0.80, 0.89] | 0.31 [0.30, 0.32] |
| state_cleanup_1 | 32 | 94.5 | 1.31 [1.25, 1.33] | 1.46 [1.43, 1.48] | 0.55 [0.54, 0.57] |
| rc | 16 | 665.4 | 1.15 [1.10, 1.18] | 0.70 [0.69, 0.72] | 0.24 [0.23, 0.26] |
| cu1 | 64 | 143.2 | 1.19 [1.19, 1.24] | 1.45 [1.42, 1.48] | 1.11 [1.10, 1.13] |
| rc | 32 | 1270.8 | 1.15 [1.14, 1.17] | 1.20 [1.17, 1.21] | 0.45 [0.44, 0.45] |

The worst absolute density entry error against an independent solve with 1,000× tighter tolerances was 8.44e-07. The JSON stores time arrays in lane order 1, 2, 4, 8. The stats lists give RHS evaluations per segment, with one evaluation per group call. Incomplete groups repeat the last valid initial state internally.

## Full-transit accuracy

Q1 and R2 retained-parity compact fixtures from `bench_q1_r2_rhs_kernel_full_scans.py` used the prepared drive and detuning. Each batch contained the original initial state and eight seeded mixtures over X states of the addressed J (Dirichlet weights, seed 42). Nine rows exercise partial groups at every grouped width. Four workers integrated 108.7 µs with DOPRI5, saving packed densities and photon integrals together at 801 points. Relative and absolute tolerances were 1e−7 and 1e−9, with initial dt 2 ns. Both tolerances were tightened 100× in the independent reference. Errors are maxima over all states and samples. These transit comparisons measure accuracy only.

| System | Lanes | Complex density error | Photon error | Trace deviation |
|---|---:|---:|---:|---:|
| Q1 | 1 | 1.59e-06 | 3.22e-09 | 2e-15 |
| Q1 | 2 | 1.59e-06 | 3.14e-09 | 1.78e-15 |
| Q1 | 4 | 1.59e-06 | 3.06e-09 | 2.44e-15 |
| Q1 | 8 | 1.59e-06 | 2.51e-09 | 2.44e-15 |
| R2 | 1 | 5.79e-07 | 1.56e-10 | 7.77e-15 |
| R2 | 2 | 5.79e-07 | 1.21e-10 | 7.88e-15 |
| R2 | 4 | 5.79e-07 | 1.21e-10 | 7.88e-15 |
| R2 | 8 | 5.55e-07 | 1.21e-10 | 7.88e-15 |
