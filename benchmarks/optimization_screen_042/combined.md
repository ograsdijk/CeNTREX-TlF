# Implemented RK and density reduction benchmarks

On this Ryzen 7 9800X3D, the median across 22 solver and system combinations was **1.11× for RK alone** and **1.11× with automatic reduction**, relative to the previously optimized local 0.4.2 library. The combined path helps most when the Hamiltonian splits into small disconnected groups. Forcing blocks on largely connected systems can slow them down. The default therefore requires at least half the packed coordinates to be structurally zero and checks each initial state exactly.

[Raw timings, validation and extension hashes](combined.json) · [Earlier prototype screen](README.md)

Ratios are medians of paired wall times with [25th, 75th percentiles]. Above one means faster. Timing columns give separate medians in milliseconds. These are run-to-run quartiles, not confidence limits. Results are hardware and workload specific. The baseline was a saved copy of the pre-change CPython 3.11 package with precompiled width dispatch and AVX2/FMA. Separate warmed processes took turns on the same Windows machine, rotating and reversing order, with single-threaded BLAS. Plans were prepared outside the timer.

## Full transits

Eight pairs per comparison and 108.696 µs per trajectory. Photon scans use the compact retained-parity notebooks with −80, −27, 26 and 80 MHz, four CPU workers, and all 801 photon integral samples. Density tests use a single default-parameter trajectory, one worker and 11 full complex density samples. Each variant matched the old library exactly in the output checks. The last column isolates the incremental benefit of block reduction relative to the new RK path.

| Solver, output, system | Previous ms | RK ms | Auto ms | RK vs previous | Auto vs previous | Auto vs RK |
|---|---|---|---|---|---|---|
| dopri5 photons q1 | 195.993 | 177.842 | 72.291 | 1.15 [1.09, 1.22] | 2.84 [2.66, 3.01] | 2.46 [2.07, 2.68] |
| dopri5 density q1 | 29.714 | 21.396 | 11.210 | 1.24 [1.19, 1.38] | 2.79 [2.03, 3.14] | 2.32 [1.89, 2.34] |
| tsit5 photons q1 | 194.287 | 170.044 | 76.334 | 1.18 [1.09, 1.25] | 2.65 [2.49, 2.98] | 2.32 [2.20, 2.61] |
| tsit5 density q1 | 22.076 | 18.269 | 8.635 | 1.17 [1.14, 1.22] | 2.52 [2.04, 2.85] | 2.04 [1.79, 2.39] |
| dopri5 photons r2_transit | 1640.485 | 1468.112 | 950.917 | 1.16 [1.09, 1.23] | 1.81 [1.74, 1.84] | 1.54 [1.49, 1.62] |
| dopri5 density r2_transit | 865.150 | 734.908 | 490.581 | 1.16 [1.09, 1.18] | 1.67 [1.60, 1.79] | 1.48 [1.45, 1.53] |
| tsit5 photons r2_transit | 1695.633 | 1497.548 | 1002.510 | 1.13 [1.10, 1.16] | 1.71 [1.66, 1.74] | 1.49 [1.47, 1.50] |
| tsit5 density r2_transit | 653.241 | 542.658 | 374.590 | 1.16 [1.15, 1.21] | 1.75 [1.67, 1.88] | 1.52 [1.40, 1.57] |

## Standard windows

Ten paired runs, one worker, 11 full density samples, 1 µs windows except R0 at 10 µs. Timing uses the first initial condition except R0, which uses all four to include driven states. For stable short timings one sample averages 18 calls on R0 and eight on Q1. Other samples time one call. Both protocols use a 2 ns initial step, relative tolerance 1e−7 and absolute tolerance 1e−9. The method-selection harness splits at known switching boundaries. R2 transit here denotes a 1 µs window. R2 static and EOM have different structure.

Auto selects blocks on R0, P2, Q1 and retained-parity R2. On other rows auto executes the ordinary RK path after its eligibility check. Separate runs of the same path can differ within measurement scatter.

### DOPRI5

| System | Previous ms | RK ms | Auto ms | RK vs previous | Auto vs previous | Forced vs previous |
|---|---|---|---|---|---|---|
| r0 | 0.505 | 0.425 | 0.196 | 1.17 [1.12, 1.34] | 2.59 [2.44, 2.76] | 2.60 [2.46, 2.85] |
| p2 | 10.966 | 11.182 | 5.978 | 1.07 [0.86, 1.12] | 1.88 [1.77, 2.04] | 1.95 [1.70, 2.10] |
| q1 | 0.686 | 0.608 | 0.326 | 1.12 [1.09, 1.14] | 2.05 [1.85, 2.28] | 2.17 [2.07, 2.29] |
| r2_static | 15.573 | 15.009 | 13.941 | 1.06 [0.95, 1.21] | 1.05 [0.97, 1.32] | 0.91 [0.89, 1.07] |
| r2_eom | 15.315 | 15.039 | 14.358 | 1.02 [0.94, 1.06] | 1.06 [1.01, 1.09] | 0.85 [0.82, 0.93] |
| r2_transit | 8.351 | 7.520 | 4.677 | 1.11 [1.03, 1.18] | 1.78 [1.69, 1.84] | 1.82 [1.76, 1.86] |
| r3_f1_7o2_f4 | 30.319 | 28.478 | 28.920 | 1.08 [1.04, 1.12] | 1.06 [1.03, 1.13] | 0.94 [0.92, 0.95] |
| r3_f1_9o2_f4 | 14.364 | 13.003 | 12.984 | 1.11 [1.06, 1.14] | 1.11 [1.00, 1.14] | 0.93 [0.88, 0.97] |
| cu1 | 6.654 | 6.195 | 6.405 | 1.03 [1.01, 1.07] | 1.00 [0.96, 1.13] | 0.98 [0.92, 1.02] |
| state_cleanup_1 | 8.180 | 7.473 | 7.182 | 1.07 [1.03, 1.15] | 1.09 [1.06, 1.16] | 1.05 [1.02, 1.16] |
| rc | 178.909 | 160.956 | 155.846 | 1.11 [1.03, 1.14] | 1.12 [1.04, 1.18] | 1.01 [0.97, 1.08] |

### TSIT5

| System | Previous ms | RK ms | Auto ms | RK vs previous | Auto vs previous | Forced vs previous |
|---|---|---|---|---|---|---|
| r0 | 0.467 | 0.387 | 0.196 | 1.19 [1.12, 1.39] | 2.52 [2.30, 2.61] | 2.40 [1.90, 2.59] |
| p2 | 9.750 | 8.763 | 5.067 | 1.11 [1.06, 1.19] | 2.00 [1.80, 2.04] | 1.97 [1.94, 2.02] |
| q1 | 0.628 | 0.548 | 0.283 | 1.14 [1.10, 1.19] | 2.27 [2.02, 2.34] | 2.22 [2.14, 2.28] |
| r2_static | 12.910 | 11.281 | 12.049 | 1.12 [1.10, 1.15] | 1.06 [1.02, 1.12] | 0.90 [0.90, 0.92] |
| r2_eom | 13.388 | 12.557 | 12.180 | 1.09 [1.02, 1.10] | 1.10 [1.06, 1.16] | 0.85 [0.83, 0.97] |
| r2_transit | 7.424 | 6.413 | 4.035 | 1.17 [1.13, 1.29] | 1.84 [1.77, 1.93] | 1.81 [1.75, 1.84] |
| r3_f1_7o2_f4 | 28.827 | 26.665 | 25.691 | 1.09 [1.05, 1.13] | 1.13 [0.99, 1.18] | 0.95 [0.92, 0.99] |
| r3_f1_9o2_f4 | 13.314 | 12.449 | 11.661 | 1.13 [1.05, 1.17] | 1.11 [1.09, 1.22] | 0.98 [0.95, 1.08] |
| cu1 | 5.475 | 5.478 | 5.419 | 1.00 [0.99, 1.05] | 0.99 [0.93, 1.06] | 0.96 [0.88, 1.00] |
| state_cleanup_1 | 7.027 | 6.350 | 6.383 | 1.12 [1.05, 1.19] | 1.10 [1.05, 1.19] | 1.02 [0.91, 1.11] |
| rc | 136.340 | 118.371 | 130.257 | 1.12 [1.10, 1.15] | 1.11 [1.07, 1.13] | 0.98 [0.95, 1.03] |

## Accuracy and scope

For all available initial states the maximum absolute complex entry difference was zero with both automatic reduction and RK alone. The forced path differed by at most 2.11e−15. Trace differences were at most 1.50e−15. Hermiticity held exactly. The table gives maximum absolute errors across both solvers and all times. The tight column compares with the previous DOPRI5 using tolerances 1e−10 and 1e−12. It measures solver tolerance sensitivity, not uncertainty in the physics.

| System | Initial states | Levels | Max entry Δ | Max population Δ | Max trace Δ | Tight Δ |
|---|---|---|---|---|---|---|
| r0 | 4 | 10 | 0 | 0 | 0 | 1.01e-08 |
| p2 | 1 | 29 | 0 | 0 | 0 | 7.54e-07 |
| q1 | 1 | 17 | 0 | 0 | 0 | 5.97e-08 |
| r2_static | 4 | 40 | 1.55e-15 | 1.55e-15 | 1.5e-15 | 3.92e-07 |
| r2_eom | 4 | 40 | 2.11e-15 | 2.11e-15 | 1.47e-15 | 5.57e-07 |
| r2_transit | 1 | 38 | 0 | 0 | 0 | 1.72e-07 |
| r3_f1_7o2_f4 | 1 | 49 | 5.55e-16 | 5.55e-16 | 6.24e-16 | 3.11e-07 |
| r3_f1_9o2_f4 | 1 | 49 | 5.55e-16 | 5.55e-16 | 4.07e-16 | 1.13e-07 |
| cu1 | 12 | 26 | 0 | 0 | 0 | 3.39e-07 |
| state_cleanup_1 | 12 | 26 | 0 | 0 | 0 | 3.7e-07 |
| rc | 4 | 70 | 0 | 0 | 0 | 8.44e-07 |

[Regression tests](../../tests/lindblad/test_cpu_reduction.py) exercise dynamic and static couplings, population transfers between interleaved blocks, complex coherences, parameter overrides, mixed eligible and ineligible batches, output projections, both integral methods, event fallback and unsupported modes. Eight additional seeded models with 6–13 levels were checked against SciPy DOP853 integrating the full complex master equation with independently constructed drive and decay terms. Both solvers agreed within 3e−10 absolute entry error.

The speedups above are for the implemented CPU adaptive paths. The [earlier screen](README.md) measured dense-grid sharing, CUDA host memory and field queries separately. Those timings are prototype results. They are not included in the CPU ratios.

### Parallel check

Four workers repeated all 11 systems with both solvers, at least four rows per batch, 120 trajectories per policy. Full complex time series matched the previous serial solver exactly for automatic and disabled reduction. Forced reduction differed by at most 2.11e−15. Separate short calls with statistics enabled confirmed 32 of 120 trajectories took the automatic block path, compared with 120 forced and zero disabled. The [raw data](combined.json) include these counts.
