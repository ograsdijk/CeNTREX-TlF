# CPU row kernels and CUDA session validation

[Raw measurements](implementation.json) store two arrays of wall times in milliseconds per case, baseline first. Speedups are median within-pair ratios. Brackets give the 25th and 75th percentiles. Orders alternated on the local Windows system.

## CPU

The [paired harness](../batch_performance_042/paired.py) compared separate warmed processes running the previous and new CPython 3.11 release extensions with four CPU workers and single-threaded BLAS. Six repeats per case. Complete complex density comparisons for the standard fixtures and outputs of the timed workloads agreed bit-for-bit. The extra density rows in the raw file are parity checks with one timed pair. The Q1 and R2 transit cases use the full notebook interaction times.

| Case | Previous ms | New ms | Speedup [IQR] |
|---|---:|---:|---:|
| p2-4096 | 34.75 | 25.55 | 1.37 [1.15, 1.52] |
| p2-512 | 82.02 | 81.21 | 1.03 [0.99, 1.09] |
| p2-32 | 80.11 | 65.39 | 1.27 [1.19, 1.28] |
| q1-transit | 224.99 | 192.36 | 1.17 [1.11, 1.22] |
| r2-transit | 1776.65 | 1488.74 | 1.21 [1.18, 1.24] |
| r0-dopri5 | 2.14 | 1.90 | 1.17 [1.07, 1.22] |
| r0-tsit5 | 1.98 | 1.61 | 1.17 [1.11, 1.42] |
| r2_eom-dopri5 | 203.50 | 176.02 | 1.17 [1.14, 1.24] |
| r2_eom-tsit5 | 185.32 | 152.59 | 1.21 [1.10, 1.25] |
| r3_f1_7o2_f4-dopri5 | 385.79 | 334.94 | 1.17 [1.12, 1.20] |
| r3_f1_7o2_f4-tsit5 | 356.06 | 293.11 | 1.21 [1.15, 1.27] |
| r3_f1_9o2_f4-dopri5 | 183.08 | 157.58 | 1.16 [1.13, 1.19] |
| r3_f1_9o2_f4-tsit5 | 172.25 | 142.19 | 1.22 [1.20, 1.26] |
| rc-dopri5 | 542.37 | 487.83 | 1.13 [1.05, 1.16] |
| rc-tsit5 | 531.27 | 469.93 | 1.09 [1.08, 1.20] |
| cu1-dopri5 | 140.36 | 114.66 | 1.21 [1.19, 1.25] |
| cu1-tsit5 | 122.82 | 102.83 | 1.20 [1.19, 1.21] |
| state_cleanup_1-dopri5 | 172.70 | 145.00 | 1.20 [1.18, 1.21] |
| state_cleanup_1-tsit5 | 160.79 | 129.47 | 1.25 [1.21, 1.25] |

## CUDA

Ten warmed pairs of fresh versus session-backed grid scans on the RTX 5070 Ti using the CU1 fixture, fixed CK54, 1 ns steps and final populations. The detuning changed each pair. Each case also compared full packed densities at three detuning offsets. All paired results matched exactly. The first graph capture was outside the timed session calls. The benefit depends on repeated compatible work.

| Trajectories × steps | Fresh ms | Session ms | Speedup [IQR] |
|---|---:|---:|---:|
| CU1 128 x 64 | 23.31 | 10.24 | 2.27 [2.18, 2.43] |
| CU1 512 x 64 | 35.18 | 18.29 | 1.90 [1.82, 1.98] |
| CU1 512 x 1000 | 207.72 | 191.07 | 1.08 [1.08, 1.10] |

## SIMD with the new independent baseline

Eight CPU workers, six paired repetitions, DOPRI5, 1 µs windows and full density output. The [earlier SIMD protocol](../integrated_investigation_042/simd_lanes.md) used the slower independent kernel. These measurements repeat it with the precompiled widths active. The timing arrays in this section of the JSON follow lane order 1, 2, 4. Ratios above one favor grouping. The two optimizations use separate product kernels and their speedups cannot be multiplied.

| System | Trajectories | Independent ms | 2 lanes | 4 lanes |
|---|---:|---:|---:|---:|
| r2_eom | 16 | 57.57 | 0.99 [0.97, 1.05] | 0.55 [0.54, 0.56] |
| r2_eom | 32 | 110.58 | 0.99 [0.95, 1.02] | 0.98 [0.96, 1.00] |
| cu1 | 16 | 33.43 | 0.97 [0.95, 0.98] | 0.68 [0.67, 0.68] |
| cu1 | 32 | 63.88 | 0.97 [0.96, 1.01] | 1.19 [1.18, 1.20] |
| state_cleanup_1 | 16 | 40.72 | 1.02 [1.00, 1.08] | 0.70 [0.63, 0.75] |
| state_cleanup_1 | 32 | 76.71 | 1.05 [1.03, 1.06] | 1.16 [1.13, 1.18] |
| rc | 16 | 577.67 | 0.99 [0.97, 1.01] | 0.58 [0.57, 0.60] |
| rc | 32 | 1077.20 | 1.01 [1.01, 1.01] | 1.04 [1.00, 1.06] |
