# CeNTREX-TlF 0.4.2 optimization screen

> Follow-up — [implemented RK and density reduction results](combined.md) include paired full photon scans using both changes. The screen below records the earlier prototypes.

Benchmark-only experiments against the local optimized CPython 3.11 extension. Package sources, installed extension and solver defaults are unchanged. Windows, Ryzen 7 9800X3D, RTX 5070 Ti, one BLAS thread. The local working tree includes optimizations beyond Git HEAD f94ad833. [Raw timings, numerical checks and binary hashes](samples.json) identify the two builds.

**Prioritize AVX2 error estimation and stage arithmetic together.** Across 22 solver and system combinations the median paired speedup was 1.12× against the installed library and 1.10× against the scratch control. The largest selective opportunities were disconnected density blocks and interpolating only the requested spectral line. Treat the grid changes primarily as memory improvements. Per-system compilation and SIMD workspace reuse have little evidence of a general throughput benefit.

All speedups are baseline time divided by candidate time within each repeat. Cells show the median and [25th, 75th percentiles] of those ratios. Values below 1 indicate slowdowns. These quartiles describe scatter, not confidence bounds. Where reported, milliseconds are separate medians. Warm runs used rotating or alternating execution order. Compilation and preparation are excluded unless indicated. Results apply to this hardware and these workloads.

## Full interaction checks

DOPRI5, retained opposite parity, compact Q1 and R2, 108.696 µs, 12 paired repeats across two runs. Photon scans use four CPU workers, four detunings (−80, −27, 26, 80 MHz), and all 801 notebook samples. Block tests use a single default-parameter trajectory and 11 full density samples. These are different workloads. Every compared output matched exactly.

| Workload | Candidate | Stock ms | Trial ms | Speedup |
|---|---|---|---|---|
| photons q1 | Both RK changes | 191.092 | 169.073 | 1.12 [1.03, 1.27] |
| photons q1 | Generated product | 191.092 | 188.924 | 1.03 [0.96, 1.15] |
| density q1 | Blocks | 29.387 | 11.393 | 2.38 [2.15, 2.89] |
| photons r2_transit | Both RK changes | 1554.988 | 1345.983 | 1.15 [1.13, 1.19] |
| photons r2_transit | Generated product | 1554.988 | 1486.551 | 1.02 [0.97, 1.08] |
| density r2_transit | Blocks | 598.058 | 394.191 | 1.53 [1.48, 1.57] |

## Independent CPU solves

Ten paired runs per row in two warmed processes. Scratch control uses the same build as the candidates with the experiments disabled. Median stock/control across rows was 1.03×. For small differences, inspect both baselines. The median individual stage and error speedups against stock were 1.05× and 1.09×, respectively. Against control these were 1.02× and 1.07×. The combined change had a median above 1 in 21 of 22 rows and a lower quartile above 1 in 19. Speedups cannot be multiplied.

Single worker, full complex output at 11 times, 1 µs except R0 at 10 µs. Timing uses the first initial state except R0, which uses all four to include driven states. Each R0 sample averages 17 calls and Q1 averages seven. Initial step 2 ns, relative tolerance 1e−7, absolute tolerance 1e−9. The method-selection harness aligns switching boundaries. The R2 transit row below is a 1 µs window of the retained-parity model.

The scratch Rust build uses explicit four-double AVX2 arithmetic for the stage sums and embedded error estimate, preserving scalar order including the sum of squared scaled errors. These timings concern independent trajectories. No conclusions about cross-trajectory SIMD error control follow from them.

### DOPRI5

| System | Stock ms | Control | Stages | Error | Both | Generated | Blocks |
|---|---|---|---|---|---|---|---|
| r0 | 0.739 | 1.04 [1.03, 1.07] | 1.10 [1.04, 1.20] | 1.10 [1.08, 1.21] | 1.20 [1.13, 1.23] | 1.06 [1.02, 1.22] | 2.17 [1.93, 2.37] |
| p2 | 13.241 | 1.01 [1.00, 1.05] | 1.04 [0.98, 1.08] | 1.06 [0.97, 1.12] | 1.13 [1.07, 1.16] | 1.03 [0.97, 1.05] | 1.77 [1.72, 1.82] |
| q1 | 0.995 | 1.01 [0.94, 1.04] | 1.01 [0.98, 1.14] | 1.11 [1.04, 1.40] | 1.13 [1.06, 1.29] | 1.06 [1.00, 1.13] | 1.95 [1.89, 2.14] |
| r2_static | 17.216 | 1.04 [0.97, 1.09] | 1.02 [0.95, 1.07] | 1.11 [1.03, 1.14] | 1.16 [1.02, 1.30] | 0.99 [0.93, 1.03] | 0.79 [0.77, 0.88] |
| r2_eom | 17.003 | 1.03 [1.00, 1.05] | 1.06 [0.97, 1.08] | 1.08 [1.01, 1.10] | 1.10 [1.06, 1.12] | 1.01 [1.00, 1.04] | 0.81 [0.79, 0.83] |
| r2_transit | 9.509 | 1.01 [1.01, 1.03] | 1.04 [1.01, 1.05] | 1.10 [1.09, 1.13] | 1.12 [1.10, 1.16] | 1.01 [1.00, 1.05] | 1.55 [1.49, 1.57] |
| r3_f1_7o2_f4 | 32.656 | 1.03 [0.96, 1.09] | 1.05 [0.94, 1.14] | 1.17 [1.08, 1.25] | 1.18 [0.99, 1.21] | 1.03 [0.89, 1.13] | 0.78 [0.73, 0.83] |
| r3_f1_9o2_f4 | 14.644 | 1.02 [0.99, 1.05] | 1.03 [1.01, 1.05] | 1.10 [1.02, 1.13] | 1.11 [1.07, 1.13] | 1.04 [1.03, 1.06] | 0.84 [0.81, 0.87] |
| cu1 | 6.221 | 1.06 [1.03, 1.09] | 1.04 [1.00, 1.08] | 1.09 [1.04, 1.11] | 0.97 [0.93, 1.03] | 1.01 [0.97, 1.04] | 1.01 [0.95, 1.03] |
| state_cleanup_1 | 8.554 | 1.09 [0.98, 1.25] | 1.02 [0.97, 1.15] | 1.08 [1.00, 1.20] | 1.14 [1.05, 1.30] | 1.05 [0.92, 1.16] | 1.03 [0.96, 1.18] |
| rc | 135.922 | 1.03 [1.01, 1.05] | 1.05 [1.04, 1.07] | 1.06 [1.04, 1.10] | 1.11 [1.07, 1.13] | 1.11 [1.08, 1.15] | 0.89 [0.86, 0.92] |

### TSIT5

| System | Stock ms | Control | Stages | Error | Both | Generated | Blocks |
|---|---|---|---|---|---|---|---|
| r0 | 0.663 | 0.90 [0.78, 1.02] | 1.07 [0.93, 1.15] | 1.09 [0.95, 1.17] | 1.12 [0.92, 1.21] | 1.00 [0.77, 1.09] | 1.79 [1.61, 2.20] |
| p2 | 12.244 | 1.00 [0.94, 1.06] | 1.04 [0.96, 1.07] | 1.06 [1.03, 1.10] | 1.13 [1.08, 1.18] | 0.96 [0.90, 1.00] | 1.67 [1.57, 1.82] |
| q1 | 0.885 | 1.03 [1.01, 1.11] | 1.09 [1.02, 1.10] | 1.10 [0.98, 1.15] | 1.10 [1.02, 1.16] | 1.05 [0.94, 1.08] | 1.84 [1.61, 2.03] |
| r2_static | 15.497 | 1.01 [0.93, 1.04] | 1.00 [0.93, 1.06] | 1.11 [0.99, 1.27] | 1.12 [1.05, 1.29] | 0.98 [0.96, 1.02] | 0.78 [0.76, 0.85] |
| r2_eom | 14.731 | 0.97 [0.86, 1.05] | 1.02 [0.99, 1.13] | 1.05 [0.97, 1.12] | 1.12 [1.04, 1.14] | 1.01 [0.93, 1.03] | 0.80 [0.76, 0.82] |
| r2_transit | 8.908 | 1.06 [0.99, 1.10] | 1.10 [1.07, 1.15] | 1.14 [1.06, 1.22] | 1.17 [1.10, 1.24] | 1.02 [0.92, 1.12] | 1.62 [1.48, 1.81] |
| r3_f1_7o2_f4 | 31.432 | 1.01 [0.93, 1.06] | 1.09 [1.03, 1.20] | 1.07 [1.02, 1.15] | 1.10 [1.06, 1.27] | 0.94 [0.88, 1.02] | 0.87 [0.79, 0.95] |
| r3_f1_9o2_f4 | 13.300 | 1.05 [1.01, 1.16] | 1.06 [1.03, 1.09] | 1.12 [1.07, 1.13] | 1.16 [1.13, 1.24] | 1.07 [1.05, 1.14] | 0.85 [0.82, 0.87] |
| cu1 | 5.348 | 0.99 [0.98, 1.03] | 1.05 [1.00, 1.08] | 1.07 [1.06, 1.10] | 1.09 [1.09, 1.11] | 1.00 [1.00, 1.02] | 0.97 [0.85, 1.01] |
| state_cleanup_1 | 7.101 | 1.04 [0.92, 1.05] | 1.05 [0.86, 1.08] | 1.08 [0.94, 1.11] | 1.12 [1.07, 1.15] | 1.02 [0.93, 1.14] | 0.97 [0.90, 0.99] |
| rc | 134.930 | 1.05 [0.99, 1.13] | 1.12 [1.01, 1.26] | 1.13 [1.06, 1.23] | 1.12 [1.05, 1.23] | 1.10 [1.04, 1.15] | 0.95 [0.90, 0.96] |

### Numerical verification and structure

For every system, all available initial states and both solvers, the scratch control, stages, error, combined RK and generated product matched the installed solver exactly. Block reduction retained all populations and all within-block coherences. The structural reach column counts reachable coordinates, which can be smaller than this prototype's allocation. It uses connected components of the Hamiltonian pattern, population transfers between blocks and the original full RMS denominator. The test requires zero cross-block initial coherences. A production path would need to verify the closure for the full drive and decay model, handle other outputs and fall back safely. Test dispatch on highly disconnected systems only. This prototype loses time on nearly connected systems.

The tight column compares the installed solutions to installed DOPRI5 at 1e−10 relative and 1e−12 absolute tolerances. This is a sensitivity check, not a bound on physical error. Differences are maximum absolute complex entries over states, times and both solvers. Trace differences are between candidate and installed results. Compiling a separate Rust product per sparse pattern took 0.25–0.75 s here, excluding pattern discovery and loading. Its full photon scans gave no repeatable advantage over precompiled widths. Keep per-system compilation out of defaults.

| System | States tested | Reach / retained / full | Block Δ | Trace Δ | Tight Δ | Compile s |
|---|---|---|---|---|---|---|
| r0 | 4 | 14 / 16 / 100 | 0 | 0 | 1.01e-08 | 0.441 |
| p2 | 1 | 299 / 301 / 841 | 0 | 0 | 7.54e-07 | 0.278 |
| q1 | 1 | 71 / 73 / 289 | 0 | 0 | 5.97e-08 | 0.252 |
| r2_static | 4 | 1446 / 1446 / 1600 | 1.55e-15 | 1.5e-15 | 3.92e-07 | 0.416 |
| r2_eom | 4 | 1446 / 1446 / 1600 | 2.11e-15 | 1.47e-15 | 5.57e-07 | 0.452 |
| r2_transit | 1 | 584 / 584 / 1444 | 0 | 0 | 1.72e-07 | 0.371 |
| r3_f1_7o2_f4 | 1 | 2119 / 2119 / 2401 | 5.55e-16 | 6.24e-16 | 3.11e-07 | 0.435 |
| r3_f1_9o2_f4 | 1 | 2119 / 2119 / 2401 | 5.55e-16 | 4.07e-16 | 1.13e-07 | 0.409 |
| cu1 | 12 | 488 / 488 / 676 | 0 | 0 | 3.39e-07 | 0.290 |
| state_cleanup_1 | 12 | 488 / 488 / 676 | 0 | 0 | 3.7e-07 | 0.375 |
| rc | 4 | 4360 / 4360 / 4900 | 0 | 0 | 8.44e-07 | 0.752 |

## SIMD workspace reuse

Reusing the interleaved state, RHS scratch and adaptive solver buffers between groups helps when allocations dominate. The single-worker comparison uses four lanes and eight pairs against the scratch control. The short probe is 64 trajectories over just 2 ns, the longer one is 16 over the ordinary window. Both use DOPRI5. The RC long probe overlapped a preliminary GPU run, so treat it as indicative. All reuse outputs matched installed SIMD at the same lane width.

| System | Trajectories | Control ms | Reuse ms | Speedup |
|---|---|---|---|---|
| r0 | 64 | 0.601 | 0.447 | 1.34 [1.34, 1.36] |
| r0 | 16 | 1.540 | 1.539 | 1.00 [0.92, 1.04] |
| p2 | 64 | 15.877 | 12.821 | 1.24 [1.17, 1.30] |
| p2 | 16 | 163.995 | 154.970 | 1.02 [0.98, 1.05] |
| q1 | 64 | 3.557 | 2.753 | 1.29 [1.21, 1.33] |
| q1 | 16 | 7.604 | 7.617 | 1.00 [0.98, 1.03] |
| r2_static | 64 | 44.208 | 20.667 | 1.97 [1.89, 2.14] |
| r2_eom | 64 | 24.902 | 19.229 | 1.23 [1.21, 1.36] |
| r2_eom | 16 | 242.093 | 249.676 | 0.98 [0.93, 1.01] |
| r2_transit | 64 | 18.965 | 13.274 | 1.44 [1.42, 1.48] |
| r3_f1_7o2_f4 | 64 | 56.915 | 33.487 | 1.67 [1.58, 1.73] |
| r3_f1_9o2_f4 | 64 | 57.161 | 31.249 | 1.83 [1.72, 1.96] |
| cu1 | 64 | 9.238 | 7.299 | 1.26 [1.19, 1.34] |
| cu1 | 16 | 112.155 | 113.368 | 0.97 [0.95, 1.02] |
| state_cleanup_1 | 64 | 11.148 | 7.761 | 1.39 [1.37, 1.48] |
| rc | 64 | 173.114 | 108.404 | 1.58 [1.49, 1.65] |
| rc | 16 | 3094.375 | 3004.432 | 1.03 [1.03, 1.04] |

Eight workers, six paired runs per case. 128 trajectories cover 2 ns and 32 cover 1 µs. Parallel scratch reuse is local to each Rayon job. A job with only one group gets no reuse. The control comparison isolates reuse from other build differences. No consistent parallel gain justifies prioritizing this change.

| System | Lanes | Trajectories | Stock ms | Reuse ms | Stock / reuse | Control / reuse |
|---|---|---|---|---|---|---|
| cu1 | 2 | 128 | 13.270 | 13.711 | 0.94 [0.94, 1.13] | 1.08 [1.03, 1.13] |
| cu1 | 4 | 128 | 12.421 | 11.718 | 1.06 [1.05, 1.09] | 1.02 [0.99, 1.03] |
| cu1 | 8 | 128 | 12.791 | 11.997 | 1.10 [1.04, 1.14] | 0.97 [0.94, 1.04] |
| cu1 | 2 | 32 | 62.289 | 63.558 | 0.96 [0.94, 1.04] | 1.02 [0.99, 1.03] |
| cu1 | 4 | 32 | 50.537 | 52.589 | 1.03 [0.92, 1.08] | 0.97 [0.97, 1.02] |
| cu1 | 8 | 32 | 117.346 | 113.654 | 1.06 [0.99, 1.15] | 1.03 [0.91, 1.09] |
| state_cleanup_1 | 2 | 128 | 16.711 | 15.241 | 1.06 [1.01, 1.14] | 1.04 [0.96, 1.11] |
| state_cleanup_1 | 4 | 128 | 16.215 | 14.881 | 1.06 [0.98, 1.10] | 0.94 [0.92, 0.95] |
| state_cleanup_1 | 8 | 128 | 13.590 | 14.000 | 1.02 [0.88, 1.19] | 1.00 [0.96, 1.12] |
| state_cleanup_1 | 2 | 32 | 74.366 | 71.726 | 1.04 [0.98, 1.07] | 1.06 [1.05, 1.07] |
| state_cleanup_1 | 4 | 32 | 65.415 | 66.272 | 0.97 [0.93, 1.02] | 1.04 [0.97, 1.06] |
| state_cleanup_1 | 8 | 32 | 168.555 | 178.901 | 0.94 [0.88, 1.01] | 1.10 [0.90, 1.11] |
| r2_eom | 2 | 128 | 35.383 | 33.689 | 1.03 [1.03, 1.08] | 1.00 [0.97, 1.03] |
| r2_eom | 4 | 128 | 29.877 | 30.121 | 0.98 [0.96, 1.01] | 0.97 [0.97, 1.04] |
| r2_eom | 8 | 128 | 31.534 | 30.595 | 1.02 [1.00, 1.07] | 0.98 [0.96, 1.03] |
| r2_eom | 2 | 32 | 109.949 | 104.411 | 1.05 [0.96, 1.12] | 1.01 [0.97, 1.04] |
| r2_eom | 4 | 32 | 110.299 | 109.151 | 1.00 [0.98, 1.02] | 1.05 [0.96, 1.09] |
| r2_eom | 8 | 32 | 332.327 | 330.164 | 0.98 [0.94, 1.03] | 0.98 [0.93, 1.00] |

## Shared initial states in dense grids

Serial dense_eig, unique parameter points × initial rows, final populations, 12 pairs across two runs. The prototype reuses packed initial rows across parameter points instead of tiling them and grouping repeated parameters. Initial rows cycle through the fixture states. All populations matched exactly. The largest time benefit was on the large R0 grid. No multiprocessing or duplicate-parameter case was tested.

In both grid tables peak values are separate tracemalloc measurements in MiB, averaging two probes for dense and one for CUDA. These cover traced host allocations during a call. They exclude device memory and are not total process memory.

| Grid | Stock ms | Shared ms | Speedup | Stock MiB | Shared MiB |
|---|---|---|---|---|---|
| r0 32x1024 | 80.527 | 56.009 | 1.47 [1.42, 1.47] | 58.71 | 6.95 |
| r2_static 3x128 | 2334.145 | 2266.554 | 1.02 [1.00, 1.03] | 218.59 | 209.20 |
| q1 6x64 | 15.240 | 14.217 | 1.01 [0.97, 1.07] | 3.90 | 2.18 |
| p2 4x32 | 84.183 | 79.006 | 1.01 [0.99, 1.05] | 10.51 | 8.86 |
| r0 128x4 | 91.397 | 88.820 | 1.02 [0.96, 1.08] | 1.17 | 0.35 |

## Chunked CUDA grid inputs

CU1 on an RTX 5070 Ti. Ten pairs, persistent CUDA session on both sides, dt 1 ns, at most 512 trajectories per device batch. The prototype expands packed inputs only for the current chunk. Both parameter arrays and output storage still scale with total grid size. Final populations were timed. Separate full packed density checks were exact for both fixed-step solvers on all grids, including four distinct rolled initial states. The case for this change is host memory.

| Solver, grid, steps | Stock ms | Chunked ms | Speedup | Stock MiB | Chunked MiB |
|---|---|---|---|---|---|
| fixed_ck54 128x1 64 | 9.990 | 9.560 | 1.04 [1.01, 1.11] | 0.87 | 0.87 |
| fixed_ck54 512x1 64 | 16.569 | 16.744 | 1.00 [0.92, 1.06] | 3.26 | 3.27 |
| fixed_ck54 4096x1 64 | 113.777 | 113.041 | 1.01 [0.99, 1.03] | 24.35 | 4.95 |
| fixed_ck54 1024x4 64 | 113.714 | 112.499 | 1.01 [1.01, 1.03] | 24.08 | 4.68 |
| fixed_ck54 512x1 1000 | 195.208 | 195.360 | 1.00 [1.00, 1.00] | 3.24 | 3.28 |
| fixed_tsit5 128x1 64 | 11.043 | 11.324 | 0.97 [0.92, 1.00] | 0.87 | 0.87 |
| fixed_tsit5 512x1 64 | 21.413 | 20.976 | 1.02 [0.98, 1.06] | 3.22 | 3.27 |
| fixed_tsit5 4096x1 64 | 137.904 | 137.555 | 1.00 [0.99, 1.01] | 24.35 | 4.97 |
| fixed_tsit5 1024x4 64 | 141.049 | 140.016 | 1.00 [0.99, 1.01] | 24.08 | 4.70 |
| fixed_tsit5 512x1 1000 | 242.422 | 242.256 | 1.00 [1.00, 1.00] | 3.27 | 3.29 |

## Interpolate only the requested transition

Eight pairs per case. Optical grids from 0 to 300 V/cm contain 2,209, 7,333 and 23,498 components at ground J maxima 2, 4 and 8. Cold means one lookup after resetting interpolation caches only. Warm timings cover 64 fields for the same line. Grid building and label indexing are excluded. Selective PCHIP caches are keyed by line and parity. Every returned component record matched exactly at all stored fields and 128 random fields per grid for unfiltered, allowed and forbidden selections. A bounded cache or a switch back to full-grid interpolation would be prudent for workloads querying many different lines.

| J max | Line | Cache | Stock ms | Selective ms | Speedup |
|---|---|---|---|---|---|
| 2 | P2_F1_3o2_F1 | warm | 11.151 | 9.730 | 1.12 [1.04, 1.27] |
| 2 | P2_F1_3o2_F1 | cold | 2.795 | 1.151 | 2.56 [2.21, 2.68] |
| 2 | Q1_F1_3o2_F2 | warm | 11.667 | 10.268 | 1.03 [1.02, 1.20] |
| 2 | Q1_F1_3o2_F2 | cold | 2.773 | 1.269 | 2.22 [2.14, 2.40] |
| 2 | R2_F1_7o2_F3 | warm | 19.122 | 17.396 | 1.09 [1.07, 1.13] |
| 2 | R2_F1_7o2_F3 | cold | 3.270 | 1.607 | 1.99 [1.79, 2.19] |
| 4 | P2_F1_3o2_F1 | warm | 9.956 | 6.367 | 1.48 [1.38, 1.56] |
| 4 | P2_F1_3o2_F1 | cold | 6.643 | 0.850 | 7.72 [6.96, 8.66] |
| 4 | Q1_F1_3o2_F2 | warm | 8.965 | 5.985 | 1.43 [1.33, 1.53] |
| 4 | Q1_F1_3o2_F2 | cold | 8.883 | 1.334 | 6.82 [6.31, 7.50] |
| 4 | R2_F1_7o2_F3 | warm | 20.574 | 15.248 | 1.34 [1.15, 1.56] |
| 4 | R2_F1_7o2_F3 | cold | 7.594 | 1.063 | 7.15 [6.06, 7.83] |
| 4 | R3_F1_7o2_F4 | warm | 20.808 | 19.649 | 1.12 [1.02, 1.25] |
| 4 | R3_F1_7o2_F4 | cold | 8.029 | 1.645 | 4.96 [4.85, 5.50] |
| 4 | R3_F1_9o2_F4 | warm | 18.537 | 15.131 | 1.19 [1.13, 1.30] |
| 4 | R3_F1_9o2_F4 | cold | 8.031 | 1.315 | 5.99 [5.34, 6.46] |
| 8 | P2_F1_3o2_F1 | warm | 14.338 | 6.764 | 2.12 [2.02, 2.37] |
| 8 | P2_F1_3o2_F1 | cold | 31.650 | 1.688 | 17.72 [14.49, 23.14] |
| 8 | Q1_F1_3o2_F2 | warm | 14.686 | 6.120 | 2.37 [2.30, 2.40] |
| 8 | Q1_F1_3o2_F2 | cold | 30.842 | 1.697 | 17.41 [13.08, 25.07] |
| 8 | R2_F1_7o2_F3 | warm | 19.510 | 11.099 | 1.88 [1.53, 1.97] |
| 8 | R2_F1_7o2_F3 | cold | 31.326 | 2.549 | 13.30 [11.19, 16.74] |
| 8 | R3_F1_7o2_F4 | warm | 29.015 | 21.387 | 1.37 [1.24, 1.51] |
| 8 | R3_F1_7o2_F4 | cold | 33.602 | 2.366 | 14.71 [11.97, 17.74] |
| 8 | R3_F1_9o2_F4 | warm | 28.749 | 19.039 | 1.56 [1.42, 1.67] |
| 8 | R3_F1_9o2_F4 | cold | 29.918 | 2.377 | 12.49 [11.86, 15.12] |

## Provenance

The local scratch harness in `tmp/review3` used the existing method-selection, cross-system, paired P2, retained-parity notebook and CU1 GPU fixtures. It built a separate release extension from a copy of the working tree and used in-process Python alternatives for the grid experiments. The scratch hooks are benchmark-only and are unsuitable for production use. No timings include rebuilding the package. The raw file contains all reported samples, ordered by the variant lists at its top. The six-repeat preliminary CPU screen uses the validation order, with the scratch control first. The numerical checks cover these models and inputs, not arbitrary states or parameter overrides.
