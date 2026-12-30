# Combining density reduction, SIMD and threading

This historical review predates the [0.4.3 implementation and checks](validation_043.md).

**Keep independent stepping as the general default.** The installed CPU solver already takes advantage of disconnected density blocks. Its existing SIMD kernel evolves the full packed density. A scratch Rust extension combined block reduction with grouped stepping. It gave a useful additional improvement on some shared-drive batches, especially four lanes on P2 and retained-parity R2. For dense static solves the main opportunity is lower peak memory.

No experimental solver or automatic lane selector was added to the package. [Regression commands](README.md) · [Raw measurements](samples.json) · [Release review](release.md)

## How to read the measurements

Windows x64, Ryzen 7 9800X3D, CPython 3.11.13. Baseline is the optimized local 0.4.2 extension with RK arithmetic, automatic independent density reduction and precompiled row widths. The first hash in each run identifies that build. The second identifies the scratch SIMD extension. Separate warmed processes took turns. Each speedup is the median of six paired time ratios, with [25th, 75th percentiles] as scatter. Ratios above 1 favor the tested option. Milliseconds are separate medians. Single-threaded BLAS. Small differences around unity may reflect CPU scheduling or build noise.

The scratch solver uses the full Hamiltonian pattern, compact Hermitian blocks per lane, all population transfers, the original RMS denominator per trajectory, the largest lane error and the existing dense-output interpolation. Omitted entries are zeroed on output. It requires zero initial cross-block coherences and was run only on compatible data. It constructs the structural map per group. Both builds used the same runtime parameter graphs, packed inputs and adaptive tolerances.

## Full complex trajectories

Each solve saves 11 complex densities over 1 µs, except R0 at 10 µs. Initial step 2 ns, relative tolerance 1e−7, absolute tolerance 1e−9. The harness aligns switching boundaries. Eight workers and 32 initial rows, except RC with 16. Rows start with fixture states, then seeded convex mixtures. The P2, Q1, retained R2 and R3 fixtures each have one initial state, so those throughput checks repeat it. See the varied-population checks below for a separate test.

Every ratio in the next tables uses **installed independent stepping** as the reference. The last column isolates the incremental reduction effect at four lanes. The installed four-lane route has no density reduction. The eight-lane path can leave half the workers idle at 32 rows.

### DOPRI5

| Case | Independent ms | Installed 4 | Trial 2 | Trial 4 | Trial 8 | Installed 4 / trial 4 |
|---|---|---|---|---|---|---|
| r0 | 0.85 | 0.82 [0.81, 0.86] | 1.37 [1.30, 1.49] | 1.72 [1.45, 1.79] | 1.71 [1.40, 1.72] | 2.03 [1.76, 2.07] |
| q1 | 3.03 | 0.66 [0.63, 0.67] | 1.10 [1.09, 1.12] | 1.12 [1.03, 1.20] | 0.90 [0.85, 0.95] | 1.67 [1.64, 1.73] |
| p2 | 44.32 | 0.68 [0.67, 0.68] | 1.13 [1.11, 1.17] | 1.33 [1.32, 1.35] | 0.63 [0.62, 0.67] | 1.97 [1.91, 2.00] |
| r2_transit | 38.67 | 0.70 [0.69, 0.72] | 1.07 [1.06, 1.14] | 1.29 [1.28, 1.33] | 0.60 [0.59, 0.62] | 1.85 [1.82, 1.92] |
| cu1 | 62.26 | 1.19 [1.15, 1.25] | 1.03 [1.00, 1.06] | 1.38 [1.26, 1.43] | 0.68 [0.63, 0.72] | 1.12 [1.09, 1.17] |
| state_cleanup_1 | 70.27 | 1.08 [1.05, 1.08] | 1.08 [1.06, 1.09] | 1.24 [1.21, 1.29] | 0.49 [0.47, 0.50] | 1.15 [1.12, 1.23] |
| r2_static | 91.93 | 0.87 [0.83, 0.90] | 0.85 [0.84, 0.86] | 0.91 [0.89, 0.93] | 0.31 [0.29, 0.32] | 1.03 [0.97, 1.11] |
| r2_eom | 98.77 | 0.92 [0.91, 0.92] | 0.87 [0.85, 0.88] | 0.91 [0.88, 0.92] | 0.30 [0.28, 0.32] | 1.00 [0.96, 1.03] |
| r3_f1_7o2_f4 | 196.89 | 1.04 [0.99, 1.04] | 0.92 [0.88, 0.97] | 1.01 [0.97, 1.03] | 0.35 [0.34, 0.38] | 0.98 [0.95, 1.02] |
| r3_f1_9o2_f4 | 100.47 | 1.02 [0.98, 1.07] | 0.95 [0.93, 0.97] | 1.02 [1.01, 1.04] | 0.37 [0.36, 0.37] | 1.02 [0.95, 1.04] |
| rc | 567.48 | 0.58 [0.56, 0.63] | 1.01 [0.98, 1.05] | 0.61 [0.58, 0.65] | 0.22 [0.19, 0.24] | 1.02 [0.99, 1.08] |

### Tsit5

| Case | Independent ms | Installed 4 | Trial 2 | Trial 4 | Trial 8 | Installed 4 / trial 4 |
|---|---|---|---|---|---|---|
| r0 | 0.87 | 0.74 [0.61, 0.83] | 1.16 [1.13, 1.43] | 1.49 [1.44, 1.58] | 1.46 [1.36, 1.48] | 2.19 [1.89, 2.45] |
| q1 | 3.20 | 0.69 [0.64, 0.72] | 1.10 [1.02, 1.25] | 1.20 [1.16, 1.21] | 0.97 [0.81, 1.09] | 1.75 [1.62, 1.88] |
| p2 | 48.67 | 0.70 [0.65, 0.71] | 1.07 [0.95, 1.12] | 1.27 [1.19, 1.39] | 0.78 [0.77, 0.84] | 1.94 [1.86, 2.21] |
| r2_transit | 43.52 | 0.75 [0.75, 0.81] | 1.12 [1.08, 1.18] | 1.38 [1.30, 1.40] | 0.76 [0.74, 0.79] | 1.76 [1.69, 1.86] |
| cu1 | 63.33 | 1.19 [1.14, 1.23] | 1.11 [1.06, 1.20] | 1.39 [1.32, 1.45] | 0.72 [0.71, 0.74] | 1.19 [1.16, 1.21] |
| state_cleanup_1 | 81.91 | 1.01 [0.95, 1.06] | 1.12 [1.03, 1.17] | 1.30 [1.22, 1.37] | 0.62 [0.58, 0.66] | 1.20 [1.14, 1.35] |
| r2_static | 95.01 | 0.89 [0.75, 0.90] | 0.73 [0.70, 0.75] | 0.89 [0.87, 0.92] | 0.35 [0.31, 0.36] | 1.05 [1.00, 1.11] |
| r2_eom | 102.15 | 0.93 [0.90, 0.95] | 0.91 [0.78, 1.00] | 0.95 [0.86, 1.01] | 0.38 [0.36, 0.40] | 1.06 [0.93, 1.12] |
| r3_f1_7o2_f4 | 196.33 | 1.08 [1.05, 1.10] | 0.94 [0.91, 1.01] | 1.04 [0.95, 1.08] | 0.45 [0.43, 0.48] | 0.92 [0.87, 1.01] |
| r3_f1_9o2_f4 | 109.06 | 0.96 [0.92, 1.02] | 0.90 [0.83, 1.01] | 1.07 [1.03, 1.18] | 0.49 [0.45, 0.51] | 1.08 [1.03, 1.27] |
| rc | 623.40 | 0.69 [0.66, 0.70] | 1.01 [0.97, 1.08] | 0.74 [0.67, 0.74] | 0.27 [0.26, 0.28] | 1.07 [1.00, 1.13] |

### Thread and lane selection

The next table uses DOPRI5, 32 trajectories, with each comparison at the indicated worker count. Fastest is selected by median elapsed time from independent stepping and the tested lane widths. Selection on these same measurements is descriptive, not a forecast. On small R0, sub-millisecond execution makes scheduling especially visible.

| Case | Workers | Independent ms | Installed best lanes | Best with blocks | Best ms | vs independent |
|---|---|---|---|---|---|---|
| r0 | 1 | 1.55 | 1 | 8 | 0.71 | 2.19 [2.05, 2.33] |
| r0 | 4 | 1.04 | 1 | 8 | 0.51 | 1.97 [1.77, 2.21] |
| r0 | 8 | 0.85 | 1 | 8 | 0.52 | 1.71 [1.40, 1.72] |
| q1 | 1 | 11.39 | 1 | 4 | 7.88 | 1.45 [1.38, 1.48] |
| q1 | 4 | 4.55 | 1 | 4 | 3.23 | 1.46 [1.42, 1.49] |
| q1 | 8 | 3.03 | 1 | 4 | 2.74 | 1.12 [1.03, 1.20] |
| p2 | 1 | 194.45 | 1 | 4 | 140.81 | 1.36 [1.27, 1.43] |
| p2 | 4 | 74.44 | 1 | 4 | 54.07 | 1.41 [1.38, 1.47] |
| p2 | 8 | 44.32 | 1 | 4 | 32.89 | 1.33 [1.32, 1.35] |
| r2_transit | 1 | 174.64 | 1 | 4 | 135.57 | 1.34 [1.26, 1.37] |
| r2_transit | 4 | 63.36 | 1 | 4 | 51.84 | 1.26 [1.20, 1.28] |
| r2_transit | 8 | 38.67 | 1 | 4 | 29.86 | 1.29 [1.28, 1.33] |

### Different initial populations and batch sizes

These additional optical DOPRI5 checks replace 15% of the nominal initial population with a different seeded ground-state mixture for every row. The 16-row case saves full density. The 64-row case saves 11 cumulative photon integrals using each emitting state's total modeled decay rate. They differ in both output and size, so ratios compare configurations within each row. Ratios use installed independent stepping at eight workers.

| Case | Rows, output | Independent ms | Trial 2 | Trial 4 | Trial 8 | Trial 4 ms |
|---|---|---|---|---|---|---|
| q1 | 16 density | 1.77 | 1.32 [1.27, 1.36] | 1.11 [0.97, 1.18] | 0.69 [0.62, 0.73] | 1.61 |
| p2 | 16 density | 24.64 | 1.04 [0.85, 1.10] | 0.86 [0.82, 0.88] | 0.43 [0.40, 0.44] | 29.38 |
| r2_transit | 16 density | 24.76 | 1.23 [1.16, 1.35] | 0.94 [0.89, 0.96] | 0.46 [0.44, 0.48] | 26.04 |
| q1 | 64 photons | 4.93 | 1.29 [1.18, 1.40] | 1.66 [1.51, 1.76] | 1.38 [1.24, 1.42] | 3.14 |
| p2 | 64 photons | 96.21 | 1.13 [1.10, 1.17] | 1.49 [1.47, 1.56] | 1.23 [1.17, 1.36] | 64.29 |
| r2_transit | 64 photons | 74.78 | 1.16 [1.14, 1.28] | 1.46 [1.45, 1.57] | 1.11 [1.02, 1.24] | 51.05 |

### Candidate rules

Use SIMD only with a shared drive and compatible output, event and support requirements. The conservative rule tested for the scratch algorithm was to require the current independent reduction criterion, then try four lanes when at least four trajectories per worker are available and two when at least two are available. Otherwise stay independent. At eight workers the rule produced a median 1.33× across 14 eligible workload medians, with the weakest case at 1.04×. This is a retrospective screen. It is not a validated universal dispatch policy.

The current library should keep independent stepping on sparse split systems where it can already reduce. The cleanup fixtures are worth timing separately at four lanes, since they can benefit from grouping even when the block threshold would exclude them. RC has much less to remove. The number of available groups, divergence of adaptive steps and output size all matter. Limit workers to useful concurrent groups and benchmark on the target CPU.

## Varying the drive

A detuning grid changes the Hamiltonian across points. Cross-trajectory SIMD requires shared parameters, so this test used installed independent stepping with automatic density reduction. End-to-end runs cover 64 detunings from −20 to 20 MHz, a 1 µs window, and 11 accumulated photon samples. These are short parameter scans, not full beam transits. Each result was checked against serial execution with reduction disabled. The speedup denominator is parallel elapsed time and the numerator is serial elapsed time with auto enabled.

| Case | Serial ms | 4 workers ms | 8 workers ms | 4 workers | 8 workers |
|---|---|---|---|---|---|
| q1 dopri5 | 30.57 | 9.60 | 6.06 | 3.33 [2.95, 3.33] | 5.10 [4.51, 5.39] |
| q1 tsit5 | 29.73 | 9.43 | 5.60 | 3.23 [3.00, 3.35] | 5.63 [5.40, 5.70] |
| p2 dopri5 | 580.17 | 170.93 | 98.03 | 3.38 [3.29, 3.54] | 5.82 [5.75, 6.33] |
| p2 tsit5 | 504.67 | 150.03 | 84.31 | 3.39 [3.19, 3.43] | 5.90 [5.83, 5.99] |
| r2_transit dopri5 | 434.77 | 126.57 | 79.33 | 3.47 [2.88, 3.54] | 5.47 [5.41, 5.64] |
| r2_transit tsit5 | 394.08 | 125.29 | 72.19 | 3.17 [2.91, 3.39] | 5.48 [5.45, 5.49] |

## Dense eigensolver

The installed dense solver already computes the exact reachable packed coordinates and removes sink populations. All seven eligible static fixtures had one strongly connected active component. Further splitting that matrix into independent diagonal blocks saved no coordinates. The time-dependent R2 EOM, CU1, cleanup and RC drives were excluded. Freezing them would change the problem.

The separate Python prototype used a sparse directed traversal with a virtual source for the initially populated coordinates, then real LAPACK eigenvector pairs on the same reduced matrix. It avoided materializing the full complex eigenbasis during validation, reconstructed the action on deterministic complex probes, and retained eigenvalue pairing, reciprocal-condition and residual checks. Times include construction of the sparse generator from the prepared evaluator, reduction, eigensolve, LU and checks. They exclude reusable model preparation and observable evaluation. Each sample averages 12 calls on R0 and Q1 and one elsewhere. The last columns show a separate single tracemalloc probe per variant in MiB. This measures traced allocations, not process RSS.

| Case | Packed / active / sinks | Installed ms | Trial ms | Speedup | Peak installed | Peak trial |
|---|---|---|---|---|---|---|
| r0 | 100 / 11 / 2 | 0.69 | 0.69 | 0.98 [0.91, 1.04] | 0.027 | 0.032 |
| q1 | 289 / 64 / 9 | 1.54 | 1.50 | 1.03 [1.01, 1.10] | 0.340 | 0.225 |
| p2 | 841 / 296 / 5 | 19.26 | 18.23 | 1.02 [0.96, 1.09] | 5.061 | 3.646 |
| r2_transit | 1444 / 580 / 4 | 101.90 | 100.61 | 1.04 [0.99, 1.08] | 18.673 | 13.495 |
| r2_static | 1600 / 1444 / 2 | 848.81 | 813.73 | 1.04 [1.03, 1.05] | 113.508 | 81.654 |
| r3_f1_7o2_f4 | 2401 / 2116 / 3 | 2100.45 | 2010.66 | 1.04 [1.02, 1.05] | 242.158 | 173.758 |
| r3_f1_9o2_f4 | 2401 / 2116 / 3 | 2266.41 | 2167.21 | 1.04 [1.03, 1.05] | 242.008 | 173.577 |

There is little reason to add a second reachability algorithm for speed alone. Real eigenvector storage merits consideration on memory-limited machines. Dense validation covered all fixture initial states, full packed outputs and an integrated alternating-state observable with weights 1e7 at 11 sample times. The retained coordinate sets, sink sets and both outputs agreed exactly. Smaller cases also have separate graph-only and real-only measurements in the raw file.

## Numerical checks

Across all measured SIMD widths, maximum absolute difference from the installed solver at the **same lane width** was 0. Relative to the independent adaptive solves the maximum absolute complex entry difference was 5.98e-07, the maximum trace difference 3.31e-15, and the largest integrated photon difference 3.56e-11. Different lane widths share different adaptive step sequences. The 64-point parameter scans differed from reduction-disabled serial results by at most 0. A separate 9-row, four-worker check exercised partial final groups on R0, P2, Q1, retained R2 and CU1. Its two preliminary timing rounds are excluded from all reported speedups.

Each configuration was checked before timing. No magnitude cutoff was used. Scratch experiments do not establish production support for arbitrary cross-block coherences, terminal events or incompatible parameter batches.
