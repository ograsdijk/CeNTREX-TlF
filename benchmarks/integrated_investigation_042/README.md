# Symbolic setup and integrated batch solver on local 0.4.2

Isolated prototypes on Windows, using the local editable source with the first batch improvements. No production changes. Samples and checks contain paired milliseconds and validation data. Ratios are median original time divided by candidate time within each pair, followed by the interquartile range. Above 1 favors the candidate. These ranges measure scatter. Field sweeps also include differences between systems at different fields.

## Complete setup

Each pair rebuilds the model and prepares the Rust problem. Order alternates. An empty template table starts each series. The cache key includes the manifold grouping, main state indices, per-field nonzero edges, drive and detuning symbols, and polarization symbols. A miss uses the original transformation and saves its symbolic diagonal before numerical energy substitution. A hit substitutes fresh energies and regenerates the upper triangle from current field matrices and main couplings, then takes the conjugate for the lower triangle.

| System | Hits / builds | All pairs | Hits only | Misses only | Total original → candidate (s) |
|---|---:|---:|---:|---:|---:|
| p2_x | 7/9 | 1.31 [1.28, 1.43] | 1.31 [1.29, 1.48] | 1.13 [1.05, 1.22] | 1.65 → 1.25 |
| p2_y | 7/9 | 1.29 [1.10, 1.39] | 1.39 [1.20, 1.51] | 1.08 [1.04, 1.13] | 1.75 → 1.35 |
| p2_ell | 7/9 | 1.30 [1.07, 1.43] | 1.40 [1.22, 1.45] | 0.81 [0.76, 0.86] | 1.60 → 1.33 |
| p2_circ | 7/9 | 1.30 [1.06, 1.36] | 1.36 [1.26, 1.44] | 0.93 [0.93, 0.94] | 1.45 → 1.17 |
| p2_xz | 6/9 | 1.23 [1.17, 1.24] | 1.24 [1.19, 1.40] | 1.19 [1.10, 1.21] | 1.93 → 1.52 |
| p2_x_short | 7/9 | 1.21 [1.14, 1.57] | 1.47 [1.20, 1.62] | 0.94 [0.83, 1.04] | 1.35 → 1.05 |
| r2_f4 | 5/9 | 1.19 [1.06, 1.44] | 1.44 [1.31, 1.44] | 0.99 [0.92, 1.07] | 3.18 → 2.67 |
| r3_f1_7o2_f4 | 5/9 | 1.26 [0.94, 1.37] | 1.37 [1.31, 1.38] | 0.92 [0.89, 0.96] | 5.16 → 4.53 |
| r3_f1_9o2_f4 | 3/9 | 0.96 [0.93, 1.17] | 1.37 [1.27, 1.40] | 0.94 [0.90, 0.95] | 5.12 → 4.95 |
| rc_scan | 2/7 | 1.40 [0.97, 2.24] | 3.29 [3.12, 3.46] | 1.26 [0.69, 1.40] | 11.39 → 8.66 |

## Follow-up with the rotating frequencies as the key

The strict table above invalidates on any changed nonzero coupling. This second sweep recomputed the graph solution, propagated frequencies within each manifold and checked every edge against its drive before looking up the diagonal by frequency vector. Other key fields remained the same. All tested matrices, collapse arrays and initial densities matched exactly. Each comparison uses a fresh paired baseline. This remains an experiment. Overlapping tones or inconsistent graph solutions would need the original builder, and a general implementation must account for symbolic cancellations.

| System | Hits / builds | Paired speedup | Total original → candidate (s) |
|---|---:|---:|---:|
| r2_f4 | 8/9 | 1.31 [1.27, 1.43] | 3.30 → 2.50 |
| r3_f1_9o2_f4 | 8/9 | 1.29 [1.24, 1.34] | 5.15 → 4.13 |
| p2_xz | 8/9 | 1.21 [1.10, 1.45] | 2.13 → 1.66 |
| rc_scan | 6/7 | 3.20 [3.02, 3.51] | 12.11 → 4.44 |

P2 used X, Y, elliptical (1, 0.4i, 0), circular (−1, i, 0), separate X and Z fields, and X without the opposite-parity partner (short). P2 and R2/R3 used 171.6, 170, 180, 100, 200, 250, 50, 0, 171.6 V/cm along z. B was 0.01 G except 0.03 G at the last point. RC used 200, 199, 201, 180, 220, 171.6 and 250 V/cm at 0.01 G. The field sweeps test equivalence to the existing builder, including its state identification assumptions. Few misses per system make miss ratios approximate.

All pairs checked exact SymPy matrix equality and identical collapse arrays and initial densities. Separate checks changed the Rabi and detuning symbols independently and verified both missed, then returned to the original key and hit. Nine P2/R2/R3 configurations warmed at 171.6 V/cm and rebuilt at 175 V/cm gave identical driven complex density matrices at 11 times over 100 ns. Each showed nonzero evolution. This is evidence for the tested topologies only. Any future implementation should retain the ordinary path for unresolved phases, changing or cancelling edges, and unsupported drive graphs.

## Rotating-frame stage alone

Seven paired replays per system, rotating the order of ordinary, miss and hit calls. The replay keeps the original field matrices and adds an index-dependent offset to the diagonal energies. It isolates symbolic work from model generation and preparation. All matrices matched exactly.

| System | Drives | Fields per drive | Original ms | Miss ms | Hit ms | Hit speedup |
|---|---:|---|---:|---:|---:|---:|
| rc | 3 | [1, 2, 2] | 897.6 | 879.6 | 154.1 | 6.19 [5.98, 6.24] |
| cu1 | 1 | [2] | 157.0 | 191.9 | 19.1 | 7.86 [6.36, 8.82] |
| state_cleanup_1 | 1 | [2] | 451.3 | 511.6 | 67.6 | 6.68 [5.02, 7.84] |

## Integrated solver

Six warmed paired runs per row with alternating or rotating order, single-threaded BLAS. The control is the ordinary independent adaptive solver in the same release binary. The prototype interleaves four or eight trajectories in an AVX2/FMA kernel and shares the Hamiltonian and step schedule. The largest per-trajectory normalized RMS error controls each step. No per-system compilation. The measured public batch call starts with packed inputs and includes lane conversion, stages, error control, output, boundary handling and complex unpacking. No preparation or validation work is timed.

Each window spans 1 µs with 11 equally spaced full-density samples, starting at 125 ns for R2 EOM and RC, and centered at 0.0245 m / (184 m/s) for both cleanup fixtures. Switches split RC into five segments and cleanup into two. Initial step 2 ns, relative tolerance 1e−7 and absolute 1e−9. The first four rows use the fixtures' usual pure initial states. Other rows take the first states up to the requested count, then supplement with deterministic convex mixtures (seed 43) when needed. Mixtures may differ in difficulty. The exploratory RC single-thread run partly overlapped a symbolic pilot. Treat small differences there cautiously.

| Fixture, solver, threads, states | Independent ms | Four lanes ms | Four lanes speedup | Eight lanes speedup | Extra four-lane RHS work |
|---|---:|---:|---:|---:|---:|
| r2_eom dopri5 4t 4 | 32.3 | 72.5 | 0.47 [0.41, 0.50] | — | +22.9% |
| cu1 dopri5 4t 12 | 42.7 | 39.0 | 1.08 [1.06, 1.11] | — | +18.9% |
| state_cleanup_1 dopri5 4t 12 | 51.5 | 45.8 | 1.11 [1.09, 1.19] | — | +16.7% |
| rc dopri5 4t 4 | 241.9 | 681.6 | 0.36 [0.35, 0.37] | — | +25.3% |
| r2_eom dopri5 1t 8 | 159.6 | 141.0 | 1.18 [1.13, 1.24] | 0.72 [0.67, 0.74] | +18.7% |
| r2_eom tsit5 1t 8 | 161.3 | 125.9 | 1.27 [1.23, 1.28] | 0.74 [0.72, 0.77] | +19.2% |
| r2_eom dopri5 4t 16 | 131.0 | 103.4 | 1.29 [1.18, 1.34] | — | +13.7% |
| rc dopri5 1t 8 | 1523.0 | 1496.6 | 1.03 [0.97, 1.07] | 0.64 [0.62, 0.69] | +20.5% |
| rc tsit5 1t 8 | 1237.1 | 1303.4 | 0.95 [0.93, 0.96] | 0.61 [0.61, 0.62] | +20.5% |
| rc dopri5 4t 16 | 912.7 | 775.7 | 1.19 [1.16, 1.26] | — | +15.8% |
| cu1 dopri5 1t 8 | 76.8 | 56.1 | 1.37 [1.36, 1.38] | 1.03 [1.00, 1.05] | +17.4% |
| cu1 tsit5 1t 8 | 67.8 | 52.3 | 1.29 [1.29, 1.30] | 1.04 [1.04, 1.05] | +17.3% |
| cu1 dopri5 4t 16 | 52.0 | 36.6 | 1.45 [1.39, 1.46] | — | +16.4% |
| state_cleanup_1 dopri5 1t 8 | 101.9 | 74.0 | 1.37 [1.36, 1.39] | 0.89 [0.86, 0.89] | +17.4% |
| state_cleanup_1 tsit5 1t 8 | 88.3 | 65.7 | 1.36 [1.33, 1.41] | 0.88 [0.87, 0.92] | +17.4% |
| state_cleanup_1 dopri5 4t 16 | 74.1 | 47.4 | 1.56 [1.48, 1.63] | — | +14.9% |

Independent control had maximum absolute complex entry error 8.44e-07, maximum trace deviation 2.11e-15 and minimum sampled eigenvalue -3.62e-09.

4 lanes had maximum absolute complex entry error 8.44e-07, maximum trace deviation 1.89e-15 and minimum sampled eigenvalue -3.62e-09.

8 lanes had maximum absolute complex entry error 8.44e-07, maximum trace deviation 1.67e-15 and minimum sampled eigenvalue -3.62e-09.

Errors use independent solves with both tolerances tightened 1,000-fold for the same method. The largest difference between ordinary and grouped solves at normal tolerances was 5.46e-07. Small negative eigenvalues occurred in both paths. These are sampled comparisons and do not establish positivity or accuracy over a full transit. RHS work counts group evaluations times lane width, relative to independent evaluations. In the JSON, stats lists evaluation counts per segment and timing arrays follow independent, four, then eight where present.

Keep independent solves for small batches. With four states, a four-lane group occupies only one worker. Four lanes merit further tests when there are enough groups to fill the pool, particularly for cleanup. Eight lanes had no consistent advantage. These tests cover a common Hamiltonian, with no per-row overrides, events or integral outputs. A future comparison should include full transits and the earlier precompiled width-specific kernel before choosing any default. Speedups from the two prototypes cannot be assumed to multiply.
