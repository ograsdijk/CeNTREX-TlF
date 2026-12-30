# 0.4.3 local verification

Version 0.4.3 is prepared locally and unreleased. For compatible shared-drive
batches, pass `simd_lanes=4, density_reduction="on"` to
`solve_lindblad_batch` or `initial_condition_scan`. Independent stepping
remains the default. Grouped calls with `"auto"` or `"off"` retain full
coordinates. See the [solver guide](../../README_OBE_SOLVER.md#optional-simd-across-initial-states).

## Accuracy against the saved optimized 0.4.2 checkout

The [measurements and wheel hashes](samples_043.json) compare separate
processes on Windows x64, Python 3.11.13. The reference includes earlier local
RK, density and commutator improvements. The candidate was built twice from
the same sources, first with Cargo and then as an editable install.

Both DOPRI5 and Tsit5 passed all 11 fixtures at widths 2, 4 and 8 with nine
mixed inputs and eight workers. This includes a one-row tail in each case.
The 66 full complex comparisons matched the reference at the same width
exactly. Against independent stepping the largest absolute element difference
was 5.45e-7 and the maximum trace difference was 6.01e-15. The grouped
controller uses a shared adaptive step. The single repetitions in these
checks are for accuracy only.

## Paired photon timings

Six alternating paired runs after warm-up, 64 mixed states, eight workers,
four candidate lanes. The two speedup columns show median ratios of
reference time to candidate time [25th, 75th percentiles]. Errors are
maximum absolute photon differences over all returned times and rows.

| Solver | Case | Reduced ms | vs independent | vs full SIMD | Error vs full SIMD | Error vs independent |
|---|---|---:|---:|---:|---:|---:|
| dopri5 | q1 | 2.40 | 1.65 [1.55, 1.66] | 2.87 [2.69, 2.91] | 0 | 5.6e-12 |
| dopri5 | p2 | 53.31 | 1.49 [1.41, 1.51] | 2.24 [2.16, 2.29] | 0 | 9.3e-13 |
| dopri5 | r2_transit | 45.98 | 1.36 [1.34, 1.36] | 2.02 [1.93, 2.11] | 0 | 2.9e-11 |
| tsit5 | q1 | 2.21 | 1.60 [1.55, 1.64] | 2.78 [2.71, 2.87] | 0 | 5.8e-12 |
| tsit5 | p2 | 47.25 | 1.41 [1.39, 1.43] | 2.21 [2.17, 2.25] | 0 | 8.9e-13 |
| tsit5 | r2_transit | 40.59 | 1.40 [1.39, 1.42] | 2.12 [2.08, 2.14] | 0 | 3.6e-11 |

These systems have disconnected Hamiltonian blocks. Use independent stepping
as a baseline on other drives, especially when a large connected component
leaves few coordinates to omit.

To repeat, set `$baseline` to the saved optimized package root. Run each
command again with `--solver tsit5` and a different output filename.

```powershell
.venv/Scripts/python.exe benchmarks/performance_regression/run.py --reference $baseline --candidate . --reduced-simd --rows 9 --mixtures --lanes 2 4 8 --repeat 1 --output tmp/check.json
.venv/Scripts/python.exe benchmarks/performance_regression/run.py --reference $baseline --candidate . --reduced-simd --rows 64 --mixtures --photons --cases q1 p2 r2_transit --lanes 1 4 --repeat 6 --output tmp/photons.json
```

## Local checks and remaining release work

- Python suite passed 1,173 with 7 skipped. Rust passed 81 with one ignored.
  The refreshed editable install reported 0.4.3 and passed 162 targeted tests.
  Save-time regressions cover single, batch and grid solves from zero and
  nonzero starts at 0, 1 and 20 ns offsets. The shared helpers live in
  [one module](../../centrex_tlf/lindblad/_solver_common.py).
- The offline lock check passed. Five clean Windows x64 wheels for CPython
  3.10 through 3.14 matched all 103 Python and typing files, contained one
  ABI-matched extension each and passed isolated dependency and
  [solver checks](check_wheel.py). The source archive matched those files
  and all 36 Rust sources. A fresh build from that archive passed the isolated
  CPython 3.11 solver smoke check. Local rehearsal artifacts are in `tmp/review5/dist`.
- Before publication, review the existing index separately. It includes
  generated release artifacts and omits untracked source modules. Rebuild
  from the intended clean commit and verify macOS. No 0.4.3 commit, tag or upload was made.
