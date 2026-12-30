# Local 0.4.2 release rehearsal

This historical review predates the [0.4.3 implementation and checks](validation_043.md).

The five clean Windows x64 builds passed dependency checks and isolated installation tests. The checked-out version and the tag at HEAD are both **0.4.2** (f94ad833). The working tree has additional changes. These wheel files are local verification artifacts only. Use a new version for any subsequent release. No tag, version bump, upload or commit was made.

## Artifact checks

| CPython | Native ABI | Archive | Dependencies | Isolated solver smoke |
|---|---|---|---|---|
| 3.10.18 | cp310 | Pass | Pass | Pass |
| 3.11.13 | cp311 | Pass | Pass | Pass |
| 3.12.11 | cp312 | Pass | Pass | Pass |
| 3.13.12 | cp313 | Pass | Pass | Pass |
| 3.14.3 | cp314 | Pass | Pass | Pass |

The [manifest](windows_wheels.json) contains wheel hashes, extension names and environment details. A clean directory contained only the current Python sources, Rust sources, Cargo manifest and lockfile, project metadata, license and README. It excluded existing extension binaries, debug symbols, build output, test environments and benchmark prototypes. Maturin built each wheel in release mode with locked Cargo dependencies and an explicit interpreter. All archives passed ZIP checks. Each matched the 102 Python and typing files byte for byte and contained one correctly tagged extension.

Fresh virtual environments used the corresponding interpreter and binary dependencies. Each passed `uv pip check` and [check_wheel.py](check_wheel.py) under isolated Python. The checks cover import location, version, DOPRI5 and Tsit5, population transfer, trace preservation, block equivalence, grouped lanes with a partial group on AVX2/FMA, and a repeated-parameter dense grid. This is a Windows release rehearsal. Linux and macOS builds, installations from source distributions and a full test matrix remain release checks. The wheels were built in `tmp/review4/dist` and are intentionally outside version control.

## Review findings

1. **Resolve nanosecond save timing before release.** For a CPU batch from 0 to 100 ns with `saveat=[1e-9, 1e-7]`, `output_when="saveat"` and `save_start=False`, DOPRI5 and Tsit5 returned only 100 ns. The same dense grid of times retained both samples. Moving the first point to 20 ns retained both on all three solvers. The duplicate `_normalize_saveat` helpers in [solve.py](../../centrex_tlf/lindblad/solve.py) and [batch.py](../../centrex_tlf/lindblad/batch.py) use NumPy's default absolute tolerance when deciding whether to remove the start. [dense.py](../../centrex_tlf/lindblad/dense.py) uses equality. Specify a single start-time rule, cover 0, 1 and 20 ns and nonzero starts in tests, and consolidate the two Python helpers before changing this behavior. The CPU timing runs explicitly included t0, so the discrepancy did not affect those comparisons.
2. **Remove duplicated bookkeeping in a later code change.** The two Python modules also have identical `_solver_stats_dict` functions. Put both shared helpers in a dependency-neutral module after confirming the time semantics. The current review leaves the library untouched.
3. **Share the structural analysis if reduced SIMD is approved.** [reduced.rs](../../rust/src/lindblad/rhs/reduced.rs) already computes connected components, output positions, and exact support. Reuse an immutable map across compatible groups, check every lane and fall back for unsupported coherences. Keep the original per-lane RMS denominator, maximum-lane controller and population indices for quadrature. The isolated benchmark forces eligible inputs and does not implement production fallback.
4. **Keep the dense numerical safeguards.** The existing [_factor](../../centrex_tlf/lindblad/dense.py) already removes unsupported coordinates and handles sinks. A real-workspace alternative should preserve conjugate-pair validation, conditioning checks, residual probes and full-output reconstruction.
5. **Review the release index explicitly.** At inspection, 71 previously staged paths included 23 under `.release-dist` and `.release-smoke`. The working tree also contains untracked Rust modules, including `ode/rk.rs`, `lindblad/rhs/reduced.rs`, `lindblad/rhs/lanes.rs` and `lindblad/ode_batch/lanes.rs`. A commit of the existing index alone would not reproduce the tested build. Review unrelated work separately, include the intended modules and tests, and keep generated artifacts out of the source commit. No staging changes were made.

## Before publication

- Resolve the save-time discrepancy and rerun the regression checks from a fresh checkout of the intended commit.
- Confirm the next version and changelog, then build again from that exact source. Never redistribute the rehearsal files as the existing release.
- Run the repository's [test matrix](../../.github/workflows/test.yml) and verify wheel coverage in the [release workflow](../../.github/workflows/release.yml). Publishing is separate from these checks.
