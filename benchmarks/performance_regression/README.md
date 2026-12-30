# Local solver regression suite

[0.4.3 verification](validation_043.md) · [Prototype results and selection guidance](results.md) · [Release checks](release.md) · [Earlier independent RK and density benchmarks](../optimization_screen_042/combined.md)

Run from the repository root on an AVX2/FMA machine using the project environment. Keep other heavy jobs idle. This is a local regression tool. It doesn't install extensions, change default solver settings or alter your checkout.

## Running checks

```powershell
.venv/Scripts/python.exe benchmarks/performance_regression/run.py --cases r0 q1 --rows 9 --threads 4 --repeat 3 --output tmp/quick.json
.venv/Scripts/python.exe benchmarks/performance_regression/run.py --cases p2 q1 r2_transit --rows 32 --threads 1 4 8 --repeat 6 --output tmp/scaling.json
```

The first command includes partially filled groups. The second tests independent stepping and lane widths 2, 4 and 8. Use `--lanes 1` for a portable independent-only check. Omit `--cases` to run all 11 systems. Use `--solver tsit5` for the alternative integrator. The default DOPRI5 screen uses 32 rows, eight workers and six repetitions. For RC, start with 16 rows to limit runtime.

To compare another build, pass `--candidate PATH` pointing at a directory containing a separate `centrex_tlf` package with a compatible compiled extension. The repository build remains the reference. Each build runs in its own process. The tool checks the imported native path and records the extension hashes. Add `--max-regression 0.10` to fail if any candidate's median paired time exceeds the matching reference by more than 10%. This opt-in threshold makes sense for a controlled machine. Always inspect the measured spread before acting on a failure.

For the 0.4.3 grouped block path, use `--reduced-simd --candidate .`.
The default reference is the current checkout with ordinary grouped SIMD.
Use `--reference PATH` for a saved optimized package. The flag changes
only grouped candidate calls. Independent solves retain their usual policy.

For a second workload with varied populations add `--mixtures`. It puts 15% of each initial population into a seeded mixture over levels without decay. Use `--photons` on unsegmented optical drives such as P2, Q1 and retained-parity R2 for cumulative photon traces. Photon weights are the sum of squared jump amplitudes per source. This counts all modeled jumps and is intended for radiative models.

## Reading results

Each entry is keyed by `build/lanes/threads`. Build 0 is the selected reference, build 1 the candidate. Recorded times cover the solve and result conversion inside the worker. Preparation, IPC and accuracy checks are outside the timer. Each variant warms up first. Subsequent rounds reverse and rotate their order. The three speedup numbers compare matching configurations at the 25th, 50th and 75th percentiles. For ratios between lane widths use the raw times from the same rounds.

The runner checks the full complex density at 11 times, or the requested integral trace. It compares each candidate to the installed build at the same lane width and to independent stepping. The regression guards are absolute errors of 1e−10 against the matching configuration, 5e−6 against independent stepping and 1e−9 in trace difference for density output. Shared timesteps can legitimately differ from independent stepping. These thresholds flag changes for investigation and do not certify a particular scientific tolerance. A failed check returns a nonzero exit code. Results are written after each case.

The existing [method-selection harness](../run_method_selection.py) handles switching boundaries. The suite also uses [paired P2 and cleanup fixtures](../batch_performance_042/paired.py), [retained-parity notebook fixtures](../bench_q1_r2_rhs_kernel_full_scans.py) and [cross-system models](../cross_system_fixtures.py). Fixtures supply the first rows, followed by seeded convex mixtures when multiple states exist. A single-state fixture repeats the same state unless `--mixtures` is requested.

## Wheel smoke check

In a fresh environment containing the wheel and its dependencies, run `python -I benchmarks/performance_regression/check_wheel.py 0.4.3` with the intended version. This checks package and native import locations, metadata, physical population transfer, trace conservation, automatic versus full evolution, supported SIMD execution with a partial group and dense grid ordering. See the [release checklist](validation_043.md) for platform coverage.
