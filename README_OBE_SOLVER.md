# OBE and Effective Lindblad Solver Map

This document is the practical map for the current density-matrix solver stack.
It covers the full OBE/Lindblad path in `centrex_tlf.lindblad`, the Rust-side
batch and scan APIs, and the lower-dimensional effective-Hamiltonian Lindblad
path in `centrex_tlf.effective_hamiltonian`.

## Hamiltonian Construction Bounds

Default X-state diagonalization includes two additional rotational levels on
each side of the selected ground-state J range: `max(0, min(J) - 2)` through
`max(J) + 2`. These extra construction states contribute mixing without adding
levels to the retained OBE system. Explicit `Jmin_X` and `Jmax_X` independently
override the corresponding bounds. B-state construction remains `J=1` through
`max(J') + 2` by default.

Rebuild cached Hamiltonians, OBE systems and prepared problems made with the
previous unpadded X defaults. Increasing only `Jmax_X` does not restore missing
lower-J mixing. Check convergence again at large electric fields.

Explicit construction bounds must contain every requested parent J and respect
the physical lower limit (X: zero; B: one). Invalid bounds raise `ValueError`.
Excited-state matching uses one-to-one assignment, including the Omega-to-parity
path. This prevents duplicate eigenstates but does not replace adiabatic tracking
when bare labels become unreliable at strong or reoriented fields.

Microwave-only systems are supported: both driven X manifolds are retained, the
B block is empty, and `C_array` has shape `(0, n, n)` when no decay is present.
Additional optical decay channels keep their state indices aligned through
compaction and level insertion. `normalize_pol` applies to both explicit and
automatic main-pair selection.

Both OBE builders and their setup wrappers apply `H_func_X`, `H_func_B`, and
`transform`. Custom B physics is used during ground-level discovery as well as
final construction. Callbacks receive `(E, B)` and return full construction
matrices in rad/s: X in the uncoupled basis, B in the Omega basis for the OBE
builders. The lower-level `generate_reduced_hamiltonian_transitions` also supports
custom parity-basis B matrices with `use_omega_basis=False`.

Precomputed matrices and transforms should use matching explicit J bounds and
the package's generated basis ordering. Matrix dimensions, finite entries,
Hermiticity (allowing floating-point roundoff), and the square/unitary X transform
are validated; basis ordering cannot be inferred from a bare callback.
Rebuild systems that previously supplied customization to the transition builder:
those arguments were formerly ignored.

## Recommended Paths

Use the full OBE Rust path when you need the complete Hilbert-space model:

```python
import numpy as np

from centrex_tlf.lindblad import prepare_lindblad_problem, solve_lindblad

saveat = np.linspace(0.0, 10e-6, 201)
prepared = prepare_lindblad_problem(
    obe_system,
    parameters,
    backend="rust",
    hamiltonian_representation="decomposed",
)

result = solve_lindblad(
    prepared,
    rho0,
    (0.0, 10e-6),
    solver="dopri5",
    execution_mode="structured_sparse_dense_diag_soa_single_unpack",
    saveat=saveat,
    output="populations",
    output_when="saveat",
    abstol=1e-9,
    reltol=1e-7,
    dt=1e-10,
)
```

Use Rust-side scans when many independent trajectories share one prepared OBE
system. For final-value scans, keep output compact:

```python
import numpy as np

from centrex_tlf.lindblad import grid_scan

# `delta0` and `omega0` are Parameter objects registered on the same
# LindbladParameters used to prepare `prepared`.
# `target_indices` are the density-matrix diagonal indices to collect.
target_entries = [(idx, idx) for idx in target_indices]

scan_result = grid_scan(
    prepared,
    rho0,
    (0.0, 200e-6),
    scan={delta0: detuning_axis, omega0: rabi_axis},
    solver="dopri5",
    execution_mode="structured_sparse_dense_diag_soa_single_unpack",
    output="selected",
    output_indices=target_entries,
    output_when="final",
    dense_output=False,
    parallel=True,
)

grid_shape = scan_result.metadata["grid_shape"]
target_population = scan_result.values.reshape(*grid_shape, len(target_indices)).real.sum(axis=-1)
```

Use the effective-Hamiltonian Rust path only after constructing an effective
model. It is a reduced model path, not a drop-in replacement for a full OBE
solve.

## Solver Selection

| Path | Use for | Main entrypoints | Notes |
| --- | --- | --- | --- |
| Full OBE Rust solvers | Non-stiff full OBE trajectories and scans | `prepare_lindblad_problem`, `solve_lindblad`, `grid_scan` | Recommended default. CPU ODE solves use D+S+U with `cpu_kernel="auto"`; CUDA ODE solves use `execution_mode="expanded_sparse"`. |
| Full OBE SciPy stiff fallback | Stiff or difficult problems where native Rust solvers struggle | `solve_lindblad(..., solver="scipy_bdf")`, `solve_lindblad(..., solver="scipy_radau")` | Uses Rust RHS/Jacobian probing where available, but usually has more Python/SciPy overhead. |
| Python/reference OBE | Correctness checks and debugging | `solve_lindblad(..., backend="python", solver="python_rk45")` | Not intended for production scan throughput. |
| Effective-Hamiltonian Lindblad | Lower-dimensional effective models | `prepare_effective_lindblad_rust_plan`, `solve_effective_lindblad`, effective scans | Requires an effective model prepared separately. Output/API details differ from full OBE. |

Current full OBE solver choices:

| Solver | Status | Typical role |
| --- | --- | --- |
| `dopri5` | Recommended Rust solver | Custom Rust Dormand-Prince 5(4). Usually the first solver to try. |
| `dop853` | Faster Rust alternative for fast coherences | Custom Rust Dormand-Prince 8(5,3). Usually 1.3 to 1.9x faster than `dopri5` and more accurate; not for frequent switching. See [DOP853 solver](#dop853-solver). |
| `tsit5` | Recommended Rust alternative | Custom Rust Tsitouras 5(4). Useful for comparison and sometimes competitive for final-only outputs. |
| `scipy_rk45` | SciPy RK45 path | SciPy RK45 using Rust matrix RHS callback. |
| `scipy_bdf` | Stiff fallback | SciPy BDF using Rust packed RHS and optional exact sparse Jacobian path. |
| `scipy_radau` | Stiff fallback | SciPy Radau using Rust packed RHS and optional exact sparse Jacobian path. |
| `python_rk45` | Python/reference path | Python/reference RK45 implementation for correctness checks and debugging. |
| `fixed_tsit5` | Optional batched CUDA solver | Prescribed fifth-order Tsitouras steps; explicit `dt`, no adaptive error control. |
| `fixed_ck54` | Optional batched CUDA solver | Five-stage fourth-order low-storage Carpenter-Kennedy; explicit `dt`. |
| `dense_eig` | Static-generator spectral propagation, up to about 38 levels | CPU decomposition shared by all initial states and sample times; optional CUDA observable and full-density evaluation. |
| `dyson` | Time-dependent drives with several initial states per point, up to about 30 levels | Tabulated Dyson-series steps shared by all initial states of a parameter point; error estimate from two step lengths. |

Native Rust stiff/BDF solving is not implemented. Use `scipy_bdf` or
`scipy_radau` when a stiff fallback is needed.

## Sparse-Hermitian forward kernels

The sparse-Hermitian/dense-density kernels are available explicitly through
`execution_mode`. They evolve the full density matrix, including coherences;
they are arithmetic optimizations rather than physical approximations or
different ODE algorithms. CPU Rust ODE solves default to D+S+U; the other
combinations remain selectable for comparison. CUDA ODE solves continue to use
`expanded_sparse`.

| Execution mode | Optimization |
| --- | --- |
| `structured_sparse_dense` | Sparse Hermitian Hamiltonian acting on a dense working density matrix |
| `structured_sparse_dense_diag` | Direct diagonal-Hamiltonian contribution (D) |
| `structured_sparse_dense_soa` | Separate real/imaginary accumulation (S) |
| `structured_sparse_dense_single_unpack` | Unpack once per RHS evaluation (U) |
| `structured_sparse_dense_diag_soa` | D+S |
| `structured_sparse_dense_diag_single_unpack` | D+U |
| `structured_sparse_dense_soa_single_unpack` | S+U |
| `structured_sparse_dense_diag_soa_single_unpack` | D+S+U |

The full D+S+U combination is the default for CPU Rust ODE solves. Select it explicitly when you want the mode stated in code:

```python
result = solve_lindblad(
    prepared, rho0, t_span,
    solver="tsit5",
    execution_mode="structured_sparse_dense_diag_soa_single_unpack",
    output="full", output_when="final",
    reltol=1e-7, abstol=1e-9,
)
```

These names also apply to Rust batch/grid solves. Existing names beginning
`experimental_structured_sparse_dense` remain aliases to the same implementations.
The sparse-dense kernels accept both entrywise and decomposed prepared
Hamiltonians; decomposed preparation remains useful for scans. They retain the
current prepared solver's restriction to single-entry collapse operators;
general coherent collapse operators are not supported by this preparation path.
Validate tolerances for the requested
observables; the example values are not universal accuracy guarantees.

For compact static R2/R3, uncompacted RC, and the tested R2/R3 EOM controls,
D+S+U performed well. The additional general-system/default-promotion tests are
described in [the testing plan](benchmarks/LINDBLAD_KERNEL_PROMOTION_TEST_PLAN.md).
Selecting fewer final observables reduces output work; forward integration
still evolves the full density. Saving full density at many times can have
different memory and output costs from final-only solves.

## Opt-in adjoint observable responses

`prepare_lindblad_adjoint_response` computes a linear observable's response to
every initial state by integrating its adjoint backward in time. It uses a
native Rust sparse-Hamiltonian RHS and the native Dopri5/Tsit5 integrators.
Smooth time dependence is supported. Supply all known switching edges through
`discontinuities`, expressed in absolute physical time; the solver reverses the
segment schedule and preserves the drive's absolute-time phase.

```python
from centrex_tlf.lindblad import (
    population_observable,
    prepare_lindblad_adjoint_response,
)

n = prepared.layout.n
response = prepare_lindblad_adjoint_response(
    prepared, t_span,
    terminal_observables={
        "selected_group": population_observable(n, selected_indices),
    },
    integral_weights=[(i, float(GAMMA)) for i in excited_indices],
    integral_name="photons",
    solver="tsit5", reltol=1e-8, abstol=1e-10,
    # discontinuities=switch_edges_inside_t_span,
    # parameter_values={"detuning": detuning, "rabi": rabi},
)

photons_for_every_basis_state = response.basis_responses("photons")
photons_for_mixture = response.evaluate(rho0, objective="photons")
both_observables_for_initial_batch = response.evaluate(rho0_batch)
```

Terminal observables are named Hermitian matrices. `population_observable`
builds a projector for one population or a sum of selected populations; provide
separate named projectors to obtain each population independently. The photon
running integral is a separate objective, not implicitly added to a terminal
population. Each independent objective requires its own adjoint solve.

Response matrices contract with coherent initial density matrices as well as
population mixtures. Their diagonal entries alone suffice for basis-diagonal
mixtures. They are **observable-response matrices, not final density matrices**;
use forward or eligible static dense propagation when final coherences or the
full final density are required.

Responses are specific to the prepared model, parameter values, objectives,
time span, absolute entry phase and discontinuity schedule. Changing these
requires new responses. `parallel=True, threads=...` parallelizes independent
objectives within one preparation; it does not evolve initial states separately.
The native solve releases the Python GIL.

For detuning/power scans, `prepare_lindblad_adjoint_response_batch` returns an
ordered response object per parameter point and parallelizes those points:

```python
from centrex_tlf.lindblad import prepare_lindblad_adjoint_response_batch

responses = prepare_lindblad_adjoint_response_batch(
    prepared, t_span,
    parameter_values_batch=[{"detuning": float(d)} for d in detunings],
    integral_weights=[(i, float(GAMMA)) for i in excited_indices],
    integral_name="photons",
    parallel=True, threads=8,
    # discontinuities=switch_edges_inside_t_span,
)
photons_by_point_and_initial = np.stack(
    [response.basis_responses("photons") for response in responses]
)
```

Each worker solves objectives serially within its parameter point, avoiding
nested objective/parameter worker pools. `parameter_values` mappings override
base parameters only; compound expressions are reevaluated at the current
absolute physical time.

The current adjoint supports the prepared solver's structured, single-entry
collapse operators. General coherent collapse operators are rejected. Running
weights are constant weighted populations; terminal events, nonlinear/state-
dependent objectives, sampled density output and automatic discovery of
discontinuities are not supported. The benchmark prototype's speedups do not
establish the new native implementation's performance on every workload.
Existing forward defaults and output routing remain unchanged.

## Benchmark system

The timings for `dop853`, `dyson`, `dense_eig` and the CUDA solvers in this guide were measured on one
desktop PC: AMD Ryzen 7 9800X3D (8 cores, 16 threads, 96 MB L3 cache), 64 GB DDR5-6000, NVIDIA GeForce
RTX 5070 Ti (16 GB), Windows 11 Pro. The `dop853` and `dyson` sections used Python 3.11, NumPy 2.3,
SciPy 1.16 and CuPy 14.2 (CUDA 13). Times and break-even points can differ on other hardware. The
[README](README.md#benchmarks) has a summary.

## DOP853 solver

`solver="dop853"` is a drop-in alternative to `dopri5` on the CPU:

```python
result = lindblad.grid_scan(
    prepared, rho0, t_span, scan={"detuning": detunings},
    solver="dop853", reltol=1e-6, abstol=1e-8, dt=2e-9, simd_lanes="auto",
)
```

The steps of an explicit solver are limited by stability: the detunings and level splittings make
coherences oscillate fast, whatever the tolerance. A `dop853` step costs 12 right-hand-side
evaluations instead of 6, but the stable step is about 3 to 4 times longer. That saves a quarter to
a third of the evaluations in the scans below. Its higher order also makes it more accurate at the same tolerance, and
tighter tolerances cost little.

It supports everything `dopri5` does (all outputs, save times, terminal events, `density_reduction`,
`simd_lanes`) except adjoint responses. The effective-Hamiltonian solvers accept it too. Each interval between steps that contains save times costs
three extra evaluations.

Measured on the [benchmark system](#benchmark-system).

Time-dependent drives, `reltol=1e-6, abstol=1e-8`, one initial state per point, 16 threads. Speed is
relative to `dopri5` with `simd_lanes=1`. The first five systems have smooth
Gaussian passes. State cleanup 1 has beam passes with X/Z switching, rotational cooling phase
modulation and polarization switching. Errors are the
largest in any density-matrix entry at 21 times, in groups of four.

| System | Levels | `dopri5`, `"auto"` | `dop853`, `"auto"` | Error, `dopri5` | Error, `dop853` |
|---|---|---|---|---|---|
| R(0) F1'=3/2 F'=2 | 10 | 2.5x | 3.3x | 3.9e-7 | 1.2e-7 |
| Q(1) F1'=1/2 F'=0 | 17 | 2.0x | 3.1x | 8.4e-7 | 7.3e-7 |
| P(2) F1'=3/2 F'=1 | 29 | 1.6x | 2.8x | 6.2e-6 | 5.7e-7 |
| R(2) F1'=7/2 F'=3 | 38 | 1.8x | 2.6x | 3.5e-6 | 1.4e-6 |
| R(3) F1'=7/2 F'=4 | 49 | not grouped | 1.5x, not grouped | 1.3e-5 | 2.4e-6 |
| State cleanup 1 | 26 | not grouped | 1.0x, not grouped | 1.1e-5 | 1.7e-6 |
| Rotational cooling | 70 | not grouped | 0.9x, not grouped | 2.9e-5 | 4.7e-6 |

Static drives, seconds for the whole scan, both with `simd_lanes="auto"`:

| System | Points | `dopri5`, 20 µs | `dop853`, 20 µs | `dopri5`, 100 µs | `dop853`, 100 µs |
|---|---|---|---|---|---|
| P(2), 29 levels | 128 | 0.71 | 0.36 | 3.4 | 1.8 |
| R(2), 38 levels | 64 | 0.44 | 0.25 | 2.0 | 1.3 |
| R(3), 49 levels | 32 | 1.5 | 0.95 | 8.2 | 4.8 |
| Rotational cooling, frozen drive, 70 levels | 8 | 1.8 | 1.3 | 9.9 | 5.8 |

- **When to keep `dopri5`.** Rotational cooling and other drives with frequent switching. There, and
  for state cleanup 1, accuracy limits part of the steps and the longer stable step does not help.
- **Long interactions.** `maxiters=100_000` lasts about three times as long as with `dopri5`: roughly
  0.7 to 1.1 ms in the static cases above instead of 0.2 to 0.4 ms. Raise `maxiters` beyond that.
- **Short pulses and gates** can be stepped over, as with any adaptive solver, and the longer steps
  make that more likely. Split the integration at the pulse.
- **Brief threshold crossings** can be missed too. Terminal events are checked at the ends of steps,
  so a population that crosses the threshold and returns within one step does not stop the solve, or
  stops it at a later crossing. `dop853` takes longer steps than `dopri5` and misses more: for
  undamped resonant Rabi oscillations down to zero with the threshold at 0.05, 21 of 60 events at
  `reltol=1e-4` and 1 of 60 at `1e-6`, against none with `dopri5`. Use `dopri5` or a tighter
  tolerance when the population oscillates near the threshold.
- **The tolerance applies to each step**, as with `dopri5`, and errors add up. In 400 random
  three-level cases over 40 lifetimes the largest density error was about 30 times `reltol`, against
  90 times for `dopri5`.

## Dyson-series solver for time-dependent drives

`solver="dyson"` runs on the CPU and handles smooth beam profiles, polarization switching,
alternating Doppler shifts and phase modulation. The explicit ODE solvers need ~2 ns steps to
follow detunings and level splittings. This solver integrates those phases exactly, so its step is
limited by the Rabi rate, the decay rate and the drive's own variation.

```python
result = lindblad.grid_scan(
    prepared, None, t_span, scan={"detuning": detunings},
    rho0_batch=initial_states,        # solved together at every grid point
    solver="dyson", reltol=1e-5,
)
result.metadata["dyson_error_estimate"], result.metadata["dyson_step"]
```

- **Accuracy.** The step is shortened by about 0.6 until no density-matrix entry changes by more
  than `abstol + reltol`. This is an estimate, not a bound. On 1020 cleanup
  trajectories no error exceeded the tolerance. It is least reliable when level splittings exceed
  about 10 times the decay rate: in 900 random two-level cases of that kind, 33 errors were more
  than 3x the tolerance, the largest 14x. Use a 10x smaller tolerance there, or compare with an ODE
  solver. Integrals are compared relative to their size when above 1. `dt` is ignored.
  `dyson_step=40e-9` fixes the step and saves the trial solutions, but gives no error estimate:
  check it against a shorter step that is not a simple fraction of it. A fixed step that is too
  long fails with `dyson step too long` only when the drive is strong enough. Otherwise the result
  looks normal: near resonance, a step of one lifetime (100 ns) gave density errors of 2e-5 to 1e-3
  for three-level systems with Rabi rates of 0.6 to 4 decay rates. `metadata["dyson_error_estimate"]`
  is then NaN, and `metadata["dyson_step"]` is the requested step, also where switches make all steps
  shorter.
- **The trace is not a check.** Each step is corrected to conserve it, so it stays 1 even when
  the populations are wrong.
- **Narrow pulses.** A pulse much shorter than `t_span` can fall between all the times at which the
  drive is sampled, and is then missed without a warning. `dopri5` has the same problem, and can
  also step over a short gate. Put a saved time at the pulse, or use a fixed step shorter than it.
- **Save times.** As with `dense_eig`, `saveat` is used as given: the start time is not added, and a
  single number gives a grid that includes the end.
- **Resonances.** Decayed population returns to the lower levels at the ends of each step, which
  weakly drives transitions detuned by a multiple of 1/step. Automatic steps avoid these lengths. A
  fixed step does not, and two fixed steps with a ratio of 2 can then agree on the same wrong value
  (1.7e-5 at both 79.2 and 39.6 ns in one cleanup case).
- **When to use it.** Up to about 30 levels with several initial states per parameter point. With
  12 states it was 3.6x faster than `dopri5` on P(2) and 2.3x on R(2), but only 1.2x on R(3) (49
  levels) and at most 1.3x on R(0) and Q(1). With one state per point it was no faster than
  `dopri5` with `simd_lanes="auto"` on any of them; use `dop853` there.
  Batch rows with identical parameters are grouped automatically. For static drives use
  `dense_eig`, or `dop853` from 49 levels. For strong phase-modulated drives in large systems use
  `dopri5`.
- **Limits.** Switching conditions must be linear in time. Terminal events and sampled quadrature
  are not supported. A saved time that does not fall on a step costs one extra step computed from
  scratch, about 1-2 ms at 26 levels, unless the save times are regular and the drive has no
  switches. Each thread can use about 1 GB or more for the tables of large systems with many
  independent drives; lower `threads` if memory is short.

State cleanup 1 (26 levels, 327 us, 17 passes, X/Z switching), 1020 trajectories, 16 CPU threads
against an RTX 5070 Ti. Errors are the largest in any density-matrix entry, against `dopri5` at 1e-9
on 32 trajectories; for the default and `reltol=1e-5` rows, against a fixed 7.7 ns step on all 1020.

| Method | 85 points x 12 states (s) | Error |
|---|---|---|
| `dyson`, `dyson_step=40e-9` | 9.6 | 9.5e-6 |
| `dyson`, default tolerances | 18.6 | 7.8e-6 |
| `dyson`, `reltol=1e-5` | 19.6 | 2.5e-6 |
| `dyson`, `reltol=1e-6` | 43.9 | 2.1e-7 |
| `fixed_tsit5`, CUDA, single-precision couplings | 36.2 | 1.1e-5 |
| `fixed_tsit5`, CUDA, double precision | 61.7 | 1.1e-5 |

With 1020 different points and one state each, `dyson` took 24.5 s at a fixed 40 ns and 55.7 s at
`reltol=1e-5`; `dopri5` at 1e-6 took 40.9 s for 170 of them. Rotational cooling (70 levels,
phase-modulated laser, 20 us, 4 states, one thread) is slower: 13.8 s against 4.8 s for `dopri5`.

## Dense Solver for Constant Fields and Drives

`solver="dense_eig"` uses the Rust prepared model's analytic packed Liouvillian,
then factors it on the CPU with SciPy's LAPACK. It performs **one decomposition per unique
parameter row**, solves all that row's initial states together, and evaluates
exponential factors at every requested time. The default remains `dopri5`.

The solver structurally rejects explicit Hamiltonian time dependence and time
dependence through compound parameters, including indirect dependencies. It
also rejects terminal events and sampled-quadrature integrals. Use an ODE solver
for envelopes, modulation, switching, or events. Collapse matrices in the
prepared model are constant. A singular or poorly conditioned eigenbasis raises
an error recommending an ODE solver; defective generators cannot be propagated
by this eigenbasis method.

Prepare with `backend="rust"` and `hamiltonian_representation="decomposed"`. All
existing static output modes are supported, including full packed density,
complex selected entries, weighted rates, and analytic cumulative integrals.
`abstol`, `reltol`, `dt`, and `maxiters` are ODE settings and do not control dense
solver accuracy. Factorization residual and conditioning diagnostics are
available with `collect_stats=True`.

For a grid with several independently prepared populations:

```python
from centrex_tlf.lindblad import grid_scan

# initial_states has shape (n_initial, n_states, n_states).
result = grid_scan(
    prepared,
    None,
    (0.0, 350e-6),
    rho0_batch=initial_states,
    scan={"detuning": detunings_rad_s, "rabi": rabi_values},
    solver="dense_eig",
    output="photon_integral",
    integral_weights=[(i, decay_rate) for i in excited_indices],
    output_when="saveat",
    saveat=saveat,
    parallel=True,
    threads=8,
    collect_stats=True,
)
photons = result.values[..., 0].reshape(
    len(detunings_rad_s), len(rabi_values), len(initial_states), len(saveat)
)
```

Grid ordering is parameter-point first (the existing Cartesian axis order), then
initial state. `metadata["grid_shape"]` describes the parameter axes;
`metadata["initial_condition_count"]` supplies the extra initial-state dimension.
The explicit `rho0_batch` grid option is available with `dense_eig`; pass
`rho0=None` with it. Single-state grids preserve existing result shapes.
`solve_lindblad_batch` and `initial_condition_scan` accept the existing matrix or
packed batches. Batch trajectories with identical parameter rows share a
factorization; result rows retain their input ordering.

CPU scans run in Rust, on native threads across distinct parameter rows with one BLAS
thread each. Rust calls the LAPACK and BLAS that SciPy ships, through the addresses
published by `scipy.linalg.cython_lapack` and `cython_blas`. `threads` sets the thread
count, capped by the number of unique rows; the default is `RAYON_NUM_THREADS` if set,
otherwise the logical CPU count. There is no process start-up and no main guard is needed.
A point that fails a conditioning or residual check is solved again by the Python
implementation, which raises the specific error. Eigenbasis storage scales as the square of
the packed generator dimension, and full trajectories may require much more memory than
photons. With `collect_stats=True`, `factorizations` records parameter binding and generator
extraction, decomposition/reduction, and projection times per point, and `backend` is
`"rust"` or `"python"`.

Measured on the [benchmark system](#benchmark-system), against the previous process-based version and `dopri5`:

| Scan | `dense_eig` before | `dense_eig` now | `dopri5` |
|---|---|---|---|
| 11 levels, 40,401 points, 20 µs | 20.7 s | 0.4 s | 1.4 s |
| 17 levels, 5,000 points, 109 µs | 2.3 s | 0.4 s | 10 s |
| 29 levels, 380 points, 109 µs | 2.7 s | 1.1 s | 19 s |
| 38 levels, 200 points, 20 µs | 6.3 s | 3.0 s | 2.2 s |
| 38 levels, 200 points, 109 µs | 6.3 s | 2.7 s | 11 s |
| 49 levels, 32 points, 20 µs | not run | 21 s | 1.5 s |
| 49 levels, 32 points, 100 µs | not run | 21 s | 8.1 s |
| 70 levels, 8 points, 20 µs | not run | 59 s | 1.9 s |
| 70 levels, 8 points, 100 µs | not run | 59 s | 9.6 s |

**From 49 levels, use `dop853` or `dopri5` unless the interaction lasts hundreds of µs.** The cost of
`dense_eig` does not depend on the interaction time but rises steeply with the number of
coordinates in the eigenvalue problem: 296 at 29 levels, 580 at 38, 2116 at 49 and 4356 at 70
(`active_dimension` in `factorizations`, with `collect_stats=True`). With one initial state per
point, both solvers take equal time at an estimated 5 µs for 29 levels, 25 µs for 38, 270 to
470 µs for 49 and 600 µs for 70. Several initial states per point favour
`dense_eig`, which solves each point once. The 49-level system is R(3) F1'=7/2 F'=4, the 70-level
one rotational cooling with a frozen drive. The break-even times are against `dopri5`; `dop853` needs
about 0.6x its time, which makes them about 1.7x longer. See [DOP853 solver](#dop853-solver).

The 17- to 38-level "before" times include sending several points per task, which was never
released on its own.

The process-based Python path is still used for `evolution_device="cuda"`, with a
`dense_session`, and when the extension or SciPy lacks the required routines. It uses one
process per physical core by default, needs an `if __name__ == "__main__":` guard on Windows,
and solves points with the same sparsity pattern and at most 96 active coordinates as stacked
matrices (`stacked_points` in `factorizations`). With `collect_stats=True, profile_startup=True`
it reports `worker_startup_seconds` and `steady_state_seconds` separately; otherwise those
fields are `None`. In Rust scans start-up is zero.

### Reusing Process Workers Across Calls

`DenseLindbladSession` keeps process workers and their native evaluators alive for
repeated CUDA-projected scans of one prepared model. For CPU scans it is slower than the
default Rust threads, which have no start-up cost, so leave it out.

```python
from centrex_tlf.lindblad import DenseLindbladSession, grid_scan

def run_repeated_scans(prepared, rho0, detunings, rabi_values, t_end):
    results = []
    with DenseLindbladSession(prepared, threads=8) as session:
        for rabi in rabi_values:
            results.append(grid_scan(
                prepared, rho0, (0.0, t_end),
                scan={"detuning": detunings, "rabi": [rabi]},
                solver="dense_eig", dense_session=session,
                output="populations", output_when="final",
            ))
    return results

# Invoke from an if __name__ == "__main__": guard on Windows.
```

The context manager initializes all workers once and joins them on exit, including
when a scan raises. Explicit `close()` is also supported and is idempotent. A
session used without a context starts lazily on its first solve and must be closed.
The worker count defaults to physical cores and stays fixed even for small calls.
`parallel=True` is required for batch/grid APIs; omit their `threads` option or
match the session's worker count. Single `solve_lindblad` calls also accept a
session and submit their one parameter point to its pool.

Runtime overrides, initial states, output modes, sampling times and CPU/CUDA
projection may vary between calls. The prepared object and `execution_mode` must
match the session. Mutating its model payload/default parameters is rejected;
create a new session after rebuilding the model (including polarization changes).
Each call computes new decompositions; the session does not cache responses or
eigenbases. One session accepts one call at a time; overlapping calls are rejected.
Worker crashes invalidate the session. Ordinary worker exceptions propagate,
cancel queued work, and leave the session usable; already-running tasks may finish.

With `collect_stats=True`, `pool_reused` identifies an already initialized pool,
`worker_startup_seconds` measures setup inside that call (zero after context
entry), and `steady_state_seconds` includes communication and collation.
`session_startup_seconds` records the one-time setup also available as
`session.startup_seconds`. Startup outside a call is excluded from its
`total_seconds`. Session readiness is synchronized regardless of `profile_startup`;
the ordinary fresh-pool API keeps its existing scheduling defaults.

### Reusing a Factorization and Reconstructing Density Matrices

```python
from centrex_tlf.lindblad import prepare_dense_lindblad_propagator

propagator = prepare_dense_lindblad_propagator(
    prepared,
    initial_states,
    parameter_values={"rabi": rabi_value, "detuning": detuning_value},
)
counts = propagator.evaluate(
    initial_states, saveat,
    output="photon_integral",
    integral_weights=[(i, decay_rate) for i in excited_indices],
)
rho = propagator.density_matrices(initial_states, [0.0, 100e-6, 350e-6])
```

`evaluate` returns `(n_initial, n_times, output_width)`; density reconstruction
returns `(n_initial, n_times, n_states, n_states)`. Times are absolute and the
initial states apply at `t0` (default zero). Integrals start at `t0` and are
independent of the sample grid. Additional initial states and sample times reuse
the factorization. The propagator is a snapshot: changing prepared parameters
does not change it, and new power/detuning/field combinations require a new one.

CPU full reconstruction solves the initial modal coefficients once per call,
reuses them for active evolution and analytic sink feed across time chunks, and
converts packed output to complex density matrices with bounded vectorized
batches. These optimizations are automatic; they change neither the generator
nor the density coordinates or accuracy settings. They accelerate reconstruction,
not eigendecomposition. Ordinary `LindbladResult.density_matrices()` calls use
the same vectorized conversion. See
[`benchmarks/dense_construction_reconstruction_results/REPORT.md`](benchmarks/dense_construction_reconstruction_results/REPORT.md)
for timing scope and validation.

Reduction uses exact graph reachability from the union of the initial states,
not a numerical coupling cutoff. Zero-feedback sink populations are reconstructed
analytically, including their initial population. Other unreachable packed
variables remain zero. A reduced propagator rejects later initial states with
support outside its retained subspace; prepare with all desired initial states,
or set `reduce=False` for arbitrary later initial coherences. Reconstruction
preserves the retained OBE model, including compact spectator states; it does
not undo state compaction.

### Optional CPU Decomposition with GPU Evaluation

Set `evolution_device="cuda"` and optionally `gpu_batch_size=8` on the dense solve
or scan. Decomposition and initial-state linear solves still run on CPU workers;
one GPU consumer receives projected coefficients and evaluates ready batches.
Time evaluation is chunked and task submission is bounded. Full packed density
reconstruction, rates, integrals, populations, and selected entries can use CUDA.
`DenseLindbladPropagator.evaluate` and `density_matrices` accept the device
option. Repeated full-density evaluations retain the eigenbasis on the GPU;
call `propagator.clear_cuda_cache()` to release those resident factors.
Initial states and sample times share one factorization and the reconstruction
uses bounded chunks of their Cartesian product. This is forward-only evaluation,
without autograd.

PyTorch is imported only when CUDA is requested. Install the optional
`centrex-tlf[gpu]` extra with a CUDA-enabled PyTorch build appropriate for the
machine. Missing PyTorch or unavailable CUDA raises a clear error before worker
launch; CPU-only use does not require PyTorch.

**On an RTX 5070 Ti, keep the default CPU path for scans.** With CUDA the eigenvalue problem
still runs on the CPU, in the slower process-based path. Whole-call times with `parallel=True` on
a Ryzen 7 9800X3D, including the start of the CUDA worker processes:

| System | Output | Detunings x initial states x save times | CPU | CUDA |
|---|---|---|---|---|
| P(2), 29 levels | photons | 380 x 1 x 801 | 0.9-1.1 s | 2.9-6.5 s |
| P(2), 29 levels | photons | 380 x 20 x 801 | 1.6 s | 2.8-6.7 s |
| P(2), 29 levels | photons | 40 x 1000 x 201 | 1.2-1.3 s | 2.2-2.5 s |
| P(2), 29 levels | full density | 100 x 1 x 201 | 0.2-0.3 s | 2.0-2.3 s |
| P(2), 29 levels | full density | 40 x 50 x 101 | 0.3-0.4 s | 6.8-7.2 s |
| R(3) F1'=7/2 F'=4, 50 levels | full density | 16 x 10 x 101 | 0.9-1.0 s | 3.0-3.2 s |

CUDA is faster for evaluating one solved point repeatedly: `density_matrices` of a
`DenseLindbladPropagator` took 0.17 s against 0.58 s for 200 initial states and 201 times on
P(2), and 0.20 s against 0.75 s for 80 initial states on R(3). The first CUDA call in a process
adds about 1 to 5 s. Results agree to 2e-15.

Other GPUs are untested. One with faster double precision should mainly help repeated evaluation,
because in scans the eigenvalue problem stays on the CPU. The 15% gain in
`benchmarks/r2_f4_gpu_concurrency_results/REPORT.md` predates the native CPU path.

### Optional Batched CUDA ODE Integration

The single, batch, and scan APIs also support time-dependent CUDA ODEs:
`evolution_device="cuda", solver="fixed_tsit5"` or `"fixed_ck54"`.
Install `centrex-tlf[cuda]` for CUDA 12 or `centrex-tlf[cuda13]` for CUDA 13.
Both take a fixed `dt`, and **too long a step gives nonsense without an error**: `fixed_tsit5` at
2 ns reached 1e49 on P(2) and R(3). Check that populations sum to 1 and compare with a shorter step
for every new system and detuning range.

For smooth drives prefer `fixed_ck54`, which is stable at longer steps. 1020 trajectories (516 for
R(3)) on an RTX 5070 Ti, five Gaussian passes, longest stable step tested:

| System | `fixed_tsit5`, double | `fixed_ck54`, double | `fixed_ck54`, `coupling_precision="single"` |
|---|---|---|---|
| P(2), 29 levels, 40 µs | 5.5 s (1.75 ns) | 2.3 s (3.5 ns) | 1.9 s (3 ns) |
| R(2), 38 levels, 40 µs | 5.6 s (3 ns) | 2.5 s (6 ns) | 1.8 s (5 ns) |
| R(3) F1'=7/2 F'=4, 49 levels, 10 µs | 7.3 s (1.75 ns) | 2.5 s (3.5 ns) | 1.3 s (3 ns) |

At 3 ns its largest density-matrix error, also at the peak of a pass, was 1.7e-8 in double and 3.0e-8
in single precision. Rotational cooling gains 1.35x at 2 ns in double precision. State cleanup 1
gains nothing at equal error.

CuPy and a compatible NVIDIA driver are required; the existing static dense
CUDA path uses the separate PyTorch `gpu` extra. CPU-only imports require neither.
CuPy also needs matching CUDA runtime libraries, NVRTC and toolkit headers for
compiling the custom kernels. If these are not installed system-wide, install
CuPy's toolkit extra, for example `pip install "cupy-cuda13x[ctk]>=14"` for CUDA 13.
On Windows, when both are installed, the solver loads PyTorch before CuPy to
resolve bundled CUDA DLLs consistently. If importing these packages yourself,
use that same order before initializing CUDA.

```python
from centrex_tlf import lindblad

# prepared uses backend="rust", hamiltonian_representation="decomposed".
# Initial states are independent density matrices, not coherent superpositions.
# Prepack once for reuse across subsequent batch/grid calls.
initial_packed = prepared.layout.pack_batch(initial_states)
result = lindblad.grid_scan(
    prepared, None, (0.0, t_end),
    rho0_batch=initial_packed,
    scan={"detuning": detunings_rad_s},
    solver="fixed_tsit5", evolution_device="cuda",
    dt=validated_step_seconds, maxiters=1_000_000,
    output="populations", output_when="saveat", saveat=population_times,
    cuda_options=lindblad.CudaSolverOptions(
        batch_size=512, density_saveat=[t_end],
    ),
    collect_stats=True,
)
# Public packed Hermitian layout, shape (trajectories, snapshots, n_states**2).
exit_density = result.metadata["density_values"][:, 0]
# Unpack any snapshot into its full complex density matrix, including coherences.
rho_exit = prepared.layout.unpack(exit_density[0])
```

`pack_batch` accepts `(..., n_states, n_states)` matrices and returns an owned
real array with shape `(..., n_states**2)`, preserving complex upper-triangle
entries. It is a snapshot: regenerate it when the initial states change. Matrix
batch packing is vectorized automatically. Dense grids reuse the batch across
parameter points and scatter duplicate points back into grid order. CUDA ODE
grids pack the initial matrices once and expand only the current GPU chunk,
including when a chunk splits the initial states for a parameter point.
Parameter and output arrays still scale with the total grid size. Explicit prepacking
also avoids conversion work across separate solver calls. The same packed batch
input works with the CPU batch and dense solvers. Like scalar `layout.pack`,
`pack_batch` reads the upper triangle; callers must supply Hermitian densities.
CUDA validates matrix inputs before its automatic packing.

Both methods use synchronized, prescribed FP64 steps. **`abstol` and `reltol`
do not control their accuracy.** Validate `dt` against a stricter reference or
step refinement, checking complex density entries as well as populations.
A step appropriate for RC need not be appropriate for R(2). Tsit5 is fifth order;
CK54 is the five-stage fourth-order Carpenter-Kennedy low-storage method.
There is no automatic step-size or error controller. CPU defaults remain unchanged.

The implementation uses separate real/imaginary packed density arrays, an exact
sparse Hamiltonian commutator and structured decay, tiled products, CUDA graphs,
and optional precomputation of common drive waveforms. Hamiltonians are shared
across trajectories when only diagonal parameters differ. Reducing saved output
saves transfer and storage, not evolution. Coordinates that stay exactly zero are
skipped when that is expected to be faster; see the coordinate reduction section below.

All generic CUDA commutator paths (direct RHS, shared-component RHS, ordinary
sparse product and tiled product) use explicit FP64 FMA accumulation by default.
This changes floating-point rounding/association while preserving the equations,
matrix support and timestep; it does not enable fast math or reduce precision.
Both Tsit5 and CK54 use these kernels. See the
[generic FMA benchmark](benchmarks/cuda_generic_fma_results/REPORT.md) for
workload-specific measurements and the
[integration checks](benchmarks/CUDA_GENERIC_FMA_INTEGRATION.md) for the package defaults.

`CudaSolverOptions.batch_size` bounds simultaneous trajectories; scans larger
than this are chunked. Grid ordering is parameter point, then initial state.
Supported outputs include full packed density, populations, selected complex
entries, weighted/photon rates and integrals, and `full_and_integral`.
Integrals use the same Runge-Kutta stages. `density_saveat` saves additional full
density snapshots in result metadata independently of the main output grid.
Single-solve results also expose this metadata. Returned arrays are on the CPU.

For repeated CUDA ODE calls on the same prepared model, pass a
`CudaLindbladSession` to keep device buffers and captured graphs alive.
The first call allocates the workspace. Later calls can change initial
states, parameter values, time grids, output projections and integral weights.

```python
with lindblad.CudaLindbladSession(prepared) as session:
    for rows in parameter_batches:
        result = lindblad.parameter_scan(
            prepared, rho0, t_span,
            parameter_slots=slots, parameter_batch=rows,
            evolution_device="cuda", solver="fixed_ck54", dt=dt,
            cuda_session=session,
        )
        print(result.metadata["cuda_workspace_hits"],
              result.metadata["cuda_workspace_builds"])
```

Use the same argument with `solve_lindblad`, `solve_lindblad_batch`,
`initial_condition_scan` or `grid_scan`. Use one session per concurrent
caller and keep the prepared model unchanged. Each session holds up to one
full and one partial chunk workspace. Incompatible solver, layout, sharing
or step-count changes trigger fresh captures. With density reduction,
initial states outside the reachable set also trigger a rebuild. The counters above are
per call and include reuse between chunks. With `collect_stats=True`,
each chunk reports `workspace_reused`. Exiting the context or calling
`close()` releases session references. CuPy may keep freed memory in its
allocator pool. Without a session each chunk uses a fresh integrator.

Affine square waves, on/off gates, sawtooth resets and alternating-sign switches
are clipped automatically, including scanned frequencies/phases. Discontinuous
helpers use the interior value of each clipped step at all stages. Additional
jumps can be declared with `discontinuities=[...]`; nonlinear switching requires
an explicit list. `step_schedule=[(absolute_time, step_seconds), ...]` prescribes
piecewise steps for weak-drive wings or other known regimes. Requested sample
times also clip steps; no interpolation across discontinuities is performed.

This path requires a decomposed prepared Hamiltonian and
`execution_mode="expanded_sparse"`. It supports the built-in scalar expression
helpers, constant tuple multipass profiles, and constant real linear/PCHIP
interpolation tables. Unsupported expressions fail explicitly. Terminal events
and sampled trapezoidal quadrature are not supported. `parallel`/`threads` do
not create GPU workers; `cuda_options.batch_size` controls concurrency.
Compilation/graph setup costs matter for short or small batches. A GPU speedup
depends on the model, batch size, step and requested output.

Library validation against saved RC and R(2) benchmarks is recorded in
`benchmarks/CUDA_LIBRARY_INTEGRATION.md`.

### Automatic CUDA coefficient and Hamiltonian sharing

The fixed-step backend can separate shared time dependence from static
per-trajectory amplitude factors. For example, a common-height Gaussian
multipass profile can share its on-axis waveform across a height/power scan.
Static factors are evaluated once per chunk, rather than at every RK stage.
This preserves the existing pass order, losses, polarization and Doppler model.

`CudaSolverOptions(coefficient_sharing="auto", hamiltonian_sharing="auto")`
is the default and enables dependence-based selection. Set either option to `"off"` independently;
set both to `"off"` to use the previous coefficient/Hamiltonian calculation:

```python
cuda_options = lindblad.CudaSolverOptions(
    coefficient_sharing="off",
    hamiltonian_sharing="off",
)
```

Coefficient sharing works with both RHS choices. The additional Hamiltonian
component path uses the direct RHS: it shares one or several off-diagonal
matrices with finite real trajectory factors, including independently scaled
optical and microwave drives. Components may have different waveforms and
overlapping matrix support. A nonseparable or complex-factor remainder can retain
per-trajectory storage; the complete existing path is used when sharing is
unsupported or its estimated overhead/storage is unfavorable. Diagonal terms,
decay and photon accumulation are not scaled. The existing density-reduction
option still selects the direct RHS as documented below; sharing itself does
not change the requested RHS.

Auto examines expressions and the actual chunk parameters, without recognizing
particular systems or approximating factors from sampled values. It currently
considers up to four shared components and uses conservative storage estimates;
it also declines multiple-component scaling when added RHS arithmetic is large
relative to saved assembly. It does not run a timing autotuner.
`hamiltonian_sharing="on"` bypasses that arithmetic performance gate for explicit
benchmarking on other systems/devices; structural, real-factor and storage
eligibility checks still apply. Multiple components were slower for the tested
RC fixture on the RTX 5070 Ti, so auto retains normal H storage there.
Distinct temporal profiles, for example
different forward velocities, cannot automatically share one waveform. Normal
expression evaluation remains available for those cases.
Complex scalar parameter overrides conservatively use the previous coefficient
and H paths, preserving conjugation and real-helper argument validation.

`precompute_bytes` bounds the complete packed time table, including cached
subexpressions. `precompute=False` prevents time-table allocation; static-factor
caching and supported H sharing can still apply. Additional static coefficient
caches are bounded to 64 MB per chunk. Insufficient time-table budget falls back
to live evaluation. Sharing does not alter `dt`, step schedules or the need to
validate complex densities against a stricter reference.

With `collect_stats=True`, chunk statistics include `coefficient_sharing`,
`static_subexpressions`, `shared_subexpressions`, `waveform_table_bytes`,
`hamiltonian_sharing`, `shared_hamiltonian_components`,
`per_trajectory_hamiltonian_edges` and `hamiltonian_bytes`. The component count
describes the additional component kernel; an already-shared complete H is still
identified by `shared_offdiagonal_hamiltonian=True` and `already_shared`.

For cross-system evidence and workload-specific method guidance, see [the benchmark method-selection guide](benchmarks/METHOD_SELECTION_GUIDE.md). The comparison matrix and result schema are in [METHOD_SELECTION_MATRIX.json](benchmarks/METHOD_SELECTION_MATRIX.json) and [METHOD_SELECTION_RESULTS.schema.json](benchmarks/METHOD_SELECTION_RESULTS.schema.json).

Integration measurements and limitations are recorded in
`benchmarks/spb_cu1_gpu_results/integrated_sharing/REPORT.md`.

### Single-precision couplings on CUDA

`CudaSolverOptions(coupling_precision="single")` evaluates the off-diagonal
Hamiltonian products of the coherences in FP32. The density matrix, population
products, diagonal energies, decay and Runge-Kutta sums stay in FP64, so the
trace is conserved to the same accuracy as before. The default is `"double"`.
It works with both CUDA ODE solvers, all RHS paths, sessions and the
specialized kernel.

512 trajectories, fixed Tsit5, 1 ns steps, RTX 5070 Ti. Speedups are medians of
three or four paired runs with setup time subtracted. Differences are the
largest over all density-matrix entries, at the end of a 0.5 to 2 us window.

| System | Levels | With `density_reduction=True` | With `density_reduction=False` | Difference from double |
|---|---:|---:|---:|---:|
| R(0) | 10 | 0.82 | 0.76 | 1.5e-8 |
| Q(1) | 17 | 0.83 | 0.84 | 5.1e-9 |
| CU1 | 26 | 1.38 | 1.53 | 1.3e-8 |
| P(2) | 29 | 1.20 | 1.08 | 2.0e-9 |
| R(2) | 38 | 1.49 | 1.29 | 1.4e-8 |
| R(3) F1'=7/2 F'=4 | 49 | 2.47 | 1.61 | 2.8e-8 |
| R(3) F1'=9/2 F'=4 | 49 | 1.94 | 1.15 | 4.6e-8 |
| Rotational cooling | 70 | 2.32 | 1.74 | 1.0e-7 |

State cleanup 1 (26 levels, 2 ns steps, specialized kernel) ran 1.90x faster at
1,024 trajectories and 1.71x at 548. Over its full flight and dark period the
populations changed by 1.7e-8, against 1.3e-5 from the 2 ns step itself.

Longer runs, 64 trajectories and 1 ns steps: 1.9e-7 for rotational cooling over 20 us,
5.0e-9 for P(2) and 1.2e-8 for R(2) over 108.7 us, and 5.4e-8 for R(3) F1'=7/2 over 40 us.

Use it for systems with about 26 levels or more. Smaller ones are slower,
because making the FP32 copies costs more than it saves. Rounding errors depend
on the system, the drive and the flight length, so compare one representative
run with `"double"` first. Chunk statistics report `coupling_precision`.

### Specialized FP64 CUDA Tsit5 kernels

`CudaSolverOptions(rhs_specialization="auto")` now selects the benchmarked
prepared-sparsity FMA kernel for eligible direct Tsit5 chunks with one shared off-diagonal H
component and a real trajectory amplitude, no per-trajectory remainder, no photon-integral
state, and a provably stage-invariant diagonal. It fuses the next RK-stage
update and reuses the diagonal after the first fresh stage while retaining
Tsit5 FSAL/reset handling. States, coefficients, decay and stages remain FP64.
FMA accumulation changes rounding/association, not the equations or timestep.

Auto conservatively requires at least 512 trajectories and 64 grid steps.
Generated code is bounded to 32 levels, 528 density pairs, 256 Hamiltonian
edges, 6,000 complex terms and 1 MB of source. Other configurations retain
the generic kernel. CuPy caches generated source binaries using its normal
cache; the first eligible solve can require a substantial JIT compilation.
`rhs_specialization="off"` selects the generic implementation, which also uses
FP64 FMA. `"on"` bypasses the batch/step heuristic, raises for unsupported
structure/code size, and propagates compile errors. Auto falls back on CUDA
source compilation errors and records the reason in chunk statistics.

The specialized path uses 128 threads for full chunks and 64 for partial
chunks by default, based on cleanup-1 measurements at 1,024 and 548 rows.
These are launch heuristics, not universal optimal sizes. Set
`specialized_block_size=64/128/256/512` to override this choice. The generic
path continues to use `block_size`.

With `collect_stats=True`, chunk statistics include `rhs_specialization`
(selected kernel, eligibility/fallback reason, source SHA-256, source bytes,
complex term count, compilation/setup time and CUDA kernel attributes),
`diagonal_stage_reuse`, and the actual `block_size`.

The promoted improvements are the specialized FP64 FMA commutator/decay,
stage fusion, invariant-diagonal reuse and measured launch settings. Density
packing, Hamiltonian-envelope factoring, polarization-specific sparsity,
default precision and numerical steps are unchanged. CPU kernels are unaffected.
The prior prototype passed full-flight/dark-tail density checks within
3.6e-15 and saved about 30% additional runtime against the already specialized
non-FMA prototype on cleanup-1. These are workload-specific benchmark results,
not a new measurement of this package integration. See
[the FMA report](benchmarks/cuda_fma_results/REPORT.md),
[block tuning and hardware counters](benchmarks/cuda_fma_blocks_results/REPORT.md),
and [integration notes](benchmarks/CUDA_SPECIALIZED_INTEGRATION.md).

### Exact CUDA density-coordinate reduction

`CudaSolverOptions(density_reduction="auto")` is the default. It finds the exact
union of reachable populations and coherences from each chunk's initial states
and every Hamiltonian basis term, including all polarization configurations,
plus directed decay transfers. There is no small-entry cutoff. Real/imaginary
coherence pairs and all ODE stage buffers are compacted; omitted entries
reconstruct as zero.

`"auto"` evolves only those coordinates when at least one can be left out and
any of these holds:

- `coupling_precision="single"`;
- at most half of the coordinates are reachable;
- `rhs="direct"` was requested;
- it makes the shared-component kernel available, as for a power scan with a
  common waveform.

`True` always reduces and `False` always evolves the full density. Reduction
uses the structured direct Hamiltonian/decay kernel even if `rhs="tiled"` was
supplied. It supports the same outputs, photon integrals, additional density
snapshots, switches, and fixed-step solvers. A session keeps its workspace when
new initial states stay inside the reachable set, and rebuilds it otherwise.
With `collect_stats=True`, inspect `solver_stats["chunks"]` for
`density_reduction`, `retained_density_pairs` and `full_density_pairs`.

Speedup of `True` over `False`, fixed Tsit5, 512 trajectories, RTX 5070 Ti,
medians of four paired runs with setup time subtracted:

| System | Levels | Coordinates kept | Double | Single |
|---|---:|---:|---:|---:|
| R(0) | 10 | 20% | 1.17 | 1.11 |
| Q(1) | 17 | 28% | 1.13 | 1.27 |
| P(2) | 29 | 37% | 1.45 | 1.65 |
| R(2) | 38 | 42% | 1.87 | 2.19 |
| State cleanup 1, 1,024 trajectories | 26 | 73% | 1.73 | 2.65 |
| CU1 | 26 | 73% | 0.96 | 1.14 |
| R(3) F1'=7/2 F'=4 | 49 | 88% | 0.95 | 1.24 |
| R(3) F1'=9/2 F'=4 | 49 | 88% | 0.99 | 1.25 |
| Rotational cooling | 70 | 89% | 0.98 | 1.31 |

State cleanup 1 gains in double precision because reduction makes its
specialized kernel available. At 32 trajectories the gains were 1.0 to 1.3x,
and rotational cooling in double precision ran at 0.83x. `"auto"` does not
reduce the cases below 1. Largest difference between the two paths: zero, or
1e-15 for state cleanup 1, in double precision; up to 6e-8 in single precision,
which is its own rounding error.

### Opt-in periodic CUDA cycle maps

For a strictly periodic generator, prepare its complete one-cycle density map
and reuse it for initial mixtures and durations (including forward velocities
that change only interaction time):

```python
cycle = lindblad.prepare_periodic_lindblad_propagator(
    prepared, period=5e-6, rho0_batch=initial_states,
    parameter_values={"detuning": 0.0},  # use this model's actual parameter names
    dt=validated_dt, solver="fixed_tsit5",
    cuda_options=lindblad.CudaSolverOptions(
        batch_size=1024,
    ),
)
times = field_length / forward_velocities
packed = cycle.evaluate(initial_states, times)  # (initial, time, n*n)
matrices = cycle.density_matrices(initial_states, times)
cycle.clear_cuda_cache()  # release GPU maps; a CPU copy permits later reuse
```

The declared period must cover all drives: e.g. 1 MHz switching and a 1.6 MHz
EOM share a 5 us period. The model must actually have constant envelopes for
that example. A conservative scalar-graph check rejects Gaussian time
envelopes, ramps, and noncommensurate drives. Very broad Gaussians do not count
as a proof of periodicity. Supported compositions of periodic helpers are
accepted; unproven expressions require an ordinary ODE solve.

`phase_origin` anchors the built cycle (default 0 s). Evaluation times are
absolute; `t0` defaults to that origin. Use `t0=` to change the entry phase;
the method integrates the prefix to a cycle boundary and any final fractional
cycle directly on CUDA. Complete cycles use cached powers of the map.
Unordered/repeated sample times are supported, as needed for a velocity scan.
Outputs are `full`, `populations`, or `selected`; photon integrals are not
implemented for the cycle-map API. ODE tolerances do not control map accuracy;
validate `dt` against the full complex density and intended duration.

The generator and parameter values are fixed in the propagator. Changed
detuning (including transverse Doppler shifts), power, or spatial envelopes
need a new map. Forward velocities that change Gaussian/multipass profiles in
time cannot directly share it. Mutations to the prepared model are rejected.
Supplying initial states enables exact invariant-support reduction; later
initial support outside it is rejected. Set `reduce=False` or omit the initial
batch to retain arbitrary initial coherences. This is distinct from physical
level compaction performed by the OBE builder.

`max_map_bytes` (default 1 GB) bounds retained GPU map/power storage, with ODE
and multiplication temporaries additional; a CPU snapshot of the map is also
kept. `density_saveat` and `step_schedule` are unsupported for this API; use
evaluation times and fixed `dt`. Explicit discontinuities are absolute times
within the reference cycle. Preparation can be costly, so compare construction
plus reuse against the actual number of initial states/durations per parameter
point. Existing ODE solver defaults and automatic selection remain unchanged.


## Full OBE Outputs

`solve_lindblad` accepts a prepared problem or an OBE system plus parameters. A
prepared problem is preferred for repeated solves and scans because symbolic
lowering is done once.

Full OBE output modes:

| Output | Meaning | Single-solve shape |
| --- | --- | --- |
| `full` | Packed density matrix trajectory for Rust fast path, or matrix trajectory for matrix paths | `(n_times, packed_len)` for `LindbladResult`; matrix paths expose density matrices |
| `populations` | Diagonal populations only | `(n_times, n_states)` for `output_when="saveat"`; `(n_states,)` for `output_when="final"` |
| `selected` | Selected density-matrix entries | `(n_times, n_selected)` for `saveat`; `(n_selected,)` for `final` |
| `weighted_integral` | Time integral of weighted populations | Observable result array |
| `photon_integral` | Weighted integral used for photon/scattering style outputs | Observable result array |
| `excited_population` | Weighted excited-population style integral/output | Observable result array |

Selected entries use full density-matrix indices, not packed-storage indices:

```python
import numpy as np

saveat = np.linspace(0.0, 10e-6, 201)
selected = solve_lindblad(
    prepared,
    rho0,
    (0.0, 10e-6),
    solver="dopri5",
    execution_mode="expanded_sparse",
    saveat=saveat,
    output="selected",
    output_indices=[
        (0, 0),  # population rho[0, 0]
        (5, 5),  # population rho[5, 5]
        (2, 7),  # coherence rho[2, 7]
    ],
)

rho_00 = selected.values[:, 0]
rho_27 = selected.values[:, 2]
```

Integral outputs require `integral_weights`:

```python
import numpy as np

gamma_rate = 1.0  # replace with the decay/scattering rate for these states
photon_weights = [(int(idx), float(gamma_rate)) for idx in excited_indices]
t_eval = np.linspace(0.0, 100e-6, 1001)

signal = solve_lindblad(
    prepared,
    rho0,
    (0.0, 100e-6),
    solver="dopri5",
    execution_mode="expanded_sparse",
    saveat=t_eval,
    output="photon_integral",
    integral_weights=photon_weights,
    output_when="saveat",
)
```

`output_when="saveat"` records requested save points. `output_when="final"`
records only the final value. Use `dense_output=False` only when no interior
save points are needed; it is intended for final-only work and rejects interior
`saveat` points.

Integral outputs use `integral_method="solver"` by default. The solver
integrates the weighted population as an auxiliary state using the same
Runge-Kutta stages as the density matrix. This auxiliary state is excluded from
adaptive error control, so it does not change step selection for the physical
state. `saveat` only samples the cumulative integral; changing its spacing does
not change the terminal integral. `output_when="saveat"` returns the cumulative
integral at each requested time, and its last value agrees with a final-only
solve to solver accuracy. This option is available on `solve_lindblad`,
`solve_lindblad_batch`, and `grid_scan` (as a keyword forwarded to the batch
solver). For example, a two-point `saveat=[t0, t1]` returns the initial and
total integrated values without reducing the quadrature to one trapezoid.

Set `integral_method="sampled"` and provide `integral_saveat` to deliberately
use trapezoidal quadrature on a separate integration grid. The interval
endpoints are included automatically. `saveat` continues to control only the
times returned (`output_when="saveat"` requires explicit `saveat` values):
`output_when="saveat"` returns an array at those times, while
`output_when="final"` returns only the final value, regardless of the
integration method. Changing `saveat` does not change the sampled quadrature.
For example, keep output sparse while integrating on a finer grid:

```python
signal = solve_lindblad(
    prepared,
    rho0,
    (0.0, 100e-6),
    output="photon_integral",
    integral_weights=photon_weights,
    output_when="saveat",
    saveat=np.array([0.0, 100e-6]),
    integral_method="sampled",
    integral_saveat=np.linspace(0.0, 100e-6, 1001),
)
```

## Terminal Events

Full OBE solves support one terminal `stop_event`. Without `stop_event`, solver
behavior is unchanged. If the event triggers, `result.t[-1]` is the event time,
the event value is appended as the final output point even when it is not in
`saveat`, and later `saveat` points are skipped. With `output_when="final"`, the
result contains only the terminal value.

Runtime-expression events stop when the expression crosses zero:

```python
from centrex_tlf.lindblad import Time

stop_event = Time() - 250e-6

result = solve_lindblad(
    prepared,
    rho0,
    (0.0, 1e-3),
    stop_event=stop_event,
    output="populations",
    output_when="final",
)
```

Population threshold events stop when the summed population in the selected
state indices reaches the threshold:

```python
from centrex_tlf.lindblad.events import population

stop_event = population(target_indices, threshold=0.95)

scan_result = grid_scan(
    prepared,
    rho0,
    (0.0, 1e-3),
    scan={delta0: detuning_axis, omega0: rabi_axis},
    stop_event=stop_event,
    output="selected",
    output_indices=[(idx, idx) for idx in target_indices],
    output_when="final",
    dense_output=False,
)

grid_shape = scan_result.metadata["grid_shape"]
time_to_threshold_us = scan_result.t.reshape(grid_shape) * 1e6
reached_threshold = scan_result.metadata["event_triggered"].reshape(grid_shape)
```

When `collect_stats=True`, single solves include `event_triggered`,
`event_time`, `event_index`, and `event_name` in `solver_stats`. Batch and grid
solves support `stop_event` only with `output_when="final"`; using an event with
`output_when="saveat"` raises `ValueError`. For event batch/grid solves,
`result.t` contains per-trajectory terminal or final times, and metadata includes
per-trajectory `event_triggered` and `event_times` arrays.

The adaptive solvers look for a sign change between the two ends of each step. A crossing that
reverses within one step is missed without a warning, more often with the longer steps of `dop853`
(see [DOP853 solver](#dop853-solver)).

## Batch Solving and Full OBE Scans

For independent trajectories, use `solve_lindblad_batch`, `parameter_scan`, or
`grid_scan` instead of a Python loop. These APIs keep the trajectory loop in
Rust and return one aggregated NumPy array.

```python
from centrex_tlf.lindblad import solve_lindblad_batch

batch = solve_lindblad_batch(
    prepared,
    rho0_batch,  # shape: (n_trajectories, n, n) or (n_trajectories, packed_len)
    (0.0, 200e-6),
    solver="dopri5",
    execution_mode="expanded_sparse",
    output="populations",
    output_when="final",
    dense_output=False,
    parallel=True,
)

final_populations = batch.values  # shape: (n_trajectories, n_states)
```

### Optional SIMD across initial states

For a common Hamiltonian, `solve_lindblad_batch` and `initial_condition_scan`
accept `simd_lanes=1` (default, independent stepping), `2`, `4`, `8` or `"auto"`.
For example, to run 32 initial states as eight groups of four, use

```python
batch = solve_lindblad_batch(
    prepared, rho0_batch, (0.0, 200e-6),
    solver="dopri5", parallel=True, threads=8, simd_lanes=4,
    output="populations", output_when="final",
)
```

Leave `execution_mode` at its default. Grouping requires the structured CPU
mode, a plan resolving to `avx2_fma`, and `dopri5`, `tsit5` or `dop853`. It supports
the usual batch outputs, including selected coherences and integrals.
Stop events are unsupported. There is no per-system compilation.

Each worker integrates one group at a time. A group shares a step size based
on the largest normalized RMS error among its members. Expect numerical
differences within solver accuracy as group membership changes. Group similar
trajectories together when practical. A partial last group repeats its final
state internally and returns only the requested rows, in input order.
`result.metadata` records `simd_lanes` and `simd_groups` for grouped solves.
Step and RHS counters count group operations once per group.

Detuning scans can be grouped too, through `parameter_scan`, `grid_scan` or
`parameter_batch`:

```python
result = grid_scan(
    prepared, rho0, t_span, scan={"rabi": rabis, "detuning": detunings},
    simd_lanes=4, density_reduction="on",
)
```

Rows join a group when they differ only in parameters that act on the
Hamiltonian diagonal, such as laser detunings. Rows with different Rabi rates,
polarizations or other off-diagonal parameters go into separate groups. Within
a group, rows are sorted by detuning so that neighbours share a step. Results
keep the input order. A scan where no two rows can be grouped raises an error.

Measured against independent stepping, with four lanes, `density_reduction="on"`
and 1 MHz spacing, on Q(1), P(2) and R(2) with 17, 29 and 38 levels: 1.35-1.48x
faster on one thread and 1.18-1.48x on eight threads with 128-256 rows. Errors
against a much tighter solve were the same as for independent stepping.

`simd_lanes="auto"` makes the choice for you:

```python
result = grid_scan(prepared, rho0, t_span, scan=scan, simd_lanes="auto")
result.metadata["simd_lanes"]  # 4 if grouped, 1 if not
```

It uses four lanes with density reduction when all of these hold, and steps
independently otherwise:

- There are at least four rows and one group per thread, and groups average at
  least three rows. A `threads` value of `None` counts every thread in the pool.
- `density_reduction` is not `"off"`. With `"auto"`, at least half of the
  density must be omissible, the same rule as for independent stepping.
- Every initial state is compatible with that reduction.
- The solve is one that supports grouping: `dopri5`, `tsit5` or `dop853`, the default
  execution mode, an AVX2/FMA CPU and no stop event.

In 22 timed cases on the same three systems and 1, 8 or 16 threads, the 19
grouped ones ran 1.08-1.49x faster. The rest stayed independent. Grouped results differ from independent ones
within solver accuracy. The default stays `simd_lanes=1`.

Two settings make explicit grouping slower instead:

- Leaving `density_reduction` at `"auto"`, which evolves the full density in
  grouped solves. These systems then ran at about half the speed of independent
  stepping.
- Fewer than about `4 * threads` rows. With 8 rows on 8 threads, the four-lane
  groups took 1.5-2x as long. Eight lanes gave no gain over four.

To reduce the density coordinates inside each group, add
`density_reduction="on"` to the batch call above. This works for 2, 4 or
8 lanes. The solver shares one structural map across the batch and checks
every input, including the partial group. A nonzero cross-block coherence
raises an error with the zero-based trajectory index. In that case, use
`density_reduction="off"` or the default `"auto"` for full grouped evolution.
With `collect_stats=True`, `reduced_trajectories` counts real trajectories,
excluding padding. Benchmark the combination on your drive. One large
connected block leaves little work to skip.

When using explicit `saveat` times, `save_start=False` removes a leading time
equal to the start of `t_span`. A first sample 1 ns later is retained.

Start with independent solves for small batches. With the precompiled CPU
rows and eight workers, two lanes at 16 states gave little benefit. At 32
states, four lanes improved CU1 and state cleanup by 16–19% in throughput,
with little change on R2 and rotational cooling. See the [paired
measurements](benchmarks/performance_investigation_042/implementation.md).
Time your own system and check accuracy against a tighter independent solve.

### Batch outputs

For full-state batching, use `output="full"`. Values are packed real
Hermitian density states in `PreparedLindbladProblem.layout` order, with shape
`(n_trajectories, packed_len)` for `output_when="final"` and
`(n_trajectories, n_times, packed_len)` for `output_when="saveat"`. This lets
you carry coherent density matrices between piecewise-constant segments; use
`prepared.layout.unpack` to reconstruct an individual matrix.

`parameter_scan` varies base parameter slots using an explicit trajectory table:

```python
import numpy as np

from centrex_tlf.lindblad import parameter_scan

# `omega0` and `delta0` are registered base Parameter objects.
parameter_values = np.array(
    [
        [0.5e6, -1.0e6],
        [1.0e6, 0.0],
        [2.0e6, 1.0e6],
    ],
    dtype=np.complex128,
)

scan = parameter_scan(
    prepared,
    rho0,
    (0.0, 200e-6),
    parameter_slots=[omega0, delta0],
    parameter_batch=parameter_values,
    output="populations",
    output_when="final",
    dense_output=False,
)
```

`grid_scan` varies one-dimensional axes and creates the Cartesian product in the
Rust grid path:

```python
import numpy as np

grid = grid_scan(
    prepared,
    rho0,
    (0.0, 200e-6),
    scan={
        delta0: np.linspace(-5e6, 5e6, 101),
        omega0: 2 * np.pi * np.array([0.5e6, 1.0e6, 2.0e6]),
    },
    output="selected",
    output_indices=[(0, 0), (5, 5)],
    output_when="final",
    dense_output=False,
)

values_on_grid = grid.values.reshape(*grid.metadata["grid_shape"], grid.values.shape[-1])
```

Full OBE batch/scan outputs support `populations`, `selected`,
`weighted_integral`, `photon_integral`, and `excited_population`. Final output
has shape `(n_trajectories, width)`. Save-at output has shape
`(n_trajectories, n_times, width)`.

`grid_scan` metadata includes:

- `metadata["scan_kind"] == "grid"`
- `metadata["grid_shape"]`
- `metadata["grid_axes"]`
- `metadata["compact_grid"] == True` for the compact Rust OBE grid path

Parallelism uses Rayon. With `parallel=True` and `threads=None`, Rayon uses its
global thread pool. Passing `threads=N` builds a local pool for that batch/grid
call. Use explicit `threads` only when you need to cap worker count; otherwise
prefer `threads=None` or set `RAYON_NUM_THREADS` before Python initializes Rayon.

## Runtime Parameters and Helper Expressions

Use `LindbladParameters` for named runtime parameters and symbolic bindings:

```python
import numpy as np

from centrex_tlf.lindblad import LindbladParameters, Time, gaussian, sine

# Example assumes a transition selector produced by
# couplings.generate_transition_selectors(...).
selector = selectors[0]

params = LindbladParameters()
t = Time()

omega0 = params.real("omega0", 2 * np.pi * 1e6)
delta0 = params.real("delta0", 0.0)
z0 = params.real("z0", -0.01)
vz = params.real("vz", 180.0)
sigma_z = params.real("sigma_z", 0.003)

z = z0 + vz * t
params.bind(selector.Ω, omega0 * gaussian(z, center=0.0, sigma=sigma_z), finalize=False)
params.bind(selector.δ, sine(t, offset=delta0, amplitude=0.0), finalize=False)
params._finalize()
```

Common methods:

- `params.real(name, default)` registers a real base parameter.
- `params.complex(name, default)` registers a complex base parameter.
- `params.bind(symbol, expression, finalize=False)` binds a Hamiltonian or
  polarization symbol to a scalar or runtime expression.
- `params.drive(selector, rabi=..., detuning=..., finalize=False)` binds the
  Rabi and detuning symbols for a transition selector.

Scan keys can be `Parameter` objects or legacy string names. New code should
prefer `Parameter` objects:

```python
parameter_scan(..., parameter_slots=[omega0, delta0], parameter_batch=parameter_values)
grid_scan(..., scan={delta0: detuning_axis, omega0: rabi_axis})
```

Only base parameters can be scanned directly. Compound parameters update when
their base-parameter dependencies are overridden in Rust.

The polymorphic helper functions work numerically and as `RuntimeExpression`
builders when any argument is expression-like. Current helper coverage includes:

- Gaussian/profile helpers: `gaussian_1d`, `gaussian_2d`,
  `gaussian_2d_rotated`, `gaussian`.
- Modulation/waveform helpers: `phase_modulation`, `square_wave`,
  `resonant_polarization_modulation`, `sawtooth_wave`, `variable_on_off`,
  `variable_on_off_duty`, `variable_on_off_duty_invT`, `square_wave_profile`,
  `alternating_sign`, `linear`, `sine`. `variable_on_off_duty_invT` is an
  alias of `variable_on_off_duty` -- the Julia backend uses the `_invT`
  spelling, Python and Rust the shorter one, and both share a single
  `HelperFunctionId` so either lowers to the same helper.
- Intensity/Rabi helpers: `multipass_2d_intensity`, `rabi_from_intensity`,
  `multipass_2d_rabi`, `gaussian_beam_rabi`.
- Interpolation helpers: `linear_interp`, `pchip_interp`, `tabulated`,
  `pchip_tabulated`.

Tuple-valued registered parameters are supported for helpers such as multipass
profiles and tabulated interpolation.

## Effective-Hamiltonian Lindblad Solver

The effective-Hamiltonian path works on prepared effective models from
`centrex_tlf.effective_hamiltonian`. It propagates a lower-dimensional density
matrix using the generic Rust ODE machinery and effective operators.

Typical preparation flow:

```python
import numpy as np

from centrex_tlf.effective_hamiltonian import (
    default_effective_density_matrix,
    prepare_effective_lindblad_rust_plan,
    prepare_lindblad_safe_compact_interpolated_model,
    solve_effective_lindblad,
)
from centrex_tlf.lindblad import LindbladParameters

model = prepare_lindblad_safe_compact_interpolated_model(...)

params = LindbladParameters()
# Bind model-specific runtime parameters here.

plan = prepare_effective_lindblad_rust_plan(
    model,
    params,
    operator_interpolation="linear",  # or "pchip"
)
rho0 = default_effective_density_matrix(model)
t_eval = np.linspace(0.0, 100e-6, 1001)

result = solve_effective_lindblad(
    plan,
    rho0,
    (0.0, 100e-6),
    saveat=t_eval,
    solver="dopri5",
    output="full",
    output_when="saveat",
)
```

The Rabi rate and detuning of this model refer to the main pair at `master_field`. A constant
Rabi rate is a constant laser intensity and a constant detuning a fixed laser frequency, also
when the electric field changes. Convert power with `model.reference_main_coupling`:

```python
rabi_rate = power_to_rabi_rectangular_beam(power, abs(model.reference_main_coupling), wx, wy)
```

The effective models keep the excited levels of both parities, because a static field mixes them.
`generate_OBE_system_transitions` does the same when the electric field is not zero and keeps one
parity otherwise. Pass `retain_opposite_parity_levels=False` to either for one parity.

Choose a `master_field` where the main pair is not weak, or pass another pair with `ground_main`
and `excited_main`. A `WeakMainCouplingWarning` is only given for `master_field`, and
`weak_main_fraction` sets its tolerance; at other field points a weak pair does no harm. This applies to
`prepare_lindblad_safe_compact_interpolated_model` only: in the other interpolated models both
quantities refer to the main pair at each field point.

Effective single-solve outputs:

| Output | Meaning |
| --- | --- |
| `full` | Effective density matrices in `result.rho`; `result.density_matrices()` returns the same data. |
| `populations` | Population array in `result.rho`. |
| `selected` | Selected effective density-matrix entries. |
| `weighted_integral`, `photon_integral`, `excited_population` | One value: the populations weighted with `integral_weights`, pairs of (level, weight), integrated over time. |

Effective batch scans live in `centrex_tlf.effective_hamiltonian.rust_plan`.
Because the names overlap with full OBE scans, import aliases are usually
clearer:

```python
import numpy as np

from centrex_tlf.effective_hamiltonian.rust_plan import (
    grid_scan as effective_grid_scan,
    parameter_scan as effective_parameter_scan,
)

# `velocity` and `rabi_rate` are base Parameter objects in the effective plan's
# LindbladParameters.
effective_scan = effective_parameter_scan(
    plan,
    rho0,
    (0.0, 100e-6),
    parameter_slots=[velocity],
    parameter_batch=velocity_values.reshape(-1, 1),
    output="populations",
    output_when="final",
    parallel=True,
)

effective_grid = effective_grid_scan(
    plan,
    rho0,
    (0.0, 100e-6),
    scan={velocity: velocity_axis, rabi_rate: rabi_axis},
    output="populations",
    output_when="final",
)
```

Effective batch `parameter_scan` and `grid_scan` support `output="populations"`,
`output="full"` and, with `output_when="final"`, the integral outputs. Photons per
molecule for each scan point:

```python
photons = effective_grid_scan(
    plan,
    rho0,
    (0.0, 100e-6),
    scan={detuning: detuning_axis},
    output="photon_integral",
    integral_weights=[(int(i), float(GAMMA)) for i in model.excited_indices],
).values[:, 0]
```

Final output has shape
`(n_trajectories, width)`, and save-at output has shape
`(n_trajectories, n_times, width)`. Effective grid results include
`metadata["grid_shape"]` and `metadata["grid_axes"]`.

`operator_interpolation="linear"` and `"pchip"` are supported when preparing
the effective Rust plan. Use the interpolation mode that matches how the
effective operator grid was validated for the model. `"pchip"` does not conserve the
trace exactly between field points: up to 1e-4 in 20 us for Q(1) F1'=1/2 F'=0 with
points at 0, 10, 25 and 50 V/cm. `"linear"` does.

Solves evolve only the density-matrix elements that the initial state can reach, so an
initial state without coherences is cheaper. `solver="dop853"` is 1.2 to 1.3x faster than
`dopri5` for Q(1) F1'=3/2 F'=2 at the same tolerance, with smaller errors.

## Performance Notes

### Checking performance after a rebuild

The [performance regression suite](benchmarks/performance_regression/README.md)
compares isolated local builds on identical inputs and reports paired timing
scatter, full density differences and optional photon traces. Start with the
independent default for a new workload. Grouped trajectories share a timestep
and require identical drives. A parameter grid with different detunings cannot
use this grouping. Grouped solves require explicit `density_reduction="on"`
to use blocks.

### Adaptive CPU density reduction

The Rust DOPRI5 and Tsit5 solvers use AVX2 for RK stage arithmetic and
single-trajectory error estimation when available, with scalar tails and
fallback. They retain the scalar summation order. DOP853 uses AVX2 and FMA,
so its results can differ at rounding level between CPUs. This is independent of
trajectory grouping with `simd_lanes`.

`solve_lindblad`, `solve_lindblad_batch` and the scan helpers accept
`density_reduction` on the solve call. Preparation is unchanged.

| Setting | Behavior |
|---|---|
| `"auto"` (default) | For independent stepping, use blocks when at least half the packed coordinates can be omitted and the state is eligible. Grouped solves keep full evolution. |
| `"off"` | Always evolve the full packed density, retaining the RK optimizations. |
| `"on"` | Require the block algorithm even if few or no coordinates can be omitted. Reject incompatible solves or initial states. |

Block evolution requires the default packed D+S+U execution mode, a resolved
`avx2_fma` kernel, DOPRI5, Tsit5 or DOP853 and no terminal event.
Independent trajectories can run in parallel. To check dispatch, pass
`collect_stats=True` and inspect `result.solver_stats["reduced_trajectories"]`.
CUDA has its own setting, `CudaSolverOptions(density_reduction=...)`.

The solver finds connected components of the union of every possible
Hamiltonian coupling in the plan, including terms currently zero. It keeps all
populations and coherences within each component. Structured decay transfers
population between components without creating cross-component coherences.
Any nonzero initial coherence between components, however small, prevents
reduction for that trajectory. The error norm keeps the full density dimension
in its denominator. The solver reconstructs omitted zeros at output times,
preserving the public layout and the integral coordinate. Floating-point
rounding can vary with block size. See the [paired timings and accuracy
checks](benchmarks/optimization_screen_042/combined.md).

### Packed D+S+U CPU kernels

`prepare_lindblad_problem(..., cpu_kernel="auto")` selects an optimized CPU
kernel for packed Rust D+S+U execution. Use the public execution-mode alias:

```python
prepared = prepare_lindblad_problem(system, params, cpu_kernel="auto")
print(prepared.cpu_kernel, prepared.resolved_cpu_kernel)
result = solve_lindblad(
    prepared, rho0, t_span,
    execution_mode="structured_sparse_dense_diag_soa_single_unpack",
    solver="tsit5",
)
```

| `cpu_kernel` | Selected work |
|---|---|
| `"auto"` (default) | AVX2 + FMA if supported, AVX2 otherwise, then the original kernel on other CPUs |
| `"original"` | Original D+S+U implementation, for opt-out and comparisons |
| `"avx2"` | AVX2 commutator and vectorized finalization |
| `"avx2_fma"` | AVX2/FMA commutator and vectorized finalization |
| `"avx512"` | AVX-512 commutator and AVX2 finalization |
| `"avx512_fma"` | AVX-512/FMA commutator and AVX2 finalization |

When the CPU kernel resolves to `avx2_fma`, the ordinary packed RHS
dispatches to precompiled commutator rows for 10, 17, 26, 29, 38, 40, 49 and
70 levels, and uses a dynamic row width for other sizes. Each kernel reads
the current Hamiltonian sparsity pattern and values. There is no per-system
compilation. This optimization applies to independently stepped trajectories.
Grouped `simd_lanes` solves use their own interleaved kernel.

Every optimized choice also fuses structured decay and writes directly into the
solver's packed output. The public output retains all requested density
coordinates and complex coherences. FMA changes floating-point rounding slightly. Auto deliberately never
selects AVX-512: wider vectors were beneficial for RC but slower for smaller
systems on the benchmark CPU. Support alone does not guarantee a speedup on a
different CPU; the original and explicit choices remain available.

CPU/OS features are checked once when preparing the Rust plan, with no startup
timing calibration. Unsupported explicit choices raise `ValueError`. The current
AVX-512 implementation requires AVX512F, AVX2 and FMA. Compiling the extension
requires Rust 1.89 or newer; the binary does not require those ISA features on
every machine because intrinsics are isolated behind runtime dispatch.

Inspect `prepared.resolved_cpu_kernel` for the selected D+S+U kernel; Python-only
preparation reports `None`. The requested setting is serialized into single,
batch and grid payloads, and resolved on the receiving machine. Reprepare to
change it. Other execution modes, including `expanded_sparse`, matrix/split RHS
evaluation, Python and CUDA retain their existing computations.
Thus setting `cpu_kernel` does not switch the execution mode automatically.

In RHS profiling, the fused CPU pass is included in `commutator_seconds`;
`dissipator_seconds` and `pack_seconds` have no separate passes for this path.

Benchmarks and integration checks:
`benchmarks/rust_specialized_rhs_results/extended_simd_dsu/REPORT.md` and
`benchmarks/rust_specialized_rhs_results/cpu_kernel_integration/REPORT.md`.

Exact timings depend on system size, stiffness, Hamiltonian time dependence,
output mode, save-point count, scan dimensions, and hardware.

High-level guidance:

- Prepare once and reuse `PreparedLindbladProblem` or effective Rust plans.
- Decomposed Rust Hamiltonians cache their static upper triangle and numeric
  update offsets at preparation. Upper-triangle kernels, including D+S+U,
  reuse these updates on each RHS call. A shared scalar coefficient DAG also
  reuses identical expression subtrees; expressions without sharing or outside
  its supported scalar form retain the existing evaluator. These are generic
  prepared-data optimizations: changing the molecular system requires preparing
  new data, not compiling a new kernel. Runtime power, detuning and waveform
  parameters remain variable. See
  [integration validation](benchmarks/rust_specialized_rhs_results/PREPARED_HAMILTONIAN_INTEGRATION.md).
  Both optimizations default to enabled and can be disabled independently at
  preparation, without changing the Hamiltonian representation or execution mode:

  ```python
  prepared = prepare_lindblad_problem(
      system, params, backend="rust", hamiltonian_representation="decomposed",
      prepared_hamiltonian_assembly=False,
      shared_coefficient_dag=False,
  )
  ```

  Setting both to `False` uses the original upper-triangle assembly and
  coefficient evaluation paths. The choices are preserved in prepared payloads
  and apply to batch/grid solves; prepare a new problem to change them.
- Use the CPU default D+S+U mode as the general full-OBE Rust starting point,
  then benchmark the prepared model's available execution modes. For the tested
  70-state RC model with optical EOM and switched microwaves in short
  1–10 us pilots, `tsit5` with
  `execution_mode="structured"`, `reltol=1e-9`, and `abstol=1e-11` passed the
  full-density and photon checks and was about 3.2–3.4x faster than
  `expanded_sparse`. The intended RC interaction is at least 200 us; its
  timing calibration is not yet reference-validated, so these short results
  do not establish the actual-duration recommendation. This is case-specific
  evidence, not a library-wide default; a historical short constant-coefficient R2 comparison favored
  `expanded_sparse` (11.88 ms versus 16.24 ms) under a different 154-state
  setup. That old measurement has not been rerun and is not a production scan
  comparison. See the [historical R2 report](benchmarks/hamiltonian_representation_results/report.md)
  and the RC report for their respective scope and limits. See
  [`benchmarks/rc_propagation_results/README.md`](benchmarks/rc_propagation_results/README.md)
  for the benchmark settings, limits, and artifacts.
- For scans that only need final objectives, use `output_when="final"` and
  `dense_output=False`.
- Prefer `output="selected"` or `output="populations"` over full trajectories
  when the full density matrix is not needed.
- Use Rust `grid_scan` for structured Cartesian scans. It avoids materializing a
  repeated initial-state batch and full Cartesian parameter table in Python.
- Keep `threads=None` unless you need to cap parallelism. If you need a process
  wide Rayon worker count, set `RAYON_NUM_THREADS` before Python starts.
- Use SciPy stiff fallbacks only when native Rust solvers are not suitable; they
  can be much slower for large scan workloads.

## Examples and Timing Scripts

Curated examples:

- `examples/lindblad/r0_f2_batch_grid_scan.ipynb`: compact Rust OBE grid scan.
- `examples/lindblad/rotational_cooling_parameter_scans.ipynb`: large
  rotational-cooling OBE scan pattern.
- `examples/lindblad/rotational_cooling_terminal_event_scans.ipynb`:
  rotational-cooling time-to-threshold scan using terminal events.
- `examples/lindblad/q1_circular_polarization_switching_scan.ipynb`:
  photon-integral scan output.
- `examples/lindblad/q1_effective_fixed_basis_vs_static_regular_rust.ipynb`:
  effective-Hamiltonian versus full static OBE comparison.

Useful timing and validation scripts:

- `benchmarks/benchmark_obe.py`
- `benchmarks/benchmark_julia_comparison.py`
- `benchmarks/bench_square_wave.py`
- `benchmarks/bench_effective_batch_vs_python.py`
- `benchmarks/bench_q1_timedep_methods.py`
- `benchmarks/validate_effective_lindblad_timedep.py`

Run benchmarks in the target environment when exact numbers matter. Do not
treat notebook output timings or historical local tables as portable
performance claims.
