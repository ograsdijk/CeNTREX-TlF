# Changelog

## Unreleased

### Fixed

- `prepare_lindblad_safe_compact_interpolated_model` shifted each field point to the common laser
  frequency with the wrong sign. Away from `master_field` the line appeared on the wrong side, off
  by twice its real shift: for Q(1) F1'=3/2 F'=2 at 200 V/cm with a 100 V/cm reference, at +0.85
  instead of -0.85 MHz. Results from this model at other fields, or with a field that changes
  during the interaction, should be recalculated. Normal OBE builds are not affected.
- In the same model a constant Rabi rate is now a constant laser intensity. Each field point used to
  be divided by its own main coupling, so the intensity changed with the field, and wrongly so near
  a field where the main coupling vanishes. The Rabi rate is now the one of the main pair at
  `master_field`; use the new `reference_main_coupling` to convert power to a Rabi rate. The main
  coupling at each field point is in `patch_main_couplings`.
- The effective models switched the laser off for polarizations named X, Y or starting with either,
  such as XZ, or stopped with "Could not identify a unique dominant state". The line frequency now
  comes from the main pair that the OBE build used instead of from a second selection.

### Added

- `parameter_scan` and `grid_scan` of the effective model accept the integral outputs, such as
  `output="photon_integral"` with `integral_weights`.
- `retain_opposite_parity_levels` on the effective models' prepare functions and
  `build_compact_reference_decomposed_bundle`, as on the OBE builders. It keeps the excited levels of
  the opposite parity, which a static field mixes in and the laser then drives. On by default, so
  results in a field change; `False` gives the earlier levels. For Q(1)
  F1'=3/2 F'=1 with Z light at 200 V/cm, 50 us at a Rabi rate of 2π x 1.56 MHz gives 0.324 photons
  with it and 0.278 without.
- `weak_main_fraction`, `ground_main` and `excited_main` on the effective models' prepare functions
  and `build_compact_reference_decomposed_bundle`, to set the tolerance of the weak-main-coupling
  warning or choose the main pair.
- `weak_main_fraction` on `generate_OBE_system_transitions`, `setup_OBE_system_transitions`,
  `generate_OBE_system` and `setup_OBE_system`. It sets the tolerance of the weak-main-coupling
  warning, as the same argument of `generate_coupling_field` already did, and reaches both the
  explicit and the automatic main-state selection. The default is unchanged (1e-2). Lower it, or
  pass 0 to silence the warning, when a deliberately weak main pair is intended; before, that
  was only possible by bypassing the builders.

### Changed

- `generate_OBE_system_transitions`, `setup_OBE_system_transitions` and
  `generate_reduced_hamiltonian_transitions` keep the excited levels of both parities when the electric
  field is not zero, because the field mixes them. Results in a field change: on ten R(0), Q(1), R(1),
  P(2) and R(2) lines the photon number changed by at most 0.7% at 10 V/cm, 2.3% at 25 V/cm and 14% at
  200 V/cm, mostly with Z light. Nothing changes without an electric field, whatever the magnetic field.
  The default of `retain_opposite_parity_levels` is now `None`; pass `False` for the earlier levels.
- The effective model with a changing field solves 35 to 200x faster from an initial
  state without coherences and 15 to 70x with them, on six transitions of 13 to 31 levels, with
  unchanged results. A 20-level Q(1) F1'=3/2 F'=2 trajectory of 50 us takes 17 instead of
  1,840 ms. Its matrices no longer store rounding noise, and only density-matrix elements that the
  solve can reach are evolved. Building the model and preparing the plan is about 3 to 7x
  faster. Requires a rebuilt extension for the full gain.
- Integral outputs of `solve_effective_lindblad` take `integral_weights` by level, as in
  `solve_lindblad`, instead of by position in the flattened density matrix. Level numbers used to
  give a photon number near zero without an error; old positions now raise an error.
- The weak-main-coupling warnings have their own class, `couplings.WeakMainCouplingWarning`, a
  `UserWarning`. `prepare_lindblad_safe_compact_interpolated_model` only gives them for
  `master_field`: with the constant laser intensity above, a weak main pair at another field point
  does no harm.
- `generate_coupling_field` always warns when the main pair was pruned from the coupling matrix, which
  means the nominal main transition is not driven. `weak_main_fraction=0` used to hide that too; it
  now only silences the warning about a weak main pair. It also warns when every coupling was pruned.
- A negative or `nan` `weak_main_fraction` raises a `ValueError` instead of turning the warning off.
- **Changes results for some default main pairs.** When no main states are given and the pair
  picked by default is below 1e-2 of the strongest coupling, a strongly coupled pair is used
  instead, with a warning. The default goes by position among the allowed pairs, so it could name
  one that is hundreds of times too weak: R(4) F1'=9/2 F'=4 with Z light at 200 V/cm had 8.0e-4
  against 0.556. In those cases a Rabi rate set directly now gives a much smaller physical drive,
  and detunings count from the new pair; the `power_to_rabi_*` helpers compensate for the
  normalization. Main states named by the user and default pairs above the threshold are
  unchanged. In a scan of the 60 predefined optical transitions (four polarizations, 0 to
  1000 V/cm) this affects 66 of 1440 builds, on P(2) F1'=1/2 F'=1, Q(2) F1'=3/2 F'=2, Q(3)
  F1'=5/2 F'=2 and 3, Q(4) F1'=7/2 F'=3 and 4, R(1) F1'=3/2 F'=2 and R(4) F1'=9/2 F'=4.
- Giving only one of `ground_mains` and `excited_mains` to `generate_transition_selectors`, or a
  selector with only one main state to the OBE builders, now raises a `ValueError`. A lone ground
  state used to be ignored without notice, and a lone excited state was combined with a default
  ground state picked for another excited state.
- A default main pair below 0.1 of the strongest coupling (ten times `weak_main_fraction`) now
  warns. The pair is kept unless it is below 1e-2, so no results change. This is the case for 273
  of the 1440 builds above. Naming the main states avoids it; `weak_main_fraction=0` silences it.

### Documentation

- State when `evolution_device="cuda"` helps `dense_eig`: on an RTX 5070 Ti it is slower than the
  default CPU path for scans and faster for repeated density matrices from one solved point.

## 0.4.6

Two new solvers, `dop853` and `dyson`, and a fix for optical couplings in
a static field with a y component. Defaults and constants are unchanged.

### Added

- `solver="dop853"`, an adaptive eighth-order explicit solver (Dormand-Prince 8(5,3)) for
  `solve_lindblad`, `solve_lindblad_batch` and the scan helpers, with the same options and outputs
  as `dopri5`. At the same tolerance it is usually 1.3 to 1.9x faster and more accurate, for static
  and smooth time-dependent drives. It is no faster for state cleanup 1 and about 10% slower for
  rotational cooling. The default stays `dopri5`. Not available for adjoint responses. See "DOP853
  solver" in `README_OBE_SOLVER.md`. Requires a rebuilt extension.
- `solver="dyson"` for time-dependent drives in `solve_lindblad`, `solve_lindblad_batch` and
  `grid_scan`. It tabulates propagators over steps of tens of nanoseconds, treats detunings and
  level splittings exactly, and shares each step between initial states with equal parameters. The
  step is chosen from `abstol + reltol` or fixed with `dyson_step`. Defaults are unchanged. See
  "Dyson-series solver" in `README_OBE_SOLVER.md` for timings and limits. Requires a rebuilt
  extension.
- Benchmark tables for the CPU and GPU solvers in `README.md`, with the hardware they were measured on.

### Fixed

- The package metadata lists the supported Python versions, 3.10 to 3.14. The badge in the README
  showed "missing" without them.
- Optical couplings are correct when a static electric or magnetic field has a y component, such
  as the Earth's field. The dipole elements count the y component of the polarization with the
  opposite sign, and the coupling builder only cancelled that for states with real amplitudes.
  Wrong were linear light with y mixed with x or z, and elliptical or circular light in a plane
  containing z: with x and z at a relative phase, the results were close to those for the
  opposite phase. In the Earth's field, circular x-z light changes the photon numbers of P(2)
  F1'=3/2 F'=1 by up to 2% of the peak.
  For light along x, y or z, linear light in the x-z plane and circular light in the x-y plane,
  the strength of every coupling was right and only relative phases between couplings change. In
  the Earth's field that is at most 0.2% of the peak for R(2) F1'=7/2 F'=4 at 10 mW, and 0.001%
  for P(2) F1'=3/2 F'=1 at 60 mW. Nothing changes without a static field along y, and branching
  ratios are the same.

### Performance

- `dense_eig` evaluates the exponential of each mode once per save time, and by multiplication
  when the save times are evenly spaced. With 801 save times, photon scans are 1.9x faster at 10
  levels, 1.7x at 17 and 1.1 to 1.25x at 26 to 29. Nothing changes from 38 levels up or with few
  save times. Results agree to rounding.

## 0.4.5

Correct state phases from `matrix_to_states`, and optional phase alignment in `reorder_evecs`. The
physics and constants are unchanged.

### Added

- `reorder_evecs(..., align_phases=True)` also makes the overlap of each eigenvector with its
  reference real and positive, for following eigenvectors through a sweep or in time. The
  default is `False`, which leaves the phases as they are.

### Fixed

- `hamiltonian.matrix_to_states` makes the largest amplitude of every state real and positive.
  For complex eigenvectors (an electric or magnetic field with x or y components) it doubled
  the phase instead of removing it. Only the overall phase of the returned states was wrong;
  populations, energies and eigenvectors with real amplitudes are unchanged.

## 0.4.4

Faster `dense_eig` scans, OBE builds and CUDA solves. The physics and constants are unchanged.

### Performance

- `CudaSolverOptions(density_reduction="auto")` is the new default; it was `False`. CUDA solves
  now skip density-matrix coordinates that stay exactly zero when that is expected to be faster:
  1.1 to 1.9x in double and 1.1 to 2.7x in single precision for the reduced cases at 512 to 1,024
  trajectories. Results agree to rounding. `False` restores the previous path, and `metadata` and
  chunk statistics report what was used.
- A CUDA session with density reduction keeps its workspace when new initial states stay inside
  the reachable set.
- `solver="dense_eig"` CPU scans now run in Rust on native threads instead of Python processes,
  using the LAPACK that SciPy ships. There is no process start-up and no main guard is needed.
  An 11-level scan of 40,401 points went from 20.7 to 0.4 s and a 29-level, 380-point scan from
  2.7 to 1.1 s. Results agree with the previous version to rounding, for every output.
  `threads` now counts threads and defaults to the logical CPU count;
  `solver_stats["backend"]` reports the path used.
- The process-based path remains for CUDA projection, `DenseLindbladSession` and extensions
  without the new routine. It solves small systems (at most 96 active coordinates) in stacks
  and sends several points to a worker at a time.
- OBE builds are 1.4 to 2.0x faster, with identical results. Field-independent Hamiltonian parts
  and matrix elements are kept in memory between builds, and repeated state searches, basis
  changes and deep copies are gone.

## 0.4.3

Includes the changes prepared as 0.4.2, which was not published. The B-state constants are
unchanged.

### Changed

- Use all seven Hoeft & Nair (1987) X rotational coefficients for 205TlF
  and 203TlF. Python and Rust include the signed sextic term. Rebuild
  native extensions and regenerate frequency-dependent caches. Use
  `x_rotational_constants(isotope, v)` for B, D, H in Hz. Changing the
  rotational isotope does not supply isotope-specific hyperfine constants.

### Fixed

- CUDA ODE solves no longer reject Hamiltonians whose diagonal has only
  rounding-level imaginary parts. This blocked the R(3) systems with
  "CUDA Hamiltonian diagonal is not real".
- Preserve explicit nanosecond samples with `save_start=False` in single,
  batch and grid solves. Only an exact start time is removed. Single and
  batch solves now share time normalization and statistics handling.
- The NIST TlF constants table URL (`.../Diatomic/Html/Tables/TlF.html`) returns 404. The
  references in `constants.py` now cite its Wayback Machine snapshot (2026-01-09) plus the live
  NIST TlF entry page and line list.
- AGENTS.md dated the B-state Zeeman sign fix to after 0.4.1. It shipped in 0.4.1.
- Examples: repair notebooks and scripts that no longer ran. The rotational cooling scans used
  `reltol=1e-3`, which overestimated the population left outside J=0 by about 3x; they now use
  `reltol=1e-6`. Examples whose results changed between runs because of the 1e-5 G default field
  now use 1e-3 or 1e-2 G. Several constant-drive examples use `solver="dense_eig"`.

### Performance

- `simd_lanes` now also groups detuning scans on the CPU, in `parameter_scan`,
  `grid_scan` and `parameter_batch`. Off by default. With four lanes and
  `density_reduction="on"` it was 1.2 to 1.5x faster on 17 to 38 levels.
  `simd_lanes="auto"` groups only when that is expected to be faster.
- Add `CudaSolverOptions(coupling_precision="single")`, off by default. It
  evaluates the laser and microwave coupling products of the coherences in
  FP32 and keeps everything else in FP64. On an RTX 5070 Ti it was 1.5 to 2.5x
  faster with density reduction for 38 to 70 levels, and slower for 10 to 17
  levels. See the [solver guide](README_OBE_SOLVER.md#single-precision-couplings-on-cuda).
- Enable optional block reduction inside shared-drive SIMD groups with
  `density_reduction="on"` and `simd_lanes=2`, `4` or `8`. Grouped solves
  still use full coordinates by default. Incompatible initial coherences
  raise an error identifying the trajectory.

- Vectorize adaptive DOPRI5 and Tsit5 stage arithmetic and single-trajectory
  error estimation on AVX2, with a scalar fallback.
- Automatically skip disconnected density blocks in eligible independent
  AVX2/FMA solves. Use `density_reduction="off"` to compare the full path
  or `"on"` to require blocks. See the [solver guide](README_OBE_SOLVER.md#adaptive-cpu-density-reduction).
- Share packed initial states across static dense grid points, expand CUDA
  inputs by device batch, and cache line-specific field interpolation.

- Reuse symbolic rotating-frame diagonals across compatible OBE builds.
  Each build recomputes the coupling graph, numerical energies and amplitudes.
- Use precompiled AVX2/FMA commutator rows for 10, 17, 26, 29, 38, 40, 49 and
  70 levels in the default packed CPU path. Other sizes use dynamic widths.
  Rebuild the Rust extension when updating a source checkout.
- Add optional `simd_lanes=2`, `4` or `8` to `solve_lindblad_batch` and
  `initial_condition_scan` for shared-parameter CPU DOPRI5 and Tsit5 solves
  on AVX2/FMA. The default remains independent stepping (`simd_lanes=1`).
- Add `CudaLindbladSession(prepared)` and the `cuda_session=` argument for
  repeated fixed-step CUDA ODE solves and scans. Compatible calls reuse
  device buffers and captured graphs. Results report workspace hits and
  builds in metadata. See the [examples](README.md#lindblad-solver-performance-options)
  and [paired benchmarks](benchmarks/performance_investigation_042/implementation.md).

### Packaging

- Releases include a source archive as well as wheels, and every wheel is installed and
  checked before publishing. The Windows debug symbol file is no longer tracked.

## 0.4.1

### Added

- `hamiltonian.field_matrices_X` / `field_matrices_B`, `transitions.build_optical_field_grid`,
  `utils.plotting.calculate_transition_level_structure` and `plot_transition_level_diagram`
  take molecular constants (`constants=` for the matrix builders, `X_constants=` /
  `B_constants=` for the others), as the Hamiltonian and OBE builders already did. Defaults
  are the library constants, so existing calls are unchanged. A field grid records the
  values that differ from the library in its `parameters`, builds its save/load physics
  fingerprint with them, and `TransitionFieldGrid.load(expected=...)` can require them.
- `tests/hamiltonian/test_B_literature.py`: the zero-field B Hamiltonian against
  published numbers. Λ-doublet splittings and g_F (sign and magnitude, Rust and Python
  builders) for J̃ = 1 and 2 against Meijer & Sartakov Table 2, and the J̃ = 1 hyperfine
  and Λ-doublet splittings against the measurements of Clayburn et al. (PRA 102, 052802)
  Table I.
- Rust builder for the B Hamiltonian in the parity basis,
  `generate_coupled_hamiltonian_B_parity_py` (`generate_coupled_hamiltonian_b_parity` in
  `rust/src/generate_hamiltonian.rs`). It expands every parity state into its two signed-Omega
  components, builds the twelve Omega-basis matrices with the existing operators and forms
  each parity-basis element as a signed sum of four of their elements. It raises
  `ValueError` for states without a parity, with Omega = 0, or outside the B state.
- `couplings.utils_compact.CollapseOperators` and `compact_collapse_operators`: collapse
  operators held as (row, column, value) triples, and compaction on that form.

### Fixed

- The coupled-basis docs said `F1 = J + I_F`, `F = F1 + I_Tl`. The Hamiltonians couple the Tl
  spin first in both X and B: `CoupledBasisState.I1` is the spin the X `c1` (126 kHz) and the B
  `h1_Tl` terms act on, and X `Hc1` is exactly diagonal in F1 while `Hc2` is not. The
  `generate_coupled_states_*` docstring, AGENTS.md and an example report now say
  `F1 = J + I_Tl`, `F = F1 + I_F`, and the generators pass `I_Tl` as `I1`. Both spins are 1/2,
  so no state, label or number changes.
- The B-state Zeeman Hamiltonian had the wrong overall sign. `mu_p` used a body-frame
  moment of `+gL·Ω·μ_B`; the electronic moment is antiparallel to the angular momentum,
  so it is `-gL·Ω·μ_B` and `H_Z = +gL μ_B B·L`. Magnitudes were right, but every B-state
  level moved the wrong way in a magnetic field: g_F of J̃ = 1, F₁ = 1/2, F = 1 came out
  as -0.32 where Meijer & Sartakov (PRA 101, 042506) give +0.32. Fixed in
  `B_coupled_Omega/zeeman.py`, `B_coupled.py` and `rust/src/b_coupled.rs`; `HZx`, `HZy`
  and `HZz` all change sign. The X-state Zeeman term was already correct.
  - Effect: equivalent, to within the kHz/G X-state nuclear Zeeman effect, to reversing
    the magnetic field. Results with linearly polarized light are unchanged. With
    circular or elliptical light in a magnetic field, the σ⁺ and σ⁻ components swap
    sides: up to 0.45 MHz/G (J̃ = 1) or 0.60 MHz/G (J̃ = 2, F₁ = 3/2, F = 1).
  - Which sublevels a polarization drives was and is correct.
  - Cached or pickled B Hamiltonians and `.npz` results computed with a nonzero magnetic
    field are stale. Rebuild the Rust extension (`python -m maturin develop --release`);
    an old `.pyd` still has the old sign.
  - Test references follow: `tests/hamiltonian/B_reduced_parity.pkl` and
    `H_reduced_total.pkl` are regenerated (the old files are reproduced exactly by
    `BConstants(gL=-1)`, so the sign is the only difference), and the hard-coded Zeeman
    offsets at the `B = 1e-5 G` placeholder in `tests/lindblad/test_generate_hamiltonian.py`
    and the g-factors in `tests/hamiltonian/test_hamiltonian.py` change sign.

### Performance

- `generate_coupled_hamiltonian_B` no longer evaluates parity-basis states (`P` set) in a
  pure-Python loop; only the Omega basis used Rust before. It now calls the Rust parity
  builder, falls back to Rust Omega-basis matrices plus a sparse transform in Python for an
  extension built before the builder existed, and only without any extension to the old
  loop. J = 1-3 with both parities (120 states) goes from 388 to 2 ms, J = 1-4 (192) from
  734 to 2.5 ms; J = 1-11 (1144) takes 70 ms. The Rust builder and the Python transform
  give identical matrices; both agree with the old loop to 1e-15 relative and keep its
  exact zeros (parity-forbidden elements). `field_matrices_B` and
  `build_optical_field_grid` inherit this: the ground `J <= 8`, 0-300 V/cm grid builds in
  about 4 s instead of about 30 s.
- OBE builds (`generate_OBE_system_transitions`) are 2-6x faster, with `H_symbolic`, the
  collapse matrices and `H_int` bitwise identical to before on four representative systems:
  0.97 -> 0.26 s (P2 F1'=3/2 F'=1, compact, opposite parity retained, 29 levels),
  3.00 -> 0.52 s (R2 F1'=7/2 F'=3 with polarization switching, 31 levels), 1.59 -> 0.35 s
  (P2 plus two microwave transitions, 67 levels) and 0.26 -> 0.11 s (Q1, 45 levels).
  The individual changes:
  - Rotating-frame substitutions visit only the matrix entries that contain the symbol
    being replaced and convert the replacement values to SymPy once. `Matrix.subs`
    re-converted every level energy for every nonzero entry.
  - The rotation frequencies come from a walk over the coupling graph instead of
    `sympy.solve`; a closed loop of couplings with inconsistent frequencies still goes to
    the solver.
  - The expand, substitution and compaction loops over the symbolic Hamiltonian iterate
    its nonzero entries, and compaction rebuilds the matrix once instead of deleting one
    row and column per compacted state.
  - Branching ratios accumulate the three Cartesian polarizations in one pass per state
    pair, skip pairs the E1 selection rules make exactly zero, and reduce each ground
    state once per call to `collapse_matrices` instead of once per excited state.
  - Collapse-operator compaction works on (row, column, value) triples instead of dense
    `(n_operators, n, n)` arrays.
  - `State.transform_to_parity_basis` / `transform_to_omega_basis` accumulate in a single
    ordered mapping instead of rebuilding the state for every component, and cache the
    expansion of each basis state.
  - `State.largest` takes a maximum instead of sorting a copy of the state, and
    `State.__eq__` uses one dictionary lookup per component and a scalar closeness test
    in place of a nested scan with `np.allclose`.

- `prepare_lindblad_problem` with the decomposed Hamiltonian representation no longer runs
  `sympy.simplify` on entries that are polynomials in their symbols, or on terms that are
  products of symbols; expanding them gives the same result. Lowering the 29-level P2
  system goes from 199 to 4 ms (preparation as a whole from 0.23 s to 10 ms), the 67-level
  rotational-cooling system from 744 to 56 ms. Other entries still take the general
  route. The lowered problem is identical on eight systems, including ones with
  non-polynomial entries.

- `dense_eig` worker processes now start concurrently. The prepared-problem payload
  (about 1 MB) was passed as a pool initializer argument, which under the spawn start
  method made the parent wait for each worker to finish importing the package before it
  could start the next: about 1.4 s per worker, 11.8 s for 8 workers. The payload now
  goes through a temporary file that is removed when the pool shuts down (or, for a
  `DenseLindbladSession`, once every worker has loaded it), and 8 workers start in
  about 1.5 s. A 380-point `dense_eig` grid scan with `parallel=True` goes from 12.7 to
  2.2 s and a 32-point one from 10.3 to 1.6 s. Results are unchanged.
- `import centrex_tlf` takes about 1.0 s instead of 1.4 s. pandas is imported inside the
  DataFrame helpers that use it (`generate_br_dataframe`, `generate_coupling_dataframe`),
  and `centrex_tlf.utils.plotting` (and with it matplotlib) is loaded on first attribute
  access. `utils.plotting`, `from centrex_tlf.utils import plotting` and the plotting
  names on `centrex_tlf.utils` all still work.

- `hamiltonian.threej_f` and `sixj_f` evaluate a symbol in Rust the first time it is
  needed, instead of with sympy, when every angular momentum is at most 40
  (`hamiltonian.wigner.RUST_MAX_J`). The cache in front is unchanged, so only first
  evaluations are affected: 1.6 instead of 156 microseconds per distinct symbol, which
  takes a first OBE build in a fresh process from 0.29 to 0.22 s. Above J = 40, without
  the extension, or for a symbol Rust refuses, sympy is used as before.

- The `H(E, B)` functions from `generate_uncoupled_hamiltonian_X_function` and
  `generate_coupled_hamiltonian_B_function` skip field components that are exactly zero
  and accumulate in place, and the B function sums its six field-independent terms once
  when it is created instead of on every call. With fields along z, a call goes from 18
  to 7 microseconds for X (64 states) and from 74 to 18 for B (120 states); with all six
  components nonzero, X is unchanged and B goes from 78 to 45. Results are identical.
  This matters to code that evaluates `H(E, B)` at every time step, such as the
  `centrex-state-prep` simulator.

### Changed

- `State.remove_small_components` compares with the built-in `abs` instead of `np.abs`. A
  component whose amplitude is within one rounding step of the tolerance could in
  principle be kept or dropped differently.
- Wigner symbols with all angular momenta up to 40 now come from the Rust
  implementation, so they differ from sympy's values in the last digit (5e-16 relative
  up to J = 20, 5e-15 at J = 40). Everything built from the Python wrappers moves by the
  same amount: dipole matrix elements, branching ratios, collapse matrices and the
  off-diagonal elements of `H_symbolic` changed by at most 5e-16 relative on four test
  systems, and field-grid strengths by 1.2e-15. `H_int`, level energies and purities are
  bitwise unchanged; the X and B Hamiltonians already used Rust's Wigner code.
- The function returned by `generate_coupled_hamiltonian_B_function` captures the sum of
  the field-independent B terms when it is created. Changing those matrices on the
  Hamiltonian object afterwards no longer affects an existing function; build a new one.
- `generate_unitary_transformation_matrix` returns the identity for a Hamiltonian without
  couplings instead of failing inside the solver.

### Documentation

- `BConstants`: the constants are those of Meijer & Sartakov, PRA 101, 042506 (2020),
  Table 1, now cited with the fit uncertainties and the accuracy of the model (2-4 MHz
  for J̃ = 1 against direct measurement, about 8 MHz for J′ ≥ 2). The sign of `H_const`
  is no longer described as unresolved: -8.1(6)e-8 MHz is the fitted value of Norrgard
  et al. (2017) and the unsigned entry in the 2020 table is a dropped sign.
- `B_coupled_Omega/stark.py` quoted the X-state dipole (4.22 D) for the B state; it is
  2.28 D.
- `couplings/polarization.py` defines σ⁺/σ⁻ by the ΔmF they drive and states the vector
  convention, in place of "left"/"right" circular.
- The AGENTS.md recipe and performance defaults no longer pass
  `execution_mode="expanded_sparse"` to CPU solves. The packed D+S+U kernel has been the
  default since 0.3.1 and is 1.4-1.5x faster on the recipe, with photon numbers agreeing
  to 2e-15. The same argument is removed from the CPU solves in 16 notebooks and
  `obe_solve_speed_benchmark.py` under `examples/lindblad/`; their stored outputs are
  untouched. `p2_f1_3o2_f1_mf_scan.ipynb` keeps it, because it records the mode in its
  committed cache, and `rotational_cooling_old_setup.py` keeps it for its CUDA solve.

- AGENTS.md now recommends `solver="dense_eig"` for static drives. On the recipe's
  380-point detuning scan it takes 2.7 s with `parallel=True` and 8 s on one core,
  against 30 s for `dopri5` on 16 logical cores, with photon numbers agreeing to 1.5e-11.
  The notes also record why the explicit solvers are slow there (the step is limited by
  stability, not accuracy: about 46 000 steps per trajectory at `reltol=1e-7` and `1e-4`
  alike) and when `parallel=True` pays for `dense_eig` (above roughly 150 points).
- `benchmarks/RUST_IMPLICIT_SOLVER_PLAN.md`: an investigation of an implicit Rust solver
  for time-dependent drives, with prototype measurements. Outcome: not recommended; on
  multipass Gaussian profiles with sinusoidal polarization switching it does not beat
  `dopri5`.
- Corrected B-state docstrings and comments (no code changes): the state is B³Π₁ with
  Ω = ±1 components, not ²Π₁/₂; Λ-doubling is diagonal in parity and couples Ω = +1 and
  −1; the Tl term `H_c_Tl` is nuclear spin-rotation, not an electric quadrupole
  interaction (Tl has spin 1/2); the hyperfine terms are parameterized by `h1_Tl` and
  `h1_F`; the Zeeman notes describe the isolated Σ = 0 model. `BConstants.H_const` now
  documents the unresolved sign discrepancy between the 2017 fit (−8.1e-8 MHz, used
  here) and the 2020 table, and the dipole moment cites Clayburn et al. (2020).

## 0.4.0

### Added

- `centrex_tlf.hamiltonian.tracking` (re-exported from `centrex_tlf.hamiltonian`):
  `field_matrices_X` / `field_matrices_B` give a basis with its field-free, Stark and
  Zeeman matrices in Hz, and `track_levels` follows every level adiabatically from zero
  field per mF block, returning energies, eigenvectors, zero-field parents and purities.
- `centrex_tlf.transitions.field_grid`: `TransitionFieldGrid`, an adaptive grid of
  transition components versus electric field (frequency, dressed `|d_q|^2`, parents,
  purities, avoided-crossing flags) with `at`, `components`, `strength`, `save` and `load`,
  and `build_optical_field_grid` for X -> B lines with `OpticalTransition` labels and
  absolute UV frequencies.

### Changed

- `utils.plotting.calculate_transition_level_structure` now runs on
  `hamiltonian.track_levels`; its results are unchanged.

## 0.3.2

### Performance

- Automatically select bounded prepared-sparsity FP64 FMA CUDA kernels for
  eligible single-component Tsit5 batches, with fused next-stage updates and
  reuse of provably stage-invariant diagonals.
- Use explicit FP64 FMA accumulation by default in all four generic CUDA
  Lindblad commutator paths, preserving precision, matrix support and timesteps.
  Matched cleanup-1 benchmarks on an RTX 5070 Ti reduced solver wall time by
  19-23%; full-flight density comparisons agree within 5e-15.

## 0.3.1

### Performance

- Make the full D+S+U RHS the default for CPU Rust ODE solves and scans. The
  automatic CPU kernel selection remains enabled; CUDA and `dense_eig` defaults
  are unchanged.

## 0.3.0

### Added

- Optional CuPy CUDA fixed-step Lindblad solvers (`fixed_tsit5` and `fixed_ck54`),
  with batched evolution, CUDA graphs, switching-boundary clipping, and independent
  full-density snapshots. Install the `cuda` or `cuda13` extra. Fixed-step accuracy
  is controlled by timestep validation, not ODE tolerances.
- Opt-in exact density-coordinate reduction and reusable periodic full-density
  propagators for compatible CUDA problems.
- Native adjoint observable responses and full-density batch outputs.
- Automatic CUDA coefficient caching and Hamiltonian component sharing, with
  independent opt-out controls and conservative fallbacks. A matched 1024-trajectory
  varying-height cleanup scan improved from 127.6 to 74.7 seconds (1.71 times faster);
  this additional sharing did not substantially accelerate the tested RC fixture.

### Performance

- Optimize native CPU Hamiltonian assembly, decay updates, output packing, and
  SIMD/FMA kernels, retaining explicit kernel selection and portable fallbacks.
- Reuse static dense projections and vectorize full-density reconstruction.
- Document matched solver benchmarks and density/coherence accuracy checks.

### Fixed

- Use the experimental TlF optical reference, 1103.435082708 THz, for Doppler
  defaults, while retaining explicit frequency overrides.
- Preserve mF sectors in exact-zero-field diagonalization to avoid arbitrary
  mixing within degenerate subspaces.

### Documentation

- Expand CUDA setup, solver controls, performance evidence, and validation guidance.
- Improve transition-diagram energy axes, overlap stacking, and paired level tables.

## 0.2.10

### Added

- Python 3.14 in the Linux and Windows test matrix and Linux, macOS, and
  Windows wheel builds.

### Fixed

- Hamiltonian state compaction accepts imaginary diagonal residuals within
  floating-point roundoff and uses the real mean energy. Significant imaginary
  energies still raise an error. The tolerance scales with the full numeric
  diagonal spectrum to account for large energy origins.

### Documentation

- Clarify that raw Hamiltonian dataclass matrices use Hz, while generated
  Hamiltonian functions and downstream OBE calculations use rad/s.

## 0.2.9

### Added

- `solver="dense_eig"` for time-independent Lindblad problems, with shared
  eigendecomposition across initial populations, analytic cumulative photon
  integrals, and full density-matrix reconstruction.
- `DenseLindbladSession` reuses CPU worker processes and prepared plans across
  repeated scans. CPU workers default to physical cores with one BLAS thread each.
- Optional `evolution_device="cuda"` evaluates observable projections using
  PyTorch after CPU eigendecomposition; install the `gpu` extra to enable it.
- Static-model validation rejects time-dependent parameters and unsupported
  solver options. Conditioning and residual checks reject unreliable spectral
  factorizations with guidance to use an ODE solver.

### Performance

- The R(2) F'=4 validation scan (four independent populations, two powers,
  three polarizations, 901 detunings, and 1401 sample times) completed in
  13 min 57 s versus 9 h 45 min with the existing ODE solver on an eight-core
  Ryzen 7 9800X3D with optional RTX 5070 Ti projection, about 42 times faster.
  Maximum cumulative-photon discrepancy was 3.42e-10. Speedup depends on the
  model and output; existing ODE defaults remain unchanged.

## 0.2.8

### Fixed

- X-state Hamiltonian construction now pads the retained parent-J range by two
  rotational levels on each side, clipped at J=0. This restores omitted lower-J
  Stark mixing without adding those states to the retained OBE system. Explicit
  construction bounds override each side independently and must cover every
  requested parent J and respect the electronic state's physical lower limit.
- Excited-state matching uses one-to-one assignment in the Omega-to-parity path,
  preventing duplicate retained eigenstates at transverse electric fields.
- Custom `H_func_X`, `H_func_B`, and `transform` arguments are honored by the
  transition-based OBE builder. Custom B physics participates in ground-level
  discovery as well as final construction. Hamiltonian dimensions, finite values,
  Hermiticity, and square/unitary X transforms are validated before diagonalization.
- Microwave-only OBE construction supports empty excited-state and decay blocks;
  automatic compaction retains both driven X-state rotational manifolds.
- Additional decay-channel indices remain aligned through level insertion and
  compaction, including the full internal Hamiltonian and reference transform.
- `normalize_pol` is honored for automatic main-pair selection.
- Spontaneous-emission branching ratios sum squared dipole amplitudes over three
  orthogonal polarizations instead of using a coherent fake unpolarized vector.
  This restores rotational invariance for mF-mixed states and corrects the
  resulting collapse-operator population rates. A nonempty final-state list with
  zero total dipole strength now raises `ValueError` rather than returning NaNs.

### Compatibility notes

- Rebuild cached Hamiltonians, OBE systems, and prepared problems. Missing lower-J
  mixing can materially change ground-state energies and individual couplings at
  experimental electric fields; corrected decay branching can change optical
  pumping in tilted magnetic fields. These are correctness fixes, not an API redesign.
- Custom Hamiltonian callbacks return rad/s matrices in the full construction
  basis, with matching explicit J bounds and the package's basis ordering.
- Unique one-shot matching does not replace adiabatic tracking at strong or
  reoriented fields; check rotational-basis convergence at large electric fields.

## 0.2.5

### Fixed

- **`sawtooth_wave` was offset by exactly half a period, in both backends.** Julia's
  `Waveforms.sawtoothwave` is zero-centred (`rem2pi(x, RoundNearest)/π`, range (−π, π]);
  the Python and Rust ports replaced it with a floor-based `% 1.0` / `rem_euclid(1.0)`
  while keeping Julia's `− π`, applying the half-period shift twice. Consequence:
  `phase=0` started halfway up the ramp and each period's discontinuity fell mid-period.
  Anything driven by `sawtooth_wave` changes numerically. The bug survived because the
  test suite only compared Python against Rust, and both were wrong identically; both
  waveforms are now pinned against transcribed Julia references across many periods and
  both signs of `t`. `square_wave` was checked the same way and is correct.
- A single validity flag in the Rust `RhsWorkspace` guarded three disjoint Hamiltonian
  caches, so interleaving the complex-matrix RHS (`rhs_matrix_py`, `rhs_split_py`,
  `jacobian_split_sparse_py`) with the packed RHS on one evaluator made the second one
  read an empty cache and raise `expanded RHS expected N cached term values, got 0`.
  Both orders were affected, and only for time-independent plans. Not reachable through
  `solve_lindblad`/`grid_scan`, which only use the packed path. The flag now records
  *which* cache is valid.
- `HELPER_FUNCTION_NAMES` was a plain inversion of `HELPER_FUNCTION_IDS`, so for an ID
  shared by two names whichever was declared last won. Aliases are now declared in the
  new `HELPER_FUNCTION_ALIASES` and skipped when inverting, so the canonical name wins
  deterministically. No behaviour change today — both names resolved to the same callable.

### Changed

- Requesting `execution_mode="expanded_sparse"` (or any `experimental_expanded_sparse_*`
  variant) against a problem prepared with `hamiltonian_representation="entrywise"` now
  raises a `ValueError` from `solve_lindblad`, `solve_lindblad_batch` and `grid_scan`
  instead of failing at the first RHS call, mid-solve. Same incompatibility, reported at
  setup with a message naming the fix. `backend="python"` is unaffected: its reference
  path maps every non-`"reference"` mode onto the structured RHS.
- The exact Jacobian used by the SciPy stiff solvers (`solver="scipy_bdf"` /
  `"scipy_radau"` with `jacobian="exact"`) is now transcribed directly from the sparse
  Liouvillian instead of being recovered by probing one basis vector at a time. Results
  are bitwise identical; the build is 133-3691x faster (154-state system: 822 ms -> 1.1 ms),
  taking a stiff solve of the 65-state system from 31.1 ms to 7.4 ms. Problems prepared
  with `hamiltonian_representation="entrywise"` keep the probe automatically.
  `jacobian_packed_sparse_py` gained a `method` argument (`"auto"`, `"analytic"`,
  `"probe"`) for anyone who needs to pin one path.
- `hamiltonian.B_uncoupled.HZx` and `HZy` raise `NotImplementedError` instead of silently
  returning the input state unchanged. Use the coupled-basis `B_coupled.HZx`/`HZy`.

### Performance

- Setup-path loops no longer redo loop-invariant work. `generate_ED_ME_mixed_state`
  transforms its mixed (field-dressed) arguments to the Omega basis on every call, and its
  callers invoke it from nested loops in which one argument is loop-invariant; the
  transform is now hoisted at both live call sites (`hamiltonian.reduced_hamiltonian`'s
  `minimum_coupling` discovery loop and `couplings.calculate_br`) via the new
  `hamiltonian.to_omega_basis`. Omega-basis transforms per build drop 1231 -> 21,
  4733 -> 57 and 1051 -> 21 across three representative systems, taking full OBE builds
  from 0.784 to 0.633 s, 3.372 to 2.683 s and 0.610 to 0.502 s (**1.22-1.26x**, on the path
  of *every* OBE build). Results are bitwise identical, not merely close. Note this is not
  a caching change: `ED_ME_coupled` and friends were already `lru_cache`d.
- `prepare_lindblad_safe_compact_interpolated_model` rebuilt every patch a second time
  purely to recover its transition frequency, after `prepare_interpolated_effective_model`
  had already built them. The frequency is now carried on the prepared model as
  `patch_transition_frequencies`, computed during preparation. **1.5-1.6x** on that entry
  point, scaling with the number of field points.
- `_generate_coupling_matrix_python` indexed `QN` with `QN.index()` per state — a linear
  scan whose every comparison is an `O(k^2)` `State.__eq__` with a per-amplitude
  `np.allclose`. Now an identity-keyed map with an equality-scan fallback. This is the
  Rust fallback path; `generate_coupling_matrix` uses the extension when available.

### Removed

- The duplicate, unweighted definition of `utils.population.generate_uniform_population_state_indices`.
  The module defined it twice and listed it twice in `__all__`; the second definition
  shadowed the first, so the surviving one — which takes `weights=` and handles NumPy
  arrays — is the one that was already in use. Defensive
  `inspect.signature(...)` guards in notebooks are no longer needed.

## 0.2.4

Molecular and fundamental constants are now sourced explicitly and derived rather than
hard-coded, and `utils.plotting` gains a field-dressed X→B level diagram for a single
optical transition. The X rotational energies change as a result: `B_rot` moves by
24.15 kHz and X gains a quartic centrifugal-distortion term, so Hamiltonians cached before
this release are stale.

### Compatibility notes

- **X rotational energies changed; cached or pickled X Hamiltonians are stale.** `B_rot`
  and `D_rot` now derive from the NIST Dunham coefficients rather than from a
  rigid-rotor `B_e - α_e/2`: `B0_X = Y01 + Y11/2 + Y21/4` ≈ 6.667355 GHz (a 24.15 kHz
  move) and `D0_X = -Y02` ≈ 5.84 kHz, with X now carrying the quartic term
  `-D_rot·[J(J+1)]²`. The net level shift is +24.9 kHz in J=1, −65.3 kHz in J=2 and
  −551.2 kHz in J=3 — enough to move a line position, not enough to look broken.
  Anything rebuilt from a `.pkl` or from an `@lru_cache` populated before this release
  will silently disagree with a fresh build; regenerate rather than reuse. Both constants
  stay derived from `Y01_X`/`Y11_X`/`Y21_X`/`Y02_X` — do not hard-code them separately.
- `collapse_matrices()` takes `decay_rate=` (the population decay rate Γ = 1/τ, s⁻¹)
  instead of `gamma=`. The old keyword still works and emits a `DeprecationWarning`;
  passing both raises.

### Added

- `utils.plotting.plot_transition_level_diagram` and
  `utils.plotting.calculate_transition_level_structure`: a field-dressed X→B diagram for
  one optical transition. Every level is drawn as a bar segmented by its zero-field parent
  character — hyperfine `(F1, F)` parents in X, the two Λ-doublet parity parents in B —
  so Stark mixing is visible directly. Levels are matched to parents by adiabatic tracking
  from zero field, so the labels stay correct above the fields where one-shot matching
  breaks. `E` (V/cm) and `B` (Gauss) are both along z, so mF stays good and the
  calculation runs per mF block. Cross-checked against an independent hand-rolled
  calculation in `tests/utils/test_level_diagram.py`.
- `tests/test_constants.py::test_rust_constants_match_scipy_derived_python`, which pins the
  frozen literals in `rust/src/constants.rs` to the scipy-derived Python values. A CODATA
  revision in a newer SciPy now fails loudly instead of silently desynchronising the two
  backends.

### Changed

- Fundamental constants come from `scipy.constants` instead of being inlined, and Γ is
  derived from the measured B³Π₁(v'=0) lifetime `B_LIFETIME` = 99(9) ns
  (Γ = 1/τ ≈ 1.0101e7 s⁻¹, Γ/(2π) ≈ 1.608 MHz) rather than hard-coded.
- `rust/src/constants.rs` mirrors the same derivations, and the X→B transition dipole is a
  named `ED_XTB` constant rather than three inlined literals in `eval.rs`.
- The golden Hamiltonian pickles under `tests/hamiltonian/` were regenerated to match the
  new X rotational model.

## 0.2.3

State identification now warns about assignments that are genuinely ambiguous instead of
about state labels that are merely impure, and `reorder_evecs` orders eigenvectors with an
optimal assignment rather than a greedy per-eigenvector argmax. Automatic main-state
selection no longer prefers a weak mF = 0 pair over a much stronger one.

### Compatibility notes

- `find_exact_states_indices` and `find_exact_states` no longer warn on low overlap by
  default: `overlap_threshold` now defaults to `None`. Pass `overlap_threshold=0.5` to
  restore the previous behaviour. The old check measured label purity, which ordinary
  Stark mixing drives below 0.5 (every X state above roughly 400 V/cm, every B state by
  100 V/cm when both Lambda-doublet partners are retained) while the returned assignment
  stays exact — verified against adiabatic continuation from zero field.
- Returned indices are unchanged; only the warning behaviour and the eigenvector ordering
  in strongly mixed cases differ.

### Added

- `margin_threshold` (default 0.02) on `find_exact_states_indices` and
  `find_exact_states`. It is the last parameter of both signatures, so existing
  positional calls keep their meaning. It warns when the gap between the best and second-best overlap is
  small or negative, which is the condition under which a label can land on the wrong
  eigenvector. The warning names the competing eigenstate and its overlap. The default is
  chosen so the warning stays silent wherever single-shot matching is actually correct, in
  X to 10 kV/cm and in B to 200 V/cm; a larger threshold produces false alarms on ordinary
  builds (a J′=2 F₁=3/2 F=2 target at 171.6 V/cm flags at 0.12). It is a sufficient, not a
  necessary, signal: above ~10 kV/cm in X or ~500 V/cm in B with both parities retained,
  single-shot matching is unreliable regardless of the margin and states should be tracked
  adiabatically.

### Fixed

- `reorder_evecs` matches eigenvectors to the reference with `linear_sum_assignment`
  instead of `argsort(argmax(...))`. The greedy version had no uniqueness guarantee: once
  two eigenvectors claimed the same reference column it returned a silently arbitrary
  ordering. Output is identical wherever the greedy result was well defined; in X, J=0-3
  at 20 kV/cm the total overlap with the reference improves from 26.20 to 44.56. The
  change costs about 0.5 ms per OBE build. When `V_ref` has fewer columns than `V_in` the
  unmatched eigenvectors are appended in their original order, so the output still holds
  every eigenvector as it did before.
- The field-mixed fallback in `select_main_states_indices_coupling` preferred an mF = 0
  ground state unconditionally, so it could return a pair far weaker than the strongest
  available — contradicting its own docstring. `main_coupling` divides the whole coupling
  matrix, so that silently scales up every Rabi rate for workflows that set `Ω` directly,
  and the weak pair can sit above `weak_main_fraction` and escape the warning. Measured on
  the repository's own fallback test case (X J=2 F₁=5/2 F=3 to B J=1 F₁=3/2 F=1 at
  200 V/cm), the selected pair was 20% of the strongest, a 5x inflation. The preference now
  applies only while the mF = 0 pair stays within `mF0_preference_fraction` (default 0.5)
  of the strongest coupling. Pass `mF0_preference_fraction=0.0` for the previous behaviour.
  Pass 1, which handles every bare-allowed case, is unchanged.
- The weak-`main_coupling` warning compared `|ME_main|`, evaluated for `pol_main`, against
  the largest element of *any* polarization's coupling matrix, and derived its "has been
  pruned" claim from that same cross-polarization threshold. It now uses the matrix built
  with `pol_main` when one is present. Its closing sentence also claimed the requested
  power would map to a larger Rabi rate than intended, which is wrong for the
  `power_to_rabi_*` helpers, where the normalization cancels.

## 0.2.2

Transition validity during OBE setup is now decided by the mixed-state dipole matrix
element rather than by applying the E1 selection rules to bare state labels. In an
electric or magnetic field the eigenstates are superpositions, so nominally forbidden
pairs can be genuinely driveable; previously such a system could not be built at all.

### Compatibility notes

- `check_transitions_allowed` is no longer called during OBE setup and is deprecated.
  It applied the selection rules to `state.largest`, which cannot see field mixing. The
  rules are still consulted, but only to explain why a matrix element vanished.
- A transition is rejected only when the mixed-state matrix element between the
  field-dressed main states is zero. At zero field P, F and mF remain good quantum
  numbers, so rule-violating elements vanish identically and the numeric test reproduces
  the previous rule-based behaviour exactly.
- Results for existing builds are unchanged. The canonical `P2_F1_3o2_F1` system at
  200 V/cm keeps its level count and `main_coupling` to twelve significant digits, and
  automatic main-state selection returns the same pair as before at every field.

### Added

- `generate_coupling_field` warns when `main_coupling` falls below `weak_main_fraction`
  (default 1e-2) of the strongest element in the coupling matrix. `main_coupling`
  normalizes the whole matrix, so a weakly coupled main pair silently inflates every
  Rabi rate. The warning also reports when the main element has been pruned outright.
- `select_main_states_indices_coupling` selects the main pair from mixed-state matrix
  elements. It prefers bare-allowed pairs, falling back to the strongest field-mixed
  coupling only when no bare-allowed pair exists.

## 0.2.1

This release substantially reduces Lindblad setup time and improves Rust batch and
grid throughput while preserving numerical results for existing population-based
workflows.

### Compatibility notes

- `OBESystem` is now a regular class rather than a dataclass. Code using
  `dataclasses.fields`, `dataclasses.asdict`, or generated dataclass equality must
  migrate to direct attribute access.
- `OBESystem.system` and `OBESystem.dissipator` are now lazy cached properties.
  Accessing either property materializes the corresponding symbolic matrix.
- The `method` argument accepted by the OBE setup helpers is deprecated and no
  longer controls symbolic construction. Explicitly passing `"expanded"` or
  `"matrix"` emits `DeprecationWarning`; omit the argument instead.
- Multi-entry collapse operators now use the complete Lindblad jump term. Results
  can change where the previous `fast=True` path incorrectly used only the first
  nonzero entry.
- `apply_per_level_rotating_frame` is opt-in. Populations and population-weighted
  integrals are frame invariant, while off-diagonal coherences are returned in the
  rotated frame.

### Performance

- Build B-state Hamiltonians once and reuse them across transition discovery and
  final reduced-system construction.
- Build symbolic systems and dissipators only when consumers request them.
- Reuse Rust batch workers and optimize packed sparse RHS evaluation.
