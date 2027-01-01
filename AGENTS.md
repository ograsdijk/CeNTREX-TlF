# AGENTS.md — working in `centrex-tlf`

Orientation for coding agents. Read this before exploring the package; it should be enough to set
up most simulations without reading the source. For depth see `README.md` (states, Hamiltonians,
couplings) and `README_OBE_SOLVER.md` (solver selection, output modes, runtime parameters).

## What this repo is

`centrex-tlf` generates the thallium fluoride (TlF) states, Hamiltonians, transitions, couplings
and Lindblad / optical-Bloch equations used by **CeNTREX** — a cryogenic molecular-beam experiment
searching for hadronic CP violation via the Schiff moment of the <sup>205</sup>Tl nucleus.

The physical model is a two-electronic-state molecule: the ground **X** <sup>1</sup>Σ<sup>+</sup>
state (Ω=0) and the electronically excited **B** <sup>3</sup>Π<sub>1</sub> state (Ω=±1, with
Λ-doubled parity pairs). Both carry hyperfine structure from two spin-1/2 nuclei
(<sup>205</sup>Tl and <sup>19</sup>F), coupled as `F1 = J + I_Tl` and `F = F1 + I_F` (Tl first, in both X and B: `CoupledBasisState.I1`
is the Tl spin, the one the c1 / h1(Tl) terms act on).

Published to PyPI as `centrex-tlf`. Heavy numerics run through a compiled Rust extension
(`centrex_tlf_rust`, sources in `rust/`). An optional Julia backend lives in a separate package,
`centrex-tlf-julia-extension`.

## Environment

Windows. Use the project virtualenv interpreter directly — the package is installed editable:

```
.venv\Scripts\python.exe          # PowerShell
./.venv/Scripts/python.exe        # Bash tool
```

Set `PYTHONIOENCODING=utf-8` when printing state labels; they contain `Ω`, `σ`, `₁` and the
default Windows console codec (cp1252) raises `UnicodeEncodeError`.

## Module map

| Module | What it is for |
|---|---|
| `states` | `CoupledBasisState`, `UncoupledBasisState`, `State`/`CoupledState` superpositions, `QuantumSelector` for picking subsets, `generate_coupled_states_X/B`, `find_exact_states`, state compaction |
| `hamiltonian` | X and B Hamiltonians (rotational, hyperfine, nuclear spin-rotation, Λ-doubling, Stark, Zeeman), basis transformations, dipole matrix elements, and the reduced/diagonalized builders that most code actually calls |
| `transitions` | `OpticalTransition` (types `O,P,Q,R,S` = ΔJ of −2…+2), `MicrowaveTransition`, and ~48 predefined constants such as `P2_F1_3o2_F1`, `R2_F1_7o2_F3`, `Q1_F1_3o2_F2` |
| `couplings` | `Polarization`, coupling fields, branching ratios, collapse (decay) operators, `TransitionSelector`, `generate_transition_selectors` |
| `lindblad` | OBE assembly (`generate_OBE_system_transitions`), runtime parameters (`LindbladParameters`), prepared problems, solvers, batch/grid scans, terminal events |
| `effective_hamiltonian` | Lower-dimensional effective models — a **separate** path with its own API, not a drop-in replacement for the full OBE |
| `utils` | Rabi/intensity/power conversions, Doppler helpers, multipass beam profiles, phase modulation, initial populations, level-diagram plotting |
| `constants` | `XConstants`, `BConstants`, `TlFNuclearSpins`, `ED_XtB`, and `Γ` (the B-state decay rate, `1/B_LIFETIME` ≈ 1.0101e7 s⁻¹, from the measured τ = 99(9) ns lifetime; Γ/(2π) ≈ 1.608 MHz) |

## Conventions

- **Electric field `E`: V/cm.** **Magnetic field `B`: Gauss.** Both are 3-vectors, `[Ex, Ey, Ez]`.
- **All energies, detunings and Rabi rates are angular frequencies in rad/s.** To scan a detuning
  in MHz: `2 * np.pi * 1e6 * detuning_MHz`. To read one out: `value / (2 * np.pi * 1e6)`.
  **One exception, see the gotcha below:** the raw Hamiltonian *dataclass attributes*
  (`H.Hff`, `H.Hrot`, `H.HSz`, `H.HZz`, …) are in Hz. The `generate_*_hamiltonian_*_function`
  builders multiply by 2π, so `H(E, B)` and everything downstream of it follows the rule above.
- Use `B=[0, 0, 1e-5]` rather than exactly zero — X states become degenerate below roughly that,
  and degenerate eigenvectors break state identification.
- Primed quantum numbers are the **excited** state. `P(2) F1'=3/2 F'=1` names the *ground* J in
  parentheses: J=2 → J′=1 (P branch is ΔJ=−1).
- X-state parity is `(-1)**J`; the optical `P_excited = -P_ground`.
- Quantum numbers are floats where half-integral (`F1=3/2` is `1.5`).
- `couplings.collapse_matrices` takes `decay_rate=` (the population decay rate Γ = 1/τ, s⁻¹).
  The old `gamma=` keyword still works but emits a `DeprecationWarning`; passing both raises.

## The canonical OBE recipe

This snippet is validated against the current API. It builds a single optical transition with the
excited-state Λ-doublet partner retained, in a DC field, and scans laser detuning.

```python
import numpy as np
from centrex_tlf import couplings, hamiltonian, lindblad, states, transitions
from centrex_tlf.couplings.polarization import Polarization
from centrex_tlf.utils import population
from centrex_tlf.utils.rabi import power_to_rabi_rectangular_beam

GAMMA = getattr(hamiltonian, "Γ")
transition = transitions.P2_F1_3o2_F1
E_FIELD, B_FIELD = np.array([0.0, 0.0, 200.0]), np.array([0.0, 0.0, 1e-5])
T_END = 0.02 / 184.0                       # 2 cm interaction length at 184 m/s

# 1. Reference ("main") states: fix the detuning origin and the power->Rabi normalization.
ground_main = 1 * next(iter(states.generate_coupled_states_X(states.QuantumSelector(
    electronic=states.ElectronicState.X, J=2, F1=5 / 2, F=2, mF=0, P=transition.P_ground))))
excited_main = 1 * next(iter(states.generate_coupled_states_B(states.QuantumSelector(
    electronic=states.ElectronicState.B, J=transition.J_excited, F1=transition.F1_excited,
    F=transition.F_excited, mF=1, P=transition.P_excited))))

# 2. Polarization -> transition selector.
pol = Polarization(np.array([1.0, 0.0, 0.0], dtype=np.complex128), name="X")
selectors = couplings.generate_transition_selectors(
    transitions=[transition], polarizations=[[pol]],
    ground_mains=[ground_main], excited_mains=[excited_main])

# 3. Build the OBE system.
system = lindblad.generate_OBE_system_transitions(
    [transition], selectors, qn_compact=True, E=E_FIELD, B=B_FIELD,
    retain_opposite_parity_levels=True, normalize_pol=True, Jmax_X=4, Jmax_B=4)

# 4. Bind runtime parameters. This loop is the least obvious part: every free symbol in
#    H_symbolic must be bound or registered, or preparation fails.
params = lindblad.LindbladParameters()
rabi = params.real("rabi", 0.0)
detuning = params.real("detuning", 0.0)
for symbol in system.H_symbolic.free_symbols:
    if symbol in system.coupling_symbols:
        params.bind(symbol, rabi, finalize=False)          # Rabi rate of the main coupling
    elif str(symbol) == str(selectors[0].δ):
        params.bind(symbol, detuning, finalize=False)      # laser detuning
    else:
        params.real(str(symbol), 0.0)
for group in system.polarization_symbols:                  # amplitude of each field component
    for symbol in (group if isinstance(group, (list, tuple)) else [group]):
        params.bind(symbol, 1.0, finalize=False)
params._finalize()

prepared = lindblad.prepare_lindblad_problem(
    system, params, backend="rust", hamiltonian_representation="decomposed")

# 5. Initial density matrix, by quantum-number label.
selectors_rho0 = [states.QuantumSelector(J=2, F1=5 / 2, F=2, mF=0),
                  states.QuantumSelector(J=2, F1=5 / 2, F=3, mF=0)]
groups = [np.asarray(s.get_indices(system.QN), dtype=int).ravel() for s in selectors_rho0]
weights = np.concatenate([np.full(g.size, w / g.size) for g, w in zip(groups, [2 / 3, 1 / 3])])
rho0 = population.generate_uniform_population_state_indices(
    np.concatenate(groups), len(system.QN), weights=weights)

# 6. Scan. Power -> Rabi uses this build's own main_coupling.
rabi_value = power_to_rabi_rectangular_beam(
    60e-3, abs(system.couplings[0].main_coupling), 0.02, 0.02)
excited = [i for i, s in enumerate(system.QN)
           if s.largest.electronic_state == states.ElectronicState.B]

result = lindblad.grid_scan(
    prepared, rho0, (0.0, T_END),
    scan={"detuning": 2 * np.pi * 1e6 * np.arange(-30.0, 160.0, 0.5),
          "rabi": np.array([rabi_value])},
    solver="dopri5",
    output="photon_integral", integral_weights=[(i, float(GAMMA)) for i in excited],
    output_when="saveat", saveat=np.linspace(0.0, T_END, 801),
    dt=2e-9, reltol=1e-7, abstol=1e-9, parallel=True)
photons = result.values.reshape(-1, 801)[:, -1].real   # integrated photons per molecule
```

This drive is static, so `solver="dense_eig"` gives the same photon numbers (to 1.5e-11)
more than 10× faster; see Performance. `dopri5` is shown because it also covers
time-dependent drives.

Everything used above is re-exported from `centrex_tlf.lindblad` directly; the deeper import paths
(`lindblad.plan_static`, `lindblad.parameters`) that older notebooks use still work but are not
needed.

## Gotchas

Each of these produces plausible-looking but wrong output rather than an error.

- **Hamiltonian dataclass attributes are in Hz; the generated `H(E, B)` functions are in
  rad/s.** `generate_uncoupled_hamiltonian_X` / `generate_coupled_hamiltonian_B` return a
  dataclass whose matrices (`Hff`, `Hrot`, `H_mhf_*`, `HSz`, `HZz`, …) are **frequencies in
  Hz** — the X J=2 rotational eigenvalue is 4.0004e10, i.e. `6·B_rot` to within the ~0.2 MHz distortion terms, close to the
  40005.98 MHz in `examples/hamiltonian/j2_mf0_crossing_report.md`.
  `generate_uncoupled_hamiltonian_X_function` / `generate_coupled_hamiltonian_B_function`
  multiply by 2π, so `H(E, B)` — and `H_int`, `H_symbolic`, detunings, Rabi rates and `Γ`
  downstream of it — are in **rad/s**. `hamiltonian.tracking.field_matrices_X` / `field_matrices_B`
  build from the attributes and stay in Hz, so level energies report `energy_MHz = w / 1e6`.
  You only meet the attributes when you need the Stark and Zeeman terms *separately*, which
  the function does not expose — adiabatic field tracking, per-`mF`-block diagonalization,
  anything that ramps `E` by hand. Reading them as rad/s divides every line spacing by 2π,
  which is silent: it blends lines that are actually resolved and leaves the physics looking
  qualitatively fine. Multiply by 2π once at construction and convert in exactly one place.
  Worked example, including a case where it moved a computed selectivity by more than an
  order of magnitude: the SPB detection study, `reports/spb_detection/` in `CeNTREX-SPB-testing`
  (`analysis.to_MHz`, and §15 of its README).
- **The X Hamiltonian changed; cached or pickled X Hamiltonians are stale.** X uses the
  seven v-dependent rotational coefficients of Hoeft & Nair (1987) and the terms
  `B_rot·x - D_rot·x² + H_rot·x³` with `x = J(J+1)`. Anything rebuilt from a `.pkl` or an
  `@lru_cache` populated by an earlier version can disagree with a fresh build, which can
  move a line position without looking broken. Regenerate cached Hamiltonians rather than
  reusing them. The constants stay derived from `Y01_X`, `Y11_X`, `Y21_X`, `Y31_X`, `Y02_X`,
  `Y12_X` and `Y03_X`; do not hard-code them separately, and note `rust/src/constants.rs`
  mirrors the same derivation. `constants.x_rotational_constants(isotope, v)` returns
  B, D and H in Hz.
- **Read level positions from `H_symbolic`, not `H_int`.** The rotating-frame line positions are
  `complex(sympy.N(system.H_symbolic[i, i].subs({selector.δ: 0}))).real / (2*np.pi*1e6)`. The
  `H_int` B block sits in a different energy origin and gives numbers off by orders of magnitude.
- **Registered parameters default to 0.0.** Calling `solve_lindblad` without setting `rabi`
  silently integrates a completely undriven trajectory and returns clean, believable output. Set
  drive values explicitly through the scan or via parameter overrides.
- **Select states by `QuantumSelector` label, never by energy ordering.** Level orderings cross as
  the field changes (in X J=2 the F=3, mF=±1 pair drops below F=2, mF=0 between 200 and
  250 V/cm), so `min(candidates, key=lambda i: H_int[i, i])` silently picks a different state at
  different fields.
- **State labels stop being pure long before state *identification* breaks.** Stark mixing
  drives the overlap of every X state with its bare label below 0.5 above roughly
  400 V/cm (the four |mF|=1 levels in J=2 mix among themselves), and every B state below
  0.5 by 100 V/cm when both Λ-doublet partners are retained — yet the assignment
  `find_exact_states` returns is still exact in both cases, verified against adiabatic
  continuation from zero field. So `find_exact_states_indices` no longer warns on low
  purity by default (`overlap_threshold=None`, pass `0.5` to restore it). It warns instead
  on a small or negative **margin** between the best and second-best overlap
  (`margin_threshold=0.02`), the condition under which the label can actually land on the
  wrong eigenvector.
- **The margin warning is sufficient, not necessary.** It is calibrated to stay silent
  wherever single-shot matching is genuinely correct (X to 10 kV/cm, B to 200 V/cm), which
  forces the threshold low: at `0.12` an ordinary B analysis at 200 V/cm flags 52 of 192
  states with nothing wrong. The price is incomplete coverage — at 30 kV/cm in X it catches
  4 of 8 mis-assignments, at 1 kV/cm in B 10 of 44. Margins of mis-assigned states run as
  high as +0.11 (X, 50 kV/cm) and +0.22 (B, 500 V/cm), so no threshold separates right from
  wrong cleanly. **Silence is not a guarantee; use the field-based rule below.**
- **Above ~10 kV/cm in X, or ~500 V/cm in B with both parities retained, match states
  adiabatically — one-shot matching is wrong, not merely uncertain.** Converged X basis
  (J=0–6, 196 levels): one-shot disagrees with tracking on 8 states at 20 and 30 kV/cm and
  66 at 50 kV/cm. B (J=1–4, both parities, 192 levels): 12 states wrong at 500 V/cm, 44 at
  1 kV/cm. In every case one-shot scores the *higher* total overlap (X 30 kV/cm: 91.83 vs
  90.22 tracked), i.e. its objective prefers the physically wrong answer, so no
  bare-overlap diagnostic can rescue it. Step the field up from ~0 and match each set of
  eigenvectors to the previous set; the result is step-size independent (X: 50 vs 20 V/cm
  steps to 50 kV/cm; B: 1.0 vs 0.2 V/cm steps to 1 kV/cm).
  The OBE builders are exposed to this too. `generate_reduced_B_hamiltonian` diagonalizes
  the *full* manifold — `J = 1 … J′+2`, `P=[-1, 1]`, `Ω=1`, every F₁/F/mF (120 states for
  J′=1) — and matches against all of it; only `B_states_approx`, the handful of states the
  transition names, gets a margin evaluated. Whether the builder warns therefore depends on
  which manifold the transition targets: at 171.6 V/cm the J′=1 F₁=3/2 F=1 states sit at
  margin +0.125, but J′=2 F₁=3/2 F=2 sits at +0.049 and does warn at a 0.12 threshold.
  This is the concrete reason the default is 0.02 and not 0.12.
- **At tens of kV/cm the J truncation must be raised — J≤3 does not have the physics.**
  Going from `Jmax=3` to `Jmax=4` at 30 kV/cm shifts X state purities by 0.055 and
  assignment margins by 0.092, i.e. more than the whole ambiguity threshold; it also
  understates how badly one-shot matching breaks (24 wrong states at 50 kV/cm instead of
  66). Converged by `Jmax=5`–`6` (Δmargin 5→6 is 0.0005, 6→7 is 0.0001). At 1 and 5 kV/cm
  `Jmax=3` is already converged to 4 decimals, so this is specific to the tens-of-kV/cm
  regime.
- **`excited_main` must be reachable by the polarization in use.** With pure X̂ light and an mF=0
  ground state, only mF′=±1 is driven; choosing an mF′=0 `excited_main` makes `main_coupling` zero
  and the power→Rabi conversion divides by zero.
- **Power→Rabi is polarization-safe as written.** `power_to_rabi_rectangular_beam` returns
  `Ω = d_main(pol) · E_field`, and the coupling matrix is divided by `main_coupling`, so
  `Ω / main_coupling = E_field` is polarization-independent. Total optical power really is held
  fixed as polarization rotates — but recompute `main_coupling` per build; do not reuse it.
- **The dipole element functions count y with the opposite sign.** `ED_ME_coupled`,
  `generate_ED_ME_mixed_state` and their uncoupled versions return the element for
  `[Ex, -Ey, Ez]`. `generate_coupling_matrix` corrects this, so use it, or
  `couplings.coupling_matrix.coupling_element`, for anything that drives a transition. The
  functions keep their sign because `centrex-state-prep` compensates for it. Up to 0.4.5 the
  couplings were wrong with a static field along y and light mixing y with x or z, or elliptical
  in a plane containing z. `tests/couplings/test_coupling_rotation.py` guards this.
- **Selection rules are diagnostics, not gates.** Whether a transition is allowed is decided
  by the magnitude of the *mixed-state* dipole matrix element between the field-dressed main
  states, not by applying the E1 rules to their bare labels. In a field, mixing makes
  nominally forbidden pairs genuinely driveable — e.g. for `P2_F1_3o2_F1` at 200 V/cm the
  ΔF=2 pair X `J=2 F=3 mF=-1` → B `J=1 F1=3/2 F=1 mF=0` has `|ME| = 0.159`, and a
  parity-forbidden pair reaches 71% of the strongest coupling in the matrix. At zero field
  P, F and mF stay good quantum numbers, so such elements are *identically* zero and the
  numeric test reproduces the old rule-based behaviour exactly. `check_transitions_allowed`
  is no longer called during setup; the rules are consulted only to explain a vanishing
  matrix element. (Zero-field hyperfine mixing does exist — F₁ mixes at the ~0.8% level —
  but F₁ is not one of the quantum numbers the rules test.)
- **A weak `main_coupling` now warns.** `main_coupling` divides the whole coupling matrix in
  `generate_hamiltonian.py`, so it is the Rabi normalization reference. Naming a
  mixing-only pair as the main pair silently inflates every Rabi rate; a warning fires below
  `weak_main_fraction` (default 1e-2) of the strongest element. Tune or silence it (0) with the
  `weak_main_fraction` argument, which the OBE builders (`generate_OBE_system_transitions`,
  `setup_OBE_system_transitions`, `generate_OBE_system`, `setup_OBE_system`) pass through to
  `generate_coupling_field` and `generate_coupling_field_automatic`.
  A main pair pruned from the coupling matrix, so not driven at all, warns whatever the value.
  One value covers every transition in a build: with several, set it just below the intended
  ratio instead of 0, which also hides the warning for the others.
- **The default main pair can depend on the field.** Without `ground_mains`/`excited_mains` the
  main pair is the last bare-allowed one with ground mF=0. If its coupling is below 1e-2 of the
  strongest at the field in use, the OBE builders replace it with a strong pair and warn; that
  moves the Rabi normalization and the detuning zero. Read the pair actually used from
  `system.couplings[i].ground_main`/`.excited_main`, not from the selector, and name the mains
  explicitly for field scans. Named mains are never replaced. Naming only one of the two raises.
  A default pair between 1e-2 and 0.1 of the strongest is kept, with a warning: a Rabi rate set
  directly then drives the strongest pair 10 to 100 times harder.
- **`B=[0,0,1e-5]` orders the ±mF states but does not make their eigenvectors
  well-determined.** At that field the Zeeman splitting of an mF=±1 pair is ~6e-8 MHz
  (0.37 rad/s) while `||H||₂` is ~5e11 rad/s, a relative gap of 7e-13 — only ~3000× machine
  epsilon. Eigen*values* are still exact to full precision, but the eigen*vector* error
  scales as `eps·||H||/gap`, so the mixing angle within a ±mF pair is uncertain at the
  1e-4…1e-2 level and changes with the BLAS build (kernel selection, blocking, threading —
  not just the numpy version). Measured: the same case gave a 0.54% different eigenvector on
  scipy-openblas 0.3.29 vs 0.3.34, shifting a field-mixed matrix element by 0.46%.
  This matters whenever a polarization addresses both ±mF (X̂ or Ŷ light couples an mF=0
  ground state to both mF′=±1), since the contamination then adds coherently. Strongly mixed
  couplings are the most exposed; ordinary allowed couplings sit on much larger gaps and are
  ~100× less sensitive. **For quantitative work involving ±mF pairs, use a B field that
  actually lifts the degeneracy (≥1e-3 G, ideally the real experimental field) rather than
  the 1e-5 placeholder.**
- **The B-state Zeeman sign was wrong up to and including 0.4.0 (fixed in 0.4.1).** The electronic
  moment is antiparallel to L, so `H_Z = +gL μ_B B·L` and g_F is positive for the low-J
  B levels (+0.32 for J̃=1, F₁=1/2, F=1, i.e. +0.45 MHz/G for mF=+1). Earlier versions had
  the opposite sign, which is equivalent to reversing the magnetic field: nothing changes
  for linearly polarized light, but with circular or elliptical light in a magnetic field
  the σ⁺ and σ⁻ lines sat on the wrong sides. B Hamiltonians and results cached with a
  nonzero B field before the fix are stale, and so is a Rust extension built before it.
  `polarization_σp` / `polarization_σm` are defined by the ΔmF they drive (σp is
  `(-1, +i, 0)/√2`, an `exp(+iωt)` convention); check ΔmF, not the handedness name, when
  writing a lab polarization by hand.
- **B-state level positions are only as good as the fit behind the constants.** The
  constants are Meijer & Sartakov's refit (PRA 101, 042506) of Norrgard's spectra. J̃=1
  hyperfine and Λ-doublet splittings agree with Clayburn et al.'s direct measurements to
  2–4 MHz (the F₁=1/2 doublet is 16.0 MHz here, 14.4(9) measured). For J′≥2 there is no
  direct measurement: hyperfine positions carry about 8 MHz and Λ-doublet splittings
  2–4 MHz. The doublet splitting sets parity mixing below roughly 50 V/cm; above
  ~100 V/cm the B state is fully polarized and insensitive to it. The body-frame g = 1
  and the B dipole of 2.28(7) D (3%) are the other soft inputs.
- **`method=` on the OBE builders is deprecated and does nothing.** Several committed notebooks
  still pass `method="matrix"`. Drop it in new code.
- **`generate_uniform_population_state_indices` used to be defined twice** in
  `centrex_tlf/utils/population.py` — the second definition shadowed the first. Fixed in
  0.2.5; the surviving one takes `weights=` and handles NumPy arrays. Committed notebooks
  still carry defensive `inspect.signature(...)` guards around it, which are now dead
  weight and can be dropped when you next touch them.
- **`QuantumSelector.Ω` is ignored by `get_indices`.** It only affects state *generation*.
- **`check_B_basis` raises if you ask for multiple `P` and multiple `Ω` at once.** Pick a basis:
  parity basis is `P=[-1, 1], Ω=1`; omega basis is `P=None, Ω=[-1, 1]`. Convert with
  `transform_to_omega_basis()` / `transform_to_parity_basis()`.
- **`gaussian_convolve_uniform_grid` is notebook-local**, copy-pasted across six notebooks in
  `examples/lindblad/`. It is not in the package. `utils.detuning` does provide `doppler_shift`
  and `velocity_to_detuning`.

### Default J truncation

`generate_reduced_hamiltonian_transitions` (used by `generate_OBE_system_transitions`) diagonalizes
X over `J = 0 … J′+2` and B over `J = 1 … J′+2`, then keeps only the states with dipole coupling
above `minimum_coupling=1e-3`. Measured convergence for an optical transition to B J′=1 at
250 V/cm: raising `Jmax_X` from 3 to 7 shifts X J=2 energies by **0.03 kHz** and leaves
`main_coupling` identical to six digits; raising `Jmax_B` from 3 to 6 leaves the B line offsets
identical to four decimals. The defaults are converged at few-hundred V/cm fields — do not spend
time re-deriving this, but do re-check if you move to kV/cm.

Convergence of the *eigenvectors* (state purity and assignment margin) is the stricter test, since
identification depends on them rather than on energies. For **B** the `J′+2` default is enough well
past experimental fields: for a J′=2 target, going from `Jmax = J′+2` to `J′+5` changes purity and
margin by 0.0000 at 171.6, 200, 500, 1000 and 5000 V/cm — only the `J′+1` basis is visibly off
(0.008 in margin at 5 kV/cm). For **X** the default holds to a few kV/cm but not beyond: at
30 kV/cm `Jmax=3` misses purity by 0.055 and margin by 0.092, and J=5–6 is needed (see the
identification gotchas above).

## Beyond single-laser OBE

Capabilities that already exist — check here before building something new.

- **Field curves.** Stark and Zeeman energies vs field: `generate_uncoupled_hamiltonian_X_function`
  / `generate_coupled_hamiltonian_B_function` give `H_func(E, B)`; track state identity across
  fields with `reorder_evecs` or `find_exact_states`. Examples in `examples/hamiltonian/`.
- **Both excited parities are kept in an electric field.** `retain_opposite_parity_levels` defaults to
  `None` on the OBE builders and `generate_reduced_hamiltonian_transitions`: `True` when `E` is not zero,
  `False` otherwise (a magnetic field does not mix the parities). The effective models default to `True`.
  Dropping the partner changed the photon number by up to 2.3% at 25 V/cm and 14% at 200 V/cm on ten
  lines, mostly with Z light. Level counts therefore differ between zero and nonzero field. At `E=0` with
  `B=1e-5` G the ±mF pairs of retained partners mix, so use `B>=1e-3` G if you force `True` there.
  Other F' levels of the same F1' are still left out.
- **Branching ratios and level diagrams.** `couplings.calculate_br`,
  `couplings.generate_br_dataframe`, `utils.plotting.plot_level_diagram`.
- **Field-dressed X→B diagram for one optical transition.**
  `utils.plotting.plot_transition_level_diagram(transitions.P2_F1_3o2_F1, E=170)`, or with
  explicit quantum numbers (`J_ground=2, branch="P", F1_excited=1.5, F_excited=1`). Every
  level is drawn as a bar segmented by its zero-field parent character — hyperfine `(F1, F)`
  parents in X, the two Λ-doublet parity parents in B — so Stark mixing is visible directly.
  `E` (V/cm) and `B` (Gauss) are both along z, so mF stays good and the calculation runs per
  mF block; that is also why it needs no `B=[0,0,1e-5]` placeholder. Levels are matched to
  parents by adiabatic tracking from zero field, so labels stay right above the fields where
  one-shot matching breaks; the ramp is sized by `max_tracking_step_V_cm` (default 2.0) and
  `max_tracking_step_G` (default 1.0), whichever demands more steps.
  `utils.plotting.calculate_transition_level_structure` returns the
  same numbers without plotting, and every plotted number is on the returned
  `TransitionLevelStructure`. Cross-checked against an independent hand-rolled calculation in
  `tests/utils/test_level_diagram.py`.
- **Tracked levels versus field.** `hamiltonian.field_matrices_X(Jmin, Jmax)` /
  `field_matrices_B(Jmin, Jmax)` return the basis plus `H0`, `HSz` (per V/cm) and `HZz`
  (per Gauss), **all in Hz** (B in the parity basis; cached in-process, read-only).
  `hamiltonian.track_levels(matrices, E_values, B_z=0.0, max_step_V_cm=2.0)` follows every
  mF block from zero field (Hungarian matching, continuous phases) and returns energies (Hz),
  per-block eigenvectors, each level's zero-field `LevelParent` (`J, F1, F, mF`, plus `P` for
  B) and its purity against the zero-field eigenstate. `B_z` is ramped on with the first
  field and then held. `calculate_transition_level_structure` is built on it.
- **Transition components on a field grid.**
  `transitions.build_optical_field_grid(J_ground_max, E_max_V_cm)` tracks X (`J ≤ Jg+2`) and
  B (`J ≤ Jg+3`, both parities) and stores, on an adaptive grid of fields, the frequency (Hz,
  absolute UV) and dressed `|d_q|^2` of every component, labelled by `OpticalTransition` line
  plus both parents and `q` (`mF' − mF = q` is exact with E along z). Nominally forbidden
  pairs are kept whenever mixing makes them exceed `coupling_cutoff` (1e-6 of the strongest)
  anywhere. The zero-field strength-weighted centroid of R(2) F1′=7/2 F′=3 is pinned to
  `X_B_REFERENCE_FREQUENCY_HZ`, since X and B share no energy origin. Stored fields start at
  25 V/cm; PCHIP is checked at every 1.5625 V/cm fine point, and the worst point of an
  interval is added while any misses by > 0.1 MHz or > 2% in strength (floor 1% of the
  strongest). Tracking always uses ≤ 2 V/cm steps.
  `grid.flags` lists intervals with sharp purity or strength changes (avoided crossings).
  Query with `grid.at(E)` (DataFrame), `grid.components(transition, E, parity_allowed=None)`,
  and `grid.strength(pol, E, ground_population=None)` = `w · |ε_q|² · |d_q|²` per component.
  A line label covers both upper parities at different frequencies; separate them with the
  `parity_allowed` column or argument before summing a peak.
  Pass `X_constants=` / `B_constants=` (modified `XConstants` / `BConstants`, e.g.
  `dataclasses.replace(BConstants(), q=1.83e6)`) to build with other constants; the
  overrides are stored in `grid.parameters` and checked on load. The matrix builders
  take `constants=` the same way.
  `grid.save(path)` / `TransitionFieldGrid.load(path, expected=...)` use `.npz` and refuse a
  different package version, reference Hamiltonians/dipoles or build parameters. Strengths are hints only (no populations,
  dark states or saturation — that needs the OBE). Ground `J ≤ 8` over 0–300 V/cm: ~4 s
  (0.1 s of it building B matrices), 51 stored fields, 23 498 components, 9.7 MB file.
  The core `TransitionFieldGrid.build(lower, upper, {q: D_q}, ...)` is X→B agnostic (pass
  the same `FieldMatrices` twice for X→X); there is no microwave builder yet.
- **Multi-transition systems.** Lasers and microwaves together — rotational cooling drives
  `P(2)` plus `MicrowaveTransition(1, 2)` and `(2, 3)` in one OBE system.
- **Polarization switching.** Pass two polarizations for one transition
  (`polarizations=[[pol_a, pol_b]]`); `generate_lindblad_parameters` wires them as
  `PA = square_wave(t, ...)`, `PB = 1 - PA`. More than two raises.
- **Time-dependent drives.** `RuntimeExpression` helpers: `gaussian`, `gaussian_1d/2d`,
  `gaussian_beam_rabi`, `multipass_2d_intensity`, `multipass_2d_rabi`, `rabi_from_intensity`,
  `square_wave`, `sawtooth_wave`, `sine`, `phase_modulation`,
  `resonant_polarization_modulation`, `linear_interp`, `pchip_interp`, `tabulated`.
- **Extra decay paths.** `lindblad.DecayChannel` adds loss channels outside the modelled manifold.
- **Initial populations.** `generate_thermal_population_states` (Boltzmann over J),
  `generate_uniform_population_states`, `generate_uniform_population_state_indices`.
- **Terminal events.** `lindblad.PopulationEvent` for time-to-threshold measurements.
- **Scans.** `solve_lindblad_batch`, `parameter_scan`, `initial_condition_scan`, `grid_scan` —
  all with `parallel=True` and Rust-side threading.
- **State compaction.** `qn_compact=True` collapses spectator manifolds into single levels, a
  large speedup when you only care about total population in them.

## Performance

`dop853`, `dyson`, `dense_eig` and CUDA timings here are from one desktop PC: Ryzen 7 9800X3D (8 cores,
16 threads), 64 GB DDR5-6000, RTX 5070 Ti 16 GB, Windows 11. Break-even points can move on other
hardware. Summary tables are in `README.md` under "Benchmarks".

- Defaults that are almost always right: `solver="dopri5"`,
  `hamiltonian_representation="decomposed"`, `backend="rust"`, `parallel=True`, and
  **no `execution_mode` argument**. `tsit5` is a reasonable alternative.
- **For time-dependent drives with smooth beam passes, prefer `solver="dop853"` with
  `simd_lanes="auto"`.** Same options as `dopri5`, 1.3-1.8x faster at the same tolerance on R(0),
  Q(1), P(2), R(2) and R(3), with smaller errors. No gain for state cleanup 1, about 10% slower for
  rotational cooling (switching): keep `dopri5` there. No adjoint. Its steps are
  3-4 times longer in practice, for twice the evaluations per step.
- **For a static drive up to about 38 levels, use `solver="dense_eig"`.** "Static" means
  nothing in the problem depends on time: constant Rabi rates and polarizations, no beam
  profile, no switching.
  A 29-level, 380-point scan like the recipe's takes 1.1 to 1.3 s with `dense_eig` and
  `parallel=True` against 14 to 19 s for `dopri5` on 8 cores (16 logical), with photon
  numbers agreeing to 1.5e-11. It is a drop-in change: `dt`, `reltol` and `abstol` are
  accepted and ignored. The explicit solvers are slow here because their step is pinned
  to ~2 ns by stability (coherences oscillating at the detuning plus the B-state
  splittings), whatever the tolerance: `dopri5` takes ~46 000 steps per trajectory at
  `reltol=1e-7` and at `1e-4` alike.
- **From 49 levels, use `dop853` for static drives too**, unless the interaction lasts hundreds
  of µs. The cost of `dense_eig` does not depend on the interaction time, while
  `dopri5` takes proportionally more steps. Measured with `parallel=True`, `dopri5` against
  `dense_eig`: 11 levels, 40 401 points, 20 µs, 1.4 vs 0.4 s; 17 levels, 5000 points, 2.0 vs
  0.4 s for 20 µs and 10 vs 0.4 s for 109 µs; 29 levels, 380 points, 4.0 vs 1.0 s and 19 vs
  1.1 s; 38 levels, 200 points, 2.2 vs 3.0 s and 11 vs 2.7 s. 49 levels (R(3) F1'=7/2 F'=4),
  32 points, 1.5 vs 21 s for 20 µs and 8.1 vs 21 s for 100 µs; 70 levels (rotational cooling,
  frozen drive), 8 points, 1.9 vs 59 s and 9.6 vs 59 s. With one initial state per point the two
  take equal time at an estimated 5 µs for 29 levels, 25 µs for 38, 270 to 470 µs for 49 and
  600 µs for 70. What counts is the number of coordinates in the eigenvalue
  problem, `active_dimension` with `collect_stats=True`: 296, 580, 2116 and 4356 here. Several
  initial states per point favour `dense_eig`, which solves each point once. `dop853` needs about
  0.6x the time of `dopri5` on all four (`simd_lanes="auto"`: 0.95 and 4.8 s at 49 levels, 1.3
  and 5.8 s at 70), so its break-even times are about 1.7x longer. `dopri5` stops after 100 000
  steps, about 240 µs at 49 levels, `dop853` after about 780; raise `maxiters` beyond that.
- **Check the tolerance when polarizations switch.** With square-wave microwave switching
  (rotational cooling, 200 µs) `reltol=1e-3` left 0.55% of the population outside J=0 where the
  converged answer is 0.17%. `reltol=1e-6, abstol=1e-8` is within 1.3e-5 at 4x the solve time.
- `dense_eig` CPU scans run on native threads, so there is no start-up cost, no main guard is
  needed, and `parallel=True` pays off for small scans too. It uses SciPy's own LAPACK.
  `solver_stats["backend"]` is `"rust"`, or `"python"` for the slower process-based path. That
  path is used for `evolution_device="cuda"`, with a `dense_session`, and when the extension or
  SciPy lacks the routines; it needs a main guard on Windows. Do not pass a `dense_session` for
  CPU scans: it is slower than the default.
- Extra initial states are almost free with `dense_eig`
  (`grid_scan(..., rho0=None, rho0_batch=...)`): one parameter point takes 0.04 s for 1
  or for 1000 initial states and 0.8 s for 20 000. A parameter point costs 15–35 ms
  depending on how much of the level structure the initial states populate.
- For CPU `dopri5`/`tsit5`/`dop853` detuning or initial-state scans, `simd_lanes="auto"` groups four
  rows at a time when that should be faster (1.1-2.5x with at least `4 * threads` rows) and
  otherwise steps independently. `metadata["simd_lanes"]` records the choice. Default is 1.
  When setting `simd_lanes=4` by hand, also set `density_reduction="on"`; without it grouped
  solves run at about half speed.
- **For a time-dependent drive with several initial states per parameter point, on up to about 30
  levels, try `solver="dyson"`** (`grid_scan(..., rho0=None, rho0_batch=...)`, or
  batch rows with equal parameters). State cleanup 1, 1020 trajectories (85 points x 12 states):
  19 s with its default step choice, 10 s at `dyson_step=40e-9`, against 36 to 62 s on an RTX
  5070 Ti. `abstol + reltol` bounds the change when the step is shortened, which
  estimates the error but is not a strict bound (up to 14x seen for splittings above ~10 decay rates); it is in
  `result.metadata["dyson_error_estimate"]`. `dt` is ignored, and a fixed `dyson_step` gives no
  error estimate. With 12 states per point it was 3.6x faster than `dopri5` on P(2), 2.3x on R(2),
  1.2x on R(3) and at most 1.3x on R(0) and Q(1). With one state per point it was no faster than
  `dopri5` with `simd_lanes="auto"` on any of these, and 20x slower for rotational cooling.
- Use `dopri5` or `dop853` for other time-dependent problems, for terminal events and for sampled
  quadrature; `dense_eig` rejects all of those, `dyson` the last two. An implicit (Radau) solver was investigated
  for that case and is not worth building: on multipass Gaussian profiles with
  sinusoidal polarization switching it does not beat `dopri5`. Measurements are in
  `benchmarks/RUST_IMPLICIT_SOLVER_PLAN.md`.
- Do not pass `execution_mode="expanded_sparse"` to CPU solves. Many committed notebooks
  do, from before 0.3.1 made the packed D+S+U kernel the default; on the recipe above it
  costs 1.4–1.5× (120 vs 85 ms per point) for photon numbers that agree to 2e-15. It is
  still the required mode for the CUDA ODE solvers.
- SciPy `scipy_bdf` / `scipy_radau` exist only as stiff fallbacks and are much slower for scans.
  `python_rk45` is for correctness checks.
- Prepare once, scan many times — symbolic lowering happens in `prepare_lindblad_problem`.
- Prepack unchanged initial matrices once with `prepared.layout.pack_batch(initial_states)`
  and reuse the packed snapshot across batch/grid calls. Matrix batch packing is vectorized;
  CUDA grids pack distinct states before parameter expansion. Regenerate the snapshot when
  initial states change.
- Packed Rust D+S+U (`execution_mode="structured_sparse_dense_diag_soa_single_unpack"`)
  uses `cpu_kernel="auto"` from preparation: AVX2/FMA when available, AVX2
  otherwise, with original-kernel fallback. Optimized kernels fuse decay and
  direct packed output and vectorize finalization. Select `"original"` to opt
  out, or explicitly `"avx2"`, `"avx2_fma"`, `"avx512"`, `"avx512_fma"`.
  Unsupported explicit ISA choices raise during Rust preparation. Auto never
  selects AVX-512. Inspect `prepared.resolved_cpu_kernel`; settings travel with
  batch/grid payloads. Other execution modes, Python and CUDA are unchanged.
- Decomposed Rust plans also cache static upper-triangle values and update offsets;
  upper-triangle kernels (including D+S+U) use these automatically. Repeated scalar
  coefficient expressions share a prepared DAG, with the original evaluator retained
  when sharing is absent or unsupported. Both use generic kernels, without per-system
  native compilation. Set `prepared_hamiltonian_assembly=False` and/or
  `shared_coefficient_dag=False` in `prepare_lindblad_problem` to opt out;
  both default to True. These choices carry through batch/grid payloads.
  See `benchmarks/rust_specialized_rhs_results/PREPARED_HAMILTONIAN_INTEGRATION.md`.
- Cache expensive rebuilds with `@lru_cache` keyed on **integer grid indices**, not floats.
- Cost anchor (29-level system, 109 µs trajectory, 8-core laptop): ~0.1 s per OBE build,
  ~10 ms for `prepare_lindblad_problem`, ~85 ms per trajectory with `dopri5`, so ~32 s
  for a 380-point detuning spectrum with `parallel=True` (one trajectory alone is ~0.7 s
  on one core). With `dense_eig` the same spectrum takes ~8 s on one core and ~1.2 s
  with `parallel=True`. `import centrex_tlf` takes ~1.0 s; pandas and matplotlib are
  loaded on first use, not at import.
  Builds scale with the system: 0.1–0.5 s for 30–70 levels, polarization switching at the
  upper end. Trajectories, not builds, now dominate a scan that rebuilds per point.
- `generate_coupled_hamiltonian_B` runs in Rust in both bases. Parity-basis states
  (`P` set — what the OBE builders' inputs and `field_matrices_B` use) go through
  `generate_coupled_hamiltonian_B_parity_py`, which builds the signed-Ω matrices and
  combines them; J=1–4 with both parities (192 states) takes ~2.5 ms, J=1–11 (1144) ~70 ms.
  An extension built before that function existed still works, through the Rust Ω-basis
  matrices plus a sparse transform in Python (~4× slower, identical output); with no
  extension at all it falls back to a pure-Python loop that is 300–700× slower. If B
  matrices are unexpectedly slow, the installed `.pyd` is stale: rebuild with
  `python -m maturin develop --release` (with `VIRTUAL_ENV` pointing at `.venv`).
- Wigner symbols (`hamiltonian.threej_f` / `sixj_f`) are cached per process. A first
  evaluation runs in Rust (1.6 µs) when every angular momentum is ≤ 40, and in sympy
  (156 µs, exact) above that, without the extension, or for a symbol Rust refuses. For
  the symbols the package uses — one small angular momentum, such as (J, 1, J′) — Rust
  agrees with sympy to 5e-16 up to J = 20 and 5e-15 at J = 40. The X and B Hamiltonian
  builders in Rust use the same Rust code at every J, with no sympy cut-off: its error
  for these symbols is ~1e-12 at J = 100 and ~1e-9 at J = 2000.
- A new E or B field needs a rebuild. Detuning, Rabi rate and other runtime parameters do
  not — put them in the same `grid_scan`.
- **A polarization scan does not need rebuilds.** Build once with the basis polarizations,
  `polarizations=[[pol_X, pol_Z]]`, bind each symbol in `system.polarization_symbols[0]` to its
  own parameter, and scan the amplitudes (`cos θ`, `sin θ`; complex values are allowed with
  `params.complex`). At fixed light intensity keep `rabi = field * abs(main_coupling)` of that
  one build. Checked against a build per angle in `tests/lindblad/test_build_reuse.py`.
- Do not reuse the structure of a build at another field: between 100 and 295 V/cm in 5 V/cm
  steps, P(2) F1'=3/2 F'=1 has 13 different sets of retained couplings and decays, and
  R(2) F1'=7/2 F'=3 has 31.
- On-disk caching convention: the filename encodes
  the physics and solver settings plus a `_v1` version bump, and the `.npz` carries a scalar
  `cache_version` plus every parameter needed to invalidate it, along with timings.

## Static dense solver

- `solver="dense_eig"` is an optional static-generator path in the usual single,
  batch and grid APIs. CPU decomposition is shared across initial states and
  sample times. The default remains `dopri5`. For static drives up to about 38 levels
  `dense_eig` is usually several times faster; from 49 levels it is usually slower than `dopri5`
  and `dop853`. See the timings under Performance.
- It rejects direct/indirect runtime time dependence, terminal events, sampled
  quadrature, and singular/ill-conditioned eigenbases. ODE tolerances/timesteps
  do not control its accuracy.
- `grid_scan(..., rho0=None, rho0_batch=initial_states)` solves independent
  populations at every parameter point. Result ordering is parameter point,
  then initial state; metadata records the initial-state count.
- CPU scans use one native thread per logical CPU by default (or explicit `threads`, or
  `RAYON_NUM_THREADS`) with one BLAS thread each.
- `prepare_dense_lindblad_propagator` exposes factorization reuse and full density
  reconstruction. Exact reachability/sink reduction is checked; use `reduce=False`
  if later initial coherences may lie outside the reduced subspace.
- CPU full reconstruction reuses one initial coefficient solve for active
  evolution and sink feed across time chunks; complex density unpacking uses
  bounded vectorized batches automatically. This speeds reconstruction, not
  eigendecomposition; no accuracy settings or generator coordinates change.
- Optional `evolution_device="cuda"`, `gpu_batch_size=8` uses CPU decomposition
  plus forward-only PyTorch projection. PyTorch is optional (`gpu` extra); full
  packed and complex density reconstruction can run on the GPU. Reusable
  propagators retain full-density factors on-device; `clear_cuda_cache()` releases
  them. On an RTX 5070 Ti it was 1.7-25x slower than the default CPU path in six scans, and
  3-4.5x faster for repeated `density_matrices` calls on one solved point. Other GPUs are
  untested. See README_OBE_SOLVER.md.

## Sanity checks worth running

- `np.trace(rho)` stays 1 to ~1e-9 across the trajectory. If it drifts, decay is leaving the
  modelled manifold. This says nothing about `solver="dyson"`, which corrects the trace at every step.
- The number of levels and the X/B split match expectations.
- Line positions computed from `H_symbolic` match an independent
  `generate_reduced_B_hamiltonian` calculation at the same field.

## Where to find a template

| I want to… | Start from |
|---|---|
| Retain excited opposite-parity (Λ-doublet) levels | `examples/lindblad/r2_opposite_parity_retention.ipynb` |
| …with a weighted multi-level initial population | `examples/lindblad/r2_opposite_parity_retention_initial_pop.ipynb` |
| Scan X/Z polarization admixture | `examples/lindblad/r2_peak_ratio_vs_z_polarization.ipynb` |
| Scan E field *and* polarization, mF′-resolved, with npz caching | `examples/lindblad/p2_f1_3o2_f1_mf_scan.ipynb` |
| Scan optical power | `examples/lindblad/r2_peak_ratio_vs_power.ipynb` |
| Fit simulations to digitized experimental data | `examples/lindblad/r2_nltl_scan_fit_differential_evolution_cached_field.ipynb` |
| Run a 2-D Rust grid scan | `examples/lindblad/r0_f2_batch_grid_scan.ipynb` |
| Rotational cooling (laser + microwaves) | `examples/lindblad/rotational_cooling.ipynb` |
| Multi-line spectrum over a wide window, several branches at once | `examples/lindblad/r2_zero_field_s0_overlap_scan.ipynb` |
| Polarization switching | `examples/lindblad/polarization_switching.ipynb` |
| Terminal events / time-to-threshold | `examples/lindblad/rotational_cooling_terminal_event_scans.ipynb` |
| Effective-Hamiltonian models | `examples/lindblad/q1_effective_fixed_basis_vs_static_regular_rust.ipynb` |
| Stark curves vs field | `examples/hamiltonian/plot_StarkShift_TlF_J2.py`, `plot_StarkShift_B.py` |
| Detailed field-dependent level analysis | `examples/hamiltonian/j2_mf0_crossing_analysis.ipynb` |
| A field-dressed X→B diagram for one transition | `utils.plotting.plot_transition_level_diagram` |
| Line frequencies and couplings versus E field, for peak assignment | `examples/hamiltonian/optical_field_grid.py` |
| Branching ratios | `examples/couplings/branching_ratios.ipynb` |
| State preparation (SPA) | `examples/spa paper/state_prep_python_example.ipynb` |

## Optional CUDA ODE solver

- Exact CUDA coordinate reduction: `CudaSolverOptions(density_reduction="auto")` (default)
  skips coordinates that stay exactly zero when that is expected to be faster; `True` and
  `False` force it. No magnitude cutoff, all outputs supported, results equal to rounding.
  Support is recomputed for each initial batch chunk.
- Opt-in periodic maps: `prepare_periodic_lindblad_propagator(prepared, period,
  rho0_batch=..., dt=..., parameter_values=...)`, then `.evaluate(initial_states,
  times, t0=...)` or `.density_matrices(...)`. Fixed periodic generator only;
  Gaussian envelopes/noncommensurate drives are rejected. J mixtures and
  duration-only forward velocities reuse maps; changed detuning/power/profile
  needs new preparation. Prefix/remainder phases are directly integrated.
  Full/population/selected outputs only; no photon integral. No default changes.

- **For smooth drives use `fixed_ck54`, with `coupling_precision="single"` from about 30 levels.**
  Against `fixed_tsit5` in double precision it was 2.9x faster on P(2), 3.1x on R(2) and 5.6x on
  R(3), because it is stable at longer steps (3 to 5 ns against 1.75 to 3 ns); density errors at
  3 ns, also at the peak of a beam pass, stayed below 3e-8. For rotational cooling it gains 1.35x
  (2 ns, double), for state cleanup 1 nothing at equal error.
- **Too long a fixed step gives nonsense without an error.** `fixed_tsit5` at 2 ns reached 1e49 on
  P(2) and R(3), and `fixed_ck54` is unstable there at 4 ns. Check that populations sum to 1 and
  compare with a shorter step for every new system and detuning range.
- Use `evolution_device="cuda"`, `solver="fixed_tsit5"` or `"fixed_ck54"`, and
  `cuda_options=CudaSolverOptions(batch_size=512)` in the usual solve/batch/scan APIs.
- Requires the optional CuPy `cuda` (CUDA 12) or `cuda13` extra and a compatible GPU.
  The separate static dense CUDA path uses the PyTorch `gpu` extra.
- These are fixed-step methods: validate `dt`; `abstol`/`reltol` do not control accuracy.
  Check complex coherences as well as populations. CPU defaults remain unchanged.
- Prepared Hamiltonians must be decomposed; execution mode is `expanded_sparse`.
  Affine polarization-switch boundaries are clipped automatically. Declare other
  jumps with `CudaSolverOptions(discontinuities=[...])`.
- `density_saveat=[...]` saves additional packed full-density snapshots in result
  metadata independently of the population/photon output grid. Photon-only output
  does not reduce the evolved coordinates; `density_reduction` does.
- No terminal events or sampled quadrature. Prescribed `step_schedule` is supported.
  See README_OBE_SOLVER.md and benchmarks/CUDA_LIBRARY_INTEGRATION.md.
- CUDA coefficient/H sharing is controlled independently with
  `CudaSolverOptions(coefficient_sharing="auto", hamiltonian_sharing="auto")`;
  use `"off"` to disable either. Shared waveforms/static factors and eligible
  direct-RHS H components preserve the existing physical model and timestep.
  `hamiltonian_sharing="on"` bypasses the arithmetic performance heuristic for
  explicit benchmarking; unsupported factors still fall back. Auto avoids the
  measured multiple-component RC slowdown. See README_OBE_SOLVER.md for budgets
  and chunk diagnostics; independently varied powers do not guarantee a speedup.
- `CudaSolverOptions(coupling_precision="single")` computes the coherences' coupling
  products in FP32 and everything else in FP64. Default `"double"`. Measured on an RTX
  5070 Ti: 1.5-2.5x faster at 38-70 levels with `density_reduction=True`, slower at 10-17
  levels, density differences up to about 1e-7. Compare one run with `"double"` before
  relying on it.
