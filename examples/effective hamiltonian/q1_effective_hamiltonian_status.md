# Q1 Effective Hamiltonian Status

This document summarizes the current `Q1_F1_1o2_F0` fixed-basis compact-interpolated effective Hamiltonian work and the validation notebooks/scripts in this folder.

> The time-dependent numbers were recalculated on 2027-01-01, after the detuning sign and laser
> intensity fixes in `prepare_lindblad_safe_compact_interpolated_model` (see `CHANGELOG.md`).
> Of the validation files, only `validate_q1_instantaneous_sink_truth.py` is still in this folder.
> The static results are from before and have not been repeated.

## Goal

The goal is to propagate a compact Lindblad/OBE model in one fixed reference basis while the electric field changes. This avoids rebuilding and re-diagonalizing the compact system at every RHS call, while keeping the model close to the direct compact calculation at each field.

The current focus is the Lindblad-safe fixed-basis compact interpolation for the `Q1_F1_1o2_F0` transition.

## Current Method

The model is built from compact direct OBE systems at a set of electric-field patch points.

For each patch field:

- Build the direct compact OBE system at that field.
- Embed/reorder the compact basis into a common fixed layout.
- Align the local compact basis to the fixed reference gauge.
- Shift the optical frame into one common laser-frequency reference.
- Scale the optical coupling to one common laser intensity.
- Store Hamiltonian pieces and dissipator data for interpolation.

At runtime:

- Interpolate the internal Hamiltonian block.
- Interpolate the optical coupling block.
- Interpolate the detuning block.
- Interpolate the Lindblad-safe full recycling kernel.
- Factor the interpolated recycling kernel back into collapse operators.
- Build an `OperatorBundle` with real `c_array` collapse operators.

The important point is that the propagating model now uses a real collapse-operator representation again, not a raw dissipator-superoperator override.

## Full Recycling Kernel

Earlier versions used per-target excited-state decay kernels. Those kernels preserved target-resolved decay rates and jump-rate observables, but they were too compressed: they did not encode all coherences in the lower manifold.

The current representation stores a full recycling kernel over collapse-operator matrix entries:

```text
(target_state, source_state)
```

This kernel is PSD-projected and factored back into collapse operators. That preserves the Lindblad-safe structure and the coherence information that per-target kernels can lose.

The old per-target decay kernels are still useful as diagnostics for rates, but they are no longer the source of the propagated dissipator.

## Static Validation

Static validation is in:

- `q1_static_compact_interpolated_validation.ipynb`
- `validate_q1_recycling_kernel.py`

The static comparison checks:

- `fixed_interpolated`: fixed-basis interpolated model evaluated at a field.
- `direct_compact_aligned`: direct compact model built at the same field and aligned into the fixed layout.
- `direct_compact_local_common_frame_rust`: direct compact local model solved through the Rust OBE path, shifted into the same common optical frame.
- `local_compact_bundle` / `local_compact_rust`: solver-path diagnostic comparing SciPy bundle propagation and Rust propagation for the same direct local compact system.

Relevant static diagnostics:

- `dissipator_rel_vs_aligned_c_array`: interpolated recycling-kernel dissipator versus the aligned direct compact collapse-operator dissipator.
- `jump_rate_rel`: jump-rate operator agreement.
- `h_internal_active_rel`, `h_opt_rel`, `h_det_rel`: active Hamiltonian component agreement.
- Observable agreement: photons, integrated excited population, final excited population, trace error.

Removed misleading diagnostics:

- Plain `dissipator_rel`, because it compared against an older superoperator override rather than the collapse-operator representation.
- `liouvillian_rel`, because it was dominated by full-space/reference-layout details not predictive of the propagated observables.
- `h_internal_full_rel`, for the same reason.

Current static script result:

```text
max dissipator_rel_vs_aligned_c_array ~ 1.45e-15
max jump_rate_rel                     ~ 9.29e-16
max h_internal_active_rel             ~ 3.21e-15
```

Static dynamics agreement is also at numerical precision when comparing the fixed-interpolated model to the aligned direct compact model at patch/static fields.

## Time-Dependent Validation

Time-dependent validation is in `validate_q1_instantaneous_sink_truth.py`. It compares with both
references below.

The candidate is:

```text
fixed-basis Lindblad-safe compact interpolation
```

using the production patch grid:

```text
[0, 5, 7, 7.5, 8, 10, 20, 30, 40, 50] V/cm
```

The time-dependent validation cases currently include:

- Linear ramp from `0` to `50 V/cm` over `2 us`.
- Sinusoidal field `25 +/- 20 V/cm` over `2 us`.

## Time-Dependent Reference Tiers

There are now two time-dependent reference tiers.

### Dense Aligned Compact Liouvillian Reference

The first time-dependent reference is not a fully continuous direct compact solve that rebuilds the exact compact model inside every RHS evaluation. That would be extremely expensive.

Instead, the script builds a denser direct compact reference grid:

```text
0 to 50 V/cm, default 41 points
```

At each reference field:

- Build the direct compact OBE system at that field.
- Align/embed it into the same fixed basis layout.
- Shift it into the same common optical frame.
- Build the direct compact Liouvillian and jump-rate operator.

During propagation, the reference RHS linearly interpolates these direct aligned compact Liouvillians on the dense grid.

So the base truth is:

```text
dense-grid direct compact aligned reference
```

not:

```text
exact continuous direct compact OBE rebuilt at every solver step
```

This means the time-dependent comparison measures the candidate production patch-grid interpolation against a much denser direct compact interpolation. It is a practical convergence reference, not an analytic exact solution.

In `validate_q1_instantaneous_sink_truth.py` this reference is the same fixed-basis model on a uniform
grid, chosen with `--fixed-basis-reference-points`. It cannot show errors that both grids share, such
as a wrong detuning sign; the instantaneous-basis reference can.

Increasing the number of points makes this reference closer to the continuous direct compact model but increases setup time.

### Instantaneous-Basis Sink Reference

The more physically meaningful compact reference is:

```text
dense-grid instantaneous compact basis + gauge Hamiltonian + field-dependent sink decay
```

This reference is implemented in:

```text
validate_q1_instantaneous_sink_truth.py
```

At each reference field it builds the instantaneous compact basis and stores:

- instantaneous Hamiltonian terms,
- moving-basis gauge connection,
- dissipator and jump-rate operator,
- sink channels for omitted lower `J` manifolds.

During propagation it uses:

```text
H(t) = H_inst(E(t)) + H_gauge(E(t), dE/dt)
```

where the gauge term accounts for motion of the instantaneous basis.

The laser has a fixed frequency and intensity, set at the master field of `10 V/cm`. The instantaneous
model itself refers the detuning and the Rabi rate to the main pair at each field, so the script
corrects both: the detuning by the line shift (-0.83 MHz from 10 to 50 V/cm) and the coupling by the
change of the main coupling (0.278 to 0.120).

For this Q1 setup, the sink channels correspond to omitted lower:

```text
X, J=0
X, J=2
```

The sink populations are part of the effective density matrix as dissipative-only states. This captures field-dependent decay into those omitted manifolds without coherently propagating their GHz-scale dynamics.

This is still not a full physical-basis all-`J` OBE. It is the best practical compact truth currently implemented.

## Current Time-Dependent Results

Command:

```text
validate_q1_instantaneous_sink_truth.py --reference-points 41 --fixed-basis-reference-points 41
```

Relative errors of the production grid, except for the sink population:

| Reference | Case | Photons | Max excited trace | Final excited | Final sink (absolute) |
|---|---|---|---|---|---|
| Instantaneous basis | ramp 0 -> 50 V/cm | 3.5e-4 | 2.2e-4 | 1.1e-3 | 4.7e-7 |
| Instantaneous basis | sinusoid 25 +/- 20 V/cm | -5.1e-4 | 7.1e-4 | 1.7e-3 | 1.1e-6 |
| Dense fixed basis | ramp 0 -> 50 V/cm | 3.6e-4 | 2.2e-4 | 1.4e-3 | 4.7e-7 |
| Dense fixed basis | sinusoid 25 +/- 20 V/cm | -5.0e-4 | 7.0e-4 | 1.7e-3 | 1.1e-6 |

The excited integral has the same relative errors as the photons. Final excited-state errors look
larger because the final excited population is small.

Finer candidate grids and the gauge term, against a 21-point instantaneous-basis reference:

```text
validate_q1_instantaneous_sink_truth.py --reference-points 21 \
  --candidate-grids production uniform_2p5 uniform_1p25 --gauge-ablation
```

| Photons, relative | Ramp | Sinusoid |
|---|---|---|
| production grid | 2.3e-4 | -5.2e-4 |
| uniform 2.5 V/cm | -7.6e-5 | -4.2e-5 |
| uniform 1.25 V/cm | -1.3e-4 | -1.9e-5 |
| reference with against without gauge term | -1.4e-2 | -2.5e-2 |

The gauge term is a percent-level effect here and cannot be left out of the instantaneous-basis model.

The same comparison shows that both corrections for the fixed laser matter (production grid, 21-point
reference). If the reference has

| | Ramp | Sinusoid |
|---|---|---|
| both corrections | 2.3e-4 | -5.2e-4 |
| no line shift | 4.8e-3 | 4.2e-3 |
| the line shift with the opposite sign | 1.2e-2 | 1.0e-2 |
| no intensity scaling | 3.2e-2 | 3.6e-2 |

the photon errors are as listed.

## Interpretation

The static validation is now very strong: the full recycling-kernel path reproduces the direct aligned compact collapse-operator representation at numerical precision.

The time-dependent errors come from the production patch grid. Both references give the same errors,
and a uniform 2.5 V/cm grid reduces them to about 1e-4 or less. At that level the 21-point reference
limits the comparison: its own grid is 2.5 V/cm too.

Both references use the same excited levels as the candidate, so they cannot show what the left-out
levels contribute. For Q(1) F1'=3/2 F'=1 at 200 V/cm that is large: the opposite-parity levels raise the
photons from 0.278 to 0.320, and F'=2 to 0.329 (`examples/lindblad/q1_adiabatic_dressed_frame.ipynb`).
The model keeps the opposite-parity levels by default (`retain_opposite_parity_levels`), and all numbers
above include them; the F'=2 levels stay left out. For Q(1) F1'=1/2 F'=0 the opposite parity changes the
photons by about 0.1% at most up to 50 V/cm.

## Next Steps

Likely next improvements:

- Increase or adapt the production patch grid where field dependence is strongest.
- Compare with an 81-point reference to estimate the error of the references themselves.
- Add targeted patch points along actual experimental field trajectories.
- Audit the older superoperator override path separately, since it can differ from the stored collapse-operator representation at some fields.
