"""Pinning tests for the interpolated effective-model preparation path.

`prepare_interpolated_effective_model` and
`prepare_lindblad_safe_compact_interpolated_model` were previously uncovered --
the only test in this directory (`test_grid_diagnostics.py`) builds synthetic
2x2 bundles by hand and exercises the diagnostics helper, not the prep path.
These tests pin the structure and the numerics that the prep path produces so
that refactors of it (hoisting field-independent work out of the per-point
loop, reusing already-built systems, parallelising the loop) can be checked.

Rather than golden magic numbers, these pin *invariants* and *equivalences*.
Bundle entries depend on eigenvectors, which for near-degenerate +-mF pairs are
BLAS-build sensitive (see AGENTS.md), so the magnetic field here is 1e-3 G --
large enough to lift the degeneracy properly -- and the assertions avoid
individual off-diagonal amplitudes.

The builds are slow (~0.6 s per field point per build), so both models are
built once at module scope.
"""

from __future__ import annotations

import warnings
from dataclasses import replace

import numpy as np
import pytest

from centrex_tlf import couplings, states, transitions
from centrex_tlf.couplings.coupling_matrix import WeakMainCouplingWarning
from centrex_tlf.effective_hamiltonian.compact_reference import (
    build_compact_reference_decomposed_bundle,
)
from centrex_tlf.effective_hamiltonian.operator_bundle import (
    _compact_transition_frequency,
    _scale_bundle_to_reference_intensity,
)
from centrex_tlf.effective_hamiltonian.preparation import (
    prepare_interpolated_effective_model,
    prepare_lindblad_safe_compact_interpolated_model,
)

TRANSITION = transitions.Q1_F1_3o2_F2
FIELD_POINTS = (100.0, 150.0, 200.0)
MASTER_FIELD = 150.0
# Not the 1e-5 G placeholder: at that field the +-mF eigenvectors are only
# determined to ~1e-4..1e-2 and vary with the BLAS build.
MAGNETIC_FIELD = (0.0, 0.0, 1e-3)


@pytest.fixture(scope="module")
def polarization() -> couplings.Polarization:
    return couplings.Polarization(
        np.array([0.0, 0.0, 1.0], dtype=np.complex128), name="Z"
    )


@pytest.fixture(scope="module")
def base_model(polarization):
    return prepare_interpolated_effective_model(
        field_points=FIELD_POINTS,
        transition=TRANSITION,
        optical_polarization=polarization,
        magnetic_field=MAGNETIC_FIELD,
        master_field=MASTER_FIELD,
    )


@pytest.fixture(scope="module")
def safe_model(polarization):
    return prepare_lindblad_safe_compact_interpolated_model(
        field_points=FIELD_POINTS,
        transition=TRANSITION,
        optical_polarization=polarization,
        magnetic_field=MAGNETIC_FIELD,
        master_field=MASTER_FIELD,
    )


def test_base_model_grid_layout(base_model):
    np.testing.assert_allclose(base_model.field_points, np.array(FIELD_POINTS))
    assert base_model.master_field == MASTER_FIELD
    assert len(base_model.patches) == len(FIELD_POINTS)
    for patch, field_z in zip(base_model.patches, FIELD_POINTS):
        np.testing.assert_allclose(patch.electric_field, [0.0, 0.0, field_z])


def test_base_model_index_sets_are_disjoint_and_in_range(base_model):
    n = base_model.n_effective_states
    ground = base_model.ground_indices
    sink = base_model.sink_indices
    excited = base_model.excited_indices
    for name, indices in (("ground", ground), ("sink", sink), ("excited", excited)):
        assert indices.size > 0, f"{name} index set is empty"
        assert indices.min() >= 0 and indices.max() < n, f"{name} index out of range"
    combined = np.concatenate([ground, sink, excited])
    assert combined.size == np.unique(combined).size, "index sets overlap"
    assert base_model.ground_main_index in ground.tolist()


def test_every_patch_shares_one_operator_shape(base_model):
    n = base_model.n_effective_states
    n_parent = len(base_model.parent_basis_qn)
    for patch in base_model.patches:
        bundle = patch.bundle
        assert bundle.h_internal.shape == (n, n)
        assert bundle.h_opt.shape == (n, n)
        assert bundle.h_det.shape == (n, n)
        # Columns are the effective states, rows the parent basis they are
        # expressed in, so this is (n_parent, n) and not square.
        assert patch.aligned_basis_vectors.shape == (n_parent, n)


def test_patch_operators_are_hermitian(base_model):
    for patch in base_model.patches:
        bundle = patch.bundle
        for name in ("h_internal", "h_opt", "h_det"):
            operator = np.asarray(getattr(bundle, name), dtype=np.complex128)
            np.testing.assert_allclose(
                operator, operator.conj().T, atol=1e-8, err_msg=f"{name} not Hermitian"
            )


def test_decay_rates_are_non_negative(base_model):
    for patch in base_model.patches:
        bundle = patch.bundle
        assert np.all(np.asarray(bundle.excited_to_ground_rates_hz) >= -1e-9)
        assert np.all(np.asarray(bundle.excited_to_sink_rates_hz) >= -1e-9)


def test_patch_transition_frequencies_match_independent_rebuild(
    safe_model, polarization
):
    """Pin the frequencies against a from-scratch rebuild of each patch.

    `prepare_lindblad_safe_compact_interpolated_model` used to obtain these by
    rebuilding every patch a second time, after
    `prepare_interpolated_effective_model` had already built them. This test
    pins the values against that independent rebuild so the duplicate build can
    be removed without changing results.
    """
    rebuilt = []
    for field_z in np.asarray(safe_model.field_points, dtype=np.float64).tolist():
        system, _ = build_compact_reference_decomposed_bundle(
            transition=TRANSITION,
            optical_polarization=polarization,
            electric_field=np.array([0.0, 0.0, float(field_z)], dtype=np.float64),
            magnetic_field=np.asarray(MAGNETIC_FIELD, dtype=np.float64),
        )
        rebuilt.append(_compact_transition_frequency(system))
    np.testing.assert_allclose(
        np.asarray(safe_model.patch_transition_frequencies, dtype=np.float64),
        np.asarray(rebuilt, dtype=np.float64),
        rtol=1e-12,
        atol=0.0,
    )


def test_common_omega_reference_is_the_master_point(safe_model):
    field_points = np.asarray(safe_model.field_points, dtype=np.float64)
    master_index = int(np.argmin(np.abs(field_points - safe_model.master_field)))
    assert safe_model.common_omega_reference == pytest.approx(
        float(safe_model.patch_transition_frequencies[master_index]), rel=1e-12
    )


def test_safe_model_matches_base_model_layout(safe_model, base_model):
    np.testing.assert_allclose(safe_model.field_points, base_model.field_points)
    np.testing.assert_array_equal(
        safe_model.ground_indices, base_model.ground_indices
    )
    np.testing.assert_array_equal(safe_model.sink_indices, base_model.sink_indices)
    np.testing.assert_array_equal(
        safe_model.excited_indices, base_model.excited_indices
    )
    assert safe_model.ground_main_index == base_model.ground_main_index
    assert safe_model.n_effective_states == base_model.n_effective_states
    np.testing.assert_array_equal(
        safe_model.target_indices,
        np.concatenate([base_model.ground_indices, base_model.sink_indices]),
    )


def _weak_scan_line_position_MHz(model, field_z: float, ground_index: int) -> float:
    """Detuning of the excitation maximum for a weak laser, starting in one level.

    The excited population averaged over exp(-s t) needs one linear solve per
    detuning, ``s (s - L)^-1 rho0``, and peaks at the same place as a time
    evolution of duration ~1/s.
    """
    bundle = model.effective_bundle(field_z)
    n_states = model.n_effective_states
    rho0 = np.zeros((n_states, n_states), dtype=np.complex128)
    rho0[ground_index, ground_index] = 1.0
    rate = 1 / 20e-6
    detunings = np.arange(-1.0, 1.01, 0.1)
    excited = []
    for detuning in detunings:
        liouvillian = bundle.liouvillian_superoperator(
            rabi_rate=1e5, detuning=2 * np.pi * 1e6 * detuning
        )
        rho = np.linalg.solve(
            rate * np.eye(n_states**2) - liouvillian, rate * rho0.reshape(-1)
        ).reshape(n_states, n_states)
        excited.append(np.real(np.diag(rho))[model.excited_indices].sum())
    peak = int(np.argmax(excited))
    assert 0 < peak < len(detunings) - 1, "line lies outside the scan"
    a, b, _ = np.polyfit(
        detunings[peak - 1 : peak + 2], np.asarray(excited)[peak - 1 : peak + 2], 2
    )
    return float(-b / (2 * a))


def test_fixed_laser_sees_the_line_move_with_the_field(safe_model):
    """The line must appear at its own shift from the reference-field line."""
    reference = safe_model.patches[FIELD_POINTS.index(MASTER_FIELD)].bundle
    energies = np.real(np.diag(reference.h_internal))
    # The main ground level has zero energy at the reference field. It is not
    # `ground_main_index`, which is the most strongly driven level and has its
    # line elsewhere.
    ground = [i for i in safe_model.ground_indices if abs(energies[i]) < 1e3]
    assert len(ground) == 1

    shifts = (
        np.asarray(safe_model.patch_transition_frequencies)
        - safe_model.common_omega_reference
    ) / (2 * np.pi * 1e6)
    assert np.max(np.abs(shifts)) > 0.3  # otherwise the sign is not tested
    for field_z, shift in zip(FIELD_POINTS, shifts):
        line = _weak_scan_line_position_MHz(safe_model, field_z, ground[0])
        assert line == pytest.approx(shift, abs=0.02)


def test_constant_rabi_rate_means_constant_laser_field(safe_model):
    """The coupling must follow the dipole matrix elements as the field changes.

    Checked against `build_optical_field_grid`, which tracks the same levels with
    separate code and does not normalize to a main coupling. The summed strength is
    compared because the fixed basis mixes levels within the manifolds.
    """
    grid = transitions.build_optical_field_grid(1, max(FIELD_POINTS))
    strengths = np.array(
        [
            sum(
                component.strength
                for component in grid.components(TRANSITION, field_z)
                if component.q == 0
            )
            for field_z in FIELD_POINTS
        ]
    )
    block = np.ix_(safe_model.ground_indices, safe_model.excited_indices)
    model_strengths = np.array(
        [np.sum(np.abs(patch.bundle.h_opt[block]) ** 2) for patch in safe_model.patches]
    )
    np.testing.assert_allclose(
        model_strengths / model_strengths[1], strengths / strengths[1],
        rtol=2e-3,
    )
    for patch in safe_model.patches:
        h_opt = patch.bundle.h_opt
        np.testing.assert_allclose(h_opt, h_opt.conj().T, atol=1e-12)


def test_intensity_scaling_undoes_the_main_coupling_division(safe_model):
    """Also when the main coupling changes sign or phase between field points."""
    bundle = safe_model.patches[0].bundle
    excited = np.asarray(bundle.excited_indices)
    lower = np.setdiff1d(np.arange(bundle.h_opt.shape[0]), excited)
    dipoles = np.random.default_rng(1).normal(size=(lower.size, excited.size))

    def divided_by(main_coupling):
        h_opt = np.zeros_like(bundle.h_opt, dtype=np.complex128)
        h_opt[np.ix_(lower, excited)] = dipoles / main_coupling
        return replace(bundle, h_opt=h_opt + h_opt.conj().T)

    reference = divided_by(0.2).h_opt
    for main_coupling in (0.2, 0.01, -0.01, 0.1j):
        scaled = _scale_bundle_to_reference_intensity(
            divided_by(main_coupling),
            main_coupling=main_coupling,
            reference_main_coupling=0.2,
        )
        np.testing.assert_allclose(scaled.h_opt, reference, atol=1e-12)


def _r4_main_pair(F1_ground, F_ground):
    """An mF = 0 main pair of R(4) F1'=9/2 F'=4."""
    ground = states.generate_coupled_states_X(
        states.QuantumSelector(
            electronic=states.ElectronicState.X,
            J=4, F1=F1_ground, F=F_ground, mF=0, P=1, Ω=0,
        )
    )
    excited = states.generate_coupled_states_B(
        states.QuantumSelector(
            electronic=states.ElectronicState.B, J=5, F1=9 / 2, F=4, mF=0, P=-1, Ω=1
        )
    )
    return {
        "ground_main": 1 * next(iter(ground)),
        "excited_main": 1 * next(iter(excited)),
    }


# Weak at 150 V/cm, and pruned from the coupling matrix at 197 V/cm, just below the
# field where its coupling changes sign.
WEAK_PAIR = _r4_main_pair(9 / 2, 5)
STRONG_PAIR = _r4_main_pair(7 / 2, 3)
R4 = dict(
    transition=transitions.OpticalTransition(
        transitions.OpticalTransitionType.R, 4, 9 / 2, 4
    ),
    optical_polarization=couplings.polarization_Z,
    magnetic_field=MAGNETIC_FIELD,
)


def _prepare_r4(
    prepare=prepare_lindblad_safe_compact_interpolated_model,
    *,
    field_points=(150.0, 197.0),
    **kwargs,
):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = prepare(**R4, field_points=field_points, **kwargs)
    return model, [
        str(w.message) for w in caught if issubclass(w.category, WeakMainCouplingWarning)
    ]


@pytest.fixture(scope="module")
def weak_pair_model():
    return _prepare_r4(**WEAK_PAIR, master_field=150.0)


def test_weak_pair_warns_only_at_the_reference_field(weak_pair_model):
    model, messages = weak_pair_model
    assert len(messages) == 1
    assert "is weak" in messages[0] and "choosing another master_field" in messages[0]
    norms = [np.linalg.norm(patch.bundle.h_opt) for patch in model.patches]
    assert norms[1] == pytest.approx(norms[0], rel=0.02)


def test_pruned_pair_at_the_reference_field_warns():
    _, messages = _prepare_r4(**WEAK_PAIR, master_field=197.0, weak_main_fraction=0)
    assert len(messages) == 1
    assert "pruned" in messages[0] and "choosing another master_field" in messages[0]


def test_other_interpolated_models_warn_at_every_field_point():
    """Their Rabi rate refers to the main pair at each field point."""
    _, messages = _prepare_r4(
        prepare_interpolated_effective_model, **WEAK_PAIR, master_field=150.0
    )
    assert len(messages) == 2


def test_weak_main_fraction_silences_an_intended_weak_pair():
    model, messages = _prepare_r4(**WEAK_PAIR, master_field=150.0, weak_main_fraction=0)
    assert messages == []
    assert abs(model.reference_main_coupling) < 0.01


def test_explicit_main_pair_changes_only_the_references(weak_pair_model):
    """Same laser and molecule, so only the Rabi rate and detuning origins move."""
    default, _ = weak_pair_model
    model, messages = _prepare_r4(master_field=150.0, **STRONG_PAIR)
    assert messages == []
    assert abs(model.reference_main_coupling) > 0.5
    # h_opt times the reference coupling is the coupling per unit laser field.
    block = np.ix_(default.ground_indices, default.excited_indices)
    for patch, default_patch in zip(model.patches, default.patches):
        np.testing.assert_allclose(
            np.linalg.norm(patch.bundle.h_opt[block])
            * abs(model.reference_main_coupling),
            np.linalg.norm(default_patch.bundle.h_opt[block])
            * abs(default.reference_main_coupling),
            rtol=1e-6,
        )
    # Another ground level, so the line frequency differs.
    assert abs(model.common_omega_reference - default.common_omega_reference) > 1e3


def test_main_pair_must_be_complete():
    with pytest.raises(ValueError, match="both ground_main and excited_main"):
        prepare_lindblad_safe_compact_interpolated_model(
            **R4, field_points=(150.0, 197.0), ground_main=STRONG_PAIR["ground_main"]
        )


def test_line_shift_does_not_depend_on_the_main_pair():
    """Also when the builder replaces a weak default pair at some field points only."""
    shifts = []
    for pair in ({}, STRONG_PAIR):
        model, _ = _prepare_r4(field_points=(50.0, 200.0), master_field=50.0, **pair)
        lines = []
        for patch in model.patches:
            energies = np.real(np.diag(patch.bundle.h_internal))
            lines.append(
                energies[model.excited_indices].mean()
                - energies[model.ground_indices].mean()
            )
        shifts.append((lines[1] - lines[0]) / (2 * np.pi * 1e6))
    assert abs(shifts[1]) > 0.1
    assert shifts[0] == pytest.approx(shifts[1], abs=0.002)


@pytest.mark.parametrize(
    "vector, name", [([1, 0, 0], "X"), ([0, 1, 0], "Y"), ([1, 0, 1], "XZ")]
)
def test_other_polarizations_drive_the_model(vector, name):
    """Their summed strength must match the separately calculated field grid."""
    light = couplings.Polarization(
        np.array(vector, dtype=np.complex128) / np.linalg.norm(vector), name=name
    )
    model = prepare_lindblad_safe_compact_interpolated_model(
        field_points=FIELD_POINTS[:2],
        transition=TRANSITION,
        optical_polarization=light,
        magnetic_field=MAGNETIC_FIELD,
        master_field=FIELD_POINTS[0],
    )
    weights = {0: abs(light.vector[2]) ** 2}
    weights[1] = weights[-1] = (1 - weights[0]) / 2
    grid = transitions.build_optical_field_grid(1, max(FIELD_POINTS))
    block = np.ix_(model.ground_indices, model.excited_indices)
    for field_z, patch in zip(FIELD_POINTS, model.patches):
        strength = sum(
            component.strength * weights[component.q]
            for component in grid.components(TRANSITION, field_z)
        )
        coupling = patch.bundle.h_opt[block] * abs(model.reference_main_coupling)
        assert np.sum(np.abs(coupling) ** 2) == pytest.approx(strength, rel=5e-3)


def test_line_frequency_follows_a_replaced_default_pair():
    """A weak default pair is replaced in the build, and the frequency must follow it."""
    kwargs = dict(R4, electric_field=(0.0, 0.0, 200.0))
    with pytest.warns(WeakMainCouplingWarning, match="is replaced by"):
        default, _ = build_compact_reference_decomposed_bundle(**kwargs)
    used = default.couplings[0]
    assert (used.ground_main.largest.F1, used.ground_main.largest.F) == (7 / 2, 3)

    def frequency_MHz(pair):
        system, _ = build_compact_reference_decomposed_bundle(
            **kwargs, **pair, weak_main_fraction=0
        )
        return _compact_transition_frequency(system) / (2 * np.pi * 1e6)

    frequency = _compact_transition_frequency(default) / (2 * np.pi * 1e6)
    assert frequency == pytest.approx(frequency_MHz(STRONG_PAIR), abs=1e-3)
    # The original default pair lies 0.65 MHz away.
    assert abs(frequency - frequency_MHz(WEAK_PAIR)) > 0.5
