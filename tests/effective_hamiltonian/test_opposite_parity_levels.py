"""The effective models keep the opposite-parity excited levels by default."""

import numpy as np
import pytest
from scipy.linalg import expm

from centrex_tlf import couplings, states, transitions
from centrex_tlf.effective_hamiltonian import (
    build_compact_reference_decomposed_bundle,
    prepare_instantaneous_interpolated_effective_model,
    prepare_interpolated_effective_model,
    prepare_lindblad_safe_compact_interpolated_model,
)
from centrex_tlf.effective_hamiltonian.operator_bundle import _compact_transition_frequency

MAGNETIC_FIELD = (0.0, 0.0, 1e-3)
RABI = 2 * np.pi * 1.6e6


def final_sector_populations(bundle, ground, excited, rabi, detuning):
    """Ground, excited and lost population after 20 us, from equal ground populations."""
    n = bundle.h_internal.shape[0]
    rho = np.zeros((n, n), dtype=np.complex128)
    rho[ground, ground] = 1.0 / len(ground)
    liouvillian = bundle.liouvillian_superoperator(rabi_rate=rabi, detuning=detuning)
    final = (expm(liouvillian * 20e-6) @ rho.ravel()).reshape(n, n)
    populations = np.real(np.diag(final))
    in_ground = populations[ground].sum()
    in_excited = populations[excited].sum()
    return np.array([in_ground, in_excited, populations.sum() - in_ground - in_excited])


@pytest.mark.parametrize(
    ("transition", "polarization", "fields"),
    [
        (transitions.Q1_F1_3o2_F1, couplings.polarization_Z, (0.0, 50.0, 200.0)),
        (transitions.Q1_F1_3o2_F1, couplings.polarization_X, (150.0, 200.0)),
        (transitions.R0_F1_3o2_F2, couplings.polarization_Z, (0.0, 200.0)),
    ],
)
def test_fixed_laser_model_matches_separate_builds(transition, polarization, fields):
    """At every field point the model equals a normal build driven by the same laser."""
    model = prepare_lindblad_safe_compact_interpolated_model(
        field_points=fields,
        transition=transition,
        optical_polarization=polarization,
        magnetic_field=MAGNETIC_FIELD,
        master_field=fields[-1],
        grid_variation_warning_threshold=None,
        retain_opposite_parity_levels=True,
    )
    for patch, field in zip(model.patches, fields):
        system, bundle = build_compact_reference_decomposed_bundle(
            transition=transition,
            optical_polarization=polarization,
            electric_field=(0.0, 0.0, field),
            magnetic_field=MAGNETIC_FIELD,
            retain_opposite_parity_levels=True,
        )
        ground = states.QuantumSelector(
            J=transition.J_ground, electronic=states.ElectronicState.X
        ).get_indices(system.QN)
        expected = final_sector_populations(
            bundle,
            np.asarray(ground),
            bundle.excited_indices,
            RABI * complex(system.couplings[0].main_coupling) / model.reference_main_coupling,
            model.common_omega_reference - _compact_transition_frequency(system),
        )
        result = final_sector_populations(
            patch.bundle, model.ground_indices, model.excited_indices, RABI, 0.0
        )
        np.testing.assert_allclose(result, expected, atol=1e-8)


@pytest.mark.parametrize(
    "prepare",
    [
        prepare_interpolated_effective_model,
        prepare_lindblad_safe_compact_interpolated_model,
        prepare_instantaneous_interpolated_effective_model,
    ],
)
def test_parity_partners_are_kept_unless_switched_off(prepare):
    arguments = dict(
        field_points=(195.0, 200.0),
        transition=transitions.Q1_F1_3o2_F1,
        optical_polarization=couplings.polarization_Z,
        magnetic_field=MAGNETIC_FIELD,
        master_field=200.0,
    )
    one_parity = prepare(**arguments, retain_opposite_parity_levels=False)
    assert len(one_parity.excited_indices) == 3
    model = prepare(**arguments)
    assert len(model.excited_indices) == 6
    # The basis vectors are complete enough to stay normalized.
    for patch in model.patches:
        basis = getattr(patch, "aligned_basis_vectors", None)
        if basis is None:
            basis = patch.full_basis_vectors
        norms = np.linalg.norm(basis[:, model.excited_indices], axis=0)
        np.testing.assert_allclose(norms, 1.0, atol=1e-2)
