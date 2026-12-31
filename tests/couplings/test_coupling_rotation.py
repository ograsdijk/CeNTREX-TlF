"""Turning the static fields and the light together about z must not change any coupling."""

import numpy as np
import pytest

from centrex_tlf import couplings, hamiltonian, lindblad, states, transitions
from centrex_tlf.couplings import coupling_matrix
from centrex_tlf.couplings.polarization import Polarization

S = 1 / np.sqrt(2)
POLARIZATIONS = {
    "x": [1, 0, 0],
    "y": [0, 1, 0],
    "z": [0, 0, 1],
    "x+z": [S, 0, S],
    "y+z": [0, S, S],
    "circular xy": [S, 1j * S, 0],
    "circular xz": [S, 0, 1j * S],
    "elliptical": [0.6, 0.3 - 0.4j, 0.2 + 0.59j],
}


def rotate(vector, angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ np.asarray(vector)


@pytest.fixture(scope="module")
def dressed_states():
    """Function giving the X (J = 0, 1) and B (J = 1) eigenstates in fields (E, B)."""
    X = states.generate_coupled_states_ground([0, 1])
    B = states.generate_coupled_states_B(states.QuantumSelector(J=1, P=[-1, 1], Ω=1))
    X, B = list(X), list(B)
    uncoupled = list(states.generate_uncoupled_states_ground([0, 1]))
    H_X = hamiltonian.generate_uncoupled_hamiltonian_X_function(
        hamiltonian.generate_uncoupled_hamiltonian_X(uncoupled)
    )
    H_B = hamiltonian.generate_coupled_hamiltonian_B_function(
        hamiltonian.generate_coupled_hamiltonian_B(B)
    )
    index = {state: i for i, state in enumerate(uncoupled)}
    transform = np.zeros((len(uncoupled), len(X)), dtype=complex)
    for j, state in enumerate(X):
        for amplitude, basis in (1 * state).transform_to_uncoupled().data:
            transform[index[basis], j] = amplitude

    def solve(E, B_field):
        H = transform.conj().T @ H_X(E, B_field) @ transform
        ground = np.linalg.eigh((H + H.conj().T) / 2)[1]
        excited = np.linalg.eigh(H_B(E, B_field))[1]
        return hamiltonian.matrix_to_states(ground, X), hamiltonian.matrix_to_states(excited, B)

    return solve


@pytest.mark.parametrize("backend", ["rust", "python"])
@pytest.mark.parametrize("name", POLARIZATIONS)
def test_strengths_do_not_change_under_rotation(dressed_states, monkeypatch, name, backend):
    if backend == "python":
        monkeypatch.setattr(coupling_matrix, "HAS_RUST", False)
    elif not coupling_matrix.HAS_RUST:
        pytest.skip("Rust extension not installed")
    E, B, pol = np.array([60.0, 0, 190]), np.array([3.0, 0, 5]), POLARIZATIONS[name]

    def strengths(angle):
        ground, excited = dressed_states(rotate(E, angle), rotate(B, angle))
        matrix = couplings.generate_coupling_matrix(
            ground + excited, ground, excited, pol_vec=rotate(pol, angle)
        )
        np.testing.assert_allclose(matrix, matrix.conj().T, atol=1e-14)
        return np.abs(matrix[: len(ground), len(ground) :]) ** 2

    reference = strengths(0.0)
    assert reference.max() > 0.05
    for angle in (0.7, np.pi / 2):
        np.testing.assert_allclose(strengths(angle), reference, atol=1e-6)


def test_coupling_element_matches_the_matrix(dressed_states):
    ground, excited = dressed_states(np.array([20.0, 50, 190]), np.array([0, 3.0, 5]))
    pol = np.array(POLARIZATIONS["elliptical"])
    matrix = couplings.generate_coupling_matrix(ground + excited, ground, excited, pol_vec=pol)
    for g, e in ((0, 0), (3, 7), (10, 12)):
        element = coupling_matrix.coupling_element(ground[g], excited[e], pol)
        assert element == pytest.approx(matrix[g, len(ground) + e], abs=1e-12)


def test_main_coupling_and_fields_do_not_change_under_rotation():
    transition = transitions.P2_F1_3o2_F1
    ground = 1 * next(iter(states.generate_coupled_states_X(states.QuantumSelector(
        electronic=states.ElectronicState.X, J=2, F1=5 / 2, F=2, mF=0, P=transition.P_ground))))
    excited = 1 * next(iter(states.generate_coupled_states_B(states.QuantumSelector(
        electronic=states.ElectronicState.B, J=1, F1=3 / 2, F=1, mF=0, P=transition.P_excited))))

    def build(angle):
        pol = Polarization(rotate(POLARIZATIONS["circular xz"], angle), name="p")
        system = lindblad.generate_OBE_system_transitions(
            [transition],
            couplings.generate_transition_selectors(
                [transition], [[pol]], ground_mains=[ground], excited_mains=[excited]
            ),
            qn_compact=True,
            E=np.array([0.0, 0, 200]),
            B=rotate([0.5, 0, 0.5], angle),
            retain_opposite_parity_levels=True,
        )
        coupling = system.couplings[0]
        return abs(coupling.main_coupling), np.abs(coupling.fields[0].field)

    main, field = build(0.0)
    main_rotated, field_rotated = build(0.7)
    assert main_rotated == pytest.approx(main, rel=1e-5)
    np.testing.assert_allclose(main_rotated * field_rotated, main * field, atol=1e-5)
