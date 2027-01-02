import pickle
import warnings
from pathlib import Path

import numpy as np
import pytest

from centrex_tlf import hamiltonian, states, transitions
from centrex_tlf.hamiltonian.reduced_hamiltonian import (
    ReducedHamiltonian,
    ReducedHamiltonianTotal,
)


def _x_reference_shift(qn):
    """Convert the old fixture's diagonal rotational term to H&N in rad/s."""
    shift = []
    for state in qn:
        basis = state.largest
        L = basis.J * (basis.J + 1) if basis.electronic_state == states.ElectronicState.X else 0
        shift.append(41.75 * L - 19.4285 * L**2 - 0.00205386 * L**3)
    return np.diag(2 * np.pi * np.array(shift))


def test_generate_reduced_X_hamiltonian():
    X_states_approx = states.generate_coupled_states_ground(Js=[0, 1, 2, 3])

    H_reduced = hamiltonian.reduced_hamiltonian.generate_reduced_X_hamiltonian(
        X_states_approx=X_states_approx,
        Jmin=0,
        Jmax=3,
    )

    with open(Path(__file__).parent / "X_reduced.pkl", "rb") as f:
        H_reduced_test: hamiltonian.reduced_hamiltonian.ReducedHamiltonian = (
            pickle.load(f)
        )

    # The diagonalization can choose slightly different vectors in nearly
    # degenerate subspaces on different LAPACK platforms. Compare the spectrum
    # instead of raw matrix elements.
    np.testing.assert_allclose(
        np.sort(np.linalg.eigvalsh(H_reduced.H)),
        np.sort(np.linalg.eigvalsh(H_reduced_test.H + _x_reference_shift(H_reduced_test.QN_basis))),
        rtol=1e-15,
        atol=5e-2,
    )
    # assert np.allclose(H_reduced.V, H_reduced_test.V)
    assert len(H_reduced.QN_basis) == len(H_reduced_test.QN_basis)
    assert len(H_reduced.QN_construct) == len(H_reduced_test.QN_construct)
    assert H_reduced.QN_construct == H_reduced_test.QN_construct

    state_vectors = np.array(
        [s.state_vector(H_reduced.QN_basis) for s in H_reduced_test.QN_basis]
    )

    assert np.allclose(np.trace(state_vectors), len(state_vectors), rtol=1e-6)


def test_generate_reduced_B_hamiltonian_omega():
    # omega basis
    B_states_approx = states.generate_coupled_states_excited(
        Js=[1, 2, 3], Ps=None, Omegas=[-1, 1]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        H_reduced_omega = (
            hamiltonian.reduced_hamiltonian.generate_reduced_B_hamiltonian(
                B_states_approx=B_states_approx, Jmin=1, Jmax=5, rtol=1e-5
            )
        )

    with open(Path(__file__).parent / "B_reduced_omega.pkl", "rb") as f:
        H_reduced_test_omega: hamiltonian.reduced_hamiltonian.ReducedHamiltonian = (
            pickle.load(f)
        )

    # In the omega-basis path the Hamiltonian is intentionally not reduced, and
    # degenerate partner states can be returned in either order. Compare the
    # spectrum instead of raw diagonal ordering.
    np.testing.assert_allclose(
        np.sort(np.linalg.eigvalsh(H_reduced_omega.H)),
        np.sort(np.linalg.eigvalsh(H_reduced_test_omega.H)),
        rtol=1e-15,
        # Rounding on 1e12 rad/s eigenvalues reaches 7e-3 and depends on BLAS threads.
        atol=5e-2,
    )
    # assert np.allclose(H_reduced_omega.V, H_reduced_test_omega.V)
    assert len(H_reduced_omega.QN_basis) == len(H_reduced_test_omega.QN_basis)
    assert len(H_reduced_omega.QN_construct) == len(H_reduced_test_omega.QN_construct)
    assert H_reduced_omega.QN_construct == H_reduced_test_omega.QN_construct

    state_vectors = np.array(
        [
            s.state_vector(H_reduced_omega.QN_basis)
            for s in H_reduced_omega.QN_basis
        ]
    )

    assert np.allclose(np.trace(state_vectors), len(state_vectors), rtol=1e-6)


def test_generate_reduced_B_hamiltonian_parity():
    # parity basis
    B_states_approx = states.generate_coupled_states_excited(
        Js=[1, 2, 3], Ps=[-1, 1], Omegas=1
    )

    H_reduced_parity = hamiltonian.reduced_hamiltonian.generate_reduced_B_hamiltonian(
        B_states_approx=B_states_approx, Jmin=1, Jmax=5, rtol=1e-5
    )

    with open(Path(__file__).parent / "B_reduced_parity.pkl", "rb") as f:
        H_reduced_parity_test: ReducedHamiltonian = pickle.load(f)

    np.testing.assert_allclose(
        H_reduced_parity.H,
        H_reduced_parity_test.H,
        rtol=1e-15,
        atol=5e-2,
    )
    # assert np.allclose(H_reduced_parity.V, H_reduced_parity_test.V)
    assert len(H_reduced_parity.QN_basis) == len(H_reduced_parity_test.QN_basis)
    assert len(H_reduced_parity.QN_construct) == len(H_reduced_parity_test.QN_construct)
    assert H_reduced_parity.QN_construct == H_reduced_parity_test.QN_construct

    state_vectors = np.array(
        [
            s.state_vector(H_reduced_parity.QN_basis)
            for s in H_reduced_parity_test.QN_basis
        ]
    )

    assert np.allclose(np.trace(state_vectors), len(state_vectors), rtol=1e-6)


def test_generate_total_reduced_hamiltonian():
    B_states_approx = states.generate_coupled_states_excited(
        Js=[1, 2, 3], Ps=[-1, 1], Omegas=1
    )
    X_states_approx = states.generate_coupled_states_ground(Js=[0, 1, 2, 3])

    H_reduced_total = (
        hamiltonian.reduced_hamiltonian.generate_total_reduced_hamiltonian(
            X_states_approx=X_states_approx,
            B_states_approx=B_states_approx,
            rtol=None,
            stol=1e-3,
            Jmin_X=0,
            Jmax_X=3,
            Jmin_B=1,
            Jmax_B=5,
        )
    )

    with open(Path(__file__).parent / "H_reduced_total.pkl", "rb") as f:
        H_reduced_total_test: ReducedHamiltonianTotal = pickle.load(f)

    np.testing.assert_allclose(
        H_reduced_total.H_int,
        H_reduced_total_test.H_int + _x_reference_shift(H_reduced_total_test.QN),
        rtol=1e-15,
        atol=5e-2,
    )
    # assert np.allclose(H_reduced_total.V_ref_int, H_reduced_total_test.V_ref_int)
    assert len(H_reduced_total.QN) == len(H_reduced_total_test.QN)
    assert len(H_reduced_total.QN_basis) == len(H_reduced_total_test.QN_basis)
    assert H_reduced_total.QN_basis == H_reduced_total_test.QN_basis

    state_vectors = np.array(
        [s.state_vector(H_reduced_total.QN) for s in H_reduced_total.QN]
    )

    assert np.allclose(np.trace(state_vectors), len(state_vectors), rtol=1e-6)


def test_generate_reduced_hamiltonian_transitions_retains_opposite_parity_levels():
    transition = transitions.Q1_F1_1o2_F0
    electric_field = np.array([0.0, 0.0, 200.0])

    one_parity = hamiltonian.generate_reduced_hamiltonian_transitions(
        [transition],
        E=electric_field,
        retain_opposite_parity_levels=False,
    )
    retained = hamiltonian.generate_reduced_hamiltonian_transitions(
        [transition],
        E=electric_field,
        retain_opposite_parity_levels=True,
    )

    one_parities = {
        state.P
        for state in one_parity.B_states_basis
        if state.J == transition.J_excited
        and state.F1 == transition.F1_excited
        and state.F == transition.F_excited
    }
    retained_parities = {
        state.P
        for state in retained.B_states_basis
        if state.J == transition.J_excited
        and state.F1 == transition.F1_excited
        and state.F == transition.F_excited
    }

    assert one_parities == {transition.P_excited}
    assert retained_parities == {transition.P_excited, -transition.P_excited}
    assert len(retained.B_states) == len(one_parity.B_states) + 1


@pytest.mark.parametrize(
    "E, B, retained",
    [
        ([0, 0, 0], [0, 0, 1e-5], False),
        ([0, 0, 0], [0, 0, 10], False),  # a magnetic field does not mix the parities
        ([0, 0, 1e-3], [0, 0, 1e-3], True),
        ([0, 0, -200], [0, 0, 1e-3], True),
        ([10, 0, 0], [0, 0, 10], True),
    ],
)
def test_opposite_parity_is_retained_by_default_in_an_electric_field(E, B, retained):
    transition = transitions.Q1_F1_1o2_F0
    arguments = dict(E=np.array(E, dtype=float), B=np.array(B, dtype=float))

    def levels(**kwargs):
        return hamiltonian.generate_reduced_hamiltonian_transitions(
            [transition], **arguments, **kwargs
        ).B_states_basis

    assert levels() == levels(retain_opposite_parity_levels=retained)
    assert len(levels(retain_opposite_parity_levels=False)) == 1
    assert len(levels(retain_opposite_parity_levels=True)) == 2
