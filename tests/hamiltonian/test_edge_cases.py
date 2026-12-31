import numpy as np
import pytest

from centrex_tlf import hamiltonian, states
from centrex_tlf.hamiltonian.utils import reduced_basis_hamiltonian


class TestGenerateHamiltonianEdgeCases:
    def test_matrix_to_states_accepts_single_uncoupled_state(self):
        qn = [
            states.UncoupledBasisState(
                J=0,
                mJ=0,
                I1=0.5,
                m1=0.5,
                I2=0.5,
                m2=-0.5,
                Omega=0,
                P=1,
                electronic_state=states.ElectronicState.X,
            )
        ]
        result = hamiltonian.matrix_to_states(np.array([[1.0 + 0.0j]]), qn)

        assert len(result) == 1
        assert isinstance(result[0], states.UncoupledState)

    def test_matrix_to_states_makes_largest_amplitude_real_and_positive(self):
        qn = states.generate_uncoupled_states_ground([0, 1, 2])
        H = hamiltonian.generate_uncoupled_hamiltonian_X_function(
            hamiltonian.generate_uncoupled_hamiltonian_X(qn)
        )
        # x and y field components make the eigenvectors complex
        _, V = np.linalg.eigh(H(np.array([30.0, 40.0, 200.0]), np.array([0.1, 0.2, 0.3])))
        phases = np.exp(2j * np.pi * np.random.default_rng(1).random(V.shape[1]))

        for column, state in zip((V * phases).T, hamiltonian.matrix_to_states(V * phases, qn)):
            vector = state.state_vector(qn)
            largest = vector[np.argmax(np.abs(vector))]
            assert abs(largest.imag) < 1e-12 and largest.real > 0
            # the same state, up to that phase
            assert abs(np.vdot(vector, column)) > 1 - 1e-9

    def test_coupled_hamiltonian_rejects_uncoupled_states(self):
        ubs = states.UncoupledBasisState(
            J=1, mJ=0, I1=0.5, m1=0.5, I2=0.5, m2=0.5,
            Omega=0, P=1, electronic_state=states.ElectronicState.X,
        )
        with pytest.raises(TypeError, match="CoupledBasisStates"):
            hamiltonian.generate_hamiltonian.generate_coupled_hamiltonian_B([ubs])

    def test_uncoupled_hamiltonian_rejects_coupled_states(self):
        cbs = states.CoupledBasisState(
            F=1, mF=0, F1=0.5, J=1, I1=0.5, I2=0.5,
            Omega=0, P=1, electronic_state=states.ElectronicState.X,
        )
        with pytest.raises(TypeError, match="UncoupledBasisStates"):
            hamiltonian.generate_hamiltonian.generate_uncoupled_hamiltonian_X([cbs])
