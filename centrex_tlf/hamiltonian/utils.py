from typing import List, Sequence, Tuple, overload

import numpy as np
import numpy.typing as npt

from centrex_tlf.states import (
    CoupledBasisState,
    CoupledState,
    UncoupledBasisState,
    UncoupledState,
)
from centrex_tlf.states.utils import reorder_evecs

__all__ = ["reorder_evecs", "matrix_to_states", "reduced_basis_hamiltonian"]


@overload
def matrix_to_states(
    V: npt.NDArray[np.complex128], QN: Sequence[CoupledBasisState]
) -> List[CoupledState]: ...


@overload
def matrix_to_states(
    V: npt.NDArray[np.complex128], QN: Sequence[UncoupledBasisState]
) -> List[UncoupledState]: ...


def matrix_to_states(V, QN):
    """Turn a matrix of eigenvectors into a list of state objects
    QN is in the basis the diagonal Hamiltonian H was formed from corresponding to the
    eigenvectors V.
    The overall phase of each state is chosen so that its largest amplitude is real and
    positive.

    Args:
        V (npt.NDArray[np.complex128]): array with columns corresponding to eigenvectors
        QN (Sequence[BasisState]): list of State objects
        E (List, optional): list of energies corresponding to the states.
                            Defaults to None.

    Returns:
        List[State]: list of eigenstates expressed as State objects
    """
    if len(QN) == 0:
        raise ValueError("QN must contain at least one basis state")

    # find dimensions of matrix
    matrix_dimensions = V.shape
    basis_type = type(QN[0])

    # initialize a list for storing eigenstates
    eigenstates = []

    for i in range(0, matrix_dimensions[1]):
        # find state vector
        state_vector = V[:, i]

        # choose the overall phase so that the largest component is real and positive;
        # np.sign of a complex number is z/|z|, so it has to be conjugated
        index = np.argmax(np.abs(state_vector))
        state_vector = state_vector * np.conj(np.sign(state_vector[index]))

        # get data in correct format for initializing state object; the state
        # classes drop zero amplitudes, so only visit the others
        data = [(state_vector[j], QN[j]) for j in np.flatnonzero(state_vector)]

        # store the state in the list
        if isinstance(QN[0], CoupledBasisState):
            state = CoupledState(data)
        elif isinstance(QN[0], UncoupledBasisState):
            state = UncoupledState(data)
        else:
            raise ValueError(
                f"QN should be list of CoupledBasisState or UncoupledBasisState, not {basis_type}"
            )
        eigenstates.append(state)

    # return the list of states
    return eigenstates


def reduced_basis_hamiltonian(
    basis_original: Sequence[CoupledState],
    H_original: npt.NDArray[np.complex128],
    basis_reduced: Sequence[CoupledState],
) -> npt.NDArray[np.complex128]:
    """Generate Hamiltonian for a sub-basis of the original basis

    Args:
        basis_original (Sequence[State],): sequence of states of original basis
        H_original (npt.NDArray[np.complex128]): original Hamiltonian
        basis_reduced (Sequence[State]): sequence of states of sub-basis

    Returns:
        npt.NDArray[np.complex128]: Hamiltonian in sub-basis
    """

    # Determine the indices of each of the reduced basis states
    original_index = {id(state): idx for idx, state in enumerate(basis_original)}

    index_red = np.zeros(len(basis_reduced), dtype=int)
    for i, state_red in enumerate(basis_reduced):
        idx = original_index.get(id(state_red))
        if idx is None:
            # Fall back to equality search for states not identical by id.
            idx = basis_original.index(state_red)
        index_red[i] = idx

    # Pick out the matrix elements for the Hamiltonian in the reduced basis
    return np.asarray(H_original)[np.ix_(index_red, index_red)].astype(complex)
