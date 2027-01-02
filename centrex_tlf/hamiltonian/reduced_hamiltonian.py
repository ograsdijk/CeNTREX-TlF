import warnings
from copy import copy
from dataclasses import astuple, dataclass, fields, replace
from functools import lru_cache
from typing import Any, Callable, Iterator, List, Optional, Sequence, Tuple, Union, cast

import numpy as np
import numpy.typing as npt
from scipy import linalg

from centrex_tlf.constants import BConstants, TlFNuclearSpins, XConstants
from centrex_tlf.states import (
    Basis,
    CoupledBasisState,
    CoupledState,
    ElectronicState,
    QuantumSelector,
    UncoupledBasisState,
    find_exact_states,
    generate_uncoupled_states_ground,
    get_unique_basisstates_from_states,
)
from centrex_tlf.states.generate_states import (
    generate_coupled_states_B,
    generate_coupled_states_ground,
    generate_coupled_states_X,
)
from centrex_tlf.transitions import MicrowaveTransition, OpticalTransition

from .basis_transformations import generate_transform_matrix
from .generate_hamiltonian import (
    Hamiltonian,
    generate_coupled_hamiltonian_B,
    generate_coupled_hamiltonian_B_function,
    generate_uncoupled_hamiltonian_X,
    generate_uncoupled_hamiltonian_X_function,
)
from .matrix_elements_electric_dipole import (
    generate_ED_ME_mixed_state,
    to_omega_basis,
)
from .utils import matrix_to_states, reduced_basis_hamiltonian, reorder_evecs

__all__ = [
    "generate_diagonalized_hamiltonian",
    "generate_reduced_X_hamiltonian",
    "generate_reduced_B_hamiltonian",
    "compose_reduced_hamiltonian",
    "generate_total_reduced_hamiltonian",
    "generate_reduced_hamiltonian_transitions",
]


def _resolve_retain_opposite_parity(
    retain: Optional[bool], E: npt.ArrayLike
) -> bool:
    """Retain both parities in an electric field unless the caller chose a setting.

    Only an electric field mixes the parities; a magnetic field does not. The effect
    vanishes smoothly towards zero field, so there is no threshold.
    """
    return bool(np.any(np.asarray(E))) if retain is None else retain


def _retain_opposite_parity_levels(
    selector: QuantumSelector,
) -> QuantumSelector:
    """Return a selector that retains both parity partners when parity is fixed."""
    parity = selector.P
    if isinstance(parity, (int, np.integer)):
        p = int(parity)
        if p in (-1, 1):
            return replace(selector, P=[p, -p])
    if isinstance(parity, (list, tuple, np.ndarray)):
        values: list[int] = []
        for value in parity:
            if isinstance(value, (int, np.integer)) and int(value) in (-1, 1):
                for p in (int(value), -int(value)):
                    if p not in values:
                        values.append(p)
            elif value not in values:
                values.append(value)
        return replace(selector, P=values)
    return selector


@dataclass
class HamiltonianDiagonalized:
    H: npt.NDArray[np.complex128]
    V: npt.NDArray[np.complex128]
    V_ref: Optional[npt.NDArray[np.complex128]] = None


def generate_diagonalized_hamiltonian(
    hamiltonian: npt.NDArray[np.complex128],
    keep_order: bool = True,
    return_V_ref: bool = False,
    rtol: Optional[float] = None,
    *,
    block_labels: Sequence[float] | None = None,
) -> HamiltonianDiagonalized:
    """Diagonalize a Hamiltonian matrix.

    Diagonalizes the Hamiltonian and optionally maintains state ordering
    using reference eigenvectors.

    Args:
        hamiltonian: Hamiltonian matrix to diagonalize
        keep_order: If True, reorder eigenvectors for consistent state tracking.
            Defaults to True.
        return_V_ref: If True, return reference eigenvectors. Defaults to False.
        rtol: Relative tolerance for zeroing small matrix elements. If provided,
            elements smaller than rtol * max(|H|) are set to zero.
        block_labels: Conserved basis labels. Diagonalize each block separately,
            preserving labels even when different blocks are exactly degenerate.

    Returns:
        HamiltonianDiagonalized: Dataclass containing diagonalized Hamiltonian (H),
            eigenvectors (V), and optionally reference eigenvectors (V_ref)
    """
    if block_labels is None:
        _ = np.linalg.eigh(hamiltonian)
    else:
        labels = np.asarray(block_labels)
        if labels.shape != (len(hamiltonian),):
            raise ValueError("block_labels must contain one label per basis state")
        cross_block = labels[:, None] != labels[None, :]
        scale = np.max(np.abs(hamiltonian), initial=0)
        if np.max(np.abs(hamiltonian[cross_block]), initial=0) > 1e-12 * scale:
            raise ValueError("Hamiltonian couples different requested blocks")
        energies = np.empty(len(labels), dtype=float)
        vectors = np.zeros_like(hamiltonian, dtype=np.complex128)
        for label in np.unique(labels):
            indices = np.flatnonzero(labels == label)
            values, block = np.linalg.eigh(hamiltonian[np.ix_(indices, indices)])
            energies[indices] = values
            vectors[np.ix_(indices, indices)] = block
        order = np.argsort(energies, kind="stable")
        _ = (energies[order], vectors[:, order])
    D: npt.NDArray[np.complex128] = _[0]
    V: npt.NDArray[np.complex128] = _[1]
    V_ref: Optional[npt.NDArray[np.complex128]] = None
    if keep_order:
        V_ref = np.eye(V.shape[0], dtype=np.complex128)
        D, V = reorder_evecs(V, D, V_ref)

    hamiltonian_diagonalized = V.conj().T @ hamiltonian @ V
    if rtol:
        hamiltonian_diagonalized[
            np.abs(hamiltonian_diagonalized) < np.abs(hamiltonian_diagonalized).max() * rtol
        ] = 0
    if not return_V_ref or not keep_order:
        return HamiltonianDiagonalized(hamiltonian_diagonalized, V)
    else:
        return HamiltonianDiagonalized(hamiltonian_diagonalized, V, V_ref)


@dataclass
class ReducedHamiltonian:
    H: npt.NDArray[np.complex128]
    V: npt.NDArray[np.complex128]
    QN_basis: List[CoupledState]
    QN_construct: List[CoupledBasisState]
    hamiltonian: Hamiltonian | None = None
    transform: npt.NDArray[np.complex128] | None = None
    QN_pretransform: Sequence[UncoupledBasisState] | None = None

    def __iter__(
        self,
    ) -> Iterator[Union[List[CoupledState], npt.NDArray[np.complex128]]]:
        """Support for legacy code unpacking: ground_states, H_X_red = X_hamiltonian.

        Yields QN_basis first, then H to allow unpacking as:
            ground_states, H_X_red = X_hamiltonian

        Note: Due to limitations in Python's type system, type checkers cannot infer
        position-specific types from this iterator. For fully type-safe code,
        prefer accessing attributes directly:
            ground_states = X_hamiltonian.QN_basis
            H_X_red = X_hamiltonian.H
        """
        yield self.QN_basis
        yield self.H


def _own_arrays(value: Any) -> Any:
    """Copy of a cached Hamiltonian whose arrays the caller may modify."""
    return replace(
        value,
        **{
            field.name: getattr(value, field.name).copy()
            for field in fields(value)
            if isinstance(getattr(value, field.name), np.ndarray)
        },
    )


@lru_cache(maxsize=8)
def _X_construction(
    Jmin: int, Jmax: int, constants: XConstants, spins: tuple[float, ...]
) -> tuple[Any, Any, Hamiltonian, npt.NDArray[np.complex128]]:
    """Field-independent parts of the X build; callers must not modify them."""
    nuclear_spins = TlFNuclearSpins(*spins)
    Js = np.arange(Jmin, Jmax + 1)
    QN = generate_uncoupled_states_ground(Js=Js, nuclear_spins=nuclear_spins)
    QNc = generate_coupled_states_ground(Js=Js, nuclear_spins=nuclear_spins)
    H_X_uc = generate_uncoupled_hamiltonian_X(QN, constants=constants)
    return QN, QNc, H_X_uc, generate_transform_matrix(QN, QNc)


@lru_cache(maxsize=8)
def _B_construction(
    Jmin: int, Jmax: int, omega_basis: bool, constants: BConstants, spins: tuple[float, ...]
) -> tuple[list[CoupledBasisState], Hamiltonian]:
    """Field-independent parts of the B build; callers must not modify them."""
    selector = QuantumSelector(
        J=np.arange(Jmin, Jmax + 1),
        P=None if omega_basis else [-1, 1],
        Ω=[-1, 1] if omega_basis else 1,
    )
    QN_B = list(generate_coupled_states_B(selector, nuclear_spins=TlFNuclearSpins(*spins)))
    return QN_B, generate_coupled_hamiltonian_B(QN_B, constants=constants)


def _reduce_to_states(
    dressed: Sequence[CoupledState],
    H: npt.NDArray[np.complex128],
    selected: Sequence[CoupledState],
    stol: float,
) -> tuple[List[CoupledState], npt.NDArray[np.complex128]]:
    """Clean the selected dressed states and pick out their Hamiltonian block."""
    index = {id(state): i for i, state in enumerate(dressed)}
    rows = np.array([index[id(state)] for state in selected], dtype=int)
    states = [state.remove_small_components(stol) for state in selected]
    return states, np.asarray(H)[np.ix_(rows, rows)].astype(complex)


def generate_reduced_X_hamiltonian(
    X_states_approx: Sequence[CoupledBasisState],
    E: npt.NDArray[np.floating] = np.array([0.0, 0.0, 0.0]),
    B: npt.NDArray[np.floating] = np.array([0.0, 0.0, 1e-3]),
    rtol: Optional[float] = None,
    stol: float = 1e-3,
    Jmin: Optional[int] = None,
    Jmax: Optional[int] = None,
    constants: XConstants = XConstants(),
    nuclear_spins: TlFNuclearSpins = TlFNuclearSpins(),
    transform: Optional[npt.NDArray[np.complex128]] = None,
    H_func: Optional[Callable] = None,
) -> ReducedHamiltonian:
    """Generate reduced X state Hamiltonian for specified ground states.

    Constructs the Hamiltonian for all X states from Jmin to Jmax, then reduces it to
    only the subspace corresponding to X_states_approx. The X state Hamiltonian is
    constructed in the uncoupled basis, transformed to coupled basis, diagonalized,
    and then the eigenstates corresponding to X_states_approx are identified and used
    to build the reduced Hamiltonian.

    Args:
        X_states_approx: Approximate X (ground) states defining the reduced subspace
        E: Electric field in V/cm. Defaults to np.array([0.0, 0.0, 0.0]).
        B: Magnetic field in G. Defaults to np.array([0.0, 0.0, 1e-3]). If smaller
            than 1e-5, some states become degenerate.
        rtol: Remove Hamiltonian components smaller than rtol * max(|H|). Defaults to
            None.
        stol: Remove state components with amplitude smaller than stol. Defaults to
            1e-3.
        Jmin: Minimum J to include in full Hamiltonian construction. Defaults to None
            (uses minimum J from X_states_approx minus two, clipped to zero).
        Jmax: Maximum J to include in full Hamiltonian construction. Defaults to None
            (uses maximum J from X_states_approx plus two).
        constants: X state molecular constants. Defaults to XConstants().
        nuclear_spins: TlF nuclear spin values. Defaults to TlFNuclearSpins().
        transform: Transformation matrix from uncoupled to coupled basis for J states
            from Jmin to Jmax. If None, generated automatically. Defaults to None.
        H_func: Function to generate the Hamiltonian as function of (E, B). If None,
            uses default X state Hamiltonian. Returns rad/s matrices in the full
            uncoupled construction basis. Defaults to None.

    Returns:
        ReducedHamiltonian: Dataclass containing the reduced Hamiltonian matrix,
            eigenvectors, identified states, and construction information
    """

    if not len(X_states_approx):
        raise ValueError("X_states_approx must contain at least one state")

    # need to generate the other states in case of mixing
    _Jmin = max(0, min([gs.J for gs in X_states_approx]) - 2) if Jmin is None else Jmin
    _Jmax = max([gs.J for gs in X_states_approx]) + 2 if Jmax is None else Jmax
    _validate_construction_bounds(X_states_approx, _Jmin, _Jmax, minimum=0)

    # Independent of the fields, so shared between builds. The constants are copied
    # because the cache key must not change with the caller's (mutable) object.
    QN, QNc, H_X_cached, S_cached = _X_construction(
        int(_Jmin), int(_Jmax), copy(constants), astuple(nuclear_spins)
    )
    H_X_uc: Optional[Hamiltonian] = None
    if H_func is None:
        H_X_uc = _own_arrays(H_X_cached)
        H_X_uc_func = generate_uncoupled_hamiltonian_X_function(H_X_uc)
    else:
        H_X_uc_func = H_func

    if transform is None:
        S_transform = S_cached.copy()
    else:
        if transform.shape != (len(QN), len(QN)):
            raise ValueError(
                f"shape of transform incorrect; requires {(len(QN), len(QN))}, "
                f"not {transform.shape}"
            )
        S_transform = transform
        if not np.allclose(S_transform.conj().T @ S_transform, np.eye(len(QN)), atol=1e-10, rtol=0):
            raise ValueError(
                "transform must be a unitary uncoupled-to-coupled basis transformation"
            )

    H_X_uncoupled = np.asarray(H_X_uc_func(E, B))
    _validate_hamiltonian_matrix(H_X_uncoupled, len(QN), "H_func_X")
    H_X = S_transform.conj().T @ H_X_uncoupled @ S_transform
    if rtol:
        H_X[np.abs(H_X) < np.abs(H_X).max() * rtol] = 0

    # diagonalize the Hamiltonian
    H_diagonalized = generate_diagonalized_hamiltonian(
        H_X,
        keep_order=True,
        return_V_ref=True,
        rtol=rtol,
        block_labels=[qn.mF for qn in QNc]
        if H_func is None and np.all(np.asarray(E) == 0) and np.all(np.asarray(B) == 0)
        else None,
    )

    # new set of quantum numbers:
    QN_diag = matrix_to_states(H_diagonalized.V, list(QNc))

    ground_states = find_exact_states(
        [1 * gs for gs in X_states_approx],
        list(QNc),
        QN_diag,
        V=H_diagonalized.V,
        # V_ref=H_diagonalized.V_ref_,
    )
    ground_states, H_X_red = _reduce_to_states(QN_diag, H_diagonalized.H, ground_states, stol)

    return ReducedHamiltonian(
        H=H_X_red,
        V=H_diagonalized.V,
        QN_basis=ground_states,
        QN_construct=list(QNc),
        hamiltonian=H_X_uc,
        transform=S_transform,
        QN_pretransform=cast(Sequence[UncoupledBasisState], QN.copy()),
    )


def generate_reduced_B_hamiltonian(
    B_states_approx: Sequence[CoupledBasisState],
    E: npt.NDArray[np.floating] = np.array([0.0, 0.0, 0.0]),
    B: npt.NDArray[np.floating] = np.array([0.0, 0.0, 1e-5]),
    rtol: Optional[float] = None,
    stol: float = 1e-3,
    Jmin: Optional[int] = None,
    Jmax: Optional[int] = None,
    constants: BConstants = BConstants(),
    nuclear_spins: TlFNuclearSpins = TlFNuclearSpins(),
    H_func: Optional[Callable] = None,
) -> ReducedHamiltonian:
    """
    Generate the reduced B state hamiltonian.
    Generates the Hamiltonian for all B states from Jmin to Jmax, if provided. Otherwise
    uses Jmin = 1 and for Jmax the maximum J found in B_states_approx with 2 added.
    Then selects the part of the hamiltonian that corresponds to B_states_approx.
    The Hamiltonian is diagonal and the returned states are the states corresponding to
    B_states_approx in the basis of the Hamiltonian.

    Args:
        B_states_approx (Sequence[CoupledBasisState]): States
        E (npt.NDArray[np.float64], optional): Electric field in V/cm. Defaults to
                                                np.array([0.0, 0.0, 0.0]).
        B (npt.NDArray[np.float64], optional): Magnetic field in G. Defaults to
                                                np.array([0.0, 0.0, 1e-5]).
        rtol (Optional[float], optional): Remove components smaller than rtol in the
                                                        hamiltonian. Defaults to None.
        stol: (float): Remove superpositions with amplitude smaller than stol from each
                        state. Defaults to 1e-3.
        Jmin (Optional[int], optional): Minimum J to include in the Hamiltonian.
                                        Defaults to None.
        Jmax (Optional[int], optional): Maximum J to include in the Hamiltonian.
                                        Defaults to None.
        constants (BConstants, optional): B state constants. Defaults to BConstants().
        nuclear_spins (TlFNuclearSpins, optional): TlF nuclear spins. Defaults to
                                                    TlFNuclearSpins().
        H_func (Optional[Callable], optional): Function to generate the Hamiltonian
                                                depending on E and B. Returns rad/s
                                                matrices in the full construction
                                                basis selected by B_states_approx.
                                                Defaults to None.

    Returns:
        ReducedHamiltonian: States and Hamiltonian
    """
    if not len(B_states_approx):
        raise ValueError("B_states_approx must contain at least one state")

    # need to generate the other states in case of mixing
    _Jmin = 1 if Jmin is None else Jmin
    _Jmax = max([gs.J for gs in B_states_approx]) + 2 if Jmax is None else Jmax
    _validate_construction_bounds(B_states_approx, _Jmin, _Jmax, minimum=1)

    omega_basis_flag = False

    # check basis
    if all([qn.basis == Basis.CoupledP for qn in B_states_approx]):
        pass
    elif all([qn.basis == Basis.CoupledΩ for qn in B_states_approx]):
        omega_basis_flag = True
    else:
        raise TypeError(
            "B_states_approx basis invalid, CoupledP or CoupledΩ are allowed, not "
            f"{B_states_approx[0].basis}"
        )
    QN_B, H_B_cached = _B_construction(
        int(_Jmin), int(_Jmax), omega_basis_flag, copy(constants), astuple(nuclear_spins)
    )

    H_B: Optional[Hamiltonian] = None
    if H_func is None:
        H_B = _own_arrays(H_B_cached)
        H_B_func = generate_coupled_hamiltonian_B_function(H_B)
    else:
        H_B_func = H_func

    H_B_matrix = np.asarray(H_B_func(E, B))
    _validate_hamiltonian_matrix(H_B_matrix, len(QN_B), "H_func_B")
    H_diagonalized = generate_diagonalized_hamiltonian(
        H_B_matrix,
        keep_order=True,
        return_V_ref=True,
        rtol=rtol,
        block_labels=[qn.mF for qn in QN_B]
        if H_func is None and np.all(np.asarray(E) == 0) and np.all(np.asarray(B) == 0)
        else None,
    )

    # new set of quantum numbers:
    QN_B_diag = matrix_to_states(H_diagonalized.V, QN_B)

    if omega_basis_flag:
        warnings.warn(
            (
                "generate_reduced_B_hamiltonian called in Ω basis; mapping states to "
                "approximate states not implemented. Hamiltonian is not reduced."
            ),
            SyntaxWarning,
        )
        excited_states = QN_B_diag
    else:
        excited_states = find_exact_states(
            [1 * e for e in B_states_approx], QN_B, QN_B_diag, V=H_diagonalized.V
        )

    excited_states, H_B_red = _reduce_to_states(QN_B_diag, H_diagonalized.H, excited_states, stol)

    return ReducedHamiltonian(
        H=H_B_red,
        V=H_diagonalized.V,
        QN_basis=excited_states,
        QN_construct=list(QN_B),
        hamiltonian=H_B,
    )


def _validate_hamiltonian_matrix(matrix: npt.NDArray, dimension: int, name: str) -> None:
    if matrix.shape != (dimension, dimension):
        raise ValueError(
            f"{name} returned shape {matrix.shape}; expected {(dimension, dimension)} "
            "for the construction basis. Set matching explicit J bounds for precomputed Hamiltonians."
        )
    if not np.all(np.isfinite(matrix)):
        raise ValueError(f"{name} must return finite Hamiltonian entries; found NaN or infinity")
    scale = float(np.max(np.abs(matrix), initial=0.0))
    tolerance = 1e-8 + 64 * np.finfo(float).eps * scale
    defect = float(np.max(np.abs(matrix - matrix.conj().T), initial=0.0))
    if defect > tolerance:
        raise ValueError(
            f"{name} must return a Hermitian Hamiltonian; maximum defect {defect:.6g} rad/s "
            f"exceeds the roundoff tolerance {tolerance:.6g} rad/s"
        )


def _validate_construction_bounds(
    selected_states: Sequence[CoupledBasisState], Jmin: int, Jmax: int, minimum: int
) -> None:
    if Jmin < minimum or Jmax < Jmin:
        raise ValueError(f"Invalid construction bounds: require {minimum} <= Jmin <= Jmax")
    excluded = sorted({state.J for state in selected_states if not Jmin <= state.J <= Jmax})
    if excluded:
        raise ValueError(f"Construction bounds J={Jmin}..{Jmax} exclude requested J={excluded}")


def _match_excited_states(
    approximate_states: Sequence[CoupledBasisState], dressed_states: List[CoupledState]
) -> List[CoupledState]:
    construction_basis = list(get_unique_basisstates_from_states(dressed_states))
    # state vectors of all dressed states, with one shared basis index instead
    # of a per-state scan of the construction basis
    basis_index = {basis_state: idx for idx, basis_state in enumerate(construction_basis)}
    vectors = np.zeros((len(construction_basis), len(dressed_states)), dtype=complex)
    for column, state in enumerate(dressed_states):
        for amp, basis_state in state.data:
            vectors[basis_index[basis_state], column] += amp
    return find_exact_states(
        [1 * state for state in approximate_states], construction_basis, dressed_states, V=vectors
    )


def compose_reduced_hamiltonian(
    H_X_red: npt.NDArray[np.complex128],
    H_B_red: npt.NDArray[np.complex128],
    element_limit: float = 0.1,
) -> Tuple[npt.NDArray[np.complex128], npt.NDArray[np.complex128]]:
    """Compose total reduced Hamiltonian from X and B state Hamiltonians.

    Creates a block diagonal Hamiltonian combining the X (ground) and B (excited)
    state Hamiltonians. Small matrix elements below element_limit are set to zero
    for numerical stability.

    Args:
        H_X_red: Reduced X state Hamiltonian matrix
        H_B_red: Reduced B state Hamiltonian matrix
        element_limit: Threshold below which matrix elements are set to zero.
            Defaults to 0.1.

    Returns:
        Tuple containing:
            - H_int: Block diagonal Hamiltonian [H_X_red, H_B_red]
            - V_ref_int: Identity matrix for state ordering reference
    """
    H_X_red[np.abs(H_X_red) < element_limit] = 0
    H_B_red[np.abs(H_B_red) < element_limit] = 0

    H_int: npt.NDArray[np.complex128] = linalg.block_diag(H_X_red, H_B_red)
    V_ref_int = np.eye(H_int.shape[0], dtype=np.complex128)

    return H_int, V_ref_int


@dataclass
class ReducedHamiltonianTotal:
    X_states: List[CoupledState]
    B_states: List[CoupledState]
    QN: List[CoupledState]
    H_int: npt.NDArray[np.complex128]
    V_ref_int: npt.NDArray[np.complex128]
    X_states_basis: List[CoupledBasisState]
    B_states_basis: List[CoupledBasisState]
    QN_basis: List[CoupledBasisState]
    X_hamiltonian: ReducedHamiltonian
    B_hamiltonian: ReducedHamiltonian


def generate_total_reduced_hamiltonian(
    X_states_approx: Sequence[CoupledBasisState],
    B_states_approx: Sequence[CoupledBasisState],
    E: npt.NDArray[np.floating] = np.array([0.0, 0.0, 0.0]),
    B: npt.NDArray[np.floating] = np.array([0.0, 0.0, 1e-5]),
    rtol: Optional[float] = None,
    stol: float = 1e-3,
    Jmin_X: Optional[int] = None,
    Jmax_X: Optional[int] = None,
    Jmin_B: Optional[int] = None,
    Jmax_B: Optional[int] = None,
    X_constants: XConstants = XConstants(),
    B_constants: BConstants = BConstants(),
    nuclear_spins: TlFNuclearSpins = TlFNuclearSpins(),
    transform: Optional[npt.NDArray[np.complex128]] = None,
    H_func_X: Optional[Callable] = None,
    H_func_B: Optional[Callable] = None,
    use_omega_basis: bool = True,
    B_hamiltonian_omega: ReducedHamiltonian | None = None,
    B_states_parity: Optional[List[CoupledState]] = None,
) -> ReducedHamiltonianTotal:
    """
    Generate the total reduced hamiltonian for all X and B states in X_states_approx and
    B_states_approx, from an X state hamiltonian for all states from Jmin_X to Jmax_X
    and a B state Hamiltonian for all states from Jmin_B to Jmax_B.
    Returns the X_states, B_states, total states, Hamiltonian and V_reference_int which
    keeps track of the state ordering.

    Args:
        X_states_approx (Sequence[CoupledBasisState]): X_states_approx to generate the

        B_states_approx (Sequence[CoupledBasisState]): _description_
        E (npt.NDArray[np.float64], optional): Electric field. Defaults to
                                                np.array([0.0, 0.0, 0.0]).
        B (npt.NDArray[np.float64], optional): Magnetic field. Defaults to
                                                np.array([0.0, 0.0, 1e-5]). If smaller
                                                than 1e-5 some X states become
                                                degenerate again.
        rtol (Optional[float], optional): Tolerance for the Hamiltonian. Defaults to
                                            None.
        stol: (float): Remove superpositions with amplitude smaller than stol from each
                        state. Defaults to 1e-3.
        Jmin_X (Optional[int], optional): Jmin for the X state Hamiltonian. Defaults to
                                            None.
        Jmax_X (Optional[int], optional): Jmax for the X state Hamiltonian. Defaults to
                                            None.
        Jmin_B (Optional[int], optional): Jmin for the B state Hamiltonian. Defaults to
                                            None.
        Jmax_B (Optional[int], optional): Jmax for the B state Hamiltonian. Defaults to
                                            None.
        X_constants (XConstants, optional): X state constants. Defaults to XConstants().
        B_constants (BConstants, optional): B state constants. Defaults to BConstants().
        nuclear_spins (TlFNuclearSpins, optional): TlF nuclear spins. Defaults to
                                                    TlFNuclearSpins().
        transform (npt.NDArray[np.complex128], optional): transformation matrix to
                                                            transform the uncoupled X
                                                            state Hamiltonian to
                                                            coupled. Defaults to None.
        H_func_X (Optional[Callable], optional): Function to generate the X state
                                                    Hamiltonian for E and B. Defaults
                                                    to None.
        H_func_B (Optional[Callable], optional): Function to generate the B state
                                                    Hamiltonian for E and B. Defaults
                                                    to None.
        use_omega_basis (Optional[bool]): Use Ω basis to calculate the B state
                                            hamiltonian and then transform to P basis if
                                            the P state is requested. Ω basis is faster
                                            to calculate. Defaults to True.
        B_hamiltonian_omega (Optional[ReducedHamiltonian]): Prebuilt Ω-basis B-state
                                            Hamiltonian to reuse instead of rebuilding.
                                            Must have been built by
                                            generate_reduced_B_hamiltonian in the Ω
                                            basis over the same Jmin_B/Jmax_B range,
                                            fields, and constants (internal reuse from
                                            generate_reduced_hamiltonian_transitions).
                                            Only used when use_omega_basis is True and
                                            H_func_B is None. Defaults to None.
        B_states_parity (Optional[List[CoupledState]]): The states of
                                            B_hamiltonian_omega in the parity basis,
                                            cleaned with the same stol, if already
                                            available. Defaults to None.

    Returns:
        ReducedHamiltonian: Dataclass holding the X states, B states, total states,
                            Hamiltonian and reference eigenvectors
    """

    X_hamiltonian = generate_reduced_X_hamiltonian(
        X_states_approx,
        E=E,
        B=B,
        rtol=rtol,
        stol=stol,
        Jmin=Jmin_X,
        Jmax=Jmax_X,
        constants=X_constants,
        nuclear_spins=nuclear_spins,
        H_func=H_func_X,
        transform=transform,
    )
    ground_states, H_X_red = X_hamiltonian
    ground_states = cast(List[CoupledState], ground_states)
    H_X_red = cast(npt.NDArray[np.complex128], H_X_red)

    if len(B_states_approx) and use_omega_basis and B_states_approx[0].basis == Basis.CoupledP:
        _B_states_approx = cast(
            Sequence[CoupledBasisState],
            get_unique_basisstates_from_states(
                [qn.transform_to_omega_basis() for qn in B_states_approx]
            ),
        )
    else:
        _B_states_approx = cast(List[CoupledBasisState], list(B_states_approx))

    if not len(B_states_approx):
        H_B_red = ReducedHamiltonian(
            H=np.zeros((0, 0), dtype=complex),
            V=np.zeros((0, 0), dtype=complex),
            QN_basis=[],
            QN_construct=[],
        )
    elif (
        B_hamiltonian_omega is not None
        and use_omega_basis
        and B_states_approx[0].basis == Basis.CoupledP
        and H_func_B is None
    ):
        # Reuse the prebuilt Ω-basis B Hamiltonian (identical to what the call
        # below would construct for the same J range/fields/constants).
        H_B_red = B_hamiltonian_omega
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            H_B_red = generate_reduced_B_hamiltonian(
                _B_states_approx,
                E=E,
                B=B,
                rtol=rtol,
                stol=stol,
                Jmin=Jmin_B,
                Jmax=Jmax_B,
                constants=B_constants,
                nuclear_spins=nuclear_spins,
                H_func=H_func_B,
            )

    if len(B_states_approx) and use_omega_basis and B_states_approx[0].basis == Basis.CoupledP:
        if B_states_parity is not None and H_B_red is B_hamiltonian_omega:
            excited_states = B_states_parity
        else:
            excited_states = [
                qn.transform_to_parity_basis().remove_small_components(stol)
                for qn in H_B_red.QN_basis
            ]

        excited_states_reduced = _match_excited_states(B_states_approx, excited_states)

        H_B_red_matrix = reduced_basis_hamiltonian(
            excited_states, H_B_red.H, excited_states_reduced
        )

        excited_states = excited_states_reduced

        H_int, V_ref_int = compose_reduced_hamiltonian(H_X_red, H_B_red_matrix)
    else:
        excited_states = H_B_red.QN_basis
        H_int, V_ref_int = compose_reduced_hamiltonian(H_X_red, H_B_red.H)

    QN = ground_states.copy()
    QN.extend(excited_states)
    return ReducedHamiltonianTotal(
        X_states=ground_states,
        B_states=excited_states,
        QN=QN,
        H_int=H_int,
        V_ref_int=V_ref_int,
        X_states_basis=list(X_states_approx),
        B_states_basis=list(B_states_approx),
        QN_basis=list(X_states_approx) + list(B_states_approx),
        X_hamiltonian=X_hamiltonian,
        B_hamiltonian=H_B_red,
    )


def generate_reduced_hamiltonian_transitions(
    transitions: Sequence[Union[OpticalTransition, MicrowaveTransition]],
    E: npt.NDArray[np.floating] = np.array([0.0, 0.0, 0.0]),
    B: npt.NDArray[np.floating] = np.array([0.0, 0.0, 1e-5]),
    rtol: Optional[float] = None,
    stol: float = 1e-3,
    Jmin_X: Optional[int] = None,
    Jmax_X: Optional[int] = None,
    Jmin_B: Optional[int] = None,
    Jmax_B: Optional[int] = None,
    Xconstants: XConstants = XConstants(),
    Bconstants: BConstants = BConstants(),
    nuclear_spins: TlFNuclearSpins = TlFNuclearSpins(),
    minimum_amplitude: float = 5e-3,
    minimum_coupling: float = 1e-3,
    retain_opposite_parity_levels: Optional[bool] = None,
    use_omega_basis: bool = True,
    transform: Optional[npt.NDArray[np.complex128]] = None,
    H_func_X: Optional[Callable] = None,
    H_func_B: Optional[Callable] = None,
) -> ReducedHamiltonianTotal:
    """Generate reduced Hamiltonian automatically from transition definitions.

    Analyzes optical and microwave transitions to determine which rotational states
    are coupled and automatically constructs a reduced Hamiltonian containing only
    the relevant states. For optical transitions, calculates electric dipole matrix
    elements to identify strongly coupled states. For microwave transitions, includes
    the specified J levels.

    Args:
        transitions: Sequence of optical or microwave transitions defining the system
        E: Electric field in V/cm. Defaults to np.array([0.0, 0.0, 0.0]).
        B: Magnetic field in G. Defaults to np.array([0.0, 0.0, 1e-5]).
        rtol: Remove Hamiltonian components smaller than rtol * max(|H|). Defaults to
            None.
        stol: Remove state components with amplitude smaller than stol. Defaults to
            1e-3.
        Jmin_X: Minimum J for X state Hamiltonian. Defaults to None.
        Jmax_X: Maximum J for X state Hamiltonian. Defaults to None (determined
            automatically from transitions).
        Jmin_B: Minimum J for B state Hamiltonian. Defaults to None.
        Jmax_B: Maximum J for B state Hamiltonian. Defaults to None (determined
            automatically from transitions).
        Xconstants: X state molecular constants. Defaults to XConstants().
        Bconstants: B state molecular constants. Defaults to BConstants().
        nuclear_spins: TlF nuclear spin values. Defaults to TlFNuclearSpins().
        minimum_amplitude: Minimum amplitude to keep state components. Defaults to
            5e-3.
        minimum_coupling: Minimum electric dipole coupling strength to include ground
            states. Defaults to 1e-3.
        retain_opposite_parity_levels: For optical transitions, retain the
            excited-state dressed levels connected to the opposite bare parity partner
            of the selected transition. Opposite parity may already be present in the
            Hamiltonian construction used for field mixing; this option controls
            whether those additional dressed levels are kept as explicit levels in the
            reduced OBE system. Defaults to None: True if E is not zero, which mixes
            the parities, and False otherwise. B and fields applied inside H_func_X
            or H_func_B do not count.
        use_omega_basis: Use Ω basis for B state calculation (faster). Defaults to
            True.
        transform: Optional unitary X uncoupled-to-coupled transformation for the
            complete construction basis, not just the retained states.
        H_func_X: Custom H(E, B) in rad/s in the full X uncoupled construction basis.
        H_func_B: Custom H(E, B) in rad/s in the full B construction basis: Ω basis
            if use_omega_basis is True, parity basis otherwise. Used for both
            ground-level discovery and final construction. Precomputed functions
            should supply matching explicit J bounds.

    Returns:
        ReducedHamiltonianTotal: Complete reduced Hamiltonian with X and B states
    """
    if not len(transitions):
        raise ValueError("transitions must contain at least one transition")
    retain_opposite_parity_levels = _resolve_retain_opposite_parity(
        retain_opposite_parity_levels, E
    )
    _J_ground: List[int] = []
    excited_states_selectors = []
    optical_states_approx: list[list[CoupledBasisState]] = []

    # collect the approximate excited states per optical transition
    for transition in transitions:
        if isinstance(transition, OpticalTransition):
            _J_ground.append(transition.J_ground)
            excited_states_approx_qn_select = transition.qn_select_excited
            if retain_opposite_parity_levels:
                excited_states_approx_qn_select = _retain_opposite_parity_levels(
                    excited_states_approx_qn_select
                )
            optical_states_approx.append(
                list(generate_coupled_states_B(excited_states_approx_qn_select))
            )
            excited_states_selectors.append(excited_states_approx_qn_select)

        if isinstance(transition, MicrowaveTransition):
            _J_ground.extend([transition.J_ground, transition.J_excited])

    # Build the B-state Hamiltonian ONCE over the union J range of all optical
    # transitions, in the Ω basis (identical to the build
    # generate_total_reduced_hamiltonian performs), and reuse it both for the
    # per-transition ground-J discovery below and — via B_hamiltonian_omega —
    # for the final total Hamiltonian. Previously each optical transition
    # triggered its own parity-basis B build plus a rebuild in the total step.
    B_hamiltonian_omega: ReducedHamiltonian | None = None
    if optical_states_approx:
        union_states_omega = cast(
            list[CoupledBasisState],
            get_unique_basisstates_from_states(
                [qn.transform_to_omega_basis() for approx in optical_states_approx for qn in approx]
            ),
        )
        if H_func_B is not None and not use_omega_basis:
            discovery_min = 1 if Jmin_B is None else Jmin_B
            discovery_max = (
                max(state.J for state in union_states_omega) + 2 if Jmax_B is None else Jmax_B
            )
            discovery_parity = list(
                generate_coupled_states_B(
                    QuantumSelector(J=np.arange(discovery_min, discovery_max + 1), P=[-1, 1], Ω=1),
                    nuclear_spins=nuclear_spins,
                )
            )
            _validate_construction_bounds(
                union_states_omega, discovery_min, discovery_max, minimum=1
            )
            parity_discovery = generate_reduced_B_hamiltonian(
                discovery_parity,
                E=E,
                B=B,
                rtol=rtol,
                stol=stol,
                Jmin=discovery_min,
                Jmax=discovery_max,
                constants=Bconstants,
                nuclear_spins=nuclear_spins,
                H_func=H_func_B,
            )
            dressed_states_parity = parity_discovery.QN_basis
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                B_hamiltonian_omega = generate_reduced_B_hamiltonian(
                    B_states_approx=union_states_omega,
                    E=E,
                    B=B,
                    rtol=rtol,
                    stol=stol,
                    Jmin=Jmin_B,
                    Jmax=Jmax_B,
                    constants=Bconstants,
                    nuclear_spins=nuclear_spins,
                    H_func=H_func_B,
                )
            dressed_states_parity = [
                qn.transform_to_parity_basis().remove_small_components(stol)
                for qn in B_hamiltonian_omega.QN_basis
            ]

    # figure out which rotational ground levels to include per transition
    for excited_states_approx in optical_states_approx:
        excited_states = _match_excited_states(excited_states_approx, dressed_states_parity)
        excited_states = [s.remove_small_components(minimum_amplitude) for s in excited_states]

        Js_excited: npt.NDArray[np.int_] = np.unique([s.J for es in excited_states for a, s in es])
        if Jmax_X is None:
            _Jmax_X = Js_excited.max() + 2
        else:
            _Jmax_X = Jmax_X
        ground_states = generate_coupled_states_ground(Js=np.arange(0, _Jmax_X + 1).astype(int))
        # calculate the coupling between the ground and excited states to determine
        # which states to include
        # Hoist the loop-invariant work. generate_ED_ME_mixed_state transforms
        # its arguments to the Omega basis on every call, so leaving the
        # excited states untransformed costs one rebuild per (gs, es) pair
        # instead of one per excited state; likewise `1 * gs` depends only on
        # the outer loop. Pre-transforming with the callee's own guard
        # (to_omega_basis) makes its check a no-op, so results are unchanged.
        excited_states_omega = [to_omega_basis(es) for es in excited_states]
        nonzero_coupling = []
        for gs in ground_states:
            gs_state = 1 * gs
            for es in excited_states_omega:
                if np.abs(generate_ED_ME_mixed_state(gs_state, es)) >= minimum_coupling:
                    # Only `s.J` of these is ever read, via np.unique below, so
                    # recording gs once is equivalent to appending it for every
                    # excited state it couples to.
                    nonzero_coupling.append(gs)
                    break

        Js_ground = list(np.unique([s.J for s in nonzero_coupling]))

        _J_ground.extend(Js_ground)

    # removing duplicates
    J_ground: List[int] = list(np.unique(_J_ground))

    ground_states_approx_qn_select = QuantumSelector(J=J_ground, electronic=ElectronicState.X, Ω=0)
    ground_states_approx = list(generate_coupled_states_X(ground_states_approx_qn_select))
    excited_states_approx = (
        list(generate_coupled_states_B(excited_states_selectors))
        if excited_states_selectors
        else []
    )

    return generate_total_reduced_hamiltonian(
        X_states_approx=ground_states_approx,
        B_states_approx=excited_states_approx,
        E=E,
        B=B,
        rtol=rtol,
        stol=stol,
        Jmin_X=Jmin_X,
        Jmax_X=Jmax_X,
        Jmin_B=Jmin_B,
        Jmax_B=Jmax_B,
        X_constants=Xconstants,
        B_constants=Bconstants,
        nuclear_spins=nuclear_spins,
        transform=transform,
        H_func_X=H_func_X,
        H_func_B=H_func_B,
        use_omega_basis=use_omega_basis,
        B_hamiltonian_omega=B_hamiltonian_omega if use_omega_basis else None,
        B_states_parity=dressed_states_parity if B_hamiltonian_omega is not None else None,
    )
