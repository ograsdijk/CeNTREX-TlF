import logging
import warnings
from dataclasses import replace
from typing import Any, Callable, List, Optional, Sequence, Union, cast

import numpy as np
import numpy.typing as npt
import sympy as smp

from centrex_tlf import constants, hamiltonian, states
from centrex_tlf import couplings as couplings_tlf
from centrex_tlf.couplings.coupling_matrix import DEFAULT_WEAK_MAIN_FRACTION
from centrex_tlf.couplings.utils_compact import (
    compact_coupling_field,
    insert_levels_coupling_field,
    insert_row_column_indices,
)
from centrex_tlf.hamiltonian.reduced_hamiltonian import _resolve_retain_opposite_parity
from centrex_tlf.transitions import MicrowaveTransition, OpticalTransition

from . import utils_decay as utils_decay
from .generate_hamiltonian import generate_total_symbolic_hamiltonian
from .generate_system_of_equations import (
    generate_density_matrix,
    generate_dissipator_term,
    generate_hamiltonian_term,
)
from .utils_compact import generate_qn_compact

__all__ = [
    "OBESystem",
    "generate_OBE_system",
    "generate_OBE_system_transitions",
    "setup_OBE_system",
    "setup_OBE_system_transitions",
]


def _warn_deprecated_method(method: str | None) -> None:
    """Validate and warn for the legacy OBE symbolic-construction selector."""
    if method is None:
        return
    if method not in ("expanded", "matrix"):
        raise ValueError(f"method {method} not recognised; use 'expanded' or 'matrix'")
    warnings.warn(
        "method is deprecated and has no effect; OBESystem.system and "
        "OBESystem.dissipator are built lazily on first access",
        DeprecationWarning,
        stacklevel=3,
    )


class OBESystem:
    """OBE system container with lazily built symbolic Lindblad matrices.

    ``system`` and ``dissipator`` are cached properties constructed on first
    access from ``H_symbolic`` and ``C_array`` (which fully determine them)
    using the sparse entrywise builders in
    ``generate_system_of_equations``. The recommended Rust solve path never
    reads them, so building an OBESystem no longer pays for the symbolic
    system of equations; consumers that do need the symbolic matrices (Julia
    code generation, visualization) trigger a fast on-demand build instead.

    ``system``/``dissipator`` may still be passed to the constructor (or
    assigned) to override the lazy build, e.g. by code that constructs them
    separately.
    """

    def __init__(
        self,
        ground: Sequence[states.CoupledState],
        excited: Sequence[states.CoupledState],
        QN: Sequence[states.CoupledState],
        H_int: npt.NDArray[np.complex128],
        V_ref_int: npt.NDArray[np.complex128],
        couplings: list[Any],
        H_symbolic: smp.MutableDenseMatrix,
        C_array: npt.NDArray[np.floating],
        system: smp.MutableDenseMatrix | None = None,
        coupling_symbols: Sequence[smp.Symbol] = (),
        polarization_symbols: Sequence[Sequence[smp.Symbol]] = (),
        dissipator: smp.MutableDenseMatrix | None = None,
        QN_original: Sequence[states.CoupledState] | None = None,
        decay_channels: Sequence[utils_decay.DecayChannel] | None = None,
        couplings_original: list[couplings_tlf.CouplingFields] | None = None,
    ) -> None:
        self.ground = ground
        self.excited = excited
        self.QN = QN
        self.H_int = H_int
        self.V_ref_int = V_ref_int
        self.couplings = couplings
        self.H_symbolic = H_symbolic
        self.C_array = C_array
        self.coupling_symbols = coupling_symbols
        self.polarization_symbols = polarization_symbols
        self.QN_original = QN_original
        self.decay_channels = decay_channels
        self.couplings_original = couplings_original
        self._system = system
        self._dissipator = dissipator

    @property
    def dissipator(self) -> smp.MutableDenseMatrix:
        """Symbolic Lindblad dissipator; built and cached on first access."""
        if self._dissipator is None:
            density_matrix = generate_density_matrix(self.H_symbolic.shape[0])
            self._dissipator = generate_dissipator_term(
                self.C_array, density_matrix, fast=True
            )
        return self._dissipator

    @dissipator.setter
    def dissipator(self, value: smp.MutableDenseMatrix | None) -> None:
        self._dissipator = value

    @property
    def system(self) -> smp.MutableDenseMatrix:
        """Symbolic density-matrix derivative; built and cached on first access."""
        if self._system is None:
            density_matrix = generate_density_matrix(self.H_symbolic.shape[0])
            hamiltonian_term = generate_hamiltonian_term(
                self.H_symbolic, density_matrix
            )
            self._system = hamiltonian_term + self.dissipator
        return self._system

    @system.setter
    def system(self, value: smp.MutableDenseMatrix | None) -> None:
        self._system = value

    def __repr__(self) -> str:
        ground = [s.largest for s in self.ground]
        ground = list(
            np.unique(
                [
                    f"|{s.electronic_state.name}, J = {s.J}, "  # type: ignore
                    f"P = {'+' if s.P == 1 else '-'}>"  # type: ignore
                    for s in ground
                ]
            )
        )
        ground_str: str = ", ".join(ground)  # type: ignore
        excited = [s.largest for s in self.excited]
        excited = list(
            np.unique(
                [
                    str(
                        f"|{s.electronic_state.name}, J = {s.J}, "  # type: ignore
                        f"F₁ = {smp.S(str(s.F1), rational=True)}, "  # type: ignore
                        f"F = {s.F}, "  # type: ignore
                        f"P = {'+' if s.P == 1 else '-'}>"  # type: ignore
                    )
                    for s in excited
                ]
            )
        )
        excited_str: str = ", ".join(excited)  # type: ignore
        return f"OBESystem(ground=[{ground_str}], excited=[{excited_str}])"


def _normalize_decay_channels(
    decay_channels: Optional[
        Union[Sequence[utils_decay.DecayChannel], utils_decay.DecayChannel]
    ],
) -> Optional[List[utils_decay.DecayChannel]]:
    if decay_channels is None:
        return None
    if isinstance(decay_channels, list):
        return decay_channels
    if not isinstance(decay_channels, (tuple, list, np.ndarray)):
        return [decay_channels]
    if isinstance(decay_channels, (tuple, np.ndarray)):
        return list(decay_channels)
    raise ValueError(
        f"decay_channels is type {type(decay_channels)}; supply a list, tuple"
        " or np.ndarray"
    )


def _retain_opposite_parity_transition_selectors(
    transitions: Sequence[Union[OpticalTransition, MicrowaveTransition]],
    transition_selectors: Sequence[couplings_tlf.TransitionSelector],
) -> List[couplings_tlf.TransitionSelector]:
    if len(transitions) != len(transition_selectors):
        raise ValueError(
            "transitions and transition_selectors must have the same length"
        )

    expanded: List[couplings_tlf.TransitionSelector] = []
    for transition, selector in zip(transitions, transition_selectors):
        if not isinstance(transition, OpticalTransition):
            expanded.append(selector)
            continue

        parity = transition.P_excited
        excited_selector = replace(transition.qn_select_excited, P=[parity, -parity])
        excited_states = [
            1 * state for state in states.generate_coupled_states_B(excited_selector)
        ]
        expanded.append(replace(selector, excited=excited_states))
    return expanded


def _generate_couplings(
    transition_selectors: Sequence[couplings_tlf.TransitionSelector],
    QN_basis: Sequence[states.CoupledState],
    H_int: npt.NDArray[np.complex128],
    QN: Sequence[states.CoupledState],
    V_ref_int: npt.NDArray[np.complex128],
    normalize_pol: bool,
    weak_main_fraction: float,
) -> List[Any]:
    couplings = []
    for ts in transition_selectors:
        ts.check_mains()
        if ts.ground_main is not None and ts.excited_main is not None:
            couplings.append(
                couplings_tlf.generate_coupling_field(
                    ts.ground_main,
                    ts.excited_main,
                    ts.ground,
                    ts.excited,
                    QN_basis,
                    H_int,
                    QN,
                    V_ref_int,
                    pol_vecs=ts.polarizations,
                    pol_main=ts.polarizations[0],
                    normalize_pol=normalize_pol,
                    weak_main_fraction=weak_main_fraction,
                    _default_main=ts.uses_default_mains,
                )
            )
        else:
            couplings.append(
                couplings_tlf.generate_coupling_field_automatic(
                    ts.ground,
                    ts.excited,
                    QN_basis,
                    H_int,
                    QN,
                    V_ref_int,
                    pol_vecs=ts.polarizations,
                    normalize_pol=normalize_pol,
                    weak_main_fraction=weak_main_fraction,
                )
            )
    return couplings


def _build_obe_system(
    transition_selectors: Sequence[couplings_tlf.TransitionSelector],
    QN_basis: Sequence[states.CoupledState],
    ground_states: Sequence[states.CoupledState],
    excited_states: Sequence[states.CoupledState],
    QN: Sequence[states.CoupledState],
    H_int: npt.NDArray[np.complex128],
    V_ref_int: npt.NDArray[np.complex128],
    qn_compact: Optional[
        Union[states.QuantumSelector, Sequence[states.QuantumSelector]]
    ],
    decay_channels: Optional[
        Union[Sequence[utils_decay.DecayChannel], utils_decay.DecayChannel]
    ],
    Γ: float,
    normalize_pol: bool,
    verbose: bool,
    weak_main_fraction: float,
) -> OBESystem:
    logger = logging.getLogger(__name__)

    if verbose:
        logger.info(
            "generate_OBE_system: 2/5 -> "
            "Generating the couplings corresponding to the transitions"
        )
    couplings = _generate_couplings(
        transition_selectors,
        QN_basis,
        H_int,
        QN,
        V_ref_int,
        normalize_pol,
        weak_main_fraction=weak_main_fraction,
    )

    if verbose:
        logger.info("generate_OBE_system: 3/5 -> Generating the symbolic Hamiltonian")
    if qn_compact is not None:
        H_symbolic, QN_compact = generate_total_symbolic_hamiltonian(
            QN, H_int, couplings, transition_selectors, qn_compact=qn_compact
        )
        couplings_compact = [
            compact_coupling_field(coupling, QN, qn_compact) for coupling in couplings
        ]
    else:
        H_symbolic = generate_total_symbolic_hamiltonian(
            QN, H_int, couplings, transition_selectors
        )
        QN_compact = None
        couplings_compact = None

    if verbose:
        logger.info("generate_OBE_system: 4/5 -> Generating the collapse matrices")
    C_array = couplings_tlf.collapse_matrices(
        QN, ground_states, excited_states, decay_rate=Γ, qn_compact=qn_compact
    )

    _decay_channels = _normalize_decay_channels(decay_channels)
    if _decay_channels is not None:
        indices = utils_decay.get_insert_level_indices(
            _decay_channels, QN, excited_states
        )
        couplings = [
            insert_levels_coupling_field(coupling, indices_insert=indices)
            for coupling in couplings
        ]
        original_indices = indices

        if (
            (qn_compact is not None)
            and (QN_compact is not None)
            and (couplings_compact is not None)
        ):
            indices, H_symbolic = utils_decay.add_levels_symbolic_hamiltonian(
                H_symbolic, _decay_channels, QN_compact, excited_states
            )
            C_array = utils_decay.add_decays_C_arrays(
                _decay_channels, indices, QN_compact, C_array, Γ
            )
            QN_compact = utils_decay.add_states_QN(_decay_channels, QN_compact, indices)
            couplings_compact = [
                insert_levels_coupling_field(coupling, indices_insert=indices)
                for coupling in couplings_compact
            ]
        else:
            indices, H_symbolic = utils_decay.add_levels_symbolic_hamiltonian(
                H_symbolic, _decay_channels, QN, excited_states
            )
            C_array = utils_decay.add_decays_C_arrays(
                _decay_channels, indices, QN, C_array, Γ
            )
        QN = utils_decay.add_states_QN(_decay_channels, QN, original_indices)
        H_int = insert_row_column_indices(H_int, original_indices)
        V_ref_int = insert_row_column_indices(V_ref_int, original_indices)
        for index in original_indices:
            V_ref_int[index, index] = 1

    if verbose:
        logger.info(
            "generate_OBE_system: 5/5 -> Assembling the OBE system (symbolic "
            "system of equations is now built lazily on first access)"
        )
    # The symbolic system/dissipator are no longer built here: they are lazy
    # cached properties on OBESystem, fully determined by H_symbolic and
    # C_array. The legacy `method` selector is validated by the public entry
    # points but no longer changes what is precomputed.

    return OBESystem(
        QN=QN_compact if QN_compact is not None else QN,
        ground=ground_states,
        excited=excited_states,
        couplings=couplings if couplings_compact is None else couplings_compact,
        H_symbolic=H_symbolic,
        H_int=H_int,
        V_ref_int=V_ref_int,
        C_array=C_array,
        coupling_symbols=[trans.Ω for trans in transition_selectors],
        polarization_symbols=[
            trans.polarization_symbols for trans in transition_selectors
        ],
        QN_original=None if qn_compact is None else QN,
        decay_channels=_decay_channels,
        couplings_original=None if qn_compact is None else couplings,
    )


def check_transitions_allowed(
    transition_selectors: Sequence[couplings_tlf.TransitionSelector],
) -> None:
    """
    Check if a sequence of TransitionSelectors are all allowed transitions.

    .. deprecated::
        No longer called during OBE setup. This applies the E1 selection rules to the
        *bare* dominant component (``state.largest``) of each main state, which gives the
        wrong answer in an electric or magnetic field: field mixing makes nominally
        forbidden pairs genuinely driveable. Transition validity is now decided by the
        mixed-state matrix element in
        :func:`centrex_tlf.couplings.generate_coupling_field`, which operates on the
        field-dressed eigenstates. Retained for diagnostic use only.

    Args:
        transition_selectors (Sequence[couplings_TlF.TransitionSelector]): Sequence of
        TransitionSelectors a set of transitions.

    Raises:
        AssertionError: error if any given transition is not allowed.
    """
    for transition_selector in transition_selectors:
        if (
            transition_selector.ground_main is not None
            and transition_selector.excited_main is not None
        ):
            try:
                ΔmF_allowed = couplings_tlf.utils.ΔmF_allowed(
                    transition_selector.polarizations[0]
                )
                couplings_tlf.utils.assert_transition_coupled_allowed(
                    cast(
                        states.CoupledBasisState,
                        transition_selector.ground_main.largest,
                    ),
                    cast(
                        states.CoupledBasisState,
                        transition_selector.excited_main.largest,
                    ),
                    ΔmF_allowed=ΔmF_allowed,
                )
            except AssertionError as err:
                raise AssertionError(
                    f"{transition_selector.description} with polarization "
                    f"{np.round(transition_selector.polarizations[0], 2)} => "
                    f"{err.args[0]}"
                )
        else:
            raise ValueError(
                "Cannot check if transition is allowed; no main states selected"
            )
    return


def generate_OBE_system(
    X_states: Union[states.QuantumSelector, Sequence[states.QuantumSelector]],
    B_states: Union[states.QuantumSelector, Sequence[states.QuantumSelector]],
    transition_selectors: Sequence[couplings_tlf.TransitionSelector],
    qn_compact: Optional[
        Union[states.QuantumSelector, Sequence[states.QuantumSelector]]
    ] = None,
    decay_channels: Optional[
        Union[Sequence[utils_decay.DecayChannel], utils_decay.DecayChannel]
    ] = None,
    E: npt.NDArray[np.floating] = np.array([0.0, 0.0, 0.0]),
    B: npt.NDArray[np.floating] = np.array([0.0, 0.0, 1e-5]),
    X_constants: constants.XConstants = constants.XConstants(),
    B_constants: constants.BConstants = constants.BConstants(),
    nuclear_spins: constants.TlFNuclearSpins = constants.TlFNuclearSpins(),
    Jmin_X: Optional[int] = None,
    Jmax_X: Optional[int] = None,
    Jmin_B: Optional[int] = None,
    Jmax_B: Optional[int] = None,
    transform: Optional[npt.NDArray[np.complex128]] = None,
    H_func_X: Optional[Callable] = None,
    H_func_B: Optional[Callable] = None,
    verbose: bool = False,
    normalize_pol: bool = False,
    Γ: float = hamiltonian.Γ,
    method: str | None = None,
    weak_main_fraction: float = DEFAULT_WEAK_MAIN_FRACTION,
) -> OBESystem:
    """Convenience function for generating the symbolic OBE system of equations.

    Args:

        X_states : X states to include in the OBE system
        B_states : B states to include in the OBE system
        transition_selectors (list): list of TransitionSelectors defining the
                                    transitions used in the OBE system.
        qn_compact (QuantumSelector): dataclass specifying a subset of states to
                                        select based on the quantum numbers
        decay_channels (DecayChannel): dataclass specifying the decay channel to
                                        add
        verbose (bool, optional): Log progress to INFO. Defaults to False.
        method (str | None): Deprecated compatibility argument. Passing
                        `"expanded"` or `"matrix"` emits `DeprecationWarning`
                        and has no effect. `OBESystem.system` and
                        `OBESystem.dissipator` are built lazily on first access.
        weak_main_fraction (float): Warn when |main_coupling| of a transition falls
                        below this fraction of the strongest element of its
                        coupling matrix. Lower it when a deliberately weak main
                        pair is intended, or pass 0 to silence the warning. A main
                        pair that is pruned from the coupling matrix warns whatever
                        the value. A main pair chosen by the package warns
                        below ten times this fraction. 0 does not silence the
                        warning that a very weak default pair is replaced.
                        One value applies to every transition, so with several,
                        prefer a value just below the intended ratio: 0 also
                        hides the warning for the others. Defaults to 1e-2.

    Returns:
        OBESystem: container holding the generated values
                    ground, exxcited, QN, H_int, V_ref_int, couplings, H_symbolic,
                    C_array, system
    """
    _warn_deprecated_method(method)

    QN_X_original = list(states.generate_coupled_states_X(X_states))
    QN_B_original = (
        list(states.generate_coupled_states_B(B_states))
        if isinstance(B_states, states.QuantumSelector) or len(B_states)
        else []
    )
    QN_original = QN_X_original + QN_B_original
    rtol = None
    stol = 1e-3
    if verbose:
        logging.basicConfig(level=logging.INFO)
        logger = logging.getLogger(__name__)
        logger.setLevel(logging.INFO)
        logger.info("generate_OBE_system: 1/5 -> Generating the reduced Hamiltonian")
    H_reduced = hamiltonian.generate_total_reduced_hamiltonian(
        X_states_approx=QN_X_original,
        B_states_approx=QN_B_original,
        E=E,
        B=B,
        Jmin_X=Jmin_X,
        Jmax_X=Jmax_X,
        Jmin_B=Jmin_B,
        Jmax_B=Jmax_B,
        rtol=rtol,
        stol=stol,
        X_constants=X_constants,
        B_constants=B_constants,
        nuclear_spins=nuclear_spins,
        transform=transform,
        H_func_X=H_func_X,
        H_func_B=H_func_B,
    )
    ground_states = H_reduced.X_states
    excited_states = H_reduced.B_states
    QN = H_reduced.QN
    H_int = H_reduced.H_int
    V_ref_int = H_reduced.V_ref_int

    return _build_obe_system(
        transition_selectors=transition_selectors,
        QN_basis=QN_original,
        ground_states=ground_states,
        excited_states=excited_states,
        QN=QN,
        H_int=H_int,
        V_ref_int=V_ref_int,
        qn_compact=qn_compact,
        decay_channels=decay_channels,
        Γ=Γ,
        normalize_pol=normalize_pol,
        verbose=verbose,
        weak_main_fraction=weak_main_fraction,
    )


def generate_OBE_system_transitions(
    transitions: Sequence[Union[OpticalTransition, MicrowaveTransition]],
    transition_selectors: Sequence[couplings_tlf.TransitionSelector],
    qn_compact: Optional[
        Union[states.QuantumSelector, Sequence[states.QuantumSelector], bool]
    ] = None,
    decay_channels: Optional[
        Union[Sequence[utils_decay.DecayChannel], utils_decay.DecayChannel]
    ] = None,
    E: npt.NDArray[np.floating] = np.array([0.0, 0.0, 0.0]),
    B: npt.NDArray[np.floating] = np.array([0.0, 0.0, 1e-5]),
    Γ: float = hamiltonian.Γ,
    X_constants: constants.XConstants = constants.XConstants(),
    B_constants: constants.BConstants = constants.BConstants(),
    nuclear_spins: constants.TlFNuclearSpins = constants.TlFNuclearSpins(),
    Jmin_X: Optional[int] = None,
    Jmax_X: Optional[int] = None,
    Jmin_B: Optional[int] = None,
    Jmax_B: Optional[int] = None,
    transform: Optional[npt.NDArray[np.complex128]] = None,
    H_func_X: Optional[Callable] = None,
    H_func_B: Optional[Callable] = None,
    verbose: bool = False,
    normalize_pol: bool = False,
    retain_opposite_parity_levels: Optional[bool] = None,
    method: str | None = None,
    weak_main_fraction: float = DEFAULT_WEAK_MAIN_FRACTION,
) -> OBESystem:
    """Convenience function for generating the symbolic OBE system of equations.

    Args:
        transitions (list): list of TransitionSelectors defining the transitions
                            used in the OBE system.
        qn_compact (QuantumSelector): dataclass specifying a subset of states to
                                        select based on the quantum numbers
        decay_channels (DecayChannel): dataclass specifying the decay channel to
                                        add
        retain_opposite_parity_levels: For optical transitions, retain the
                                        excited-state dressed levels connected to
                                        the opposite bare parity partner in the
                                        reduced OBE system. Defaults to None:
                                        True if E is not zero, which mixes the
                                        parities, and False otherwise. B does not
                                        count.
        H_func_X: Custom H(E, B) returning rad/s matrices in the full uncoupled
                    X construction basis. Precomputed functions require matching J bounds.
        H_func_B: Custom H(E, B) returning rad/s matrices in the full Omega B
                    construction basis, used during discovery and final construction.
        transform: Optional square/unitary X uncoupled-to-coupled transformation
                    in the package's generated construction basis ordering.
        verbose (bool, optional): Log progress to INFO. Defaults to False.
        method (str | None): Deprecated compatibility argument. Passing
                        `"expanded"` or `"matrix"` emits `DeprecationWarning`
                        and has no effect. `OBESystem.system` and
                        `OBESystem.dissipator` are built lazily on first access.
        weak_main_fraction (float): Warn when |main_coupling| of a transition falls
                        below this fraction of the strongest element of its
                        coupling matrix. Lower it when a deliberately weak main
                        pair is intended, or pass 0 to silence the warning. A main
                        pair that is pruned from the coupling matrix warns whatever
                        the value. A main pair chosen by the package warns
                        below ten times this fraction. 0 does not silence the
                        warning that a very weak default pair is replaced.
                        One value applies to every transition, so with several,
                        prefer a value just below the intended ratio: 0 also
                        hides the warning for the others. Defaults to 1e-2.

    Returns:
        OBESystem: container holding the generated values
                    ground, excited, QN, H_int, V_ref_int, couplings, H_symbolic,
                    C_array, system
    """
    rtol = None
    stol = 1e-3

    _warn_deprecated_method(method)
    retain_opposite_parity_levels = _resolve_retain_opposite_parity(
        retain_opposite_parity_levels, E
    )

    if verbose:
        logging.basicConfig(level=logging.INFO)
        logger = logging.getLogger(__name__)
        logger.setLevel(logging.INFO)
        logger.info("generate_OBE_system: 1/5 -> Generating the reduced Hamiltonian")
    H_reduced = hamiltonian.generate_reduced_hamiltonian_transitions(
        transitions=transitions,
        E=E,
        B=B,
        rtol=rtol,
        stol=stol,
        Jmin_X=Jmin_X,
        Jmax_X=Jmax_X,
        Jmin_B=Jmin_B,
        Jmax_B=Jmax_B,
        Xconstants=X_constants,
        Bconstants=B_constants,
        nuclear_spins=nuclear_spins,
        retain_opposite_parity_levels=retain_opposite_parity_levels,
        transform=transform,
        H_func_X=H_func_X,
        H_func_B=H_func_B,
    )

    if H_reduced.QN_basis is None:
        raise TypeError("H_reduced.QN_basis is None")

    if qn_compact is True:
        _qn_compact = generate_qn_compact(transitions, H_reduced)
    elif qn_compact is False:
        _qn_compact = None
    else:
        _qn_compact = qn_compact

    ground_states = H_reduced.X_states
    excited_states = H_reduced.B_states
    QN = H_reduced.QN
    H_int = H_reduced.H_int
    V_ref_int = H_reduced.V_ref_int
    _transition_selectors = (
        _retain_opposite_parity_transition_selectors(
            transitions, transition_selectors
        )
        if retain_opposite_parity_levels
        else transition_selectors
    )

    return _build_obe_system(
        transition_selectors=_transition_selectors,
        QN_basis=H_reduced.QN_basis,
        ground_states=ground_states,
        excited_states=excited_states,
        QN=QN,
        H_int=H_int,
        V_ref_int=V_ref_int,
        qn_compact=_qn_compact,
        decay_channels=decay_channels,
        Γ=Γ,
        normalize_pol=normalize_pol,
        verbose=verbose,
        weak_main_fraction=weak_main_fraction,
    )


def setup_OBE_system(
    X_states: Union[states.QuantumSelector, Sequence[states.QuantumSelector]],
    B_states: Union[states.QuantumSelector, Sequence[states.QuantumSelector]],
    transitions: Sequence[couplings_tlf.TransitionSelector],
    qn_compact: Optional[
        Union[Sequence[states.QuantumSelector], states.QuantumSelector]
    ] = None,
    decay_channels: Optional[
        Union[Sequence[utils_decay.DecayChannel], utils_decay.DecayChannel]
    ] = None,
    E: npt.NDArray[np.floating] = np.array([0.0, 0.0, 0.0]),
    B: npt.NDArray[np.floating] = np.array([0.0, 0.0, 1e-5]),
    X_constants: constants.XConstants = constants.XConstants(),
    B_constants: constants.BConstants = constants.BConstants(),
    nuclear_spins: constants.TlFNuclearSpins = constants.TlFNuclearSpins(),
    Jmin_X: Optional[int] = None,
    Jmax_X: Optional[int] = None,
    Jmin_B: Optional[int] = None,
    Jmax_B: Optional[int] = None,
    transform: Optional[npt.NDArray[np.complex128]] = None,
    H_func_X: Optional[Callable] = None,
    H_func_B: Optional[Callable] = None,
    verbose: bool = False,
    normalize_pol: bool = False,
    method: str | None = None,
    weak_main_fraction: float = DEFAULT_WEAK_MAIN_FRACTION,
):
    """Convenience function for generating the OBE system

    Args:
        X_states : X states to include in the OBE system
        B_states : B states to include in the OBE system
        ode_parameters (odeParameters): dataclass containing the ode parameters.
                                        e.g. Ω, δ, vz, ..., etc.
        transitions (TransitionSelector): object containing all information
                                            required to generate the coupling
                                            matrices and symbolic matrix for
                                            each transition
        qn_compact (QuantumSelector): dataclass specifying a subset of states to
                                        select based on the quantum numbers
        full_output (bool, optional): Returns all matrices, states etc. if True,
                                        Returns only QN if False.
                                        Defaults to False.
        decay_channels (DecayChannel): dataclass specifying the decay channel to
                                        add
        verbose (bool, optional): Log progress to INFO. Defaults to False.
        weak_main_fraction (float): Warn when |main_coupling| of a transition falls
                                        below this fraction of the strongest element
                                        of its coupling matrix, see
                                        generate_OBE_system. Defaults to 1e-2.

    Returns:
        full_output == True:
            list: list of states in system
        full_output == False:
            OBESystem: container holding the generated values
                        ground, exxcited, QN, H_int, V_ref_int, couplings,
                        H_symbolic, C_array, system
    """
    _warn_deprecated_method(method)
    obe_system = generate_OBE_system(
        X_states,
        B_states,
        transitions,
        qn_compact=qn_compact,
        decay_channels=decay_channels,
        E=E,
        B=B,
        X_constants=X_constants,
        B_constants=B_constants,
        nuclear_spins=nuclear_spins,
        Jmin_X=Jmin_X,
        Jmax_X=Jmax_X,
        Jmin_B=Jmin_B,
        Jmax_B=Jmax_B,
        transform=transform,
        H_func_X=H_func_X,
        H_func_B=H_func_B,
        verbose=verbose,
        normalize_pol=normalize_pol,
        method=None,
        weak_main_fraction=weak_main_fraction,
    )
    return obe_system


def setup_OBE_system_transitions(
    transitions: Sequence[Union[OpticalTransition, MicrowaveTransition]],
    transition_selectors: Sequence[couplings_tlf.TransitionSelector],
    qn_compact: Optional[
        Union[Sequence[states.QuantumSelector], states.QuantumSelector, bool]
    ] = None,
    decay_channels: Optional[
        Union[Sequence[utils_decay.DecayChannel], utils_decay.DecayChannel]
    ] = None,
    E: npt.NDArray[np.floating] = np.array([0.0, 0.0, 0.0]),
    B: npt.NDArray[np.floating] = np.array([0.0, 0.0, 1e-5]),
    X_constants: constants.XConstants = constants.XConstants(),
    B_constants: constants.BConstants = constants.BConstants(),
    nuclear_spins: constants.TlFNuclearSpins = constants.TlFNuclearSpins(),
    Jmin_X: Optional[int] = None,
    Jmax_X: Optional[int] = None,
    Jmin_B: Optional[int] = None,
    Jmax_B: Optional[int] = None,
    transform: Optional[npt.NDArray[np.complex128]] = None,
    H_func_X: Optional[Callable] = None,
    H_func_B: Optional[Callable] = None,
    verbose: bool = False,
    normalize_pol: bool = False,
    Γ: float = hamiltonian.Γ,
    retain_opposite_parity_levels: Optional[bool] = None,
    method: str | None = None,
    weak_main_fraction: float = DEFAULT_WEAK_MAIN_FRACTION,
) -> OBESystem:
    """Convenience function for generating the OBE system

    Args:
        ode_parameters (odeParameters): dataclass containing the ode parameters.
                                        e.g. Ω, δ, vz, ..., etc.
        transitions (Sequence[TransitionSelector]): Sequence containing all transition
                                            information required to generate
                                            the coupling matrices and symbolic matrix
                                            for each transition
        qn_compact (QuantumSelector): dataclass specifying a subset of states to
                                        select based on the quantum numbers
        full_output (bool, optional): Returns all matrices, states etc. if True,
                                        Returns only QN if False.
                                        Defaults to False.
        decay_channels (DecayChannel): dataclass specifying the decay channel to
                                        add
        retain_opposite_parity_levels: For optical transitions, retain the
                                        excited-state dressed levels connected to
                                        the opposite bare parity partner in the
                                        reduced OBE system. Defaults to None:
                                        True if E is not zero, which mixes the
                                        parities, and False otherwise. B does not
                                        count.
        verbose (bool, optional): Log progress to INFO. Defaults to False.
        weak_main_fraction (float): Warn when |main_coupling| of a transition falls
                                        below this fraction of the strongest element
                                        of its coupling matrix, see
                                        generate_OBE_system_transitions.
                                        Defaults to 1e-2.

    Returns:
        full_output == True:
            list: list of states in system
        full_output == False:
            OBESystem: container holding the generated values
                        ground, exxcited, QN, H_int, V_ref_int, couplings,
                        H_symbolic, C_array, system
    """
    _warn_deprecated_method(method)
    obe_system = generate_OBE_system_transitions(
        transitions=transitions,
        transition_selectors=transition_selectors,
        qn_compact=qn_compact,
        decay_channels=decay_channels,
        E=E,
        B=B,
        Γ=Γ,
        X_constants=X_constants,
        B_constants=B_constants,
        nuclear_spins=nuclear_spins,
        Jmin_X=Jmin_X,
        Jmax_X=Jmax_X,
        Jmin_B=Jmin_B,
        Jmax_B=Jmax_B,
        transform=transform,
        H_func_X=H_func_X,
        H_func_B=H_func_B,
        verbose=verbose,
        normalize_pol=normalize_pol,
        retain_opposite_parity_levels=retain_opposite_parity_levels,
        method=None,
        weak_main_fraction=weak_main_fraction,
    )

    return obe_system
