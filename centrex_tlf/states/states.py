from __future__ import annotations

import abc
import sys
import warnings
from dataclasses import dataclass
from enum import Enum, auto
from functools import lru_cache
from typing import (
    Any,
    Callable,
    Generic,
    List,
    Literal,
    Optional,
    Sequence,
    Tuple,
    TypeVar,
    Union,
    cast,
    overload,
)

if sys.version_info < (3, 11):
    from typing_extensions import Self
else:
    from typing import Self

import numpy as np
import numpy.typing as npt
import sympy as sp

from .utils import CGc


@lru_cache(maxsize=4096)
def _exact_number(value: float) -> sp.Basic:
    """Exact form of a quantum number for labels, such as 3/2 for 1.5.

    Cached because sympy parses a string for each one.
    """
    return sp.S(str(value), rational=True)


def _half_int_to_int2(x: float | int | None) -> int:
    """Convert integer/half-integer quantum numbers to an exact int via 2*x.

    This is used for deterministic hashing across processes.
    """
    if x is None:
        return 0
    return int(round(2 * float(x)))


def _optional_int_hash_value(x: int | None) -> tuple[int, int]:
    """Encode an optional integer quantum number for deterministic hashing."""
    if x is None:
        return (0, 0)
    return (1, int(x))


def _optional_half_int_hash_value(x: float | int | None) -> tuple[int, int]:
    """Encode an optional half-integer quantum number for deterministic hashing."""
    if x is None:
        return (0, 0)
    return (1, _half_int_to_int2(x))

__all__ = [
    "ElectronicState",
    "BasisState",
    "CoupledBasisState",
    "UncoupledBasisState",
    "State",
    "BasisStates_from_State",
    "Basis",
    "CoupledState",
    "UncoupledState",
    "expand_uncoupled_parity_to_omega_components",
]


class ElectronicState(Enum):
    X = auto()
    B = auto()


class Basis(Enum):
    Uncoupled = auto()
    Coupled = auto()
    CoupledP = auto()
    CoupledΩ = auto()


class Parity(Enum):
    Pos = +1
    Neg = -1


class BasisState(abc.ABC):
    J: int
    electronic_state: Optional[ElectronicState]
    basis: Optional[Basis]

    @property
    def isCoupled(self) -> bool:
        return isinstance(self, CoupledBasisState)

    @property
    def isUncoupled(self) -> bool:
        return isinstance(self, UncoupledBasisState)

    # scalar product (psi * a)
    def __mul__(self, a: Union[float, complex, int]):
        raise NotImplementedError

    # scalar product (a * psi)
    def __rmul__(self, a: Union[float, complex, int]):
        raise NotImplementedError

    def __matmul__(self, other) -> int | float | complex:
        raise NotImplementedError

    def __add__(self, other):
        raise NotImplementedError

    def print_quantum_numbers(self, printing: bool = False) -> str:
        raise NotImplementedError

    def transform_to_omega_basis(self):
        raise NotImplementedError

    def transform_to_parity_basis(self):
        raise NotImplementedError

    def state_string_custom(self, quantum_numbers: list[str]) -> str:
        raise NotImplementedError


class CoupledBasisState(BasisState):
    __slots__ = (
        "F",
        "mF",
        "F1",
        "J",
        "I1",
        "I2",
        "Omega",
        "Ω",
        "P",
        "electronic_state",
        "basis",
        "v",
        "_hash",
        "_frozen",
    )

    _hash: int

    def __init__(
        self,
        F: Optional[int] = None,
        mF: Optional[int] = None,
        F1: Optional[float] = None,
        J: Optional[int] = None,
        I1: Optional[float] = None,
        I2: Optional[float] = None,
        Omega: Optional[int] = None,
        P: Optional[int] = None,
        electronic_state: Optional[ElectronicState] = None,
        basis: Optional[Basis] = None,
        v: Optional[str] = None,
        **kwargs,
    ):
        if "Ω" in kwargs:
            Omega = kwargs.pop("Ω") if Omega is None else Omega
        object.__setattr__(self, "_frozen", False)
        self.F = F
        self.mF = mF
        self.F1 = F1
        self.J = J
        self.I1 = I1
        self.I2 = I2
        self.Omega = Omega
        self.Ω = Omega
        self.P = P
        self.electronic_state = electronic_state

        # determine which basis we are in
        if basis is not None:
            self.basis = basis
        elif (self.P is None) and (self.electronic_state == ElectronicState.B):
            self.basis = Basis.CoupledΩ
        elif self.electronic_state == ElectronicState.B:
            self.basis = Basis.CoupledP
        elif self.electronic_state == ElectronicState.X:
            self.basis = Basis.Coupled
        else:
            self.basis = None
        self.v = v

        object.__setattr__(
            self,
            "_hash",
            hash(
                (
                    _optional_int_hash_value(self.F),
                    _optional_int_hash_value(self.mF),
                    _half_int_to_int2(self.I1),
                    _half_int_to_int2(self.I2),
                    _optional_half_int_hash_value(self.F1),
                    _optional_int_hash_value(self.J),
                    self.Omega,
                    (self.P if self.P is not None else 0),
                    (self.electronic_state.value if self.electronic_state else 0),
                    (self.v if self.v is not None else -1),
                    (self.basis.value if self.basis else 0),
                )
            ),
        )
        object.__setattr__(self, "_frozen", True)

    def __setattr__(self, name: str, value) -> None:
        if getattr(self, "_frozen", False):
            raise AttributeError(
                f"{type(self).__name__} is immutable; cannot set {name}"
            )
        object.__setattr__(self, name, value)

    # equality testing
    def __eq__(self, other: object) -> bool:
        if type(other) is not CoupledBasisState:
            return False
        elif self is other:
            return True
        elif self._hash != other._hash:
            # equal states always have equal hashes
            return False
        else:
            return (
                self.F == other.F
                and self.mF == other.mF
                and self.I1 == other.I1
                and self.I2 == other.I2
                and self.F1 == other.F1
                and self.J == other.J
                and self.Omega == other.Omega
                and self.P == other.P
                and self.electronic_state == other.electronic_state
                and self.v == other.v
                and self.basis == other.basis
            )

    @overload
    def __matmul__(self, other: CoupledBasisState) -> Literal[0, 1]: ...

    @overload
    def __matmul__(self, other: UncoupledBasisState) -> int | float | complex: ...

    # inner product
    def __matmul__(self, other):
        if (type(other) is not CoupledBasisState) and (
            type(other) is not UncoupledBasisState
        ):
            raise TypeError(
                "can only matmul CoupledBasisState with CoupledBasisState or "
                f"UncoupledBasisState (not {type(other)})"
            )
        if isinstance(other, CoupledBasisState):
            if self == other:
                return 1
            else:
                return 0
        else:
            # other is UncoupledBasisState, cast for type checker
            other_uncoupled = cast(UncoupledBasisState, other)
            return (
                UncoupledState([(1, other_uncoupled)]) @ self.transform_to_uncoupled()
            )

    # superposition: addition
    def __add__(self, other: Self) -> CoupledState:
        if self == other:
            return CoupledState([(2, self)])
        elif type(other) is CoupledBasisState:
            if self.basis == other.basis:
                return CoupledState([(1, self), (1, other)])
            else:
                raise TypeError("can only add BasisStates with the same basis")
        else:
            raise TypeError(
                f"can only add CoupledBasisState (not {type(other)}) "
                "to CoupledBasisState"
            )

    # superposition: subtraction
    def __sub__(self, other: Self) -> CoupledState | Literal[0]:
        if self == other:
            return 0
        elif type(other) is CoupledBasisState:
            if self.basis == other.basis:
                return CoupledState([(1, self), (-1, other)])
            else:
                raise TypeError("can only add BasisStates withe same basis")
        else:
            raise TypeError(
                f"can only subtract CoupledBasisState (not {type(other)}) "
                "from CoupledBasisState"
            )

    # scalar product (psi * a)
    def __mul__(self, a: Union[complex, float, int]) -> CoupledState:
        return CoupledState([(a, self)])

    # scalar product (a * psi)
    def __rmul__(self, a: Union[float, complex, int]) -> CoupledState:
        return self * a

    def __hash__(self) -> int:
        # P = self.P if self.P is not None else 2
        # ev = self.electronic_state.value if self.electronic_state is not None else 0
        # v = self.v if self.v is not None else -1
        # basis_val = self.basis.value if self.basis is not None else 0
        return self._hash

    def __repr__(self) -> str:
        return self.state_string()

    def _format_quantum_numbers_helper(
        self,
    ) -> tuple[
        sp.Rational,
        sp.Rational,
        sp.Rational,
        sp.Rational,
        sp.Rational,
        sp.Rational,
        Optional[str],
        Optional[int],
        Optional[int],
    ]:
        F = _exact_number(self.F)
        mF = _exact_number(self.mF)
        F1 = _exact_number(self.F1)
        J = _exact_number(self.J)
        I1 = _exact_number(self.I1)
        I2 = _exact_number(self.I2)
        P: Optional[str] = None
        if self.P is not None:
            if self.P == 1:
                P = "+"
            elif self.P == -1:
                P = "-"
        Omega = self.Omega
        v = self.v
        return F, mF, F1, J, I1, I2, P, Omega, v

    def state_string(self) -> str:
        F, mF, F1, J, I1, I2, P, Omega, v = self._format_quantum_numbers_helper()

        string = f"J = {J}, F₁ = {F1}, F = {F}, mF = {mF}, I₁ = {I1}, I₂ = {I2}"

        if self.electronic_state is not None:
            string = f"{self.electronic_state.name}, {string}"
        if self.P is not None:
            string = f"{string}, P = {P}"
        if Omega is not None:
            string = f"{string}, Ω = {Omega}"
        if v is not None:
            string = f"{string}, v = {v}"
        return "|" + string + ">"

    def state_string_custom(self, quantum_numbers: List[str]) -> str:
        F, mF, F1, J, I1, I2, P, Omega, v = self._format_quantum_numbers_helper()
        formatted = {"F": F, "mF": mF, "F1": F1, "J": J, "I1": I1, "I2": I2, "P": P, "Omega": Omega, "v": v}

        string = ""
        for name in quantum_numbers:
            if "electronic" in name and self.electronic_state:
                string += f"{self.electronic_state.name}, "
            else:
                val = getattr(self, name)
                if val is not None:
                    if name == "Ω":
                        string += f"{name} = {Omega}, "
                    else:
                        string += f"{name} = {formatted.get(name, val)}, "
        string = string.strip(", ")
        return "|" + string + ">"

    def print_quantum_numbers(self, printing: bool = False) -> str:
        """Print or return the string representation of quantum numbers.

        Args:
            printing: If True, print to stdout. Defaults to False.

        Returns:
            String representation of the state
        """
        if printing:
            print(self.state_string())
        return self.state_string()

    def transform_to_uncoupled(self) -> UncoupledState:
        """Transform from coupled to uncoupled basis representation.

        Converts a coupled basis state |J F1 F mF⟩ to an uncoupled basis
        representation as a sum of |J mJ I1 m1 I2 m2⟩ states using
        Clebsch-Gordan coefficients.

        Returns:
            UncoupledState: Normalized uncoupled basis representation
        """
        F = self.F
        mF = self.mF
        F1 = self.F1
        J = self.J
        I1 = self.I1
        I2 = self.I2
        electronic_state = self.electronic_state
        P = self.P
        Omega = self.Omega

        mF1s = np.arange(-F1, F1 + 1, 1)
        mJs = range(-J, J + 1, 1)
        m1s = np.arange(-I1, I1 + 1, 1)
        m2s = np.arange(-I2, I2 + 1, 1)

        uncoupled_state = UncoupledState()

        for mF1 in mF1s:
            for mJ in mJs:
                if abs(mJ + m1s[0]) > F1 and abs(mJ + m1s[-1]) > F1:
                    continue
                for m1 in m1s:
                    if mJ + m1 != mF1:
                        continue
                    for m2 in m2s:
                        if mF1 + m2 != mF:
                            continue
                        amp = CGc(J, mJ, I1, m1, F1, mF1) * CGc(F1, mF1, I2, m2, F, mF)
                        if amp == 0:
                            continue
                        basis_state = UncoupledBasisState(
                            J,
                            mJ,
                            I1,
                            float(m1),
                            I2,
                            float(m2),
                            P=P,
                            Omega=Omega,
                            electronic_state=electronic_state,
                        )
                        uncoupled_state = uncoupled_state + UncoupledState(
                            [(amp, basis_state)]
                        )

        try:
            uncoupled_state = uncoupled_state.normalize()
        except ValueError:
            warnings.warn(
                f"transform_to_uncoupled produced zero-norm state for {self}",
                stacklevel=2,
            )
        return uncoupled_state

    def transform_to_omega_basis(self) -> CoupledState:
        """Transform parity eigenstate to Omega eigenstate basis.

        Converts a parity basis state to an Omega basis representation.
        For ground X state (Omega=0), returns the state unchanged.

        Returns:
            CoupledState in Omega basis representation
        """
        F = self.F
        mF = self.mF
        F1 = self.F1
        J = self.J
        I1 = self.I1
        I2 = self.I2
        electronic_state = self.electronic_state
        P = self.P
        Omega = self.Omega

        if self.basis is None:
            raise ValueError("Unknown basis state, can't transform to Ω basis")
        if P is None:
            raise ValueError(
                "Can't transform state to Omega basis if parity is not known"
            )

        # Check that not already in omega basis
        if self.basis == Basis.CoupledP and self.electronic_state == ElectronicState.B:
            state_minus = 1 * CoupledBasisState(
                F,
                mF,
                F1,
                J,
                I1,
                I2,
                Omega=-1 * Omega,
                P=None,
                electronic_state=electronic_state,
                basis=Basis.CoupledΩ,
                v=self.v,
            )
            state_plus = 1 * CoupledBasisState(
                F,
                mF,
                F1,
                J,
                I1,
                I2,
                Omega=1 * Omega,
                P=None,
                electronic_state=electronic_state,
                basis=Basis.CoupledΩ,
                v=self.v,
            )
            state: CoupledState = (
                1 / np.sqrt(2) * (state_plus + P * (-1) ** (J) * state_minus)
            )
            return state

        elif self.basis == Basis.Coupled and self.electronic_state == ElectronicState.X:
            raise ValueError("Cannot transform X state to Omega basis")
        else:
            raise ValueError("Cannot transform to Omega basis")

    def transform_to_parity_basis(self) -> CoupledState:
        """Transform Omega eigenstate to parity eigenstate basis.

        Converts an Omega basis state to a parity basis representation.
        The transformation uses: |J Ω P⟩ = (|J Ω⟩ + P(-1)^J |J -Ω⟩) / √2

        Returns:
            CoupledState in parity basis representation

        Raises:
            ValueError: If state cannot be transformed (e.g., already in parity basis)
        """
        """
        Transforms self from Omega eigenstate basis (i.e. signed Omega) to
        parity eigenstate basis (unsigned Omega, P is good quantum number).
        Doing this is only defined for electronic state B.
        """
        F = self.F
        mF = self.mF
        F1 = self.F1
        J = self.J
        I1 = self.I1
        I2 = self.I2
        electronic_state = self.electronic_state
        P = self.P
        Omega = self.Omega
        S = 0

        # Check that not already in parity basis

        if (self.basis == Basis.CoupledΩ) or (
            P is None and not electronic_state == ElectronicState.X
        ):
            if np.sign(Omega) == 1:
                state = (
                    1
                    / np.sqrt(2)
                    * (
                        1
                        * CoupledBasisState(
                            F,
                            mF,
                            F1,
                            J,
                            I1,
                            I2,
                            Omega=np.abs(Omega),
                            P=+1,
                            electronic_state=electronic_state,
                        )
                        + 1
                        * CoupledBasisState(
                            F,
                            mF,
                            F1,
                            J,
                            I1,
                            I2,
                            Omega=np.abs(Omega),
                            P=-1,
                            electronic_state=electronic_state,
                        )
                    )
                )

            elif np.sign(Omega) == -1:
                state = (
                    1
                    / np.sqrt(2)
                    * (-1) ** (J - S)
                    * (
                        1
                        * CoupledBasisState(
                            F,
                            mF,
                            F1,
                            J,
                            I1,
                            I2,
                            Omega=np.abs(Omega),
                            P=+1,
                            electronic_state=electronic_state,
                        )
                        - 1
                        * CoupledBasisState(
                            F,
                            mF,
                            F1,
                            J,
                            I1,
                            I2,
                            Omega=np.abs(Omega),
                            P=-1,
                            electronic_state=electronic_state,
                        )
                    )
                )
        else:
            state = 1 * self

        return state  # type: ignore[return-value]


# Class for uncoupled basis states
class UncoupledBasisState(BasisState):
    __slots__ = (
        "J",
        "mJ",
        "I1",
        "m1",
        "I2",
        "m2",
        "Omega",
        "P",
        "electronic_state",
        "basis",
        "v",
        "_hash",
        "_frozen",
    )
    _hash: int

    # constructor
    def __init__(
        self,
        J: int,
        mJ: int,
        I1: float,
        m1: float,
        I2: float,
        m2: float,
        Omega: Optional[int] = None,
        P: Optional[int] = None,
        electronic_state: Optional[ElectronicState] = None,
        energy: Optional[float] = None,
        basis: Optional[Basis] = None,
        v: Optional[int] = None,
    ):
        object.__setattr__(self, "_frozen", False)
        self.J, self.mJ = J, mJ
        self.I1, self.m1 = I1, m1
        self.I2, self.m2 = I2, m2
        if Omega is not None:
            self.Omega = Omega
        else:
            raise ValueError("need to supply Omega")
        if P is not None:
            self.P = P
        else:
            raise ValueError("need to supply parity P")
        if electronic_state is None or not isinstance(
            electronic_state, ElectronicState
        ):
            raise ValueError("need to supply electronic state")
        else:
            self.electronic_state = electronic_state
        if basis is not None:
            self.basis = basis
        else:
            self.basis = Basis.Uncoupled

        self.v = v

        # cached hash computed once, must match __eq__ fields
        object.__setattr__(
            self,
            "_hash",
            hash(
                (
                    self.J,
                    self.mJ,
                    _half_int_to_int2(self.I1),
                    _half_int_to_int2(self.m1),
                    _half_int_to_int2(self.I2),
                    _half_int_to_int2(self.m2),
                    self.Omega,
                    self.P,
                    self.electronic_state.value,
                    self.basis.value,
                    (self.v if self.v is not None else -1),
                )
            ),
        )
        object.__setattr__(self, "_frozen", True)

    # equality testing
    def __eq__(self, other: object) -> bool:
        if type(other) is not UncoupledBasisState:
            return False
        else:
            return (
                self.J == other.J
                and self.mJ == other.mJ
                and self.I1 == other.I1
                and self.I2 == other.I2
                and self.m1 == other.m1
                and self.m2 == other.m2
                and self.Omega == other.Omega
                and self.P == other.P
                and self.electronic_state == other.electronic_state
                and self.basis == other.basis
                and self.v == other.v
            )

    @overload
    def __matmul__(self, other: UncoupledBasisState) -> Literal[1, 0]: ...

    @overload
    def __matmul__(self, other: CoupledBasisState) -> int | float | complex: ...

    # inner product
    def __matmul__(self, other):
        if isinstance(other, UncoupledBasisState):
            if self == other:
                return 1
            else:
                return 0
        elif type(other) is CoupledBasisState:
            return UncoupledState([(1, self)]) @ other.transform_to_uncoupled()
        else:
            raise TypeError(
                "can only multiply UncoupledBasisState with UncoupledBasisState or "
                f"CoupledBasisState (not {type(other)}"
            )

    # superposition: addition
    def __add__(self, other: UncoupledBasisState) -> UncoupledState:
        if self == other:
            return UncoupledState([(2, self)])
        elif type(other) is UncoupledBasisState:
            return UncoupledState([(1, self), (1, other)])
        else:
            raise TypeError(
                f"can only add UncoupledBasisState (not {type(other)}) "
                "to UncoupledBasisState"
            )

    # superposition: subtraction
    def __sub__(self, other: UncoupledBasisState) -> Union[int, UncoupledState]:
        if self == other:
            return 0
        elif type(other) is UncoupledBasisState:
            return UncoupledState([(1, self), (-1, other)])
        else:
            raise TypeError(
                f"can only subtract UncoupledBasisState (not {type(other)}) "
                "from UncoupledBasisState"
            )

    # scalar product (psi * a)
    def __mul__(self, a: Union[float, complex, int]) -> UncoupledState:
        return UncoupledState([(a, self)])

    # scalar product (a * psi)
    def __rmul__(self, a: Union[float, complex, int]) -> UncoupledState:
        return self * a

    def __hash__(self) -> int:
        return self._hash

    def __repr__(self) -> str:
        return self.state_string()

    def _format_quantum_numbers_helper(
        self, name: str
    ) -> tuple[
        str,
        Optional[sp.Rational | int | str],
    ]:
        if name == "J":
            return ("J", _exact_number(self.J))
        elif name == "mJ":
            return ("mJ", _exact_number(self.mJ))
        elif name == "I1":
            return ("I₁", _exact_number(self.I1))
        elif name == "I2":
            return ("I₂", _exact_number(self.I2))
        elif name == "m1":
            return ("m₁", _exact_number(self.m1))
        elif name == "m2":
            return ("m₂", _exact_number(self.m2))
        elif name == "P":
            P: str = ""
            if self.P == 1:
                P = "+"
            elif self.P == -1:
                P = "-"
            return ("P", P)
        elif name == "Omega" or name == "Ω":
            return ("Ω", self.Omega)
        else:
            return (name, None)

    def state_string(self) -> str:
        quantum_numbers = ["J", "mJ", "I1", "m1", "I2", "m2", "P", "Omega"]
        return self.state_string_custom(quantum_numbers)

    def state_string_custom(self, quantum_numbers: list[str]) -> str:
        string = ""
        for name in quantum_numbers:
            if "electronic" in name and self.electronic_state:
                string += f"{self.electronic_state.name}, "
            else:
                label, value = self._format_quantum_numbers_helper(name)
                if value is not None:
                    string += f"{label} = {value}, "
        string = string.strip(", ")
        return "|" + string + ">"

    def print_quantum_numbers(self, printing: bool = False) -> str:
        """Print or return the string representation of quantum numbers.

        Args:
            printing: If True, print to stdout. Defaults to False.

        Returns:
            String representation of the state
        """
        if printing:
            print(self.state_string())
        return self.state_string()

    def transform_to_coupled(self) -> CoupledState:
        """Transform from uncoupled to coupled basis representation.

        Converts an uncoupled basis state |J mJ I1 m1 I2 m2⟩ to a coupled basis
        representation as a sum of |J F1 F mF⟩ states using Clebsch-Gordan coefficients.

        Returns:
            CoupledState: Normalized coupled basis representation
        """
        # Determine quantum numbers
        J = self.J
        mJ = self.mJ
        I1 = self.I1
        m1 = self.m1
        I2 = self.I2
        m2 = self.m2
        Omega = 0 if self.Omega is None else self.Omega
        electronic_state = self.electronic_state
        P = self.P

        # Determine what mF has to be
        mF = int(mJ + m1 + m2)

        uncoupled_state = self

        data: list[tuple[complex, CoupledBasisState]] = []

        # Loop over possible values of F1, F and m_F
        for F1 in np.arange(abs(J - I1), J + I1 + 1):
            F_min = int(abs(F1 - I2))
            F_max = int(F1 + I2)
            for F in range(F_min, F_max + 1):
                if np.abs(mF) <= F:
                    coupled_state = CoupledBasisState(
                        F,
                        mF,
                        float(F1),
                        J,
                        I1,
                        I2,
                        Omega=Omega,
                        P=P,
                        electronic_state=electronic_state,
                        v=self.v,
                    )
                    amp = uncoupled_state @ coupled_state
                    data.append((amp, coupled_state))

        return CoupledState(data)

    def transform_to_omega_basis(self) -> UncoupledState:
        """Transform parity eigenstate to Omega eigenstate basis.

        Converts an uncoupled parity basis state to an Omega basis representation.
        For ground X state (Omega=0), returns the state unchanged.

        Returns:
            UncoupledState in Omega basis representation

        Raises:
            ValueError: If state is already in Omega basis or cannot be transformed
        """
        return UncoupledState(expand_uncoupled_parity_to_omega_components(self))


def expand_uncoupled_parity_to_omega_components(
    state: UncoupledBasisState,
) -> list[tuple[complex, UncoupledBasisState]]:
    """Expand an uncoupled parity-basis B state into signed-Omega components.

    This is the uncoupled analogue of `CoupledBasisState.transform_to_omega_basis`:
    |J, |Omega|, P> = (|J, +|Omega|> + P(-1)^J |J, -|Omega|>) / sqrt(2).

    X-state and Omega=0 states are already in a single Omega component and are
    returned unchanged.
    """
    if (
        state.electronic_state == ElectronicState.B
        and state.P is not None
        and state.Omega != 0
    ):
        omega_abs = abs(state.Omega)
        amp_plus = 1.0 / np.sqrt(2)
        amp_minus = state.P * ((-1) ** state.J) / np.sqrt(2)
        state_plus = UncoupledBasisState(
            J=state.J,
            mJ=state.mJ,
            I1=state.I1,
            m1=state.m1,
            I2=state.I2,
            m2=state.m2,
            Omega=omega_abs,
            P=state.P,
            electronic_state=state.electronic_state,
            basis=state.basis,
            v=state.v,
        )
        state_minus = UncoupledBasisState(
            J=state.J,
            mJ=state.mJ,
            I1=state.I1,
            m1=state.m1,
            I2=state.I2,
            m2=state.m2,
            Omega=-omega_abs,
            P=state.P,
            electronic_state=state.electronic_state,
            basis=state.basis,
            v=state.v,
        )
        return [(complex(amp_plus), state_plus), (complex(amp_minus), state_minus)]

    return [(1.0 + 0j, state)]


S = TypeVar("S", bound=BasisState)


class State(Generic[S]):
    # Set high priority to ensure our __mul__ and __rmul__ are called instead of numpy's
    __array_priority__ = 1000

    def __init__(
        self,
        data: Sequence[
            Tuple[
                Union[int, float, complex],
                S,
            ]
        ],
        remove_zero_amp_cpts: bool = True,
    ):
        # remove components with zero amplitudes
        # Ensure data is a list, not a numpy array or other sequence type
        if remove_zero_amp_cpts:
            self.data = [(amp, cpt) for amp, cpt in data if amp != 0]
        else:
            self.data = list(data)

    def _create_new_instance(
        self,
        data: Sequence[
            Tuple[
                Union[int, float, complex],
                S,
            ]
        ],
        remove_zero_amp_cpts: bool = True,
    ) -> Self:
        return self.__class__(data, remove_zero_amp_cpts)

    # superposition: addition
    def __add__(self, other: Self) -> Self:
        """Add two states by combining amplitudes of common basis states.

        Preserves order from self, then adds new states from other.

        Args:
            other: State to add to this state

        Returns:
            New state with combined amplitudes
        """
        # Build a dictionary for quick lookup but preserve order using a list
        data: List[Tuple[Union[int, float, complex], S]] = []
        seen_states: dict[S, int] = {}  # Maps basis_state to index in data

        # Add all components from self
        for amp, basis_state in self.data:
            seen_states[basis_state] = len(data)
            data.append((amp, basis_state))

        # Add/combine components from other
        for amp, basis_state in other.data:
            if basis_state in seen_states:
                # Update amplitude of existing basis state
                idx = seen_states[basis_state]
                old_amp = data[idx][0]
                data[idx] = (old_amp + amp, basis_state)
            else:
                # Add new basis state
                seen_states[basis_state] = len(data)
                data.append((amp, basis_state))

        return self._create_new_instance(data)  # superposition: subtraction

    def __sub__(self, other: Self) -> Self:
        return self + -1 * other

    # scalar product (psi * a)
    def __mul__(self, a: Union[float, complex, int]) -> Self:
        return self._create_new_instance([(a * amp, psi) for amp, psi in self.data])

    # scalar product (a * psi)
    def __rmul__(self, a: Union[float, complex, int]) -> Self:
        return self * a

    # scalar division (psi / a)
    def __truediv__(self, a: Union[float, complex, int]) -> Self:
        return self * (1 / a)

    # negation
    def __neg__(self) -> Self:
        return -1 * self

    # inner product
    def __matmul__(self, other: Self) -> Union[int, float, complex]:
        # result = 0
        # for amp1, psi1 in self:
        #     for amp2, psi2 in other:
        #         result += amp1.conjugate() * amp2 * (psi1 @ psi2)  # type: ignore[operator]
        # return result
        a: dict[object, complex] = {}
        b: dict[object, complex] = {}

        for amp, psi in self:
            a[psi] = a.get(psi, 0j) + amp
        for amp, psi in other:
            b[psi] = b.get(psi, 0j) + amp

        result: complex = 0j
        if len(a) <= len(b):
            for psi, amp in a.items():
                amp2 = b.get(psi)
                if amp2 is not None:
                    result += amp.conjugate() * amp2
        else:
            for psi, amp2 in b.items():
                amp1 = a.get(psi)
                if amp1 is not None:
                    result += amp1.conjugate() * amp2

        return result

    # iterator methods
    def __iter__(self):
        """Iterate over (amplitude, basis_state) tuples."""
        return iter(self.data)

    def __len__(self) -> int:
        """Return the number of components in the state."""
        return len(self.data)

    def __eq__(self, other: object) -> bool:
        """Check equality of two states.

        Two states are equal if they have the same basis states with the same amplitudes.
        Order of components doesn't matter.

        Args:
            other: Object to compare to

        Returns:
            True if equal, False if not
        """
        if not isinstance(other, self.__class__):
            return False

        # Quick length check
        if len(self.data) != len(other.data):
            return False

        # For each component in self, check if it exists in other with same amplitude.
        # The first occurrence of a basis state in other is the one compared.
        other_amplitudes: dict[Any, Any] = {}
        for amp2, basis_state2 in other.data:
            other_amplitudes.setdefault(basis_state2, amp2)

        for amp1, basis_state1 in self.data:
            if basis_state1 not in other_amplitudes:
                return False  # Basis state in self not found in other
            amp2 = other_amplitudes[basis_state1]
            # np.allclose(amp1, amp2, rtol=1e-15, atol=1e-15) for finite scalars
            difference = abs(amp1 - amp2)
            limit = 1e-15 + 1e-15 * abs(amp2)
            if np.isfinite(difference) and np.isfinite(limit):
                if not difference <= limit:
                    return False  # Same basis state but different amplitude
            elif not np.allclose(amp1, amp2, rtol=1e-15, atol=1e-15):
                return False

        return True  # direct access to a component

    def __getitem__(self, i: int) -> Tuple[Union[complex, float, int], BasisState]:
        return self.data[i]

    def __repr__(self) -> str:
        """String representation showing largest amplitude components.

        Returns:
            String representation of state (up to 5 largest components)
        """
        if not self.data:
            return "<Empty State>"

        ordered = self.order_by_amp()
        idx = 0
        string = ""
        amp_max = np.max(np.abs([amp for amp, _ in ordered.data]))

        for amp, state in ordered:
            if np.abs(amp) < amp_max * 1e-3:
                continue
            string += f"{amp:.2f} x {state}"
            idx += 1
            if (idx >= 5) or (idx == len(ordered.data)):
                break
            string += "\n"

        return string if string else "<Empty State>"

    def state_string_custom(self, quantum_numbers: list[str]) -> str:
        """Custom string representation with specified quantum numbers.

        Args:
            quantum_numbers: List of quantum number names to include

        Returns:
            String representation of state (up to 5 largest components)
        """
        if not self.data:
            return "<Empty State>"

        ordered = self.order_by_amp()
        idx = 0
        string = ""
        amp_max = np.max(np.abs([amp for amp, _ in ordered.data]))

        for amp, state in ordered:
            if np.abs(amp) < amp_max * 1e-3:
                continue
            string += f"{amp:.2f} x {state.state_string_custom(quantum_numbers)}"
            idx += 1
            if (idx >= 5) or (idx == len(ordered.data)):
                break
            string += "\n"

        return string if string else "<Empty State>"

    def find_largest_component(self) -> S:
        """Find the basis state with the largest amplitude.

        Returns:
            Basis state with largest amplitude

        Raises:
            ValueError: If state has no components
        """
        if not self.data:
            raise ValueError("Cannot find largest component of empty state")

        # First component of the largest |amplitude|², i.e. what order_by_amp()
        # puts first (its descending sort is stable), without building and
        # sorting a new state on every call.
        return max(self.data, key=lambda x: np.abs(x[0]) ** 2)[1]

    @property
    def largest(self) -> S:
        return self.find_largest_component()

    def normalize(self) -> Self:
        """Normalize the state so that ⟨ψ|ψ⟩ = 1.

        Returns:
            Normalized state

        Raises:
            ValueError: If state has zero norm
        """
        if not self.data:
            raise ValueError("Cannot normalize empty state")

        norm_squared = self @ self
        if norm_squared == 0:
            raise ValueError("Cannot normalize state with zero norm")

        N = np.sqrt(norm_squared)
        data = [(amp / N, basis_state) for amp, basis_state in self.data]
        return self._create_new_instance(data)

    def remove_small_components(self, tol: float = 1e-3) -> Self:
        """Remove components with amplitudes smaller than tolerance.

        Args:
            tol: Amplitude threshold (default: 1e-3)

        Returns:
            New state with small components removed
        """
        purged_data = [
            (amp, basis_state) for amp, basis_state in self.data if abs(amp) > tol
        ]
        return self._create_new_instance(purged_data)

    def order_by_amp(self) -> Self:
        """Order state components in descending order of |amplitude|².

        Returns:
            New state with components ordered by amplitude
        """
        # Sort using Python's built-in sort with key function (more efficient)
        reordered_data = sorted(
            self.data, key=lambda x: np.abs(x[0]) ** 2, reverse=True
        )
        return self._create_new_instance(reordered_data)

    def print_largest_components(self, n: int = 1) -> str:
        """Print the n largest component basis states.

        Args:
            n: Number of components to print (default: 1)

        Returns:
            String containing the quantum numbers of the n largest components

        Raises:
            ValueError: If n is greater than the number of components
        """
        if not self.data:
            return "<Empty State>"

        if n > len(self.data):
            raise ValueError(
                f"Cannot print {n} components; state only has {len(self.data)} components"
            )

        # Order the state by amplitude
        state = self.order_by_amp()

        # Build string with quantum numbers
        string = ""
        for i in range(n):
            basis_state = state.data[i][1]
            amp = state.data[i][0]
            string += f"Component {i + 1} (|amp|²={np.abs(amp) ** 2:.4f}): "
            string += basis_state.print_quantum_numbers()
            if i < n - 1:
                string += "\n"

        return string

    def state_vector(
        self,
        QN: Sequence[S],
    ) -> npt.NDArray[np.complex128]:
        """Generate state vector representation in the given basis.

        Args:
            QN: Sequence of basis states defining the basis

        Returns:
            Complex array representing the state vector in the given basis
        """
        amp_map: dict[object, complex] = {}
        for amp, basis_state in self.data:
            amp_map[basis_state] = amp_map.get(basis_state, 0j) + amp
        result = np.zeros(len(QN), dtype=complex)
        for i, state in enumerate(QN):
            if isinstance(state, BasisState):
                val = amp_map.get(state)
                if val is not None:
                    result[i] = val
            else:
                result[i] = 1 * state @ self
        return result

    def density_matrix(
        self,
        QN: Sequence[S],
    ) -> npt.NDArray[np.complex128]:
        """Generate density matrix representation from state.

        Creates the density matrix ρ = |ψ⟩⟨ψ| in the given basis.

        Args:
            QN: Sequence of basis states defining the basis

        Returns:
            Complex 2D array representing the density matrix
        """
        # Get state vector
        state_vec = self.state_vector(QN)

        # Generate density matrix from state vector
        density_matrix = np.tensordot(state_vec.conj(), state_vec, axes=0)

        return density_matrix.astype(np.complex128)

    def transform_to_omega_basis(self) -> Self:
        """Transform all basis states to the Omega basis.

        Returns:
            New state with all components transformed to Omega basis
        """
        return self._transform_components(_omega_basis_components)

    def transform_to_parity_basis(self) -> Self:
        """Transform all basis states to the parity basis.

        Returns:
            New state with all components transformed to parity basis
        """
        return self._transform_components(_parity_basis_components)

    def _transform_components(self, components: Callable[[Any], tuple]) -> Self:
        """Expand every basis state through ``components`` and sum the result.

        Equivalent to ``state += amp * basis_state.transform(...)`` over the
        components, which rebuilds the whole state at every step. The same
        products and sums are formed in the same order here, in one ordered
        mapping: an amplitude that sums to exactly zero is dropped at the step
        where that happens, so a basis state reappearing later is appended at
        the end, exactly as the repeated additions do.
        """
        amplitudes: dict[Any, Any] = {}
        for amp, basis_state in self.data:
            touched = []
            for coefficient, new_state in components(basis_state):
                value = amp * coefficient
                if value == 0:
                    continue
                if new_state in amplitudes:
                    amplitudes[new_state] = amplitudes[new_state] + value
                else:
                    amplitudes[new_state] = value
                touched.append(new_state)
            for new_state in touched:
                if amplitudes.get(new_state, 1) == 0:
                    del amplitudes[new_state]
        return self._create_new_instance(
            [(value, new_state) for new_state, value in amplitudes.items()]
        )


@lru_cache(maxsize=100_000)
def _omega_basis_components(basis_state: BasisState) -> tuple:
    """(amplitude, basis state) pairs of a basis state in the Omega basis."""
    return tuple(basis_state.transform_to_omega_basis().data)


@lru_cache(maxsize=100_000)
def _parity_basis_components(basis_state: BasisState) -> tuple:
    """(amplitude, basis state) pairs of a basis state in the parity basis."""
    return tuple(basis_state.transform_to_parity_basis().data)


class CoupledState(State):
    def __init__(
        self,
        data: Optional[
            Sequence[Tuple[Union[int, float, complex], CoupledBasisState]]
        ] = None,
        remove_zero_amp_cpts: bool = True,
    ):
        super().__init__(
            data=data if data is not None else [],
            remove_zero_amp_cpts=remove_zero_amp_cpts,
        )

    def _create_new_instance(
        self,
        data: Sequence[Tuple[Union[int, float, complex], CoupledBasisState]],
        remove_zero_amp_cpts: bool = True,
    ):
        return CoupledState(data, remove_zero_amp_cpts)

    def find_largest_component(self) -> CoupledBasisState:
        return super().find_largest_component()

    @property
    def largest(self) -> CoupledBasisState:
        return super().largest

    # Function that returns state vector in given basis
    def state_vector(
        self,
        QN: Union[
            Sequence[CoupledBasisState],
            Sequence[CoupledState],
        ],
    ) -> npt.NDArray[np.complex128]:
        return super().state_vector(QN)

    # Method that generates a density matrix from state
    def density_matrix(
        self, QN: Union[Sequence[CoupledBasisState], Sequence[CoupledState]]
    ) -> npt.NDArray[np.complex128]:
        return super().density_matrix(QN)

    # Method for converting the state into the uncoupled basis
    def transform_to_uncoupled(self) -> UncoupledState:
        # Loop over the basis states, check if they are already in uncoupled
        # basis and if not convert to uncoupled basis, output state in new basis
        state_in_uncoupled_basis = UncoupledState()

        for amp, basis_state in self.data:
            if isinstance(basis_state, UncoupledBasisState):
                state_in_uncoupled_basis += UncoupledState([(amp, basis_state)])
            elif isinstance(basis_state, CoupledBasisState):
                state_in_uncoupled_basis += amp * basis_state.transform_to_uncoupled()

        return state_in_uncoupled_basis


class UncoupledState(State):
    def __init__(
        self,
        data: Optional[
            Sequence[Tuple[Union[int, float, complex], UncoupledBasisState]]
        ] = None,
        remove_zero_amp_cpts: bool = True,
    ):
        super().__init__(
            data=data if data is not None else [],
            remove_zero_amp_cpts=remove_zero_amp_cpts,
        )

    def _create_new_instance(
        self,
        data: Sequence[Tuple[int | float | complex, UncoupledBasisState]],
        remove_zero_amp_cpts: bool = True,
    ) -> UncoupledState:
        return UncoupledState(data, remove_zero_amp_cpts)

    def find_largest_component(self) -> UncoupledBasisState:
        return super().find_largest_component()

    @property
    def largest(self) -> UncoupledBasisState:
        return super().largest

    # Function that returns state vector in given basis
    def state_vector(
        self,
        QN: Union[
            Sequence[UncoupledBasisState],
            Sequence[UncoupledState],
        ],
    ) -> npt.NDArray[np.complex128]:
        return super().state_vector(QN)

    # Method that generates a density matrix from state
    def density_matrix(
        self, QN: Union[Sequence[UncoupledBasisState], Sequence[UncoupledState]]
    ) -> npt.NDArray[np.complex128]:
        return super().density_matrix(QN)

    # Method for converting the state into the coupled basis
    def transform_to_coupled(self) -> CoupledState:
        # Loop over the basis states, check if they are already in uncoupled
        # basis and if not convert to coupled basis, output state in new basis
        state_in_coupled_basis = CoupledState()

        for amp, basis_state in self.data:
            if isinstance(basis_state, CoupledBasisState):
                state_in_coupled_basis += CoupledState([(amp, basis_state)])
            elif isinstance(basis_state, UncoupledBasisState):
                state_in_coupled_basis += amp * basis_state.transform_to_coupled()

        return state_in_coupled_basis


def BasisStates_from_State(
    states: Union[Sequence[State], npt.NDArray[Any]],
) -> npt.NDArray[Any]:
    unique = []
    for state in states:
        for amp, basisstate in state:
            if basisstate not in unique:
                unique.append(basisstate)
    return np.array(unique)


@overload
def basisstate_to_state_list(
    states: Sequence[CoupledBasisState],
) -> List[CoupledState]: ...


@overload
def basisstate_to_state_list(
    states: Sequence[UncoupledBasisState],
) -> List[UncoupledState]: ...


def basisstate_to_state_list(states):
    return [1 * bs for bs in states]
