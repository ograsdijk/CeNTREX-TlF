"""Builds share field-independent work; that must not leak between calls."""

import numpy as np
import pytest
import sympy as smp

from centrex_tlf import couplings, hamiltonian, lindblad, states, transitions
from centrex_tlf.constants import BConstants, XConstants
from centrex_tlf.couplings.polarization import Polarization

X = Polarization(np.array([1, 0, 0], dtype=complex), name="X")
Z = Polarization(np.array([0, 0, 1], dtype=complex), name="Z")
TRANSITION = transitions.P2_F1_3o2_F1


def build(polarizations=(X,), E=200.0, **kwargs):
    selectors = couplings.generate_transition_selectors(
        transitions=[TRANSITION], polarizations=[list(polarizations)]
    )
    system = lindblad.generate_OBE_system_transitions(
        [TRANSITION],
        selectors,
        qn_compact=True,
        E=np.array([0.0, 0.0, E]),
        B=np.array([0.0, 0.0, 1e-3]),
        **kwargs,
    )
    return system, selectors


def assert_same(a, b):
    assert smp.srepr(a.H_symbolic) == smp.srepr(b.H_symbolic)
    np.testing.assert_array_equal(a.H_int, b.H_int)
    np.testing.assert_array_equal(a.C_array, b.C_array)
    assert a.QN == b.QN


def test_build_does_not_depend_on_earlier_fields():
    first, _ = build(E=200.0)
    build(E=35.0)
    again, _ = build(E=200.0)
    assert_same(first, again)


def test_returned_hamiltonian_can_be_modified():
    kwargs = dict(
        transitions=[TRANSITION], E=np.array([0.0, 0.0, 200.0]), B=np.array([0.0, 0.0, 1e-3])
    )
    first = hamiltonian.generate_reduced_hamiltonian_transitions(**kwargs)
    expected = first.H_int.copy()
    for part in (first.X_hamiltonian, first.B_hamiltonian):
        for name, value in vars(part.hamiltonian).items():
            if isinstance(value, np.ndarray):
                getattr(part.hamiltonian, name)[...] = 0
        part.QN_construct.clear()
    first.X_hamiltonian.transform[...] = 0
    second = hamiltonian.generate_reduced_hamiltonian_transitions(**kwargs)
    np.testing.assert_array_equal(second.H_int, expected)


@pytest.mark.parametrize(
    "name,constants,field", [("X_constants", XConstants, "D_TlF"), ("B_constants", BConstants, "μ_E")]
)
def test_modified_constants_are_not_served_from_the_cache(name, constants, field):
    changed = constants()
    default, _ = build(**{name: changed})
    setattr(changed, field, 1.1 * getattr(changed, field))
    modified, _ = build(**{name: changed})
    assert not np.allclose(np.diag(default.H_int), np.diag(modified.H_int), rtol=1e-12, atol=0)
    restored, _ = build(**{name: constants()})
    assert_same(default, restored)


def test_equal_basis_states_have_equal_hashes():
    kwargs = dict(J=1, I1=1 / 2, I2=1 / 2, P=-1, electronic_state=states.ElectronicState.X)
    a = states.CoupledBasisState(F=1, mF=0, F1=1 / 2, Omega=0, **kwargs)
    b = states.CoupledBasisState(F=1.0, mF=np.int64(0), F1=np.float64(0.5), Omega=0.0, **kwargs)
    assert a == b
    assert hash(a) == hash(b)


def test_polarization_scan_needs_one_build():
    """Runtime X and Z amplitudes give the same photons as a build per angle."""
    detunings = 2 * np.pi * 1e6 * np.array([-5.0, 0.0, 5.0])
    field = 2 * np.pi * 1e6

    def photons(polarizations, amplitudes):
        system, selectors = build(polarizations)
        params = lindblad.LindbladParameters()
        rabi, detuning = params.real("rabi", 0.0), params.real("detuning", 0.0)
        weights = [params.real(f"a{i}", 0.0) for i in range(len(polarizations))]
        params.bind(selectors[0].Ω, rabi, finalize=False)
        params.bind(selectors[0].δ, detuning, finalize=False)
        for symbol, weight in zip(system.polarization_symbols[0], weights, strict=True):
            params.bind(symbol, weight, finalize=False)
        params._finalize()
        prepared = lindblad.prepare_lindblad_problem(system, params)
        excited = [
            i
            for i, s in enumerate(system.QN)
            if s.largest.electronic_state == states.ElectronicState.B
        ]
        n = len(system.QN)
        rho0 = np.zeros((n, n), dtype=complex)
        rho0[2, 2] = 1.0
        # Fixed optical field: the Rabi rate follows this build's main coupling.
        fixed = field * abs(system.couplings[0].main_coupling)
        return np.array(
            [
                lindblad.grid_scan(
                    prepared,
                    rho0,
                    (0.0, 5e-6),
                    scan={
                        "detuning": detunings,
                        "rabi": [fixed],
                        **{f"a{i}": [a] for i, a in enumerate(row)},
                    },
                    solver="dense_eig",
                    output="photon_integral",
                    integral_weights=[(i, 1e7) for i in excited],
                    parallel=False,
                ).values.ravel()
                for row in amplitudes
            ]
        )

    angles = np.deg2rad([0.0, 20.0, 65.0])
    once = photons([X, Z], [(np.cos(a), np.sin(a)) for a in angles])
    rebuilt = np.concatenate(
        [
            photons(
                [Polarization(np.array([np.cos(a), 0, np.sin(a)], dtype=complex), name="R")],
                [(1.0,)],
            )
            for a in angles
        ]
    )
    assert np.ptp(once[:, 1]) > 1e-3 * once.max()
    np.testing.assert_allclose(once, rebuilt, rtol=1e-9)
