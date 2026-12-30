import numpy as np
import pytest
import sympy as sp

from centrex_tlf import states
from centrex_tlf.couplings.coupling_matrix import CouplingField, CouplingFields
from centrex_tlf.lindblad import generate_hamiltonian as gh


@pytest.fixture
def levels():
    gh._rwa_diagonal.cache_clear()
    yield [
        1 * state
        for j in (0, 1, 2)
        for state in list(states.generate_coupled_states_X(states.QuantumSelector(J=j)))[:2]
    ]
    gh._rwa_diagonal.cache_clear()


def drive(qn, i, j, *amplitudes):
    fields = []
    for amplitude in amplitudes:
        field = np.zeros((len(qn), len(qn)), complex)
        field[i, j] = amplitude
        field[j, i] = np.conj(amplitude)
        fields.append(CouplingField(np.array([1, 0, 0], complex), field))
    return CouplingFields(qn[i], qn[j], 1.0, [qn[i]], [qn[j]], fields)


def check(qn, drives, *, scale=1, detuning="d", rabi="r", pols=None):
    h = np.diag(np.arange(len(qn), dtype=complex) ** 2 * scale)
    amps = sp.symbols(f"{rabi}:{len(drives)}")
    detunings = sp.symbols(f"{detuning}:{len(drives)}", real=True)
    pols = pols or [None] * len(drives)
    lab = gh.generate_symbolic_hamiltonian(h, drives, amps, pols)
    expected = gh.symbolic_hamiltonian_to_rotating_frame(lab, qn, h, drives, detunings)
    result = gh.generate_rwa_symbolic_hamiltonian(qn, h, drives, amps, detunings, pols)
    assert result == expected
    return result


def test_reuse_with_new_energies_fields_and_edges(levels):
    first = drive(levels, 0, 2, 1j, 0.4)
    second = drive(levels, 2, 4, 2)
    original = check(levels, [first, second], pols=[sp.symbols("x z"), None])
    original[0, 0] = 999
    first.fields[0].field[1, 3] = 2j
    first.fields[0].field[3, 1] = -2j
    first.main_coupling = 0.5j
    rebuilt = check(levels, [first, second], scale=3, rabi="new", pols=[sp.symbols("p q"), None])
    assert rebuilt[0, 0] != 999 and rebuilt[1, 3] != 0
    assert gh._rwa_diagonal.cache_info().hits == 1


def test_detuning_reference_and_frequency_changes_miss(levels):
    field = drive(levels, 2, 0, 2)
    check(levels, [field])
    check(levels, [field], detuning="other")
    field.ground_main = levels[3]
    check(levels, [field])
    field.fields[0].field.fill(0)
    check(levels, [field])
    assert gh._rwa_diagonal.cache_info().misses == 4


def test_general_transform_for_cancellation_and_residual_phase(levels):
    check(levels, [drive(levels, 0, 2, 1, -1)])
    result = check(levels, [drive(levels, 0, 1, 1)])
    assert sp.Symbol("t", real=True) in result.free_symbols
    assert gh._rwa_diagonal.cache_info().currsize == 0


def test_overlapping_tones_and_invalid_internal_matrix(levels):
    field = drive(levels, 0, 2, 1)
    with pytest.raises(ValueError, match="Too many/few couplings"):
        gh.generate_rwa_symbolic_hamiltonian(
            levels, np.eye(6), [field, field], sp.symbols("a b"), sp.symbols("d e"), []
        )
    with pytest.raises(ValueError, match="off-diagonal"):
        gh.generate_rwa_symbolic_hamiltonian(levels, np.ones((6, 6)), [], [], [], [])
    assert gh._rwa_diagonal.cache_info().currsize == 0
