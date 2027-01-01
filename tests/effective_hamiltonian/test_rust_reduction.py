"""The Rust solver evolves only the density-matrix elements a solve can reach.

Checked on a small system against ``scipy.linalg.expm`` of the full Liouvillian:
0 and 1 are coupled to the decaying level 2, levels 3 and 4 only matter when they
start out populated, and level 3 is fed by decay.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.linalg import expm

from centrex_tlf.effective_hamiltonian import rust_plan
from centrex_tlf.effective_hamiltonian._superoperators import (
    _dissipator_superoperator,
    _hamiltonian_superoperator,
)
from centrex_tlf.lindblad.ir import lower_parameter_graph
from centrex_tlf.lindblad.parameters import LindbladParameters

rust = pytest.importorskip("centrex_tlf.centrex_tlf_rust")

N = 5
T_END = 3.0
RABI, DETUNING, FIELD = 1.3, 0.4, 0.35
FIELDS = np.array([0.0, 0.5, 1.0])
SOLVERS = ["dopri5", "tsit5", "dop853"]


def _operators(field: float):
    h_internal = np.diag([0.0, 0.7 + field, 0.0, -0.2, 0.3]).astype(complex)
    h_internal[0, 1] = 0.15j * field
    h_internal[3, 4] = 0.1
    h_internal += np.triu(h_internal, 1).conj().T
    h_opt = np.zeros((N, N), complex)
    h_opt[0, 2], h_opt[1, 2] = 0.8 - 0.1j, 0.3j + 0.2 * field
    h_opt += h_opt.conj().T
    h_det = np.zeros((N, N), complex)
    h_det[2, 2] = -1.0
    jumps = np.zeros((3, N, N), complex)
    jumps[0, 0, 2], jumps[1, 1, 2], jumps[2, 3, 2] = 0.6, 0.3 + 0.1 * field, 0.5j
    return h_internal, h_opt, h_det, jumps


def _superoperators(field: float):
    h_internal, h_opt, h_det, jumps = _operators(field)
    return (
        _hamiltonian_superoperator(h_internal) + _dissipator_superoperator(jumps),
        _hamiltonian_superoperator(h_opt),
        _hamiltonian_superoperator(h_det),
    )


def _plan(interpolation: str = "linear"):
    params = LindbladParameters()
    for name, value in {"Ez": FIELD, "Ω0": RABI, "δ0": DETUNING}.items():
        params.real(name, value)
    params._finalize()
    graph = lower_parameter_graph(params)
    slots = graph["slot_names"]
    combined, optical, detuning = (
        rust_plan._sparse_operator(
            [rust_plan._split_real_entries(matrix) for matrix in matrices],
            FIELDS,
            2 * N * N,
            interpolation,
        )
        for matrices in zip(*(_superoperators(field) for field in FIELDS))
    )
    return rust.prepare_effective_lindblad_plan_py(
        {
            "n_states": N,
            "real_dim": 2 * N * N,
            "n_grid": len(FIELDS),
            "field_grid": FIELDS,
            "sparse_combined": combined,
            "sparse_opt": optical,
            "sparse_det": detuning,
            "excited_indices": np.array([2], dtype=np.int64),
            "ground_indices": np.array([0, 1], dtype=np.int64),
            "sink_indices": np.array([3, 4], dtype=np.int64),
            "field_coordinate_slot": slots.index("Ez"),
            "rabi_rate_slot": slots.index("Ω0"),
            "detuning_slot": slots.index("δ0"),
            "is_time_dependent": False,
            "operator_interpolation": interpolation,
            "parameter_graph": graph,
        }
    )


def _liouvillian() -> np.ndarray:
    weight = (FIELD - FIELDS[0]) / (FIELDS[1] - FIELDS[0])
    combined, optical, detuning = (
        (1 - weight) * low + weight * high
        for low, high in zip(_superoperators(FIELDS[0]), _superoperators(FIELDS[1]))
    )
    return combined + 0.5 * RABI * optical + DETUNING * detuning


def _initial_states() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(3)
    mixed = rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))
    mixed = mixed @ mixed.conj().T
    psi = np.array([1.0, 0.5j, 0.0, 0.0, 0.4 - 0.2j])
    return {
        "one_level": np.diag([1.0, 0, 0, 0, 0]).astype(complex),
        "spectators": np.diag([0, 0, 0, 0.3, 0.7]).astype(complex),
        "coherent": np.outer(psi, psi.conj()),
        "every_element": mixed / np.trace(mixed),
        "not_hermitian": rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N)),
    }


OPTIONS = dict(reltol=1e-11, abstol=1e-13, dt=1e-3)


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("name", list(_initial_states()))
def test_density_matches_the_matrix_exponential(name: str, solver: str) -> None:
    rho0 = _initial_states()[name]
    result = rust_plan.solve_effective_lindblad(
        _plan(), rho0, (0.0, T_END), saveat=np.array([T_END]), solver=solver, **OPTIONS
    )
    exact = (expm(_liouvillian() * T_END) @ rho0.reshape(-1)).reshape(N, N)
    np.testing.assert_allclose(result.rho[-1], exact, atol=1e-9)


@pytest.mark.parametrize("name", ["one_level", "coherent", "not_hermitian"])
def test_outputs_agree_with_the_full_density(name: str) -> None:
    rho0 = _initial_states()[name]
    plan = _plan()
    times = np.linspace(0.0, T_END, 7)
    solve = lambda **kwargs: rust_plan.solve_effective_lindblad(  # noqa: E731
        plan, rho0, (0.0, T_END), saveat=times, **OPTIONS, **kwargs
    )
    full = solve().rho
    # Elements below the diagonal are stored as the conjugate of the one above.
    indices = [(0, 0), (0, 2), (2, 0), (4, 1), (3, 4), (3, 3)]
    selected = solve(output="selected", output_indices=indices).rho
    expected = np.stack([full[:, i, j] for i, j in indices], axis=1)
    diagonal = [i for i, (row, col) in enumerate(indices) if row == col]
    expected[:, diagonal] = expected[:, diagonal].real
    np.testing.assert_allclose(selected, expected, atol=1e-14)
    np.testing.assert_allclose(
        solve(output="populations").rho, np.diagonal(full, axis1=1, axis2=2).real, atol=1e-14
    )


def test_photon_integral_matches_the_exact_integral() -> None:
    rho0 = _initial_states()["coherent"]
    liouvillian = _liouvillian()
    augmented = np.zeros((N * N + 1, N * N + 1), complex)
    augmented[:-1, :-1] = liouvillian
    augmented[-1, 2 * (N + 1)] = 1.7
    exact = (expm(augmented * T_END) @ np.append(rho0.reshape(-1), 0.0))[-1].real
    result = rust_plan.solve_effective_lindblad(
        _plan(),
        rho0,
        (0.0, T_END),
        output="photon_integral",
        integral_weights=[(2, 1.7), (4, 0.0)],
        **OPTIONS,
    )
    assert result.rho[0] == pytest.approx(exact, rel=1e-9)


def test_rounding_noise_is_not_stored() -> None:
    matrix = np.zeros((4, 4), complex)
    matrix[0, 1] = 1e8 - 2e-7j
    matrix[2, 3] = 1e-3j
    indices, values = rust_plan._split_real_entries(matrix)
    dense = np.zeros(64)
    dense[indices] = values
    clean = matrix.copy()
    clean[0, 1] = 1e8
    np.testing.assert_array_equal(
        dense.reshape(8, 8), rust_plan._complex_superop_to_split_real(clean)
    )


def test_pchip_coefficients_match_scipy() -> None:
    from scipy.interpolate import PchipInterpolator

    grid = np.array([0.0, 1.0, 2.5, 3.0, 5.0])
    values = np.array([[0.0, 1.0], [1.0, 1.0], [4.0, -1.0], [4.5, 0.0], [5.0, 2.0]])
    coefficients = rust_plan._interpolation_coefficients(grid, values, "pchip")
    scipy_coefficients = PchipInterpolator(grid, values).c[::-1].transpose(1, 2, 0)
    # The package uses one-sided slopes at the two ends of the grid.
    np.testing.assert_allclose(coefficients[1:-1], scipy_coefficients[1:-1], atol=1e-12)
    dx = np.diff(grid)[:, None, None] ** np.arange(4)
    np.testing.assert_allclose((coefficients * dx).sum(axis=2), values[1:], atol=1e-12)
