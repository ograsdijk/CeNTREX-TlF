"""Opt-in trajectory grouping for a shared Lindblad drive."""

import numpy as np
import pytest
import sympy as sp

from centrex_tlf.lindblad import (
    initial_condition_scan,
    prepare_lindblad_problem,
    solve_lindblad_batch,
)
from centrex_tlf.lindblad.utils_setup import OBESystem

pytest.importorskip("centrex_tlf.centrex_tlf_rust")


def _prepare(kernel="auto"):
    omega, delta = sp.symbols("drive detuning", real=True)
    zero = np.zeros((2, 2), complex)
    system = OBESystem(
        ground=[],
        excited=[],
        QN=[],
        H_int=zero,
        V_ref_int=zero,
        couplings=[],
        H_symbolic=sp.Matrix([[0, 1j * omega], [-1j * omega, -delta]]),
        C_array=np.array([[[0, 0.5], [0, 0]]], complex),
        system=None,
        coupling_symbols=[omega, delta],
        polarization_symbols=[],
    )
    return prepare_lindblad_problem(
        system, {"drive": 0.7, "detuning": 1.2}, backend="rust", cpu_kernel=kernel
    )


@pytest.fixture(scope="module")
def plan():
    prepared = _prepare()
    if prepared.resolved_cpu_kernel != "avx2_fma":
        pytest.skip("AVX2/FMA unavailable")
    return prepared


@pytest.fixture(scope="module")
def states():
    rng = np.random.default_rng(5)
    v = rng.normal(size=(11, 2)) + 1j * rng.normal(size=(11, 2))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    return v[:, :, None] * v[:, None, :].conj()


@pytest.mark.parametrize("lanes", [2, 4, 8])
@pytest.mark.parametrize("solver", ["dopri5", "tsit5"])
@pytest.mark.parametrize(
    "output",
    [
        "populations",
        "full",
        "selected",
        "photon_rate",
        "photon_integral",
        "full_and_integral",
    ],
)
def test_grouped_projections_and_partial_group(plan, states, lanes, solver, output):
    opts = dict(
        solver=solver,
        output=output,
        output_when="saveat",
        saveat=np.linspace(0, 2, 13),
        dt=0.01,
        abstol=1e-11,
        reltol=1e-9,
        collect_stats=True,
        threads=2,
    )
    if output == "selected":
        opts["output_indices"] = [(0, 1), (1, 0), (1, 1)]
    if output in {"photon_rate", "photon_integral", "full_and_integral"}:
        opts["integral_weights"] = [(1, 0.25)]
    ref = solve_lindblad_batch(plan, states, (0, 2), **opts)
    result = initial_condition_scan(
        plan, plan.layout.pack_batch(states), (0, 2), simd_lanes=lanes, **opts
    )
    np.testing.assert_array_equal(result.t, ref.t)
    np.testing.assert_allclose(result.values, ref.values, atol=3e-9, rtol=1e-8)
    assert result.metadata["simd_groups"] == (len(states) + lanes - 1) // lanes
    assert result.solver_stats["rhs_calls"] < ref.solver_stats["rhs_calls"]


@pytest.mark.parametrize("method", ["solver", "sampled"])
def test_grouped_final_integral_broadcast(plan, states, method):
    options = dict(
        parallel=False,
        output="weighted_integral",
        integral_weights=[(1, 0.25)],
        integral_method=method,
        dt=0.01,
    )
    if method == "sampled":
        options["integral_saveat"] = np.linspace(0, 2, 21)
    batch = np.broadcast_to(plan.layout.pack(states[0]), (3, 4))
    ref = solve_lindblad_batch(plan, batch, (0, 2), **options)
    grouped = solve_lindblad_batch(plan, batch, (0, 2), simd_lanes=4, **options)
    np.testing.assert_allclose(grouped.values, ref.values, atol=1e-10)
    assert np.all(grouped.values > 0)


def test_independent_default_and_kernel_guard(states):
    plan = _prepare("original")
    ref = solve_lindblad_batch(plan, states, (0, 1))
    one = solve_lindblad_batch(plan, states, (0, 1), simd_lanes=1)
    np.testing.assert_array_equal(ref.values, one.values)
    with pytest.raises(ValueError, match="AVX2"):
        solve_lindblad_batch(plan, states, (0, 1), simd_lanes=2)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"simd_lanes": 0},
        {"simd_lanes": 3},
        {"simd_lanes": True},
        {"simd_lanes": 2.0},
        {"solver": "dense_eig"},
        {"solver": "fixed_rk4"},
        {"evolution_device": "cuda"},
        {"execution_mode": "expanded_sparse"},
        {"parameter_batch": np.ones((11, 1))},
        {"stop_event": object()},
    ],
)
def test_invalid_combinations(states, kwargs):
    with pytest.raises(ValueError, match="simd_lanes"):
        solve_lindblad_batch(_prepare(), states, (0, 1), **{"simd_lanes": 4, **kwargs})
