"""Opt-in trajectory grouping for a shared Lindblad drive."""

import numpy as np
import pytest
import sympy as sp

from centrex_tlf.lindblad import (
    LindbladParameters,
    grid_scan,
    initial_condition_scan,
    prepare_lindblad_problem,
    sine,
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
@pytest.mark.parametrize("solver", ["dopri5", "tsit5", "dop853"])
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
        {"stop_event": object()},
    ],
)
def test_invalid_combinations(states, kwargs):
    with pytest.raises(ValueError, match="simd_lanes"):
        solve_lindblad_batch(_prepare(), states, (0, 1), **{"simd_lanes": 4, **kwargs})


def _three_level(modulated):
    """Drive and detuning reach H through compounds; the third level stays uncoupled."""
    omega, delta = sp.symbols("omega delta", real=True)
    zero = np.zeros((3, 3), complex)
    decay = np.zeros((2, 3, 3), complex)
    decay[0, 0, 1], decay[1, 2, 1] = 0.5, 0.3
    system = OBESystem(
        ground=[],
        excited=[],
        QN=[],
        H_int=zero,
        V_ref_int=zero,
        couplings=[],
        H_symbolic=sp.Matrix([[0, 1j * omega, 0], [-1j * omega, -delta, 0], [0, 0, 0.4]]),
        C_array=decay,
        system=None,
        coupling_symbols=[omega, delta],
        polarization_symbols=[],
    )
    params = LindbladParameters()
    t = params.time()
    rabi, detuning = params.real("rabi", 0.7), params.real("detuning", 0.0)
    depth = params.real("depth", 0.0)
    params.bind(omega, rabi * (1 + 0.3 * sine(t, angular_frequency=2.0)))
    chirp = 1 + 0.5 * sine(t, angular_frequency=3.0) if modulated else 1.0
    params.bind(delta, detuning * chirp + depth)
    prepared = prepare_lindblad_problem(system, params, backend="rust")
    if prepared.resolved_cpu_kernel != "avx2_fma":
        pytest.skip("AVX2/FMA unavailable")
    return prepared


GROUP_OPTIONS = dict(
    output="full",
    output_when="saveat",
    saveat=np.linspace(0, 3, 7),
    dt=0.01,
    abstol=1e-11,
    reltol=1e-9,
    collect_stats=True,
    threads=2,
)


@pytest.mark.parametrize("modulated", [False, True])
@pytest.mark.parametrize("reduction", ["auto", "on"])
@pytest.mark.parametrize("lanes", [2, 4, 8])
@pytest.mark.parametrize("solver", ["dopri5", "tsit5", "dop853"])
def test_grouped_detunings_match_independent(modulated, reduction, lanes, solver):
    plan = _three_level(modulated)
    # Shuffled rows, two drive strengths, uneven detuning counts, varied initial states.
    points = [
        (r, d, s) for r, n in ((0.7, 9), (0.2, 6)) for d in np.linspace(-4, 5, n) for s in (0, 0.3)
    ]
    points = np.random.default_rng(3).permutation(np.array(points, complex))
    v = np.random.default_rng(4).normal(size=(len(points), 2, 2)).view(complex)[..., 0]
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    rho = np.zeros((len(points), 3, 3), complex)
    rho[:, :2, :2] = v[:, :, None] * v[:, None, :].conj()
    options = dict(
        GROUP_OPTIONS,
        solver=solver,
        parameter_slots=["rabi", "detuning", "depth"],
        parameter_batch=points,
    )
    ref = solve_lindblad_batch(plan, rho, (0, 3), **options)
    got = solve_lindblad_batch(
        plan, rho, (0, 3), simd_lanes=lanes, density_reduction=reduction, **options
    )
    np.testing.assert_allclose(got.values, ref.values, atol=3e-9, rtol=0)
    assert got.metadata["simd_groups"] == -(-18 // lanes) + -(-12 // lanes)
    assert got.solver_stats["rhs_calls"] < ref.solver_stats["rhs_calls"]


@pytest.mark.parametrize("order", [("rabi", "detuning"), ("detuning", "rabi")])
def test_grouped_grid_scan(order):
    plan = _three_level(False)
    scan = {"rabi": [0.2, 0.7], "detuning": np.linspace(-3, 3, 5)}
    scan = {k: scan[k] for k in order}
    options = {**GROUP_OPTIONS, "output": "photon_integral", "integral_weights": [(1, 0.34)]}
    rho = np.diag([1.0, 0, 0]).astype(complex)
    ref = grid_scan(plan, rho, (0, 3), scan=scan, **options)
    got = grid_scan(plan, rho, (0, 3), scan=scan, simd_lanes=4, **options)
    np.testing.assert_allclose(got.values, ref.values, atol=3e-9, rtol=0)
    assert got.metadata["grid_shape"] == ref.metadata["grid_shape"]
    assert list(got.metadata["grid_axes"]) == list(order)
    assert got.metadata["simd_groups"] == 4


def test_grouping_rejects_scans_with_only_drive_changes():
    plan = _three_level(False)
    rho = np.diag([1.0, 0, 0]).astype(complex)
    with pytest.raises(ValueError, match="no trajectories to group"):
        grid_scan(plan, rho, (0, 1), scan={"rabi": [0.1, 0.2, 0.3]}, simd_lanes=2)


def test_constant_energy_shift_groups_like_shared_drive(plan, states):
    """Identical parameter rows reproduce the shared-drive grouping exactly."""
    batch = np.tile(np.array([[0.7, 1.2]], complex), (len(states), 1))
    options = dict(output="full", simd_lanes=4, dt=0.01)
    shared = solve_lindblad_batch(plan, states, (0, 1), **options)
    rows = solve_lindblad_batch(
        plan,
        states,
        (0, 1),
        parameter_slots=["drive", "detuning"],
        parameter_batch=batch,
        **options,
    )
    np.testing.assert_array_equal(rows.values, shared.values)


@pytest.fixture(scope="module")
def reducible():
    """Two driven pairs without cross terms, so half of the density can be omitted."""
    omega, delta = sp.symbols("rabi detuning", real=True)
    h = sp.zeros(4, 4)
    h[0, 1] = h[1, 0] = h[2, 3] = h[3, 2] = omega
    h[1, 1], h[2, 2] = -delta, sp.Float(0.4)
    zero = np.zeros((4, 4), complex)
    decay = np.zeros((2, 4, 4), complex)
    decay[0, 0, 1], decay[1, 2, 3] = 0.5, 0.3
    system = OBESystem(
        ground=[],
        excited=[],
        QN=[],
        H_int=zero,
        V_ref_int=zero,
        couplings=[],
        H_symbolic=h,
        C_array=decay,
        system=None,
        coupling_symbols=[omega, delta],
        polarization_symbols=[],
    )
    prepared = prepare_lindblad_problem(system, {"rabi": 0.7, "detuning": 0.0}, backend="rust")
    if prepared.resolved_cpu_kernel != "avx2_fma":
        pytest.skip("AVX2/FMA unavailable")
    return prepared


GROUND = np.diag([0.5, 0, 0.5, 0]).astype(complex)


def _auto(plan, rows=16, rho=None, rabi=None, **kwargs):
    points = np.stack(
        [np.full(rows, 0.7) if rabi is None else rabi, np.linspace(-3, 3, rows)], axis=1
    )
    options = dict(output="full", dt=0.01, abstol=1e-11, reltol=1e-9, threads=4, collect_stats=True)
    options.update(parameter_slots=["rabi", "detuning"], parameter_batch=points.astype(complex))
    options.update(kwargs)
    rho = np.repeat((GROUND if rho is None else rho)[None], rows, axis=0)
    independent = solve_lindblad_batch(plan, rho, (0, 3), **options)
    auto = solve_lindblad_batch(plan, rho, (0, 3), simd_lanes="auto", **options)
    return auto, independent


@pytest.mark.parametrize("reduction", ["auto", "on"])
@pytest.mark.parametrize(
    "rows,options", [(16, {}), (4, {"threads": 1}), (4, {"parallel": False, "threads": None})]
)
def test_auto_groups_when_every_worker_has_a_full_group(reducible, reduction, rows, options):
    auto, independent = _auto(reducible, rows, density_reduction=reduction, **options)
    assert auto.metadata["simd_lanes"] == 4
    assert auto.metadata["simd_groups"] == rows // 4
    assert auto.solver_stats["reduced_trajectories"] == rows
    np.testing.assert_allclose(auto.values, independent.values, atol=3e-9, rtol=0)


@pytest.mark.parametrize(
    "options",
    [
        {"rows": 12},  # fewer than four rows per worker
        {"rabi": np.linspace(0.1, 1, 16)},  # nothing shares a drive
        {"rabi": np.repeat(np.linspace(0.1, 1, 8), 2)},  # half-empty groups
        {"density_reduction": "off"},
        {"rho": np.full((4, 4), 0.25, complex)},  # coherence between the blocks
        {"solver": "fixed_rk4"},
        {"execution_mode": "expanded_sparse"},
    ],
    ids=["few-rows", "drives", "padded", "reduction-off", "coherence", "solver", "mode"],
)
def test_auto_declines_and_reproduces_independent_results(reducible, options):
    auto, independent = _auto(reducible, **options)
    assert auto.metadata["simd_lanes"] == 1
    assert auto.metadata["simd_groups"] == 0
    np.testing.assert_array_equal(auto.values, independent.values)


def test_auto_declines_without_reducible_density_or_kernel(states):
    """Fully connected systems and other kernels keep independent stepping."""
    batch = np.repeat(states[:1], 16, axis=0)
    for kernel in ("auto", "original"):
        result = solve_lindblad_batch(_prepare(kernel), batch, (0, 1), simd_lanes="auto", threads=1)
        assert result.metadata["simd_lanes"] == 1


@pytest.mark.parametrize("solver,lanes", [("dopri5", 4), ("dop853", 4), ("dense_eig", None)])
def test_auto_grid_scan(reducible, solver, lanes):
    scan = {"rabi": [0.3, 0.7], "detuning": np.linspace(-3, 3, 8)}
    options = dict(scan=scan, solver=solver, dt=0.01, abstol=1e-11, reltol=1e-9, threads=1)
    ref = grid_scan(reducible, GROUND, (0, 3), **options)
    auto = grid_scan(reducible, GROUND, (0, 3), simd_lanes="auto", **options)
    np.testing.assert_allclose(auto.values, ref.values, atol=3e-9, rtol=0)
    assert auto.metadata["grid_shape"] == ref.metadata["grid_shape"]
    assert auto.metadata.get("simd_lanes") == lanes


def test_default_does_not_group(reducible):
    _, independent = _auto(reducible)
    assert "simd_lanes" not in independent.metadata


@pytest.mark.parametrize("value", ["Auto", "4", None])
def test_auto_rejects_other_strings(states, value):
    with pytest.raises(ValueError, match="simd_lanes"):
        solve_lindblad_batch(_prepare(), states, (0, 1), simd_lanes=value)
