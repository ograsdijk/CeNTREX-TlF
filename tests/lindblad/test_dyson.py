"""Tabulated Dyson-series solver for time-dependent drives."""

from itertools import pairwise

import numpy as np
import pytest
import sympy as sp

from centrex_tlf import lindblad
from centrex_tlf.lindblad import grid_scan, prepare_lindblad_problem, solve_lindblad_batch
from centrex_tlf.lindblad._drive import DriveProgram
from centrex_tlf.lindblad.utils_setup import OBESystem

rust = pytest.importorskip("centrex_tlf.centrex_tlf_rust")
if not hasattr(rust, "solve_dyson_py"):
    pytest.skip("extension without the dyson solver", allow_module_level=True)

W, X, D, M = sp.symbols("W X D M", real=True)
SPAN = (0.0, 12.0)


def prepare(hamiltonian, jumps, parameters, **kwargs):
    """jumps: (target, source, rate)"""
    n = hamiltonian.shape[0]
    c = np.zeros((len(jumps), n, n), complex)
    for k, (i, j, rate) in enumerate(jumps):
        c[k, i, j] = np.sqrt(rate)
    zero = np.zeros((n, n), complex)
    system = OBESystem(
        ground=[],
        excited=[],
        QN=[],
        H_int=zero,
        V_ref_int=zero,
        couplings=[],
        H_symbolic=hamiltonian,
        C_array=c,
        system=None,
        coupling_symbols=[],
        polarization_symbols=[],
    )
    return prepare_lindblad_problem(system, parameters, backend="rust", **kwargs)


def states(n, count=3, seed=1):
    """Pure superpositions, so every coherence starts nonzero, and one mixture."""
    rng = np.random.default_rng(seed)
    v = rng.normal(size=(count, n)) + 1j * rng.normal(size=(count, n))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    rho = v[:, :, None] * v[:, None, :].conj()
    rho[-1] = np.diag(np.arange(1, n + 1) / (n * (n + 1) / 2))
    return rho


def ode(prepared, rho, span=SPAN, **kwargs):
    options = dict(solver="dopri5", dt=1e-3, abstol=1e-12, reltol=1e-11, maxiters=10**7)
    return solve_lindblad_batch(prepared, rho, span, **{**options, **kwargs})


def coupling(size, *entries):
    """Hermitian symbolic matrix from (i, j, value), i < j, and diagonal entries."""
    h = sp.zeros(size, size)
    for i, j, value in entries:
        h[i, j] += value
        if i != j:
            h[j, i] += sp.conjugate(value)
    return h


# Two ground levels, a dark level with a large energy, and two excited levels.
LADDER = coupling(
    5,
    (0, 0, D),
    (1, 1, D + 7.0),
    (2, 2, 300.0),
    (4, 4, 11.0),
    (0, 3, 0.5 * W),
    (1, 3, (0.2 + 0.3j) * W + 0.4 * X),
    (1, 4, 0.35j * X),
    (0, 4, 0.15 * W),
)
DECAYS = [(0, 3, 0.6), (1, 3, 0.3), (2, 3, 0.1), (1, 4, 0.7), (2, 4, 0.3)]

DRIVES = {
    "static": {"W": 0.8, "X": 0.5, "D": 3.0},
    "smooth pulse": {"W": "1.1*gaussian_1d(t, 5.0, 2.0)", "X": 0.0, "D": 3.0},
    "switched polarization": {
        "W": "g*square_wave(t, 1.9, 0.4)*(1 + 0.3*sin(0.4*t))",
        "X": "g*(1 - square_wave(t, 1.9, 0.4))*(1 + 0.3*sin(0.4*t))",
        "g": 0.9,
        "D": 3.0,
    },
    "alternating Doppler shift": {
        "W": "0.9*gaussian_1d(t, 6.0, 3.0)",
        "X": 0.4,
        "D": "3.0 + 5.0*alternating_sign(1.3*t, 0.7, 2.0)",
    },
    "gates and ramps": {
        "W": "0.8*variable_on_off(t, 1.1, 0.9, 0.3)",
        "X": "0.7*variable_on_off_duty(t, 0.4, 0.31, 1.0)*sawtooth_wave(t, 2.3, 0.2)",
        "D": 3.0,
    },
    "chirp": {"W": 0.6, "X": 0.3, "D": "0.5*(t - 6.0)"},
}


@pytest.mark.parametrize("name", DRIVES)
def test_matches_ode_solver(name):
    prepared = prepare(LADDER, DECAYS, DRIVES[name])
    rho = states(5)
    options = dict(output="full", output_when="saveat", saveat=[0.0, 2.345, 7.0, 12.0])
    reference = ode(prepared, rho, **options)
    result = solve_lindblad_batch(
        prepared, rho, SPAN, solver="dyson", abstol=0.0, reltol=2e-6, **options
    )
    np.testing.assert_allclose(result.values, reference.values, atol=2e-6)
    a = prepared.layout.unpack_batch(result.values)
    np.testing.assert_allclose(np.einsum("...ii", a).real, 1, atol=1e-12)
    assert np.all(result.metadata["dyson_error_estimate"] <= 2e-6)


def test_static_couplings_of_every_kind():
    """Couplings inside and between groups of equal decay, and a decay cascade."""
    h = coupling(
        6,
        (0, 0, 2.0),
        (1, 1, 2.5),
        (2, 2, -3.0),
        (4, 4, 1.5),
        (5, 5, 9.0),
        (0, 1, 0.6),
        (1, 2, 0.3 - 0.2j),
        (3, 4, 0.45j),
        (2, 3, 0.35),
        (0, 3, 0.5 * W),
        (1, 4, 0.4 * W * sp.exp(sp.I * M)),
        (2, 5, 0.3),
    )
    jumps = [(0, 3, 0.8), (1, 3, 0.2), (2, 4, 1.0), (3, 5, 0.25), (1, 5, 0.15), (0, 2, 0.05)]
    prepared = prepare(h, jumps, {"W": "0.7*sin(0.9*t)", "M": 0.4})
    rho = states(6)
    weights = [(1, 0.3), (3, 1.0), (5, 0.4)]
    options = dict(output="full_and_integral", integral_weights=weights)
    result = solve_lindblad_batch(prepared, rho, SPAN, solver="dyson", reltol=1e-7, **options)
    np.testing.assert_allclose(result.values, ode(prepared, rho, **options).values, atol=3e-7)


def test_phase_modulated_drive():
    h = coupling(3, (0, 0, 4.0), (0, 2, 0.5 * W), (1, 2, 0.4 * W))
    prepared = prepare(h, [(0, 2, 0.7), (1, 2, 0.3)], {"W": "0.8*phase_modulation(t, 1.7, 3.0)"})
    rho = states(3)
    result = solve_lindblad_batch(prepared, rho, SPAN, solver="dyson", output="full", reltol=1e-6)
    np.testing.assert_allclose(result.values, ode(prepared, rho, output="full").values, atol=1e-6)


def test_error_falls_with_the_step():
    prepared = prepare(
        LADDER[:2, :2] + sp.Matrix([[0, W], [W, 0]]), [(0, 1, 1.0)], {"W": 0.9, "X": 0.0, "D": 2.0}
    )
    rho = states(2)
    reference = ode(prepared, rho, output="full").values
    errors = [
        np.abs(
            solve_lindblad_batch(
                prepared, rho, SPAN, solver="dyson", output="full", dyson_step=h, reltol=1e-9
            ).values
            - reference
        ).max()
        for h in (0.4, 0.2, 0.1)
    ]
    assert errors[0] > 3.5 * errors[1] > 12 * errors[2] > 0


def test_step_avoids_resonances_with_the_step_rate():
    """A splitting of 2 pi m / step makes steps of h and h / 2 agree on a wrong result."""
    h = sp.Matrix([[D, W], [W, 0]])
    prepared = prepare(h, [(0, 1, 1.0)], {"W": 0.3, "D": 2.0})
    rows = 2 * np.pi * np.linspace(1.0, 6.0, 81)[:, None].astype(complex)
    rho = np.broadcast_to(states(2)[:1], (len(rows), 2, 2))
    options = dict(parameter_slots=["D"], parameter_batch=rows, output="full")
    result = solve_lindblad_batch(
        prepared, rho, SPAN, solver="dyson", abstol=0.0, reltol=1e-5, **options
    )
    reference = ode(prepared, rho, **options)
    # The tolerance bounds an estimate, not the error. Halving the step misses by 8x here.
    np.testing.assert_allclose(result.values, reference.values, atol=2e-5)


OUTPUTS = [
    ("populations", {}),
    ("full", {}),
    ("selected", {"output_indices": [(0, 3), (3, 0), (1, 1)]}),
    ("photon_rate", {"integral_weights": [(3, 1.0), (4, 0.5)]}),
    ("photon_integral", {"integral_weights": [(3, 1.0), (4, 0.5)]}),
    ("weighted_integral", {"integral_weights": [(0, 0.2), (3, 1.0)]}),
    ("full_and_integral", {"integral_weights": [(3, 1.0)]}),
]
# Without the fast dark level the ODE reference is cheap.
SMALL = LADDER.copy()
SMALL[2, 2] = sp.Float(1.0)


@pytest.fixture(scope="module")
def small():
    return prepare(SMALL, DECAYS, DRIVES["switched polarization"])


@pytest.mark.parametrize("when", ["final", "saveat"])
@pytest.mark.parametrize("output, extra", OUTPUTS)
def test_outputs(small, output, extra, when):
    if output == "photon_rate" and when == "final":
        with pytest.raises(ValueError, match="requires output_when"):
            solve_lindblad_batch(small, states(5), SPAN, solver="dyson", output=output, **extra)
        return
    options = dict(output=output, output_when=when, **extra)
    if when == "saveat":
        options["saveat"] = np.linspace(0, 12, 25)
    reference = ode(small, states(5), **options)
    result = solve_lindblad_batch(small, states(5), SPAN, solver="dyson", reltol=1e-6, **options)
    assert result.values.shape == reference.values.shape
    assert result.values.dtype == reference.values.dtype
    np.testing.assert_allclose(result.values, reference.values, atol=2e-6)
    np.testing.assert_array_equal(result.t, reference.t)


def test_parameter_rows_keep_their_order(small):
    rho = states(5, 4)
    rows = np.array([[0.4, 3.0], [0.9, 1.0], [0.4, 3.0], [0.7, -2.0]], complex)
    options = dict(parameter_slots=["g", "D"], parameter_batch=rows)
    with pytest.raises(ValueError, match="base"):
        # D is a base parameter and g too; a derived one cannot be scanned.
        solve_lindblad_batch(
            small, rho, SPAN, solver="dyson", parameter_slots=["W"], parameter_batch=rows[:, :1]
        )
    result = solve_lindblad_batch(small, rho, SPAN, solver="dyson", reltol=1e-6, **options)
    np.testing.assert_allclose(result.values, ode(small, rho, **options).values, atol=2e-6)
    serial = solve_lindblad_batch(
        small, rho, SPAN, solver="dyson", reltol=1e-6, parallel=False, **options
    )
    np.testing.assert_array_equal(result.values, serial.values)


def test_grid_with_initial_state_batch(small):
    rho = states(5, 35)
    scan = {"g": [0.3, 0.8], "D": [1.0, 3.0, 5.0]}
    result = grid_scan(
        small, None, SPAN, scan=scan, rho0_batch=rho, solver="dyson", dt=1.0, reltol=1e-6
    )
    assert result.values.shape == (6 * 35, 5)
    assert result.metadata["grid_shape"] == (2, 3)
    assert result.metadata["initial_condition_count"] == 35
    assert result.metadata["dyson_step"].shape == (210,)
    for k in (0, 34):
        single = grid_scan(
            small, rho[k], SPAN, scan=scan, solver="dopri5", dt=1e-3, reltol=1e-9, abstol=1e-11
        )
        np.testing.assert_allclose(result.values[k::35], single.values, atol=2e-6)


def test_single_trajectory(small):
    rho = states(5)[0]
    result = lindblad.solve_lindblad(small, rho, SPAN, solver="dyson", collect_stats=True)
    np.testing.assert_allclose(result.t, SPAN)
    np.testing.assert_allclose(result.density_matrices()[0], rho, atol=1e-15)
    np.testing.assert_allclose(result.populations()[-1], ode(small, rho[None]).values[0], atol=1e-4)
    assert result.solver_stats["solver"] == "dyson"
    assert 0 < result.solver_stats["dyson_error_estimate"] <= 1.001e-4


def test_undriven_and_empty_interval():
    prepared = prepare(LADDER, DECAYS, {"W": 0.0, "X": 0.0, "D": 0.0})
    rho = states(5)
    result = solve_lindblad_batch(prepared, rho, SPAN, solver="dyson", output="full")
    final = prepared.layout.unpack_batch(result.values)
    np.testing.assert_allclose(final[:, 3, 3], rho[:, 3, 3] * np.exp(-12.0), rtol=1e-9)
    np.testing.assert_allclose(final[:, 0, 2], rho[:, 0, 2] * np.exp(1j * 300.0 * 12.0), atol=1e-7)
    same = solve_lindblad_batch(prepared, rho, (3.0, 3.0), solver="dyson", output="full")
    np.testing.assert_allclose(prepared.layout.unpack_batch(same.values), rho, atol=1e-15)


EXPRESSIONS = [
    "sin(1.3*t + 0.2) + cos(t)**2",
    "exp(-t/3)*Abs(sin(t))",
    "gaussian_1d(2*t - 1, 5.0, 2.0)",
    "gaussian_2d(t, 0.3, 1.1, 4.0, 0.1, 2.0, 1.5)",
    "gaussian_2d_rotated(t, 0.3, 1.1, 4.0, 0.1, 2.0, 1.5, 0.4)",
    "square_wave(t, -2.1, 0.3)",
    "sawtooth_wave(t, 1.7, 0.9)",
    "variable_on_off(t, 0.7, 1.9, 0.5)",
    "variable_on_off_duty(t, 0.35, 0.8, 0.5)",
    "alternating_sign(3*t, 0.5, 1.7)*t",
    "multipass_2d_intensity(t, y0, amps, xs, ys, 1.1, 0.8)",
    "multipass_2d_rabi(t, y0, amps, xs, ys, 1.1, 0.8, 0.4, 2.5e-30)*1e-3",
    "gaussian_beam_rabi(t, y0, 3.0, 5.0, 0.0, 1.1, 0.8, 0.4)*1e-3",
    "rabi_from_intensity(1 + sin(t)**2, 0.4)*1e-3",
    "linear_interp(t, xs, amps)",
    "pchip_interp(t, xs, amps)",
    "square_wave(t - 4.2, 0.2, 0.0)",
]


@pytest.mark.parametrize("expression", EXPRESSIONS)
def test_drive_values_match_the_hamiltonian_evaluator(expression):
    parameters = {
        "y0": 0.3,
        "amps": (0.5, 1.5, 0.7),
        "xs": (1.0, 5.0, 11.0),
        "ys": (0.0, 0.2, -0.1),
        "W": expression,
    }
    h = sp.Matrix([[0, W], [W, 2 * W]])
    prepared = prepare(h, [(0, 1, 1.0)], parameters)
    program = DriveProgram(prepared.parameter_graph, prepared.hamiltonian_plan["coefficients"])
    base = program.slots({})
    switches, _ = program.analyze(base, SPAN)
    edges = np.r_[SPAN[0], switches, SPAN[1]]
    times = np.random.default_rng(2).uniform(*SPAN, 200)
    interval = np.searchsorted(edges, times) - 1
    _, recorded = program.record(base, 0.5 * (edges[1:] + edges[:-1]))
    values = program.evaluate(base, times, interval, recorded)[0]
    expected = [rust.evaluate_lindblad_hamiltonian_py(prepared.rust_plan, t)[0, 1] for t in times]
    np.testing.assert_allclose(values, expected, rtol=1e-12, atol=1e-12)


def test_unsupported_requests(small):
    rho = states(5)
    run = lambda problem=small, **k: solve_lindblad_batch(problem, rho, SPAN, solver="dyson", **k)  # noqa: E731
    with pytest.raises(ValueError, match="terminal events"):
        run(stop_event=lindblad.PopulationEvent(indices=[0], threshold=0.5))
    with pytest.raises(ValueError, match="sampled quadrature"):
        run(
            output="photon_integral",
            integral_weights=[(3, 1.0)],
            integral_method="sampled",
            integral_saveat=0.1,
        )
    with pytest.raises(ValueError, match="dyson_step must be positive"):
        run(dyson_step=0.0)
    with pytest.raises(ValueError, match="not both zero"):
        run(abstol=0.0, reltol=0.0)
    with pytest.raises(RuntimeError, match="maxiters=10 "):
        run(maxiters=10)
    with pytest.raises(ValueError, match="dyson_step applies only"):
        solve_lindblad_batch(small, rho, SPAN, dyson_step=0.1)
    with pytest.raises(ValueError, match="dyson_step applies only"):
        grid_scan(small, rho[0], SPAN, scan={"g": [0.1]}, dyson_step=0.1)
    with pytest.raises(ValueError, match="linear in time"):
        run(prepare(SMALL, DECAYS, {"W": "square_wave(t**2, 1.0, 0.0)", "X": 0.0, "D": 0.0}))
    with pytest.raises(ValueError, match="decomposed"):
        run(prepare(SMALL, DECAYS, DRIVES["static"], hamiltonian_representation="entrywise"))


TWO = sp.Matrix([[D, W], [W, 0]])


def check(hamiltonian, jumps, parameters, *, tol=1e-6, span=SPAN, factor=2.0, **options):
    """Error within `factor` of the tolerance, with an estimate that is not zero."""
    prepared = prepare(hamiltonian, jumps, parameters)
    rho = states(hamiltonian.shape[0])
    options = {"output": "full", **options}
    result = solve_lindblad_batch(
        prepared, rho, span, solver="dyson", abstol=0.0, reltol=tol, maxiters=10**6, **options
    )
    reference = ode(prepared, rho, span, **options)
    np.testing.assert_allclose(result.values, reference.values, atol=factor * tol)
    assert np.all(result.metadata["dyson_error_estimate"] > 0)


@pytest.mark.parametrize("periods", [32, 64, 128])
@pytest.mark.parametrize(
    "drive", ["5*sin({w}*t)", "3*gaussian_1d(t,6,2.4)*phase_modulation(t,2.0,{w})"]
)
def test_periodic_drive_that_vanishes_at_even_samples(periods, drive):
    w = 2 * np.pi * periods / 12
    check(TWO, [(0, 1, 1.0)], {"W": drive.format(w=w), "D": 2.0}, tol=1e-5)


@pytest.mark.parametrize("saves", [25, 31, 101])
@pytest.mark.parametrize("tol", [1e-4, 1e-7])
def test_saves_closer_than_a_step(saves, tol):
    times = np.linspace(0, 12, saves)
    options = dict(output_when="saveat", saveat=times, tol=tol)
    check(TWO, [(0, 1, 1.0)], {"W": 0.9, "D": 2.0}, **options)


def test_dense_then_sparse_saves_and_fast_switching():
    times = np.r_[np.arange(0, 8.01, 0.05), 12.0]
    check(TWO, [(0, 1, 1.0)], {"W": 0.9, "D": 2.0}, output_when="saveat", saveat=times)
    check(TWO, [(0, 1, 1.0)], {"W": "1.5*square_wave(t, 9.1, 0.2)", "D": 2.0})


def test_independent_drives_in_short_unique_windows():
    gate = "*variable_on_off_duty(t, 0.03, 0.08333, 0)"
    drives = {
        "W": "3*sin(11*t)" + gate,
        "X": "2*cos(17*t)" + gate,
        "D": "3 + 4*sin(23*t)" + gate,
    }
    check(SMALL, DECAYS, drives)


def test_narrow_pulse_and_long_undamped_run():
    pulse = {"W": "50*gaussian_1d(t, 5.07, 0.02)", "D": 2.0}
    check(TWO, [(0, 1, 1.0)], pulse)
    check(TWO, [], {"W": "3*sin(0.7*t)", "D": 5.0}, span=(0.0, 300.0))


def test_switched_drive_against_matrix_exponentials():
    """Exact reference: an ODE solver can itself step over a short gate."""
    from scipy.linalg import expm

    prepared = prepare(SMALL, DECAYS, {"W": "0.9*square_wave(t, 1.9, 0.4)", "X": 0.6, "D": 3.0})
    rho, n = states(5), 5
    c = prepared.obe_system.C_array
    eye = np.eye(n)
    exact = rho.reshape(len(rho), -1)
    edges = (np.arange(-2, 20) * np.pi - 0.4) / 1.9
    edges = np.r_[0.0, edges[(edges > 0) & (edges < 12)], 12.0]
    for a, b in pairwise(edges):
        h = np.asarray(rust.evaluate_lindblad_hamiltonian_py(prepared.rust_plan, 0.5 * (a + b)))
        loss = np.einsum("kji,kjl->il", c.conj(), c)
        k = -1j * h - 0.5 * loss
        generator = np.kron(k, eye) + np.kron(eye, k.conj())
        generator += sum(np.kron(x, x.conj()) for x in c)
        exact = exact @ expm(generator * (b - a)).T
    result = solve_lindblad_batch(
        prepared, rho, SPAN, solver="dyson", output="full", abstol=0.0, reltol=1e-7
    )
    values = prepared.layout.unpack_batch(result.values).reshape(len(rho), -1)
    np.testing.assert_allclose(values, exact, atol=2e-7)


def test_invalid_drives_and_options(small):
    rho = states(5)
    tables = {"good": (1.0, 5.0, 11.0), "bad": (5.0, 1.0, 11.0), "v": (0.5, 1.5, 0.7)}
    tables.update(short=(0.5, 1.5), c=(0.5 + 1j, 1.5, 0.7), X=0.0, D=0.0)
    for drive, message in [
        ("linear_interp(t, bad, v)", "strictly increasing"),
        ("linear_interp(t, good, c)", "real tables"),
        ("multipass_2d_intensity(t, 0.0, short, good, v, 1.0, 1.0)", "equal lengths"),
    ]:
        prepared = prepare(SMALL, DECAYS, {**tables, "W": drive})
        with pytest.raises(ValueError, match=message):
            solve_lindblad_batch(prepared, rho, SPAN, solver="dyson")
    run = dict(solver="dyson", output_when="saveat", saveat=[0.0, 12.0], dense_output=False)
    with pytest.raises(ValueError, match="dense_output"):
        solve_lindblad_batch(small, rho, SPAN, **run)
    scan = dict(scan={"g": [0.1]}, solver="dyson")
    with pytest.raises(ValueError, match="rho0_batch"):
        grid_scan(small, None, SPAN, **scan)
    with pytest.raises(ValueError, match="simd_lanes"):
        grid_scan(small, rho[0], SPAN, simd_lanes=4, **scan)
    values = grid_scan(small, None, SPAN, rho0_batch=rho, simd_lanes="auto", **scan).values
    assert values.shape == (3, 5)
    fast = prepare(TWO, [(0, 1, 1.0)], {"W": 0.9, "D": 1e5})
    with pytest.raises(ValueError, match="step too long"):
        solve_lindblad_batch(fast, states(2), SPAN, solver="dyson", dyson_step=1.0)


@pytest.mark.parametrize(("turns", "tol"), [(2, 1e-4), (12, 1e-6)])
def test_intervals_resonant_with_a_splitting(turns, tol):
    """Equal substeps of 0.4 and 0.2 would both be resonant and agree on a wrong answer."""
    splitting = 2 * np.pi * turns / 0.4
    times = np.linspace(0, 12, 31)
    jumps = [(0, 1, 1.0)]
    options = dict(output_when="saveat", saveat=times)
    check(TWO, jumps, {"W": 0.3, "D": splitting}, tol=tol, **options)
    switched = f"0.3+0.2*square_wave(t, {np.pi / 0.4!r}, 0.0)"
    check(TWO, jumps, {"W": switched, "D": splitting}, tol=tol)


def test_detuning_scan_with_regular_saves_in_si_units():
    from scipy.linalg import expm

    gamma, times = 1e7, np.arange(251) * 40e-9
    detunings = 2e6 * np.pi * np.r_[np.linspace(-150, 150, 41), 12.5, 25, 37.5, 50, 100]
    prepared = prepare(TWO, [(0, 1, gamma)], {"W": 0.5e6 * np.pi, "D": 1.0})
    rho, c = states(2)[0], prepared.obe_system.C_array[0]
    exact = np.empty((len(detunings), len(times), 2, 2), dtype=complex)
    for row, d in zip(exact, detunings, strict=True):
        k = -1j * np.array([[d, 0.5e6 * np.pi], [0.5e6 * np.pi, 0]]) - 0.5 * c.conj().T @ c
        step = expm(
            (np.kron(k, np.eye(2)) + np.kron(np.eye(2), k.conj()) + np.kron(c, c.conj())) * 40e-9
        )
        row[0] = rho
        for i in range(1, len(times)):
            row[i] = (step @ row[i - 1].ravel()).reshape(2, 2)
    for tol in (1e-4, 1e-6):
        result = solve_lindblad_batch(
            prepared,
            np.repeat(rho[None], len(detunings), axis=0),
            (0.0, times[-1]),
            solver="dyson",
            output="full",
            output_when="saveat",
            saveat=times,
            abstol=0.0,
            reltol=tol,
            parameter_slots=["D"],
            parameter_batch=detunings[:, None].astype(complex),
        )
        np.testing.assert_allclose(prepared.layout.unpack_batch(result.values), exact, atol=4 * tol)


def test_fixed_step_recovers_a_pulse_between_the_samples(monkeypatch):
    from centrex_tlf.lindblad import dyson

    restarts = []

    class Refined(dyson._Refined):
        def __init__(self, *args):
            restarts.append(1)
            super().__init__(*args)

    monkeypatch.setattr(dyson, "_Refined", Refined)
    jumps, rho = [(0, 1, 1.0)], states(2)
    for centre in np.linspace(3.0, 9.0, 5).tolist():
        pulse = {"W": f"3000*gaussian_1d(t, {centre!r}, 0.0001)", "D": 2.0}
        prepared = prepare(TWO, jumps, pulse)
        result = solve_lindblad_batch(
            prepared, rho, SPAN, solver="dyson", output="full", dyson_step=0.0002, maxiters=10**6
        )
        # The pulse gets its own interval, or the ODE solver could step over it.
        exact = rho
        for span in pairwise([0.0, centre - 0.0008, centre + 0.0008, 12.0]):
            exact = prepared.layout.unpack_batch(ode(prepared, exact, span, output="full").values)
        values = prepared.layout.unpack_batch(result.values)
        np.testing.assert_allclose(values, exact, atol=1e-4)
    assert restarts


def test_tables_with_rounding_errors():
    rho = states(5)
    plain = {"grid": (0.0, 5.0, 12.0), "v": (0.5, 1.5, 0.7), "X": 0.3, "D": 1.0}
    values = []
    for v in (plain["v"], (0.5 + 1e-17j, 1.5, 0.7)):
        prepared = prepare(SMALL, DECAYS, {**plain, "v": v, "W": "linear_interp(t, grid, v)"})
        values.append(solve_lindblad_batch(prepared, rho, SPAN, solver="dyson").values)
    np.testing.assert_array_equal(*values)
