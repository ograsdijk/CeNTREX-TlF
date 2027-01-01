"""The eighth-order explicit solver gives the same physics as dopri5."""

from types import SimpleNamespace

import numpy as np
import pytest
import sympy as sp

from centrex_tlf import lindblad as lb

pytest.importorskip("centrex_tlf.centrex_tlf_rust")

GAMMA = 1e7
SPAN = (0.0, 4e-6)
TIMES = np.linspace(*SPAN, 23)
TIGHT = dict(reltol=1e-11, abstol=1e-13, dt=1e-9)
LOOSE = dict(reltol=1e-8, abstol=1e-10, dt=1e-9)


@pytest.fixture(scope="module")
def prepared():
    """A Lambda system with a Gaussian pass and a far-detuned level: fast coherences."""
    a, d = sp.symbols("a d", real=True)
    h = sp.zeros(4)
    h[0, 2] = h[2, 0] = a / 2
    h[1, 3] = h[3, 1] = a / 3
    h[2, 2], h[3, 3] = d, d + 3e8
    c = np.zeros((3, 4, 4), complex)
    c[0, 0, 2], c[1, 1, 2], c[2, 1, 3] = np.sqrt(GAMMA * np.array([0.7, 0.3, 1.0]))
    params = lb.LindbladParameters()
    params.real("d", 2e6)
    params._set_compound("a", "3e7*exp(-((t-2e-6)/5e-7)**2/2)")
    params._finalize()
    return lb.prepare_lindblad_problem(SimpleNamespace(H_symbolic=h, C_array=c), params)


@pytest.fixture(scope="module")
def rho():
    return np.diag([0.75, 0.25, 0, 0]).astype(complex)


@pytest.mark.parametrize("density_reduction", ["auto", "off"])
def test_density_during_the_pass_matches_dopri5(prepared, rho, density_reduction):
    opt = dict(output="full", output_when="saveat", saveat=TIMES)
    expected = lb.solve_lindblad_batch(prepared, rho[None], SPAN, solver="dopri5", **opt, **TIGHT)
    actual = lb.solve_lindblad_batch(
        prepared,
        rho[None],
        SPAN,
        solver="dop853",
        density_reduction=density_reduction,
        **opt,
        **LOOSE,
    )
    assert np.abs(expected.values).max() > 0.1
    np.testing.assert_allclose(actual.values, expected.values, atol=3e-8, rtol=0)


@pytest.mark.parametrize("when", ["final", "saveat"])
def test_photon_integral_and_grid_match_dopri5(prepared, rho, when):
    opt = dict(
        scan={"d": np.array([-1e7, 0.0, 2e7])},
        output="photon_integral",
        integral_weights=[(2, GAMMA), (3, GAMMA)],
        output_when=when,
    )
    if when == "saveat":
        opt["saveat"] = TIMES
    expected = lb.grid_scan(prepared, rho, SPAN, solver="dopri5", **opt, **TIGHT).values
    actual = lb.grid_scan(prepared, rho, SPAN, solver="dop853", **opt, **LOOSE).values
    assert np.max(expected) > 0.1
    np.testing.assert_allclose(actual, expected, atol=3e-8, rtol=0)


def test_single_solve_and_terminal_event(prepared, rho):
    event = lb.PopulationEvent([0], 0.7)
    opt = dict(saveat=TIMES, stop_event=event)
    expected = lb.solve_lindblad(prepared, rho, SPAN, solver="dopri5", **opt, **TIGHT)
    actual = lb.solve_lindblad(prepared, rho, SPAN, solver="dop853", **opt, **LOOSE)
    assert SPAN[0] < expected.t[-1] < SPAN[1]
    np.testing.assert_allclose(actual.t, expected.t, atol=1e-13, rtol=0)
    np.testing.assert_allclose(
        actual.density_matrices(), expected.density_matrices(), atol=1e-7, rtol=0
    )


def test_fewer_evaluations_than_dopri5_for_fast_coherences(prepared, rho):
    calls = {}
    for solver in ("dopri5", "dop853"):
        r = lb.solve_lindblad_batch(
            prepared,
            rho[None],
            SPAN,
            solver=solver,
            collect_stats=True,
            reltol=1e-6,
            abstol=1e-8,
            dt=1e-9,
        )
        calls[solver] = np.sum(r.solver_stats["rhs_calls"])
    assert calls["dop853"] < calls["dopri5"]


@pytest.mark.parametrize("lanes", [2, 4, 8])
def test_grouped_detunings_match_dopri5_during_the_pass(prepared, rho, lanes):
    if prepared.resolved_cpu_kernel != "avx2_fma":
        pytest.skip("grouping requires AVX2/FMA")
    opt = dict(
        output="full",
        output_when="saveat",
        saveat=TIMES,
        parameter_slots=["d"],
        parameter_batch=np.linspace(-2e7, 3e7, 10)[:, None].astype(complex),
    )
    batch = np.tile(rho, (10, 1, 1))
    expected = lb.solve_lindblad_batch(prepared, batch, SPAN, solver="dopri5", **opt, **TIGHT)
    actual = lb.solve_lindblad_batch(
        prepared, batch, SPAN, solver="dop853", simd_lanes=lanes, **opt, **LOOSE
    )
    assert actual.metadata["simd_groups"] == -(-10 // lanes)
    np.testing.assert_allclose(actual.values, expected.values, atol=3e-8, rtol=0)


def test_switching_drive_matches_segments_solved_separately(rho):
    """Jumps of a square wave are resolved by the error control."""
    a, d = sp.symbols("a d", real=True)
    h = sp.Matrix([[0, a / 2, 0, 0], [a / 2, d, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]])
    c = np.zeros((1, 4, 4), complex)
    c[0, 2, 1] = np.sqrt(GAMMA)
    system = SimpleNamespace(H_symbolic=h, C_array=c)

    def prepare(drive):
        params = lb.LindbladParameters()
        params.real("d", 4e7)
        params._set_compound("a", drive)
        params._finalize()
        return lb.prepare_lindblad_problem(system, params)

    switched = prepare("3e7*square_wave(t, 2*pi*1e6, 0)")
    halves = {}
    for start in (0.25e-6, 0.75e-6):  # one of these is the "on" half
        value = lb.solve_lindblad(switched, rho, (start, start + 1e-8), saveat=[start + 1e-8])
        halves[start] = abs(value.density_matrices()[-1][0, 1]) > 1e-6
    assert sorted(halves.values()) == [False, True]
    state = rho
    for k in range(6):
        on = halves[0.25e-6 if k % 2 == 0 else 0.75e-6]
        segment = prepare("3e7" if on else "0")
        span = (k * 0.5e-6, (k + 1) * 0.5e-6)
        out = lb.solve_lindblad(segment, state, span, solver="dopri5", saveat=[span[1]], **TIGHT)
        state = np.array(out.density_matrices()[-1], order="C")
    end = 3e-6
    actual = lb.solve_lindblad(
        switched, rho, (0.0, end), solver="dop853", saveat=[end], **LOOSE
    ).density_matrices()[-1]
    np.testing.assert_allclose(actual, state, atol=1e-6, rtol=0)


def test_unoptimized_kernel_and_sampled_integral(prepared, rho):
    plain = lb.prepare_lindblad_problem(
        prepared.obe_system, prepared.parameters, cpu_kernel="original"
    )
    opt = dict(output="full", output_when="final", **LOOSE)
    values = [
        lb.solve_lindblad_batch(q, rho[None], SPAN, solver="dop853", **opt).values
        for q in (prepared, plain)
    ]
    np.testing.assert_allclose(*values, atol=3e-8, rtol=0)
    opt = dict(output="photon_integral", integral_weights=[(2, GAMMA), (3, GAMMA)])
    sampled = dict(integral_method="sampled", integral_saveat=np.linspace(*SPAN, 4001))
    a = lb.solve_lindblad_batch(prepared, rho[None], SPAN, solver="dop853", **opt, **LOOSE)
    b = lb.solve_lindblad_batch(
        prepared, rho[None], SPAN, solver="dop853", **opt, **sampled, **LOOSE
    )
    np.testing.assert_allclose(a.values, b.values, rtol=1e-4)


def test_long_solve_and_step_limit(prepared, rho):
    opt = dict(reltol=1e-6, abstol=1e-8, dt=1e-9, output="populations")
    end = (0.0, 2e-4)
    values = lb.solve_lindblad_batch(prepared, rho[None], end, solver="dop853", **opt).values
    assert np.sum(values.real) == pytest.approx(1.0, abs=1e-9)
    with pytest.raises(ValueError, match="steps"):
        lb.solve_lindblad_batch(prepared, rho[None], end, solver="dop853", maxiters=50, **opt)


def test_adjoint_rejects_dop853(prepared):
    with pytest.raises(ValueError, match="dopri5 and tsit5 only"):
        lb.prepare_lindblad_adjoint_response(
            prepared,
            SPAN,
            terminal_observables={"g": np.diag([1.0, 0, 0, 0]).astype(complex)},
            solver="dop853",
        )
