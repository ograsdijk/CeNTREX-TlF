"""Exact invariant-block CPU solves, including closure and fallback cases."""

from types import SimpleNamespace

import numpy as np
import pytest
import sympy as sp

from centrex_tlf import lindblad as lb

pytest.importorskip("centrex_tlf.centrex_tlf_rust")


def model(dynamic=True, representation="decomposed", kernel="auto"):
    a, t = sp.symbols("a t", real=True)
    h = sp.diag(*[sp.Float(i * 0.17) for i in range(9)])
    # Nonconsecutive blocks. One edge is zero at the beginning of the solve.
    for i, j in [(0, 3), (3, 7), (2, 4), (4, 6), (6, 8)]:
        v = a * (1.2 + 0.2j) * (sp.sin(t) if dynamic and i == 3 else 1)
        h[i, j], h[j, i] = v, sp.conjugate(v)
    c = np.zeros((3, 9, 9), complex)
    c[0, 2, 7], c[1, 5, 3], c[2, 0, 8] = 0.7, 0.3j, 0.4
    p = lb.prepare_lindblad_problem(
        SimpleNamespace(H_symbolic=h, C_array=c),
        {"a": 1.2},
        cpu_kernel=kernel,
        hamiltonian_representation=representation,
    )
    if kernel == "auto" and p.resolved_cpu_kernel != "avx2_fma":
        pytest.skip("AVX2/FMA required")
    v = np.zeros(9, complex)
    v[[0, 3, 7]] = [1, 2j, 3 + 1j]
    rho = np.outer(v, v.conj()) / np.vdot(v, v)
    return p, rho


@pytest.fixture(scope="module")
def problem():
    return model()


def values(r):
    return r.packed_y if hasattr(r, "packed_y") else r.values


def check(ref, got, count):
    assert got.solver_stats["reduced_trajectories"] == count
    np.testing.assert_array_equal(got.t, ref.t)
    np.testing.assert_allclose(values(got), values(ref), rtol=2e-11, atol=2e-12)


@pytest.mark.parametrize("solver", ["dopri5", "tsit5", "dop853"])
@pytest.mark.parametrize(
    "output",
    [
        "full",
        "populations",
        "selected",
        "photon_rate",
        "photon_integral",
        "full_and_integral",
        "sampled",
    ],
)
@pytest.mark.parametrize("when", ["saveat", "final"])
def test_output_modes(problem, solver, output, when):
    p, rho = problem
    opt = dict(
        solver=solver,
        output=output,
        output_when=when,
        collect_stats=True,
        dt=0.15,
        reltol=1e-8,
        abstol=1e-10,
    )
    if when == "saveat":
        opt["saveat"] = [0.0, 0.001, 0.02, 0.22, 0.53, 1.0]
    if output == "selected":
        opt["output_indices"] = [(3, 0), (0, 3), (7, 4), (5, 5)]
    if output in {"photon_integral", "photon_rate", "full_and_integral", "sampled"}:
        opt["integral_weights"] = [(7, 0.49), (8, 0.16), (5, 1.0)]
    if output == "sampled":
        opt.update(
            output="photon_integral",
            integral_method="sampled",
            integral_saveat=np.linspace(0, 1, 101),
        )

    def run(kind, policy):
        kw = dict(opt, density_reduction=policy)
        if kind == "single":
            return lb.solve_lindblad(p, rho, (0.0, 1.0), **kw)
        if kind == "batch":
            return lb.solve_lindblad_batch(
                p,
                np.array([rho, rho.conj(), rho]),
                (0.0, 1.0),
                parallel=True,
                threads=2,
                parameter_slots=["a"],
                parameter_batch=np.array([[1.2], [0.0], [2.3]]),
                **kw,
            )
        return lb.grid_scan(
            p, rho, (0.0, 1.0), scan={"a": [1.2, 0.0, -2.3]}, parallel=True, threads=2, **kw
        )

    if output == "photon_rate" and when == "final":
        for policy in ["off", "auto"]:
            with pytest.raises(ValueError, match="saveat"):
                run("single", policy)
        return
    for kind in ["single", "batch", "grid"]:
        if kind == "grid" and output in {"full", "full_and_integral"}:
            for policy in ["off", "auto"]:
                with pytest.raises(NotImplementedError, match="grid_scan"):
                    run(kind, policy)
            continue
        ref = run(kind, "off")
        check(ref, run(kind, "auto"), 1 if kind == "single" else 3)


@pytest.mark.parametrize("dynamic", [True, False])
def test_mixed_batch_and_cache(dynamic):
    p, rho = model(dynamic)
    cross = rho.copy()
    cross[0, 1] = cross[1, 0] = 1e-25
    rows = np.stack([rho, cross, rho.conj(), rho, cross])

    def run(policy, threads):
        return lb.solve_lindblad_batch(
            p,
            rows,
            (0.0, 1.0),
            parameter_slots=["a"],
            parameter_batch=np.array([[0.0], [0.7], [2.0], [-0.3], [1.0]]),
            output="full",
            output_when="saveat",
            saveat=np.linspace(0.0, 1.0, 21),
            threads=threads,
            parallel=True,
            collect_stats=True,
            density_reduction=policy,
            dt=0.01,
        )

    ref = run("off", 1)
    for th in [1, 2]:
        check(ref, run("auto", th), 3)
    with pytest.raises(ValueError, match="cross-block"):
        run("on", 1)


def test_transfer_and_no_threshold(problem):
    p, rho = problem
    r = lb.solve_lindblad(
        p,
        rho,
        (0.0, 1.0),
        saveat=[0.0, 0.4, 1.0],
        abstol=1e-12,
        reltol=1e-10,
        collect_stats=True,
        density_reduction="on",
    )
    assert r.solver_stats["reduced_trajectories"] == 1
    x = p.layout.unpack_batch(r.packed_y)
    assert x[-1, 4, 4].real > 0
    np.testing.assert_allclose(x.trace(axis1=-2, axis2=-1), 1.0, atol=1e-12, rtol=0)
    np.testing.assert_array_equal(x, x.swapaxes(-1, -2).conj())
    np.testing.assert_array_equal(x[:, 0, 4], 0)
    assert np.linalg.eigvalsh(x).min() > -1e-7


def test_policy_fallback(problem):
    p, rho = problem
    for kwargs in [
        dict(stop_event=lb.PopulationEvent((7,), threshold=0.59)),
        dict(execution_mode="structured"),
    ]:

        def run(policy, kwargs=kwargs):
            return lb.solve_lindblad(
                p, rho, (0.0, 1.0), density_reduction=policy, collect_stats=True, **kwargs
            )

        check(run("off"), run("auto"), 0)
        with pytest.raises(ValueError, match="density_reduction"):
            run("on")
    with pytest.raises(ValueError, match="density_reduction"):
        lb.grid_scan(p, rho, (0.0, 1.0), scan={"a": [0.0]}, density_reduction="bad")
    original, rho = model(kernel="original")
    r = lb.solve_lindblad(original, rho, (0.0, 0.5), collect_stats=True)
    assert r.solver_stats["reduced_trajectories"] == 0


@pytest.mark.parametrize("seed", range(8))
def test_independent_master_equation(seed):
    """Integrate full complex matrices with SciPy, independently of Rust packing."""
    from scipy.integrate import solve_ivp

    rng = np.random.default_rng(seed)
    n = 6 + seed
    # Randomly permute disconnected components and populate arbitrary
    # coherent mixed states within each of them.
    groups = rng.permutation(n) % 3
    mask = groups[:, None] == groups[None, :]

    def sample():
        return mask * (rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n)))

    a, b, x = sample(), sample(), sample()
    h0 = (a + a.conj().T) / 4
    h1 = (b + b.conj().T) / 3
    rho = x @ x.conj().T
    rho /= np.trace(rho)
    c = np.zeros((n, n, n), complex)
    c[np.arange(n), rng.permutation(n), np.arange(n)] = rng.uniform(0.01, 0.8, n)
    t = sp.Symbol("t", real=True)
    problem = SimpleNamespace(H_symbolic=sp.Matrix(h0) + sp.sin(t) * sp.Matrix(h1), C_array=c)
    p = lb.prepare_lindblad_problem(problem, {}, hamiltonian_representation="decomposed")
    if p.resolved_cpu_kernel != "avx2_fma":
        pytest.skip("AVX2/FMA required")
    adj = c.conj().transpose(0, 2, 1)
    loss = (adj @ c).sum(axis=0)

    def rhs(time, y):
        r = y.reshape(n, n)
        h = h0 + np.sin(time) * h1
        return (
            -1j * (h @ r - r @ h) + (c @ r @ adj).sum(axis=0) - 0.5 * (loss @ r + r @ loss)
        ).ravel()

    times = np.linspace(0.0, 1.3, 17)
    ref = solve_ivp(
        rhs, (0.0, 1.3), rho.ravel(), t_eval=times, method="DOP853", atol=1e-14, rtol=1e-12
    )
    assert ref.success
    for solver in ["dopri5", "tsit5", "dop853"]:
        opt = dict(
            solver=solver, saveat=times, dt=0.1, abstol=1e-12, reltol=1e-10, collect_stats=True
        )
        full = lb.solve_lindblad(p, rho, (0.0, 1.3), density_reduction="off", **opt)
        compact = lb.solve_lindblad(p, rho, (0.0, 1.3), density_reduction="auto", **opt)
        check(full, compact, 1)
        r = p.layout.unpack_batch(compact.packed_y)
        np.testing.assert_allclose(r, ref.y.T.reshape(-1, n, n), rtol=0, atol=3e-10)
        np.testing.assert_array_equal(r[:, ~mask], 0)
        np.testing.assert_allclose(r.trace(axis1=1, axis2=2), 1.0, rtol=0, atol=1e-13)


@pytest.mark.parametrize("solver", ["dopri5", "tsit5", "dop853"])
@pytest.mark.parametrize("lanes", [2, 4, 8])
@pytest.mark.parametrize(
    "output",
    ["full", "populations", "selected", "photon_integral", "photon_rate", "full_and_integral"],
)
def test_reduced_simd(problem, solver, lanes, output):
    p, rho = problem
    rows = np.array([(1 - x) * rho + x * np.eye(9) / 9 for x in np.linspace(0, 1, 9)])
    kwargs = dict(
        solver=solver,
        simd_lanes=lanes,
        output=output,
        output_when="saveat",
        saveat=[0.0, 0.001, 0.22, 0.53, 1.0],
        collect_stats=True,
        threads=2,
        parallel=True,
    )
    if output == "selected":
        kwargs["output_indices"] = [(3, 0), (0, 3), (7, 4), (5, 5)]
    if output in {"photon_integral", "photon_rate", "full_and_integral"}:
        kwargs["integral_weights"] = [(7, 0.49), (8, 0.16), (5, 1.0)]

    def run(policy):
        return lb.solve_lindblad_batch(p, rows, (0.0, 1.0), density_reduction=policy, **kwargs)

    ref = run("off")
    check(ref, run("auto"), 0)
    reduced = run("on")
    check(ref, reduced, len(rows))
    assert reduced.solver_stats["rhs_calls"] == ref.solver_stats["rhs_calls"]
    if output == "full_and_integral":
        assert reduced.values.shape[-1] == 9**2 + 1
        assert reduced.values[0, -1, -1] > 0


def test_reduced_simd_checks_tail(problem):
    p, rho = problem
    rows = np.stack([rho] * 5)
    rows[-1, 0, 2] = rows[-1, 2, 0] = 1e-30
    with pytest.raises(ValueError, match="density_reduction.*trajectory 4"):
        lb.solve_lindblad_batch(p, rows, (0.0, 1.0), simd_lanes=4, density_reduction="on")
