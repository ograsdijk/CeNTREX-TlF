from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import scipy.linalg as la
import sympy as smp

from centrex_tlf.lindblad import (
    DenseLindbladSession,
    grid_scan,
    initial_condition_scan,
    parameter_scan,
    prepare_dense_lindblad_propagator,
    prepare_lindblad_problem,
    solve_lindblad,
    solve_lindblad_batch,
)

pytest.importorskip("centrex_tlf.centrex_tlf_rust")


@pytest.fixture
def python_path(monkeypatch):
    """Use the process-based Python path instead of native threads."""
    from centrex_tlf.lindblad import dense

    monkeypatch.setattr(dense, "_NATIVE", False)


def test_session_reuses_workers_and_cleans_up_on_exception(monkeypatch):
    import psutil

    from centrex_tlf.lindblad import dense

    prepared, H, C = model(3)
    initial = states(3)
    session = DenseLindbladSession(prepared, threads=2)
    with pytest.raises(RuntimeError, match="deliberate failure"):  # noqa: SIM117
        with session:
            pool = session._pool
            pids = set(pool._processes)
            assert len(pids) == 2
            assert session.startup_seconds > 0

            def no_new_pool(*args, **kwargs):
                raise AssertionError("must reuse the existing process pool")

            monkeypatch.setattr(dense, "ProcessPoolExecutor", no_new_pool)
            for repeat in range(2):
                deltas = [0.8, -0.2, 0.8] if repeat == 0 else [0.1, 0.3]
                times = np.array([0.0, 0.03, 0.4 + repeat * 0.1])
                answer = grid_scan(
                    prepared,
                    None,
                    (0.0, times[-1]),
                    scan={"delta": deltas},
                    rho0_batch=initial,
                    solver="dense_eig",
                    dense_session=session,
                    output="weighted_integral",
                    integral_weights=[(1, 0.5)],
                    output_when="saveat",
                    saveat=times,
                    collect_stats=True,
                )
                for point, delta in enumerate(deltas):
                    for j, rho in enumerate(initial):
                        expected = independent(H, C, rho, times, [(1, 0.5)], delta=delta)
                        np.testing.assert_allclose(
                            answer.values[point * 2 + j, :, 0], expected, atol=1e-12
                        )
                assert answer.solver_stats["pool_reused"]
                assert answer.solver_stats["worker_startup_seconds"] == 0
                assert answer.solver_stats["factorization_count"] == len(set(deltas))
                assert set(pool._processes) == pids
            # Changing initial support and output, with no overrides: defaults
            # must be restored after the preceding detuning scans.
            answer = solve_lindblad(
                prepared,
                initial[1],
                (0.0, 0.5),
                solver="dense_eig",
                dense_session=session,
                output="full",
                saveat=[0.0, 0.5],
            )
            np.testing.assert_allclose(
                answer.density_matrices()[-1], independent(H, C, initial[1], [0.5])[0], atol=1e-12
            )
            other, _, _ = model(3)
            with pytest.raises(ValueError, match="same prepared model"):
                grid_scan(
                    other,
                    initial[0],
                    (0.0, 0.2),
                    scan={"delta": [0.0]},
                    solver="dense_eig",
                    dense_session=session,
                )
            with pytest.raises(ValueError, match="threads must match"):
                grid_scan(
                    prepared,
                    initial[0],
                    (0.0, 0.2),
                    scan={"delta": [0.0]},
                    solver="dense_eig",
                    dense_session=session,
                    threads=3,
                )
            with pytest.raises(ValueError, match="parallel=True"):
                grid_scan(
                    prepared,
                    initial[0],
                    (0.0, 0.2),
                    scan={"delta": [0.0]},
                    solver="dense_eig",
                    dense_session=session,
                    parallel=False,
                )
            # Detect mutation of parameters as well as matrix/model data.
            saved = prepared.parameter_graph["base_values"][0]
            prepared.parameter_graph["base_values"][0] = dict(saved, re=saved["re"] + 0.1)
            with pytest.raises(ValueError, match="model changed"):
                solve_lindblad(
                    prepared, initial[0], (0.0, 0.2), solver="dense_eig", dense_session=session
                )
            prepared.parameter_graph["base_values"][0] = saved
            assert session._lock.acquire(blocking=False)
            try:
                with pytest.raises(RuntimeError, match="already in use"):
                    solve_lindblad(
                        prepared, initial[0], (0.0, 0.2), solver="dense_eig", dense_session=session
                    )
            finally:
                session._lock.release()
            # A real worker-side failure must propagate and still release the
            # session lease. Context exit then joins every worker.
            original_submit = pool.submit
            with monkeypatch.context() as patch:
                patch.setattr(pool, "submit", lambda *args, **kwargs: original_submit(pow, 0, -1))
                with pytest.raises(ZeroDivisionError):
                    grid_scan(
                        prepared,
                        initial[0],
                        (0.0, 0.2),
                        scan={"delta": [0.0]},
                        solver="dense_eig",
                        dense_session=session,
                    )
            solve_lindblad(
                prepared, initial[0], (0.0, 0.2), solver="dense_eig", dense_session=session
            )
            raise RuntimeError("deliberate failure")
    assert session._pool is None
    assert all(not psutil.pid_exists(pid) for pid in pids)
    session.close()
    with pytest.raises(RuntimeError, match="closed"):
        solve_lindblad(prepared, initial[0], (0.0, 0.2), solver="dense_eig", dense_session=session)


def test_session_lazy_one_worker_and_invalid_solver_options():
    prepared, _, _ = model()
    session = DenseLindbladSession(prepared, threads=1)
    try:
        for repeat in range(2):
            answer = initial_condition_scan(
                prepared,
                states(),
                (0.0, 0.2),
                solver="dense_eig",
                dense_session=session,
                collect_stats=True,
            )
            assert answer.solver_stats["pool_reused"] == (repeat == 1)
            assert (answer.solver_stats["worker_startup_seconds"] > 0) == (repeat == 0)
        with pytest.raises(ValueError, match="only to solver='dense_eig'"):
            solve_lindblad(
                prepared, states()[0], (0.0, 0.2), solver="dopri5", dense_session=session
            )
        with pytest.raises(ValueError, match="only to solver='dense_eig'"):
            solve_lindblad_batch(
                prepared, states(), (0.0, 0.2), solver="dopri5", dense_session=session
            )
    finally:
        session.close()
    with pytest.raises(ValueError, match="positive integer"):
        DenseLindbladSession(prepared, threads=0)


def model(n=2, parameters=None):
    omega, delta = smp.symbols("omega delta", real=True)
    H = smp.zeros(n)
    H[0, 1] = H[1, 0] = omega / 2
    H[1, 1] = -delta
    C = np.zeros((1 if n == 2 else 2, n, n), complex)
    C[0, 0, 1] = np.sqrt(0.3)
    if n > 2:
        C[1, 2, 1] = np.sqrt(0.2)
    p = dict(omega=1.2, delta=0.4) if parameters is None else parameters
    prepared = prepare_lindblad_problem(SimpleNamespace(H_symbolic=H, C_array=C), p)
    return prepared, H, C


def complex_generator(H, C, **parameters):
    substitutions = {s: parameters[str(s)] for s in H.free_symbols}
    H = np.array(H.subs(substitutions), complex)
    identity = np.eye(len(H))
    L = -1j * (np.kron(identity, H) - np.kron(H.T, identity))
    for jump in C:
        K = jump.conj().T @ jump
        L += np.kron(jump.conj(), jump) - 0.5 * (np.kron(identity, K) + np.kron(K.T, identity))
    return L


def independent(H, C, rho, times, weights=None, omega=1.2, delta=0.4):
    L = complex_generator(H, C, omega=omega, delta=delta)
    state = rho.reshape(-1, order="F")
    if weights is None:
        return np.stack([(la.expm(L * t) @ state).reshape(rho.shape, order="F") for t in times])
    augmented = np.zeros((len(L) + 1, len(L) + 1), complex)
    augmented[:-1, :-1] = L
    for i, value in weights:
        augmented[-1, i * (len(rho) + 1)] += value
    return np.array([(la.expm(augmented * t) @ np.r_[state, 0])[-1].real for t in times])


def states(n=2):
    a = np.zeros((n, n), complex)
    a[0, 0] = 1
    b = np.zeros_like(a)
    b[:2, :2] = [[0.4, 0.1 + 0.15j], [0.1 - 0.15j, 0.6]]
    if n == 3:
        b *= 0.7
        b[2, 2] = 0.3
    return np.stack((a, b))


@pytest.mark.parametrize("n", [2, 3])
def test_density_and_sink_integrals_match_independent_exponential(n):
    prepared, H, C = model(n)
    initial = states(n)
    times = np.array([2.0, 2.03, 2.2, 2.7])
    factor = prepare_dense_lindblad_propagator(prepared, initial)
    density = factor.density_matrices(initial, times, t0=2.0)
    for i, rho in enumerate(initial):
        expected = independent(H, C, rho, times - 2.0)
        np.testing.assert_allclose(density[i], expected, atol=2e-13)
        assert np.min(np.linalg.eigvalsh(density[i])) > -1e-12
    np.testing.assert_allclose(np.trace(density, axis1=-2, axis2=-1), 1, atol=2e-13)
    for weights in [[(1, 0.5)], [(i, 1.0) for i in range(n)]]:
        photons = factor.evaluate(
            initial, times, t0=2.0, output="weighted_integral", integral_weights=weights
        )
        for i, rho in enumerate(initial):
            np.testing.assert_allclose(
                photons[i, :, 0], independent(H, C, rho, times - 2.0, weights), atol=2e-13
            )
    if n == 3:
        assert factor.stats["sink_count"] == 1
        with pytest.raises(ValueError, match="outside this reduced"):
            coherent_sink = initial.copy()
            coherent_sink[0, 0, 2] = coherent_sink[0, 2, 0] = 0.1
            factor.evaluate(coherent_sink, times)
        full = prepare_dense_lindblad_propagator(prepared, reduce=False)
        rho = np.ones((3, 3), complex) / 3
        np.testing.assert_allclose(
            full.density_matrices(rho[None], times - 2.0)[0],
            independent(H, C, rho, times - 2.0),
            atol=2e-13,
        )


@pytest.mark.parametrize("n", [2, 3])
@pytest.mark.parametrize("reduce", [False, True])
@pytest.mark.parametrize("nt", [0, 1, 33, 65])
def test_batched_density_across_time_chunks(n, reduce, nt, monkeypatch):
    prepared, H, C = model(n)
    initial = states(n)
    factor = prepare_dense_lindblad_propagator(prepared, initial, reduce=reduce)
    if n == 3 and not reduce:
        # Full preparation permits initial coherences involving a dark sink.
        psi = np.array([1, 1j, -1], complex) / np.sqrt(3)
        initial = np.concatenate((initial, np.outer(psi, psi.conj())[None]))
    original_solve = la.lu_solve
    solves = []

    def counted_solve(*args, **kwargs):
        solves.append(1)
        return original_solve(*args, **kwargs)

    monkeypatch.setattr(la, "lu_solve", counted_solve)
    times = np.linspace(2.0, 2.7, nt)
    density = factor.density_matrices(initial, times, t0=2.0)
    assert density.shape == (len(initial), nt, n, n)
    assert density.dtype == np.complex128
    assert len(solves) == 1
    if nt:
        for i, rho in enumerate(initial):
            np.testing.assert_allclose(density[i], independent(H, C, rho, times - 2.0), atol=3e-13)
        np.testing.assert_allclose(np.trace(density, axis1=-2, axis2=-1), 1, atol=3e-13)


@pytest.mark.parametrize("n", [1, 3])
def test_sink_only_density_and_empty_inputs(n):
    zero = prepare_lindblad_problem(
        SimpleNamespace(H_symbolic=smp.zeros(n), C_array=np.zeros((0, n, n))), {}
    )
    initial = np.eye(n)[None] / n
    factor = prepare_dense_lindblad_propagator(zero, initial)
    assert len(factor.w) == 0
    for times in [[], [0.0], np.linspace(0.0, 1.0, 65)]:
        answer = factor.density_matrices(initial, times)
        expected = np.broadcast_to(initial[:, None], (1, len(times), n, n))
        np.testing.assert_array_equal(answer, expected)
    # Empty initial batches remain invalid, as in the other dense APIs.
    for empty in [np.empty((0, n, n)), np.empty((0, n * n))]:
        with pytest.raises(ValueError):
            factor.density_matrices(empty, [0.0])


def test_density_unpack_across_batch_chunks():
    prepared, H, C = model(2)
    initial = states(2)[1:]
    factor = prepare_dense_lindblad_propagator(prepared, initial)
    times = np.linspace(0.0, 0.7, 2051)
    density = factor.density_matrices(initial, times)
    # Straddle the bounded unpacking chunk boundary and check complex signs.
    indices = [0, 2047, 2048, 2050]
    np.testing.assert_allclose(
        density[0, indices], independent(H, C, initial[0], times[indices]), atol=3e-13
    )


def test_single_outputs_and_ode_agreement():
    prepared, _, _ = model()
    rho = states()[1]
    times = [0.0, 0.1, 0.7]
    dense = solve_lindblad(
        prepared, rho, (0.0, 0.7), solver="dense_eig", saveat=times, collect_stats=True
    )
    ode = solve_lindblad(
        prepared, rho, (0.0, 0.7), saveat=times, abstol=1e-12, reltol=1e-10, dt=1e-3
    )
    np.testing.assert_allclose(dense.density_matrices(), ode.density_matrices(), atol=2e-10)
    selected = solve_lindblad(
        prepared,
        rho,
        (0.0, 0.7),
        solver="dense_eig",
        saveat=times,
        output="selected",
        output_indices=[(0, 1), (1, 0), (0, 0)],
    )
    np.testing.assert_allclose(
        selected.values, dense.density_matrices()[:, [0, 1, 0], [1, 0, 0]], atol=1e-13
    )
    for when in ["saveat", "final"]:
        photons = solve_lindblad(
            prepared,
            rho,
            (0.0, 0.7),
            solver="dense_eig",
            saveat=times,
            output="photon_integral",
            integral_weights=[(1, 0.3)],
            output_when=when,
        )
        assert np.asarray(photons.values).shape == ((3,) if when == "saveat" else ())
    final = solve_lindblad(
        prepared, rho, (0.0, 0.7), solver="dense_eig", output="full", output_when="final"
    )
    np.testing.assert_allclose(final.packed_y[0], dense.packed_y[-1])
    assert dense.solver_stats["factorization_count"] == 1


def test_grouped_initial_states_parameter_snapshot_and_grid_order():
    prepared, H, C = model()
    initial = states()
    before = repr(prepared.parameter_graph)
    result = initial_condition_scan(
        prepared, initial, (0.0, 0.7), solver="dense_eig", collect_stats=True
    )
    assert result.solver_stats["factorization_count"] == 1
    assert result.values.shape == (2, 2)
    grid = grid_scan(
        prepared,
        None,
        (0.0, 0.7),
        rho0_batch=initial,
        scan={"omega": [1.2, 0.7], "delta": [0.4, -0.2]},
        solver="dense_eig",
        output="full",
        output_when="saveat",
        saveat=[0.0, 0.7],
        parallel=False,
        collect_stats=True,
    )
    assert grid.values.shape == (8, 2, 4)
    assert grid.solver_stats["factorization_count"] == 4
    assert grid.metadata["grid_shape"] == (2, 2)
    assert grid.metadata["initial_condition_count"] == 2
    assert repr(prepared.parameter_graph) == before
    for point, (omega, delta) in enumerate([(1.2, 0.4), (1.2, -0.2), (0.7, 0.4), (0.7, -0.2)]):
        for i, rho in enumerate(initial):
            expected = independent(H, C, rho, [0.7], omega=omega, delta=delta)[0]
            np.testing.assert_allclose(
                prepared.layout.unpack(grid.values[point * 2 + i, -1]), expected, atol=2e-13
            )
    scanned = parameter_scan(
        prepared,
        initial[0],
        (0.0, 0.7),
        parameter_slots=["omega"],
        parameter_batch=np.array([[1.2], [1.2], [0.7]]),
        solver="dense_eig",
        parallel=False,
        collect_stats=True,
    )
    assert scanned.solver_stats["factorization_count"] == 2
    np.testing.assert_allclose(scanned.values[0], scanned.values[1])


def test_parallel_process_scan_matches_serial(python_path):
    prepared, _, _ = model()
    options = dict(
        scan={"omega": [1.2, 0.7], "delta": [0.4, -0.2]},
        solver="dense_eig",
        output="photon_integral",
        integral_weights=[(1, 0.3)],
        output_when="saveat",
        saveat=[0.0, 0.7],
        collect_stats=True,
    )
    serial = grid_scan(prepared, states()[0], (0.0, 0.7), parallel=False, **options)
    parallel = grid_scan(
        prepared, states()[0], (0.0, 0.7), threads=2, profile_startup=True, **options
    )
    np.testing.assert_allclose(serial.values, parallel.values, atol=2e-13)
    assert parallel.solver_stats["workers"] == 2
    assert parallel.solver_stats["evaluator_count"] == 2
    assert parallel.solver_stats["worker_startup_seconds"] > 0
    assert parallel.solver_stats["steady_state_seconds"] > 0
    normal = grid_scan(prepared, states()[0], (0.0, 0.7), threads=2, **options)
    np.testing.assert_allclose(serial.values, normal.values, atol=2e-13)
    assert normal.solver_stats["worker_startup_seconds"] is None
    assert normal.solver_stats["steady_state_seconds"] is None
    assert not normal.solver_stats["startup_synchronized"]


def test_serial_scan_reuses_plan_and_evaluator(monkeypatch, python_path):
    import centrex_tlf.centrex_tlf_rust as rust

    prepared, _, _ = model()
    create = rust.create_lindblad_rhs_evaluator_py
    calls = []

    def counted(*args):
        calls.append(True)
        return create(*args)

    def no_rebuild(*args):
        raise AssertionError("must reuse the prepared Rust plan")

    monkeypatch.setattr(rust, "create_lindblad_rhs_evaluator_py", counted)
    monkeypatch.setattr(rust, "prepare_lindblad_problem_py", no_rebuild)
    result = grid_scan(
        prepared,
        states()[0],
        (0.0, 0.7),
        scan={"omega": [1.2, 0.7, 1.8], "delta": [0.4, -0.2]},
        solver="dense_eig",
        parallel=False,
        collect_stats=True,
    )
    assert len(calls) == 1
    assert result.solver_stats["factorization_count"] == 6
    assert result.solver_stats["evaluator_count"] == 1


def test_native_override_cache_invalidation_and_reset():
    import centrex_tlf.centrex_tlf_rust as rust

    prepared, _, _ = model(parameters=dict(drive=1.2, omega="drive", delta=0.4))
    evaluator = rust.create_lindblad_rhs_evaluator_py(prepared.rust_plan, "expanded_sparse")
    packed = prepared.layout.pack(states()[1])
    baseline_graph = repr(prepared.parameter_graph)
    baseline = evaluator.rhs_packed_py(packed, 0.0).copy()
    slot = prepared.parameter_graph["slot_names"].index("drive")
    for value in [0.7, 1.8, 0.0, 1.2]:
        evaluator.set_scalar_parameter_overrides_py([slot], np.array([value], complex))
        expected, _, _ = model(parameters=dict(drive=value, omega="drive", delta=0.4))
        reference = rust.create_lindblad_rhs_evaluator_py(expected.rust_plan, "expanded_sparse")
        # RHS calls warm the static coefficient cache before the next update.
        np.testing.assert_allclose(
            evaluator.rhs_packed_py(packed, 0.2), reference.rhs_packed_py(packed, 0.2), atol=1e-14
        )
        for candidate, oracle in zip(
            evaluator.jacobian_packed_sparse_py(0.0, 0.0, "analytic"),
            reference.jacobian_packed_sparse_py(0.0, 0.0, "analytic"),
            strict=True,
        ):
            np.testing.assert_array_equal(candidate, oracle)
    evaluator.set_scalar_parameter_overrides_py([], np.array([], complex))
    np.testing.assert_array_equal(evaluator.rhs_packed_py(packed, 0.0), baseline)
    for slots, values in [([slot], []), ([100], [1]), ([slot, slot], [1, 2]), ([slot], [np.nan])]:
        with pytest.raises(ValueError):
            evaluator.set_scalar_parameter_overrides_py(slots, np.array(values, complex))
        np.testing.assert_array_equal(evaluator.rhs_packed_py(packed, 0.0), baseline)
    assert repr(prepared.parameter_graph) == baseline_graph


@pytest.mark.parametrize(
    "parameters",
    [dict(omega="sin(t)", delta=0.4), dict(amplitude="sin(t)", omega="amplitude", delta=0.4)],
)
def test_rejects_direct_and_indirect_time_dependence(parameters):
    prepared, _, _ = model(parameters=parameters)
    with pytest.raises(ValueError, match="time-independent"):
        solve_lindblad(prepared, states()[0], (0.0, 0.7), solver="dense_eig")
    with pytest.raises(ValueError, match="time-independent"):
        grid_scan(prepared, states()[0], (0.0, 0.7), scan={"delta": [0.0]}, solver="dense_eig")


def test_explicit_time_in_hamiltonian_rejected():
    H = smp.Matrix([[0, smp.sin(smp.Symbol("t"))], [smp.sin(smp.Symbol("t")), 0]])
    prepared = prepare_lindblad_problem(
        SimpleNamespace(H_symbolic=H, C_array=np.zeros((0, 2, 2))), {}
    )
    with pytest.raises(ValueError, match="time-independent"):
        prepare_dense_lindblad_propagator(prepared)


def test_zero_generator_and_defective_generator():
    H = smp.zeros(3)
    zero = prepare_lindblad_problem(SimpleNamespace(H_symbolic=H, C_array=np.zeros((0, 3, 3))), {})
    rho = np.eye(3) / 3
    factor = prepare_dense_lindblad_propagator(zero, rho[None])
    np.testing.assert_allclose(
        factor.density_matrices(rho[None], [0.0, 1.0])[0], np.stack([rho, rho])
    )
    integrals = factor.evaluate(
        rho[None], [0.0, 1.0], output="weighted_integral", integral_weights=[(0, 1)]
    )
    np.testing.assert_allclose(integrals[0, :, 0], [0, 1 / 3])
    C = np.zeros((2, 3, 3))
    C[0, 0, 1] = C[1, 1, 2] = 1
    defective = prepare_lindblad_problem(SimpleNamespace(H_symbolic=H, C_array=C), {})
    rho = np.diag([0.0, 0.0, 1.0])[None]
    with pytest.raises(ValueError, match="singular or ill-conditioned"):
        prepare_dense_lindblad_propagator(defective, rho)


@pytest.mark.parametrize(
    "options",
    [
        dict(stop_event=object()),
        dict(integral_method="sampled"),
        dict(saveat=[-0.1], output_when="saveat"),
        dict(evolution_device="wrong"),
        dict(threads=0),
    ],
)
def test_invalid_options_fail_before_work(options):
    prepared, _, _ = model()
    with pytest.raises(ValueError):
        solve_lindblad_batch(prepared, states(), (0.0, 0.7), solver="dense_eig", **options)


def test_optional_gpu_and_missing_dependency(monkeypatch):
    import builtins

    from centrex_tlf.lindblad import dense

    original = builtins.__import__

    def missing(name, *args, **kwargs):
        if name == "torch":
            raise ImportError("missing torch")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", missing)
    with pytest.raises(ImportError, match="optional PyTorch"):
        dense._torch_device("cuda")


def test_cuda_projection_agrees_with_cpu():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    prepared, _, _ = model(3)
    options = dict(
        rho0_batch=states(3),
        scan={"omega": [1.2, 0.7], "delta": [0.4]},
        solver="dense_eig",
        output="photon_integral",
        integral_weights=[(1, 0.5), (2, 0.1)],
        output_when="saveat",
        saveat=[0.0, 0.03, 0.7],
        parallel=False,
    )
    cpu = grid_scan(prepared, None, (0.0, 0.7), **options)
    gpu = grid_scan(
        prepared, None, (0.0, 0.7), evolution_device="cuda", gpu_batch_size=2, **options
    )
    np.testing.assert_allclose(cpu.values, gpu.values, atol=2e-13)
    options["parallel"] = True
    with DenseLindbladSession(prepared, threads=2) as session:
        for device in ["cpu", "cuda", "cuda"]:
            reused = grid_scan(
                prepared,
                None,
                (0.0, 0.7),
                evolution_device=device,
                dense_session=session,
                gpu_batch_size=2,
                **options,
            )
            np.testing.assert_allclose(cpu.values, reused.values, atol=2e-13)


def test_grid_shared_initial_states_and_duplicate_parameters():
    prepared, _, _ = model()
    rows = states()
    axis = [0.3, -0.7, 0.3]
    common = dict(solver="dense_eig", output="full", parallel=False, collect_stats=True)
    result = grid_scan(prepared, None, (0.0, 0.7), scan={"delta": axis}, rho0_batch=rows, **common)
    ref = solve_lindblad_batch(
        prepared,
        np.tile(rows, (len(axis), 1, 1)),
        (0.0, 0.7),
        parameter_slots=["delta"],
        parameter_batch=np.repeat(axis, len(rows))[:, None],
        **common,
    )
    np.testing.assert_allclose(result.values, ref.values, atol=1e-13)
    np.testing.assert_array_equal(result.parameter_values, ref.parameter_values)
    assert result.trajectory_count == len(axis) * len(rows)
    assert result.solver_stats["factorization_count"] == 2


STACK_OUTPUTS = [
    dict(output="full"),
    dict(output="populations"),
    dict(output="selected", output_indices=[(1, 0), (0, 2), (2, 2)]),
    dict(output="weighted_integral", integral_weights=[(1, 0.5), (2, 0.1)]),
    dict(output="weighted_rate", integral_weights=[(1, 0.5)]),
]


@pytest.mark.parametrize("options", STACK_OUTPUTS, ids=lambda o: o["output"])
@pytest.mark.parametrize("levels", [3, 4])
def test_stacked_points_match_single_points(options, levels, monkeypatch, python_path):
    from centrex_tlf.lindblad import dense

    prepared, _, _ = model(levels)
    # Zero drive and zero detuning have their own sparsity patterns.
    scan = dict(omega=[0.0, 0.3, 1.1], delta=np.linspace(-1.0, 1.0, 9))
    kwargs = dict(
        scan=scan,
        rho0_batch=states(levels),
        solver="dense_eig",
        output_when="saveat",
        saveat=np.linspace(0.2, 1.7, 5),
        parallel=False,
        collect_stats=True,
        **options,
    )
    stacked = grid_scan(prepared, None, (0.2, 1.7), **kwargs)
    monkeypatch.setattr(dense, "_STACK_DIMENSION", 0)
    single = grid_scan(prepared, None, (0.2, 1.7), **kwargs)
    np.testing.assert_allclose(stacked.values, single.values, rtol=0, atol=1e-13)
    used = [s.get("stacked_points", 0) for s in stacked.solver_stats["factorizations"]]
    assert max(used) > 1
    assert not any("stacked_points" in s for s in single.solver_stats["factorizations"])
    for a, b in zip(
        stacked.solver_stats["factorizations"],
        single.solver_stats["factorizations"],
        strict=True,
    ):
        assert a["active_dimension"] == b["active_dimension"]
        assert a["sink_count"] == b["sink_count"]


def test_stacked_points_with_their_own_initial_states(monkeypatch, python_path):
    from centrex_tlf.lindblad import dense

    prepared, _, _ = model(3)
    initial = np.concatenate([states(3)] * 5)
    deltas = np.linspace(-0.5, 0.5, len(initial))[:, None]
    kwargs = dict(
        parameter_slots=["delta"],
        parameter_batch=deltas,
        solver="dense_eig",
        output="full",
        parallel=False,
    )
    stacked = solve_lindblad_batch(prepared, initial, (0.0, 0.9), **kwargs)
    monkeypatch.setattr(dense, "_STACK_DIMENSION", 0)
    single = solve_lindblad_batch(prepared, initial, (0.0, 0.9), **kwargs)
    np.testing.assert_allclose(stacked.values, single.values, rtol=0, atol=1e-13)


def test_stack_leaves_failed_points_to_the_single_point_checks(monkeypatch, python_path):
    from centrex_tlf.lindblad import dense

    prepared, _, _ = model(3)
    kwargs = dict(scan=dict(delta=np.linspace(0.1, 1.0, 6)), solver="dense_eig", parallel=False)
    expected = grid_scan(prepared, states(3)[0], (0.0, 0.9), **kwargs)
    solve, work, fallback = dense._solve_stack, dense._work, []

    def corrupt(*args):
        out, rcond, residual, failed, selected = solve(*args)
        out[2], failed[2] = np.nan, True
        return out, rcond, residual, failed, selected

    monkeypatch.setattr(dense, "_solve_stack", corrupt)
    monkeypatch.setattr(dense, "_work", lambda *a: fallback.append(a[1]) or work(*a))
    got = grid_scan(prepared, states(3)[0], (0.0, 0.9), **kwargs)
    assert len(fallback) == 1
    np.testing.assert_allclose(got.values, expected.values, rtol=0, atol=1e-13)


@pytest.mark.parametrize("native", [True, False])
def test_defective_generator_is_rejected_in_a_scan(native, monkeypatch):
    from centrex_tlf.lindblad import dense

    monkeypatch.setattr(dense, "_NATIVE", native)
    a = smp.Symbol("a", real=True)
    C = np.zeros((2, 3, 3))
    C[0, 0, 1] = C[1, 1, 2] = 1
    defective = prepare_lindblad_problem(
        SimpleNamespace(H_symbolic=smp.diag(0, a, 0), C_array=C), dict(a=0.5)
    )
    with pytest.raises(ValueError, match="singular or ill-conditioned"):
        grid_scan(
            defective,
            np.diag([0.0, 0.0, 1.0]),
            (0.0, 1.0),
            scan=dict(a=[0.1, 0.2, 0.3]),
            solver="dense_eig",
            parallel=False,
        )


def test_native_solver_is_available():
    """Without this the scans would quietly use the slower Python path."""
    from centrex_tlf.lindblad import dense

    assert dense._lapack_addresses() is not None
    assert dense._native_solver() is not None


@pytest.mark.parametrize("options", STACK_OUTPUTS, ids=lambda o: o["output"])
@pytest.mark.parametrize("levels", [3, 4])
@pytest.mark.parametrize("when", ["saveat", "final"])
def test_native_grid_matches_python_path(options, levels, when, monkeypatch):
    from centrex_tlf.lindblad import dense

    if options["output"] == "weighted_rate" and when == "final":
        pytest.skip("rates need saveat")
    prepared, _, _ = model(levels)
    kwargs = dict(
        # Repeated points, and zeros that change the sparsity pattern.
        scan=dict(omega=[0.0, 0.3, 1.1, 0.3], delta=np.linspace(-1.0, 1.0, 5)),
        rho0_batch=states(levels),
        solver="dense_eig",
        output_when=when,
        saveat=np.linspace(0.2, 1.7, 5) if when == "saveat" else None,
        collect_stats=True,
        **options,
    )
    native = grid_scan(prepared, None, (0.2, 1.7), threads=3, **kwargs)
    monkeypatch.setattr(dense, "_NATIVE", False)
    monkeypatch.setattr(dense, "_STACK_DIMENSION", 0)
    python = grid_scan(prepared, None, (0.2, 1.7), parallel=False, **kwargs)
    assert native.solver_stats["backend"] == "rust"
    assert python.solver_stats["backend"] == "python"
    assert native.solver_stats["workers"] == 3
    assert native.values.shape == python.values.shape
    assert native.values.dtype == python.values.dtype
    np.testing.assert_allclose(native.values, python.values, rtol=0, atol=1e-13)
    np.testing.assert_array_equal(native.parameter_values, python.parameter_values)
    pairs = zip(
        native.solver_stats["factorizations"], python.solver_stats["factorizations"], strict=True
    )
    for a, b in pairs:
        assert a["active_dimension"] == b["active_dimension"]
        assert a["sink_count"] == b["sink_count"]
        assert a["eigenbasis_residual"] < 1e-13
        assert a["reciprocal_condition"] == pytest.approx(b["reciprocal_condition"], rel=1e-6)


@pytest.mark.parametrize("options", STACK_OUTPUTS[:4], ids=lambda o: o["output"])
def test_native_batch_matches_python_path(options, monkeypatch):
    from centrex_tlf.lindblad import dense

    prepared, _, _ = model(3)
    initial = np.concatenate([states(3)] * 4)
    # Interleaved duplicates: rows are grouped per point and must be put back.
    deltas = np.array([0.5, -0.2, 0.1, 0.5, 0.0, -0.2, 0.5, 0.3])[:, None]
    kwargs = dict(parameter_slots=["delta"], parameter_batch=deltas, solver="dense_eig", **options)
    native = solve_lindblad_batch(prepared, initial, (0.0, 0.9), collect_stats=True, **kwargs)
    assert native.solver_stats["backend"] == "rust"
    assert native.solver_stats["factorization_count"] == 5
    monkeypatch.setattr(dense, "_NATIVE", False)
    python = solve_lindblad_batch(prepared, initial, (0.0, 0.9), parallel=False, **kwargs)
    np.testing.assert_allclose(native.values, python.values, rtol=0, atol=1e-13)


def test_native_point_that_fails_a_check_uses_the_python_path(monkeypatch):
    from centrex_tlf.lindblad import dense

    prepared, _, _ = model(3)
    initial = np.concatenate([states(3)] * 2)
    selected = dict(output="selected", output_indices=[(1, 0), (0, 2)])
    batch = dict(
        parameter_slots=["delta"],
        parameter_batch=np.array([0.1, 0.4, 0.1, 0.7])[:, None],
        solver="dense_eig",
        collect_stats=True,
        **selected,
    )
    scan = dict(
        scan=dict(delta=[0.1, 0.4, 0.7]), solver="dense_eig", rho0_batch=initial, **selected
    )
    expected = (
        solve_lindblad_batch(prepared, initial, (0.0, 0.9), **batch).values,
        grid_scan(prepared, None, (0.0, 0.9), **scan).values,
    )
    solver = dense._native_solver()

    def corrupt(*args):
        flat, numbers, failed = solver(*args)
        flat.reshape(-1)[:] = np.nan
        return flat, numbers, [True] * len(failed)

    monkeypatch.setattr(dense, "_native_solver", lambda: corrupt)
    got = solve_lindblad_batch(prepared, initial, (0.0, 0.9), **batch)
    np.testing.assert_allclose(got.values, expected[0], rtol=0, atol=1e-13)
    assert all(s["active_dimension"] > 0 for s in got.solver_stats["factorizations"])
    got = grid_scan(prepared, None, (0.0, 0.9), **scan)
    np.testing.assert_allclose(got.values, expected[1], rtol=0, atol=1e-13)


def test_native_long_output_is_chunked_consistently():
    """More modes times samples than one chunk holds."""
    prepared, _, _ = model(4)
    initial = np.concatenate([states(4)] * 50)
    times = np.linspace(0.0, 1.5, 3001)
    options = dict(scan=dict(delta=[0.3]), solver="dense_eig", output="populations")
    many = grid_scan(
        prepared,
        None,
        (0.0, 1.5),
        rho0_batch=initial,
        output_when="saveat",
        saveat=times,
        **options,
    )
    one = grid_scan(prepared, None, (0.0, 1.5), rho0_batch=states(4), **options)
    np.testing.assert_allclose(many.values[:2, -1], one.values, rtol=0, atol=1e-13)
    np.testing.assert_allclose(many.values, np.tile(many.values[:2], (50, 1, 1)), atol=1e-13)


def test_native_time_chunks_match_single_samples():
    prepared, _, _ = model(4)
    times = np.linspace(0.0, 2.0, 500_001)
    pick = [0, 1, 270_000, 499_999, 500_000]
    options = dict(
        scan=dict(delta=[0.3]),
        solver="dense_eig",
        output="weighted_integral",
        integral_weights=[(1, 0.5), (3, 0.1)],
        output_when="saveat",
        collect_stats=True,
    )
    many = grid_scan(prepared, states(4)[0], (0.0, 2.0), saveat=times, **options)
    active = many.solver_stats["factorizations"][0]["active_dimension"]
    assert active * len(times) > 1_000_000  # MODE_VALUES in dense.rs
    few = grid_scan(prepared, states(4)[0], (0.0, 2.0), saveat=times[pick], **options)
    np.testing.assert_allclose(many.values[:, pick], few.values, rtol=0, atol=1e-13)


@pytest.mark.parametrize("spacing", ["even", "uneven"])
@pytest.mark.parametrize("output", ["populations", "weighted_integral"])
def test_native_time_table_matches_independent_exponential(output, spacing):
    # Even save times advance each exponential by multiplication, restarting every
    # 32 points; 131 times cross several restarts and end between two of them.
    prepared, H, C = model(3)
    rho = states(3)[0]
    times = np.linspace(0.05, 6.0, 131)
    if spacing == "uneven":
        times = 6.0 * np.linspace(0.05, 1.0, 131) ** 1.7
    weights = [(1, 0.5)] if output == "weighted_integral" else None
    kwargs = {"integral_weights": weights} if weights else {}
    answer = grid_scan(
        prepared,
        None,
        (0.0, 6.0),
        scan={"delta": [0.8, -0.2]},
        rho0_batch=rho[None],
        solver="dense_eig",
        output=output,
        output_when="saveat",
        saveat=times,
        **kwargs,
    )
    for point, delta in enumerate([0.8, -0.2]):
        expected = np.asarray(independent(H, C, rho, times, weights, delta=delta))
        if weights:
            actual = answer.values[point, :, 0]
        else:
            actual, expected = answer.values[point], np.einsum("tii->ti", expected).real
        np.testing.assert_allclose(actual, expected, atol=1e-12)
