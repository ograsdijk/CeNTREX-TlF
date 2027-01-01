from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt
import scipy.sparse
from scipy.integrate import solve_ivp

from ._density_support import validate_density_reduction
from ._solver_common import _normalize_saveat, _solver_stats_dict
from .events import normalize_stop_event, scipy_event_function
from .integral_output import (
    FULL_AND_INTEGRAL_OUTPUT,
    INTEGRAL_OUTPUTS,
    INTEGRAL_RATE_OUTPUTS,
    cumulative_trapezoid_at,
    normalize_integral_saveat,
)
from .plan_static import (
    DEFAULT_CPU_EXECUTION_MODE,
    STRUCTURED_SPARSE_DENSE_MODES,
    PreparedLindbladProblem,
    prepare_lindblad_problem,
)
from .reference_dense import reference_rhs, structured_rhs

__all__ = [
    "LindbladMatrixResult",
    "LindbladObservableResult",
    "LindbladResult",
    "prepare_lindblad_problem",
    "solve_lindblad",
]


@dataclass
class LindbladResult:
    t: npt.NDArray[np.float64]
    packed_y: npt.NDArray[np.float64]
    layout: Any
    solver_stats: dict[str, Any] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def density_matrices(self) -> npt.NDArray[np.complex128]:
        return self.layout.unpack_batch(self.packed_y)

    def populations(self) -> npt.NDArray[np.float64]:
        matrices = self.density_matrices()
        return np.real(np.diagonal(matrices, axis1=1, axis2=2))


@dataclass
class LindbladMatrixResult:
    t: npt.NDArray[np.float64]
    matrix_y: npt.NDArray[np.complex128]
    layout: Any
    solver_stats: dict[str, Any] | None = None
    _packed_cache: npt.NDArray[np.float64] | None = None

    @property
    def packed_y(self) -> npt.NDArray[np.float64]:
        if self._packed_cache is None:
            self._packed_cache = _pack_matrix_snapshots(self.layout, self.matrix_y)
        return self._packed_cache

    def density_matrices(self) -> npt.NDArray[np.complex128]:
        return self.matrix_y

    def populations(self) -> npt.NDArray[np.float64]:
        return np.real(np.diagonal(self.matrix_y, axis1=1, axis2=2))


@dataclass
class LindbladObservableResult:
    t: npt.NDArray[np.float64]
    values: npt.NDArray[Any]
    output: str
    output_indices: Any | None = None
    solver_stats: dict[str, Any] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


def _assert_dense_output_available(
    saveat: None | np.ndarray,
    t_span: tuple[float, float],
    output_when: str,
    dense_output: bool,
) -> None:
    if dense_output or output_when != "saveat" or saveat is None:
        return
    interior = saveat[(saveat != t_span[0]) & (saveat != t_span[1])]
    if interior.size:
        raise ValueError("dense_output=False cannot be used with interior saveat points")


def _append_scipy_event_point(
    times: np.ndarray,
    states: np.ndarray,
    solution: Any,
) -> tuple[np.ndarray, np.ndarray]:
    if not getattr(solution, "t_events", None) or len(solution.t_events[0]) == 0:
        return times, states
    event_time = float(solution.t_events[0][0])
    event_state = np.asarray(solution.y_events[0][0], dtype=states.dtype)
    if times.size > 0 and np.isclose(times[-1], event_time):
        states[-1] = event_state
        return times, states
    keep = times < event_time
    times = np.concatenate((times[keep], np.array([event_time], dtype=np.float64)))
    states = np.concatenate((states[keep], event_state.reshape(1, -1)), axis=0)
    return times, states


def _scipy_event_stats(event_spec: dict[str, Any] | None, solution: Any) -> dict[str, Any] | None:
    if event_spec is None:
        return None
    triggered = bool(getattr(solution, "t_events", None) and len(solution.t_events[0]) > 0)
    stats: dict[str, Any] = {"event_triggered": bool(triggered)}
    if triggered:
        stats["event_time"] = float(solution.t_events[0][0])
        stats["event_index"] = 0
        stats["event_name"] = event_spec.get("name", "event") if event_spec is not None else "event"
    return stats


def _solve_python_reference(
    prepared: PreparedLindbladProblem,
    packed_rho0: np.ndarray,
    t_span: tuple[float, float],
    *,
    execution_mode: str,
    method: str,
    abstol: float,
    reltol: float,
    dt: float,
    saveat: None | np.ndarray,
    save_start: bool,
    maxiters: int,
    event_spec: dict[str, Any] | None,
) -> LindbladResult:
    rhs = reference_rhs if execution_mode == "reference" else structured_rhs
    event = scipy_event_function(event_spec, packed_layout=prepared.layout)
    solution = solve_ivp(
        lambda t, y: rhs(prepared, y, t),
        t_span=t_span,
        y0=packed_rho0,
        method=method,
        atol=abstol,
        rtol=reltol,
        first_step=dt,
        t_eval=saveat,
        max_step=np.inf,
        events=event,
    )
    if not solution.success:
        raise RuntimeError(solution.message)
    packed = np.asarray(solution.y.T, dtype=np.float64)
    times = np.asarray(solution.t, dtype=np.float64)
    times, packed = _append_scipy_event_point(times, packed, solution)
    if saveat is None and not save_start and times.size > 0 and times[0] == t_span[0]:
        times = times[1:]
        packed = packed[1:]
    if packed.shape[0] > maxiters + 1:
        raise RuntimeError("python reference solver exceeded maxiters budget")
    return LindbladResult(
        t=times,
        packed_y=packed,
        layout=prepared.layout,
        solver_stats=_scipy_event_stats(event_spec, solution),
    )


def _pack_matrix_snapshots(layout: Any, matrices: np.ndarray) -> np.ndarray:
    return layout.pack_batch(matrices)


def _flatten_complex_matrix_state(rho: np.ndarray) -> np.ndarray:
    return np.asarray(rho, dtype=np.complex128).reshape(-1)


def _complex_to_split_real(flat_state: np.ndarray) -> np.ndarray:
    flat = np.asarray(flat_state, dtype=np.complex128).reshape(-1)
    return np.concatenate((flat.real, flat.imag)).astype(np.float64, copy=False)


def _split_real_to_complex(split_state: np.ndarray) -> np.ndarray:
    split = np.asarray(split_state, dtype=np.float64).reshape(-1)
    if split.size % 2 != 0:
        raise ValueError("split-real state length must be even")
    n = split.size // 2
    return split[:n] + 1j * split[n:]


def _expression_uses_time(payload: dict[str, Any]) -> bool:
    return any(int(instr["op"]) == 4 for instr in payload["instructions"])


def _plan_is_time_dependent(prepared: PreparedLindbladProblem) -> bool:
    for compound in prepared.parameter_graph.get("compounds", []):
        if _expression_uses_time(compound["expression"]):
            return True
    hamiltonian_plan = prepared.hamiltonian_plan
    kind = hamiltonian_plan.get("kind", "entrywise")
    if kind == "decomposed":
        return any(
            _expression_uses_time(coefficient["expression"])
            for coefficient in hamiltonian_plan.get("coefficients", [])
        )
    for temp in hamiltonian_plan.get("temps", []):
        if _expression_uses_time(temp):
            return True
    return any(
        _expression_uses_time(entry["expression"]) for entry in hamiltonian_plan.get("entries", [])
    )


def _solve_scipy_with_rust_matrix_rhs(
    prepared: PreparedLindbladProblem,
    rho0: np.ndarray,
    t_span: tuple[float, float],
    *,
    execution_mode: str,
    use_split_input_rhs: bool,
    abstol: float,
    reltol: float,
    dt: float,
    saveat: None | np.ndarray,
    save_start: bool,
    maxiters: int,
    event_spec: dict[str, Any] | None,
) -> LindbladMatrixResult:
    from ..centrex_tlf_rust import create_lindblad_rhs_evaluator_py

    if prepared.rust_plan is None:
        raise RuntimeError("rust plan is required for the Rust SciPy solver path")
    evaluator = create_lindblad_rhs_evaluator_py(
        prepared.rust_plan,
        execution_mode,
        use_split_input_rhs,
    )
    y0 = _flatten_complex_matrix_state(rho0)
    event = scipy_event_function(event_spec, packed_layout=prepared.layout, matrix_state=True)
    solution = solve_ivp(
        lambda t, y: np.asarray(evaluator.rhs_matrix_py(y, t), dtype=np.complex128),
        t_span=t_span,
        y0=y0,
        method="RK45",
        atol=abstol,
        rtol=reltol,
        first_step=dt,
        t_eval=saveat,
        max_step=np.inf,
        events=event,
    )
    if not solution.success:
        raise RuntimeError(solution.message)
    times = np.asarray(solution.t, dtype=np.float64)
    flat_states = np.asarray(solution.y.T, dtype=np.complex128)
    times, flat_states = _append_scipy_event_point(times, flat_states, solution)
    if saveat is None and not save_start and times.size > 0 and times[0] == t_span[0]:
        times = times[1:]
        flat_states = flat_states[1:]
    if flat_states.shape[0] > maxiters + 1:
        raise RuntimeError("scipy rust solver exceeded maxiters budget")
    matrices = flat_states.reshape((-1, prepared.layout.n, prepared.layout.n))
    return LindbladMatrixResult(
        t=times,
        matrix_y=matrices,
        layout=prepared.layout,
        solver_stats=_scipy_event_stats(event_spec, solution),
    )


def _solve_scipy_with_rust_packed_rhs(
    prepared: PreparedLindbladProblem,
    packed_rho0: np.ndarray,
    t_span: tuple[float, float],
    *,
    execution_mode: str,
    use_split_input_rhs: bool,
    method: str,
    abstol: float,
    reltol: float,
    dt: float,
    saveat: None | np.ndarray,
    save_start: bool,
    maxiters: int,
    jacobian: str,
    jacobian_format: str,
    event_spec: dict[str, Any] | None,
) -> LindbladResult:
    from ..centrex_tlf_rust import create_lindblad_rhs_evaluator_py

    if prepared.rust_plan is None:
        raise RuntimeError("rust plan is required for the Rust SciPy solver path")
    evaluator = create_lindblad_rhs_evaluator_py(
        prepared.rust_plan,
        execution_mode,
        use_split_input_rhs,
    )
    y0 = np.asarray(packed_rho0, dtype=np.float64)
    is_time_dependent = _plan_is_time_dependent(prepared)
    jacobian_cache: scipy.sparse.csc_matrix | np.ndarray | None = None

    def rhs(t: float, y: np.ndarray) -> np.ndarray:
        return np.asarray(
            evaluator.rhs_packed_py(np.ascontiguousarray(y, dtype=np.float64), t),
            dtype=np.float64,
        )

    def build_jacobian(
        t: float, _y: np.ndarray | None = None
    ) -> scipy.sparse.csc_matrix | np.ndarray:
        nonlocal jacobian_cache
        if jacobian != "exact":
            raise RuntimeError("only jacobian='exact' is currently implemented")
        if jacobian_cache is not None and not is_time_dependent:
            return jacobian_cache
        rows, cols, values = evaluator.jacobian_packed_sparse_py(t)
        rows_arr = np.asarray(rows, dtype=np.int64)
        cols_arr = np.asarray(cols, dtype=np.int64)
        values_arr = np.asarray(values, dtype=np.float64)
        dim = y0.size
        matrix = scipy.sparse.csc_matrix((values_arr, (rows_arr, cols_arr)), shape=(dim, dim))
        if jacobian_format == "dense":
            dense = matrix.toarray()
            if not is_time_dependent:
                jacobian_cache = dense
            return dense
        if not is_time_dependent:
            jacobian_cache = matrix
        return matrix

    event = scipy_event_function(event_spec, packed_layout=prepared.layout)
    solution = solve_ivp(
        rhs,
        t_span=t_span,
        y0=y0,
        method=method,
        atol=abstol,
        rtol=reltol,
        first_step=dt,
        t_eval=saveat,
        max_step=np.inf,
        jac=build_jacobian if jacobian == "exact" else None,
        events=event,
    )
    if not solution.success:
        raise RuntimeError(solution.message)
    times = np.asarray(solution.t, dtype=np.float64)
    packed_states = np.asarray(solution.y.T, dtype=np.float64)
    times, packed_states = _append_scipy_event_point(times, packed_states, solution)
    if saveat is None and not save_start and times.size > 0 and times[0] == t_span[0]:
        times = times[1:]
        packed_states = packed_states[1:]
    if packed_states.shape[0] > maxiters + 1:
        raise RuntimeError("scipy stiff rust solver exceeded maxiters budget")
    return LindbladResult(
        t=times,
        packed_y=packed_states,
        layout=prepared.layout,
        solver_stats=_scipy_event_stats(event_spec, solution),
    )


def _solve_rust_native(
    prepared: PreparedLindbladProblem,
    packed_rho0: np.ndarray,
    t_span: tuple[float, float],
    *,
    solver: str,
    execution_mode: str,
    use_split_input_rhs: bool,
    density_reduction: str,
    abstol: float,
    reltol: float,
    dt: float,
    saveat: None | np.ndarray,
    save_start: bool,
    maxiters: int,
    collect_stats: bool,
    output: str,
    output_indices: Sequence[tuple[int, int]] | None,
    output_when: str,
    dense_output: bool,
    integral_weights: Sequence[tuple[int, float]] | None = None,
    integral_method: str = "solver",
    integral_saveat: None | float | Sequence[float] | npt.NDArray[np.floating] = None,
    event_spec: dict[str, Any] | None = None,
) -> LindbladResult | LindbladObservableResult:
    from ..centrex_tlf_rust import solve_lindblad_ode_py

    integral_outputs = INTEGRAL_OUTPUTS
    rate_outputs = {"weighted_rate", "photon_rate", "excited_population_rate"}
    mixed_outputs = {FULL_AND_INTEGRAL_OUTPUT}
    weighted_outputs = integral_outputs | rate_outputs | mixed_outputs
    sampled_integral = output in integral_outputs and integral_method == "sampled"
    effective_saveat = saveat
    effective_save_start = save_start
    final_integral = output in integral_outputs or output in mixed_outputs
    rust_output = output
    rust_output_when = output_when
    rust_integral_method = integral_method
    if sampled_integral:
        effective_saveat = normalize_integral_saveat(integral_saveat, t_span)
        effective_save_start = True
        rust_output = INTEGRAL_RATE_OUTPUTS[output]
        rust_output_when = "saveat"
        rust_integral_method = "solver"
    elif output_when == "final" and final_integral:
        # The solver-native cumulative state is independent of the user's
        # requested sampling grid. Save only the terminal point for final-only
        # output while the RK stages integrate the observable on every step.
        effective_saveat = np.array([t_span[1]], dtype=np.float64)
        effective_save_start = False
    elif output_when == "final" and not final_integral:
        effective_saveat = np.array([t_span[1]], dtype=np.float64)
        effective_save_start = False

    start = time.perf_counter()
    times, values, width, solver_stats = solve_lindblad_ode_py(
        prepared.rust_plan,
        packed_rho0,
        t_span[0],
        t_span[1],
        float(abstol),
        float(reltol),
        float(dt),
        None if effective_saveat is None else np.asarray(effective_saveat, dtype=np.float64),
        bool(effective_save_start),
        int(maxiters),
        execution_mode,
        solver,
        rust_output,
        None if output_indices is None else list(output_indices),
        rust_output_when,
        None if integral_weights is None else list(integral_weights),
        event_spec,
        bool(use_split_input_rhs),
        rust_integral_method,
        **({"density_reduction": density_reduction} if density_reduction != "auto" else {}),
    )
    elapsed = time.perf_counter() - start

    times_array = np.asarray(times, dtype=np.float64)
    if sampled_integral:
        values_array = np.asarray(values, dtype=np.float64)
        sample_rates = values_array.reshape((times_array.size, int(width)))[:, 0]
        if output_when == "saveat":
            query_times = np.asarray(saveat, dtype=np.float64)
        else:
            query_times = times_array[-1:]
        values_array = cumulative_trapezoid_at(times_array, sample_rates, query_times)
        if output_when == "saveat":
            values_array = values_array[:, np.newaxis]
        times_array = np.asarray(query_times, dtype=np.float64)
    stats_dict = (
        _solver_stats_dict(
            solver_stats,
            solver=solver,
            saved_points=times_array.size,
            elapsed_seconds=elapsed,
        )
        if collect_stats
        else None
    )
    if stats_dict is not None:
        stats_dict.setdefault("event_triggered", bool(solver_stats.get("event_triggered", False)))
        if stats_dict["event_triggered"] and event_spec is not None:
            stats_dict["event_name"] = event_spec.get("name", "event")
    if output == "full":
        return LindbladResult(
            t=times_array,
            packed_y=np.asarray(values, dtype=np.float64).reshape((times_array.size, int(width))),
            layout=prepared.layout,
            solver_stats=stats_dict,
        )
    if output in weighted_outputs:
        if not sampled_integral:
            values_array = np.asarray(values, dtype=np.float64)
        if output_when == "saveat" and times_array.size > 0 and not sampled_integral:
            values_array = values_array.reshape((times_array.size, int(width)))
        return LindbladObservableResult(
            t=times_array,
            values=values_array,
            output=output,
            output_indices=None,
            solver_stats=stats_dict,
        )
    values_array = np.asarray(
        values,
        dtype=np.float64 if output == "populations" else np.complex128,
    )
    if times_array.size > 0 and width > 0:
        values_array = values_array.reshape((times_array.size, int(width)))
        if output_when == "final":
            values_array = values_array.reshape((int(width),))
    return LindbladObservableResult(
        t=times_array,
        values=values_array,
        output=output,
        output_indices=None if output_indices is None else list(output_indices),
        solver_stats=stats_dict,
    )


def solve_lindblad(
    prepared_or_obe_system: PreparedLindbladProblem | Any,
    rho0: npt.NDArray[np.complex128],
    t_span: Sequence[float],
    *,
    parameters: Any | None = None,
    backend: str = "rust",
    solver: str | None = None,
    abstol: float = 1e-7,
    reltol: float = 1e-4,
    dt: float = 1e-8,
    saveat: None | float | Sequence[float] | npt.NDArray[np.floating] = None,
    save_start: bool = True,
    maxiters: int = 100_000,
    execution_mode: str | None = None,
    use_split_input_rhs: bool = True,
    density_reduction: str = "auto",
    jacobian: str = "exact",
    jacobian_format: str = "auto",
    collect_stats: bool = False,
    output: str = "full",
    output_indices: Sequence[tuple[int, int]] | None = None,
    output_when: str = "saveat",
    dense_output: bool = True,
    integral_weights: Sequence[tuple[int, float]] | None = None,
    integral_method: str = "solver",
    integral_saveat: None | float | Sequence[float] | npt.NDArray[np.floating] = None,
    stop_event: Any | None = None,
    evolution_device: str = "cpu",
    gpu_batch_size: int = 8,
    profile_startup: bool = False,
    dense_session: Any = None,
    cuda_options: Any = None,
    cuda_session: Any = None,
    dyson_step: float | None = None,
) -> LindbladResult | LindbladMatrixResult | LindbladObservableResult:
    """Solve one Lindblad trajectory.

    For integral outputs (``weighted_integral``, ``photon_integral``, and
    ``excited_population``), ``saveat`` controls when cumulative values are
    returned. It does not set the integration grid when
    ``integral_method="solver"`` (the default). Set ``integral_method="sampled"``
    and provide ``integral_saveat`` to use trapezoidal quadrature on that
    independent integration grid.

    density_reduction="auto" uses exact independent Hamiltonian blocks
    when at least half the density coordinates can be omitted. Set "off"
    to disable or "on" to require the block algorithm. This applies to
    structured Rust CPU DOPRI5, Tsit5 and DOP853 with AVX2/FMA, one lane and no event.
    Cross-block initial coherences require the full algorithm.

    ``solver="dyson"`` suits time-dependent drives; see
    :func:`solve_lindblad_batch` for its step choice and ``dyson_step``.
    """
    if solver is None:
        solver = "python_rk45" if backend == "python" else "dopri5"
    validate_density_reduction(density_reduction, solver, evolution_device)
    if dyson_step is not None and solver != "dyson":
        raise ValueError("dyson_step applies only to solver='dyson'")
    if density_reduction == "on" and backend != "rust":
        raise ValueError("density_reduction requires backend=rust")
    if execution_mode is None:
        execution_mode = (
            "expanded_sparse"
            if evolution_device == "cuda" or solver == "dense_eig"
            else DEFAULT_CPU_EXECUTION_MODE
        )
    if cuda_session is not None and (evolution_device != "cuda" or solver == "dense_eig"):
        raise ValueError("cuda_session applies only to CUDA ODE integration")
    if evolution_device == "cuda" and solver != "dense_eig":
        from .cuda import _solve_cuda_single

        if isinstance(prepared_or_obe_system, PreparedLindbladProblem):
            prepared = prepared_or_obe_system
        else:
            if parameters is None:
                raise TypeError("parameters are required when solving from an OBESystem")
            prepared = prepare_lindblad_problem(prepared_or_obe_system, parameters, backend=backend)
        return _solve_cuda_single(
            prepared,
            rho0,
            t_span,
            solver=solver,
            dt=dt,
            saveat=saveat,
            save_start=save_start,
            output=output,
            output_indices=output_indices,
            output_when=output_when,
            integral_weights=integral_weights,
            integral_method=integral_method,
            integral_saveat=integral_saveat,
            stop_event=stop_event,
            maxiters=maxiters,
            collect_stats=collect_stats,
            evolution_device=evolution_device,
            cuda_options=cuda_options,
            cuda_session=cuda_session,
            execution_mode=execution_mode,
            dense_output=dense_output,
            gpu_batch_size=gpu_batch_size,
            profile_startup=profile_startup,
            dense_session=dense_session,
        )
    if cuda_options is not None:
        raise ValueError("cuda_options applies only to CUDA ODE integration")
    if solver == "dense_eig":
        from .dense import _solve_dense_single

        if backend != "rust":
            raise ValueError("dense_eig requires backend='rust' for analytic model lowering")
        if isinstance(prepared_or_obe_system, PreparedLindbladProblem):
            prepared = prepared_or_obe_system
        else:
            if parameters is None:
                raise TypeError("parameters are required when solving from an OBESystem")
            prepared = prepare_lindblad_problem(prepared_or_obe_system, parameters, backend=backend)
        return _solve_dense_single(
            prepared,
            rho0,
            t_span,
            execution_mode=execution_mode,
            saveat=saveat,
            save_start=save_start,
            collect_stats=collect_stats,
            output=output,
            output_indices=output_indices,
            output_when=output_when,
            integral_weights=integral_weights,
            integral_method=integral_method,
            integral_saveat=integral_saveat,
            dense_output=dense_output,
            stop_event=stop_event,
            evolution_device=evolution_device,
            gpu_batch_size=gpu_batch_size,
            profile_startup=profile_startup,
            dense_session=dense_session,
        )
    if (
        evolution_device != "cpu"
        or gpu_batch_size != 8
        or profile_startup
        or dense_session is not None
    ):
        raise ValueError(
            "dense_session, evolution_device, gpu_batch_size and profile_startup apply only to solver='dense_eig'"
        )
    if solver == "dyson":
        from .dyson import _solve_dyson_single

        if backend != "rust":
            raise ValueError("dyson requires backend='rust'")
        if isinstance(prepared_or_obe_system, PreparedLindbladProblem):
            prepared = prepared_or_obe_system
        else:
            if parameters is None:
                raise TypeError("parameters are required when solving from an OBESystem")
            prepared = prepare_lindblad_problem(prepared_or_obe_system, parameters, backend=backend)
        return _solve_dyson_single(
            prepared,
            rho0,
            t_span,
            saveat=saveat,
            save_start=save_start,
            output=output,
            output_indices=output_indices,
            output_when=output_when,
            integral_weights=integral_weights,
            integral_method=integral_method,
            integral_saveat=integral_saveat,
            stop_event=stop_event,
            abstol=abstol,
            reltol=reltol,
            maxiters=maxiters,
            dyson_step=dyson_step,
            collect_stats=collect_stats,
        )
    if solver not in {
        "dopri5",
        "tsit5",
        "dop853",
        "fixed_dopri5",
        "fixed_rk2",
        "fixed_rk4",
        "scipy_rk45",
        "scipy_bdf",
        "scipy_radau",
        "python_rk45",
    }:
        raise NotImplementedError(
            "supported solvers are 'dopri5', 'tsit5', 'dop853', 'fixed_dopri5', "
            "'fixed_rk2', 'fixed_rk4', 'scipy_rk45', 'scipy_bdf', "
            "'scipy_radau', and 'python_rk45'"
        )
    if execution_mode not in {
        "reference",
        "structured",
        "structured_upper",
        "expanded_sparse",
        "experimental_structured_sparse_dense",
        "experimental_structured_sparse_dense_diag",
        "experimental_structured_sparse_dense_soa",
        "experimental_structured_sparse_dense_single_unpack",
        "experimental_structured_sparse_dense_diag_soa",
        "experimental_structured_sparse_dense_diag_single_unpack",
        "experimental_structured_sparse_dense_soa_single_unpack",
        "experimental_structured_sparse_dense_diag_soa_single_unpack",
        *STRUCTURED_SPARSE_DENSE_MODES,
    }:
        raise NotImplementedError(
            "supported execution_mode values are 'reference', 'structured', 'structured_upper', "
            "'expanded_sparse', and the experimental_structured_sparse_dense variants"
        )
    integral_outputs = INTEGRAL_OUTPUTS
    rate_outputs = {"weighted_rate", "photon_rate", "excited_population_rate"}
    mixed_outputs = {FULL_AND_INTEGRAL_OUTPUT}
    weighted_outputs = integral_outputs | rate_outputs | mixed_outputs
    if output not in {"full", "populations", "selected", *weighted_outputs}:
        raise NotImplementedError(
            "output must be 'full', 'populations', 'selected', 'weighted_integral', "
            "'photon_integral', 'excited_population', 'full_and_integral', "
            "'weighted_rate', 'photon_rate', "
            "or 'excited_population_rate'"
        )
    if output_when not in {"saveat", "final"}:
        raise NotImplementedError("output_when must be 'saveat' or 'final'")
    if output in (integral_outputs | mixed_outputs) and output_when == "saveat" and saveat is None:
        raise ValueError("integral output_when='saveat' requires explicit saveat values")
    if integral_method not in {"solver", "sampled"}:
        raise ValueError("integral_method must be 'solver' or 'sampled'")
    if output in mixed_outputs and integral_method != "solver":
        raise ValueError("output='full_and_integral' requires integral_method='solver'")
    if output in mixed_outputs and solver not in {"dopri5", "tsit5", "dop853"}:
        raise ValueError("output='full_and_integral' currently supports only adaptive Rust solvers")
    if integral_saveat is not None and output not in integral_outputs:
        raise ValueError("integral_saveat is only valid with an integral output")
    if integral_saveat is not None and integral_method != "sampled":
        raise ValueError("integral_saveat requires integral_method='sampled'")
    if output in integral_outputs and integral_method == "sampled" and integral_saveat is None:
        raise ValueError("integral_method='sampled' requires integral_saveat")
    rust_reduced_output_solvers = {
        "dopri5",
        "tsit5",
        "dop853",
        "fixed_dopri5",
        "fixed_rk2",
        "fixed_rk4",
    }
    if (
        output not in {"full"}
        or output_when != "saveat"
        or not dense_output
        or integral_weights is not None
    ) and solver not in rust_reduced_output_solvers:
        raise NotImplementedError(
            "reduced output, final-only output, integral output, and dense_output control are "
            "currently only supported with Rust solvers"
        )
    if output == "selected" and output_indices is None:
        raise ValueError("output='selected' requires output_indices")
    if output != "selected" and output_indices is not None:
        raise ValueError("output_indices is only valid with output='selected'")
    if output in weighted_outputs and integral_weights is None:
        raise ValueError(f"output={output!r} requires integral_weights")
    if output not in weighted_outputs and integral_weights is not None:
        raise ValueError("integral_weights are only valid with weighted output modes")
    if output in rate_outputs and output_when != "saveat":
        raise ValueError(f"output={output!r} requires output_when='saveat'")
    if output in rate_outputs and saveat is None:
        raise ValueError(f"output={output!r} requires explicit saveat values")
    if len(t_span) != 2:
        raise ValueError("t_span must contain exactly two values")
    t_span_tuple = (float(t_span[0]), float(t_span[1]))
    if isinstance(prepared_or_obe_system, PreparedLindbladProblem):
        prepared = prepared_or_obe_system
    else:
        if parameters is None:
            raise TypeError("parameters are required when solving from an OBESystem")
        prepared = prepare_lindblad_problem(prepared_or_obe_system, parameters, backend=backend)
    if backend == "rust":
        # The python reference path maps every non-"reference" mode onto the
        # structured RHS, so it is unaffected by a missing expanded-sparse plan.
        prepared.check_execution_mode(execution_mode)
    rho0_array = np.asarray(rho0, dtype=np.complex128)
    packed_rho0 = prepared.layout.pack(rho0_array)
    saveat_values = _normalize_saveat(saveat, t_span_tuple, save_start)
    _assert_dense_output_available(saveat_values, t_span_tuple, output_when, dense_output)
    event_spec = normalize_stop_event(stop_event, prepared)
    if backend == "rust" and solver == "scipy_rk45":
        return _solve_scipy_with_rust_matrix_rhs(
            prepared,
            rho0_array,
            t_span_tuple,
            execution_mode=execution_mode,
            use_split_input_rhs=use_split_input_rhs,
            abstol=abstol,
            reltol=reltol,
            dt=dt,
            saveat=saveat_values,
            save_start=save_start,
            maxiters=maxiters,
            event_spec=event_spec,
        )
    if backend == "rust" and solver in {"scipy_bdf", "scipy_radau"}:
        if jacobian not in {"exact", "none"}:
            raise NotImplementedError("jacobian must be 'exact' or 'none'")
        if jacobian_format not in {"auto", "sparse", "dense"}:
            raise NotImplementedError("jacobian_format must be 'auto', 'sparse', or 'dense'")
        chosen_format = "sparse" if jacobian_format == "auto" else jacobian_format
        return _solve_scipy_with_rust_packed_rhs(
            prepared,
            packed_rho0,
            t_span_tuple,
            execution_mode=execution_mode,
            use_split_input_rhs=use_split_input_rhs,
            method="BDF" if solver == "scipy_bdf" else "Radau",
            abstol=abstol,
            reltol=reltol,
            dt=dt,
            saveat=saveat_values,
            save_start=save_start,
            maxiters=maxiters,
            jacobian=jacobian,
            jacobian_format=chosen_format,
            event_spec=event_spec,
        )
    if (
        backend == "rust"
        and solver in rust_reduced_output_solvers
        and prepared.rust_plan is not None
    ):
        return _solve_rust_native(
            prepared,
            packed_rho0,
            t_span_tuple,
            solver=solver,
            density_reduction=density_reduction,
            execution_mode=execution_mode,
            use_split_input_rhs=use_split_input_rhs,
            abstol=abstol,
            reltol=reltol,
            dt=dt,
            saveat=saveat_values,
            save_start=save_start,
            maxiters=maxiters,
            collect_stats=collect_stats,
            output=output,
            output_indices=output_indices,
            output_when=output_when,
            dense_output=dense_output,
            integral_weights=integral_weights,
            integral_method=integral_method,
            integral_saveat=integral_saveat,
            event_spec=event_spec,
        )
    if backend == "rust" and solver == "python_rk45":
        raise NotImplementedError("solver='python_rk45' requires backend='python'")
    if backend == "python" and solver != "python_rk45":
        raise NotImplementedError("the python backend only supports solver='python_rk45'")
    if backend != "python":
        raise NotImplementedError(
            f"unsupported backend/solver combination: backend={backend!r}, solver={solver!r}"
        )
    if output in mixed_outputs:
        raise NotImplementedError("output='full_and_integral' requires backend='rust'")
    return _solve_python_reference(
        prepared,
        packed_rho0,
        t_span_tuple,
        execution_mode=execution_mode,
        method="RK45",
        abstol=abstol,
        reltol=reltol,
        dt=dt,
        saveat=saveat_values,
        save_start=save_start,
        maxiters=maxiters,
        event_spec=event_spec,
    )
