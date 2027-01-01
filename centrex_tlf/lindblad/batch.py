from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt
import sympy as smp

from ._density_support import validate_density_reduction
from ._solver_common import _normalize_saveat, _solver_stats_dict
from .events import normalize_stop_event
from .integral_output import (
    FULL_AND_INTEGRAL_OUTPUT,
    INTEGRAL_OUTPUTS,
    INTEGRAL_RATE_OUTPUTS,
    cumulative_trapezoid_at,
    normalize_integral_saveat,
)
from .parameters import Parameter
from .plan_static import DEFAULT_CPU_EXECUTION_MODE, PreparedLindbladProblem

__all__ = [
    "LindbladBatchResult",
    "grid_scan",
    "initial_condition_scan",
    "parameter_scan",
    "solve_lindblad_batch",
]


ParameterSlot = str | smp.Symbol | Parameter


@dataclass
class LindbladBatchResult:
    t: npt.NDArray[np.float64]
    values: npt.NDArray[Any]
    output: str
    output_indices: list[tuple[int, int]] | None
    trajectory_count: int
    parameter_slots: list[str] | None = None
    parameter_values: npt.NDArray[np.complex128] | None = None
    solver_stats: dict[str, Any] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


def _normalize_t_span(t_span: Sequence[float]) -> tuple[float, float]:
    if len(t_span) != 2:
        raise ValueError("t_span must contain exactly two values")
    return (float(t_span[0]), float(t_span[1]))


def _pack_rho0_batch(prepared: PreparedLindbladProblem, rho0_batch: np.ndarray) -> np.ndarray:
    batch = np.asarray(rho0_batch)
    if batch.ndim == 2:
        packed = np.asarray(batch, dtype=np.float64)
        if packed.shape[1] != prepared.layout.packed_len:
            raise ValueError(
                "2D rho0_batch must have shape (n_trajectories, packed_len); "
                f"expected packed_len={prepared.layout.packed_len}, got {packed.shape[1]}"
            )
        if packed.strides[0] == 0:
            from .. import centrex_tlf_rust

            if getattr(centrex_tlf_rust, "shared_batch_input", False):
                return packed
        return np.ascontiguousarray(packed)
    if batch.ndim != 3:
        raise ValueError(
            "rho0_batch must have shape (n_trajectories, packed_len) or "
            "(n_trajectories, n_states, n_states)"
        )
    if batch.shape[1:] != (prepared.layout.n, prepared.layout.n):
        raise ValueError(
            "matrix rho0_batch must have shape "
            f"(n_trajectories, {prepared.layout.n}, {prepared.layout.n})"
        )
    return prepared.layout.pack_batch(batch)


def _parameter_slot_indices(
    prepared: PreparedLindbladProblem,
    parameter_slots: Sequence[ParameterSlot] | None,
) -> list[int]:
    if parameter_slots is None:
        return []
    slot_names = list(prepared.parameter_graph["slot_names"])
    base_count = len(prepared.parameter_graph["base_values"])
    indices = []
    for slot in parameter_slots:
        name = _parameter_slot_name(slot)
        try:
            index = slot_names.index(name)
        except ValueError as exc:
            raise ValueError(f"unknown parameter slot {name!r}") from exc
        if index >= base_count:
            raise ValueError(
                f"parameter slot {name!r} is a compound parameter; only base parameters can be scanned"
            )
        indices.append(index)
    return indices


def _parameter_slot_name(slot: ParameterSlot) -> str:
    if isinstance(slot, Parameter):
        return slot.name
    return str(slot)


def _parameter_slot_names(parameter_slots: Sequence[ParameterSlot] | None) -> list[str] | None:
    if parameter_slots is None:
        return None
    return [_parameter_slot_name(slot) for slot in parameter_slots]


def solve_lindblad_batch(
    prepared: PreparedLindbladProblem,
    rho0_batch: npt.NDArray[np.complex128] | npt.NDArray[np.float64],
    t_span: Sequence[float],
    *,
    parameter_batch: npt.NDArray[np.complex128] | None = None,
    parameter_slots: Sequence[ParameterSlot] | None = None,
    solver: str = "dopri5",
    execution_mode: str | None = None,
    use_split_input_rhs: bool = True,
    density_reduction: str = "auto",
    abstol: float = 1e-7,
    reltol: float = 1e-4,
    dt: float = 1e-8,
    saveat: None | float | Sequence[float] | npt.NDArray[np.floating] = None,
    save_start: bool = True,
    maxiters: int = 100_000,
    collect_stats: bool = False,
    output: str = "populations",
    output_indices: Sequence[tuple[int, int]] | None = None,
    output_when: str = "final",
    integral_weights: Sequence[tuple[int, float]] | None = None,
    integral_method: str = "solver",
    integral_saveat: None | float | Sequence[float] | npt.NDArray[np.floating] = None,
    dense_output: bool = True,
    parallel: bool = True,
    threads: int | None = None,
    simd_lanes: int | str = 1,
    metadata: Mapping[str, Any] | None = None,
    stop_event: Any | None = None,
    evolution_device: str = "cpu",
    gpu_batch_size: int = 8,
    profile_startup: bool = False,
    dense_session: Any = None,
    cuda_options: Any = None,
    cuda_session: Any = None,
    dyson_step: float | None = None,
) -> LindbladBatchResult:
    """Solve a batch of Lindblad trajectories.

    ``output="full"`` returns the packed real Hermitian density state for each
    trajectory, with shape ``(n_trajectories, packed_len)`` for final output or
    ``(n_trajectories, n_times, packed_len)`` for save-at output.

    ``output="full_and_integral"`` returns the same packed state followed by
    one solver-native cumulative weighted integral in the final coordinate.
    Its output width is ``packed_len + 1``; it requires ``integral_weights``
    and ``integral_method="solver"``. This lets callers chain endpoint states
    across segments without a second integral-only solve.

    CUDA ODE integration is opt-in with ``evolution_device="cuda"`` and
    ``solver="fixed_tsit5"`` or ``"fixed_ck54"``. Set ``cuda_options`` to
    :class:`CudaSolverOptions`; ``dt`` is a prescribed step and tolerances do
    not control accuracy. Additional density snapshots are in result metadata.

    With the default structured CPU mode and AVX2/FMA, set ``simd_lanes``
    to 2, 4 or 8 to share an adaptive step across several trajectories.
    Each group uses the worst per-trajectory RMS error. Rows of
    ``parameter_batch`` are grouped when they differ only in parameters that
    act on the Hamiltonian diagonal, such as laser detunings, and are sorted
    by those parameters first. Results keep the input order.
    ``simd_lanes="auto"`` uses four lanes with density reduction when that is
    expected to be faster and steps independently otherwise.
    ``result.metadata["simd_lanes"]`` records the choice.
    Statistics count group steps and group RHS calls. The default (1) steps
    trajectories independently. Larger groups reduce available parallelism.

    For repeated solves with unchanged initial matrices, prepack once with
    ``packed = prepared.layout.pack_batch(rho0_batch)`` and reuse ``packed``.
    The packed array is a snapshot; regenerate it when initial states change.

    For integral outputs, ``saveat`` controls when cumulative values are
    returned. The default ``integral_method="solver"`` integrates the
    observable along the solver stages independently of ``saveat``. Set
    ``integral_method="sampled"`` and provide ``integral_saveat`` to choose an
    independent trapezoidal integration grid.

    density_reduction="auto" uses exact independent Hamiltonian blocks
    when at least half the density coordinates can be omitted. Set "off"
    to disable or "on" to require the block algorithm. This applies to
    structured Rust CPU DOPRI5, Tsit5 and DOP853 with AVX2/FMA and no event.
    With multiple SIMD lanes only "on" enables reduction, and every
    initial state in the batch must be compatible.
    Cross-block initial coherences require the full algorithm.

    ``solver="dop853"`` is an adaptive eighth-order explicit method with the same
    options and outputs as ``"dopri5"``. Where fast coherences limit the step it needs
    fewer right-hand-side evaluations.

    ``solver="dyson"`` integrates time-dependent drives with tabulated
    Dyson-series steps that treat detunings and level splittings exactly. It is
    fastest when several initial states share each parameter point. Its step is
    shortened until no density-matrix entry changes by more than ``abstol + reltol``;
    ``metadata["dyson_error_estimate"]`` and ``metadata["dyson_step"]`` record the
    outcome. The estimate is not a strict bound. ``dyson_step`` fixes the longest
    step in seconds instead, without an error estimate. ``dt`` is ignored.
    """
    validate_density_reduction(density_reduction, solver, evolution_device)
    if dyson_step is not None and solver != "dyson":
        raise ValueError("dyson_step applies only to solver='dyson'")
    if execution_mode is None:
        execution_mode = (
            "expanded_sparse"
            if evolution_device == "cuda" or solver == "dense_eig"
            else DEFAULT_CPU_EXECUTION_MODE
        )
    auto_lanes = isinstance(simd_lanes, str) and simd_lanes == "auto"
    if auto_lanes:
        # The native value 0 decides per batch; unsupported solves stay independent.
        simd_lanes = int(
            evolution_device != "cpu"
            or solver not in {"dopri5", "tsit5", "dop853"}
            or execution_mode != DEFAULT_CPU_EXECUTION_MODE
            or stop_event is not None
        )
    elif (
        isinstance(simd_lanes, bool)
        or not isinstance(simd_lanes, int | np.integer)
        or simd_lanes not in (1, 2, 4, 8)
    ):
        raise ValueError("simd_lanes must be 'auto', 1, 2, 4 or 8")
    if simd_lanes != 1:
        if (
            evolution_device != "cpu"
            or solver not in {"dopri5", "tsit5", "dop853"}
            or execution_mode != DEFAULT_CPU_EXECUTION_MODE
        ):
            raise ValueError(
                "simd_lanes requires CPU dopri5, tsit5 or dop853 with the default structured mode"
            )
        if stop_event is not None:
            raise ValueError("simd_lanes does not support stop_event")
    if cuda_session is not None and (evolution_device != "cuda" or solver == "dense_eig"):
        raise ValueError("cuda_session applies only to CUDA ODE integration")
    if evolution_device == "cuda" and solver != "dense_eig":
        from .cuda import _solve_cuda_batch

        if profile_startup or dense_session is not None or gpu_batch_size != 8:
            raise ValueError(
                "dense_session, profile_startup and gpu_batch_size apply only to dense_eig; use cuda_options.batch_size for CUDA ODEs"
            )
        return _solve_cuda_batch(
            prepared,
            rho0_batch,
            t_span,
            solver=solver,
            dt=dt,
            parameter_batch=parameter_batch,
            parameter_slots=parameter_slots,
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
            metadata=metadata,
            cuda_options=cuda_options,
            cuda_session=cuda_session,
            execution_mode=execution_mode,
            dense_output=dense_output,
        )
    if cuda_options is not None:
        raise ValueError("cuda_options applies only to CUDA ODE integration")
    if solver == "dense_eig":
        from .dense import _solve_dense_batch

        return _solve_dense_batch(
            prepared,
            rho0_batch,
            t_span,
            parameter_batch=parameter_batch,
            parameter_slots=parameter_slots,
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
            parallel=parallel,
            threads=threads,
            metadata=metadata,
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
        from .dyson import _solve_dyson_batch

        if not dense_output and output_when == "saveat":
            raise ValueError("dense_output=False is only supported with output_when='final'")
        return _solve_dyson_batch(
            prepared,
            rho0_batch,
            t_span,
            parameter_batch=parameter_batch,
            parameter_slots=parameter_slots,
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
            parallel=parallel,
            threads=threads,
            metadata=metadata,
        )
    if prepared.rust_plan is None:
        raise RuntimeError("solve_lindblad_batch requires a Rust prepared plan")
    prepared.check_execution_mode(execution_mode)
    rust_solvers = {"dopri5", "tsit5", "dop853", "fixed_dopri5", "fixed_rk2", "fixed_rk4"}
    if solver not in rust_solvers:
        raise NotImplementedError(
            "batch solving currently supports 'dopri5', 'tsit5', 'dop853', 'fixed_dopri5', "
            "'fixed_rk2', and 'fixed_rk4'"
        )
    integral_outputs = INTEGRAL_OUTPUTS
    rate_outputs = {"weighted_rate", "photon_rate", "excited_population_rate"}
    mixed_outputs = {FULL_AND_INTEGRAL_OUTPUT}
    weighted_outputs = integral_outputs | rate_outputs | mixed_outputs
    if output not in {"full", "populations", "selected", *weighted_outputs}:
        raise NotImplementedError(
            "batch solving currently supports output='full', 'populations', 'selected', "
            "'weighted_integral', 'photon_integral', 'excited_population', 'full_and_integral', "
            "'weighted_rate', 'photon_rate', or 'excited_population_rate'"
        )
    if output == "selected" and output_indices is None:
        raise ValueError("output='selected' requires output_indices")
    if output != "selected" and output_indices is not None:
        raise ValueError("output_indices is only valid with output='selected'")
    if output in weighted_outputs and integral_weights is None:
        raise ValueError(f"output={output!r} requires integral_weights")
    if output not in weighted_outputs and integral_weights is not None:
        raise ValueError("integral_weights are only valid with weighted output modes")
    if output_when not in {"final", "saveat"}:
        raise ValueError("output_when must be 'final' or 'saveat'")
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
    if output in integral_outputs and integral_method == "sampled" and stop_event is not None:
        raise ValueError("sampled integral outputs with stop_event are not supported in batch mode")
    if output_when == "saveat" and saveat is None:
        raise ValueError("batch output_when='saveat' requires explicit saveat values")
    if stop_event is not None and output_when != "final":
        raise ValueError("batch stop_event is only supported with output_when='final'")
    if output in rate_outputs and output_when != "saveat":
        raise ValueError(f"output={output!r} requires output_when='saveat'")
    if output in rate_outputs and saveat is None:
        raise ValueError(f"output={output!r} requires explicit saveat values")
    if threads is not None and threads <= 0:
        raise ValueError("threads must be positive when provided")

    t_span_tuple = _normalize_t_span(t_span)
    packed_batch = _pack_rho0_batch(prepared, np.asarray(rho0_batch))
    trajectory_count = packed_batch.shape[0]
    if trajectory_count == 0:
        raise ValueError("rho0_batch must contain at least one trajectory")

    slot_indices = _parameter_slot_indices(prepared, parameter_slots)
    parameter_values = None
    if parameter_batch is not None:
        if parameter_slots is None:
            raise ValueError("parameter_slots are required when parameter_batch is provided")
        parameter_values = np.ascontiguousarray(parameter_batch, dtype=np.complex128)
        if parameter_values.shape != (trajectory_count, len(slot_indices)):
            raise ValueError(
                "parameter_batch must have shape "
                f"({trajectory_count}, {len(slot_indices)}), got {parameter_values.shape}"
            )
    elif parameter_slots is not None:
        raise ValueError("parameter_slots were provided without parameter_batch")

    saveat_values = _normalize_saveat(saveat, t_span_tuple, save_start)
    sampled_integral = output in integral_outputs and integral_method == "sampled"
    rust_output = output
    rust_output_when = output_when
    rust_integral_method = integral_method
    rust_save_start = save_start
    if sampled_integral:
        saveat_values = normalize_integral_saveat(integral_saveat, t_span_tuple)
        rust_output = INTEGRAL_RATE_OUTPUTS[output]
        rust_output_when = "saveat"
        rust_integral_method = "solver"
        rust_save_start = True
    elif output_when == "final" and output in integral_outputs:
        saveat_values = np.asarray([t_span_tuple[1]], dtype=np.float64)
    if not dense_output and output_when == "saveat" and saveat_values is not None:
        raise ValueError("dense_output=False is only supported with output_when='final'")

    event_spec = normalize_stop_event(stop_event, prepared)

    from ..centrex_tlf_rust import solve_lindblad_batch_ode_py

    start = time.perf_counter()
    times, flat_values, width, time_count, solver_stats = solve_lindblad_batch_ode_py(
        prepared.rust_plan,
        packed_batch,
        t_span_tuple[0],
        t_span_tuple[1],
        float(abstol),
        float(reltol),
        float(dt),
        None if saveat_values is None else np.asarray(saveat_values, dtype=np.float64),
        bool(rust_save_start),
        int(maxiters),
        execution_mode,
        solver,
        rust_output,
        None if output_indices is None else list(output_indices),
        rust_output_when,
        None if integral_weights is None else list(integral_weights),
        slot_indices or None,
        parameter_values,
        bool(parallel),
        threads,
        event_spec,
        bool(use_split_input_rhs),
        rust_integral_method,
        **({"density_reduction": density_reduction} if density_reduction != "auto" else {}),
        **({"simd_lanes": int(simd_lanes)} if simd_lanes != 1 else {}),
    )
    elapsed = time.perf_counter() - start

    dtype = np.float64 if output in {"full", "populations", *weighted_outputs} else np.complex128
    values = np.asarray(flat_values, dtype=dtype)
    if sampled_integral:
        rate_values = values.reshape((trajectory_count, int(time_count), int(width)))[..., 0]
        if output_when == "saveat":
            query_times = (
                np.asarray(saveat_values, dtype=np.float64)
                if saveat is None
                else _normalize_saveat(saveat, t_span_tuple, save_start)
            )
        else:
            query_times = np.asarray([t_span_tuple[1]], dtype=np.float64)
        cumulative_values = cumulative_trapezoid_at(np.asarray(times), rate_values, query_times)
        values = (
            cumulative_values[..., np.newaxis]
            if output_when == "saveat"
            else cumulative_values[..., :1]
        )
        times = query_times
    elif output_when == "final":
        values = values.reshape((trajectory_count, int(width)))
    else:
        values = values.reshape((trajectory_count, int(time_count), int(width)))

    result_metadata = {} if metadata is None else dict(metadata)
    if auto_lanes or simd_lanes != 1:
        groups = int(solver_stats["simd_groups"])
        result_metadata["simd_lanes"] = (4 if groups else 1) if auto_lanes else int(simd_lanes)
        result_metadata["simd_groups"] = groups
    if event_spec is not None:
        result_metadata["event_triggered"] = np.asarray(
            solver_stats.get("event_triggered_by_trajectory", []),
            dtype=bool,
        )
        result_metadata["event_times"] = np.asarray(
            solver_stats.get("event_times", []),
            dtype=np.float64,
        )

    return LindbladBatchResult(
        t=np.asarray(times, dtype=np.float64),
        values=values,
        output=output,
        output_indices=None if output_indices is None else list(output_indices),
        trajectory_count=trajectory_count,
        parameter_slots=_parameter_slot_names(parameter_slots),
        parameter_values=parameter_values,
        solver_stats=(
            _solver_stats_dict(
                solver_stats,
                solver=solver,
                saved_points=int(values.shape[1] if output_when == "saveat" else 1),
                elapsed_seconds=elapsed,
            )
            if collect_stats
            else None
        ),
        metadata=result_metadata,
    )


def initial_condition_scan(
    prepared: PreparedLindbladProblem,
    rho0_batch: npt.NDArray[np.complex128] | npt.NDArray[np.float64],
    t_span: Sequence[float],
    **kwargs: Any,
) -> LindbladBatchResult:
    return solve_lindblad_batch(prepared, rho0_batch, t_span, **kwargs)


def parameter_scan(
    prepared: PreparedLindbladProblem,
    rho0: npt.NDArray[np.complex128] | npt.NDArray[np.float64],
    t_span: Sequence[float],
    *,
    parameter_slots: Sequence[ParameterSlot],
    parameter_batch: npt.NDArray[np.complex128],
    **kwargs: Any,
) -> LindbladBatchResult:
    values = np.asarray(parameter_batch, dtype=np.complex128)
    if values.ndim != 2:
        raise ValueError("parameter_batch must be 2D")
    rho = np.asarray(rho0)
    if rho.ndim == 1:
        packed = np.asarray(rho, dtype=np.float64)
    elif rho.ndim == 2:
        packed = prepared.layout.pack(np.asarray(rho, dtype=np.complex128))
    else:
        raise ValueError("rho0 must be a packed vector or density matrix")
    # Preserve one physical row for Rust. Other backends pack their own inputs.
    rho0_batch = np.broadcast_to(packed, (values.shape[0], packed.size))
    return solve_lindblad_batch(
        prepared,
        rho0_batch,
        t_span,
        parameter_slots=parameter_slots,
        parameter_batch=values,
        **kwargs,
    )


def _grouped_grid_scan(
    prepared: PreparedLindbladProblem,
    rho0: npt.NDArray[np.complex128] | npt.NDArray[np.float64],
    t_span: Sequence[float],
    scan: Mapping[ParameterSlot, Sequence[complex] | npt.NDArray[np.complexfloating]],
    kwargs: dict[str, Any],
) -> LindbladBatchResult:
    slots = list(scan)
    axes = [np.asarray(values, dtype=np.complex128).reshape(-1) for values in scan.values()]
    if any(axis.size == 0 for axis in axes):
        raise ValueError("scan axes must be non-empty")
    if kwargs.get("rho0_batch") is not None:
        raise ValueError("simd_lanes with grid_scan accepts one initial state")
    kwargs.pop("rho0_batch", None)
    points = np.stack([m.reshape(-1) for m in np.meshgrid(*axes, indexing="ij")], axis=1)
    result = parameter_scan(
        prepared, rho0, t_span, parameter_slots=slots, parameter_batch=points, **kwargs
    )
    result.metadata.update(
        {
            "scan_kind": "grid",
            "grid_shape": tuple(int(axis.size) for axis in axes),
            "grid_axes": dict(zip(_parameter_slot_names(slots) or [], axes, strict=True)),
        }
    )
    return result


def grid_scan(
    prepared: PreparedLindbladProblem,
    rho0: npt.NDArray[np.complex128] | npt.NDArray[np.float64],
    t_span: Sequence[float],
    *,
    scan: Mapping[ParameterSlot, Sequence[complex] | npt.NDArray[np.complexfloating]],
    **kwargs: Any,
) -> LindbladBatchResult:
    """Run a parameter grid scan.

    Solver options are forwarded to :func:`solve_lindblad_batch`. In
    particular, for integral outputs ``integral_method="solver"`` is the
    default and ``saveat`` only controls returned cumulative-integral samples;
    pass ``integral_method="sampled"`` with ``integral_saveat`` to choose a
    separate trapezoidal integration grid.

    ``solver="dyson"`` and ``solver="dense_eig"`` also accept ``rho0=None``
    with ``rho0_batch`` to solve several initial states at every grid point.
    """
    if kwargs.get("cuda_session") is not None and (
        kwargs.get("evolution_device") != "cuda" or kwargs.get("solver") == "dense_eig"
    ):
        raise ValueError("cuda_session applies only to CUDA ODE integration")
    density_reduction = kwargs.pop("density_reduction", "auto")
    validate_density_reduction(
        density_reduction, kwargs.get("solver", "dopri5"), kwargs.get("evolution_device", "cpu")
    )
    if not scan:
        raise ValueError("scan must contain at least one parameter")
    if kwargs.get("simd_lanes") == "auto" and (
        kwargs.get("evolution_device", "cpu") != "cpu"
        or kwargs.get("solver") in {"dense_eig", "dyson"}
    ):
        kwargs.pop("simd_lanes")
    if kwargs.get("simd_lanes", 1) != 1:
        return _grouped_grid_scan(
            prepared, rho0, t_span, scan, {**kwargs, "density_reduction": density_reduction}
        )
    kwargs.pop("simd_lanes", None)
    if kwargs.get("execution_mode") is None:
        kwargs["execution_mode"] = (
            "expanded_sparse"
            if kwargs.get("evolution_device") == "cuda"
            or kwargs.get("solver") == "dense_eig"
            else DEFAULT_CPU_EXECUTION_MODE
        )
    if kwargs.get("evolution_device") == "cuda" and kwargs.get("solver") != "dense_eig":
        from .cuda import _cuda_grid_scan

        return _cuda_grid_scan(prepared, rho0, t_span, scan, kwargs)
    if kwargs.get("solver") == "dense_eig":
        from .dense import _dense_grid_scan

        kwargs.pop("solver")
        for unused in ("abstol", "reltol", "dt", "maxiters", "use_split_input_rhs"):
            kwargs.pop(unused, None)
        return _dense_grid_scan(prepared, rho0, t_span, scan, kwargs)
    if kwargs.get("solver") == "dyson" and kwargs.get("evolution_device", "cpu") == "cpu":
        from .dyson import _dyson_grid_scan

        for unused in ("solver", "evolution_device", "execution_mode", "dt", "use_split_input_rhs"):
            kwargs.pop(unused, None)
        if not kwargs.pop("dense_output", True) and kwargs.get("output_when") == "saveat":
            raise ValueError("dense_output=False is only supported with output_when='final'")
        return _dyson_grid_scan(prepared, rho0, t_span, scan, kwargs)
    if kwargs.pop("dyson_step", None) is not None:
        raise ValueError("dyson_step applies only to solver='dyson'")
    parameter_slots = list(scan)
    parameter_slot_names = _parameter_slot_names(parameter_slots)
    axes = [np.asarray(values, dtype=np.complex128).reshape(-1) for values in scan.values()]
    if any(axis.size == 0 for axis in axes):
        raise ValueError("scan axes must be non-empty")
    slot_indices = _parameter_slot_indices(prepared, parameter_slots)
    rho = np.asarray(rho0)
    if rho.ndim == 1:
        packed = np.asarray(rho, dtype=np.float64)
        if packed.size != prepared.layout.packed_len:
            raise ValueError(
                f"packed rho0 must have length {prepared.layout.packed_len}, got {packed.size}"
            )
    elif rho.ndim == 2:
        packed = prepared.layout.pack(np.asarray(rho, dtype=np.complex128))
    else:
        raise ValueError("rho0 must be a packed vector or density matrix")

    t_span_tuple = _normalize_t_span(t_span)
    save_start = bool(kwargs.pop("save_start", True))
    saveat_values = _normalize_saveat(kwargs.pop("saveat", None), t_span_tuple, save_start)
    solver = kwargs.pop("solver", "dopri5")
    execution_mode = kwargs.pop("execution_mode")
    use_split_input_rhs = bool(kwargs.pop("use_split_input_rhs", True))
    abstol = float(kwargs.pop("abstol", 1e-7))
    reltol = float(kwargs.pop("reltol", 1e-4))
    dt = float(kwargs.pop("dt", 1e-8))
    maxiters = int(kwargs.pop("maxiters", 100_000))
    collect_stats = bool(kwargs.pop("collect_stats", False))
    output = kwargs.pop("output", "populations")
    output_indices = kwargs.pop("output_indices", None)
    output_when = kwargs.pop("output_when", "final")
    integral_weights = kwargs.pop("integral_weights", None)
    integral_method = kwargs.pop("integral_method", "solver")
    integral_saveat = kwargs.pop("integral_saveat", None)
    dense_output = bool(kwargs.pop("dense_output", True))
    parallel = bool(kwargs.pop("parallel", True))
    threads = kwargs.pop("threads", None)
    metadata = kwargs.pop("metadata", None)
    stop_event = kwargs.pop("stop_event", None)
    if kwargs:
        unknown = ", ".join(sorted(kwargs))
        raise TypeError(f"unexpected grid_scan keyword argument(s): {unknown}")
    if prepared.rust_plan is None:
        raise RuntimeError("grid_scan requires a Rust prepared plan")
    prepared.check_execution_mode(execution_mode)
    rust_solvers = {"dopri5", "tsit5", "dop853", "fixed_dopri5", "fixed_rk2", "fixed_rk4"}
    if solver not in rust_solvers:
        raise NotImplementedError(
            "grid_scan currently supports 'dopri5', 'tsit5', 'dop853', 'fixed_dopri5', 'fixed_rk2', "
            "and 'fixed_rk4'"
        )
    integral_outputs = INTEGRAL_OUTPUTS
    rate_outputs = {"weighted_rate", "photon_rate", "excited_population_rate"}
    weighted_outputs = integral_outputs | rate_outputs
    if output not in {"populations", "selected", *weighted_outputs}:
        raise NotImplementedError(
            "grid_scan currently supports output='populations', 'selected', "
            "'weighted_integral', 'photon_integral', 'excited_population', "
            "'weighted_rate', 'photon_rate', or 'excited_population_rate'"
        )
    if output == "selected" and output_indices is None:
        raise ValueError("output='selected' requires output_indices")
    if output != "selected" and output_indices is not None:
        raise ValueError("output_indices is only valid with output='selected'")
    if output in weighted_outputs and integral_weights is None:
        raise ValueError(f"output={output!r} requires integral_weights")
    if output not in weighted_outputs and integral_weights is not None:
        raise ValueError("integral_weights are only valid with weighted output modes")
    if output_when == "saveat" and saveat_values is None:
        raise ValueError("grid_scan output_when='saveat' requires explicit saveat values")
    if output_when not in {"final", "saveat"}:
        raise ValueError("output_when must be 'final' or 'saveat'")
    if integral_method not in {"solver", "sampled"}:
        raise ValueError("integral_method must be 'solver' or 'sampled'")
    if integral_saveat is not None and output not in integral_outputs:
        raise ValueError("integral_saveat is only valid with an integral output")
    if integral_saveat is not None and integral_method != "sampled":
        raise ValueError("integral_saveat requires integral_method='sampled'")
    if output in integral_outputs and integral_method == "sampled" and integral_saveat is None:
        raise ValueError("integral_method='sampled' requires integral_saveat")
    if output in integral_outputs and integral_method == "sampled" and stop_event is not None:
        raise ValueError("sampled integral outputs with stop_event are not supported in grid_scan")
    if stop_event is not None and output_when != "final":
        raise ValueError("grid_scan stop_event is only supported with output_when='final'")
    if output in rate_outputs and output_when != "saveat":
        raise ValueError(f"output={output!r} requires output_when='saveat'")
    if output in rate_outputs and saveat_values is None:
        raise ValueError(f"output={output!r} requires explicit saveat values")
    if not dense_output and output_when == "saveat" and saveat_values is not None:
        raise ValueError("dense_output=False is only supported with output_when='final'")
    if threads is not None and threads <= 0:
        raise ValueError("threads must be positive when provided")

    output_saveat_values = saveat_values
    sampled_integral = output in integral_outputs and integral_method == "sampled"
    rust_output = output
    rust_output_when = output_when
    rust_integral_method = integral_method
    rust_save_start = save_start
    if sampled_integral:
        saveat_values = normalize_integral_saveat(integral_saveat, t_span_tuple)
        rust_output = INTEGRAL_RATE_OUTPUTS[output]
        rust_output_when = "saveat"
        rust_integral_method = "solver"
        rust_save_start = True
    elif output_when == "final" and output in integral_outputs:
        saveat_values = np.asarray([t_span_tuple[1]], dtype=np.float64)

    axis_lengths = [int(axis.size) for axis in axes]
    trajectory_count = int(np.prod(axis_lengths, dtype=np.int64))
    flat_axes = np.ascontiguousarray(np.concatenate(axes), dtype=np.complex128)
    event_spec = normalize_stop_event(stop_event, prepared)

    from ..centrex_tlf_rust import solve_lindblad_grid_ode_py

    start = time.perf_counter()
    times, flat_values, width, time_count, solver_stats = solve_lindblad_grid_ode_py(
        prepared.rust_plan,
        np.ascontiguousarray(packed, dtype=np.float64),
        t_span_tuple[0],
        t_span_tuple[1],
        abstol,
        reltol,
        dt,
        slot_indices,
        flat_axes,
        axis_lengths,
        None if saveat_values is None else np.asarray(saveat_values, dtype=np.float64),
        rust_save_start,
        maxiters,
        execution_mode,
        solver,
        rust_output,
        None if output_indices is None else list(output_indices),
        rust_output_when,
        None if integral_weights is None else list(integral_weights),
        parallel,
        threads,
        event_spec,
        use_split_input_rhs,
        rust_integral_method,
        **({"density_reduction": density_reduction} if density_reduction != "auto" else {}),
    )
    elapsed = time.perf_counter() - start
    dtype = np.float64 if output in {"populations", *weighted_outputs} else np.complex128
    values = np.asarray(flat_values, dtype=dtype)
    if sampled_integral:
        rate_values = values.reshape((trajectory_count, int(time_count), int(width)))[..., 0]
        if output_when == "saveat":
            query_times = np.asarray(output_saveat_values, dtype=np.float64)
        else:
            query_times = np.asarray([t_span_tuple[1]], dtype=np.float64)
        cumulative_values = cumulative_trapezoid_at(np.asarray(times), rate_values, query_times)
        values = (
            cumulative_values[..., np.newaxis]
            if output_when == "saveat"
            else cumulative_values[..., :1]
        )
        times = query_times
    elif output_when == "final":
        values = values.reshape((trajectory_count, int(width)))
    else:
        values = values.reshape((trajectory_count, int(time_count), int(width)))

    result_metadata = {} if metadata is None else dict(metadata)
    if event_spec is not None:
        result_metadata["event_triggered"] = np.asarray(
            solver_stats.get("event_triggered_by_trajectory", []),
            dtype=bool,
        )
        result_metadata["event_times"] = np.asarray(
            solver_stats.get("event_times", []),
            dtype=np.float64,
        )

    result = LindbladBatchResult(
        t=np.asarray(times, dtype=np.float64),
        values=values,
        output=output,
        output_indices=None if output_indices is None else list(output_indices),
        trajectory_count=trajectory_count,
        parameter_slots=parameter_slot_names,
        parameter_values=None,
        solver_stats=(
            _solver_stats_dict(
                solver_stats,
                solver=solver,
                saved_points=int(values.shape[1] if output_when == "saveat" else 1),
                elapsed_seconds=elapsed,
            )
            if collect_stats
            else None
        ),
        metadata=result_metadata,
    )
    result.metadata.update(
        {
            "scan_kind": "grid",
            "grid_shape": tuple(int(axis.size) for axis in axes),
            "grid_axes": {
                name: axis for name, axis in zip(parameter_slot_names or [], axes, strict=True)
            },
            "compact_grid": True,
        }
    )
    return result
