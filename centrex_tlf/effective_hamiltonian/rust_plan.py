from __future__ import annotations

from typing import Sequence

import numpy as np

from centrex_tlf.lindblad.parameters import LindbladParameters
from centrex_tlf.lindblad.ir import lower_parameter_graph
from centrex_tlf.effective_hamiltonian._superoperators import (
    _dissipator_superoperator,
    _hamiltonian_superoperator,
)
from centrex_tlf.effective_hamiltonian.models import (
    PreparedLindbladSafeCompactInterpolatedHamiltonianModel,
)


def _complex_superop_to_split_real(L: np.ndarray) -> np.ndarray:
    return np.block([[L.real, -L.imag], [L.imag, L.real]])


# Entries below this fraction of an operator's largest one are rounding noise from
# the basis alignment. Kept, they fill the sparse matrices about tenfold.
_RELATIVE_CUTOFF = 1e-13


def _split_real_entries(superoperator: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Significant entries of a complex superoperator acting on (Re rho, Im rho).

    Returns flat indices into the (2 n2, 2 n2) real matrix and the values.
    """
    n2 = superoperator.shape[0]
    cutoff = _RELATIVE_CUTOFF * np.abs(superoperator).max(initial=0.0)
    indices = []
    values = []
    for part, blocks in (
        (superoperator.real, ((0, 0, 1.0), (n2, n2, 1.0))),
        (superoperator.imag, ((0, n2, -1.0), (n2, 0, 1.0))),
    ):
        rows, cols = np.nonzero(np.abs(part) > cutoff)
        entries = part[rows, cols]
        for row_offset, col_offset, sign in blocks:
            indices.append((rows + row_offset) * (2 * n2) + cols + col_offset)
            values.append(sign * entries)
    return np.concatenate(indices), np.concatenate(values)


def _interpolation_coefficients(
    grid: np.ndarray, values: np.ndarray, interpolation: str
) -> np.ndarray:
    """Polynomial coefficients, shape (n_grid - 1, n_entries, 4), of each entry."""
    h = np.diff(grid)[:, None]
    delta = np.diff(values, axis=0) / h
    coefficients = np.zeros((len(grid) - 1, values.shape[1], 4), dtype=np.float64)
    coefficients[:, :, 0] = values[:-1]
    if interpolation != "pchip":
        coefficients[:, :, 1] = delta
        return coefficients
    slopes = np.zeros_like(values)
    slopes[0] = delta[0]
    slopes[-1] = delta[-1]
    left, right = delta[:-1], delta[1:]
    w1 = 2.0 * h[1:] + h[:-1]
    w2 = h[1:] + 2.0 * h[:-1]
    monotonic = left * right > 0.0
    with np.errstate(divide="ignore", invalid="ignore"):
        slopes[1:-1] = np.where(monotonic, (w1 + w2) / (w1 / left + w2 / right), 0.0)
    coefficients[:, :, 1] = slopes[:-1]
    coefficients[:, :, 2] = (3.0 * delta - 2.0 * slopes[:-1] - slopes[1:]) / h
    coefficients[:, :, 3] = (slopes[:-1] + slopes[1:] - 2.0 * delta) / (h * h)
    return coefficients


def _sparse_operator(
    entries: Sequence[tuple[np.ndarray, np.ndarray]],
    grid: np.ndarray,
    real_dim: int,
    interpolation: str,
) -> dict[str, object]:
    """One sparse pattern for all field points, with interpolated values."""
    pattern = np.unique(np.concatenate([indices for indices, _ in entries]))
    values = np.zeros((len(grid), pattern.size), dtype=np.float64)
    for row, (indices, entry_values) in zip(values, entries):
        row[np.searchsorted(pattern, indices)] = entry_values
    rows, cols = np.divmod(pattern, real_dim)
    return {
        "row_ptrs": np.searchsorted(rows, np.arange(real_dim + 1)).astype(np.int64),
        "col_indices": cols.astype(np.int64),
        "pchip_coeffs": _interpolation_coefficients(grid, values, interpolation).reshape(-1),
        "grid": grid,
        "nnz": int(pattern.size),
    }


def _complex_rho_to_split_real(rho: np.ndarray) -> np.ndarray:
    flat = rho.reshape(-1)
    return np.concatenate([np.real(flat), np.imag(flat)]).astype(np.float64)


def _split_real_to_complex_rho(y: np.ndarray, n_states: int) -> np.ndarray:
    n2 = n_states * n_states
    re = y[:n2]
    im = y[n2:]
    return (re + 1j * im).reshape(n_states, n_states)


def prepare_effective_lindblad_rust_plan(
    model: PreparedLindbladSafeCompactInterpolatedHamiltonianModel,
    parameters: LindbladParameters,
    operator_interpolation: str = "linear",
):
    from centrex_tlf.centrex_tlf_rust import prepare_effective_lindblad_plan_py

    n_states = model.n_effective_states
    n2 = n_states * n_states
    real_dim = 2 * n2
    n_grid = len(model.field_points)

    grid = np.asarray(model.field_points, dtype=np.float64)
    combined_entries = []
    optical_entries = []
    detuning_entries = []
    # The patches are the operators at the grid points, so nothing is interpolated here.
    for patch in model.patches:
        bundle = patch.bundle
        combined_entries.append(
            _split_real_entries(
                _hamiltonian_superoperator(bundle.h_internal)
                + _dissipator_superoperator(bundle.c_array)
            )
        )
        optical_entries.append(_split_real_entries(_hamiltonian_superoperator(bundle.h_opt)))
        detuning_entries.append(_split_real_entries(_hamiltonian_superoperator(bundle.h_det)))

    sparse_combined, sparse_opt, sparse_det = (
        _sparse_operator(entries, grid, real_dim, operator_interpolation)
        for entries in (combined_entries, optical_entries, detuning_entries)
    )

    param_graph_payload = lower_parameter_graph(parameters)

    field_sym = None
    rabi_sym = None
    det_sym = None
    slot_names = param_graph_payload["slot_names"]
    for idx, name in enumerate(slot_names):
        if name == "Ez" or name == "field_coordinate":
            field_sym = idx
        if name.startswith("\u03a9") and ("0" in name):
            if rabi_sym is None:
                rabi_sym = idx
        if name.startswith("\u03b4") and ("0" in name):
            if det_sym is None:
                det_sym = idx

    if field_sym is None:
        for idx, name in enumerate(slot_names):
            if "field" in name.lower() or "ez" in name.lower():
                field_sym = idx
                break
    if rabi_sym is None:
        for idx, name in enumerate(slot_names):
            if "\u03a9" in name or "omega" in name.lower() or "rabi" in name.lower():
                rabi_sym = idx
                break
    if det_sym is None:
        for idx, name in enumerate(slot_names):
            if "\u03b4" in name or "delta" in name.lower() or "detuning" in name.lower():
                det_sym = idx
                break

    if field_sym is None:
        raise ValueError("Could not identify field_coordinate slot in parameter graph")
    if rabi_sym is None:
        raise ValueError("Could not identify rabi_rate slot in parameter graph")
    if det_sym is None:
        raise ValueError("Could not identify detuning slot in parameter graph")

    is_time_dependent = True

    plan_dict = {
        "n_states": n_states,
        "real_dim": real_dim,
        "n_grid": n_grid,
        "field_grid": grid,
        "sparse_combined": sparse_combined,
        "sparse_opt": sparse_opt,
        "sparse_det": sparse_det,
        "excited_indices": np.asarray(model.excited_indices, dtype=np.int64),
        "ground_indices": np.asarray(model.ground_indices, dtype=np.int64),
        "sink_indices": np.asarray(model.sink_indices, dtype=np.int64),
        "field_coordinate_slot": field_sym,
        "rabi_rate_slot": rabi_sym,
        "detuning_slot": det_sym,
        "is_time_dependent": is_time_dependent,
        "operator_interpolation": operator_interpolation,
        "parameter_graph": param_graph_payload,
    }

    return prepare_effective_lindblad_plan_py(plan_dict)


_INTEGRAL_OUTPUTS = ("weighted_integral", "photon_integral", "excited_population")


def _integral_weights(
    output: str,
    weights: Sequence[tuple[int, float]] | None,
    n_states: int,
) -> list[tuple[int, float]] | None:
    """Check (level, weight) pairs and convert levels to positions of the diagonal."""
    if output not in _INTEGRAL_OUTPUTS:
        if weights is not None:
            raise ValueError("integral_weights are only valid with integral outputs")
        return None
    if weights is None:
        raise ValueError(f"output={output!r} requires integral_weights")
    converted = []
    for level, weight in weights:
        if not 0 <= int(level) < n_states:
            raise ValueError(
                f"integral_weights index {level} is not a level of this {n_states}-level model; "
                "give the level itself, not its position in the flattened density matrix"
            )
        converted.append((int(level) * (n_states + 1), float(weight)))
    return converted


def solve_effective_lindblad(
    plan,
    rho0: np.ndarray,
    t_span: tuple[float, float],
    *,
    saveat: np.ndarray | None = None,
    reltol: float = 1e-7,
    abstol: float = 1e-9,
    dt: float = 1e-10,
    save_start: bool = True,
    maxiters: int = 100_000,
    solver: str = "dopri5",
    output: str = "full",
    output_indices: list[tuple[int, int]] | None = None,
    output_when: str = "saveat",
    integral_weights: list[tuple[int, float]] | None = None,
):
    """Solve one trajectory of an effective plan.

    The integral outputs need ``integral_weights``, pairs of (level index, weight), and
    return one value in ``result.rho``: the weighted populations integrated over time.
    Photons per molecule are ``[(i, Γ) for i in model.excited_indices]``.
    """
    from centrex_tlf.centrex_tlf_rust import solve_effective_lindblad_py

    n_states = rho0.shape[0]
    y0 = _complex_rho_to_split_real(rho0)

    effective_saveat = saveat
    effective_save_start = save_start
    if output_when == "final":
        effective_saveat = np.array([t_span[1]], dtype=np.float64)
        effective_save_start = False

    times, values, width = solve_effective_lindblad_py(
        plan,
        y0,
        t_span[0],
        t_span[1],
        float(abstol),
        float(reltol),
        float(dt),
        None if effective_saveat is None else np.asarray(effective_saveat, dtype=np.float64),
        bool(effective_save_start),
        int(maxiters),
        solver,
        output,
        output_indices,
        _integral_weights(output, integral_weights, n_states),
    )

    times = np.asarray(times, dtype=np.float64)
    values = np.asarray(values)

    if output in _INTEGRAL_OUTPUTS:
        return EffectiveLindbladResult(t=times, rho=values, n_states=n_states)

    if output == "full":
        n_points = len(times)
        states = np.asarray(values, dtype=np.float64)
        rho_t = np.array([
            _split_real_to_complex_rho(states[i * plan.real_dim:(i + 1) * plan.real_dim], n_states)
            for i in range(n_points)
        ])
        return EffectiveLindbladResult(t=times, rho=rho_t, n_states=n_states)

    values_arr = np.asarray(values, dtype=np.float64 if output == "populations" else np.complex128)
    if times.size > 0 and width > 0:
        values_arr = values_arr.reshape((times.size, int(width)))
    return EffectiveLindbladResult(t=times, rho=values_arr, n_states=n_states)


class EffectiveLindbladResult:
    def __init__(self, t: np.ndarray, rho: np.ndarray, n_states: int):
        self.t = t
        self.rho = rho
        self.n_states = n_states

    def populations(self) -> np.ndarray:
        return np.real(np.diagonal(self.rho, axis1=1, axis2=2))

    def density_matrices(self) -> np.ndarray:
        return self.rho


from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from centrex_tlf.lindblad.parameters import Parameter

ParameterSlot = str | Parameter


@dataclass
class EffectiveLindbladBatchResult:
    t: np.ndarray
    values: np.ndarray
    output: str
    trajectory_count: int
    parameter_slots: list[str] | None = None
    parameter_values: np.ndarray | None = None
    solver_stats: dict[str, Any] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


def _parameter_slot_name(slot: ParameterSlot) -> str:
    if isinstance(slot, Parameter):
        return slot.name
    return str(slot)


def _parameter_slot_indices(
    plan,
    parameter_slots: Sequence[ParameterSlot] | None,
) -> list[int]:
    if parameter_slots is None:
        return []
    slot_names = plan.slot_names
    n_base = plan.n_grid  # base params are first n_base slots (approximation)
    indices = []
    for slot in parameter_slots:
        name = _parameter_slot_name(slot)
        try:
            index = slot_names.index(name)
        except ValueError as exc:
            raise ValueError(f"unknown parameter slot {name!r}") from exc
        indices.append(index)
    return indices


def _normalize_saveat_effective(
    saveat: None | float | Sequence[float] | np.ndarray,
    t_span: tuple[float, float],
    save_start: bool,
) -> np.ndarray | None:
    if saveat is None:
        return None
    if isinstance(saveat, (float, int, np.floating, np.integer)):
        step = float(saveat)
        if step <= 0:
            raise ValueError("saveat step must be positive")
        values = np.arange(t_span[0], t_span[1] + 0.5 * step, step, dtype=np.float64)
    else:
        values = np.asarray(saveat, dtype=np.float64)
        if np.any(np.diff(values) < 0):
            raise ValueError("saveat must be sorted in increasing order")
    if not save_start and values.size > 0 and np.isclose(values[0], t_span[0]):
        values = values[1:]
    return values


def _call_batch_rust(
    plan,
    y0: np.ndarray,
    t_span: tuple[float, float],
    *,
    slot_indices: list[int],
    parameter_batch: np.ndarray | None,
    trajectory_count: int,
    solver: str,
    saveat: np.ndarray | None,
    save_start: bool,
    abstol: float,
    reltol: float,
    dt: float,
    maxiters: int,
    output: str,
    output_when: str,
    parallel: bool,
    threads: int | None,
    integral_weights: list[tuple[int, float]] | None = None,
) -> tuple[np.ndarray, np.ndarray, int, int, dict]:
    from centrex_tlf.centrex_tlf_rust import solve_effective_lindblad_batch_py

    effective_saveat = saveat
    effective_save_start = save_start
    if output_when == "final":
        effective_saveat = np.array([t_span[1]], dtype=np.float64)
        effective_save_start = False

    # Keyword arguments: the Rust signature also takes output_indices between
    # `output` and `integral_weights`, so passing these positionally would shift
    # every later argument.
    times, flat_values, width, time_count, solver_stats = solve_effective_lindblad_batch_py(
        plan,
        y0,
        t_span[0],
        t_span[1],
        float(abstol),
        float(reltol),
        float(dt),
        saveat=None if effective_saveat is None else np.asarray(effective_saveat, dtype=np.float64),
        save_start=bool(effective_save_start),
        maxiters=int(maxiters),
        solver=solver,
        output=output,
        integral_weights=integral_weights,
        parameter_slot_indices=slot_indices if slot_indices else None,
        parameter_batch=parameter_batch,
        trajectory_count=trajectory_count,
        parallel=bool(parallel),
        threads=threads,
    )

    times_array = np.asarray(times, dtype=np.float64)
    values_array = np.asarray(flat_values, dtype=np.float64)
    if output_when == "final":
        values_array = values_array.reshape((trajectory_count, int(width)))
    else:
        values_array = values_array.reshape((trajectory_count, int(time_count), int(width)))

    return times_array, values_array, width, time_count, dict(solver_stats)


def _check_scan_output(output: str, output_when: str) -> None:
    if output not in ("populations", "full", *_INTEGRAL_OUTPUTS):
        raise NotImplementedError(
            "effective scans support output='populations', 'full' or an integral output: "
            + ", ".join(_INTEGRAL_OUTPUTS)
        )
    if output in _INTEGRAL_OUTPUTS and output_when != "final":
        raise ValueError("integral outputs give the value at the end; use output_when='final'")


def parameter_scan(
    plan,
    rho0: np.ndarray,
    t_span: Sequence[float],
    *,
    parameter_slots: Sequence[ParameterSlot],
    parameter_batch: np.ndarray,
    solver: str = "dopri5",
    abstol: float = 1e-8,
    reltol: float = 1e-6,
    dt: float = 1e-10,
    saveat: None | float | Sequence[float] | np.ndarray = None,
    save_start: bool = True,
    maxiters: int = 100_000,
    output: str = "populations",
    output_when: str = "final",
    parallel: bool = True,
    threads: int | None = None,
    metadata: Mapping[str, Any] | None = None,
    integral_weights: Sequence[tuple[int, float]] | None = None,
) -> EffectiveLindbladBatchResult:
    _check_scan_output(output, output_when)
    weights = _integral_weights(output, integral_weights, rho0.shape[0])
    if output_when not in {"final", "saveat"}:
        raise ValueError("output_when must be 'final' or 'saveat'")
    if output_when == "saveat" and saveat is None:
        raise ValueError("output_when='saveat' requires explicit saveat values")
    if threads is not None and threads <= 0:
        raise ValueError("threads must be positive when provided")

    t_span_tuple = (float(t_span[0]), float(t_span[1]))
    y0 = _complex_rho_to_split_real(rho0)
    values = np.asarray(parameter_batch, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError("parameter_batch must be 2D (n_trajectories, n_parameters)")
    trajectory_count = values.shape[0]
    slot_indices = _parameter_slot_indices(plan, parameter_slots)
    parameter_slot_names = [_parameter_slot_name(s) for s in parameter_slots]
    saveat_values = _normalize_saveat_effective(saveat, t_span_tuple, save_start)

    times, vals, width, time_count, stats = _call_batch_rust(
        plan, y0, t_span_tuple,
        slot_indices=slot_indices,
        parameter_batch=np.ascontiguousarray(values),
        trajectory_count=trajectory_count,
        solver=solver, saveat=saveat_values, save_start=save_start,
        abstol=abstol, reltol=reltol, dt=dt, maxiters=maxiters,
        output=output, output_when=output_when,
        parallel=parallel, threads=threads,
        integral_weights=weights,
    )

    return EffectiveLindbladBatchResult(
        t=times,
        values=vals,
        output=output,
        trajectory_count=trajectory_count,
        parameter_slots=parameter_slot_names,
        parameter_values=values,
        solver_stats=stats,
        metadata={} if metadata is None else dict(metadata),
    )


def grid_scan(
    plan,
    rho0: np.ndarray,
    t_span: Sequence[float],
    *,
    scan: Mapping[ParameterSlot, Sequence[float] | np.ndarray],
    solver: str = "dopri5",
    abstol: float = 1e-8,
    reltol: float = 1e-6,
    dt: float = 1e-10,
    saveat: None | float | Sequence[float] | np.ndarray = None,
    save_start: bool = True,
    maxiters: int = 100_000,
    output: str = "populations",
    output_when: str = "final",
    parallel: bool = True,
    threads: int | None = None,
    metadata: Mapping[str, Any] | None = None,
    integral_weights: Sequence[tuple[int, float]] | None = None,
) -> EffectiveLindbladBatchResult:
    if not scan:
        raise ValueError("scan must contain at least one parameter")
    _check_scan_output(output, output_when)
    weights = _integral_weights(output, integral_weights, rho0.shape[0])
    if output_when not in {"final", "saveat"}:
        raise ValueError("output_when must be 'final' or 'saveat'")
    if output_when == "saveat" and saveat is None:
        raise ValueError("output_when='saveat' requires explicit saveat values")

    t_span_tuple = (float(t_span[0]), float(t_span[1]))
    y0 = _complex_rho_to_split_real(rho0)
    parameter_slots = list(scan.keys())
    axes = [np.asarray(values, dtype=np.float64).reshape(-1) for values in scan.values()]
    if any(axis.size == 0 for axis in axes):
        raise ValueError("scan axes must be non-empty")

    grid = np.meshgrid(*axes, indexing="ij")
    flat_grid = np.column_stack([g.ravel() for g in grid])
    trajectory_count = flat_grid.shape[0]
    grid_shape = tuple(axis.size for axis in axes)

    slot_indices = _parameter_slot_indices(plan, parameter_slots)
    parameter_slot_names = [_parameter_slot_name(s) for s in parameter_slots]
    saveat_values = _normalize_saveat_effective(saveat, t_span_tuple, save_start)

    times, vals, width, time_count, stats = _call_batch_rust(
        plan, y0, t_span_tuple,
        slot_indices=slot_indices,
        parameter_batch=np.ascontiguousarray(flat_grid),
        trajectory_count=trajectory_count,
        solver=solver, saveat=saveat_values, save_start=save_start,
        abstol=abstol, reltol=reltol, dt=dt, maxiters=maxiters,
        output=output, output_when=output_when,
        parallel=parallel, threads=threads,
        integral_weights=weights,
    )

    result = EffectiveLindbladBatchResult(
        t=times,
        values=vals,
        output=output,
        trajectory_count=trajectory_count,
        parameter_slots=parameter_slot_names,
        parameter_values=flat_grid,
        solver_stats=stats,
        metadata={} if metadata is None else dict(metadata),
    )
    result.metadata.update({
        "scan_kind": "grid",
        "grid_shape": grid_shape,
        "grid_axes": {name: axis for name, axis in zip(parameter_slot_names, axes)},
    })
    return result
