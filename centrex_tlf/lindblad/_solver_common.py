"""Shared save-time and statistics conventions for single and batch solves."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import numpy.typing as npt


def _normalize_saveat(
    saveat: None | float | Sequence[float] | npt.NDArray[np.floating],
    t_span: tuple[float, float],
    save_start: bool,
) -> None | np.ndarray:
    if saveat is None:
        return None
    if isinstance(saveat, float | int | np.floating | np.integer):
        step = float(saveat)
        if step <= 0:
            raise ValueError("saveat step must be positive")
        values = np.arange(t_span[0], t_span[1] + 0.5 * step, step, dtype=np.float64)
    else:
        values = np.asarray(saveat, dtype=np.float64)
        if np.any(np.diff(values) < 0):
            raise ValueError("saveat must be sorted in increasing order")
    # A distinct nanosecond sample can be within np.isclose of the start.
    if not save_start and values.size > 0 and values[0] == t_span[0]:
        values = values[1:]
    return values


def _solver_stats_dict(
    solver_stats: Any,
    *,
    solver: str,
    saved_points: int,
    elapsed_seconds: float,
) -> dict[str, Any]:
    stats = dict(solver_stats)
    stats["solver"] = solver
    stats.setdefault("function_evaluations", stats.get("rhs_calls", 0))
    stats.setdefault("saved_points", saved_points)
    stats.setdefault("rhs_seconds", elapsed_seconds)
    stats.setdefault("total_seconds", elapsed_seconds)
    return stats
