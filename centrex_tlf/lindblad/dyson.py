"""Tabulated Dyson-series steps for time-dependent drives (``solver="dyson"``).

Between two switches the generator is a constant diagonal plus a few smooth
real drive functions times constant matrices. The propagator of one step is
expanded in those functions with the fast phases integrated exactly, so steps
are limited by the drive strength and the decay rate, not by detunings and
level splittings as in the explicit ODE solvers. Steps of equal length under
equal static conditions share one table, and all initial states of a parameter
point share every step.
"""

from __future__ import annotations

import math
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import cache
from typing import Any

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from threadpoolctl import threadpool_limits

from ._drive import DriveProgram
from .dense import _RATES, _matrix_state_batch, _native_threads, _packed_batch, _sample_times
from .integral_output import FULL_AND_INTEGRAL_OUTPUT, INTEGRAL_OUTPUTS
from .plan_static import PreparedLindbladProblem

__all__: list[str] = []

_POWERS = 4
# Interpolation points of the drive inside a step, in units of half a step.
_FIT_NODES = np.cos(np.pi * (2 * np.arange(_POWERS) + 1) / (2 * _POWERS))
_FIT = np.linalg.inv(np.vander(_FIT_NODES, _POWERS, increasing=True))
# Longest first step: decay probability and drive angle per step.
_MAX_DECAY, _MAX_ANGLE = 0.8, 1.0
_MAX_NODES = 512
# Initial states of one parameter point solved together. A fixed number keeps
# results independent of the thread count.
_MAX_STATES = 32
# An interval length used this often gets a table of its own.
_SHARED_REMAINDERS = 6
# Series terms allowed for a prescribed step, and when choosing one: steps that
# need more than about this many are slower than shorter steps.
_MAX_TERMS, _GOOD_TERMS = 1500, 120
# Trial steps shrink by the golden ratio, so that two of them rarely share a resonance.
# Automatic steps may be this much shorter than necessary to avoid resonances.
_QUIET_RANGE = 0.75
# Largest step in each interval and series cutoff, relative to the previous trial.
_REFINE, _TIGHTEN = 0.7, 0.2
_SHORTEN = 0.5 * (math.sqrt(5) - 1)
# Raised by the Rust extension when a step needs too many series terms.
_TOO_LONG = "step too long"


@cache
def _nodes(count: int) -> np.ndarray:
    return np.polynomial.legendre.leggauss(count)[0]


class _Model:
    """Everything that is common to all parameter points of a prepared problem."""

    def __init__(self, prepared: PreparedLindbladProblem):
        plan = prepared.hamiltonian_plan
        if plan.get("kind") != "decomposed":
            raise ValueError("dyson requires hamiltonian_representation='decomposed'")
        self.n = n = int(prepared.layout.n)
        self.program = DriveProgram(prepared.parameter_graph, plan["coefficients"])
        static = np.asarray(plan["static_matrix"], complex)
        self.static = 0.5 * (static + static.conj().T)
        self.basis = np.zeros((len(plan["coefficients"]), n, n), complex)
        for k, coefficient in enumerate(plan["coefficients"]):
            for term in coefficient["basis_terms"]:
                self.basis[k, term["i"], term["j"]] += complex(term["re"], term["im"])
        self.decay = np.asarray(prepared.source_decay_rates, float)
        self.branch = np.zeros((n, n))
        for target, entries in enumerate(prepared.incoming_transfers_by_target):
            for entry in entries:
                self.branch[target, entry["source"]] += entry["rate"]

    def hermitian(self, coefficient: complex, k: int) -> np.ndarray:
        """Hamiltonian contribution of one coefficient value."""
        upper = coefficient * self.basis[k]
        diagonal = np.diag(np.diag(upper).real)
        off = np.triu(upper, 1)
        return off + off.conj().T + diagonal


@dataclass
class _Static:
    """Static conditions between switches, shared by all intervals that have them."""

    diagonal: np.ndarray
    channels: np.ndarray
    norms: np.ndarray
    basis: np.ndarray | None
    # Drive functions g = weights @ (functions - offsets); a constant channel is last.
    weights: np.ndarray
    offsets: np.ndarray
    constant: bool
    spread: float
    # Sizes of the drive functions, and the combinations of them that are kept.
    size: np.ndarray
    kept: np.ndarray


class _Refined(Exception):
    """The drive had a component that earlier samples missed; start the run again."""


@dataclass
class _Run:
    saved: np.ndarray
    integral: np.ndarray
    final: np.ndarray
    steps: int
    tables: int
    direct: int
    terms: tuple[int, int]
    # Longest step taken in every interval.
    longest: np.ndarray


class _Point:
    """One parameter point: its intervals between switches and saved times."""

    def __init__(self, model: _Model, base: list[Any], times: np.ndarray, span: Any):
        self.model, self.base, self.span = model, base, span
        self.length = span[1] - span[0]
        switches, varying = model.program.analyze(base, span)
        edges = np.unique(np.r_[span, switches, times])
        tolerance = max(1e-12 * self.length, 8 * np.spacing(np.max(np.abs(span))))
        self.edges = edges[np.r_[True, np.diff(edges) > tolerance]]
        if len(self.edges) > 1 and span[1] - self.edges[-1] <= tolerance:
            self.edges[-1] = span[1]
        # Index of the edge that stands for each saved time.
        right = np.clip(np.searchsorted(self.edges, times), 1, max(1, len(self.edges) - 1))
        if len(self.edges) > 1:
            nearer_left = times - self.edges[right - 1] < self.edges[right] - times
            self.save_edges = right - nearer_left
        else:
            self.save_edges = np.zeros(len(times), int)
        self.varying = np.flatnonzero(varying)
        self.static: list[_Static] = []
        self.kind = np.zeros(max(0, len(self.edges) - 1), int)
        if len(self.kind):
            self._classify()

    def _classify(self) -> None:
        middles = 0.5 * (self.edges[1:] + self.edges[:-1])
        values, self.switches = self.model.program.record(self.base, middles)
        constant = np.setdiff1d(np.arange(len(values)), self.varying)
        signature = np.vstack(
            [*self.switches, values[constant].real, values[constant].imag, 0 * middles]
        )
        _, first, self.kind = np.unique(signature, axis=1, return_index=True, return_inverse=True)
        self.kind = self.kind.ravel()
        # Irregular times, since a periodic drive can vanish at evenly spaced ones.
        lengths = np.diff(self.edges)
        counts = np.clip(np.ceil(lengths / self.length * 2048).astype(int), 16, 2048)
        interval = np.repeat(np.arange(len(lengths)), counts)
        rank = np.arange(len(interval)) - np.repeat(np.cumsum(counts) - counts, counts)
        place = np.mod(0.5 + rank * 0.6180339887498949 + interval * 0.7548776662466927, 1.0)
        times = self.edges[interval] + lengths[interval] * (1e-9 + (1 - 2e-9) * place)
        self.sampled = times, interval
        samples = self._functions(times, interval)
        self.frozen, self.samples = [], []
        for k, at in enumerate(first):
            h0 = self.model.static.copy()
            for c in constant:
                h0 += self.model.hermitian(values[c, at], c)
            self.frozen.append(h0)
            self.samples.append(samples[:, self.kind[interval] == k])
            self.static.append(self._static(h0, self.samples[k]))

    def _functions(self, times: np.ndarray, interval: np.ndarray) -> np.ndarray:
        """Real and imaginary parts of the varying coefficients."""
        if not len(self.varying):
            return np.empty((0, len(times)))
        values = self.model.program.evaluate(self.base, times, interval, self.switches)
        values = values[self.varying]
        return np.concatenate([values.real, values.imag])

    def _static(self, h0: np.ndarray, samples: np.ndarray) -> _Static:
        model, n = self.model, self.model.n
        parts = [model.hermitian(1.0, k) for k in self.varying]
        parts += [model.hermitian(1j, k) for k in self.varying]
        parts = np.array(parts, complex).reshape(-1, n, n)
        eye = np.eye(n, dtype=bool)
        # A varying level energy contributes its mean to the static diagonal.
        means = samples.mean(axis=1) if samples.size else np.zeros(len(parts))
        on, off = np.where(eye, parts, 0), np.where(eye, 0, parts)
        h0 = h0 + np.tensordot(means, on, 1)
        matrices = np.concatenate([off, on])
        functions = np.concatenate([samples, samples - means[:, None]])
        offsets = np.r_[0 * means, means]
        # Combine functions that are proportional to each other, such as the
        # X and Z couplings of one beam, into as few channels as possible.
        size = np.sqrt((np.abs(matrices) ** 2).sum((1, 2)))
        weights = np.empty((0, len(size)))
        kept = np.empty((len(size), 0))
        if len(size) and size.any() and functions.any():
            u = np.linalg.svd(size[:, None] * functions, full_matrices=False)[0]
            g = np.abs(u.T @ (size[:, None] * functions)).max(axis=1)
            keep = (g > 1e-13 * g.max()) & (g * self.length > 1e-11)
            weights, kept = u.T[keep] * size, u[:, keep]
            inverse = np.divide(1.0, size, out=np.zeros_like(size), where=size > 0)
            matrices = np.tensordot(u.T[keep] * inverse, matrices, 1)
        else:
            matrices = np.empty((0, n, n), complex)
        # Static couplings between levels with equal decay rates are diagonalized.
        # The others become a channel with a constant drive.
        scale = max(model.decay.max(), 1.0 / self.length)
        same = np.abs(model.decay[:, None] - model.decay) <= 1e-9 * scale
        coupled = np.where(eye | ~same, 0, h0)
        rest = np.where(same, 0, h0)
        constant = bool(rest.any())
        if constant:
            matrices = np.concatenate([matrices, rest[None]])
        energy, basis = np.diag(h0).real.copy(), None
        if coupled.any():
            basis = np.eye(n, dtype=complex)
            count, label = connected_components(coo_matrix(coupled != 0), directed=False)
            for c in range(count):
                index = np.flatnonzero(label == c)
                if len(index) > 1:
                    center = energy[index].mean()
                    block = coupled[np.ix_(index, index)] + np.diag(energy[index] - center)
                    shift, vectors = np.linalg.eigh(block)
                    energy[index] = shift + center
                    basis[np.ix_(index, index)] = vectors
            matrices = basis.conj().T @ matrices @ basis
        top = np.abs(matrices).max((1, 2), initial=0.0)
        matrices[np.abs(matrices) < 1e-15 * top[:, None, None]] = 0
        # Only frequency differences inside connected groups of levels matter.
        pattern = (np.abs(matrices).sum(axis=0) + np.abs(coupled)) > 0
        count, label = connected_components(coo_matrix(pattern), directed=False)
        spread = max((np.ptp(energy[label == c]) for c in range(count)), default=0.0)
        members = np.bincount(label)
        reference = energy[members[label] > 1] if (members > 1).any() else energy
        return _Static(
            diagonal=-1j * (energy - reference.mean()) - 0.5 * model.decay,
            channels=np.ascontiguousarray(matrices),
            norms=np.array([np.linalg.norm(m, 2) for m in matrices]),
            basis=basis,
            weights=weights,
            offsets=offsets,
            constant=constant,
            spread=float(spread),
            size=size,
            kept=kept,
        )

    def _drive(self, times: np.ndarray, interval: np.ndarray, channels: int) -> np.ndarray:
        functions = self._functions(times, interval)
        functions = np.concatenate([functions, functions])
        kinds = self.kind[interval]
        g = np.zeros((channels, len(times)))
        refined = False
        for k, static in enumerate(self.static):
            at = np.flatnonzero(kinds == k)
            # Nothing may be lost in the reduction to channels at any time that is used.
            scaled = static.size[:, None] * (functions[:, at] - static.offsets[:, None])
            lost = np.abs(scaled - static.kept @ (static.kept.T @ scaled)).max(0, initial=0.0)
            limit = max(1e-10 * np.abs(scaled).max(initial=0.0), 1e-9 / self.length)
            if lost.max(initial=0.0) > limit:
                worst = at[np.argsort(lost)[-256:]]
                half = len(functions) // 2
                self.samples[k] = np.concatenate([self.samples[k], functions[:half, worst]], 1)
                self.static[k] = self._static(self.frozen[k], self.samples[k])
                refined = True
                continue
            count = len(static.weights)
            if count:
                g[:count, at] = static.weights @ (functions[:, at] - static.offsets[:, None])
            if static.constant:
                g[count, at] = 1.0
        if refined:
            raise _Refined
        return g

    def first_step(self) -> float:
        """Longest step worth trying."""
        step = self.length
        self.couplings = []
        if self.model.decay.max() > 0:
            step = min(step, _MAX_DECAY / self.model.decay.max())
        times, interval = self.sampled
        channels = max(len(s.norms) for s in self.static)
        g = np.abs(self._drive(times, interval, channels))
        for k, static in enumerate(self.static):
            largest = g[: len(static.norms), self.kind[interval] == k]
            angle = (static.norms[:, None] * largest).sum(0)
            self._note_couplings(static, largest.max(axis=1, initial=0.0))
            if angle.size and angle.max() > 0:
                step = min(step, _MAX_ANGLE / angle.max())
            if static.spread > 0:
                step = min(step, (_MAX_NODES - 16) / (0.62 * static.spread))
        return step

    def _note_couplings(self, static: _Static, largest: np.ndarray) -> None:
        rabi = np.tensordot(largest, np.abs(static.channels), 1)
        i, j = np.nonzero(np.triu(rabi, 1))
        split = np.abs(static.diagonal.imag[i] - static.diagonal.imag[j])
        width = 0.5 * (self.model.decay[i] + self.model.decay[j]) + rabi[i, j]
        self.couplings.append(np.stack([rabi[i, j], split, width]))

    def quiet_step(self, step: float) -> float:
        """Step of at most `step` for which adding decayed population in pulses does least harm.

        Decayed population returns to the lower levels at the ends of the steps instead of
        continuously. For a level pair with splitting D and damping w this replaces
        1/z, z = w + iD, by h/2 coth(hz/2): very wrong at resonances (D a multiple of 1/h)
        and off by 1/z halfway between them, whatever the step.
        """
        rabi, split, width = np.concatenate(self.couplings, axis=1)
        used = (rabi > 0) & (split > 0)
        if not (self.model.decay.any() and used.any()):
            return step
        rabi, split, z = rabi[used], split[used], (width + 1j * split)[used]
        trial = step * np.linspace(1.0, _QUIET_RANGE, 200)
        half = 0.5 * trial[:, None]
        error = half / np.tanh(half * z) - 1 / z
        return float(trial[np.argmin((np.abs(rabi / split * error) ** 2).sum(axis=1))])

    def run(self, *args: Any) -> _Run:
        for _ in range(4 * len(self.varying) + 4):
            try:
                return self._run(*args)
            except _Refined:
                continue
        raise RuntimeError("dyson could not reduce this drive; use an ODE solver")

    def _run(
        self,
        solver: Any,
        rho: np.ndarray,
        step: float,
        output: _Output,
        tol: float,
        maxiters: int,
        max_terms: int,
        limits: np.ndarray | None = None,
    ) -> _Run:
        """Solve with steps of at most ``step``, and at most ``limits`` per interval."""
        lengths = np.diff(self.edges)
        limits = np.full(len(lengths), np.inf) if limits is None else limits
        if (lengths / np.minimum(step, limits)).sum() > maxiters + len(self.edges):
            raise RuntimeError(
                f"dyson needs more than maxiters={maxiters} steps; raise maxiters, loosen "
                "abstol/reltol or use an ODE solver"
            )
        # Whole steps first. What is left of an interval becomes one shorter step,
        # with a shared table if the same interval length recurs often enough.
        names = np.stack([self.kind, np.rint(lengths / self.length * 1e9)], axis=1)
        _, group, uses = np.unique(names, axis=0, return_inverse=True, return_counts=True)
        shared = uses[group.ravel()] >= _SHARED_REMAINDERS
        whole = np.floor(lengths / step + 1e-6).astype(int)
        exact = (lengths - whole * step <= 1e-6 * step) & (whole > 0)
        count = whole
        size = np.where(exact, lengths / np.maximum(count, 1), step)
        rest = np.where(exact, 0.0, lengths - count * step)
        # Intervals that this layout does not divide finely enough get equal steps and a
        # shorter one. Equal steps alone would share resonances between trials.
        even = np.where(count > 0, size, rest) > limits * (1 + 1e-9)
        pieces = np.ceil(lengths / np.minimum(step, limits) - _SHORTEN - 1e-9).astype(int)
        count = np.where(even, np.maximum(pieces, 1), count)
        size = np.where(even, lengths / (count + _SHORTEN), size)
        rest = np.where(even, lengths - count * size, rest)
        # A few steps of a length that is used nowhere else need no table.
        alone = even & ~shared & (count < 8)
        tables: list[tuple[int, float]] = []
        numbers: dict[tuple[int, int], int] = {}
        starts, sizes, intervals, index = [], [], [], []
        remainders: list[int] = []
        done = np.zeros(len(self.edges), int)
        for i, m in enumerate(count):
            if alone[i]:
                starts.append(self.edges[i] + size[i] * np.arange(m))
                sizes.append(np.full(m, size[i]))
                intervals.append(np.full(m, i))
                index.append(-1 - len(remainders) - np.arange(m))
                remainders.extend([i] * m)
            elif m:
                key = (int(self.kind[i]), round(size[i] / step * 1e9))
                if key not in numbers:
                    numbers[key] = len(tables)
                    tables.append((key[0], float(size[i])))
                starts.append(self.edges[i] + size[i] * np.arange(m))
                sizes.append(np.full(m, size[i]))
                intervals.append(np.full(m, i))
                index.append(np.full(m, numbers[key]))
            if rest[i] > 0:
                starts.append([self.edges[i + 1] - rest[i]])
                sizes.append([rest[i]])
                intervals.append([i])
                if shared[i]:
                    key = (int(self.kind[i]), -1 - round(rest[i] / step * 1e9))
                    if key not in numbers:
                        numbers[key] = len(tables)
                        tables.append((key[0], float(rest[i])))
                    index.append([numbers[key]])
                else:
                    index.append([-1 - len(remainders)])
                    remainders.append(i)
            done[i + 1] = done[i] + m + (rest[i] > 0)
        start, h, interval, table = map(np.concatenate, (starts, sizes, intervals, index))
        table = np.where(table < 0, len(tables) - 1 - table, table)
        channels = max(1, max(len(s.norms) for s in self.static))
        tabulated = table < len(tables)
        coefficients = np.zeros((len(start), channels, _POWERS))
        times = start[tabulated, None] + 0.5 * h[tabulated, None] * (_FIT_NODES + 1)
        g = self._drive(times.ravel(), np.repeat(interval[tabulated], _POWERS), channels)
        fitted = g.reshape(channels, -1, _POWERS) @ _FIT.T
        coefficients[tabulated] = fitted.transpose(1, 0, 2)
        table_input = []
        for k, (kind, width) in enumerate(tables):
            used = len(self.static[kind].norms)
            largest = np.abs(coefficients[table == k, :used]).max(axis=0).ravel()
            table_input.append((kind, width, self._node_count(kind, width), largest))
        direct_input = []
        if remainders:
            single = ~tabulated
            kinds = self.kind[interval[single]]
            nodes = [self._node_count(k, x) for k, x in zip(kinds, h[single], strict=True)]
            offsets = np.r_[0, np.cumsum(nodes)]
            times = np.concatenate(
                [
                    a + 0.5 * x * (_nodes(q) + 1)
                    for a, x, q in zip(start[single], h[single], nodes, strict=True)
                ]
            )
            g = self._drive(times, np.repeat(interval[single], nodes), channels)
            for k, (kind, width, q) in enumerate(zip(kinds, h[single], nodes, strict=True)):
                used = len(self.static[kind].norms)
                values = g[:used, offsets[k] : offsets[k + 1]].ravel()
                direct_input.append((int(kind), float(width), q, values))
        saved, integral, final, terms = solver(
            [(s.diagonal, s.channels, s.norms, s.basis) for s in self.static],
            table_input,
            direct_input,
            table.astype(np.int64),
            coefficients.reshape(len(start), -1),
            output.watched.tolist(),
            np.ascontiguousarray(self.model.branch[:, output.watched]),
            output.weights,
            rho,
            output.pick.tolist(),
            output.sign,
            done[self.save_edges].tolist(),
            min(1e-6, max(1e-15, 0.1 * tol / math.sqrt(len(start)))),
            max_terms,
        )
        shape = (len(rho), len(self.save_edges))
        return _Run(
            saved.reshape(*shape, -1), integral.reshape(shape), final, len(start), len(tables),
            len(direct_input), terms, np.where(count > 0, size, rest),
        )  # fmt: skip

    def _node_count(self, kind: int, step: float) -> int:
        count = max(10.0, 12 + 0.62 * self.static[kind].spread * step)
        if count > 4096:
            raise ValueError(f"dyson {_TOO_LONG} for the level splittings")
        return 4 * math.ceil(count / 4)


class _Output:
    """Which entries of the split density matrix are saved, and the integral."""

    def __init__(self, model: _Model, output: str, indices: Any, weights: Any):
        n = model.n
        weighted = output in INTEGRAL_OUTPUTS | _RATES or output == FULL_AND_INTEGRAL_OUTPUT
        if not weighted and output not in {"full", "populations", "selected"}:
            raise ValueError(f"unsupported dyson output {output!r}")
        if (indices is not None) != (output == "selected"):
            raise ValueError("output_indices is required only for output='selected'")
        if (weights is not None) != weighted:
            raise ValueError("integral_weights is required only for weighted outputs")
        self.name = output
        level = np.zeros(n)
        for i, value in weights or ():
            if not 0 <= i < n:
                raise IndexError(f"index {i} out of bounds for size {n}")
            if not np.isfinite(value):
                raise ValueError("integral weights must be finite")
            level[i] += float(value)
        self.level = level
        self.integrated = output in INTEGRAL_OUTPUTS or output == FULL_AND_INTEGRAL_OUTPUT
        self.watched = np.flatnonzero((model.decay > 0) | ((level != 0) & self.integrated))
        self.weights = level[self.watched] if self.integrated else np.zeros(len(self.watched))
        diagonal = np.arange(n) * (n + 1)
        if output in {"full", FULL_AND_INTEGRAL_OUTPUT}:
            i, j = np.triu_indices(n, 1)
            self.pick = np.r_[diagonal, np.stack([i * n + j, n * n + i * n + j], 1).ravel()]
        elif output == "populations":
            self.pick = diagonal
        elif output == "selected":
            pairs = np.asarray(indices, int).reshape(-1, 2)
            if not len(pairs):
                raise ValueError("output_indices must be nonempty")
            if pairs.min() < 0 or pairs.max() >= n:
                raise IndexError(f"output_indices out of bounds for size {n}")
            flat = pairs[:, 0] * n + pairs[:, 1]
            self.pick = np.stack([flat, n * n + flat], 1).ravel()
        elif output in _RATES:
            self.pick = diagonal
        else:
            self.pick = np.empty(0, int)
        self.sign = np.ones(len(self.pick))

    def values(self, run: _Run) -> np.ndarray:
        if self.name in INTEGRAL_OUTPUTS:
            return run.integral[..., None]
        if self.name == FULL_AND_INTEGRAL_OUTPUT:
            return np.concatenate([run.saved, run.integral[..., None]], axis=-1)
        if self.name in _RATES:
            return (run.saved @ self.level)[..., None]
        if self.name == "selected":
            return run.saved[..., ::2] + 1j * run.saved[..., 1::2]
        return run.saved


def _difference(coarse: _Run, fine: _Run) -> float:
    """Largest change of any density-matrix entry or (relative above 1) integral."""
    density = max(
        np.abs(coarse.final - fine.final).max(initial=0.0),
        np.abs(coarse.saved - fine.saved).max(initial=0.0),
    )
    scale = np.maximum(1.0, np.abs(fine.integral))
    return max(density, (np.abs(coarse.integral - fine.integral) / scale).max(initial=0.0))


def _solve_point(
    model: _Model,
    solver: Any,
    overrides: Mapping[int, complex],
    packed: np.ndarray,
    unpack: Any,
    times: np.ndarray,
    span: tuple[float, float],
    output: _Output,
    tol: float,
    step: float | None,
    maxiters: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    point = _Point(model, model.program.slots(overrides), times, span)
    rho = np.ascontiguousarray(unpack(packed))
    if not len(point.kind):
        flat = np.concatenate([rho.real, rho.imag], axis=1).reshape(len(rho), -1)
        saved = np.repeat(flat[:, None, output.pick], len(times), axis=1)
        run = _Run(saved, np.zeros((len(rho), len(times))), flat, 0, 0, 0, (0, 0), np.empty(0))
        return output.values(run), dict(
            step=0.0, error=0.0, steps=0, tables=0, direct=0, terms=(0, 0)
        )
    error, total = math.nan, 0
    if step is not None:
        h = step
        run = point.run(solver, rho, h, output, _TIGHTEN * tol, maxiters, _MAX_TERMS)
        total = run.steps
    else:
        h, coarse = point.quiet_step(point.first_step()), None
        limits, accuracy = None, tol
        while True:
            try:
                run = point.run(solver, rho, h, output, accuracy, maxiters, _GOOD_TERMS, limits)
            except ValueError as problem:
                if _TOO_LONG not in str(problem):
                    raise
                coarse, limits, h = None, None, point.quiet_step(_SHORTEN * h)
                continue
            total += run.steps
            if coarse is not None:
                error = _difference(coarse, run)
                if error <= tol:
                    break
            # Every interval must be divided more finely and the series cut off later, or
            # the next solution would repeat this one's error.
            limits, accuracy = _REFINE * run.longest, _TIGHTEN * accuracy
            coarse, h = run, point.quiet_step(_SHORTEN * h)
    if not (np.isfinite(run.saved).all() and np.isfinite(run.final).all()):
        raise RuntimeError("nonfinite dyson solution; use a shorter dyson_step or an ODE solver")
    return output.values(run), dict(
        step=h, error=error, steps=total, tables=run.tables, direct=run.direct, terms=run.terms
    )


def _solve_dyson_batch(
    prepared: PreparedLindbladProblem,
    rho0_batch: Any,
    t_span: Sequence[float],
    *,
    parameter_batch: Any = None,
    parameter_slots: Any = None,
    saveat: Any = None,
    save_start: bool = True,
    output: str = "populations",
    output_indices: Any = None,
    output_when: str = "final",
    integral_weights: Any = None,
    integral_method: str = "solver",
    integral_saveat: Any = None,
    stop_event: Any = None,
    abstol: float = 1e-7,
    reltol: float = 1e-4,
    maxiters: int = 100_000,
    dyson_step: float | None = None,
    collect_stats: bool = False,
    parallel: bool = True,
    threads: int | None = None,
    metadata: Mapping[str, Any] | None = None,
    _grid: bool = False,
) -> Any:
    from .batch import LindbladBatchResult, _parameter_slot_indices, _parameter_slot_names

    if stop_event is not None:
        raise ValueError("dyson does not support terminal events; use an ODE solver")
    if integral_method != "solver" or integral_saveat is not None:
        raise ValueError(
            "dyson integrates along its own steps; sampled quadrature is not supported"
        )
    if output_when not in {"final", "saveat"}:
        raise ValueError("output_when must be 'final' or 'saveat'")
    if output_when == "saveat" and saveat is None:
        raise ValueError("output_when='saveat' requires explicit saveat values")
    if output in _RATES and output_when != "saveat":
        raise ValueError(f"output={output!r} requires output_when='saveat'")
    if threads is not None and threads <= 0:
        raise ValueError("threads must be positive when provided")
    if dyson_step is not None and not (np.isfinite(dyson_step) and dyson_step > 0):
        raise ValueError("dyson_step must be positive and finite")
    tol = float(abstol) + float(reltol)
    if not (np.isfinite(tol) and tol > 0 and abstol >= 0 and reltol >= 0):
        raise ValueError("abstol and reltol must be nonnegative and not both zero")
    if len(t_span) != 2:
        raise ValueError("t_span must contain two values")
    try:
        from ..centrex_tlf_rust import solve_dyson_py
    except ImportError as error:
        raise RuntimeError(
            "dyson requires the updated Rust extension; rebuild/reinstall centrex-tlf"
        ) from error
    span = (float(t_span[0]), float(t_span[1]))
    times = _sample_times(span, saveat, save_start, output_when)
    packed = _packed_batch(prepared.layout, rho0_batch)
    if not len(packed):
        raise ValueError("rho0_batch must contain at least one trajectory")
    if (parameter_batch is None) != (parameter_slots is None):
        raise ValueError("parameter_batch and parameter_slots must be provided together")
    slots = _parameter_slot_indices(prepared, parameter_slots)
    names = _parameter_slot_names(parameter_slots)
    if len(set(slots)) != len(slots):
        raise ValueError("duplicate parameter slots")
    parameter_values = None
    if parameter_batch is not None:
        parameter_values = np.asarray(parameter_batch, complex)
        rows = len(parameter_values) if _grid else len(packed)
        if parameter_values.shape != (rows, len(slots)) or not np.isfinite(parameter_values).all():
            raise ValueError(
                "parameter_batch must be finite with shape (trajectories, parameter_slots)"
            )
    model = _Model(prepared)
    request = _Output(model, output, output_indices, integral_weights)
    points = len(parameter_values) if _grid and parameter_values is not None else len(packed)
    total = points * len(packed) if _grid else points
    # Rows with equal parameters share every step.
    groups: dict[tuple[complex, ...], list[int]] = {}
    for i in range(points):
        key = () if parameter_values is None else tuple(parameter_values[i])
        groups.setdefault(key, []).append(i)
    tasks = []
    for key, members in groups.items():
        overrides = dict(zip(slots, key, strict=True))
        if _grid:
            for a in range(0, len(packed), _MAX_STATES):
                states = np.arange(a, min(a + _MAX_STATES, len(packed)))
                tasks.append((overrides, states, [m * len(packed) + states for m in members]))
        else:
            for a in range(0, len(members), _MAX_STATES):
                states = np.asarray(members[a : a + _MAX_STATES])
                tasks.append((overrides, states, [states]))
    begin = time.perf_counter()
    workers = min(_native_threads() if threads is None else threads, len(tasks)) if parallel else 1

    def work(task: Any) -> Any:
        overrides, states, _ = task
        return _solve_point(
            model, solve_dyson_py, overrides, packed[states], prepared.layout.unpack_batch, times,
            span, request, tol, dyson_step, int(maxiters),
        )  # fmt: skip

    values: np.ndarray | None = None
    steps, errors = np.empty(total), np.empty(total)
    stats = []

    def accept(task: Any, result: Any) -> None:
        nonlocal values
        data, info = result
        if values is None:
            values = np.empty((total, *data.shape[1:]), data.dtype)
        for target in task[2]:
            values[target], steps[target], errors[target] = data, info["step"], info["error"]
        if collect_stats:
            stats.append(info)

    with threadpool_limits(limits=1):
        if workers == 1:
            for task in tasks:
                accept(task, work(task))
        else:
            with ThreadPoolExecutor(workers) as pool:
                try:
                    for task, result in zip(tasks, pool.map(work, tasks), strict=True):
                        accept(task, result)
                except BaseException:
                    pool.shutdown(wait=False, cancel_futures=True)
                    raise
    assert values is not None
    if output_when == "final":
        values = values[:, 0]
    seconds = time.perf_counter() - begin
    return LindbladBatchResult(
        t=times,
        values=values,
        output=output,
        output_indices=None if output_indices is None else list(output_indices),
        trajectory_count=total,
        parameter_slots=names,
        parameter_values=(
            np.repeat(parameter_values, len(packed), axis=0)
            if _grid and parameter_values is not None
            else parameter_values
        ),
        solver_stats=(
            dict(
                solver="dyson",
                backend="rust",
                workers=workers,
                saved_points=len(times),
                total_seconds=seconds,
                function_evaluations=0,
                # All steps taken, including those of coarser trial solutions.
                steps=sum(s["steps"] for s in stats),
                tables=sum(s["tables"] for s in stats),
                directly_computed_steps=sum(s["direct"] for s in stats),
                largest_term_counts=tuple(max(s["terms"][k] for s in stats) for k in (0, 1)),
            )
            if collect_stats
            else None
        ),
        metadata={
            **({} if metadata is None else dict(metadata)),
            "dyson_step": steps,
            "dyson_error_estimate": errors,
        },
    )


def _solve_dyson_single(
    prepared: PreparedLindbladProblem, rho0: Any, t_span: Sequence[float], **kwargs: Any
) -> Any:
    from .solve import LindbladObservableResult, LindbladResult

    if (
        kwargs.get("saveat") is None
        and kwargs.get("output_when") == "saveat"
        and kwargs.get("output") not in INTEGRAL_OUTPUTS | _RATES
    ):
        kwargs["saveat"] = np.unique(np.asarray(t_span, float))
    result = _solve_dyson_batch(
        prepared, _matrix_state_batch(prepared.layout, rho0), t_span, parallel=False, **kwargs
    )
    stats = result.solver_stats
    if stats is not None:
        stats["dyson_step"] = float(result.metadata["dyson_step"][0])
        stats["dyson_error_estimate"] = float(result.metadata["dyson_error_estimate"][0])
    data = result.values[0]
    if result.output == "full":
        return LindbladResult(
            result.t, data[None] if data.ndim == 1 else data, prepared.layout, stats
        )
    if result.output in INTEGRAL_OUTPUTS | _RATES:
        data = data[..., 0]
    return LindbladObservableResult(result.t, data, result.output, result.output_indices, stats)


def _dyson_grid_scan(
    prepared: PreparedLindbladProblem,
    rho0: Any,
    t_span: Sequence[float],
    scan: Mapping[Any, Any],
    kwargs: dict[str, Any],
) -> Any:
    from .batch import _parameter_slot_names

    axes = [np.asarray(a, complex).reshape(-1) for a in scan.values()]
    if any(len(a) == 0 for a in axes):
        raise ValueError("scan axes must be non-empty")
    batch = kwargs.pop("rho0_batch", None)
    if batch is not None:
        if rho0 is not None:
            raise ValueError("pass rho0=None when supplying rho0_batch to a dyson grid")
        packed = _packed_batch(prepared.layout, batch)
    elif rho0 is None:
        raise ValueError("pass rho0, or rho0=None with rho0_batch")
    elif np.asarray(rho0).ndim == 1:
        packed = _packed_batch(prepared.layout, rho0)
    else:
        packed = _matrix_state_batch(prepared.layout, rho0)
    mesh = np.meshgrid(*axes, indexing="ij")
    result = _solve_dyson_batch(
        prepared,
        packed,
        t_span,
        parameter_slots=list(scan),
        parameter_batch=np.stack([a.ravel() for a in mesh], axis=1),
        _grid=True,
        **kwargs,
    )
    names = _parameter_slot_names(list(scan)) or []
    result.metadata.update(
        scan_kind="grid",
        grid_shape=tuple(len(a) for a in axes),
        grid_axes=dict(zip(names, axes, strict=True)),
        compact_grid=False,
        initial_condition_count=len(packed),
        trajectory_order="parameter_point_then_initial_state",
    )
    return result
