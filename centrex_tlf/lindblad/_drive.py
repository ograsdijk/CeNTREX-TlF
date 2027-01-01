"""Piecewise-smooth drives read from a prepared problem's parameter graph.

One parameter point is analysed in two passes. :meth:`DriveProgram.analyze`
finds every switching time and labels each Hamiltonian coefficient as constant
between switches or varying. :meth:`DriveProgram.evaluate` then gives coefficient
values on arrays of times. Switching helpers are evaluated at the middle of the
interval between two switches, so rounding at a boundary cannot pick a side.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

from .helper_functions import HelperFunctionId as Helper
from .helper_functions import rabi_from_intensity
from .ir import BuiltinFunctionId as Builtin
from .ir import InstructionOp as Op
from .ir import decode_runtime_value

__all__: list[str] = []

_MAX_SWITCHES = 1_000_000
_RELATIONS = {
    Op.GT: np.greater,
    Op.GE: np.greater_equal,
    Op.LT: np.less,
    Op.LE: np.less_equal,
    Op.EQ: np.equal,
    Op.NE: np.not_equal,
}
_BINARY: dict[Op, Callable[[Any, Any], Any]] = {
    Op.ADD: lambda a, b: a + b,
    Op.SUB: lambda a, b: a - b,
    Op.MUL: lambda a, b: a * b,
    Op.DIV: lambda a, b: a / b,
    Op.POW: lambda a, b: a**b,
}
_BUILTINS = {
    Builtin.SIN: np.sin,
    Builtin.COS: np.cos,
    Builtin.TAN: np.tan,
    Builtin.EXP: np.exp,
    Builtin.ABS: np.abs,
    Builtin.REAL: np.real,
    Builtin.IMAG: np.imag,
}
# Helpers whose output is constant between their switches.
_GATES = {
    Helper.SQUARE_WAVE,
    Helper.VARIABLE_ON_OFF,
    Helper.VARIABLE_ON_OFF_DUTY,
    Helper.ALTERNATING_SIGN,
}
_TURN = 2.0 * math.pi


def _gaussian_2d(x, y, amplitude, mx, my, sx, sy):
    return amplitude * np.exp(-((x - mx) ** 2 / (2 * sx * sx) + (y - my) ** 2 / (2 * sy * sy)))


def _gaussian_2d_rotated(x, y, amplitude, mx, my, sx, sy, theta):
    c, s = np.cos(theta), np.sin(theta)
    a = c * c / (2 * sx * sx) + s * s / (2 * sy * sy)
    b = np.sin(2 * theta) / (2 * sx * sx) - np.sin(2 * theta) / (2 * sy * sy)
    d = s * s / (2 * sx * sx) + c * c / (2 * sy * sy)
    dx, dy = x - mx, y - my
    return amplitude * np.exp(-(a * dx * dx + b * dx * dy + d * dy * dy))


def _multipass(x, y, amplitudes, xlocs, ylocs, sx, sy):
    if not len(amplitudes) == len(xlocs) == len(ylocs):
        raise ValueError("multipass amplitudes and locations need equal lengths")
    return sum(
        _gaussian_2d(x, y, a, xl, yl, sx, sy)
        for a, xl, yl in zip(amplitudes, xlocs, ylocs, strict=True)
    )


_RABI_PER_ROOT_INTENSITY = rabi_from_intensity(1.0, 1.0, 1.0)


def _rabi(intensity, coupling, *dipole):
    if not dipole:
        dipole = (rabi_from_intensity(1.0, 1.0) / _RABI_PER_ROOT_INTENSITY,)
    return np.sqrt(intensity) * _RABI_PER_ROOT_INTENSITY * coupling * dipole[0]


def _pchip(x, grid, values):
    from scipy.interpolate import PchipInterpolator

    if len(grid) == 1:
        return np.full(np.shape(x), values[0])

    return PchipInterpolator(grid, values, extrapolate=True)(x)


def _polarization_modulation(t, gamma, omega):
    theta = 0.5 * gamma * np.sin(omega * t)
    return 0.5 * (1 + 1j) * (np.cos(theta) + np.sin(theta))


_SMOOTH: dict[Helper, Callable[..., Any]] = {
    Helper.GAUSSIAN_1D: lambda x, center, sigma: np.exp(-((x - center) ** 2) / (2 * sigma**2)),
    Helper.GAUSSIAN_2D: _gaussian_2d,
    Helper.GAUSSIAN_2D_ROTATED: _gaussian_2d_rotated,
    Helper.PHASE_MODULATION: lambda t, beta, omega: np.exp(1j * beta * np.sin(omega * t)),
    Helper.RESONANT_POLARIZATION_MODULATION: _polarization_modulation,
    Helper.MULTIPASS_2D_INTENSITY: _multipass,
    Helper.RABI_FROM_INTENSITY: _rabi,
    Helper.MULTIPASS_2D_RABI: lambda *a: _rabi(_multipass(*a[:7]), *a[7:]),
    Helper.GAUSSIAN_BEAM_RABI: lambda *a: _rabi(_gaussian_2d(*a[:7]), *a[7:]),
    Helper.LINEAR_INTERP: lambda x, grid, values: np.interp(x, grid, values),
    Helper.PCHIP_INTERP: _pchip,
}


def _gate(helper: Helper, a: Sequence[Any]) -> Any:
    if helper == Helper.SQUARE_WAVE:
        return np.where(np.sin(a[0] * a[1] + a[2]) >= 0, 1.0, 0.0)
    if helper == Helper.VARIABLE_ON_OFF:
        period = a[1] + a[2]
        return np.where((a[0] / period + a[3] / _TURN) % 1.0 < a[1] / period, 1.0, 0.0)
    if helper == Helper.VARIABLE_ON_OFF_DUTY:
        phase = (a[0] * a[2] + a[3] / _TURN) % 1.0
        return np.where(np.where(phase <= 0, phase + 1.0, phase) < a[1], 1.0, 0.0)
    return np.where(np.floor((a[0] - a[1]) / a[2]) % 2 == 0, 1.0, -1.0)


class _Constant:
    __slots__ = ("value",)

    def __init__(self, value: Any):
        self.value = complex(value)


class _Affine:
    """offset + slope * t"""

    __slots__ = ("offset", "slope")

    def __init__(self, offset: complex, slope: complex):
        self.offset, self.slope = offset, slope


class _Kind:
    def __init__(self, varying: bool):
        self.varying = varying


_STEPWISE, _VARYING = _Kind(False), _Kind(True)


def _real(value: Any) -> Any:
    if isinstance(value, tuple):
        if any(np.any(np.abs(np.imag(v)) > 1e-12) for v in value):
            raise ValueError("drive helpers need real tables and locations")
        return np.array([np.real(v) for v in value])
    return np.real(value)


class DriveProgram:
    """Decoded parameter graph and Hamiltonian coefficients of one problem."""

    def __init__(self, parameter_graph: Mapping[str, Any], coefficients: Sequence[Any]):
        self.names = list(parameter_graph["slot_names"])
        self.base = [decode_runtime_value(v) for v in parameter_graph["base_values"]]
        self.compounds = [
            (c["slot"], self._decode(c["expression"])) for c in parameter_graph["compounds"]
        ]
        self.coefficients = [self._decode(c["expression"]) for c in coefficients]

    @staticmethod
    def _decode(payload: Mapping[str, Any]) -> list[tuple[Op, Any, int]]:
        out = []
        for inst in payload["instructions"]:
            op = Op(inst["op"])
            data: Any = None
            if op == Op.CONST:
                data = complex(inst["re"], inst["im"])
            elif op == Op.SLOT:
                data = inst["index"]
            elif op == Op.BUILTIN_FUNC:
                data = Builtin(inst["function"])
            elif op == Op.HELPER_FUNC:
                data = Helper(inst["function"])
            elif op == Op.TEMP:
                raise ValueError("drive analysis requires a decomposed Hamiltonian")
            out.append((op, data, inst.get("argc", 1)))
        return out

    def slots(self, overrides: Mapping[int, complex]) -> list[Any]:
        base = list(self.base)
        for index, value in overrides.items():
            base[index] = value
        return base

    # -- analysis -------------------------------------------------------------

    def analyze(
        self, base: Sequence[Any], span: tuple[float, float]
    ) -> tuple[np.ndarray, np.ndarray]:
        """Switching times inside ``span``, and which coefficients vary between them."""
        edges: list[np.ndarray] = []
        values: list[Any] = [
            tuple(_Constant(x) for x in v) if isinstance(v, tuple) else _Constant(v) for v in base
        ]
        values += [None] * (len(self.names) - len(values))
        for slot, code in self.compounds:
            values[slot] = self._abstract(code, values, span, edges)
        kinds = [self._abstract(code, values, span, edges) for code in self.coefficients]
        varying = [k is _VARYING or isinstance(k, _Affine) for k in kinds]
        switches = np.unique(np.concatenate(edges)) if edges else np.empty(0)
        return switches[(switches > span[0]) & (switches < span[1])], np.array(varying, bool)

    def _abstract(
        self, code: Any, slots: Sequence[Any], span: tuple[float, float], edges: list[np.ndarray]
    ) -> Any:
        stack: list[Any] = []
        for op, data, argc in code:
            if op == Op.CONST:
                stack.append(_Constant(data))
            elif op == Op.SLOT:
                stack.append(slots[data])
            elif op == Op.TIME:
                stack.append(_Affine(0.0, 1.0))
            elif op in (Op.NEG, Op.CONJ):
                stack.append(self._unary(op, stack.pop()))
            elif op in (Op.BUILTIN_FUNC, Op.HELPER_FUNC):
                args = stack[-argc:]
                del stack[-argc:]
                if op == Op.BUILTIN_FUNC:
                    stack.append(self._abstract_builtin(data, args[0]))
                else:
                    stack.append(self._abstract_helper(data, args, span, edges))
            else:
                right, left = stack.pop(), stack.pop()
                if op in _RELATIONS:
                    stack.append(self._relation(op, left, right, span, edges))
                else:
                    stack.append(self._combine(op, left, right))
        return stack[0]

    def _unary(self, op: Op, x: Any) -> Any:
        if isinstance(x, tuple):
            return tuple(self._unary(op, v) for v in x)
        f = (lambda v: -v) if op == Op.NEG else np.conjugate
        if isinstance(x, _Constant):
            return _Constant(f(x.value))
        return _Affine(f(x.offset), f(x.slope)) if isinstance(x, _Affine) else x

    def _combine(self, op: Op, a: Any, b: Any) -> Any:
        if isinstance(a, tuple) or isinstance(b, tuple):
            count = len(a) if isinstance(a, tuple) else len(b)
            return tuple(
                self._combine(
                    op, a[k] if isinstance(a, tuple) else a, b[k] if isinstance(b, tuple) else b
                )
                for k in range(count)
            )
        if isinstance(a, _Constant) and isinstance(b, _Constant):
            return _Constant(_BINARY[op](a.value, b.value))
        if not isinstance(a, _Kind) and not isinstance(b, _Kind):
            (a0, a1), (b0, b1) = (
                (x.value, 0.0) if isinstance(x, _Constant) else (x.offset, x.slope) for x in (a, b)
            )
            if op in (Op.ADD, Op.SUB):
                return _Affine(_BINARY[op](a0, b0), _BINARY[op](a1, b1))
            if op == Op.MUL and (isinstance(a, _Constant) or isinstance(b, _Constant)):
                return _Affine(a0 * b0, a0 * b1 + a1 * b0)
            if op == Op.DIV and isinstance(b, _Constant):
                return _Affine(a0 / b0, a1 / b0)
        return self._merge((a, b))

    @staticmethod
    def _merge(args: Sequence[Any]) -> _Kind:
        flat = [v for a in args for v in (a if isinstance(a, tuple) else (a,))]
        return _VARYING if any(v is _VARYING or isinstance(v, _Affine) for v in flat) else _STEPWISE

    def _abstract_builtin(self, function: Builtin, x: Any) -> Any:
        if isinstance(x, _Constant):
            return _Constant(_BUILTINS[function](x.value))
        if function in (Builtin.REAL, Builtin.IMAG) and isinstance(x, _Affine):
            f = _BUILTINS[function]
            return _Affine(f(x.offset), f(x.slope))
        return self._merge((x,))

    def _relation(self, op: Op, a: Any, b: Any, span: Any, edges: list[np.ndarray]) -> Any:
        if isinstance(a, _Constant) and isinstance(b, _Constant):
            return _Constant(float(_RELATIONS[op](a.value.real, b.value.real)))
        difference = self._combine(Op.SUB, a, b)
        if isinstance(difference, _Affine):
            if difference.slope.real != 0:
                edges.append(np.array([-difference.offset.real / difference.slope.real]))
        elif difference is not _STEPWISE:
            raise ValueError(self._nonlinear())
        return _STEPWISE

    @staticmethod
    def _nonlinear() -> str:
        return (
            "dyson needs switching conditions that are linear in time to find the switching "
            "times; use solver='dopri5' for this drive"
        )

    def _abstract_helper(
        self, helper: Helper, args: list[Any], span: tuple[float, float], edges: list[np.ndarray]
    ) -> Any:
        flat = [v for a in args for v in (a if isinstance(a, tuple) else (a,))]
        if all(isinstance(v, _Constant) for v in flat):
            plain = [tuple(v.value for v in a) if isinstance(a, tuple) else a.value for a in args]
            return _Constant(self._helper(helper, plain, plain, None))
        if helper in _GATES or helper == Helper.SAWTOOTH_WAVE:
            if self._merge(args) is _STEPWISE:
                return _STEPWISE
            add, mul, div = Op.ADD, Op.MUL, Op.DIV
            turn, combine = _Constant(_TURN), self._combine
            offsets: list[Any] = [_Constant(0.0)]
            if helper in (Helper.SQUARE_WAVE, Helper.SAWTOOTH_WAVE):
                phase = combine(add, combine(mul, args[0], args[1]), args[2])
                phase = combine(div, phase, turn)
                if helper == Helper.SQUARE_WAVE:
                    offsets.append(_Constant(0.5))
            elif helper == Helper.VARIABLE_ON_OFF:
                period = combine(add, args[1], args[2])
                phase = combine(add, combine(div, args[0], period), combine(div, args[3], turn))
                offsets.append(combine(div, args[1], period))
            elif helper == Helper.VARIABLE_ON_OFF_DUTY:
                phase = combine(add, combine(mul, args[0], args[2]), combine(div, args[3], turn))
                offsets.append(args[1])
            else:
                phase = combine(div, combine(Op.SUB, args[0], args[1]), args[2])
            for offset in offsets:
                self._crossings(phase, offset, span, edges)
            return _VARYING if helper == Helper.SAWTOOTH_WAVE else _STEPWISE
        if helper in (Helper.LINEAR_INTERP, Helper.PCHIP_INTERP) and not all(
            isinstance(v, _Constant) for table in args[1:] for v in table
        ):
            raise ValueError("dyson needs interpolation tables that are constant in time")
        if helper == Helper.LINEAR_INTERP and isinstance(args[0], _Affine):
            # Slopes jump at the grid points.
            x, slope = args[0], args[0].slope.real
            if slope != 0:
                grid = np.array([v.value.real for v in args[1]])
                edges.append((grid - x.offset.real) / slope)
        return self._merge(args)

    def _crossings(
        self, phase: Any, offset: Any, span: tuple[float, float], edges: list[np.ndarray]
    ) -> None:
        """Times where an affine ``phase`` equals an integer plus ``offset``."""
        if isinstance(phase, _Constant):
            return
        if not isinstance(phase, _Affine) or not isinstance(offset, _Constant):
            raise ValueError(self._nonlinear())
        slope, start = phase.slope.real, phase.offset.real - offset.value.real
        if not math.isfinite(slope) or not math.isfinite(start):
            raise ValueError("drive switching times must be finite")
        if slope == 0:
            return
        lo, hi = sorted((slope * span[0] + start, slope * span[1] + start))
        if hi - lo > _MAX_SWITCHES:
            raise ValueError("too many drive switches for the dyson solver")
        edges.append((np.arange(math.ceil(lo), math.floor(hi) + 1) - start) / slope)

    # -- values ---------------------------------------------------------------

    def record(self, base: Sequence[Any], middles: np.ndarray) -> tuple[np.ndarray, list[Any]]:
        """Coefficients at the middle of every interval, and the state of every switch."""
        switches: list[Any] = []
        return self._evaluate(base, middles, None, switches), switches

    def evaluate(
        self, base: Sequence[Any], times: np.ndarray, interval: np.ndarray, switches: list[Any]
    ) -> np.ndarray:
        """Coefficients at ``times``, each lying in the given interval between switches."""
        replay = iter([s[interval] for s in switches])
        return self._evaluate(base, times, replay, None)

    def _evaluate(self, base: Any, times: np.ndarray, replay: Any, record: Any) -> np.ndarray:
        slots = list(base) + [None] * (len(self.names) - len(base))
        for slot, code in self.compounds:
            slots[slot] = self._run(code, slots, times, replay, record)
        out = np.empty((len(self.coefficients), len(times)), complex)
        for k, code in enumerate(self.coefficients):
            out[k] = self._run(code, slots, times, replay, record)
        if not np.isfinite(out).all():
            raise ValueError("the drive is not finite inside t_span")
        return out

    def _switch(self, compute: Callable[[], Any], times: np.ndarray, replay: Any, record: Any):
        if replay is not None:
            return next(replay)
        value = np.broadcast_to(np.asarray(compute(), float), times.shape)
        record.append(value)
        return value

    def _run(self, code: Any, slots: Any, times: np.ndarray, replay: Any, record: Any) -> Any:
        stack: list[Any] = []
        for op, data, argc in code:
            if op == Op.CONST:
                stack.append(data)
            elif op == Op.SLOT:
                stack.append(slots[data])
            elif op == Op.TIME:
                stack.append(times)
            elif op in (Op.NEG, Op.CONJ):
                x = stack.pop()
                f = (lambda v: -v) if op == Op.NEG else np.conjugate
                stack.append(tuple(f(v) for v in x) if isinstance(x, tuple) else f(x))
            elif op == Op.BUILTIN_FUNC:
                stack[-1] = _BUILTINS[data](stack[-1])
            elif op == Op.HELPER_FUNC:
                args = stack[-argc:]
                del stack[-argc:]
                stack.append(self._helper(data, args, times, (replay, record)))
            else:
                b, a = stack.pop(), stack.pop()
                if op in _RELATIONS:
                    stack.append(
                        self._switch(
                            lambda a=a, b=b, op=op: _RELATIONS[op](np.real(a), np.real(b)),
                            times,
                            replay,
                            record,
                        )
                    )
                elif isinstance(a, tuple) or isinstance(b, tuple):
                    count = len(a) if isinstance(a, tuple) else len(b)
                    left = a if isinstance(a, tuple) else (a,) * count
                    right = b if isinstance(b, tuple) else (b,) * count
                    stack.append(tuple(_BINARY[op](x, y) for x, y in zip(left, right, strict=True)))
                else:
                    if op == Op.POW and not np.iscomplexobj(a):
                        a = np.asarray(a, complex)
                    stack.append(_BINARY[op](a, b))
        return stack[0]

    def _helper(self, helper: Helper, args: Sequence[Any], times: Any, tape: Any) -> Any:
        a = [_real(v) for v in args]
        if helper == Helper.SAWTOOTH_WAVE:
            phase = (a[0] * a[1] + a[2]) / _TURN
            if tape is None:
                return phase - np.floor(phase)
            return phase - self._switch(lambda: np.floor(phase), times, *tape)
        if helper in _GATES:
            if tape is None:
                return _gate(helper, a)
            return self._switch(lambda: _gate(helper, a), times, *tape)
        if helper in (Helper.LINEAR_INTERP, Helper.PCHIP_INTERP) and (
            len(a[1]) != len(a[2]) or not (np.diff(a[1], axis=0) > 0).all()
        ):
            raise ValueError("interpolation grids must be strictly increasing and match")
        return _SMOOTH[helper](*a)
