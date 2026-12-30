"""Reproducible CPU method-selection screen using the public solver APIs.

Run from the repository root with .venv/Scripts/python.exe. No old pickles or
benchmark-only propagation algorithms are used. See METHOD_SELECTION_GUIDE.md.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import platform
import subprocess
import sys
import time
from contextlib import suppress
from dataclasses import dataclass, field
from datetime import datetime, timezone
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace

import jsonschema
import numpy as np
import psutil
import sympy as sp
from threadpoolctl import threadpool_info, threadpool_limits

from centrex_tlf import constants, couplings, lindblad, states, transitions

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
MATRIX = json.loads((HERE / "METHOD_SELECTION_MATRIX.json").read_text())
SCHEMA = json.loads((HERE / "METHOD_SELECTION_RESULTS.schema.json").read_text())
THRESHOLDS = MATRIX["accuracy_policy"]["candidate_thresholds"]
SYNTHETIC = [f for f in MATRIX["fixtures"] if f["kind"] == "synthetic"]
PACKED = "experimental_structured_sparse_dense_diag_soa_single_unpack"
RUNNER_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
MATRIX_SHA256 = hashlib.sha256((HERE / "METHOD_SELECTION_MATRIX.json").read_bytes()).hexdigest()
SCHEMA_SHA256 = hashlib.sha256((HERE / "METHOD_SELECTION_RESULTS.schema.json").read_bytes()).hexdigest()


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    def encode(item):
        if isinstance(item, np.ndarray):
            return item.tolist()
        if isinstance(item, np.generic):
            return item.item()
        raise TypeError(f"Object of type {type(item).__name__} is not JSON serializable")

    temporary.write_text(json.dumps(value, indent=2, allow_nan=False, default=encode), encoding="utf-8")
    temporary.replace(path)


def environment():
    from centrex_tlf import centrex_tlf_rust
    return {
        "os": platform.platform(), "cpu": platform.processor(),
        "physical_cores": psutil.cpu_count(logical=False),
        "logical_cores": psutil.cpu_count(), "python": sys.version,
        "interpreter": sys.executable, "package_commit": git("rev-parse", "HEAD"),
        "rust_extension": str(centrex_tlf_rust.__file__),
        "rust_extension_sha256": sha256(centrex_tlf_rust.__file__),
        "gpu": None, "cuda": None, "driver": None,
        "dependencies": {name: importlib.metadata.version(name)
                         for name in ("numpy", "scipy", "sympy", "psutil", "jsonschema")},
        "blas": threadpool_info(),
        "working_diff_sha256": hashlib.sha256(
            subprocess.check_output(["git", "diff", "HEAD"], cwd=ROOT)).hexdigest(),
        "runner_sha256": RUNNER_SHA256,
        "matrix_sha256": MATRIX_SHA256,
        "schema_sha256": SCHEMA_SHA256,
    }


@dataclass
class Fixture:
    id: str
    system: object
    parameters: object
    rho0: np.ndarray
    span: tuple
    configuration: dict
    build_seconds: float
    boundaries: tuple = ()
    # Frozen switch overrides avoid ambiguity at interval endpoints in CPU runs.
    overrides: object = None
    initial_states: object = None
    production_count: int = 11


def build_fixture(name):
    tick = time.perf_counter()
    if name.startswith("synthetic_"):
        item = next(f for f in SYNTHETIC if f["id"] == name)
        spec = item["specification"]
        n = spec["levels"]
        h = np.diag(np.arange(n) * (2 * np.pi * 1e5))
        edges = [(i, j) for i in range(n) for j in range(i + 1, n)
                 if "all" in spec["hamiltonian_graph"] or j == i + 1]
        assert len(edges) == spec["hamiltonian_edges"]
        for i, j in edges:
            h[i, j] = h[j, i] = 2 * np.pi * 1e4
        c = np.zeros((n - 1, n, n), dtype=complex)
        c[np.arange(n - 1), 0, np.arange(1, n)] = np.sqrt(1e5)
        return Fixture(name, SimpleNamespace(H_symbolic=sp.Matrix(h), C_array=c),
                       lindblad.LindbladParameters(), np.ones((n, n), complex) / n,
                       tuple(spec["time_span_s"]), spec, time.perf_counter() - tick)
    if name == "r0":
        transition = transitions.R0_F1_3o2_F2
        selectors = couplings.generate_transition_selectors([transition], [[couplings.polarization_Z]])
        system = lindblad.generate_OBE_system_transitions(
            [transition], selectors, qn_compact=True, retain_opposite_parity_levels=False,
            E=np.zeros(3), B=np.array([0., 0., .001]), normalize_pol=True,
            Jmax_X=3, Jmax_B=3)
        params = lindblad.LindbladParameters()
        rabi, detuning = params.real("rabi", constants.Γ), params.real("detuning", 0.)
        for symbol in system.H_symbolic.free_symbols:
            params.bind(symbol, rabi if symbol in system.coupling_symbols
                        else detuning if str(symbol) == str(selectors[0].δ) else 0., finalize=False)
        for group in system.polarization_symbols:
            for symbol in group:
                params.bind(symbol, 1., finalize=False)
        params._finalize()
        indices = np.asarray(states.QuantumSelector(electronic=states.ElectronicState.X, J=0)
                             .get_indices(system.QN), dtype=int).ravel()
        if len(indices) != 4:
            raise RuntimeError(f"R(0): expected four J=0 initial states, got {indices}")
        initials = np.zeros((4, len(system.QN), len(system.QN)), complex)
        initials[np.arange(4), indices, indices] = 1.
        configuration = next(item["specification"] for item in MATRIX["fixtures"] if item["id"] == name)
        return Fixture(name, system, params, initials.mean(axis=0), (0., 1e-5),
                       {**configuration, "initial_indices": indices.tolist(),
                        "initial_labels": [str(system.QN[i]) for i in indices]},
                       time.perf_counter() - tick, initial_states=initials, production_count=201)
    if name in {"r2_eom", "r2_static"}:
        if name == "r2_eom":
            from cross_system_eom_fixtures import build_fixture as build
        else:
            from cross_system_fixtures import build_fixture as build
        f = build("r2_f4")
        initials = np.zeros((4, len(f.rho0), len(f.rho0)), complex)
        indices = np.asarray(f.selected_indices_4)
        initials[np.arange(4), indices, indices] = 1.
        return Fixture(name, f.system, f.prepared.parameters, f.rho0, f.spec.t_span,
                       {**f.configuration, "provenance": f.metadata},
                       time.perf_counter() - tick, initial_states=initials, production_count=201)
    if name == "rc":
        from bench_rc_propagation import switch_boundaries, switch_values
        from cross_system_fixtures import build_fixture as build

        f = build("rc")
        edges = switch_boundaries(*f.spec.t_span)
        frozen = []
        for left, right in pairwise(edges):
            params = copy.deepcopy(f.prepared.parameters)
            gates = switch_values((left + right) / 2)
            for key, value in zip(f.rc_case.switch_override_slots,
                                  (0., np.pi / 2 if gates[0] else -np.pi / 2,
                                   0., np.pi / 2 if gates[1] else -np.pi / 2), strict=True):
                params.base_parameters[key] = complex(value)
            params._finalize()
            frozen.append(params)
        initials = np.zeros((4, len(f.rho0), len(f.rho0)), complex)
        indices = np.asarray(f.selected_indices_4)
        initials[np.arange(4), indices, indices] = 1.
        return Fixture(name, f.system, f.prepared.parameters, f.rho0, f.spec.t_span,
                       {**f.configuration, "provenance": f.metadata,
                        "cpu_boundary_handling": "freeze switches in boundary-aligned intervals; preserve absolute EOM time"},
                       time.perf_counter() - tick, tuple(edges[1:-1]), frozen, initials)
    if name in {"cu1", "state_cleanup_1"}:
        if name == "cu1":
            import bench_spb_cu1_gpu as source
            p, rho, indices, configuration = source.build()  # Model construction only.
            params, system = copy.deepcopy(p.parameters), p.obe_system
            params.base_parameters["vx"] = complex(.15)
            params.base_parameters["y0"] = complex(.001)
            params.base_parameters["ylocs"] = tuple(complex(x) for x in .003 * np.sin(np.arange(13)))
            detuning_base, doppler_base = "laser_detuning", "vx"
            doppler_scale = 2 * np.pi * 1.103e15 / 299792458.
            initials = np.zeros((12, len(rho), len(rho)), complex)
            initials[np.arange(12), indices, indices] = 1.
            configuration.update({"vx_m_s": .15, "y0_m": .001,
                                  "pass_heights_m": (.003 * np.sin(np.arange(13))).tolist(),
                                  "source_sha256": sha256(source.__file__)})
        else:
            source_path = ROOT.parent / "CeNTREX-SPB-testing/simulations/optical_bloch/state_cleanup_1/engine.py"
            spec = importlib.util.spec_from_file_location("method_selection_cleanup_source", source_path)
            source = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(source)
            context = source.prepare()  # CPU model construction; no solve_batch call.
            p = context["prepared"]
            params, system = copy.deepcopy(p.parameters), p.obe_system
            params.base_parameters.update({"forward_velocity": 184.+0j, "laser_power_W": .08+0j,
                "detuning_rad_s": complex(2 * np.pi * 19e6),
                "doppler_rad_s": complex(2 * np.pi * .15 / source.WAVELENGTH_M),
                "transverse_y0": .001+0j,
                "ylocs": tuple(complex(x) for x in .003 * np.sin(np.arange(13)))})
            initials = context["rho0"]
            rho = initials[0]
            detuning_base, doppler_base, doppler_scale = "detuning_rad_s", "doppler_rad_s", 1.
            configuration = {"source": str(source_path), "source_sha256": sha256(source_path),
                "initial_states": context["state_rows"], "forward_velocity_m_s": 184.,
                "laser_power_W": .08, "detuning_MHz": 19., "transverse_velocity_m_s": .15,
                "vertical_offset_m": .001, "pass_heights_m": (.003 * np.sin(np.arange(13))).tolist(),
                "E_V_cm": [0., 0., -150.], "B_G": [-.01327, .19433, -.48889]}
        params._finalize()
        center = .0245 / 184.
        span = (center - .5e-6, center + .5e-6)
        # Include both the polarization zeros and alternating-pass Doppler jumps.
        points = [*span]
        points += [float(t) for t in np.arange(0., .05 / 184., 1e-6) if span[0] < t < span[1]]
        points += [float(t) for t in (.00175 + .0035 * np.arange(14)) / 184. if span[0] < t < span[1]]
        edges = np.unique(points)
        frozen = []
        detuning_symbol = next(s for s in system.H_symbolic.free_symbols if str(s).startswith("δ"))
        for left, right in pairwise(edges):
            mid = (left + right) / 2
            gate = float(np.sin(2 * np.pi * .5e6 * mid) >= 0.)
            sign = float(lindblad.alternating_sign(184. * mid, .00175, .0035))
            frozen_params = copy.deepcopy(params)
            px, pz = system.polarization_symbols[0]
            frozen_params.bind(px, 1. - gate, finalize=False)
            frozen_params.bind(pz, gate, finalize=False)
            frozen_params.bind(detuning_symbol, sp.Symbol(detuning_base, real=True)
                               + sp.Symbol(doppler_base, real=True) * doppler_scale * sign, finalize=False)
            frozen_params._finalize()
            frozen.append(frozen_params)
        return Fixture(name, system, params, rho, span,
                       {**configuration, "screen_span_s": span, "full_transit_end_s": .05 / 184.,
                        "cpu_boundary_handling": "frozen polarization and Doppler sign on exact intervals"},
                       time.perf_counter() - tick, tuple(edges[1:-1]), frozen, initials)
    raise ValueError(f"Fixture has no frozen adapter: {name}")


@dataclass
class Candidate:
    family: str
    solver: str
    mode: str = "expanded_sparse"
    backend: str = "rust"
    preparation: dict = field(default_factory=dict)
    solve_options: dict = field(default_factory=dict)
    route: str = "single"
    reduce: bool = True
    device: str = "cpu"
    cuda: dict = field(default_factory=dict)

    @property
    def label(self):
        return json.dumps(self.settings, sort_keys=True, separators=(",", ":"))

    @property
    def fixed(self):
        return self.solver.startswith("fixed_")

    @property
    def settings(self):
        return {"solver": self.solver, "execution_mode": self.mode,
                "backend": self.backend, "route": self.route, "reduce": self.reduce,
                "fixed_step": self.fixed, "evolution_device": self.device,
                "cuda_options": self.cuda, **self.preparation, **self.solve_options}


def family_choices(name):
    return next(f["choices"] for f in MATRIX["method_families"] if f["id"] == name)


def candidates(stage, device="cpu"):
    out = []
    if stage == "adaptive_cross":
        if device != "cpu":
            raise ValueError("adaptive_cross is CPU only")
        for solver in ("dopri5", "tsit5"):
            for mode in family_choices("rust_execution_mode"):
                out.append(Candidate("adaptive_rhs_cross", solver, mode))
            for option in ("prepared_hamiltonian_assembly", "shared_coefficient_dag"):
                out.append(Candidate(option, solver, preparation={option: False}))
            out.append(Candidate("use_split_input_rhs", solver,
                                 solve_options={"use_split_input_rhs": False}))
            for kernel in family_choices("cpu_packed_kernel"):
                out.append(Candidate("cpu_packed_kernel", solver, PACKED,
                                     preparation={"cpu_kernel": kernel},
                                     solve_options={"use_split_input_rhs": False}))
        return out
    if device == "cuda":
        for solver in family_choices("cuda_ode_solver"):
            for rhs, reduction in (("direct", False), ("direct", True), ("tiled", False)):
                out.append(Candidate("cuda_ode_solver", solver, device="cuda",
                                     cuda={"rhs": rhs, "density_reduction": reduction}))
        out.append(Candidate("fixed_generator", "dense_eig", device="cuda"))
        out.append(Candidate("fixed_generator", "fixed_tsit5", device="cuda", route="periodic",
                             cuda={"rhs": "direct"}))
        if stage == "options":
            for block in family_choices("cuda_block_size"):
                for tile in family_choices("cuda_tile_size"):
                    out.append(Candidate("cuda_block_tile", "fixed_tsit5", device="cuda",
                                         cuda={"rhs": "tiled", "block_size": block, "tile_size": tile}))
            for budget in family_choices("cuda_precompute_bytes"):
                out.append(Candidate("cuda_precompute", "fixed_tsit5", device="cuda",
                                     cuda={"rhs": "direct", "precompute": True, "precompute_bytes": budget}))
            out.append(Candidate("cuda_precompute", "fixed_tsit5", device="cuda",
                                 cuda={"rhs": "direct", "precompute": False}))
        return out
    for family in ("native_rust_ode_solver", "scipy_integrator", "python_integrator"):
        for solver in family_choices(family):
            out.append(Candidate(family, solver, backend="python" if solver == "python_rk45" else "rust"))
    # A staged design: cross the RHS modes with one adaptive baseline, rather
    # than a redundant solver x RHS x option Cartesian product.
    for mode in family_choices("rust_execution_mode"):
        if mode != "expanded_sparse":
            out.append(Candidate("rust_execution_mode", "dopri5", mode))
    out.append(Candidate("fixed_generator", "dense_eig"))
    if stage == "options":
        for option in ("prepared_hamiltonian_assembly", "shared_coefficient_dag"):
            out.append(Candidate(option, "dopri5", preparation={option: False}))
        for mode in ("reference", "structured", "structured_upper", "expanded_sparse"):
            out.append(Candidate("use_split_input_rhs", "dopri5", mode,
                                 solve_options={"use_split_input_rhs": False}))
        for kernel in family_choices("cpu_packed_kernel"):
            out.append(Candidate("cpu_packed_kernel", "dopri5", PACKED,
                                 preparation={"cpu_kernel": kernel},
                                 solve_options={"use_split_input_rhs": False}))
        for reduce in (False, True):
            out.append(Candidate("dense_propagator", "dense_eig", route="propagator", reduce=reduce))
    return out


def production_times(f):
    values = np.linspace(*f.span, f.production_count)
    # A spatial pass boundary can coincide with an output sample to within an
    # ulp. Use its exact integration endpoint so the public stepper does not
    # merge two nominally distinct save times in the segmented batch call.
    for endpoint in (f.span[0], *f.boundaries, f.span[1]):
        close = np.abs(values - endpoint) <= 8 * np.finfo(float).eps * (f.span[1] - f.span[0])
        values[close] = endpoint
    return np.unique(values)


def validation_times(f):
    endpoints = np.array([f.span[0], *f.boundaries, f.span[1]])
    values = list(production_times(f)) + list((endpoints[1:] + endpoints[:-1]) / 2)
    for i, boundary in enumerate(f.boundaries, start=1):
        eps = 1e-3 * min(endpoints[i] - endpoints[i - 1], endpoints[i + 1] - endpoints[i])
        values += [boundary - eps, boundary, boundary + eps]
    # A linspace sample can be one ulp from an exact switch. Steppers merge
    # those samples, so canonicalize them before requiring identical output.
    values = np.asarray([*endpoints, *values])
    for endpoint in endpoints:
        close = np.abs(values - endpoint) <= 8 * np.finfo(float).eps * (f.span[1] - f.span[0])
        values[close] = endpoint
    return np.unique(values)


def metrics(actual, reference):
    error = np.abs(actual - reference)
    return {
        "max_density_abs_error": float(error.max()),
        "max_population_abs_error": float(np.diagonal(error, axis1=-2, axis2=-1).max()),
        "trace_error": float(np.abs(np.trace(actual, axis1=-2, axis2=-1) - 1).max()),
        "minimum_eigenvalue": float(np.linalg.eigvalsh(actual).min()),
        "selected_observable_errors": {"final_ground_population": float(error[..., -1, 0, 0].max())},
    }


def accuracy_pass(m):
    return (m["max_density_abs_error"] <= THRESHOLDS["max_density_entry_abs_error"]
            and m["max_population_abs_error"] <= THRESHOLDS["max_population_abs_error"]
            and m["trace_error"] <= THRESHOLDS["trace_abs_error"]
            and m["minimum_eigenvalue"] >= THRESHOLDS["minimum_density_eigenvalue"]
            and max(m["selected_observable_errors"].values()) <= THRESHOLDS["selected_observable_abs_error_scaled"])


def solve(f, prepared, candidate, times, dt, *, tight=False, factor=None):
    if factor is not None:
        if candidate.route == "periodic":
            return factor.density_matrices(f.rho0[None], times, t0=f.span[0])[0]
        return factor.density_matrices(f.rho0[None], times, t0=f.span[0],
                                       evolution_device=candidate.device)[0]
    if candidate.route == "periodic":
        factor = periodic_factor(f, prepared, candidate, dt)
        try:
            return solve(f, prepared, candidate, times, dt, tight=tight, factor=factor)
        finally:
            factor.clear_cuda_cache()
    if isinstance(prepared, list):
        edges = [f.span[0], *f.boundaries, f.span[1]]
        rho = f.rho0.copy()
        densities = [rho.copy()] if times[0] == edges[0] else []
        for index, (left, right) in enumerate(pairwise(edges)):
            requested = times[(times > left) & (times <= right)]
            samples = np.unique([*requested, right])
            segment = Fixture(f.id, f.system, f.parameters, rho, (left, right), {}, 0.)
            # save_start=True is handled by solve() below; retain only requested
            # samples and the terminal state for the following interval.
            samples = np.unique([left, *samples])
            result = solve(segment, prepared[index], candidate, samples, dt, tight=tight)
            for sample in requested:
                densities.append(result[np.searchsorted(samples, sample)])
            rho = np.ascontiguousarray(result[-1])
        return np.asarray(densities)
    options = dict(candidate.solve_options)
    if candidate.device == "cuda":
        options["evolution_device"] = "cuda"
        if candidate.solver != "dense_eig":
            options["cuda_options"] = lindblad.CudaSolverOptions(**candidate.cuda)
    result = lindblad.solve_lindblad(
        prepared, np.ascontiguousarray(f.rho0), f.span, solver=candidate.solver,
        backend=candidate.backend, execution_mode=candidate.mode,
        abstol=options.pop("abstol", 1e-12 if tight else 1e-10),
        reltol=options.pop("reltol", 1e-10 if tight else 1e-8),
        dt=dt, saveat=times, save_start=True, maxiters=5_000_000, **options)
    if result.t.shape != times.shape or not np.allclose(result.t, times, rtol=1e-13, atol=0.):
        raise RuntimeError("Solver returned different sample times")
    return result.density_matrices()


def prepare(f, candidate):
    key = (candidate.backend, candidate.device, tuple(sorted(candidate.preparation.items())))
    cache = getattr(f, "_prepared_cache", {})
    f._prepared_cache = cache
    if key in cache:
        return cache[key][0]

    def one(params):
        return lindblad.prepare_lindblad_problem(
            f.system, params, backend=candidate.backend, **candidate.preparation)
    tick = time.perf_counter()
    if f.overrides and candidate.device == "cpu":
        plans, frozen_cache = [], {}
        for params in f.overrides:
            signature = repr((params.base_parameters, params.compound_parameters))
            if signature not in frozen_cache:
                frozen_cache[signature] = one(params)
            plans.append(frozen_cache[signature])
        result = plans
    else:
        result = one(f.parameters)
    cache[key] = (result, time.perf_counter() - tick)
    return result


def periodic_factor(f, p, c, dt):
    if f.id.startswith("synthetic_"):
        period = 1e-6  # A static generator is periodic for any positive period.
    elif f.id == "r2_eom":
        period = 1 / f.configuration["eom_frequency_hz"]
    elif f.id == "rc":
        raise ValueError("Periodic RC screen needs an explicitly frozen commensurate period")
    else:
        raise ValueError("Periodic map is not eligible for this fixture")
    return lindblad.prepare_periodic_lindblad_propagator(
        p, period, f.rho0[None], dt=dt, solver=c.solver,
        cuda_options=lindblad.CudaSolverOptions(**c.cuda))


def refine_fixed_step(f, prepared, candidate, times, reference, max_refinements):
    dt, previous, values, failures = 1e-8, None, [], []
    for _ in range(max_refinements + 1):
        values.append(dt)
        try:
            actual = solve(f, prepared, candidate, times, dt)
            if not np.isfinite(actual).all():
                raise FloatingPointError("nonfinite fixed-step output")
        except (ValueError, RuntimeError, FloatingPointError, OverflowError) as error:
            if "Need more than" in str(error):
                raise  # Finer dt cannot fit this explicit step-count budget.
            failures.append({"dt_s": dt, "error": f"{type(error).__name__}: {error}"})
            previous = None
        else:
            if previous is not None:
                delta = float(np.abs(actual - previous).max())
                if delta <= 1e-6 and accuracy_pass(metrics(actual, reference)):
                    return dt, {"dt_values_s": values, "adjacent_refinement_difference": delta,
                                "threshold_fraction": .1, "coarse_step_failures": failures}
            previous = actual
        dt /= 2
    raise RuntimeError(f"Fixed-step refinement failed after {max_refinements} halvings; coarse failures: {failures}")


def stop_process_tree(process):
    try:
        children = psutil.Process(process.pid).children(recursive=True)
    except psutil.NoSuchProcess:
        children = []
    for child in reversed(children):
        with suppress(psutil.NoSuchProcess):
            child.kill()
    if process.poll() is None:
        process.kill()
    process.wait()


def isolated_runtime_screen(f, candidate, out, seconds=120., repetitions=3):
    """Bound expensive control routes without leaving orphan Python workers."""
    stem = f"{f.id}.{candidate.solver}.{candidate.mode}.probe"
    metadata = out / f"{stem}.json"
    command = [sys.executable, str(Path(__file__).resolve()), "--device", "cpu",
               "--fixtures", f.id, "--output", str(out), "--probe-solver", candidate.solver,
               "--probe-mode", candidate.mode, "--probe-backend", candidate.backend]
    with (out / f"{stem}.log").open("w", encoding="utf-8") as stream:
        process = subprocess.Popen(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
        try:
            code = process.wait(timeout=seconds)
        except subprocess.TimeoutExpired as error:
            stop_process_tree(process)
            raise RuntimeError(f"CPU runtime screen exceeded {seconds:g} seconds; isolated worker tree stopped") from error
    if code:
        result = json.loads(metadata.read_text()) if metadata.exists() else {}
        raise RuntimeError(f"Isolated runtime screen failed with exit code {code}: "
                           f"{result.get('error', 'see ' + stem + '.log')}")
    result = json.loads(metadata.read_text())
    # The suite requires validation, warmup and three timed repetitions. A
    # route already taking >24 s for one solve cannot fit a 120 s screen.
    if result.get("refinement_seconds", 0.) + result["solve_seconds"] * (repetitions + 2) > seconds:
        raise RuntimeError(f"CPU screening budget {seconds:g} s for {repetitions + 2} solves: isolated validation took "
                           f"{result['solve_seconds']:.3f} s; density snapshots retained in {stem}.npz")
    return result


def structure(prepared, f):
    ir = prepared.expanded_rhs_plan
    # The initial equal superposition has support on every real density
    # coordinate except imaginary coherences. Traverse the prepared dependency
    # graph in Hermitian upper-triangle coordinates, then count real coordinates.
    n = len(f.rho0)
    upper = [(i, j) for i in range(n) for j in range(i, n)]
    reached = {k for k, (i, j) in enumerate(upper) if f.rho0[i, j] != 0}
    old = None
    while old != reached:
        old = reached.copy()
        for k in range(len(upper)):
            inputs = ir["input_indices"][ir["output_ptrs"][k]:ir["output_ptrs"][k + 1]]
            if any(i in reached for i in inputs):
                reached.add(k)
    # Complex support is a conservative census; real/imaginary cancellation
    # reduction is backend-specific and is not asserted by this count.
    return {
        "hamiltonian_nnz": sum(x != 0 for x in f.system.H_symbolic),
        "rhs_edges": len(ir["input_indices"]), "decay_edges": len(prepared.structured_jumps),
        "reachable_density_coordinates": sum(1 if upper[k][0] == upper[k][1] else 2 for k in reached),
        "full_density_coordinates": n * n,
        "reachability_definition": "complex-coordinate dependency support, conservative for real packing",
        "coefficient_count": ir["diagnostics"]["coefficient_count"],
        "expanded_rhs_diagnostics": ir["diagnostics"],
    }


def batch_solve(f, prepared, packed, times, *, solver, mode, threads, dt=1e-9,
                tight=False, slots=None, rows=None, endpoint=False, session=None,
                abstol=None, reltol=None, solve_options=None):
    """Public batch API with the same boundary handling as the single route."""
    first = prepared[0] if isinstance(prepared, list) else prepared
    common = dict(solver=solver, execution_mode=mode, dt=dt, maxiters=5_000_000,
                  abstol=1e-12 if tight else 1e-13, reltol=1e-10 if tight else 1e-11,
                  parameter_slots=slots, parameter_batch=rows,
                  parallel=True, threads=threads, evolution_device="cpu")
    # Use a tighter comparison reference below (1e-13/1e-11); candidates use
    # 1e-12/1e-10, already substantially tighter than default tolerances.
    if not tight:
        common.update(abstol=1e-12, reltol=1e-10)
    else:
        common.update(abstol=1e-13, reltol=1e-11)
    if abstol is not None:
        common["abstol"] = abstol
    if reltol is not None:
        common["reltol"] = reltol
    if session is not None:
        common["dense_session"] = session
    common.update(solve_options or {})
    if not isinstance(prepared, list):
        result = lindblad.solve_lindblad_batch(
            prepared, packed, f.span, saveat=None if endpoint else times,
            save_start=not endpoint, output="populations" if endpoint else "full",
            output_when="final" if endpoint else "saveat", **common)
        return result.values if endpoint else first.layout.unpack_batch(result.values)
    current = np.asarray(packed).copy()
    output = np.empty((len(packed), len(times), first.layout.packed_len)) if not endpoint else None
    if not endpoint and times[0] == f.span[0]:
        output[:, 0] = current
    for index, (left, right) in enumerate(pairwise([f.span[0], *f.boundaries, f.span[1]])):
        requested = times[(times > left) & (times <= right)]
        samples = np.unique([left, *requested, right])
        result = lindblad.solve_lindblad_batch(
            prepared[index], current, (left, right), saveat=None if endpoint else samples,
            save_start=not endpoint, output="full", output_when="final" if endpoint else "saveat", **common)
        if endpoint:
            current = result.values
        else:
            if result.t.shape != samples.shape or not np.allclose(result.t, samples, rtol=1e-13, atol=0):
                raise RuntimeError("Batch route returned different sample times")
            for sample in requested:
                output[:, np.searchsorted(times, sample)] = result.values[:, np.searchsorted(samples, sample)]
            current = result.values[:, -1]
    return current[:, :first.layout.n] if endpoint else first.layout.unpack_batch(output)


def run_cpu_scaling(f, args, out, template, prepared):
    """Compare identical 32-row workloads with 1, 4 and physical-core workers."""
    if args.device != "cpu":
        return []
    first = prepared[0] if isinstance(prepared, list) else prepared
    initials = f.initial_states
    if initials is None:
        initials = np.zeros((4, len(f.rho0), len(f.rho0)), complex)
        initials[0] = f.rho0
        for i in range(1, 4):
            initials[i, i - 1, i - 1] = 1.
    target_rows = min(args.batch_rows, 8) if len(f.rho0) >= 64 else args.batch_rows
    count = max(target_rows, len(initials))
    indices = np.arange(count) % len(initials)
    starts = initials[indices]
    packed = first.layout.pack_batch(starts)
    slots, rows = None, None
    # Eight distinct fixed generators, each reused across four initial states.
    # Native ODE and dense routes receive exactly the same parameter-state rows.
    base = first.parameters.base_parameters
    detuning_name = next((name for name in ("detuning", "laser_detuning", "detuning_rad_s") if name in base), None)
    if detuning_name:
        slots = [detuning_name]
        offsets = np.linspace(-.25, .25, 8) * constants.Γ
        rows = np.array([[complex(base[detuning_name]) + offsets[(i // len(initials)) % 8]]
                         for i in range(count)], complex)
    times = validation_times(f)
    reference_mode = PACKED if len(f.rho0) >= 64 else "expanded_sparse"
    tick = time.perf_counter()
    reference = batch_solve(f, prepared, packed, times, solver="dopri5", mode=reference_mode,
                            threads=1, tight=True, slots=slots, rows=rows)
    loose = batch_solve(f, prepared, packed, times, solver="dopri5", mode=reference_mode,
                        threads=1, tight=False, slots=slots, rows=rows)
    reference_difference = float(np.abs(reference - loose).max())
    reference_seconds = time.perf_counter() - tick
    if reference_difference > 1e-6 or not accuracy_pass(metrics(reference, reference)):
        raise RuntimeError(f"Batch reference failed convergence/invariants: {reference_difference}")
    np.savez_compressed(out / f"{f.id}.batch_reference.npz", packed_initial_states=packed,
                        parameter_rows=np.empty((0, 0)) if rows is None else rows,
                        validation_times=times, reference=reference)
    workers = sorted({1, 4, psutil.cpu_count(logical=False) or 1})
    candidate_tolerances = (dict(abstol=1e-10, reltol=1e-8) if len(f.rho0) >= 64
                            else dict(abstol=1e-12, reltol=1e-10))
    configurations = [(solver, mode, worker, endpoint)
                      for solver, mode in (("dopri5", "expanded_sparse"), ("tsit5", PACKED))
                      for worker in workers for endpoint in (False, True)]
    static = not f.overrides and f.id != "r2_eom"
    if static:
        configurations += [("dense_eig", "expanded_sparse", worker, endpoint)
                           for worker in workers for endpoint in (False, True)]
    records, active, sessions = [], [], {}
    try:
        for solver, mode, worker, endpoint in configurations:
            record = copy.deepcopy(template)
            record.pop("timing", None)
            record.pop("validation", None)
            record.pop("skip_reason", None)
            record["status"] = "skipped"
            record["fixture"].update(initial_state_count=len(initials), trajectory_count=count,
                output="endpoint_populations" if endpoint else "full_density_history",
                scan_axes=[] if slots is None else slots)
            record["method"] = {"family": "cpu_multicore", "name": solver, "settings": {
                "solver": solver, "execution_mode": mode, "backend": "rust", "route": "batch",
                "reduce": True, "fixed_step": False, "evolution_device": "cpu", "cuda_options": {},
                "threads": worker, "parallel": True, "blas_threads_per_worker": 1,
                "dt_s": 1e-9, **candidate_tolerances,
                "dense_worker_session": solver == "dense_eig", "batch_rows": count}}
            records.append(record)
            session, setup = None, 0.
            print(f"checking multicore {f.id}: {solver}/{mode} threads={worker} endpoint={endpoint}", flush=True)
            try:
                if solver == "dense_eig":
                    if worker not in sessions:
                        tick = time.perf_counter()
                        sessions[worker] = lindblad.DenseLindbladSession(first, threads=worker)
                        sessions[worker].__enter__()
                        setup = time.perf_counter() - tick
                    session = sessions[worker]
                tick = time.perf_counter()
                full = batch_solve(f, prepared, packed, times, solver=solver, mode=mode,
                                  threads=worker, slots=slots, rows=rows, session=session, **candidate_tolerances)
                validation = {**metrics(full, reference), "reference": f"CPU dopri5 batch, {reference_mode}, 1e-13/1e-11",
                    "reference_convergence": {"method": "dopri5 batch 1e-12/1e-10 vs 1e-13/1e-11",
                        "difference_to_tighter_reference": reference_difference, "threshold_fraction": .1},
                    "accuracy_thresholds": THRESHOLDS, "validation_times_s": times.tolist(),
                    "validation_only_full_density": True, "validation_time_seconds": time.perf_counter() - tick,
                    "batch_reference_seconds": reference_seconds}
                validation["accuracy_gate"] = accuracy_pass(validation)
                if endpoint:
                    value = batch_solve(f, prepared, packed, times, solver=solver, mode=mode,
                                        threads=worker, slots=slots, rows=rows, endpoint=True, session=session, **candidate_tolerances)
                    error = float(abs(value - np.diagonal(reference[:, -1], axis1=-2, axis2=-1).real).max())
                    validation["selected_observable_errors"]["production_endpoint_population"] = error
                    validation["accuracy_gate"] &= error <= 1e-5
                tick = time.perf_counter()
                batch_solve(f, prepared, packed, production_times(f), solver=solver, mode=mode,
                            threads=worker, slots=slots, rows=rows, endpoint=endpoint, session=session, **candidate_tolerances)
                warmup = time.perf_counter() - tick
                record.update(status="measured", validation=validation)
                record["timing"] = {"build_seconds": f.build_seconds, "prepare_seconds": setup,
                    "compile_warmup_seconds": warmup, "solve_seconds": 0., "end_to_end_seconds": 0.,
                    "repetitions": {"solve_seconds": [], "end_to_end_seconds": []},
                    "peak_gpu_bytes": None, "peak_host_bytes": None,
                    "timing_boundary": "warm public batch API through output reconstruction; shared model preparation, worker session startup, reference and validation excluded",
                    "dense_session_startup_seconds": 0. if session is None else session.startup_seconds}
                active.append((record, solver, mode, worker, endpoint, session))
            except Exception as error:
                record["skip_reason"] = f"{type(error).__name__}: {error}"
                print(record["skip_reason"], flush=True)
        rng = np.random.default_rng(20261021)
        for repeat in range(args.repetitions):
            for index in rng.permutation(len(active)):
                record, solver, mode, worker, endpoint, session = active[index]
                tick = time.perf_counter()
                batch_solve(f, prepared, packed, production_times(f), solver=solver, mode=mode,
                            threads=worker, slots=slots, rows=rows, endpoint=endpoint, session=session, **candidate_tolerances)
                elapsed = time.perf_counter() - tick
                for key in ("solve_seconds", "end_to_end_seconds"):
                    record["timing"]["repetitions"][key].append(elapsed)
            print(f"{f.id}: multicore round {repeat + 1}/{args.repetitions}", flush=True)
        for record, *_ in active:
            samples = record["timing"]["repetitions"]["solve_seconds"]
            median = float(np.median(samples))
            record["timing"].update(solve_seconds=median, end_to_end_seconds=median,
                median_seconds=median, minimum_seconds=min(samples), maximum_seconds=max(samples),
                trajectories_per_second=count / median, parameter_state_rows_per_second=count / median)
        for record in records:
            jsonschema.validate(record, SCHEMA)
        atomic_json(out / f"{f.id}.multicore.json", records)
        return records
    finally:
        for session in sessions.values():
            session.close()


def run_fixture(name, args, out):
    f = build_fixture(name)
    env = environment()
    if args.device == "cuda":
        import cupy as cp
        env.update({"gpu": cp.cuda.runtime.getDeviceProperties(0)["name"].decode(),
                    "cuda": str(cp.cuda.runtime.runtimeGetVersion()),
                    "driver": str(cp.cuda.runtime.driverGetVersion()),
                    "cupy": cp.__version__})
    commit = env["package_commit"]
    prepared = prepare(f, Candidate("reference", "dopri5"))
    first_prepared = prepared[0] if isinstance(prepared, list) else prepared
    census = structure(first_prepared, f)
    times = validation_times(f)
    requested_times = production_times(f)
    ref_candidate = Candidate("reference", "dopri5")
    loose = solve(f, prepared, ref_candidate, times, 1e-9)
    reference = solve(f, prepared, ref_candidate, times, 1e-9, tight=True)
    difference = float(np.abs(loose - reference).max())
    if not np.isfinite(difference) or difference > 1e-6:
        raise RuntimeError(f"Reference did not converge: {difference}")
    np.savez_compressed(out / f"{name}.npz", H=np.asarray(f.system.H_symbolic).astype(complex)
                        if not f.system.H_symbolic.free_symbols else np.empty((0, 0)),
                        C=f.system.C_array, rho0=f.rho0, validation_times=times, reference=reference)
    atomic_json(out / f"{name}.manifest.json", {
        "fixture": name, "configuration": f.configuration, "environment": env,
        "structure": census, "H_symbolic": str(f.system.H_symbolic),
        "parameter_graph": first_prepared.parameter_graph,
        "boundary_parameter_graphs": [p.parameter_graph for p in prepared] if isinstance(prepared, list) else [],
        "arrays_sha256": sha256(out / f"{name}.npz"),
    })
    records, active = [], []
    process = psutil.Process()

    def save():
        for record in records:
            jsonschema.validate(record, SCHEMA)
        atomic_json(out / f"{name}.json", records)

    def checkpoint(phase):
        atomic_json(out / f"{name}.progress.json", {"phase": phase, "not_final_records": records})

    selected_candidates = candidates(args.stage, args.device)
    if args.only_solver:
        selected_candidates = [c for c in selected_candidates if c.solver == args.only_solver
                               and c.family in {"native_rust_ode_solver", "scipy_integrator", "python_integrator"}]
    for c in selected_candidates:
        print(f"checking {name}: {c.label}", flush=True)
        record = {
            "status": "skipped", "suite": {"name": "obe_method_selection", "schema_version": 1,
                "source_commit": commit, "run_id": out.name,
                "timestamp_utc": datetime.now(timezone.utc).isoformat()},
            "fixture": {"id": name, "model_commit": commit, "levels": len(f.rho0),
                "initial_state_count": 1, "output": "full_density_history",
                "t_span_s": list(f.span)},
            "method": {"family": c.family, "name": c.solver, "settings": c.settings},
            "environment": env, "structure": census,
        }
        records.append(record)
        tick = time.perf_counter()
        try:
            if c.solver == "dense_eig" and (f.overrides or f.id == "r2_eom"):
                raise ValueError("Not applicable: dense_eig requires a time-independent generator")
            if (len(f.rho0) >= 64 and
                    (c.mode == "reference" or c.solver.startswith(("scipy_", "python_"))
                     or c.solver == "fixed_rk2")):
                raise ValueError(
                    "Staged design: dense-reference/Python/SciPy and fixed_rk2 routes are screened "
                    "on the six controlled fixtures, R(0), and 40-level R(2); the >=64-level "
                    "application screen retains native sparse/structured candidates")
            if c.family == "use_split_input_rhs" and c.mode != "expanded_sparse":
                raise ValueError("Not applicable: use_split_input_rhs changes only the expanded_sparse RHS")
            if c.family == "shared_coefficient_dag" and census["coefficient_count"] == 0:
                raise ValueError("Not applicable: static numeric Hamiltonian has no coefficient DAG")
            slow_synthetic_control = (f.id.startswith("synthetic_") and len(f.rho0) >= 32
                                      and (c.solver in {"python_rk45", "fixed_rk2"} or c.mode == "reference"))
            slow_cross_control = args.stage == "adaptive_cross" and len(f.rho0) >= 32 and c.mode == "reference"
            if slow_synthetic_control or slow_cross_control:
                record["method"]["settings"]["runtime_screen_budget_seconds"] = args.control_budget_seconds
                if args.control_budget_seconds > 0:
                    isolated_runtime_screen(f, c, out, seconds=args.control_budget_seconds,
                                            repetitions=args.repetitions)
            cache_key = (c.backend, c.device, tuple(sorted(c.preparation.items())))
            preparation_reused = cache_key in getattr(f, "_prepared_cache", {})
            p = prepare(f, c)
            p_first = p[0] if isinstance(p, list) else p
            factor = None
            if c.route == "propagator":
                factor = lindblad.prepare_dense_lindblad_propagator(p, f.rho0[None], reduce=c.reduce)
            prep_time = f._prepared_cache[cache_key][1]
            if c.route == "propagator":
                # Include factorization in addition to the shared plan setup.
                prep_time += time.perf_counter() - tick
            tick = time.perf_counter()
            dt = 1e-8 if c.fixed else 1e-9
            convergence = None
            if c.fixed:
                dt, convergence = refine_fixed_step(f, p, c, times, reference, args.max_refinements)
            actual = solve(f, p, c, times, dt, factor=factor)
            if not c.fixed and c.solver != "dense_eig":
                for atol, rtol in ((1e-12, 1e-10), (1e-13, 1e-11)):
                    if accuracy_pass(metrics(actual, reference)):
                        break
                    c.solve_options.update(abstol=atol, reltol=rtol)
                    actual = solve(f, p, c, times, dt, factor=factor)
            validation = {
                **metrics(actual, reference), "reference": "Rust dopri5, expanded_sparse, 1e-12/1e-10",
                "reference_convergence": {"method": "dopri5 1e-10/1e-8 vs 1e-12/1e-10",
                    "difference_to_tighter_reference": difference, "threshold_fraction": 0.1},
                "accuracy_thresholds": THRESHOLDS, "validation_times_s": times.tolist(),
                "validation_only_full_density": True,
                "validation_time_seconds": time.perf_counter() - tick,
            }
            validation["accuracy_gate"] = accuracy_pass(validation)
            if convergence:
                validation["fixed_step_convergence"] = convergence
            if c.route == "periodic":
                tick_factor = time.perf_counter()
                factor = periodic_factor(f, p, c, dt)
                prep_time += time.perf_counter() - tick_factor
            tick = time.perf_counter()
            solve(f, p, c, requested_times, dt, factor=factor)
            warmup = time.perf_counter() - tick
            record.pop("skip_reason", None)
            record["status"] = "measured"
            record["validation"] = validation
            record["method"]["settings"].update({"dt_s": dt,
                "abstol": c.solve_options.get("abstol", 1e-10),
                "reltol": c.solve_options.get("reltol", 1e-8),
                "resolved_cpu_kernel": p_first.resolved_cpu_kernel})
            record["method"]["settings"]["preparation_reused"] = preparation_reused
            record["timing"] = {"build_seconds": f.build_seconds, "prepare_seconds": prep_time,
                "compile_warmup_seconds": warmup, "solve_seconds": 0., "end_to_end_seconds": 0.,
                "repetitions": {"solve_seconds": [], "end_to_end_seconds": []},
                "output_transfer_seconds": None, "serialization_seconds": None,
                "peak_gpu_bytes": None, "peak_host_bytes": None,
                "timing_boundary": "warm public API call through full complex density reconstruction; model construction, preparation, warmup, validation and artifact serialization excluded",
                "host_memory_measurement": "process lifetime peak working set; includes preparation and validation",
            }
            active.append((record, c, p, dt, factor))
            print(f"validated {name}: {c.family}/{c.solver}/{c.mode} pass={validation['accuracy_gate']}", flush=True)
        except Exception as error:
            record["skip_reason"] = f"{type(error).__name__}: {error}"
            print(f"skipped {name}: {c.label}: {record['skip_reason']}", flush=True)
        checkpoint("validation")
    rng = np.random.default_rng(20261020)
    for repeat in range(args.repetitions):
        for index in rng.permutation(len(active)):
            record, c, p, dt, factor = active[index]
            tick = time.perf_counter()
            actual = solve(f, p, c, requested_times, dt, factor=factor)
            elapsed = time.perf_counter() - tick
            if not np.isfinite(actual).all():
                raise RuntimeError(f"Nonfinite timed solve: {c.label}")
            for key in ("solve_seconds", "end_to_end_seconds"):
                record["timing"]["repetitions"][key].append(elapsed)
            mem = process.memory_info()
            record["timing"]["peak_host_bytes"] = getattr(mem, "peak_wset", mem.rss)
            checkpoint("timing")
        print(f"{name}: interleaved round {repeat + 1}/{args.repetitions}", flush=True)
    for record, *_ in active:
        timing = record["timing"]
        samples = timing["repetitions"]["solve_seconds"]
        median = float(np.median(samples))
        timing.update({"solve_seconds": median, "end_to_end_seconds": median,
            "median_seconds": median, "minimum_seconds": min(samples), "maximum_seconds": max(samples),
            "trajectories_per_second": 1 / median, "parameter_state_rows_per_second": 1 / median})
    for solver in ([] if args.device == "cuda" else
                   [*family_choices("cuda_ode_solver"), "periodic_lindblad_propagator", "dense_eig_cuda"]):
        record = {**records[0], "status": "skipped",
                  "method": {"family": "cuda", "name": solver, "settings": {}},
                  "skip_reason": "Deferred by user: CPU benchmarks only; GPU is busy."}
        record.pop("timing", None)
        record.pop("validation", None)
        records.append(record)
    save()
    checkpoint("single_screen_complete")
    if args.multicore:
        run_cpu_scaling(f, args, out, records[0], prepared)


def report(out):
    from method_selection_report_context import model_context

    records = []
    for path in out.glob("*.json"):
        value = json.loads(path.read_text())
        if isinstance(value, list) and path.name != "failures.json":
            records.extend(value)
    lines = ["# OBE method-selection screen", "",
             "Single-trajectory screens and multicore batches (normally 32 rows; RC and the dense N=32 recovery use 8), one BLAS thread per worker. Timings are warm public API calls including output reconstruction. Fixture construction (including any source builder preparation), common plan preparation and validation costs are recorded separately. Three or more interleaved repetitions; ranges are observed minima and maxima.", "",
             "CUDA is deferred while the GPU is busy. CPU switched fixtures use boundary-aligned intervals with frozen gates; EOM/envelopes retain absolute time. Fixed-step dt is halved until convergence and accuracy both pass. Screens alone do not establish full-transit application performance.", "",
             "| Fixture | Solver / RHS / route | Accuracy | Median ms | Range ms |", "|---|---|---|---:|---:|"]
    lines = lines[:-2] + model_context(out, records) + [
        "## Measured methods", "",
        "| Fixture | Solver / RHS / route | Accuracy | Median ms | Range ms |",
        "|---|---|---|---:|---:|"]
    for r in sorted(records, key=lambda r: (r["fixture"]["id"], r.get("timing", {}).get("solve_seconds", float("inf")))):
        if r["status"] != "measured":
            continue
        s, t = r["method"]["settings"], r["timing"]
        label = f"{s['solver']} / {s['execution_mode']} / {s['route']} / {s['evolution_device']}"
        if s["cuda_options"]:
            label += " " + json.dumps(s["cuda_options"])
        extras = {k: s[k] for k in ("cpu_kernel", "use_split_input_rhs", "prepared_hamiltonian_assembly", "shared_coefficient_dag") if k in s}
        if extras:
            label += " " + json.dumps(extras)
        if s["route"] == "propagator":
            label += f" reduce={s['reduce']}"
        if s["route"] in {"batch", "grid"}:
            label += f" threads={s['threads']} / {r['fixture']['output']}"
        elif s.get("production_output"):
            label += f" / {s['production_output']}"
        lines.append(f"| {r['fixture']['id']} | {label} | {'pass' if r['validation']['accuracy_gate'] else 'FAIL'} | {1000*t['solve_seconds']:.3f} | {1000*t['minimum_seconds']:.3f}-{1000*t['maximum_seconds']:.3f} |")
    lines += ["", "## Skips", ""]
    for r in records:
        if r["status"] == "skipped":
            lines.append(f"- {r['fixture']['id']}: {r['method']['name']} {r['method']['settings']}: {r['skip_reason']}")
    (out / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    real_fixtures = ("r0", "r2_static", "r2_eom", "rc", "cu1", "state_cleanup_1")
    pending = []
    missing_cross = [name for name in (*real_fixtures, *[f["id"] for f in SYNTHETIC])
                     if not (out / f"{name}.adaptive_cross.json").exists()]
    if missing_cross:
        pending.append({"stage": "matched adaptive solver/RHS/kernel screens", "fixtures": missing_cross})
    for stage, names, suffix in (
        ("CPU multicore", (*real_fixtures, *[f["id"] for f in SYNTHETIC]), ".multicore.json"),
        ("full-duration finalists", (*real_fixtures, "rc_gaussian"), "_full.json"),
        ("explicit grid_scan", ("r0", "r2_static"), ".grid.json"),
        ("split-input batch", ("r0", "r2_static"), ".split_batch.json"),
    ):
        missing = [name for name in names if not (out / f"{name}{suffix}").exists()]
        if missing:
            pending.append({"stage": stage, "fixtures": missing})
    atomic_json(out / "coverage.json", {
        "implemented_stage": "staged solver/RHS screens, matched adaptive solver/options cross, CPU multicore and full-duration/grid confirmations",
        "measured": sum(r["status"] == "measured" for r in records),
        "accuracy_passed": sum(r["status"] == "measured" and r.get("validation", {}).get("accuracy_gate", False) for r in records),
        "skipped": sum(r["status"] == "skipped" for r in records),
        "deferred_gpu_work": ["CUDA solver/kernel/sharing screens", "periodic CUDA propagators", "CUDA dense evaluation"],
        "remaining_stages": pending,
        "optional_packages": {name: importlib.util.find_spec(name) is not None
                              for name in ("cupy", "torch")},
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", nargs="+", default=[f["id"] for f in MATRIX["fixtures"]])
    parser.add_argument("--stage", choices=("screen", "options", "adaptive_cross"), default="screen")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--output", type=Path, default=HERE / "method_selection_results" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--max-refinements", type=int, default=16)
    parser.add_argument("--fixture-timeout", type=float, default=1800.)
    parser.add_argument("--multicore", action="store_true", help="Also compare 1/4/all-physical-core CPU batches")
    parser.add_argument("--batch-rows", type=int, default=32)
    parser.add_argument("--multicore-only", action="store_true", help="Run only multicore stages for existing single-trajectory records")
    parser.add_argument("--probe-solver", help=argparse.SUPPRESS)
    parser.add_argument("--probe-mode", default="expanded_sparse", help=argparse.SUPPRESS)
    parser.add_argument("--probe-backend", default="rust", help=argparse.SUPPRESS)
    parser.add_argument("--only-solver", help="Recheck one solver family without RHS/option sweeps")
    parser.add_argument("--control-budget-seconds", type=float, default=120.,
                        help="N=32 slow-control screen budget; 0 disables the runtime screen")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[variable] = "1"
    os.environ["PYTHONIOENCODING"] = "utf-8"
    if args.repetitions < 3:
        parser.error("At least three repetitions are required by the results schema")
    if args.control_budget_seconds < 0:
        parser.error("control-budget-seconds must be nonnegative")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.probe_solver:
        with threadpool_limits(limits=1):
            name = args.fixtures[0]
            c = Candidate("runtime_screen", args.probe_solver, args.probe_mode, args.probe_backend)
            stem = f"{name}.{c.solver}.{c.mode}.probe"
            atomic_json(args.output / f"{stem}.json", {"phase": "preparing"})
            f = build_fixture(name)
            p = prepare(f, c)
            atomic_json(args.output / f"{stem}.json", {"phase": "solving"})
            dt, convergence, refinement_seconds = 1e-9, None, 0.
            if c.fixed:
                try:
                    with np.load(args.output / f"{name}.npz") as saved:
                        reference = saved["reference"]
                    tick = time.perf_counter()
                    dt, convergence = refine_fixed_step(f, p, c, validation_times(f), reference, args.max_refinements)
                    refinement_seconds = time.perf_counter() - tick
                except Exception as error:
                    atomic_json(args.output / f"{stem}.json", {"phase": "failed",
                                "error": f"{type(error).__name__}: {error}"})
                    raise
            tick = time.perf_counter()
            density = solve(f, p, c, validation_times(f), dt)
            elapsed = time.perf_counter() - tick
            np.savez_compressed(args.output / f"{stem}.npz", density=density)
            atomic_json(args.output / f"{stem}.json", {"phase": "complete", "solve_seconds": elapsed,
                "refinement_seconds": refinement_seconds, "fixed_step_convergence": convergence,
                "settings": c.settings, "runner_sha256": RUNNER_SHA256})
        return
    if args.worker:
        with threadpool_limits(limits=1):
            if args.multicore_only:
                name = args.fixtures[0]
                f = build_fixture(name)
                template = json.loads((args.output / f"{name}.json").read_text())[0]
                template["environment"] = environment()
                template["suite"]["timestamp_utc"] = datetime.now(timezone.utc).isoformat()
                prepared = prepare(f, Candidate("reference", "dopri5"))
                run_cpu_scaling(f, args, args.output, template, prepared)
            else:
                run_fixture(args.fixtures[0], args, args.output)
        return
    failures = []
    for name in args.fixtures:
        if (args.output / f"{name}.json").exists() and not args.multicore_only:
            raise FileExistsError(f"Refusing to overwrite completed fixture {name}; use a new output directory")
        command = [sys.executable, str(Path(__file__).resolve()), "--worker", "--fixtures", name,
                   "--stage", args.stage, "--output", str(args.output),
                   "--device", args.device,
                   "--control-budget-seconds", str(args.control_budget_seconds),
                   "--repetitions", str(args.repetitions), "--max-refinements", str(args.max_refinements)]
        if args.multicore:
            command += ["--multicore", "--batch-rows", str(args.batch_rows)]
        if args.multicore_only:
            command += ["--multicore-only", "--batch-rows", str(args.batch_rows)]
        if args.only_solver:
            command += ["--only-solver", args.only_solver]
        print(f"Starting {name}", flush=True)
        with (args.output / f"{name}.log").open("w", encoding="utf-8") as log:
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT)
            try:
                code = process.wait(timeout=args.fixture_timeout)
                if code:
                    failures.append({"fixture": name, "returncode": code})
            except subprocess.TimeoutExpired:
                stop_process_tree(process)
                failures.append({"fixture": name, "error": "fixture timeout", "timeout_seconds": args.fixture_timeout})
        atomic_json(args.output / "failures.json", failures)
        report(args.output)
    print(f"Report: {args.output / 'REPORT.md'}", flush=True)
    if failures:
        raise SystemExit(f"Fixture failures: {failures}")


if __name__ == "__main__":
    main()
