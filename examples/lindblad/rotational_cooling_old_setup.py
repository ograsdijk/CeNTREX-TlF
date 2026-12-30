"""GPU example for the published CeNTREX rotational-cooling apparatus.

Preview inputs without solving:
    python examples/lindblad/rotational_cooling_old_setup.py
Run the previewed grid:
    python examples/lindblad/rotational_cooling_old_setup.py --execute

See rotational_cooling_old_setup.md for assumptions and convergence checks.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from dataclasses import asdict, dataclass
from fractions import Fraction
from itertools import pairwise, product
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from centrex_tlf import couplings, hamiltonian, lindblad, states, transitions
from centrex_tlf.constants import X_B_REFERENCE_FREQUENCY_HZ, ED_XtB, XConstants
from centrex_tlf.couplings.polarization import Polarization
from centrex_tlf.utils.multipass import multipass_prism_order
from centrex_tlf.utils.population import (
    generate_uniform_population_state_indices,
    thermal_population,
)
from centrex_tlf.utils.rabi import intensity_to_rabi

ROOT = Path(__file__).resolve().parents[2]
PAPER = "https://arxiv.org/abs/2501.05578"


@dataclass(frozen=True)
class Apparatus:
    """SI values except B_G; unspecified experimental inputs remain assumptions."""

    uv_power_W: float = (
        1000 * 10 * 2 * np.pi * (0.002 / 4) * (0.010 / 4)
    )  # paper first-pass peak and diameters
    uv_diameter_z_m: float = 0.002  # 1/e^2 intensity diameter, along molecules
    uv_diameter_y_m: float = 0.010  # 1/e^2 intensity diameter, vertical
    passes: int = 13
    transmission: float = (140 / 1000) ** (1 / 12)  # uniform-loss inference from paper endpoints
    center_span_m: float = np.sqrt(2) * 0.0254 + 0.004  # notebook center lattice
    microwave_intensity_12_W_m2: float = 680.0  # published maximum, not run-specific
    microwave_intensity_23_W_m2: float = 680.0
    microwave_intensity_fwhm_m: float = 0.0254
    microwave_angle_deg: float = 33.0
    microwave_switch_Hz: float = 1e6
    microwave_relative_phase_rad: float = np.pi / 2  # not specified by paper
    eom_Hz: float = 1.6e6
    eom_beta: float = 3.8
    carrier_Hz: float = X_B_REFERENCE_FREQUENCY_HZ  # calibrated R2 reference
    B_G: tuple[float, float, float] = (0.0, 0.0, 0.0)  # explicit zero-B model
    temperature_K: float = 6.3
    dark_lifetimes: float = 25.0

    def __post_init__(self):
        positive = [
            self.uv_diameter_z_m,
            self.uv_diameter_y_m,
            self.center_span_m,
            self.microwave_intensity_fwhm_m,
            self.carrier_Hz,
            self.temperature_K,
            self.microwave_switch_Hz,
            self.eom_Hz,
            self.dark_lifetimes,
        ]
        if not all(np.isfinite(x) and x > 0 for x in positive):
            raise ValueError(
                "Beam dimensions, frequencies, temperature and lifetime count must be positive"
            )
        if self.passes < 3 or self.passes % 2 != 1:
            raise ValueError("Use an odd pass count >=3")
        if not 0 < self.transmission <= 1:
            raise ValueError("Transmission must lie in (0,1]")
        if (
            min(self.uv_power_W, self.microwave_intensity_12_W_m2, self.microwave_intensity_23_W_m2)
            < 0
        ):
            raise ValueError("Optical power and microwave intensities must be nonnegative")
        if len(self.B_G) != 3 or not np.isfinite(self.B_G).all():
            raise ValueError("B_G must be a finite three-vector")

    @property
    def sigma_z(self):
        return self.uv_diameter_z_m / 4

    @property
    def sigma_y(self):
        return self.uv_diameter_y_m / 4

    @property
    def length_m(self):
        # Retain four intensity sigmas beyond the outermost pass centers.
        return self.center_span_m + 8 * self.sigma_z


def pass_geometry(config):
    centers = np.linspace(-config.center_span_m / 2, config.center_span_m / 2, config.passes)
    return [
        dict(
            optical_pass=n,
            center_z_m=float(z),
            direction=1 if n % 2 else -1,
            power_W=config.uv_power_W * config.transmission ** (n - 1),
        )
        for n, z in zip(multipass_prism_order(config.passes), centers, strict=True)
    ]


def prepare(config, *, optical_combination="coherent"):
    """Assemble through the library's public molecular/OBE APIs once."""
    if optical_combination not in ("coherent", "intensity_sum", "direction_intensity_sum"):
        raise ValueError("Unknown optical combination")
    longitudinal = np.array([0.0, 0.0, 1.0])
    angle = np.deg2rad(config.microwave_angle_deg)
    directions = [
        np.array([-np.cos(angle), np.sin(angle), 0.0]),
        np.array([np.cos(angle), np.sin(angle), 0.0]),
    ]
    polarizations = [[Polarization(longitudinal.astype(complex), "UV_longitudinal")]]
    for i, direction in enumerate(directions):
        polarizations.append(
            [
                Polarization(longitudinal.astype(complex), f"MW{i + 1}_L"),
                Polarization(np.cross(longitudinal, direction).astype(complex), f"MW{i + 1}_T"),
            ]
        )
    drives = [
        transitions.P2_F1_3o2_F1,
        transitions.MicrowaveTransition(1, 2),
        transitions.MicrowaveTransition(2, 3),
    ]
    selectors = couplings.generate_transition_selectors(
        drives, polarizations, phase_modulations=[True, False, False]
    )
    system = lindblad.generate_OBE_system_transitions(
        drives,
        selectors,
        E=np.zeros(3),
        B=np.asarray(config.B_G),
        qn_compact=False,
        retain_opposite_parity_levels=True,
        normalize_pol=True,
        Jmax_X=5,
        Jmax_B=3,
    )
    generated = lindblad.generate_lindblad_parameters(selectors)
    base, compound = dict(generated.base_parameters), dict(generated.compound_parameters)
    base.update(
        center=0.0,
        sigma_time=1.0,
        forward_speed=184.0,
        doppler_rad_s=0.0,
        optical_phase_advance=0.0,
        optical_gate=1.0,
        **{"δ0": 0.0, "β0": config.eom_beta, "ωphase0": 2 * np.pi * config.eom_Hz},
    )
    terms = []
    intensity_terms = []
    direction_terms = {1: [], -1: []}
    for row in pass_geometry(config):
        n, z, sign = row["optical_pass"], row["center_z_m"], row["direction"]
        peak = row["power_W"] / (2 * np.pi * config.sigma_z * config.sigma_y)
        amplitude = float(intensity_to_rabi(peak, abs(system.couplings[0].main_coupling), ED_XtB))
        intensity_terms.append(
            f"({amplitude**2:.17g}*gaussian_1d(forward_speed*(t-center),"
            f"{z:.17g},{config.sigma_z:.17g}))"
        )
        direction_terms[sign].append(intensity_terms[-1])
        terms.append(
            f"({amplitude:.17g}*gaussian_1d(forward_speed*(t-center),"
            f"{z:.17g},{np.sqrt(2) * config.sigma_z:.17g})*"
            f"exp(I*({n - 1}*optical_phase_advance-({sign})*doppler_rad_s*(t-center))))"
        )
    envelope = "(" + "+".join(terms) + ")"
    if optical_combination == "intensity_sum":
        envelope = "sqrt(" + "+".join(intensity_terms) + ")"
    if optical_combination == "direction_intensity_sum":
        envelope = (
            "("
            + "+".join(
                "sqrt(" + "+".join(direction_terms[sign]) + ")*"
                f"exp(I*({0 if sign == 1 else 1}*optical_phase_advance-({sign})*doppler_rad_s*(t-center)))"
                for sign in (1, -1)
            )
            + ")"
        )
    compound[str(selectors[0].Ω)] = "optical_gate*" + envelope + "*phase_modulation(t,β0,ωphase0)"
    peaks = []
    for i, intensity in enumerate(
        [config.microwave_intensity_12_W_m2, config.microwave_intensity_23_W_m2], 1
    ):
        peak = float(
            intensity_to_rabi(intensity, abs(system.couplings[i].main_coupling), XConstants.D)
        )
        peaks.append(peak)
        base.pop(f"Ω{i}", None)
        base.update(
            {
                f"mw_peak{i}": peak,
                f"mw_center{i}": 0.0,
                f"δ{i}": 0.0,
                f"ω{i}": 2 * np.pi * config.microwave_switch_Hz,
                f"φ{i}": 0.0 if i == 1 else config.microwave_relative_phase_rad,
            }
        )
        compound[f"Ω{i}"] = f"mw_peak{i}*gaussian_1d(t,mw_center{i},sigma_time)"
    params = lindblad.LindbladParameters(base, compound)
    prepared = lindblad.prepare_lindblad_problem(
        system, params, backend="rust", hamiltonian_representation="decomposed"
    )
    groups = [
        np.asarray(
            states.QuantumSelector(electronic=states.ElectronicState.X, J=j).get_indices(system.QN),
            int,
        ).ravel()
        for j in range(4)
    ]
    assert [len(g) for g in groups] == [4, 12, 20, 28]
    initial = np.asarray(
        [
            generate_uniform_population_state_indices(indices, len(system.QN))
            for indices in groups[1:]
        ]
    )
    f0 = np.asarray(
        states.QuantumSelector(electronic=states.ElectronicState.X, J=0, F=0).get_indices(
            system.QN
        ),
        int,
    ).ravel()
    assert len(f0) == 1
    return SimpleNamespace(
        optical_combination=optical_combination,
        prepared=prepared,
        initial=initial,
        groups=groups,
        f0=int(f0[0]),
        labels=[str(q) for q in system.QN],
        peaks=peaks,
        H_int=np.asarray(system.H_int),
        collapse=np.asarray(system.C_array),
    )


SLOTS = [
    "δ0",
    "center",
    "sigma_time",
    "forward_speed",
    "doppler_rad_s",
    "optical_phase_advance",
    "optical_gate",
    "mw_peak1",
    "mw_peak2",
    "mw_center1",
    "mw_center2",
]


def parameter_rows(config, context, points):
    sigma_I = config.microwave_intensity_fwhm_m / np.sqrt(8 * np.log(2))
    angle = np.deg2rad(config.microwave_angle_deg)
    rows = []
    for p in points:
        v, u = p["forward_m_s"], p["transverse_m_s"]
        height = p.get("height_mm", 0.0) * 1e-3
        center = config.length_m / (2 * v)
        speed_squared = v * v + (u * np.sin(angle)) ** 2
        mw_peaks, mw_centers = [], []
        # Exact Gaussian distance from each MW ray for r=(u*tau, height, v*tau).
        for peak, kx in zip(context.peaks, [-np.cos(angle), np.cos(angle)], strict=True):
            cross = -u * height * kx * np.sin(angle)
            closest_squared = max(0.0, (height * np.cos(angle)) ** 2 - cross**2 / speed_squared)
            mw_peaks.append(peak * np.exp(-closest_squared / (4 * sigma_I**2)))
            mw_centers.append(center - cross / speed_squared)
        rows.append(
            [
                2 * np.pi * 1e6 * p["laser_detuning_MHz"],
                center,
                np.sqrt(2) * sigma_I / np.sqrt(speed_squared),
                v,
                2 * np.pi * config.carrier_Hz / 299792458.0 * u,
                2 * np.pi * float(Fraction(p["phase_numerator"], p["phase_denominator"])),
                np.exp(-(height**2) / (4 * config.sigma_y**2)),
                *mw_peaks,
                *mw_centers,
            ]
        )
    return np.asarray(rows, dtype=complex)


def solve_batch(config, context, points, dt, progress=None, span=None, *, full_density=False):
    """Common time interval; short GPU segments provide actual in-batch progress."""
    if getattr(context, "optical_combination", "coherent") == "intensity_sum" and any(
        p["transverse_m_s"] != 0 for p in points
    ):
        raise ValueError("Single-envelope intensity sum requires zero transverse velocity")
    velocities = {p["forward_m_s"] for p in points}
    if len(velocities) != 1:
        raise ValueError("A GPU batch must share forward velocity")
    end = config.length_m / next(iter(velocities))
    lo, hi = (0.0, end) if span is None else span
    pars = parameter_rows(config, context, points)
    packed = np.asarray(
        [context.prepared.layout.pack(context.initial[p["initial_J"] - 1]) for p in points]
    )
    kwargs = dict(
        solver="fixed_tsit5",
        evolution_device="cuda",
        execution_mode="expanded_sparse",
        dt=dt,
        maxiters=1_000_000,
        parameter_slots=SLOTS,
        output="full",
        output_when="final",
        cuda_options=lindblad.CudaSolverOptions(batch_size=512),
    )
    # 5us is an integer number of polarization quarters and nominal fixed steps.
    edges = np.r_[lo, np.arange(lo + 5e-6, hi - 1e-15, 5e-6), hi]
    for left, right in pairwise(edges):
        result = lindblad.solve_lindblad_batch(
            context.prepared, packed, (float(left), float(right)), parameter_batch=pars, **kwargs
        )
        packed = np.ascontiguousarray(result.values)
        if progress:
            progress(0.98 * (right - lo) / (hi - lo), "in light")
    exit_rho = np.asarray([context.prepared.layout.unpack(row) for row in packed])
    dark = pars.copy()
    for name in ("optical_gate", "mw_peak1", "mw_peak2"):
        dark[:, SLOTS.index(name)] = 0.0
    result = lindblad.solve_lindblad_batch(
        context.prepared,
        packed,
        (hi, hi + config.dark_lifetimes / float(hamiltonian.Γ)),
        parameter_batch=dark,
        **kwargs,
    )
    densities = np.stack(
        [exit_rho, np.asarray([context.prepared.layout.unpack(row) for row in result.values])],
        axis=1,
    )
    if (
        not np.isfinite(densities).all()
        or abs(np.trace(densities, axis1=-2, axis2=-1) - 1).max() > 1e-8
    ):
        raise RuntimeError("Density validation failed")
    if progress:
        progress(1.0, "saving endpoints")
    return densities if full_density else densities.diagonal(axis1=-2, axis2=-1).real.copy()


def progress_bar(done, total, started, message):
    fraction = min(1.0, done / total)
    filled = int(30 * fraction)
    elapsed = time.monotonic() - started
    eta = f" | ETA {(elapsed / fraction - elapsed) / 60:.1f} min" if fraction > 0.005 else ""
    text = f"[{'#' * filled}{'-' * (30 - filled)}] {100 * fraction:6.2f}% | {elapsed / 60:.1f} min{eta} | {message}"
    width = shutil.get_terminal_size((120, 25)).columns - 1
    print("\r" + text[:width].ljust(width), end="", flush=True)
    status_path = os.environ.get("RC_PROGRESS_FILE")
    now = time.monotonic()
    if status_path and (now - getattr(progress_bar, "last_status", 0.0) >= 3 or done >= total):
        Path(status_path).write_text(
            json.dumps(
                dict(
                    done=float(done),
                    total=int(total),
                    elapsed_s=elapsed,
                    message=message,
                    updated=time.strftime("%Y-%m-%d %H:%M:%S"),
                )
            ),
            encoding="utf-8",
        )
        progress_bar.last_status = now


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--execute", action="store_true", help="solve on GPU; default previews inputs"
    )
    parser.add_argument("--forward-velocities", type=float, nargs="+", default=[184.0])
    parser.add_argument("--heights-mm", type=float, nargs="+", default=[0.0, 2.5, 5.0])
    parser.add_argument(
        "--transverse-velocities",
        type=float,
        nargs="+",
        default=(np.arange(-20, 21, 2) * 1e6 * 299792458.0 / X_B_REFERENCE_FREQUENCY_HZ).tolist(),
    )
    parser.add_argument(
        "--laser-detunings",
        type=float,
        nargs="+",
        default=list(np.arange(-20.0, 20.1, 2.0)),
        help="MHz",
    )
    parser.add_argument("--phase-count", type=int, default=17)
    parser.add_argument(
        "--b-field",
        type=float,
        nargs=3,
        default=[0.0, 0.0, 0.0],
        help="Gauss in beam frame; zero-field approximation by default",
    )
    parser.add_argument("--mw-relative-phase", type=float, default=np.pi / 2)
    parser.add_argument("--uv-power-mW", type=float, default=Apparatus().uv_power_W * 1000)
    parser.add_argument("--transmission", type=float, default=Apparatus().transmission)
    parser.add_argument("--dt-ns", type=float, default=250 / 112)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument(
        "--skip-step-check", action="store_true", help="only for already validated settings"
    )
    parser.add_argument(
        "--output", type=Path, default=ROOT / ".cache/lindblad/rotational_cooling_old_setup"
    )
    args = parser.parse_args()
    if args.phase_count < 1 or not 1 <= args.batch_size <= 512 or args.dt_ns <= 0:
        parser.error("phase count and timestep must be positive; batch size1..512")
    if any(not np.isfinite(v) or v <= 0 for v in args.forward_velocities):
        parser.error("Forward velocities must be finite and positive")
    if not np.isfinite(args.transverse_velocities + args.laser_detunings + args.heights_mm).all():
        parser.error("Scan coordinates must be finite")
    config = Apparatus(
        uv_power_W=args.uv_power_mW / 1000,
        transmission=args.transmission,
        B_G=tuple(args.b_field),
        microwave_relative_phase_rad=args.mw_relative_phase,
    )
    points = [
        dict(
            forward_m_s=v,
            height_mm=h,
            transverse_m_s=u,
            laser_detuning_MHz=d,
            initial_J=j,
            phase_numerator=Fraction(k, args.phase_count).numerator,
            phase_denominator=Fraction(k, args.phase_count).denominator,
        )
        for v, h, u, d, j, k in product(
            args.forward_velocities,
            args.heights_mm,
            args.transverse_velocities,
            args.laser_detunings,
            [1, 2, 3],
            range(args.phase_count),
        )
    ]
    assumptions = [
        "Zero B and quarter-period MW offset are configurable assumptions, not old measured values",
        "coherent phases constant per trajectory; uniform correlated phase quadrature unvalidated",
        "unchanged UV polarization, equal optical path increments, no EOM propagation delays",
        "straight paths at separate heights; no height weights or detection-response ensemble",
        "UV power and uniform attenuation inferred from paper first/last peak intensities; MW intensity is paper maximum",
        "pass-center lattice remains a notebook geometry approximation, not a paper ray trace",
        "calibrated R2 carrier used for Doppler; not an absolute P2 frequency calibration",
    ]
    request = dict(
        apparatus=asdict(config),
        paper=PAPER,
        assumptions=assumptions,
        scan_points=points,
        dt_s=args.dt_ns * 1e-9,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    print(
        f"GPU old RC: {len(points)} trajectories | UV{config.uv_power_W * 1000:g}mW | 13passes | 2x10mm diameters"
    )
    print(
        f"{len(args.forward_velocities)} forward x {len(args.heights_mm)} heights x {len(args.transverse_velocities)} transverse x "
        f"{len(args.laser_detunings)} laser detunings x3 initial J x{args.phase_count} optical phases"
    )
    print("Assumptions:\n- " + "\n- ".join(assumptions))
    if not args.execute:
        print("Preview only. Add --execute to run on the GPU.")
        return
    from centrex_tlf.lindblad.cuda import _cupy

    _cupy()
    folder = args.output / time.strftime("%Y%m%d-%H%M%S")
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "inputs.json").write_text(json.dumps(request, indent=2), encoding="utf-8")
    print("Preparing shared Hamiltonian...", flush=True)
    context = prepare(config)
    dt = request["dt_s"]
    if not args.skip_step_check:
        check = [
            dict(
                forward_m_s=min(args.forward_velocities),
                transverse_m_s=u,
                height_mm=height,
                laser_detuning_MHz=d,
                initial_J=j,
                phase_numerator=k,
                phase_denominator=4,
            )
            for u, d, j, k, height in [
                (0.0, 0.0, 2, 0, 0.0),
                (
                    max(args.transverse_velocities, key=abs),
                    max(args.laser_detunings, key=abs),
                    3,
                    1,
                    max(args.heights_mm, key=abs),
                ),
            ]
        ]
        print("GPU density step-halving check before production...", flush=True)
        check_start = time.monotonic()

        def check_progress(fraction, stage):
            progress_bar(fraction, 1, check_start, f"timestep candidate | {stage}")

        candidate = solve_batch(config, context, check, dt, check_progress, full_density=True)
        print()
        check_start = time.monotonic()

        def reference_progress(fraction, stage):
            progress_bar(fraction, 1, check_start, f"half-step reference | {stage}")

        reference = solve_batch(
            config, context, check, dt / 2, reference_progress, full_density=True
        )
        print()
        diff = abs(candidate - reference)
        mask = abs(reference) >= 1e-6
        rel = float(np.max(diff[mask] / abs(reference[mask]))) if mask.any() else 0.0
        small = float(diff[~mask].max()) if (~mask).any() else 0.0
        validation = dict(
            max_relative_above_cutoff=rel,
            max_absolute_below_cutoff=small,
            passed=rel <= 0.01 and small <= 1e-6,
        )
        (folder / "step_check.json").write_text(json.dumps(validation, indent=2), encoding="utf-8")
        if not validation["passed"]:
            raise RuntimeError("Step check failed; reduce --dt-ns before production")
        print(f"Step check passed: max relative error {rel:.3g}", flush=True)
    started = time.monotonic()
    completed = 0
    per_velocity = []
    for vi, v in enumerate(args.forward_velocities):
        rows = [p for p in points if p["forward_m_s"] == v]
        blocks = []
        for begin in range(0, len(rows), args.batch_size):
            batch = rows[begin : begin + args.batch_size]
            size = len(batch)

            def callback(fraction, stage, saved=completed, size=size, velocity=v):
                progress_bar(
                    saved + size * fraction,
                    len(points),
                    started,
                    f"v={velocity:g}m/s | {size} concurrent | {stage}",
                )

            rho = solve_batch(config, context, batch, dt, callback)
            blocks.append(rho)
            completed += size
        raw = np.concatenate(blocks)
        shaped = raw.reshape(
            len(args.heights_mm),
            len(args.transverse_velocities),
            len(args.laser_detunings),
            3,
            args.phase_count,
            2,
            len(context.labels),
        )
        mean = shaped.mean(axis=4)
        np.savez_compressed(
            folder / f"forward_{vi:03d}.npz",
            points_json=json.dumps(rows),
            populations=raw,
            phase_averaged_populations=mean,
            heights_mm=np.asarray(args.heights_mm),
            state_labels=np.asarray(context.labels),
            initial_populations=context.initial.diagonal(axis1=-2, axis2=-1).real,
            transverse_velocities=np.asarray(args.transverse_velocities),
            laser_detunings_MHz=np.asarray(args.laser_detunings),
            forward_velocity=v,
            note="Uniform correlated optical phase quadrature; convergence not established",
        )
        per_velocity.append(mean)
        progress_bar(completed, len(points), started, f"v={v:g}m/s | endpoints saved")
    print()
    weights = np.asarray(thermal_population(np.arange(4), config.temperature_K))
    weights /= weights.sum()
    curves = []
    for vi, v in enumerate(args.forward_velocities):
        for hi, height in enumerate(args.heights_mm):
            for ui, u in enumerate(args.transverse_velocities):
                for di, d in enumerate(args.laser_detunings):
                    diag = np.einsum("jn,j->n", per_velocity[vi][hi, ui, di, :, 1], weights[1:])
                    diag[context.groups[0]] += weights[0] / 4
                    curves.append(
                        dict(
                            forward_m_s=v,
                            height_mm=height,
                            transverse_m_s=u,
                            laser_detuning_MHz=d,
                            gain_F0=float(diag[context.f0] / (weights[0] / 4)),
                            remnant_J1_J2_J3=float(sum(diag[g].sum() for g in context.groups[1:])),
                        )
                    )
    (folder / "summary.json").write_text(
        json.dumps(
            dict(
                phase_count=args.phase_count,
                phase_convergence="not established",
                initial_J_weights=weights.tolist(),
                results=curves,
            ),
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Complete: {folder}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        raise SystemExit(130) from None
