"""Check direction-wise intensity sums, retaining opposite Doppler shifts."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import rotational_cooling_old_setup as rc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    request = json.loads((args.source / "inputs.json").read_text(encoding="utf-8"))
    config = rc.Apparatus(**request["apparatus"])
    data = np.load(args.source / "forward_000.npz")
    heights = data["heights_mm"]
    us = [
        int(np.argmin(abs(data["transverse_velocities"] - target)))
        for target in [-4.35, -1.63, 1.63, 4.35]
    ]
    ds = [int(np.flatnonzero(data["laser_detunings_MHz"] == target)[0]) for target in [-8, 0, 8]]
    velocities = data["transverse_velocities"][us]
    detunings = data["laser_detunings_MHz"][ds]
    reference = data["phase_averaged_populations"][:, us][:, :, ds]
    points = [
        dict(
            forward_m_s=float(data["forward_velocity"]),
            height_mm=float(h),
            transverse_m_s=float(u),
            laser_detuning_MHz=float(d),
            initial_J=j,
            phase_numerator=k,
            phase_denominator=2,
        )
        for h in heights
        for u in velocities
        for d in detunings
        for j in (1, 2, 3)
        for k in (0, 1)
    ]
    print(f"Preparing direction-wise intensity sum: {len(points)} trajectories", flush=True)
    context = rc.prepare(config, optical_combination="direction_intensity_sum")
    np.testing.assert_array_equal(data["state_labels"], context.labels)
    started = time.monotonic()

    def progress(fraction, stage):
        rc.progress_bar(fraction, 1, started, f"direction sum | {stage}")

    raw = rc.solve_batch(config, context, points, request["dt_s"], progress)
    raw = raw.reshape(len(heights), len(us), len(ds), 3, 2, 2, len(context.labels))
    mean = raw.mean(axis=4)
    weights = np.asarray(rc.thermal_population(np.arange(4), config.temperature_K))
    weights /= weights.sum()
    thermal_reference = np.einsum("hudjen,j->huden", reference, weights[1:])
    thermal_samples = np.einsum("hudjpen,j->hudpen", raw, weights[1:])
    for thermal in (thermal_reference, thermal_samples):
        thermal[..., context.groups[0]] += weights[0] / 4
    thermal_mean = thermal_samples.mean(axis=3)
    rows = []
    for hi, h in enumerate(heights):
        for ui, u in enumerate(velocities):
            for di, d in enumerate(detunings):
                c, s = thermal_reference[hi, ui, di, 1], thermal_mean[hi, ui, di, 1]
                phase_gains = thermal_samples[hi, ui, di, :, 1, context.f0] / (weights[0] / 4)
                rows.append(
                    dict(
                        height_mm=float(h),
                        transverse_m_s=float(u),
                        detuning_MHz=float(d),
                        coherent_gain=float(c[context.f0] / (weights[0] / 4)),
                        direction_sum_gain=float(s[context.f0] / (weights[0] / 4)),
                        two_relative_phase_gains=phase_gains.tolist(),
                        coherent_remnant=float(sum(c[g].sum() for g in context.groups[1:])),
                        direction_sum_remnant=float(sum(s[g].sum() for g in context.groups[1:])),
                        max_state_population_difference=float(abs(c - s).max()),
                    )
                )
    report = dict(
        trajectory_count=len(points),
        elapsed_s=time.monotonic() - started,
        model="intensity sums within each k direction; two coherent fields; relative phase 0/pi",
        phase_convergence="two phases diagnostic only; original 17-phase convergence not established",
        max_independent_J_population_difference=float(abs(mean - reference).max()),
        max_thermal_population_difference=float(abs(thermal_mean - thermal_reference).max()),
        max_relative_gain_difference_percent=max(
            abs(r["direction_sum_gain"] / r["coherent_gain"] - 1) * 100 for r in rows
        ),
        max_relative_phase_gain_spread_percent=max(
            abs(r["two_relative_phase_gains"][0] - r["two_relative_phase_gains"][1])
            / r["direction_sum_gain"]
            * 100
            for r in rows
        ),
        results=rows,
    )
    np.savez_compressed(
        args.source / "direction_intensity_comparison.npz",
        populations=raw,
        coherent_phase_mean_populations=reference,
        heights_mm=heights,
        transverse_velocities=velocities,
        laser_detunings_MHz=detunings,
        relative_phases_rad=[0.0, np.pi],
        state_labels=data["state_labels"],
    )
    (args.source / "direction_intensity_comparison.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(
        "\n" + json.dumps({k: v for k, v in report.items() if k != "results"}, indent=2), flush=True
    )


if __name__ == "__main__":
    main()
