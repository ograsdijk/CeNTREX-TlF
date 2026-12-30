"""Compare summed intensities with saved coherent phase means at zero Doppler."""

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
    heights, detunings = data["heights_mm"], data["laser_detunings_MHz"]
    ui = int(np.flatnonzero(data["transverse_velocities"] == 0)[0])
    coherent = data["phase_averaged_populations"][:, ui]
    points = [
        dict(
            forward_m_s=float(data["forward_velocity"]),
            height_mm=float(h),
            transverse_m_s=0.0,
            laser_detuning_MHz=float(d),
            initial_J=j,
            phase_numerator=0,
            phase_denominator=1,
        )
        for h in heights
        for d in detunings
        for j in (1, 2, 3)
    ]
    print(f"Preparing intensity sum: {len(points)} trajectories", flush=True)
    context = rc.prepare(config, optical_combination="intensity_sum")
    np.testing.assert_array_equal(data["state_labels"], context.labels)
    started = time.monotonic()

    def progress(fraction, stage):
        rc.progress_bar(fraction, 1, started, f"intensity sum | {stage}")

    populations = rc.solve_batch(config, context, points, request["dt_s"], progress)
    summed = populations.reshape(len(heights), len(detunings), 3, 2, len(context.labels))
    np.savez_compressed(
        args.source / "intensity_sum_comparison.npz",
        summed_intensity_populations=summed,
        coherent_phase_mean_populations=coherent,
        heights_mm=heights,
        laser_detunings_MHz=detunings,
        state_labels=data["state_labels"],
    )
    weights = np.asarray(rc.thermal_population(np.arange(4), config.temperature_K))
    weights /= weights.sum()
    thermal_coherent = np.einsum("hdjen,j->hden", coherent, weights[1:])
    thermal_summed = np.einsum("hdjen,j->hden", summed, weights[1:])
    for thermal in (thermal_coherent, thermal_summed):
        thermal[..., context.groups[0]] += weights[0] / 4
    rows = []
    for hi, h in enumerate(heights):
        for di, d in enumerate(detunings):
            c, s = thermal_coherent[hi, di, 1], thermal_summed[hi, di, 1]
            rows.append(
                dict(
                    height_mm=float(h),
                    detuning_MHz=float(d),
                    coherent_gain=float(c[context.f0] / (weights[0] / 4)),
                    intensity_sum_gain=float(s[context.f0] / (weights[0] / 4)),
                    coherent_remnant=float(sum(c[g].sum() for g in context.groups[1:])),
                    intensity_sum_remnant=float(sum(s[g].sum() for g in context.groups[1:])),
                    max_state_population_difference=float(abs(s - c).max()),
                )
            )
    diff = abs(summed - coherent)
    report = dict(
        source=str(args.source),
        transverse_velocity_m_s=0,
        trajectory_count=len(points),
        elapsed_s=time.monotonic() - started,
        max_independent_J_population_difference=float(diff.max()),
        max_thermal_population_difference=float(abs(thermal_summed - thermal_coherent).max()),
        comparison="sqrt(sum of pass intensities), same common EOM; zero Doppler only",
        results=rows,
    )
    (args.source / "intensity_sum_comparison.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(
        "\n" + json.dumps({k: v for k, v in report.items() if k != "results"}, indent=2), flush=True
    )
    for row in rows:
        if row["detuning_MHz"] == 0:
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
