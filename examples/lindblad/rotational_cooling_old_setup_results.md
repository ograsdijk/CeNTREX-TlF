# Old-paper rotational cooling: results and optical intensity comparisons

Results from the 2026-10-14/15 GPU study. This report and the companion small
JSON file belong in version control. Large trajectory arrays remain in the
ignored local cache; the numerical findings below do not require those arrays
to read. Simulation entry points are linked in
[the example guide](rotational_cooling_old_setup.md).

## Completed coherent reference scan

All 67,473 trajectories completed. Production elapsed: 16.58 h. Exit code 0.

Paper-derived first-pass power: 78.539816 mW; transmission 0.8488755072 (15.11245% loss/pass). Three heights, 21 transverse velocities, 21 common laser detunings, three initial J mixtures, 17 optical phase advances. Forward speed 184 m/s.

### Zero transverse velocity and zero common laser detuning

6.3 K initial distribution restricted and normalized to J=0..3: 8.9268%, 24.1937%, 32.9093%, 33.9702%. Initial J=0 is unchanged. Means below are over 17 optical phase advances only, with no height or velocity averaging.

| Height (mm) | F=0 gain | Remaining J=1..3 (%) | Final J=0 / 1 / 2 / 3 (%) |
|---:|---:|---:|---|
| 0 | 29.3198 | 0.2132 | 99.7868 / 0.0427 / 0.0702 / 0.1003 |
| 2.5 | 29.0733 | 1.0038 | 98.9962 / 0.1995 / 0.3309 / 0.4734 |
| 5 | 22.7929 | 21.1537 | 78.8463 / 4.1837 / 7.1580 / 9.8120 |

### Validation and limits

Full-density timestep check: maximum relative entry error above magnitude 1e-6 was 0.01636%; maximum absolute error below the cutoff was 1.086e-11. All saved populations finite and nonnegative; maximum population-sum error 4.30e-14. Density matrices were evolved internally but not saved.

Seventeen optical phases are not a demonstrated converged quadrature. Height weights, velocity/detection weighting, and a detector response are not supplied. Zero magnetic field and the approximate pass-center lattice remain model assumptions. The ±5.43 m/s transverse scan does not establish convergence for a flat distribution extending beyond that range; do not interpret an equal average over its finite endpoints as the measured gain.

Saved arrays: populations [67473,2,70], phase_averaged_populations [3,21,21,3,2,70]. Endpoints: light-field exit and 25 lifetimes (~2.475 us) after all drives turn off. The NPZ is 43.50 MB; total run files before this report/plot are 59.44 MB.

![Gain maps](rotational_cooling_old_setup_gain_maps.png)

## Zero transverse velocity: summed intensities

189 GPU trajectories: three heights, all 21 laser detunings (-20..20 MHz in 2 MHz steps), independent initial J=1/2/3 mixtures. Transverse velocity zero, forward velocity 184 m/s. The new intensity-summed envelope sqrt(sum_n Omega_n(t)^2) retains the original EOM, Gaussian geometry, microwave drives, timestep and endpoints. Reference: saved 17-phase coherent means. Runtime 162.33 s, excluding preparation.

| Height (mm), on resonance | Coherent phase mean gain | Summed intensity gain |
|---|---:|---:|
| 0 | 29.31976900 | 29.31979638 |
| 2.5 | 29.07334936 | 29.07340075 |
| 5 | 22.79291371 | 22.79298168 |

Maximum relative gain difference across all 63 height/detuning settings: 0.000665663%. Maximum difference in the thermal J=1..3 remnant: 0.000563725 percentage points. Maximum absolute difference in any thermal state population across both endpoints: 3.92122e-06 (fraction of initial J=0..3 ensemble). Maximum absolute difference for independent initial J populations: 4.32536e-06.

Conclusion: summed intensities agree extremely closely with the existing coherent phase averages for the tested zero-transverse-velocity slice of this narrow-pass geometry. This does not establish equality for arbitrary overlap widths, or supply an intensity-only model at nonzero transverse velocity, where opposite rays have different Doppler spectra. The saved 17-phase reference has not independently passed a phase-quadrature convergence study.

## Nonzero transverse velocity: direction-wise intensity sums

Same full old-paper RC system, apparatus parameters and timestep as the completed run. 216 trajectories: 184 m/s forward velocity, heights 0/2.5/5 mm, transverse velocities approximately -4.347/-1.630/+1.630/+4.347 m/s, common laser detunings -8/0/+8 MHz, independent initial J=1/2/3 mixtures, relative direction phases 0/pi. Runtime 3.206 minutes, excluding preparation.

The approximation sums intensities within each propagation direction and uses the square root for its Rabi envelope. Both directions retain their signed Doppler phase and common EOM modulation. The molecular Hamiltonian, decay, microwaves and polarization switching are unchanged. The two effective optical directions still add coherently; this is not a fully incoherent master equation.

Compared with the saved 17-phase coherent averages:

- Maximum relative thermal F=0 gain difference for the mean of the two tested direction phases: 1.89767e-06%.
- Maximum absolute difference in any thermal state population at either endpoint: 1.36119e-08.
- Maximum absolute difference for independent initial J populations: 2.21371e-08.
- Maximum remnant difference: 1.73492e-06 percentage points.
- Maximum relative gain spread between the two direction phases: 0.00390725%.
- Maximum relative gain difference using either individual tested phase rather than their mean: 0.0019537%.

The approximation agrees extremely closely on this representative nonzero-velocity grid. Keeping the two Doppler-shifted envelopes is essential. Same-direction overlaps are particularly small because same-direction pass centers are further apart than neighboring opposite-direction centers. These tests support using direction-wise intensity sums for this geometry; they do not establish this for wider passes, different geometries, all scan coordinates, or arbitrary optical phase ensembles. Two phases and the original 17 phases are not independent phase-convergence demonstrations.

Raw populations and reference means are in `direction_intensity_comparison.npz`; pointwise gain/remnant results are in `direction_intensity_comparison.json`.

## Reproduction and provenance

The reference scan used `rotational_cooling_old_setup.py --execute`, with the
apparatus and scan coordinates archived in
[rotational_cooling_old_setup_results.json](rotational_cooling_old_setup_results.json).
That file also records validation results, reference pointwise gains/remnants,
both comparisons, and SHA-256 hashes of the original numerical artifacts.
The original reference script hash comes from its saved `inputs.json`; current
script hashes identify the code present when this report was assembled.

From the repository root, with the CUDA-enabled interpreter:

```powershell
python examples/lindblad/rotational_cooling_old_setup.py --execute
python examples/lindblad/rotational_cooling_compare_intensities.py <completed-run-folder>
python examples/lindblad/rotational_cooling_compare_directions.py <completed-run-folder>
```

Original raw files are local at
`.cache/lindblad/rotational_cooling_old_setup/20261014-083845/`.
They are not included in Git. The JSON archive includes all 1,323 thermal
reference gain/remnant points and all tested comparison gain/remnant points;
it does not include state-resolved population arrays or density matrices.
