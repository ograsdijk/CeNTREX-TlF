# Old CeNTREX rotational-cooling GPU example

[rotational_cooling_old_setup.py](rotational_cooling_old_setup.py) connects the
library's OBE builders, prism pass ordering, Gaussian helpers and CUDA batch
solver to the apparatus in [the rotational-cooling paper](https://arxiv.org/abs/2501.05578).
It does not depend on the SPB testing repository or implement another ODE solver.

The GPU needs the CUDA/CuPy environment used for the existing library CUDA API.
Previewing the configuration requires no GPU:

```powershell
.venv/Scripts/python.exe examples/lindblad/rotational_cooling_old_setup.py
```

Run the previewed grid in a terminal to see the live progress bar:

```powershell
.venv/Scripts/python.exe examples/lindblad/rotational_cooling_old_setup.py --execute
```

The example defaults to one forward velocity, **184 m/s**, and three vertical
heights **0, 2.5 and 5 mm**. Transverse velocities span approximately -5.43 to
+5.43 m/s in 21 points (2 MHz Doppler steps). The independent common laser
detuning spans **-20 to +20 MHz in 2 MHz steps** (21 points). With three
independent uniform initial J mixtures and 17 correlated optical phase samples,
this is **67,473 trajectories**. Override heights with `--heights-mm`.

The heights are kept separate, without assumed ensemble weights. They sample
the center, half the vertical 1/e² radius, and that radius: UV intensities are
100%, 60.65% and 13.53% of the central values. Both microwave Gaussian profiles
also account for height and transverse motion, including the shift in the
closest approach to each ray. For the centered ideal geometry at zero B,
negative heights are related to positive heights by reflection together with
transverse-velocity reversal. Both transverse signs are retained; no symmetry
of individual labeled magnetic-sublevel populations at fixed velocity is assumed.

The example prepares once, batches up to 512 trajectories, and advances in
5-us GPU segments to show actual progress within each batch. It saves **only
state populations at light-field exit and after dark decay**, with individual
phase samples and their means. It evolves full density matrices internally and
checks coherences in the timestep validation, but does not save density arrays
or intermediate histories. Raw endpoint population arrays take about **75.6 MB**
uncompressed, plus 4.45 MB for phase means and metadata. Population-only saving
does not reduce the ODE cost. The previous multipass timing suggests roughly
26 hours; this is an estimate, not a timing of this updated setup.

The published individual UV **1/e² intensity diameters** are 2 mm along the
molecular beam and 10 mm vertically. Their intensity sigmas are 0.5 and 2.5 mm;
Rabi envelopes use sqrt(2) times these sigmas. The 13 passes follow the prism's
nonsequential order. Each pass receives its own attenuated power, position,
propagation direction and coherent Doppler phase. Laser detuning and transverse
velocity are separate coordinates.

The paper gives approximate first/last peak intensities of 1000/140 mW/cm².
Defaults are now derived directly from those endpoints and the published beam
sizes: first-pass Gaussian power **78.54 mW**, and uniform per-pass transmission
**(140/1000)^(1/12) = 0.848879** (**15.11% loss**). Uniform loss is an inference;
the paper does not give individual pass transmissions. Its separate approximate
eightfold-loss statement would imply 15.91% loss. The ~90 mW generated UV power
is upstream of delivery optics, not the first-pass power.

The pass-center lattice remains an explicit approximation from the old
`rc_mean_intensity.ipynb` model. It is not an experimentally specified ray trace:
outer centers span 39.92 mm and the integration spans 43.92 mm including tails
(238.7 us at 184 m/s); the paper quotes an approximate 210 us interaction.
Microwave intensity defaults to the paper's maximum 68 mW/cm² for each Gaussian
beam, with 25.4 mm intensity FWHM.

Some experimental inputs remain unspecified. **Zero B, quarter-period relative
MW switching phase, longitudinal UV polarization and constant coherent phases
during each trajectory are example assumptions, not established old apparatus
conditions.** Configure `--b-field BX BY BZ` (Gauss) and `--mw-relative-phase`
(radians). Coordinates are x along the first UV ray, z along molecular motion,
and y completing the right-handed frame. E is zero. Prism polarization changes,
EOM propagation delays and vertical molecular velocities are omitted.

`--phase-count` controls a uniform common phase-advance quadrature. This models
correlated pass phases, not independent lasers. The example saves individual
coherent responses and averages the **endpoint populations after evolution**.
Seventeen phases are a starting point, not a convergence claim; compare with 34
or more. The motion/noise distribution that would justify a uniform phase
average remains unknown. Optical-path-phase averaging is separate from the
fixed EOM/MW entry-phase convention.

FP64 fixed Tsit5 runs on the GPU. Before production, a full-trajectory step-halving
check tests representative points against the requested 1% entrywise relative
error above magnitude 1e-6 and absolute 1e-6 below. `--dt-ns` changes the fixed
step; adaptive tolerances do not control this GPU solver. Only use
`--skip-step-check` for settings already validated. Numerical switching boundaries
are clipped automatically by the library.

Results go under `.cache/lindblad/rotational_cooling_old_setup/<timestamp>/`:

- `inputs.json`: apparatus, scan points and explicitly stated assumptions.
- `step_check.json`: timestep verification, unless explicitly skipped.
- `forward_*.npz`: real endpoint populations, independent J mixtures, phase
  means, state labels and scan coordinates. Raw population shape is
  `[trajectory, endpoint, state]`; phase-mean shape is
  `[height, transverse_velocity, laser_detuning, initial_J, endpoint, state]`.
  No density matrices, Hamiltonians or collapse arrays are saved.
- `summary.json`: population gains and remnants using the library's 6.3 K weights
  normalized over J=0..3, with initial J=0 included unchanged.

The summary reports populations after 25 decay lifetimes. It does not simulate
the detection laser or scattered microwaves during transport to detection.
The old paper's primary detection-based benchmark is 20.1(4), whereas its
alternative methods give 22.1(4) and 22.9(6). A detector-response comparison and
ensemble weighting are needed before calling this a reproduction of those
measured gains.

## Completed results

See [the results report](rotational_cooling_old_setup_results.md) for the completed
67,473-trajectory scan and the zero/nonzero-velocity optical comparisons.
[The companion JSON](rotational_cooling_old_setup_results.json) preserves
parameters, pointwise gains/remnants, numerical validation and artifact hashes
outside the ignored cache.

## Comparing coherent phase means with summed intensities

`rotational_cooling_compare_intensities.py <completed-run-folder>` reuses the
saved apparatus and timestep, and compares every height and detuning at zero
transverse velocity. The alternative Rabi envelope is sqrt(sum of the squared
individual pass Rabi envelopes), with the same EOM and microwave drives. It
compares endpoint state populations against the saved coherent phase means and
writes `intensity_sum_comparison.npz` and `.json` alongside the completed run.
This is a direct intensity-sum approximation test at zero Doppler, not a
replacement for the direction-dependent spectra at nonzero transverse velocity.
The intensity-sum preparation explicitly rejects nonzero transverse velocities.

`rotational_cooling_compare_directions.py <completed-run-folder>` tests nonzero
transverse velocities on the same full RC molecular system. It forms one Rabi
envelope per propagation direction as sqrt(sum of the squared pass envelopes),
retains exp(-i s Doppler*t) for each direction and the common EOM modulation,
and compares relative phases 0 and pi against the existing 17-phase means.
The representative grid uses all three heights, velocities nearest +/-1.63 and
+/-4.35 m/s, detunings -8/0/+8 MHz, and all three initial J mixtures. This is
216 trajectories. The two directions still add as coherent fields: this check
removes same-direction pass interference and diagnoses residual inter-direction
phase sensitivity, rather than constructing a fully incoherent master equation.
Results are saved as `direction_intensity_comparison.npz` and `.json`.
