# OBE Method-Selection Benchmark Plan

Status: CPU benchmark execution is in progress. Completed records, accuracy checks and current coverage are in [the authorized CPU results](method_selection_results/cpu_authorized_20261020/REPORT.md). Full-duration and grid confirmations remain pending; GPU work is deferred while the GPU is busy.

CPU execution uses `run_method_selection.py`, `run_cpu_method_confirmations.py`, and the resumable `complete_cpu_method_selection.py` driver. The initial staged screen compares every solver with expanded sparse, then RHS modes and independent options primarily with DOPRI5. The supplemental `adaptive_cross` stage repeats both DOPRI5 and TSIT5 across every Rust RHS mode, each CPU kernel, and each independent preparation option with matched settings. Solver rankings must use those paired records; a DOPRI5-only RHS sweep cannot establish which adaptive solver is fastest. This is a staged design, not a Cartesian product of every option.

CPU batches compare 1, 4, and all physical cores (8 on this host), with one BLAS thread per worker. Most batches have 32 parameter/state rows; RC and the dense all-to-all N=32 multicore recovery use 8. The original dense N=32 32-row attempt reached its 1800-second fixture budget during repeated timings; its log is retained. The N=32 Python and fixed-RK2 control routes, and dense-reference RHS controls at 32 or more levels in the supplemental cross, have an isolated 120-second screening budget, configurable with `--control-budget-seconds`; runtime-limited controls are retained as censored/skipped observations. Native integration also has a five-million-step budget per call/segment. Full-duration checks retain accuracy-passing finalists rather than rerunning slow controls. Hardware, installed native-extension hashes, source snapshots, tolerances, preparation choices, output modes and timing ranges accompany the records.

## Goal

Build an evidence-based guide for choosing OBE solver methods and CUDA kernels from model structure and workload shape. Keep correctness, setup cost, solve cost, and memory cost visible separately. Recommendations apply only to measured fixtures and settings.

Primary artifacts:
- METHOD_SELECTION_MATRIX.json: fixtures, factors, method candidates, compatibility rules, screening stages.
- METHOD_SELECTION_RESULTS.schema.json: common record shape for future measurements.
- This guide: current evidence, unresolved comparisons, and future decision rules.

## Existing evidence and its scope

| Workload and evidence | Measured result | Supports | Limit |
|---|---:|---|---|
| CU1, 26 levels, 13-pass varying-height multipass beam, alternating Doppler, 0.5 MHz X/Z switching; CUDA fixed Tsit5, 1024 trajectories | coefficient plus H sharing: 74.66 s vs 127.56 s with both off (1.71x); a later factorization confirmation measured 77.11 s vs 130.92 s | Try automatic coefficient/H sharing for CU1-like varying-height scans | Same fixture and settings only; no dedicated two-propagator X/Z alternation method was measured |
| CU1 factorization confirmation, 2 ns, direct RHS, density reduction, 8 graph steps | 77.105 s shared-H vs 130.918 s control | Varying-height/power factorization can help a full transit | One paired full-transit measurement |
| RC, 70-state short pilots with switched microwaves and optical EOM; Rust CPU | structured Tsit5 was about 3.2–3.4x faster than expanded sparse in stated 1–10 us cases | Include structured mode for RC-like CPU screening | Short pilots do not establish actual-duration performance |
| Exact density-coordinate reduction | about 12% lower RC runtime; R(2) slightly slower | Check retained/full coordinate ratio per model | Model-dependent |
| Periodic CUDA cycle maps | Validated on fixed-generator RC/R(2) fixtures | Consider when one fixed periodic generator serves many initial states or durations | New maps are needed when detuning, power, or temporal spatial envelopes change; construction may dominate |
| Single-system X/Z polarization-admixture scan | 2.22x end-to-end vs rebuilding each polarization mix | Reuse one symbolic model for scans over polarization amplitudes | Parameter scan, not a speedup for temporal square-wave switching |
| Larger CUDA batches | CU1 sharing confirmation used 1024; some archived comparisons used 512 | Keep 512/1024 as reference points | CU1 runs at 2048+ have not been compared |

Sources: benchmarks/spb_cu1_gpu_results/integrated_sharing/REPORT.md, benchmarks/spb_cu1_gpu_results/factorization/REPORT.md, benchmarks/rc_propagation_results/README.md, benchmarks/cuda_algorithm_results/REPORT.md, and benchmarks/scan_speedup_results/single_system_polarization_scan.md.

## Fixture set

Use a compact controlled model and real repo systems so size and sparsity effects can be distinguished from system-specific physics.

| Fixture | Role | Features to record |
|---|---|---|
| Synthetic sparse chain and dense all-to-all OBE models | Controlled topology and size sweep | Use N = 8, 16, 32 levels; one undirected nearest-neighbor Hamiltonian chain (N-1 edges) or all-pairs Hamiltonian graph (N(N-1)/2 edges); add one decay channel from every excited level to level 0; set H[j,j]=j·2π·100 kHz, every graph-edge H[i,j]=H[j,i]=2π·10 kHz, each excited-to-ground decay rate to 1e5 s⁻¹, and integrate 0–50 μs from ρ=|ψ⟩⟨ψ| with ψ[j]=1/√N; record exact generated matrices and derived reachable/RHS counts |
| R(0) | Small physical-system baseline | `R0_F1_3o2_F2`, static Z polarization, constant drive, no EOM or switching, compact spectator manifolds; record actual level count and X/B split |
| CU1 | Known CUDA sharing control | 26-level compact basis, multipass heights/powers, alternating-pass Doppler, 0.5 MHz X/Z switching, no EOM |
| RC | Switching and EOM CPU/GPU fixture | State count, two microwave switches, optical EOM, static/Gaussian envelopes, initial-state count |
| R(2) static, no EOM | Physical static-generator and eigendecomposition benchmark | `R2_F1_7o2_F4`, constant X polarization and drive, no EOM, switching or temporal envelope; compare `dense_eig`, reusable dense propagation and ODE methods |
| R(2) EOM | Larger time-dependent GPU fixture | State count, EOM frequencies, coefficient graph size, density-reduction ratio |
| State-cleanup-1 | Application-facing confirmation | Earth field, multipass geometry, X/Z switching, power/detuning/forward/transverse velocity/offset scan, 12 independent initial-state responses |

For each real fixture, freeze one model/parameter snapshot and a finite representative case: R(0) (the static small-system case below), CU1 (13 passes, recorded alternating Doppler and varying pass heights/powers), RC (one two-microwave-switch plus optical-EOM case), static R(2) without EOM (the eigendecomposition case below), R(2) EOM (one documented EOM case), and state-cleanup-1 (one approved scan point, all 12 independent initial states). Do not form the full physical scan Cartesian product for this solver-selection study. The synthetic fixtures are exactly the six chain/all-to-all × N=8/16/32 cases defined above. Derive structural metrics from prepared models; store the generated synthetic matrices, raw counts, and ratios. The fixture builder and frozen real-fixture manifests remain prerequisites before execution.

Freeze the small R(0) fixture using the `R0_F1_3o2_F2` recipe in `benchmarks/benchmark_obe.py` as a starting point, with explicit settings: `qn_compact=True`, `retain_opposite_parity_levels=False`, `E=[0,0,0]` V/cm, `B=[0,0,1e-3]` G, normalized Z polarization, `Jmax_X=3`, and `Jmax_B=3`. Bind the Rabi rate to the package's current `constants.Γ`, detuning to zero, and the polarization amplitude to one; do not copy the legacy script's hard-coded decay-rate approximation or deprecated `method=` argument. Initialize equal populations in the four X J=0 states selected by quantum-number labels, with all other populations zero. Integrate 0–10 µs with 201 uniformly spaced production sample times; add the usual validation midpoints. Derive and freeze the actual level count, labels, matrices, constants and runtime parameters in its manifest. Include this fixture in CPU/Python/SciPy and compatible CUDA screens, the static dense-eigensolver screen, and preparation/kernel comparisons wherever an option affects execution. It provides a physical small-system comparison for setup overhead and factorization amortization.

Freeze the static R(2) fixture from `benchmarks/cross_system_fixtures.py`'s `r2_f4` builder: `R2_F1_7o2_F4`, `qn_compact=True`, both excited parities retained, `E=[0,0,-170]` V/cm, `B=[-0.01327,0.19433,-0.48889]` G, normalized X polarization, `Jmax_X=4`, and `Jmax_B=5`. Use constant Rabi rate `constants.Γ`, zero detuning, and unit polarization amplitude. No EOM, polarization switching, Gaussian or multipass time envelope is allowed in this fixture: its rotating-frame Lindblad generator must be time independent. Use the builder's X `J=2, F1=5/2, F=3, mF=0` initial state for the single-state case and its four separately initialized `mF=-1,0,1,2` states for the reuse case; freeze their labels and resolved indices. Screen over 0–1 µs and confirm accuracy-passing finalists over 0–`0.02/184` s, each with 201 uniform production sample times and the usual validation midpoints. Include endpoint populations as a separate production-output comparison on supported routes. Compare all compatible ODE methods against `dense_eig`, and separately measure reusable `prepare_dense_lindblad_propagator` factorization and repeated evaluation across these initial states and sample times. Do not treat factorization as reusable when detuning, Rabi rate or another generator parameter changes.

## Factors and comparisons

### Physical and workload factors
- Polarization: static single component; static mixed components; binary square-wave switching between distinct X/Z coupling matrices; multiple independent switches.
- EOM: off/on, with frequency and commensurability recorded.
- Drive envelope: constant; Gaussian; multipass with common heights; varying heights/powers; multiple independently scaled drives.
- Scan shape: one trajectory; initial-state batches; detuning-only; power-only; velocity; multi-axis scans.
- Output: endpoint populations/selected values; full density and sampled histories.
- Initial conditions: number of independent states and union of reachable density coordinates.

### Method families
All selectable methods below are implemented in the installed `centrex-tlf` library. Benchmark-harness prototypes are not method candidates.

- Native Rust ODE solvers: `dopri5`, `tsit5`, `fixed_dopri5`, `fixed_rk2`, and `fixed_rk4`. SciPy-backed solvers: `scipy_rk45`, `scipy_bdf`, and `scipy_radau` (Rust RHS, SciPy integration). Python solver: `python_rk45` (`backend="python"`). Do not group the latter two categories as Rust solver implementations.
- Rust execution modes: `reference`, `structured`, `structured_upper`, `expanded_sparse`, and all eight exact `experimental_structured_sparse_dense*` modes listed in the matrix. These are library modes; retain the experimental prefix in their names.
- Rust preparation options: independently toggle `prepared_hamiltonian_assembly` and `shared_coefficient_dag`; compare `use_split_input_rhs` on/off for native CPU single solves, batches, and grid scans wherever the selected RHS path uses it. CPU packed-kernel selection (`auto`, `original`, `avx2`, `avx2_fma`, `avx512`, `avx512_fma`) applies only to the packed D+S+U path and compatible host CPU; it does not tune other execution modes, split/matrix RHS, Python, or CUDA.
- CUDA ODE solvers: `fixed_tsit5` and `fixed_ck54`; compare direct/tiled RHS, density reduction, coefficient/Hamiltonian sharing, `precompute` on/off and byte budget, block sizes 64/128/256/512, tile sizes 0/16/32, batch sizes 128/256/512/1024/2048/4096, and graph steps 8/16 subject to compatibility and memory preflight. Tile size has no effect for direct RHS and must be recorded as not applicable there.
- Fixed-generator APIs: `dense_eig` and the public periodic Lindblad propagator (`prepare_periodic_lindblad_propagator`) with its supported CUDA fixed-step solver, only where their documented restrictions are met.
- Parameter and initial-condition scans: use the library's batch/scan APIs when applicable, reusing a prepared model where the API supports it.

Polarization switching and EOM are workload factors. Use the library's supported time-dependent model and switch handling; do not add benchmark-only exact-switch segmentation, paired frozen-operator cycle maps, CF4/Magnus, splitting, Krylov, or specialized-RHS prototypes to the method matrix unless they are later implemented in `centrex-tlf`.

### Dense-eigensolver screen
`dense_eig` is a finite-generator method and requires a decomposed, Rust-prepared model. On eligible static synthetic fixtures, the small R(0) fixture, and the static R(2) fixture without EOM, compare (1) one-shot CPU solves, (2) CPU calls reusing a `DenseLindbladSession`, and (3) CUDA evaluation with `gpu_batch_size` 8, 32, and 128. Compare the public `prepare_dense_lindblad_propagator` with reduction enabled/disabled using a fixed batch of initial states; record factorization/preparation separately from repeated evaluation. Test CPU worker reuse at 1 and 4 workers where available. Keep model, execution mode, parameter values, initial-state support, and output times fixed across each paired comparison. Record eigenbasis conditioning failures as unsupported cases, not timing wins. CUDA dense evaluation requires a CUDA-capable environment; omit it with a skip reason otherwise. Worker-session reuse and propagator-factorization reuse are separate comparisons: a `DenseLindbladSession` reuses workers, while a prepared dense propagator reuses the factorization of one fixed generator.

### Compatibility rules
- `dopri5`, `tsit5`, `fixed_dopri5`, `fixed_rk2`, and `fixed_rk4` are native Rust ODE solvers. `scipy_rk45`, `scipy_bdf`, and `scipy_radau` use SciPy integration; `python_rk45` requires `backend="python"`.
- SciPy and Python solver routes support full save-at output only. Reduced/final-only/population outputs are available on native CPU Rust ODE, CUDA ODE, and `dense_eig` routes where each backend API permits them; record route-specific restrictions.
- `solve_lindblad_batch`, `parameter_scan`, and `grid_scan` require a Rust prepared plan. Their native CPU ODE branch supports the five native Rust ODE solvers; batch/grid also dispatch to CUDA ODE and `dense_eig` routes. SciPy/Python integrators remain single-solve routes, not native batch methods.
- CUDA ODE requires a decomposed Rust-prepared model and `execution_mode="expanded_sparse"`; CUDA ODE solvers are `fixed_tsit5` and `fixed_ck54`, with explicit `dt` (ODE tolerances do not control their accuracy).
- Hamiltonian-sharing's component path requires direct RHS and eligible real finite trajectory factors. Density reduction selects the supported structured direct kernel; tiled RHS × density reduction is not a valid independent combination. `tile_size` is irrelevant with direct RHS.
- `use_split_input_rhs` is exposed through native CPU single, batch, and grid solve APIs; screen it only on RHS paths where it changes execution. CPU ISA kernels affect the packed D+S+U path only. Other execution modes, matrix/split RHS, Python, and CUDA do not use that kernel choice. `prepared_hamiltonian_assembly` and `shared_coefficient_dag` apply to decomposed Rust preparation and can be toggled independently.
- `dense_eig` requires a static time-independent generator, a Rust prepared problem and documented conditioning/reconstruction requirements.
- Periodic maps require a provably periodic generator with commensurate square-wave/EOM frequencies. Parameters and phase convention are fixed per map; a reduced map is tied to the supplied initial-state support. It does not accept `step_schedule` or `density_saveat`; use fixed `dt`, and rebuild for changed parameters or initial support.
- Record unsupported or ineffectual combinations as skipped/not applicable, not as measured candidates.

Record every skipped combination and its reason.

## Execution stages

1. Freeze references and environment. Pin source commits; record CPU/GPU, driver, CUDA/CuPy/Rust/Python versions; prepare trusted reference outputs for each fixture and observable.
2. Structural census. Build each fixture once and record dimensions, nonzero counts, compacted/reachable coordinates, helper graph size, switch boundaries, and setup memory.
3. Short screening. Use a finite staged design rather than the full Cartesian product: first compare every solver/backend and execution mode on the six synthetic cases, the small R(0) fixture, and at least one compatible time-dependent real fixture per backend where supported; then vary each independent preparation/kernel option one at a time against its baseline; finally measure documented interactions: CUDA direct/tiled × density reduction; coefficient sharing off/auto × Hamiltonian sharing off/auto (all four combinations) on sharing-eligible fixtures, repeated with density reduction off/on where compatible; Hamiltonian sharing auto/on as a separate performance-gate check; and CUDA precompute × precompute budget. Keep all compatible CUDA block/tile values in the second-stage sweep and run the dense-eigensolver screen above on static fixtures. Interleave candidates after warm-up; retain at least three paired repetitions.
4. Tuning. For finalists only, compare CUDA batch sizes, graph steps, and precompute budget with a memory preflight. Record allocation failures and memory headroom.
5. Full-length validation. Re-run finalists with matched physical duration, output observable, initial states, and accuracy target. For adaptive ODE methods, record tolerances and verify reference convergence; for fixed-step CPU/CUDA methods, refine `dt` until the accuracy gate passes. Compare populations, density entries when available, trace, positivity, and requested observables.
6. Decision guide. Recommend a method only when accuracy passes and repeated end-to-end timing supports it. State fixture limits and evidence count for every recommendation.

Separate model construction, compilation/warm-up, GPU solve, output transfer, and serialization; also report end-to-end time.

## Result and decision rules

Every observation should conform to METHOD_SELECTION_RESULTS.schema.json. Report medians and sample ranges, not only best runs. Include trajectories/s and parameter-state rows/s plus peak GPU and host memory.

#### Accuracy gate
Use the same physical model and requested observable for reference and candidate. For every measured production-output configuration, run a separate validation solve that returns full density at the requested output times, at each known discontinuity t_b using t_b−ε_b, t_b, and t_b+ε_b when in range, where ε_b = 1e-3 times the shorter adjacent discontinuity-free interval, and at each interval midpoint, and at the final endpoint. Compute trace and minimum-eigenvalue checks from these full-density snapshots; exclude this extra validation solve from production-output timings and record its time separately. Candidate pass criteria are: maximum absolute population error ≤ 1e-5; maximum absolute complex density-entry error ≤ 1e-5 when full density is returned; trace error ≤ 1e-8; minimum density-matrix eigenvalue ≥ -1e-8; and each selected scalar observable error ≤ 1e-5 × max(1, |reference|). These are suite-wide default thresholds and must be recorded per result. Record the exact validation sample times and keep validation-only full-density work out of production timing. Establish the reference by tightening adaptive Rust `dopri5` tolerances from (abstol=1e-10, reltol=1e-8) to (1e-12, 1e-10) and requiring the reference outputs to differ by no more than one tenth of the candidate threshold. For discontinuous drives, integrate the reference piecewise with solve boundaries exactly at every known switch/pulse discontinuity, pass the terminal density into the next interval, and sample immediately on both sides; this is reference construction, not a selectable solver method. Apply equivalent boundary-resolved intervals to CPU candidate runs when their stepper does not clip known discontinuities; include orchestration overhead in their solve/end-to-end timings. CUDA retains its library switch clipping. For fixed-step solvers, halve `dt` repeatedly until adjacent refinements meet that same one-tenth threshold, with switch times aligned to step/interval boundaries, then compare the candidate against the converged reference. If `dopri5` cannot serve a fixture, document a second independent converged reference before screening.

The final README table should answer:
- Which modes suit fixed vs time-dependent generators?
- Which workload features make density reduction or sharing worthwhile?
- How do reachable-coordinate fraction and RHS sparsity relate to measured gain?
- When does setup or periodic-map construction amortize?
- How do switching, EOM, varying envelopes, and multiple drives change results?
- Which batch and kernel settings have evidence on this hardware?
- Which methods failed accuracy, exhausted memory, or lost to baseline?

Keep recommendations specific to measured hardware and fixtures. Retain negative and inconclusive results.
