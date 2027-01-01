use super::rhs::reduced::solve as solve_with_workspace;
use crate::lindblad::ode_impl::{LindbladRhs, LindbladStopEvent};
use crate::lindblad::plan::PreparedLindbladPlan;
use crate::lindblad::rhs::{ExecutionMode, RhsOptions};
use crate::ode::batch::{AdaptiveWorkspace, OdeSolver};
use crate::ode::common::build_save_plan;
use crate::ode::output::{
    FullAndIntegralOutput, FullOutput, IntegralMethod, OdeOutputResult, OdeOutputValues,
    PopulationsOutput, SelectedExtraction, SelectedOutput, WeightedIntegralOutput,
    WeightedRateOutput,
};
use crate::ode::{OdeOptions, OdeRhs, OdeStats};
use num_complex::Complex64;
use rayon::prelude::*;
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

/// Rayon pools keyed by thread count. Building a pool spawns OS threads, which
/// is noticeable when many small scans are driven from a Python loop.
pub(crate) fn cached_thread_pool(n_threads: usize) -> Result<Arc<rayon::ThreadPool>, String> {
    static POOLS: OnceLock<Mutex<HashMap<usize, Arc<rayon::ThreadPool>>>> = OnceLock::new();
    let mut pools = POOLS
        .get_or_init(|| Mutex::new(HashMap::new()))
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if let Some(pool) = pools.get(&n_threads) {
        return Ok(Arc::clone(pool));
    }
    let pool = Arc::new(
        rayon::ThreadPoolBuilder::new()
            .num_threads(n_threads)
            .build()
            .map_err(|e| format!("failed to create thread pool: {e}"))?,
    );
    pools.insert(n_threads, Arc::clone(&pool));
    Ok(pool)
}

/// Integral weights index populations; anything else would silently integrate
/// a coherence or the integral itself.
pub(crate) fn validate_integral_weights(weights: &[(usize, f64)], n: usize) -> Result<(), String> {
    if let Some(&(index, _)) = weights.iter().find(|&&(index, _)| index >= n) {
        return Err(format!(
            "integral_weights index {index} out of range for {n} states"
        ));
    }
    Ok(())
}

pub(crate) fn validate_output_indices(indices: &[(usize, usize)], n: usize) -> Result<(), String> {
    if let Some(&(i, j)) = indices.iter().find(|&&(i, j)| i >= n || j >= n) {
        return Err(format!(
            "output_indices entry ({i}, {j}) out of range for {n} states"
        ));
    }
    Ok(())
}

fn packed_upper_real_index(n: usize, i: usize, j: usize) -> usize {
    let mut offset = 0usize;
    for row in 0..i {
        offset += n - row - 1;
    }
    n + 2 * (offset + (j - i - 1))
}

pub(crate) fn build_extractions(n: usize, indices: &[(usize, usize)]) -> Vec<SelectedExtraction> {
    indices
        .iter()
        .map(|&(i, j)| {
            if i == j {
                SelectedExtraction::Real(i)
            } else if i < j {
                let r = packed_upper_real_index(n, i, j);
                SelectedExtraction::ComplexPair {
                    real_idx: r,
                    imag_idx: r + 1,
                }
            } else {
                let r = packed_upper_real_index(n, j, i);
                SelectedExtraction::ComplexPairConj {
                    real_idx: r,
                    imag_idx: r + 1,
                }
            }
        })
        .collect()
}

enum ConcreteOutput {
    Populations(PopulationsOutput),
    Selected(SelectedOutput),
    Full(FullOutput),
    FullAndIntegral(FullAndIntegralOutput),
    WeightedIntegral(WeightedIntegralOutput),
    WeightedRate(WeightedRateOutput),
}

impl ConcreteOutput {
    fn real_values(&self) -> Result<&[f64], String> {
        match self {
            Self::Populations(o) => Ok(o.values()),
            Self::Full(o) => Ok(o.values()),
            Self::FullAndIntegral(o) => Ok(o.values()),
            Self::WeightedIntegral(o) => Ok(o.values()),
            Self::WeightedRate(o) => Ok(o.values()),
            Self::Selected(_) => Err("expected real batch output".into()),
        }
    }
    fn complex_values(&self) -> Result<&[Complex64], String> {
        match self {
            Self::Selected(o) => Ok(o.values()),
            _ => Err("expected complex batch output".into()),
        }
    }

    fn reset(&mut self) {
        match self {
            Self::Populations(o) => o.reset(),
            Self::Selected(o) => o.reset(),
            Self::Full(o) => o.reset(),
            Self::FullAndIntegral(o) => o.reset(),
            Self::WeightedIntegral(o) => o.reset(),
            Self::WeightedRate(o) => o.reset(),
        }
    }

    fn solve(
        &mut self,
        rhs: &mut LindbladRhs,
        y0: &[f64],
        t0: f64,
        t1: f64,
        options: &OdeOptions,
        solver: OdeSolver,
        workspace: &mut AdaptiveWorkspace,
    ) -> Result<OdeStats, String> {
        match self {
            Self::Populations(o) => {
                solve_with_workspace(rhs, y0, t0, t1, options, o, solver, workspace)
            }
            Self::Selected(o) => {
                solve_with_workspace(rhs, y0, t0, t1, options, o, solver, workspace)
            }
            Self::Full(o) => solve_with_workspace(rhs, y0, t0, t1, options, o, solver, workspace),
            Self::FullAndIntegral(o) => {
                solve_with_workspace(rhs, y0, t0, t1, options, o, solver, workspace)
            }
            Self::WeightedIntegral(o) => {
                solve_with_workspace(rhs, y0, t0, t1, options, o, solver, workspace)
            }
            Self::WeightedRate(o) => {
                solve_with_workspace(rhs, y0, t0, t1, options, o, solver, workspace)
            }
        }
    }

    fn finish(self) -> OdeOutputResult {
        match self {
            Self::Populations(o) => o.finish(),
            Self::Selected(o) => o.finish(),
            Self::Full(o) => o.finish(),
            Self::FullAndIntegral(o) => o.finish(),
            Self::WeightedIntegral(o) => o.finish(),
            Self::WeightedRate(o) => o.finish(),
        }
    }
}

#[derive(Clone)]
enum OutputSpec {
    Populations {
        indices: Vec<usize>,
    },
    Selected {
        extractions: Vec<SelectedExtraction>,
    },
    Full {
        dim: usize,
    },
    FullAndIntegral {
        dim: usize,
        weights: Vec<(usize, f64)>,
    },
    WeightedIntegral {
        weights: Vec<(usize, f64)>,
        store_trace: bool,
        method: IntegralMethod,
    },
    WeightedRate {
        weights: Vec<(usize, f64)>,
    },
}

impl OutputSpec {
    fn create(&self, capacity: usize) -> ConcreteOutput {
        match self {
            Self::Populations { indices } => {
                ConcreteOutput::Populations(PopulationsOutput::new(indices.clone(), capacity))
            }
            Self::Selected { extractions } => {
                ConcreteOutput::Selected(SelectedOutput::new(extractions.clone(), capacity))
            }
            Self::Full { dim } => ConcreteOutput::Full(FullOutput::new(*dim, capacity)),
            Self::FullAndIntegral { dim, weights } => ConcreteOutput::FullAndIntegral(
                FullAndIntegralOutput::new(*dim, weights.clone(), capacity),
            ),
            Self::WeightedIntegral {
                weights,
                store_trace,
                method,
            } => ConcreteOutput::WeightedIntegral(WeightedIntegralOutput::new_with_trace(
                weights.clone(),
                *store_trace,
                capacity,
                *method,
            )),
            Self::WeightedRate { weights } => {
                ConcreteOutput::WeightedRate(WeightedRateOutput::new(weights.clone(), capacity))
            }
        }
    }

    fn width(&self) -> usize {
        match self {
            Self::Populations { indices } => indices.len(),
            Self::Selected { extractions } => extractions.len(),
            Self::Full { dim } => *dim,
            Self::FullAndIntegral { dim, .. } => *dim + 1,
            Self::WeightedIntegral { .. } | Self::WeightedRate { .. } => 1,
        }
    }

    fn is_complex(&self) -> bool {
        matches!(self, Self::Selected { .. })
    }
}

pub struct BatchOdeResult {
    pub times: Vec<f64>,
    pub values: OdeOutputValues,
    pub width: usize,
    pub time_count: usize,
    pub stats: OdeStats,
    pub event_triggered: Vec<bool>,
    pub event_times: Vec<f64>,
}

#[allow(clippy::too_many_arguments)]
pub fn solve_batch_ode(
    plan: &PreparedLindbladPlan,
    solver: OdeSolver,
    y0_batch: &[f64],
    trajectory_count: usize,
    t0: f64,
    t1: f64,
    options: &OdeOptions,
    execution_mode: ExecutionMode,
    rhs_options: RhsOptions,
    output_mode: &str,
    output_when: &str,
    output_indices: Option<&[(usize, usize)]>,
    integral_weights: Option<&[(usize, f64)]>,
    integral_method: IntegralMethod,
    parameter_slot_indices: &[usize],
    parameter_batch: Option<&[Complex64]>,
    stop_event: Option<LindbladStopEvent>,
    simd_lanes: usize,
    parallel: bool,
    threads: Option<usize>,
) -> Result<BatchOdeResult, String> {
    let dim = plan.layout.packed_len();
    let n = plan.layout.n;
    let parameter_width = parameter_slot_indices.len();

    if output_mode == "full_and_integral"
        && matches!(
            solver,
            OdeSolver::FixedDopri5 | OdeSolver::FixedRk2 | OdeSolver::FixedRk4
        )
    {
        return Err("output='full_and_integral' currently supports only adaptive solvers".into());
    }

    let shared = y0_batch.len() == dim;
    if !shared && y0_batch.len() != trajectory_count * dim {
        return Err(format!(
            "y0_batch length {} != trajectory_count {} * dim {}",
            y0_batch.len(),
            trajectory_count,
            dim,
        ));
    }

    let capacity = options.saveat.as_ref().map_or(1, |s| s.len() + 1);
    let output_spec = match output_mode {
        "populations" => OutputSpec::Populations {
            indices: (0..n).collect(),
        },
        "selected" => {
            let idx = output_indices
                .ok_or_else(|| "output='selected' requires output_indices".to_string())?;
            validate_output_indices(idx, n)?;
            OutputSpec::Selected {
                extractions: build_extractions(n, idx),
            }
        }
        "full" => OutputSpec::Full { dim },
        "full_and_integral" => {
            if integral_method != IntegralMethod::Solver {
                return Err("output='full_and_integral' requires integral_method='solver'".into());
            }
            let weights = integral_weights.ok_or_else(|| {
                "output='full_and_integral' requires integral_weights".to_string()
            })?;
            validate_integral_weights(weights, n)?;
            OutputSpec::FullAndIntegral {
                dim,
                weights: weights.to_vec(),
            }
        }
        "weighted_integral" | "photon_integral" | "excited_population" => {
            let weights = integral_weights
                .ok_or_else(|| format!("output='{output_mode}' requires integral_weights"))?;
            validate_integral_weights(weights, n)?;
            OutputSpec::WeightedIntegral {
                weights: weights.to_vec(),
                store_trace: output_when == "saveat",
                method: integral_method,
            }
        }
        "weighted_rate" | "photon_rate" | "excited_population_rate" => {
            let weights = integral_weights
                .ok_or_else(|| format!("output='{output_mode}' requires integral_weights"))?;
            validate_integral_weights(weights, n)?;
            OutputSpec::WeightedRate {
                weights: weights.to_vec(),
            }
        }
        other => return Err(format!("unknown output mode: {other:?}")),
    };

    if simd_lanes != 1 {
        // Zero selects four lanes when grouping is expected to pay off.
        let auto = simd_lanes == 0;
        let supported = matches!(
            solver,
            OdeSolver::Dopri5 | OdeSolver::Tsit5 | OdeSolver::Dop853
        ) && execution_mode
            == ExecutionMode::ExperimentalStructuredSparseDenseDiagSoaSingleUnpack
            && stop_event.is_none()
            && integral_method != IntegralMethod::Sampled
            && options.saveat.is_some();
        if !supported && !auto {
            return Err("simd_lanes requires a shared structured CPU plan, dopri5, tsit5 or dop853, fixed output times, and no events".into());
        }
        let mut batch = lanes::Batch {
            slots: parameter_slot_indices,
            parameters: parameter_batch,
            reduce: rhs_options.density_reduction == super::rhs::DensityReduction::On,
            plan,
            solver,
            y0_batch,
            trajectory_count,
            t0,
            t1,
            options,
            output: &output_spec,
            parallel,
            threads,
        };
        if !auto {
            return match simd_lanes {
                2 => batch.solve::<2>(),
                4 => batch.solve::<4>(),
                8 => batch.solve::<8>(),
                _ => Err("simd_lanes must be 0, 1, 2, 4 or 8".into()),
            };
        }
        if supported && batch.worth_grouping(rhs_options.density_reduction) {
            batch.reduce = true;
            return batch.solve::<4>();
        }
    }
    // Reuse per-thread workers (RHS + workspace + output buffers) across
    // trajectories, mirroring solve_grid_ode_direct's GridWorker pattern,
    // instead of constructing a fresh LindbladRhs/workspace per trajectory.
    let use_overrides = !parameter_slot_indices.is_empty() && parameter_batch.is_some();
    let make_worker = || {
        GridWorker::new_with_event(
            plan,
            execution_mode,
            rhs_options,
            &output_spec,
            capacity,
            parameter_width,
            stop_event.clone(),
        )
    };
    let run = |worker: &mut GridWorker, trajectory: usize| -> Result<OdeStats, String> {
        let y0_start = if shared { 0 } else { trajectory * dim };
        let y0 = &y0_batch[y0_start..y0_start + dim];
        let param_values = if use_overrides {
            let batch = parameter_batch.unwrap();
            let start = trajectory * parameter_width;
            Some(&batch[start..start + parameter_width])
        } else {
            None
        };
        worker.solve_batch(
            y0,
            t0,
            t1,
            options,
            solver,
            parameter_slot_indices,
            param_values,
        )
    };

    // A known save grid lets workers reuse their output and write disjoint rows.
    if stop_event.is_none()
        && t1 > t0
        && output_spec.width() > 0
        && integral_method != IntegralMethod::Sampled
        && options.saveat.is_some()
    {
        if let Some(times) = fixed_output_times(output_when, t0, t1, options)? {
            let width = output_spec.width();
            let time_count = times.len();
            let stride = width.checked_mul(time_count).ok_or("batch row too large")?;
            let len = stride
                .checked_mul(trajectory_count)
                .ok_or("batch output too large")?;
            if stride > 0 {
                let (values, stats) = if output_spec.is_complex() {
                    let mut data = vec![Complex64::ZERO; len];
                    let stats = fill_batch_rows(
                        &mut data,
                        stride,
                        parallel,
                        threads,
                        make_worker,
                        run,
                        ConcreteOutput::complex_values,
                    )?;
                    (OdeOutputValues::Complex(data), stats)
                } else {
                    let mut data = vec![0.0; len];
                    let stats = fill_batch_rows(
                        &mut data,
                        stride,
                        parallel,
                        threads,
                        make_worker,
                        run,
                        ConcreteOutput::real_values,
                    )?;
                    (OdeOutputValues::Real(data), stats)
                };
                return Ok(BatchOdeResult {
                    times,
                    values,
                    width,
                    time_count,
                    stats,
                    event_triggered: vec![false; trajectory_count],
                    event_times: vec![t1; trajectory_count],
                });
            }
        }
    }
    let solve_with_worker = |worker: &mut GridWorker<'_>, trajectory| {
        run(worker, trajectory).map(|stats| (worker.take_result(), stats))
    };

    let results: Vec<Result<(OdeOutputResult, OdeStats), String>> =
        if !parallel || threads == Some(1) {
            let mut worker = make_worker();
            (0..trajectory_count)
                .map(|trajectory| solve_with_worker(&mut worker, trajectory))
                .collect()
        } else if let Some(n_threads) = threads {
            let pool = cached_thread_pool(n_threads)?;
            pool.install(|| {
                (0..trajectory_count)
                    .into_par_iter()
                    .map_init(&make_worker, |worker, trajectory| {
                        solve_with_worker(worker, trajectory)
                    })
                    .collect()
            })
        } else {
            (0..trajectory_count)
                .into_par_iter()
                .map_init(&make_worker, |worker, trajectory| {
                    solve_with_worker(worker, trajectory)
                })
                .collect()
        };

    collect_batch_results(
        results,
        trajectory_count,
        output_spec.is_complex(),
        stop_event.is_some(),
        t1,
    )
}

mod lanes;

fn collect_batch_results(
    results: Vec<Result<(OdeOutputResult, OdeStats), String>>,
    trajectory_count: usize,
    is_complex: bool,
    has_event: bool,
    t1: f64,
) -> Result<BatchOdeResult, String> {
    let mut ref_times: Option<Vec<f64>> = None;
    let mut all_f64 = Vec::new();
    let mut all_c64 = Vec::new();
    let mut width = 0usize;
    let mut time_count = 0usize;
    let mut total_stats = OdeStats::default();
    let mut event_triggered = Vec::with_capacity(trajectory_count);
    let mut event_times = Vec::with_capacity(trajectory_count);

    for (idx, result) in results.into_iter().enumerate() {
        let (r, stats) = result.map_err(|e| format!("trajectory {idx}: {e}"))?;
        total_stats.accepted_steps += stats.accepted_steps;
        total_stats.rejected_steps += stats.rejected_steps;
        total_stats.rhs_calls += stats.rhs_calls;
        total_stats.reduced_trajectories += stats.reduced_trajectories;
        total_stats.simd_groups += stats.simd_groups;
        if stats.event_triggered {
            total_stats.event_triggered = true;
        }
        event_triggered.push(stats.event_triggered);
        event_times.push(if stats.event_triggered {
            stats.event_time
        } else {
            *r.times.last().unwrap_or(&t1)
        });
        if idx > 0 && (r.width != width || (!has_event && r.times.len() != time_count)) {
            return Err(format!(
                "trajectory {idx}: produced {} times x {} values, expected {} x {}",
                r.times.len(),
                r.width,
                time_count,
                width
            ));
        }
        width = r.width;
        time_count = r.times.len();
        if ref_times.is_none() && !has_event {
            ref_times = Some(r.times);
        }
        match r.values {
            OdeOutputValues::Full(v) => all_f64.extend_from_slice(&v),
            OdeOutputValues::Real(v) => all_f64.extend_from_slice(&v),
            OdeOutputValues::Complex(v) => all_c64.extend_from_slice(&v),
        }
    }

    Ok(BatchOdeResult {
        times: if has_event {
            event_times.clone()
        } else {
            ref_times.unwrap_or_default()
        },
        values: if is_complex {
            OdeOutputValues::Complex(all_c64)
        } else {
            OdeOutputValues::Real(all_f64)
        },
        width,
        time_count,
        stats: total_stats,
        event_triggered,
        event_times,
    })
}

pub fn grid_trajectory_count(axis_lengths: &[usize]) -> Result<usize, String> {
    if axis_lengths.is_empty() {
        return Err("parameter grid must contain at least one axis".to_string());
    }
    let mut count = 1usize;
    for &length in axis_lengths {
        if length == 0 {
            return Err("parameter grid axes must be non-empty".to_string());
        }
        count = count
            .checked_mul(length)
            .ok_or_else(|| "parameter grid trajectory count overflowed".to_string())?;
    }
    Ok(count)
}

pub fn grid_strides(axis_lengths: &[usize]) -> Vec<usize> {
    let mut strides = vec![1usize; axis_lengths.len()];
    let mut running = 1usize;
    for idx in (0..axis_lengths.len()).rev() {
        strides[idx] = running;
        running *= axis_lengths[idx];
    }
    strides
}

pub fn fill_grid_parameter_values(
    trajectory: usize,
    axes: &[Complex64],
    axis_offsets: &[usize],
    axis_lengths: &[usize],
    strides: &[usize],
    out: &mut [Complex64],
) {
    for axis in 0..axis_lengths.len() {
        let axis_index = (trajectory / strides[axis]) % axis_lengths[axis];
        out[axis] = axes[axis_offsets[axis] + axis_index];
    }
}

/// Each job reuses a worker and copies only the completed row into its final location.
fn fill_batch_rows<'a, T: Send + Copy>(
    values: &mut [T],
    stride: usize,
    parallel: bool,
    threads: Option<usize>,
    make_worker: impl Fn() -> GridWorker<'a> + Send + Sync,
    run: impl Fn(&mut GridWorker<'a>, usize) -> Result<OdeStats, String> + Send + Sync,
    extract: fn(&ConcreteOutput) -> Result<&[T], String>,
) -> Result<OdeStats, String> {
    let fill = |worker: &mut GridWorker<'a>, (i, row): (usize, &mut [T])| {
        let stats = run(worker, i).map_err(|e| format!("trajectory {i}: {e}"))?;
        let src = extract(&worker.output)?;
        if src.len() != stride {
            return Err(format!(
                "trajectory {i}: expected {stride} values, got {}",
                src.len()
            ));
        }
        row.copy_from_slice(src);
        Ok(stats)
    };
    let stats = if !parallel || threads == Some(1) {
        let mut worker = make_worker();
        values
            .chunks_mut(stride)
            .enumerate()
            .map(|entry| fill(&mut worker, entry))
            .collect::<Result<Vec<_>, String>>()?
    } else {
        let mut compute = || {
            values
                .par_chunks_mut(stride)
                .enumerate()
                .map_init(&make_worker, fill)
                .collect::<Result<Vec<_>, String>>()
        };
        if let Some(n) = threads {
            cached_thread_pool(n)?.install(compute)?
        } else {
            compute()?
        }
    };
    Ok(aggregate_stats(stats))
}

fn aggregate_stats(stats: impl IntoIterator<Item = OdeStats>) -> OdeStats {
    let mut total = OdeStats::default();
    for stats in stats {
        total.accepted_steps += stats.accepted_steps;
        total.rejected_steps += stats.rejected_steps;
        total.rhs_calls += stats.rhs_calls;
        total.reduced_trajectories += stats.reduced_trajectories;
        if stats.event_triggered {
            total.event_triggered = true;
        }
    }
    total
}

fn fixed_output_times(
    output_when: &str,
    t0: f64,
    t1: f64,
    options: &OdeOptions,
) -> Result<Option<Vec<f64>>, String> {
    if output_when == "final" {
        return Ok(Some(vec![t1]));
    }
    let Some(_) = &options.saveat else {
        return Ok(None);
    };
    Ok(Some(
        build_save_plan(options.saveat.as_deref(), t0, t1, options.save_start)?
            .map_or_else(Vec::new, |plan| plan.times),
    ))
}

fn copy_real_output(
    trajectory: usize,
    expected_len: usize,
    result: OdeOutputResult,
    out: &mut [f64],
) -> Result<(), String> {
    match result.values {
        OdeOutputValues::Real(values) | OdeOutputValues::Full(values) => {
            if values.len() != expected_len {
                return Err(format!(
                    "trajectory {trajectory}: expected {} real output values, got {}",
                    expected_len,
                    values.len()
                ));
            }
            out.copy_from_slice(&values);
            Ok(())
        }
        OdeOutputValues::Complex(_) => Err(format!(
            "trajectory {trajectory}: expected real output values, got complex values"
        )),
    }
}

fn copy_complex_output(
    trajectory: usize,
    expected_len: usize,
    result: OdeOutputResult,
    out: &mut [Complex64],
) -> Result<(), String> {
    match result.values {
        OdeOutputValues::Complex(values) => {
            if values.len() != expected_len {
                return Err(format!(
                    "trajectory {trajectory}: expected {} complex output values, got {}",
                    expected_len,
                    values.len()
                ));
            }
            out.copy_from_slice(&values);
            Ok(())
        }
        OdeOutputValues::Real(_) | OdeOutputValues::Full(_) => Err(format!(
            "trajectory {trajectory}: expected complex output values, got real values"
        )),
    }
}

struct GridWorker<'a> {
    workspace: AdaptiveWorkspace,
    rhs: LindbladRhs<'a>,
    output: ConcreteOutput,
    output_spec: &'a OutputSpec,
    capacity: usize,
    param_values: Vec<Complex64>,
}

impl<'a> GridWorker<'a> {
    fn new(
        plan: &'a PreparedLindbladPlan,
        execution_mode: ExecutionMode,
        rhs_options: RhsOptions,
        output_spec: &'a OutputSpec,
        capacity: usize,
        parameter_width: usize,
    ) -> Self {
        Self::new_with_event(
            plan,
            execution_mode,
            rhs_options,
            output_spec,
            capacity,
            parameter_width,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn new_with_event(
        plan: &'a PreparedLindbladPlan,
        execution_mode: ExecutionMode,
        rhs_options: RhsOptions,
        output_spec: &'a OutputSpec,
        capacity: usize,
        parameter_width: usize,
        stop_event: Option<LindbladStopEvent>,
    ) -> Self {
        Self {
            rhs: LindbladRhs::new_with_rhs_options(plan, execution_mode, rhs_options)
                .with_stop_event(stop_event),
            workspace: AdaptiveWorkspace::default(),
            output: output_spec.create(capacity),
            output_spec,
            capacity,
            param_values: vec![Complex64::ZERO; parameter_width],
        }
    }

    /// Move the finished trajectory out, leaving fresh buffers behind, instead
    /// of cloning every saved value.
    fn take_result(&mut self) -> OdeOutputResult {
        std::mem::replace(&mut self.output, self.output_spec.create(self.capacity)).finish()
    }

    /// Solve one batch trajectory, reusing this worker's RHS workspace and
    /// output buffers. `parameter_values` (when present) fully overwrites the
    /// scalar overrides left by the previous trajectory.
    #[allow(clippy::too_many_arguments)]
    fn solve_batch(
        &mut self,
        y0: &[f64],
        t0: f64,
        t1: f64,
        options: &OdeOptions,
        solver: OdeSolver,
        parameter_slot_indices: &[usize],
        parameter_values: Option<&[Complex64]>,
    ) -> Result<OdeStats, String> {
        if let Some(values) = parameter_values {
            self.rhs
                .set_scalar_parameter_overrides(parameter_slot_indices, values)?;
        }
        self.output.reset();
        let stats = self.output.solve(
            &mut self.rhs,
            y0,
            t0,
            t1,
            options,
            solver,
            &mut self.workspace,
        )?;
        Ok(stats)
    }

    #[allow(clippy::too_many_arguments)]
    fn solve(
        &mut self,
        trajectory: usize,
        y0: &[f64],
        t0: f64,
        t1: f64,
        options: &OdeOptions,
        solver: OdeSolver,
        parameter_slot_indices: &[usize],
        axes: &[Complex64],
        axis_offsets: &[usize],
        axis_lengths: &[usize],
        strides: &[usize],
    ) -> Result<(OdeOutputResult, OdeStats), String> {
        fill_grid_parameter_values(
            trajectory,
            axes,
            axis_offsets,
            axis_lengths,
            strides,
            &mut self.param_values,
        );
        self.rhs
            .set_scalar_parameter_overrides(parameter_slot_indices, &self.param_values)?;
        self.output.reset();
        let stats = self.output.solve(
            &mut self.rhs,
            y0,
            t0,
            t1,
            options,
            solver,
            &mut self.workspace,
        )?;
        Ok((self.take_result(), stats))
    }
}

#[allow(clippy::too_many_arguments)]
fn solve_grid_ode_direct(
    plan: &PreparedLindbladPlan,
    solver: OdeSolver,
    y0: &[f64],
    t0: f64,
    t1: f64,
    options: &OdeOptions,
    execution_mode: ExecutionMode,
    rhs_options: RhsOptions,
    output_spec: &OutputSpec,
    output_when: &str,
    parameter_slot_indices: &[usize],
    axes: &[Complex64],
    axis_offsets: &[usize],
    axis_lengths: &[usize],
    parallel: bool,
    threads: Option<usize>,
) -> Result<Option<BatchOdeResult>, String> {
    // Without an event every trajectory saves at the same fixed times, so the
    // results are written straight into one preallocated array. Each
    // trajectory's length is still checked as it is copied in.
    let Some(times) = fixed_output_times(output_when, t0, t1, options)? else {
        return Ok(None);
    };
    let trajectory_count = grid_trajectory_count(axis_lengths)?;
    let strides = grid_strides(axis_lengths);
    let width = output_spec.width();
    let time_count = times.len();
    let value_count = width
        .checked_mul(time_count)
        .and_then(|count| count.checked_mul(trajectory_count))
        .ok_or_else(|| "grid output value count overflowed".to_string())?;
    let capacity = options.saveat.as_ref().map_or(1, |s| s.len() + 1);
    let expected_per_trajectory = width * time_count;

    let solve_real_serial = |values: &mut [f64]| -> Result<Vec<OdeStats>, String> {
        let mut worker = GridWorker::new(
            plan,
            execution_mode,
            rhs_options,
            output_spec,
            capacity,
            parameter_slot_indices.len(),
        );
        let mut stats = Vec::with_capacity(trajectory_count);
        for (trajectory, chunk) in values
            .chunks_mut(expected_per_trajectory)
            .enumerate()
            .take(trajectory_count)
        {
            let (result, trajectory_stats) = worker.solve(
                trajectory,
                y0,
                t0,
                t1,
                options,
                solver,
                parameter_slot_indices,
                axes,
                axis_offsets,
                axis_lengths,
                &strides,
            )?;
            copy_real_output(trajectory, expected_per_trajectory, result, chunk)?;
            stats.push(trajectory_stats);
        }
        Ok(stats)
    };

    let solve_complex_serial = |values: &mut [Complex64]| -> Result<Vec<OdeStats>, String> {
        let mut worker = GridWorker::new(
            plan,
            execution_mode,
            rhs_options,
            output_spec,
            capacity,
            parameter_slot_indices.len(),
        );
        let mut stats = Vec::with_capacity(trajectory_count);
        for (trajectory, chunk) in values
            .chunks_mut(expected_per_trajectory)
            .enumerate()
            .take(trajectory_count)
        {
            let (result, trajectory_stats) = worker.solve(
                trajectory,
                y0,
                t0,
                t1,
                options,
                solver,
                parameter_slot_indices,
                axes,
                axis_offsets,
                axis_lengths,
                &strides,
            )?;
            copy_complex_output(trajectory, expected_per_trajectory, result, chunk)?;
            stats.push(trajectory_stats);
        }
        Ok(stats)
    };

    if output_spec.is_complex() {
        let mut values = vec![Complex64::ZERO; value_count];
        let stats = if !parallel || threads == Some(1) {
            solve_complex_serial(&mut values)?
        } else if let Some(n_threads) = threads {
            let pool = cached_thread_pool(n_threads)?;
            pool.install(|| {
                values
                    .par_chunks_mut(expected_per_trajectory)
                    .enumerate()
                    .map_init(
                        || {
                            GridWorker::new(
                                plan,
                                execution_mode,
                                rhs_options,
                                output_spec,
                                capacity,
                                parameter_slot_indices.len(),
                            )
                        },
                        |worker, (trajectory, chunk)| {
                            let (result, stats) = worker.solve(
                                trajectory,
                                y0,
                                t0,
                                t1,
                                options,
                                solver,
                                parameter_slot_indices,
                                axes,
                                axis_offsets,
                                axis_lengths,
                                &strides,
                            )?;
                            copy_complex_output(
                                trajectory,
                                expected_per_trajectory,
                                result,
                                chunk,
                            )?;
                            Ok(stats)
                        },
                    )
                    .collect::<Result<Vec<_>, String>>()
            })?
        } else {
            values
                .par_chunks_mut(expected_per_trajectory)
                .enumerate()
                .map_init(
                    || {
                        GridWorker::new(
                            plan,
                            execution_mode,
                            rhs_options,
                            output_spec,
                            capacity,
                            parameter_slot_indices.len(),
                        )
                    },
                    |worker, (trajectory, chunk)| {
                        let (result, stats) = worker.solve(
                            trajectory,
                            y0,
                            t0,
                            t1,
                            options,
                            solver,
                            parameter_slot_indices,
                            axes,
                            axis_offsets,
                            axis_lengths,
                            &strides,
                        )?;
                        copy_complex_output(trajectory, expected_per_trajectory, result, chunk)?;
                        Ok(stats)
                    },
                )
                .collect::<Result<Vec<_>, String>>()?
        };
        return Ok(Some(BatchOdeResult {
            times,
            values: OdeOutputValues::Complex(values),
            width,
            time_count,
            stats: aggregate_stats(stats),
            event_triggered: vec![false; trajectory_count],
            event_times: vec![t1; trajectory_count],
        }));
    }

    let mut values = vec![0.0; value_count];
    let stats = if !parallel || threads == Some(1) {
        solve_real_serial(&mut values)?
    } else if let Some(n_threads) = threads {
        let pool = cached_thread_pool(n_threads)?;
        pool.install(|| {
            values
                .par_chunks_mut(expected_per_trajectory)
                .enumerate()
                .map_init(
                    || {
                        GridWorker::new(
                            plan,
                            execution_mode,
                            rhs_options,
                            output_spec,
                            capacity,
                            parameter_slot_indices.len(),
                        )
                    },
                    |worker, (trajectory, chunk)| {
                        let (result, stats) = worker.solve(
                            trajectory,
                            y0,
                            t0,
                            t1,
                            options,
                            solver,
                            parameter_slot_indices,
                            axes,
                            axis_offsets,
                            axis_lengths,
                            &strides,
                        )?;
                        copy_real_output(trajectory, expected_per_trajectory, result, chunk)?;
                        Ok(stats)
                    },
                )
                .collect::<Result<Vec<_>, String>>()
        })?
    } else {
        values
            .par_chunks_mut(expected_per_trajectory)
            .enumerate()
            .map_init(
                || {
                    GridWorker::new(
                        plan,
                        execution_mode,
                        rhs_options,
                        output_spec,
                        capacity,
                        parameter_slot_indices.len(),
                    )
                },
                |worker, (trajectory, chunk)| {
                    let (result, stats) = worker.solve(
                        trajectory,
                        y0,
                        t0,
                        t1,
                        options,
                        solver,
                        parameter_slot_indices,
                        axes,
                        axis_offsets,
                        axis_lengths,
                        &strides,
                    )?;
                    copy_real_output(trajectory, expected_per_trajectory, result, chunk)?;
                    Ok(stats)
                },
            )
            .collect::<Result<Vec<_>, String>>()?
    };

    Ok(Some(BatchOdeResult {
        times,
        values: OdeOutputValues::Real(values),
        width,
        time_count,
        stats: aggregate_stats(stats),
        event_triggered: vec![false; trajectory_count],
        event_times: vec![t1; trajectory_count],
    }))
}

#[allow(clippy::too_many_arguments)]
pub fn solve_grid_ode(
    plan: &PreparedLindbladPlan,
    solver: OdeSolver,
    y0: &[f64],
    t0: f64,
    t1: f64,
    options: &OdeOptions,
    execution_mode: ExecutionMode,
    rhs_options: RhsOptions,
    output_mode: &str,
    output_when: &str,
    output_indices: Option<&[(usize, usize)]>,
    integral_weights: Option<&[(usize, f64)]>,
    integral_method: IntegralMethod,
    parameter_slot_indices: &[usize],
    axes: &[Complex64],
    axis_offsets: &[usize],
    axis_lengths: &[usize],
    stop_event: Option<LindbladStopEvent>,
    parallel: bool,
    threads: Option<usize>,
) -> Result<BatchOdeResult, String> {
    let trajectory_count = grid_trajectory_count(axis_lengths)?;
    let strides = grid_strides(axis_lengths);
    let dim = plan.layout.packed_len();
    let n = plan.layout.n;
    let capacity = options.saveat.as_ref().map_or(1, |s| s.len() + 1);

    if output_mode == "full_and_integral"
        && matches!(
            solver,
            OdeSolver::FixedDopri5 | OdeSolver::FixedRk2 | OdeSolver::FixedRk4
        )
    {
        return Err("output='full_and_integral' currently supports only adaptive solvers".into());
    }

    let output_spec = match output_mode {
        "populations" => OutputSpec::Populations {
            indices: (0..n).collect(),
        },
        "selected" => {
            let idx = output_indices
                .ok_or_else(|| "output='selected' requires output_indices".to_string())?;
            validate_output_indices(idx, n)?;
            OutputSpec::Selected {
                extractions: build_extractions(n, idx),
            }
        }
        "full" => OutputSpec::Full { dim },
        "full_and_integral" => {
            if integral_method != IntegralMethod::Solver {
                return Err("output='full_and_integral' requires integral_method='solver'".into());
            }
            let weights = integral_weights.ok_or_else(|| {
                "output='full_and_integral' requires integral_weights".to_string()
            })?;
            validate_integral_weights(weights, n)?;
            OutputSpec::FullAndIntegral {
                dim,
                weights: weights.to_vec(),
            }
        }
        "weighted_integral" | "photon_integral" | "excited_population" => {
            let weights = integral_weights
                .ok_or_else(|| format!("output='{output_mode}' requires integral_weights"))?;
            validate_integral_weights(weights, n)?;
            OutputSpec::WeightedIntegral {
                weights: weights.to_vec(),
                store_trace: output_when == "saveat",
                method: integral_method,
            }
        }
        "weighted_rate" | "photon_rate" | "excited_population_rate" => {
            let weights = integral_weights
                .ok_or_else(|| format!("output='{output_mode}' requires integral_weights"))?;
            validate_integral_weights(weights, n)?;
            OutputSpec::WeightedRate {
                weights: weights.to_vec(),
            }
        }
        other => return Err(format!("unknown output mode: {other:?}")),
    };

    if stop_event.is_none() {
        if let Some(result) = solve_grid_ode_direct(
            plan,
            solver,
            y0,
            t0,
            t1,
            options,
            execution_mode,
            rhs_options,
            &output_spec,
            output_when,
            parameter_slot_indices,
            axes,
            axis_offsets,
            axis_lengths,
            parallel,
            threads,
        )? {
            return Ok(result);
        }
    }

    let make_worker = || {
        GridWorker::new_with_event(
            plan,
            execution_mode,
            rhs_options,
            &output_spec,
            capacity,
            parameter_slot_indices.len(),
            stop_event.clone(),
        )
    };
    let solve_one = |worker: &mut GridWorker, trajectory: usize| {
        worker.solve(
            trajectory,
            y0,
            t0,
            t1,
            options,
            solver,
            parameter_slot_indices,
            axes,
            axis_offsets,
            axis_lengths,
            &strides,
        )
    };

    let results: Vec<Result<(OdeOutputResult, OdeStats), String>> =
        if !parallel || threads == Some(1) {
            let mut worker = make_worker();
            (0..trajectory_count)
                .map(|trajectory| solve_one(&mut worker, trajectory))
                .collect()
        } else if let Some(n_threads) = threads {
            let pool = cached_thread_pool(n_threads)?;
            pool.install(|| {
                (0..trajectory_count)
                    .into_par_iter()
                    .map_init(&make_worker, solve_one)
                    .collect()
            })
        } else {
            (0..trajectory_count)
                .into_par_iter()
                .map_init(&make_worker, solve_one)
                .collect()
        };

    let is_complex = output_mode == "selected";
    let mut ref_times: Option<Vec<f64>> = None;
    let mut all_f64 = Vec::new();
    let mut all_c64 = Vec::new();
    let mut width = 0usize;
    let mut time_count = 0usize;
    let mut total_stats = OdeStats::default();
    let mut event_triggered = Vec::with_capacity(trajectory_count);
    let mut event_times = Vec::with_capacity(trajectory_count);

    for (idx, result) in results.into_iter().enumerate() {
        let (r, stats) = result.map_err(|e| format!("trajectory {idx}: {e}"))?;
        total_stats.accepted_steps += stats.accepted_steps;
        total_stats.rejected_steps += stats.rejected_steps;
        total_stats.rhs_calls += stats.rhs_calls;
        total_stats.reduced_trajectories += stats.reduced_trajectories;
        if stats.event_triggered {
            total_stats.event_triggered = true;
        }
        event_triggered.push(stats.event_triggered);
        event_times.push(if stats.event_triggered {
            stats.event_time
        } else {
            *r.times.last().unwrap_or(&t1)
        });
        if idx > 0 && (r.width != width || (stop_event.is_none() && r.times.len() != time_count)) {
            return Err(format!(
                "trajectory {idx}: produced {} times x {} values, expected {} x {}",
                r.times.len(),
                r.width,
                time_count,
                width
            ));
        }
        width = r.width;
        time_count = r.times.len();
        if ref_times.is_none() && stop_event.is_none() {
            ref_times = Some(r.times);
        }
        match r.values {
            OdeOutputValues::Full(v) => all_f64.extend_from_slice(&v),
            OdeOutputValues::Real(v) => all_f64.extend_from_slice(&v),
            OdeOutputValues::Complex(v) => all_c64.extend_from_slice(&v),
        }
    }

    Ok(BatchOdeResult {
        times: if stop_event.is_some() {
            event_times.clone()
        } else {
            ref_times.unwrap_or_default()
        },
        values: if is_complex {
            OdeOutputValues::Complex(all_c64)
        } else {
            OdeOutputValues::Real(all_f64)
        },
        width,
        time_count,
        stats: total_stats,
        event_triggered,
        event_times,
    })
}
