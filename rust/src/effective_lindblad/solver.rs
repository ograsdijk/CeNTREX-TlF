use crate::effective_lindblad::plan::EffectiveLindbladPlan;
use crate::effective_lindblad::reduced::{ReducedLiouvillian, ReducedRhs};
use crate::ode::batch::{solve_single, OdeSolver};
use crate::ode::output::{
    FullOutput, OdeOutputResult, OdeOutputValues, PopulationsOutput, SelectedExtraction,
    SelectedOutput, WeightedIntegralOutput,
};
use crate::ode::{OdeOptions, OdeStats};
use rayon::prelude::*;

pub struct EffectiveSolverOptions {
    pub abstol: f64,
    pub reltol: f64,
    pub dt: f64,
    pub saveat: Option<Vec<f64>>,
    pub save_start: bool,
    pub maxiters: usize,
    pub solver: String,
}

/// Weights index the split-real state vector directly.
fn checked_integral_weights(
    integral_weights: Option<&[(usize, f64)]>,
    output_mode: &str,
    dim: usize,
) -> Result<Vec<(usize, f64)>, String> {
    let weights = integral_weights
        .ok_or_else(|| format!("output='{output_mode}' requires integral_weights"))?;
    if let Some(&(index, _)) = weights.iter().find(|&&(index, _)| index >= dim) {
        return Err(format!(
            "integral_weights index {index} out of range for state length {dim}"
        ));
    }
    Ok(weights.to_vec())
}

/// What to record, in terms of the reduced coordinates.
enum OutputKind {
    Full,
    Populations(Vec<usize>),
    /// The flag marks elements stored as their complex conjugate.
    Selected(Vec<SelectedExtraction>, Vec<bool>),
    Integral(Vec<(usize, f64)>),
}

/// Everything the trajectories of one call share.
struct PreparedSolve<'a> {
    plan: &'a EffectiveLindbladPlan,
    reduced: ReducedLiouvillian,
    solver: OdeSolver,
    options: OdeOptions,
    output: OutputKind,
    capacity: usize,
}

impl<'a> PreparedSolve<'a> {
    fn new(
        plan: &'a EffectiveLindbladPlan,
        y0: &[f64],
        t1: f64,
        options: &EffectiveSolverOptions,
        output_mode: &str,
        output_indices: Option<&[(usize, usize)]>,
        integral_weights: Option<&[(usize, f64)]>,
    ) -> Result<Self, String> {
        let reduced = ReducedLiouvillian::new(plan, y0)?;
        let n = plan.n_states;
        let output = match output_mode {
            "populations" => {
                OutputKind::Populations((0..n).map(|i| reduced.map[i * n + i].0).collect())
            }
            "selected" => {
                let indices = output_indices
                    .ok_or_else(|| "output='selected' requires output_indices".to_string())?;
                crate::lindblad::ode_batch::validate_output_indices(indices, n)?;
                let mut extractions = Vec::with_capacity(indices.len());
                let mut conjugated = Vec::with_capacity(indices.len());
                for &(i, j) in indices {
                    let (real_idx, _) = reduced.map[i * n + j];
                    let (imag_idx, imag_sign) = reduced.map[n * n + i * n + j];
                    conjugated.push(imag_sign < 0.0);
                    extractions.push(if i == j {
                        SelectedExtraction::Real(real_idx)
                    } else {
                        SelectedExtraction::ComplexPair { real_idx, imag_idx }
                    });
                }
                OutputKind::Selected(extractions, conjugated)
            }
            "weighted_integral" | "photon_integral" | "excited_population" => OutputKind::Integral(
                checked_integral_weights(integral_weights, output_mode, plan.real_dim)?
                    .into_iter()
                    .map(|(index, weight)| {
                        let (k, sign) = reduced.map[index];
                        (k, sign * weight)
                    })
                    .collect(),
            ),
            _ => OutputKind::Full,
        };
        let saveat = match output {
            OutputKind::Integral(_) => Some(vec![t1]),
            _ => options.saveat.clone(),
        };
        // Start small when every step is saved; the buffers grow as needed.
        let capacity = saveat
            .as_ref()
            .map_or((options.maxiters + 1).min(1024), |s| s.len() + 1);
        Ok(Self {
            plan,
            solver: OdeSolver::from_str(&options.solver)?,
            options: OdeOptions {
                abstol: options.abstol,
                reltol: options.reltol,
                dt: options.dt,
                maxiters: options.maxiters,
                save_start: options.save_start,
                saveat,
            },
            output,
            capacity,
            reduced,
        })
    }

    fn run(
        &self,
        t0: f64,
        t1: f64,
        slot_indices: &[usize],
        values: &[f64],
    ) -> Result<(OdeOutputResult, OdeStats), String> {
        let mut rhs = ReducedRhs::new(self.plan, &self.reduced, slot_indices, values)?;
        let (y0, options, solver) = (&self.reduced.y0, &self.options, self.solver);
        match &self.output {
            OutputKind::Populations(indices) => {
                let mut output = PopulationsOutput::new(indices.clone(), self.capacity);
                let stats = solve_single(&mut rhs, y0, t0, t1, options, &mut output, solver)?;
                Ok((output.finish(), stats))
            }
            OutputKind::Selected(extractions, conjugated) => {
                let mut output = SelectedOutput::new(extractions.clone(), self.capacity);
                let stats = solve_single(&mut rhs, y0, t0, t1, options, &mut output, solver)?;
                let mut result = output.finish();
                if let OdeOutputValues::Complex(values) = &mut result.values {
                    for row in values.chunks_exact_mut(conjugated.len().max(1)) {
                        for (value, _) in row.iter_mut().zip(conjugated).filter(|(_, &c)| c) {
                            *value = value.conj();
                        }
                    }
                }
                Ok((result, stats))
            }
            OutputKind::Integral(weights) => {
                let mut output = WeightedIntegralOutput::new(weights.clone());
                let stats = solve_single(&mut rhs, y0, t0, t1, options, &mut output, solver)?;
                Ok((output.finish(), stats))
            }
            OutputKind::Full => {
                let mut output = FullOutput::new(self.reduced.dim, self.capacity);
                let stats = solve_single(&mut rhs, y0, t0, t1, options, &mut output, solver)?;
                let mut result = output.finish();
                if let OdeOutputValues::Full(values) = &result.values {
                    let mut full = Vec::with_capacity(result.times.len() * self.plan.real_dim);
                    self.reduced.expand(values, &mut full);
                    result.values = OdeOutputValues::Full(full);
                }
                result.width = self.plan.real_dim;
                Ok((result, stats))
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn solve_effective_lindblad(
    plan: &EffectiveLindbladPlan,
    y0: &[f64],
    t0: f64,
    t1: f64,
    options: &EffectiveSolverOptions,
    output_mode: &str,
    output_indices: Option<&[(usize, usize)]>,
    integral_weights: Option<&[(usize, f64)]>,
) -> Result<OdeOutputResult, String> {
    PreparedSolve::new(
        plan,
        y0,
        t1,
        options,
        output_mode,
        output_indices,
        integral_weights,
    )?
    .run(t0, t1, &[], &[])
    .map(|(result, _)| result)
}

pub struct EffectiveBatchResult {
    pub times: Vec<f64>,
    pub values: OdeOutputValues,
    pub width: usize,
    pub time_count: usize,
    pub stats: OdeStats,
}

#[allow(clippy::too_many_arguments)]
pub fn solve_effective_lindblad_batch(
    plan: &EffectiveLindbladPlan,
    y0: &[f64],
    t0: f64,
    t1: f64,
    options: &EffectiveSolverOptions,
    output_mode: &str,
    output_indices: Option<&[(usize, usize)]>,
    integral_weights: Option<&[(usize, f64)]>,
    parameter_slot_indices: &[usize],
    parameter_batch: &[f64],
    trajectory_count: usize,
    parallel: bool,
    threads: Option<usize>,
) -> Result<EffectiveBatchResult, String> {
    let parameter_width = parameter_slot_indices.len();
    if parameter_batch.len() != trajectory_count * parameter_width {
        return Err(format!(
            "parameter_batch length {} != trajectory_count {} * parameter_width {}",
            parameter_batch.len(),
            trajectory_count,
            parameter_width,
        ));
    }

    let prepared = PreparedSolve::new(
        plan,
        y0,
        t1,
        options,
        output_mode,
        output_indices,
        integral_weights,
    )?;
    let solve_one = |trajectory: usize| {
        let start = trajectory * parameter_width;
        prepared.run(
            t0,
            t1,
            parameter_slot_indices,
            &parameter_batch[start..start + parameter_width],
        )
    };

    let results: Vec<Result<(OdeOutputResult, OdeStats), String>> =
        if !parallel || threads == Some(1) {
            (0..trajectory_count).map(solve_one).collect()
        } else if let Some(n_threads) = threads {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(n_threads)
                .build()
                .map_err(|e| format!("failed to create thread pool: {e}"))?;
            pool.install(|| {
                (0..trajectory_count)
                    .into_par_iter()
                    .map(solve_one)
                    .collect()
            })
        } else {
            (0..trajectory_count)
                .into_par_iter()
                .map(solve_one)
                .collect()
        };

    let mut ref_times: Option<Vec<f64>> = None;
    let mut all_values = Vec::new();
    let mut width = 0usize;
    let mut time_count = 0usize;
    let mut total_stats = OdeStats::default();

    for (idx, result) in results.into_iter().enumerate() {
        let (r, stats) = result.map_err(|e| format!("trajectory {idx}: {e}"))?;
        total_stats.accepted_steps += stats.accepted_steps;
        total_stats.rejected_steps += stats.rejected_steps;
        total_stats.rhs_calls += stats.rhs_calls;
        width = r.width;
        time_count = r.times.len();
        if ref_times.is_none() {
            ref_times = Some(r.times);
        }
        match r.values {
            OdeOutputValues::Full(v) | OdeOutputValues::Real(v) => all_values.extend_from_slice(&v),
            OdeOutputValues::Complex(v) => {
                for c in v {
                    all_values.push(c.re);
                    all_values.push(c.im);
                }
            }
        }
    }

    Ok(EffectiveBatchResult {
        times: ref_times.unwrap_or_default(),
        values: OdeOutputValues::Real(all_values),
        width,
        time_count,
        stats: total_stats,
    })
}
