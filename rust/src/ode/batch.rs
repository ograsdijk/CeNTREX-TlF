use crate::ode::dop853::solve_dop853_with_workspace;
use crate::ode::dopri5::solve_dopri5_with_workspace;
use crate::ode::fixed::{solve_fixed_step, FixedStepper};
use crate::ode::output::OdeOutput;
use crate::ode::tsit5::solve_tsit5_with_workspace;
use crate::ode::{IntegralAugmentedRhs, OdeOptions, OdeRhs, OdeStats};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OdeSolver {
    Dopri5,
    Tsit5,
    Dop853,
    FixedDopri5,
    FixedRk2,
    FixedRk4,
}

impl OdeSolver {
    pub fn from_str(value: &str) -> Result<Self, String> {
        match value {
            "dopri5" => Ok(Self::Dopri5),
            "tsit5" => Ok(Self::Tsit5),
            "dop853" => Ok(Self::Dop853),
            "fixed_dopri5" => Ok(Self::FixedDopri5),
            "fixed_rk2" => Ok(Self::FixedRk2),
            "fixed_rk4" => Ok(Self::FixedRk4),
            other => Err(format!(
                "solver must be 'dopri5', 'tsit5', 'dop853', 'fixed_dopri5', 'fixed_rk2', or 'fixed_rk4', got {other:?}"
            )),
        }
    }
}

pub fn solve_single<R: OdeRhs, O: OdeOutput>(
    rhs: &mut R,
    y0: &[f64],
    t0: f64,
    t1: f64,
    options: &OdeOptions,
    output: &mut O,
    solver: OdeSolver,
) -> Result<OdeStats, String> {
    solve_with_workspace(
        rhs,
        y0,
        t0,
        t1,
        options,
        output,
        solver,
        &mut AdaptiveWorkspace::default(),
    )
}

/// Scoped to a single batch with identical time span and save options.
#[derive(Default)]
pub(crate) struct AdaptiveWorkspace {
    pub buffers: [Vec<f64>; 13],
    pub save_plan: Option<crate::ode::common::SavePlan>,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_with_workspace<R: OdeRhs, O: OdeOutput>(
    rhs: &mut R,
    y0: &[f64],
    t0: f64,
    t1: f64,
    options: &OdeOptions,
    output: &mut O,
    solver: OdeSolver,
    workspace: &mut AdaptiveWorkspace,
) -> Result<OdeStats, String> {
    let physical_dim = rhs.dim();
    if y0.len() != physical_dim {
        return Err(format!("expected {physical_dim}, got {}", y0.len()));
    }
    output.initialize(t0, y0);
    if let Some(weights) = output.solver_integral_weights().map(|w| w.to_vec()) {
        let mut augmented_y0 = Vec::with_capacity(physical_dim + 1);
        augmented_y0.extend_from_slice(y0);
        augmented_y0.push(0.0);
        let mut augmented_rhs = IntegralAugmentedRhs {
            inner: rhs,
            weights,
            physical_dim,
        };
        return match solver {
            OdeSolver::Dopri5 => solve_dopri5_with_workspace(
                &mut augmented_rhs,
                &augmented_y0,
                t0,
                t1,
                options,
                output,
                workspace,
            ),
            OdeSolver::Tsit5 => solve_tsit5_with_workspace(
                &mut augmented_rhs,
                &augmented_y0,
                t0,
                t1,
                options,
                output,
                workspace,
            ),
            OdeSolver::Dop853 => solve_dop853_with_workspace(
                &mut augmented_rhs,
                &augmented_y0,
                t0,
                t1,
                options,
                output,
                workspace,
            ),
            OdeSolver::FixedDopri5 => solve_fixed_step(
                &mut augmented_rhs,
                &augmented_y0,
                t0,
                t1,
                options,
                output,
                FixedStepper::Dopri5,
            ),
            OdeSolver::FixedRk2 => solve_fixed_step(
                &mut augmented_rhs,
                &augmented_y0,
                t0,
                t1,
                options,
                output,
                FixedStepper::Rk2,
            ),
            OdeSolver::FixedRk4 => solve_fixed_step(
                &mut augmented_rhs,
                &augmented_y0,
                t0,
                t1,
                options,
                output,
                FixedStepper::Rk4,
            ),
        };
    }
    match solver {
        OdeSolver::Dopri5 => {
            solve_dopri5_with_workspace(rhs, y0, t0, t1, options, output, workspace)
        }
        OdeSolver::Tsit5 => solve_tsit5_with_workspace(rhs, y0, t0, t1, options, output, workspace),
        OdeSolver::Dop853 => {
            solve_dop853_with_workspace(rhs, y0, t0, t1, options, output, workspace)
        }
        OdeSolver::FixedDopri5 => {
            solve_fixed_step(rhs, y0, t0, t1, options, output, FixedStepper::Dopri5)
        }
        OdeSolver::FixedRk2 => {
            solve_fixed_step(rhs, y0, t0, t1, options, output, FixedStepper::Rk2)
        }
        OdeSolver::FixedRk4 => {
            solve_fixed_step(rhs, y0, t0, t1, options, output, FixedStepper::Rk4)
        }
    }
}
