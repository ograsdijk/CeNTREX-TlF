use super::rhs::reduced::solve;
use crate::lindblad::ode_batch::{
    build_extractions, validate_integral_weights, validate_output_indices,
};
use crate::lindblad::ode_impl::{LindbladRhs, LindbladStopEvent};
use crate::lindblad::plan::{parse_expression, parse_plan_payload, PreparedLindbladPlan};
use crate::lindblad::rhs::{
    build_packed_jacobian_analytic, build_packed_jacobian_sparse, build_split_jacobian_sparse,
    rhs_matrix_into, rhs_matrix_into_with_profile, rhs_packed, rhs_packed_into_with_profile,
    rhs_split_into_with_profile, ExecutionMode, RhsOptions, RhsProfileStats, RhsWorkspace,
};
use crate::ode::batch::{AdaptiveWorkspace, OdeSolver};
use crate::ode::output::{
    FullAndIntegralOutput, FullOutput, IntegralMethod, OdeOutputValues, PopulationsOutput,
    SelectedOutput, WeightedIntegralOutput, WeightedRateOutput,
};
use num_complex::Complex64;
use numpy::{
    PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyAnyMethods, PyDict, PyDictMethods};
use std::cell::{Cell, RefCell};

#[pyclass(module = "centrex_tlf.centrex_tlf_rust", unsendable)]
pub struct LindbladRhsEvaluator {
    plan: PreparedLindbladPlan,
    mode: ExecutionMode,
    rhs_options: RhsOptions,
    workspace: RefCell<RhsWorkspace>,
    profiling_enabled: Cell<bool>,
    profile: RefCell<RhsProfileStats>,
}

#[pymethods]
impl LindbladRhsEvaluator {
    /// Replace this evaluator's scalar overrides while preserving its plan and
    /// allocation topology. Empty overrides restore the prepared defaults.
    /// Workspace invalidation is shared with the native ODE scan path.
    pub fn set_scalar_parameter_overrides_py(
        &self,
        slot_indices: Vec<usize>,
        values: PyReadonlyArray1<'_, Complex64>,
    ) -> PyResult<()> {
        let values = values.as_slice().map_err(PyValueError::new_err)?;
        if slot_indices.len() != values.len() {
            return Err(PyValueError::new_err(
                "parameter override slot/value count mismatch",
            ));
        }
        for (i, &slot) in slot_indices.iter().enumerate() {
            if slot >= self.plan.parameter_graph.base_values.len() {
                return Err(PyValueError::new_err(
                    "only base parameter slots may be overridden",
                ));
            }
            if slot_indices[..i].contains(&slot) {
                return Err(PyValueError::new_err("duplicate parameter override slot"));
            }
            if !values[i].re.is_finite() || !values[i].im.is_finite() {
                return Err(PyValueError::new_err("parameter overrides must be finite"));
            }
        }
        self.workspace
            .borrow_mut()
            .set_scalar_parameter_overrides(&slot_indices, values)
            .map_err(PyValueError::new_err)
    }

    #[pyo3(signature = (enabled = true))]
    pub fn enable_profile_py(&self, enabled: bool) {
        self.profiling_enabled.set(enabled);
    }

    pub fn reset_profile_py(&self) {
        *self.profile.borrow_mut() = RhsProfileStats::default();
    }

    pub fn profile_summary_py<'py>(&self, py: Python<'py>) -> PyResult<Py<PyDict>> {
        let stats = self.profile.borrow().clone();
        let summary = PyDict::new(py);
        summary.set_item("enabled", self.profiling_enabled.get())?;
        summary.set_item("calls", stats.calls)?;
        summary.set_item("total_seconds", stats.total_seconds)?;
        summary.set_item("unpack_seconds", stats.unpack_seconds)?;
        summary.set_item("parameter_eval_seconds", stats.parameter_eval_seconds)?;
        summary.set_item("hamiltonian_fill_seconds", stats.hamiltonian_fill_seconds)?;
        summary.set_item("commutator_seconds", stats.commutator_seconds)?;
        summary.set_item("dissipator_seconds", stats.dissipator_seconds)?;
        summary.set_item("pack_seconds", stats.pack_seconds)?;
        if stats.calls > 0 {
            summary.set_item(
                "average_total_seconds",
                stats.total_seconds / stats.calls as f64,
            )?;
        } else {
            summary.set_item("average_total_seconds", 0.0)?;
        }
        Ok(summary.unbind())
    }

    pub fn rhs_packed_py<'py>(
        &self,
        py: Python<'py>,
        packed_state: PyReadonlyArray1<'py, f64>,
        t: f64,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let state = packed_state.as_slice().map_err(PyValueError::new_err)?;
        let mut out = vec![0.0; self.plan.layout.packed_len()];
        let mut workspace = self.workspace.borrow_mut();
        if self.profiling_enabled.get() {
            let mut profile = self.profile.borrow_mut();
            rhs_packed_into_with_profile(
                &self.plan,
                state,
                t,
                self.mode,
                self.rhs_options,
                &mut workspace,
                out.as_mut_slice(),
                Some(&mut profile),
            )
            .map_err(PyValueError::new_err)?;
        } else {
            rhs_packed_into_with_profile(
                &self.plan,
                state,
                t,
                self.mode,
                self.rhs_options,
                &mut workspace,
                out.as_mut_slice(),
                None,
            )
            .map_err(PyValueError::new_err)?;
        }
        Ok(PyArray1::from_vec(py, out))
    }

    pub fn rhs_matrix_py<'py>(
        &self,
        py: Python<'py>,
        matrix_state: PyReadonlyArray1<'py, Complex64>,
        t: f64,
    ) -> PyResult<Bound<'py, PyArray1<Complex64>>> {
        let state = matrix_state.as_slice().map_err(PyValueError::new_err)?;
        let n = self.plan.n_states();
        if state.len() != n * n {
            return Err(PyValueError::new_err(format!(
                "expected full matrix state length {}, got {}",
                n * n,
                state.len()
            )));
        }
        let mut out = vec![Complex64::ZERO; n * n];
        let mut workspace = self.workspace.borrow_mut();
        if self.profiling_enabled.get() {
            let mut profile = self.profile.borrow_mut();
            rhs_matrix_into_with_profile(
                &self.plan,
                state,
                t,
                self.mode,
                &mut workspace,
                out.as_mut_slice(),
                Some(&mut profile),
            )
            .map_err(PyValueError::new_err)?;
        } else {
            rhs_matrix_into(
                &self.plan,
                state,
                t,
                self.mode,
                &mut workspace,
                out.as_mut_slice(),
            )
            .map_err(PyValueError::new_err)?;
        }
        Ok(PyArray1::from_vec(py, out))
    }

    pub fn rhs_split_py<'py>(
        &self,
        py: Python<'py>,
        split_state: PyReadonlyArray1<'py, f64>,
        t: f64,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let state = split_state.as_slice().map_err(PyValueError::new_err)?;
        let n = self.plan.n_states() * self.plan.n_states();
        if state.len() != 2 * n {
            return Err(PyValueError::new_err(format!(
                "expected split-real state length {}, got {}",
                2 * n,
                state.len()
            )));
        }
        let mut out = vec![0.0; 2 * n];
        let mut workspace = self.workspace.borrow_mut();
        if self.profiling_enabled.get() {
            let mut profile = self.profile.borrow_mut();
            rhs_split_into_with_profile(
                &self.plan,
                state,
                t,
                self.mode,
                &mut workspace,
                out.as_mut_slice(),
                Some(&mut profile),
            )
            .map_err(PyValueError::new_err)?;
        } else {
            rhs_split_into_with_profile(
                &self.plan,
                state,
                t,
                self.mode,
                &mut workspace,
                out.as_mut_slice(),
                None,
            )
            .map_err(PyValueError::new_err)?;
        }
        Ok(PyArray1::from_vec(py, out))
    }

    #[pyo3(signature = (t, tol = 0.0))]
    pub fn jacobian_split_sparse_py<'py>(
        &self,
        py: Python<'py>,
        t: f64,
        tol: f64,
    ) -> PyResult<(
        Bound<'py, PyArray1<i64>>,
        Bound<'py, PyArray1<i64>>,
        Bound<'py, PyArray1<f64>>,
    )> {
        let mut workspace = self.workspace.borrow_mut();
        let (rows, cols, values) =
            build_split_jacobian_sparse(&self.plan, t, self.mode, &mut workspace, tol)
                .map_err(PyValueError::new_err)?;
        Ok((
            PyArray1::from_vec(py, rows),
            PyArray1::from_vec(py, cols),
            PyArray1::from_vec(py, values),
        ))
    }

    /// Packed-real Jacobian as (rows, cols, values).
    ///
    /// `method` selects how it is assembled:
    /// * `"auto"` (default) -- transcribe it from the expanded sparse plan when the
    ///   plan has one, else fall back to probing.
    /// * `"analytic"` -- transcribe, and error if the plan has no expanded form.
    /// * `"probe"` -- the O(n^4) basis-vector probe. Exact, and retained as the
    ///   reference the analytic path is tested against.
    #[pyo3(signature = (t, tol = 0.0, method = "auto"))]
    pub fn jacobian_packed_sparse_py<'py>(
        &self,
        py: Python<'py>,
        t: f64,
        tol: f64,
        method: &str,
    ) -> PyResult<(
        Bound<'py, PyArray1<i64>>,
        Bound<'py, PyArray1<i64>>,
        Bound<'py, PyArray1<f64>>,
    )> {
        let mut workspace = self.workspace.borrow_mut();
        let analytic = match method {
            "auto" | "analytic" => {
                build_packed_jacobian_analytic(&self.plan, t, &mut workspace, tol)
                    .map_err(PyValueError::new_err)?
            }
            "probe" => None,
            other => {
                return Err(PyValueError::new_err(format!(
                    "jacobian method must be 'auto', 'analytic' or 'probe', got {other:?}"
                )))
            }
        };
        if analytic.is_none() && method == "analytic" {
            return Err(PyValueError::new_err(
                "jacobian method='analytic' requires a decomposed Hamiltonian plan",
            ));
        }
        let (rows, cols, values) = match analytic {
            Some(triplets) => triplets,
            None => build_packed_jacobian_sparse(
                &self.plan,
                t,
                self.mode,
                self.rhs_options,
                &mut workspace,
                tol,
            )
            .map_err(PyValueError::new_err)?,
        };
        Ok((
            PyArray1::from_vec(py, rows),
            PyArray1::from_vec(py, cols),
            PyArray1::from_vec(py, values),
        ))
    }
}

#[pyfunction(signature = (payload))]
pub fn prepare_lindblad_problem_py(payload: &Bound<'_, PyAny>) -> PyResult<PreparedLindbladPlan> {
    parse_plan_payload(payload)
}

#[pyfunction(signature = (plan, mode = "structured", use_split_input_rhs = true))]
pub fn create_lindblad_rhs_evaluator_py(
    plan: PyRef<'_, PreparedLindbladPlan>,
    mode: &str,
    use_split_input_rhs: bool,
) -> PyResult<LindbladRhsEvaluator> {
    let execution_mode = ExecutionMode::from_str(mode).map_err(PyValueError::new_err)?;
    Ok(LindbladRhsEvaluator {
        plan: plan.clone(),
        mode: execution_mode,
        rhs_options: RhsOptions {
            use_split_input_rhs,
            ..Default::default()
        },
        workspace: RefCell::new(RhsWorkspace::new(&plan)),
        profiling_enabled: Cell::new(false),
        profile: RefCell::new(RhsProfileStats::default()),
    })
}

#[pyfunction(signature = (plan, packed_state, t, mode = "structured", use_split_input_rhs = true))]
pub fn lindblad_rhs_py<'py>(
    py: Python<'py>,
    plan: PyRef<'py, PreparedLindbladPlan>,
    packed_state: PyReadonlyArray1<'py, f64>,
    t: f64,
    mode: &str,
    use_split_input_rhs: bool,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let execution_mode = ExecutionMode::from_str(mode).map_err(PyValueError::new_err)?;
    let rhs = rhs_packed(
        &plan,
        packed_state.as_slice().map_err(PyValueError::new_err)?,
        t,
        execution_mode,
        RhsOptions {
            use_split_input_rhs,
            ..Default::default()
        },
    )
    .map_err(PyValueError::new_err)?;
    Ok(PyArray1::from_vec(py, rhs))
}

#[pyfunction(signature = (plan, packed_vector, t, mode = "structured", use_split_input_rhs = true))]
pub fn lindblad_jvp_py<'py>(
    py: Python<'py>,
    plan: PyRef<'py, PreparedLindbladPlan>,
    packed_vector: PyReadonlyArray1<'py, f64>,
    t: f64,
    mode: &str,
    use_split_input_rhs: bool,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let execution_mode = ExecutionMode::from_str(mode).map_err(PyValueError::new_err)?;
    let jvp = rhs_packed(
        &plan,
        packed_vector.as_slice().map_err(PyValueError::new_err)?,
        t,
        execution_mode,
        RhsOptions {
            use_split_input_rhs,
            ..Default::default()
        },
    )
    .map_err(PyValueError::new_err)?;
    Ok(PyArray1::from_vec(py, jvp))
}

#[pyfunction(signature = (plan, t))]
pub fn evaluate_lindblad_hamiltonian_py<'py>(
    py: Python<'py>,
    plan: PyRef<'py, PreparedLindbladPlan>,
    t: f64,
) -> PyResult<Bound<'py, PyArray2<Complex64>>> {
    let matrix = plan
        .evaluate_hamiltonian(t)
        .map_err(PyValueError::new_err)?;
    let array = PyArray1::from_vec(py, matrix);
    array.reshape((plan.n_states(), plan.n_states()))
}

fn parse_stop_event(
    obj: Option<&Bound<'_, PyAny>>,
    plan: &PreparedLindbladPlan,
) -> PyResult<Option<LindbladStopEvent>> {
    let Some(obj) = obj else {
        return Ok(None);
    };
    let dict: &Bound<'_, PyDict> = obj.cast()?;
    let kind: String = dict
        .get_item("kind")?
        .ok_or_else(|| PyValueError::new_err("stop_event missing kind"))?
        .extract()?;
    match kind.as_str() {
        "population" => {
            let indices: Vec<usize> = dict
                .get_item("indices")?
                .ok_or_else(|| PyValueError::new_err("population stop_event missing indices"))?
                .extract()?;
            let threshold: f64 = dict
                .get_item("threshold")?
                .ok_or_else(|| PyValueError::new_err("population stop_event missing threshold"))?
                .extract()?;
            Ok(Some(LindbladStopEvent::PopulationThreshold {
                indices,
                threshold,
            }))
        }
        "runtime_expression" => {
            let expression_obj = dict
                .get_item("expression")?
                .ok_or_else(|| PyValueError::new_err("runtime stop_event missing expression"))?;
            let expression = parse_expression(&expression_obj)?;
            expression
                .validate(plan.parameter_graph.slot_names.len(), 0)
                .map_err(PyValueError::new_err)?;
            Ok(Some(LindbladStopEvent::RuntimeExpression { expression }))
        }
        other => Err(PyValueError::new_err(format!(
            "unknown stop_event kind {other:?}"
        ))),
    }
}

/// Initial save-buffer length (in time points) when every step is saved.
const INITIAL_SAVE_CAPACITY: usize = 1024;

#[pyfunction(signature = (plan, packed_rho0, t0, t1, abstol, reltol, dt, saveat = None, save_start = true, maxiters = 100000, mode = "expanded_sparse", solver = "dopri5", output = "full", output_indices = None, output_when = "saveat", integral_weights = None, stop_event = None, use_split_input_rhs = true, integral_method = "solver", density_reduction = "auto"))]
pub fn solve_lindblad_ode_py<'py>(
    py: Python<'py>,
    plan: PyRef<'py, PreparedLindbladPlan>,
    packed_rho0: PyReadonlyArray1<'py, f64>,
    t0: f64,
    t1: f64,
    abstol: f64,
    reltol: f64,
    dt: f64,
    saveat: Option<PyReadonlyArray1<'py, f64>>,
    save_start: bool,
    maxiters: usize,
    mode: &str,
    solver: &str,
    output: &str,
    output_indices: Option<Vec<(usize, usize)>>,
    output_when: &str,
    integral_weights: Option<Vec<(usize, f64)>>,
    stop_event: Option<&Bound<'py, PyAny>>,
    use_split_input_rhs: bool,
    integral_method: &str,
    density_reduction: &str,
) -> PyResult<(Bound<'py, PyArray1<f64>>, Py<PyAny>, usize, Py<PyDict>)> {
    let execution_mode = ExecutionMode::from_str(mode).map_err(PyValueError::new_err)?;
    let ode_solver = OdeSolver::from_str(solver).map_err(PyValueError::new_err)?;
    if output == "full_and_integral"
        && matches!(
            ode_solver,
            OdeSolver::FixedDopri5 | OdeSolver::FixedRk2 | OdeSolver::FixedRk4
        )
    {
        return Err(PyValueError::new_err(
            "output='full_and_integral' currently supports only adaptive solvers",
        ));
    }
    let integral_method =
        IntegralMethod::from_str(integral_method).map_err(PyValueError::new_err)?;
    let n = plan.layout.n;
    let dim = plan.layout.packed_len();
    let saveat_vec = saveat
        .map(|a| a.as_slice().map(|s| s.to_vec()))
        .transpose()
        .map_err(PyValueError::new_err)?;
    let integral_output = matches!(
        output,
        "weighted_integral" | "photon_integral" | "excited_population"
    ) || output == "full_and_integral";
    let saveat_vec = if output_when == "final" && integral_output {
        if integral_method == IntegralMethod::Solver {
            Some(vec![t1])
        } else {
            saveat_vec.map(|mut times| {
                if !times.iter().any(|&time| time == t1) {
                    times.push(t1);
                }
                times
            })
        }
    } else {
        saveat_vec
    };
    // Without saveat every accepted step is saved, but reserving room for all
    // `maxiters` up front costs (maxiters + 1) * width floats -- ~670 MB of full
    // output at n = 29 -- before integrating, and aborts the process if the
    // allocation fails. Start small and let the buffers grow.
    let capacity = saveat_vec
        .as_ref()
        .map_or(INITIAL_SAVE_CAPACITY.min(maxiters + 1), |s| s.len() + 1);
    let y0 = packed_rho0
        .as_slice()
        .map_err(PyValueError::new_err)?
        .to_vec();
    let options = crate::ode::OdeOptions {
        abstol,
        reltol,
        dt,
        maxiters,
        save_start,
        saveat: saveat_vec,
    };
    let event = parse_stop_event(stop_event, &plan)?;
    let rhs_options = RhsOptions {
        use_split_input_rhs,
        density_reduction: super::rhs::DensityReduction::parse(density_reduction)
            .map_err(PyValueError::new_err)?,
    };
    let integral_weights = match output {
        "weighted_integral"
        | "photon_integral"
        | "excited_population"
        | "full_and_integral"
        | "weighted_rate"
        | "photon_rate"
        | "excited_population_rate" => {
            let weights = integral_weights.ok_or_else(|| {
                PyValueError::new_err(format!("output='{output}' requires integral_weights"))
            })?;
            validate_integral_weights(&weights, n).map_err(PyValueError::new_err)?;
            weights
        }
        _ => Vec::new(),
    };
    let extractions = match output {
        "selected" => {
            let idx = output_indices.as_deref().ok_or_else(|| {
                PyValueError::new_err("output='selected' requires output_indices")
            })?;
            validate_output_indices(idx, n).map_err(PyValueError::new_err)?;
            build_extractions(n, idx)
        }
        _ => Vec::new(),
    };
    if output == "full_and_integral" && integral_method != IntegralMethod::Solver {
        return Err(PyValueError::new_err(
            "output='full_and_integral' requires integral_method='solver'",
        ));
    }
    let plan_ref: &PreparedLindbladPlan = &plan;
    let save_trace = output_when == "saveat";
    // Release the GIL for the integration, as the batch and grid paths do.
    let result = py
        .detach(move || -> Result<_, String> {
            let mut rhs = LindbladRhs::new_with_rhs_options(plan_ref, execution_mode, rhs_options)
                .with_stop_event(event);
            let y0 = y0.as_slice();
            Ok(match output {
                "populations" => {
                    let mut out = PopulationsOutput::new((0..n).collect(), capacity);
                    let s = solve(
                        &mut rhs,
                        y0,
                        t0,
                        t1,
                        &options,
                        &mut out,
                        ode_solver,
                        &mut AdaptiveWorkspace::default(),
                    )?;
                    (out.finish(), s)
                }
                "selected" => {
                    let mut out = SelectedOutput::new(extractions, capacity);
                    let s = solve(
                        &mut rhs,
                        y0,
                        t0,
                        t1,
                        &options,
                        &mut out,
                        ode_solver,
                        &mut AdaptiveWorkspace::default(),
                    )?;
                    (out.finish(), s)
                }
                "weighted_integral" | "photon_integral" | "excited_population" => {
                    let mut out = WeightedIntegralOutput::new_with_trace(
                        integral_weights,
                        save_trace,
                        capacity,
                        integral_method,
                    );
                    let s = solve(
                        &mut rhs,
                        y0,
                        t0,
                        t1,
                        &options,
                        &mut out,
                        ode_solver,
                        &mut AdaptiveWorkspace::default(),
                    )?;
                    (out.finish(), s)
                }
                "full_and_integral" => {
                    let mut out = FullAndIntegralOutput::new(dim, integral_weights, capacity);
                    let s = solve(
                        &mut rhs,
                        y0,
                        t0,
                        t1,
                        &options,
                        &mut out,
                        ode_solver,
                        &mut AdaptiveWorkspace::default(),
                    )?;
                    (out.finish(), s)
                }
                "weighted_rate" | "photon_rate" | "excited_population_rate" => {
                    let mut out = WeightedRateOutput::new(integral_weights, capacity);
                    let s = solve(
                        &mut rhs,
                        y0,
                        t0,
                        t1,
                        &options,
                        &mut out,
                        ode_solver,
                        &mut AdaptiveWorkspace::default(),
                    )?;
                    (out.finish(), s)
                }
                _ => {
                    let mut out = FullOutput::new(dim, capacity);
                    let s = solve(
                        &mut rhs,
                        y0,
                        t0,
                        t1,
                        &options,
                        &mut out,
                        ode_solver,
                        &mut AdaptiveWorkspace::default(),
                    )?;
                    (out.finish(), s)
                }
            })
        })
        .map_err(PyValueError::new_err)?;
    let (r, stats) = result;
    let times_array = PyArray1::from_vec(py, r.times);
    let values: Py<PyAny> = match r.values {
        OdeOutputValues::Full(v) => PyArray1::from_vec(py, v).into_any().unbind(),
        OdeOutputValues::Real(v) => PyArray1::from_vec(py, v).into_any().unbind(),
        OdeOutputValues::Complex(v) => PyArray1::from_vec(py, v).into_any().unbind(),
    };
    let d = PyDict::new(py);
    d.set_item("solver", solver)?;
    d.set_item("accepted_steps", stats.accepted_steps)?;
    d.set_item("rejected_steps", stats.rejected_steps)?;
    d.set_item("rhs_calls", stats.rhs_calls)?;
    d.set_item("reduced_trajectories", stats.reduced_trajectories)?;
    d.set_item("event_triggered", stats.event_triggered)?;
    if stats.event_triggered {
        d.set_item("event_time", stats.event_time)?;
        d.set_item("event_index", stats.event_index)?;
    }
    Ok((times_array, values, r.width, d.unbind()))
}

#[pyfunction(signature = (plan, packed_rho0_batch, t0, t1, abstol, reltol, dt, saveat = None, save_start = true, maxiters = 100000, mode = "expanded_sparse", solver = "dopri5", output = "populations", output_indices = None, output_when = "final", integral_weights = None, parameter_slot_indices = None, parameter_batch = None, parallel = true, threads = None, stop_event = None, use_split_input_rhs = true, integral_method = "solver", simd_lanes = 1, density_reduction = "auto"))]
#[allow(clippy::too_many_arguments)]
pub fn solve_lindblad_batch_ode_py<'py>(
    py: Python<'py>,
    plan: PyRef<'py, PreparedLindbladPlan>,
    packed_rho0_batch: PyReadonlyArray2<'py, f64>,
    t0: f64,
    t1: f64,
    abstol: f64,
    reltol: f64,
    dt: f64,
    saveat: Option<PyReadonlyArray1<'py, f64>>,
    save_start: bool,
    maxiters: usize,
    mode: &str,
    solver: &str,
    output: &str,
    output_indices: Option<Vec<(usize, usize)>>,
    output_when: &str,
    integral_weights: Option<Vec<(usize, f64)>>,
    parameter_slot_indices: Option<Vec<usize>>,
    parameter_batch: Option<PyReadonlyArray2<'py, Complex64>>,
    parallel: bool,
    threads: Option<usize>,
    stop_event: Option<&Bound<'py, PyAny>>,
    use_split_input_rhs: bool,
    integral_method: &str,
    simd_lanes: usize,
    density_reduction: &str,
) -> PyResult<(
    Bound<'py, PyArray1<f64>>,
    Py<PyAny>,
    usize,
    usize,
    Py<PyDict>,
)> {
    use crate::lindblad::ode_batch::solve_batch_ode;
    let execution_mode = ExecutionMode::from_str(mode).map_err(PyValueError::new_err)?;
    let rhs_options = RhsOptions {
        use_split_input_rhs,
        density_reduction: super::rhs::DensityReduction::parse(density_reduction)
            .map_err(PyValueError::new_err)?,
    };
    let ode_solver = OdeSolver::from_str(solver).map_err(PyValueError::new_err)?;
    let integral_method =
        IntegralMethod::from_str(integral_method).map_err(PyValueError::new_err)?;
    let rho0_shape = packed_rho0_batch.shape();
    if rho0_shape.len() != 2 {
        return Err(PyValueError::new_err("packed_rho0_batch must be 2D"));
    }
    let trajectory_count = rho0_shape[0];
    if rho0_shape[1] != plan.layout.packed_len() {
        return Err(PyValueError::new_err(format!(
            "rho0 dim mismatch: {} vs {}",
            rho0_shape[1],
            plan.layout.packed_len()
        )));
    }
    // A broadcast view repeats one packed state. Own just that row while the GIL is released.
    let y0_batch = if trajectory_count > 0 && packed_rho0_batch.strides()[0] == 0 {
        packed_rho0_batch.as_array().row(0).to_vec()
    } else {
        packed_rho0_batch
            .as_slice()
            .map_err(PyValueError::new_err)?
            .to_vec()
    };
    let mut saveat_vec = saveat
        .map(|a| a.as_slice().map(|s| s.to_vec()))
        .transpose()
        .map_err(PyValueError::new_err)?;
    let final_integral = output_when == "final"
        && (output == "full_and_integral"
            || matches!(
                output,
                "weighted_integral" | "photon_integral" | "excited_population"
            ));
    if output_when == "final" && final_integral {
        if integral_method == IntegralMethod::Solver {
            saveat_vec = Some(vec![t1]);
        } else if let Some(times) = &mut saveat_vec {
            if !times.iter().any(|&time| time == t1) {
                times.push(t1);
            }
        }
    } else if output_when == "final" {
        saveat_vec = Some(vec![t1]);
    }
    let slot_indices = parameter_slot_indices.unwrap_or_default();
    let param_values = match parameter_batch {
        Some(v) => {
            let s = v.shape();
            if s[0] != trajectory_count || s[1] != slot_indices.len() {
                return Err(PyValueError::new_err("parameter_batch shape mismatch"));
            }
            Some(v.as_slice().map_err(PyValueError::new_err)?.to_vec())
        }
        None => None,
    };
    // The plan is immutable once prepared; borrow it across the detached solve
    // instead of deep-cloning it on every call.
    let plan_ref: &PreparedLindbladPlan = &plan;
    let event = parse_stop_event(stop_event, &plan)?;
    let options = crate::ode::OdeOptions {
        abstol,
        reltol,
        dt,
        maxiters,
        save_start: (output_when != "final"
            || (final_integral && integral_method == IntegralMethod::Sampled))
            && save_start,
        saveat: saveat_vec,
    };
    let result = py
        .detach(move || {
            solve_batch_ode(
                plan_ref,
                ode_solver,
                &y0_batch,
                trajectory_count,
                t0,
                t1,
                &options,
                execution_mode,
                rhs_options,
                output,
                output_when,
                output_indices.as_deref(),
                integral_weights.as_deref(),
                integral_method,
                &slot_indices,
                param_values.as_deref(),
                event,
                simd_lanes,
                parallel,
                threads,
            )
        })
        .map_err(PyValueError::new_err)?;
    let times = PyArray1::from_vec(py, result.times);
    let values: Py<PyAny> = match result.values {
        crate::ode::output::OdeOutputValues::Real(v) => {
            PyArray1::from_vec(py, v).into_any().unbind()
        }
        crate::ode::output::OdeOutputValues::Complex(v) => {
            PyArray1::from_vec(py, v).into_any().unbind()
        }
        crate::ode::output::OdeOutputValues::Full(v) => {
            PyArray1::from_vec(py, v).into_any().unbind()
        }
    };
    let d = PyDict::new(py);
    d.set_item("solver", solver)?;
    d.set_item("accepted_steps", result.stats.accepted_steps)?;
    d.set_item("rejected_steps", result.stats.rejected_steps)?;
    d.set_item("rhs_calls", result.stats.rhs_calls)?;
    d.set_item("reduced_trajectories", result.stats.reduced_trajectories)?;
    d.set_item("simd_groups", result.stats.simd_groups)?;
    let event_count = result
        .event_triggered
        .iter()
        .filter(|&&triggered| triggered)
        .count();
    d.set_item("event_triggered", result.stats.event_triggered)?;
    d.set_item("event_triggered_by_trajectory", result.event_triggered)?;
    d.set_item("event_times", result.event_times)?;
    d.set_item("event_count", event_count)?;
    Ok((times, values, result.width, result.time_count, d.unbind()))
}

#[pyfunction(signature = (plan, packed_rho0, t0, t1, abstol, reltol, dt, parameter_slot_indices, parameter_axes, parameter_axis_lengths, saveat = None, save_start = true, maxiters = 100000, mode = "expanded_sparse", solver = "dopri5", output = "populations", output_indices = None, output_when = "final", integral_weights = None, parallel = true, threads = None, stop_event = None, use_split_input_rhs = true, integral_method = "solver", density_reduction = "auto"))]
#[allow(clippy::too_many_arguments)]
pub fn solve_lindblad_grid_ode_py<'py>(
    py: Python<'py>,
    plan: PyRef<'py, PreparedLindbladPlan>,
    packed_rho0: PyReadonlyArray1<'py, f64>,
    t0: f64,
    t1: f64,
    abstol: f64,
    reltol: f64,
    dt: f64,
    parameter_slot_indices: Vec<usize>,
    parameter_axes: PyReadonlyArray1<'py, Complex64>,
    parameter_axis_lengths: Vec<usize>,
    saveat: Option<PyReadonlyArray1<'py, f64>>,
    save_start: bool,
    maxiters: usize,
    mode: &str,
    solver: &str,
    output: &str,
    output_indices: Option<Vec<(usize, usize)>>,
    output_when: &str,
    integral_weights: Option<Vec<(usize, f64)>>,
    parallel: bool,
    threads: Option<usize>,
    stop_event: Option<&Bound<'py, PyAny>>,
    use_split_input_rhs: bool,
    integral_method: &str,
    density_reduction: &str,
) -> PyResult<(
    Bound<'py, PyArray1<f64>>,
    Py<PyAny>,
    usize,
    usize,
    Py<PyDict>,
)> {
    use crate::lindblad::ode_batch::solve_grid_ode;
    let execution_mode = ExecutionMode::from_str(mode).map_err(PyValueError::new_err)?;
    let rhs_options = RhsOptions {
        use_split_input_rhs,
        density_reduction: super::rhs::DensityReduction::parse(density_reduction)
            .map_err(PyValueError::new_err)?,
    };
    let ode_solver = OdeSolver::from_str(solver).map_err(PyValueError::new_err)?;
    let integral_method =
        IntegralMethod::from_str(integral_method).map_err(PyValueError::new_err)?;
    let y0 = packed_rho0
        .as_slice()
        .map_err(PyValueError::new_err)?
        .to_vec();
    let axes = parameter_axes
        .as_slice()
        .map_err(PyValueError::new_err)?
        .to_vec();
    let mut saveat_vec = saveat
        .map(|a| a.as_slice().map(|s| s.to_vec()))
        .transpose()
        .map_err(PyValueError::new_err)?;
    let final_integral = output_when == "final"
        && matches!(
            output,
            "weighted_integral" | "photon_integral" | "excited_population"
        );
    if output_when == "final" && final_integral {
        if integral_method == IntegralMethod::Solver {
            saveat_vec = Some(vec![t1]);
        } else if let Some(times) = &mut saveat_vec {
            if !times.iter().any(|&time| time == t1) {
                times.push(t1);
            }
        }
    } else if output_when == "final" {
        saveat_vec = Some(vec![t1]);
    }
    let mut axis_offsets = Vec::with_capacity(parameter_axis_lengths.len());
    let mut off = 0usize;
    for &len in &parameter_axis_lengths {
        axis_offsets.push(off);
        off += len;
    }
    // The plan is immutable once prepared; borrow it across the detached solve
    // instead of deep-cloning it on every call.
    let plan_ref: &PreparedLindbladPlan = &plan;
    let event = parse_stop_event(stop_event, &plan)?;
    let options = crate::ode::OdeOptions {
        abstol,
        reltol,
        dt,
        maxiters,
        save_start: (output_when != "final"
            || (final_integral && integral_method == IntegralMethod::Sampled))
            && save_start,
        saveat: saveat_vec,
    };
    let result = py
        .detach(move || {
            solve_grid_ode(
                plan_ref,
                ode_solver,
                &y0,
                t0,
                t1,
                &options,
                execution_mode,
                rhs_options,
                output,
                output_when,
                output_indices.as_deref(),
                integral_weights.as_deref(),
                integral_method,
                &parameter_slot_indices,
                &axes,
                &axis_offsets,
                &parameter_axis_lengths,
                event,
                parallel,
                threads,
            )
        })
        .map_err(PyValueError::new_err)?;
    let times = PyArray1::from_vec(py, result.times);
    let values: Py<PyAny> = match result.values {
        crate::ode::output::OdeOutputValues::Real(v) => {
            PyArray1::from_vec(py, v).into_any().unbind()
        }
        crate::ode::output::OdeOutputValues::Complex(v) => {
            PyArray1::from_vec(py, v).into_any().unbind()
        }
        crate::ode::output::OdeOutputValues::Full(v) => {
            PyArray1::from_vec(py, v).into_any().unbind()
        }
    };
    let d = PyDict::new(py);
    d.set_item("solver", solver)?;
    d.set_item("accepted_steps", result.stats.accepted_steps)?;
    d.set_item("rejected_steps", result.stats.rejected_steps)?;
    d.set_item("rhs_calls", result.stats.rhs_calls)?;
    d.set_item("reduced_trajectories", result.stats.reduced_trajectories)?;
    let event_count = result
        .event_triggered
        .iter()
        .filter(|&&triggered| triggered)
        .count();
    d.set_item("event_triggered", result.stats.event_triggered)?;
    d.set_item("event_triggered_by_trajectory", result.event_triggered)?;
    d.set_item("event_times", result.event_times)?;
    d.set_item("event_count", event_count)?;
    Ok((times, values, result.width, result.time_count, d.unbind()))
}
