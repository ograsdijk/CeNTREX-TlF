use crate::lindblad::blas::BlasConfig;
use crate::lindblad::cpu_kernel::CpuKernel;
use crate::lindblad::eval::{
    eval_expression_into, eval_scalar_expression_into, scalar_value, CompiledExpression,
    Instruction, InstructionOp, RuntimeValue, ScalarCoefficientDag,
};
use crate::lindblad::layout::{PackedHermitianLayout, UpperTriLayout};
use num_complex::Complex64;
use numpy::{PyReadonlyArray1, PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::exceptions::{PyKeyError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyAnyMethods, PyDict, PyDictMethods, PyList};

#[derive(Clone, Debug)]
pub struct CompoundExpression {
    pub slot: usize,
    pub expression: CompiledExpression,
}

#[derive(Clone, Debug)]
pub struct ParameterGraph {
    pub slot_names: Vec<String>,
    pub base_values: Vec<RuntimeValue>,
    pub compounds: Vec<CompoundExpression>,
}

fn assign_runtime_value(dst: &mut RuntimeValue, src: &RuntimeValue) {
    match (dst, src) {
        (RuntimeValue::Tuple(dst), RuntimeValue::Tuple(src)) => dst.clone_from(src),
        (dst, src) => *dst = src.clone(),
    }
}

impl ParameterGraph {
    pub fn evaluate_into(
        &self,
        t: f64,
        slots: &mut Vec<RuntimeValue>,
        eval_stack: &mut Vec<RuntimeValue>,
        scalar_stack: &mut Vec<Complex64>,
    ) -> Result<(), String> {
        self.evaluate_with_overrides_into(t, &[], slots, eval_stack, scalar_stack)
    }

    pub fn evaluate_with_overrides_into(
        &self,
        t: f64,
        overrides: &[(usize, RuntimeValue)],
        slots: &mut Vec<RuntimeValue>,
        eval_stack: &mut Vec<RuntimeValue>,
        scalar_stack: &mut Vec<Complex64>,
    ) -> Result<(), String> {
        // Called on every RHS evaluation: refresh the base slots in place so
        // tuple-valued parameters reuse their buffers instead of reallocating.
        slots.resize(self.slot_names.len(), RuntimeValue::Scalar(Complex64::ZERO));
        for (slot, value) in slots.iter_mut().zip(self.base_values.iter()) {
            assign_runtime_value(slot, value);
        }
        for (slot, value) in overrides {
            if *slot >= self.base_values.len() {
                return Err(format!(
                    "parameter override slot {} is not a base parameter slot",
                    slot
                ));
            }
            assign_runtime_value(&mut slots[*slot], value);
        }
        for compound in &self.compounds {
            slots[compound.slot] = if compound.expression.scalar_only {
                RuntimeValue::Scalar(eval_scalar_expression_into(
                    &compound.expression,
                    slots.as_slice(),
                    t,
                    &[],
                    scalar_stack,
                )?)
            } else {
                eval_expression_into(&compound.expression, slots.as_slice(), t, &[], eval_stack)?
            };
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub struct HamiltonianEntry {
    pub i: usize,
    pub j: usize,
    pub expression: CompiledExpression,
}

#[derive(Clone, Debug)]
pub struct BasisTerm {
    pub i: usize,
    pub j: usize,
    pub value: Complex64,
}

#[derive(Clone, Debug)]
pub struct BasisRowSegment {
    pub row: usize,
    pub start_col: usize,
    pub values: Vec<Complex64>,
}

#[derive(Clone, Debug)]
pub struct DenseRowSegment {
    pub start_col: usize,
    pub coeff_indices: Vec<usize>,
    pub values: Vec<Vec<Complex64>>,
}

#[derive(Clone, Debug)]
pub struct DenseRowPlan {
    pub row: usize,
    pub segments: Vec<DenseRowSegment>,
}

#[derive(Clone, Debug)]
pub struct DecomposedHamiltonianCoefficient {
    pub expression: CompiledExpression,
    pub basis_terms: Vec<BasisTerm>,
    pub basis_row_segments: Vec<BasisRowSegment>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HamiltonianKind {
    Entrywise,
    Decomposed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DenseFillMode {
    Direct,
    UpperExpand,
}

#[derive(Clone, Debug)]
pub struct HamiltonianPlan {
    pub n: usize,
    pub temps: Vec<CompiledExpression>,
    pub entries: Vec<HamiltonianEntry>,
    pub kind: HamiltonianKind,
    pub dense_fill_mode: DenseFillMode,
    pub static_matrix: Vec<Complex64>,
    pub coefficients: Vec<DecomposedHamiltonianCoefficient>,
    pub row_plans: Vec<DenseRowPlan>,
    pub static_upper: Vec<Complex64>,
    pub upper_updates: Vec<Vec<(usize, Complex64)>>,
    pub coefficient_dag: Option<ScalarCoefficientDag>,
    pub prepared_hamiltonian_assembly: bool,
}

impl HamiltonianPlan {
    /// Bounds-check every index the fill/RHS paths use without checks.
    pub fn validate(&self, n_slots: usize) -> Result<(), String> {
        let n = self.n;
        let check_span = |row: usize, start_col: usize, len: usize, what: &str| {
            if row >= n || start_col.checked_add(len).map_or(true, |end| end > n) {
                Err(format!(
                    "{what} row {row}, columns {start_col}..{} out of range for n = {n}",
                    start_col.saturating_add(len)
                ))
            } else {
                Ok(())
            }
        };
        for (index, temp) in self.temps.iter().enumerate() {
            temp.validate(n_slots, index)?;
        }
        for entry in &self.entries {
            check_span(entry.i, entry.j, 1, "Hamiltonian entry")?;
            entry.expression.validate(n_slots, self.temps.len())?;
        }
        for coefficient in &self.coefficients {
            coefficient.expression.validate(n_slots, 0)?;
            for term in &coefficient.basis_terms {
                check_span(term.i, term.j, 1, "basis term")?;
            }
            for segment in &coefficient.basis_row_segments {
                check_span(
                    segment.row,
                    segment.start_col,
                    segment.values.len(),
                    "basis row segment",
                )?;
            }
        }
        for row_plan in &self.row_plans {
            for segment in &row_plan.segments {
                let width = segment
                    .values
                    .first()
                    .map(Vec::len)
                    .ok_or_else(|| "row plan segment has no coefficients".to_string())?;
                if segment.values.iter().any(|values| values.len() != width) {
                    return Err("row plan segment value rows have different lengths".to_string());
                }
                if let Some(&bad) = segment
                    .coeff_indices
                    .iter()
                    .find(|&&index| index >= self.coefficients.len())
                {
                    return Err(format!(
                        "row plan references coefficient {bad} of {}",
                        self.coefficients.len()
                    ));
                }
                check_span(row_plan.row, segment.start_col, width, "row plan segment")?;
            }
        }
        Ok(())
    }

    pub fn evaluate_decomposed_coefficients_into(
        &self,
        parameter_values: &[RuntimeValue],
        t: f64,
        eval_stack: &mut Vec<RuntimeValue>,
        scalar_stack: &mut Vec<Complex64>,
        out: &mut Vec<Complex64>,
    ) -> Result<(), String> {
        if self.kind != HamiltonianKind::Decomposed {
            return Err("expanded sparse RHS requires a decomposed Hamiltonian plan".to_string());
        }
        out.clear();
        out.reserve(self.coefficients.len());
        if let Some(dag) = &self.coefficient_dag {
            dag.evaluate_into(parameter_values, t, eval_stack, scalar_stack)?;
            out.extend((0..self.coefficients.len()).map(|i| dag.coefficient(i, eval_stack)));
            return Ok(());
        }
        for coefficient in &self.coefficients {
            let value = if coefficient.expression.scalar_only {
                eval_scalar_expression_into(
                    &coefficient.expression,
                    parameter_values,
                    t,
                    &[],
                    scalar_stack,
                )?
            } else {
                scalar_value(eval_expression_into(
                    &coefficient.expression,
                    parameter_values,
                    t,
                    &[],
                    eval_stack,
                )?)?
            };
            out.push(value);
        }
        Ok(())
    }

    /// Coefficients reached by any of `slots`, directly or through compound
    /// parameters. None unless all of them act only on the diagonal.
    pub fn diagonal_coefficients(
        &self,
        graph: &ParameterGraph,
        slots: &[usize],
    ) -> Option<Vec<usize>> {
        if self.kind != HamiltonianKind::Decomposed {
            return None;
        }
        let mut reached = vec![false; graph.slot_names.len()];
        for &slot in slots {
            *reached.get_mut(slot)? = true;
        }
        let uses = |e: &CompiledExpression, reached: &[bool]| {
            e.instructions
                .iter()
                .any(|i| i.op == InstructionOp::Slot && reached[i.index])
        };
        for compound in &graph.compounds {
            if uses(&compound.expression, &reached) {
                reached[compound.slot] = true;
            }
        }
        let mut found = Vec::new();
        for (index, c) in self.coefficients.iter().enumerate() {
            if !uses(&c.expression, &reached) {
                continue;
            }
            let diagonal = c.basis_terms.iter().all(|t| t.i == t.j)
                && c.basis_row_segments
                    .iter()
                    .all(|s| s.start_col == s.row && s.values.len() <= 1);
            if !diagonal {
                return None;
            }
            found.push(index);
        }
        Some(found)
    }

    /// Add the contribution of diagonal-only `coefficients` to `out`.
    pub fn add_diagonal(
        &self,
        coefficients: &[usize],
        parameter_values: &[RuntimeValue],
        t: f64,
        eval_stack: &mut Vec<RuntimeValue>,
        scalar_stack: &mut Vec<Complex64>,
        out: &mut [f64],
    ) -> Result<(), String> {
        for &index in coefficients {
            let c = &self.coefficients[index];
            let value = if c.expression.scalar_only {
                eval_scalar_expression_into(&c.expression, parameter_values, t, &[], scalar_stack)?
            } else {
                scalar_value(eval_expression_into(
                    &c.expression,
                    parameter_values,
                    t,
                    &[],
                    eval_stack,
                )?)?
            };
            // Row segments, when present, replace the term list.
            if c.basis_row_segments.is_empty() {
                for term in &c.basis_terms {
                    out[term.i] += (value * term.value).re;
                }
            } else {
                for segment in &c.basis_row_segments {
                    for &v in &segment.values {
                        out[segment.row] += (value * v).re;
                    }
                }
            }
        }
        Ok(())
    }

    fn coefficient_value(
        &self,
        index: usize,
        parameter_values: &[RuntimeValue],
        t: f64,
        dag_values: &[RuntimeValue],
        eval_stack: &mut Vec<RuntimeValue>,
        scalar_stack: &mut Vec<Complex64>,
    ) -> Result<Complex64, String> {
        if let Some(dag) = &self.coefficient_dag {
            return Ok(dag.coefficient(index, dag_values));
        }
        let expression = &self.coefficients[index].expression;
        if expression.scalar_only {
            eval_scalar_expression_into(expression, parameter_values, t, &[], scalar_stack)
        } else {
            scalar_value(eval_expression_into(
                expression,
                parameter_values,
                t,
                &[],
                eval_stack,
            )?)
        }
    }

    pub fn fill_into(
        &self,
        parameter_values: &[RuntimeValue],
        t: f64,
        temps: &mut Vec<RuntimeValue>,
        eval_stack: &mut Vec<RuntimeValue>,
        scalar_stack: &mut Vec<Complex64>,
        matrix: &mut [Complex64],
    ) -> Result<(), String> {
        if matrix.len() != self.n * self.n {
            return Err(format!(
                "expected {} Hamiltonian elements, got {}",
                self.n * self.n,
                matrix.len()
            ));
        }
        if self.kind == HamiltonianKind::Decomposed {
            if let Some(dag) = &self.coefficient_dag {
                dag.evaluate_into(parameter_values, t, temps, scalar_stack)?;
            }
            matrix.copy_from_slice(self.static_matrix.as_slice());
            let coeff_values = if !self.row_plans.is_empty() {
                let mut values = Vec::with_capacity(self.coefficients.len());
                for index in 0..self.coefficients.len() {
                    let value = self.coefficient_value(
                        index,
                        parameter_values,
                        t,
                        temps,
                        eval_stack,
                        scalar_stack,
                    )?;
                    values.push(value);
                }
                Some(values)
            } else {
                None
            };
            if let Some(coeff_values) = coeff_values.as_ref() {
                for row_plan in &self.row_plans {
                    let row_offset = row_plan.row * self.n;
                    for segment in &row_plan.segments {
                        for local_offset in 0..segment.values[0].len() {
                            let col = segment.start_col + local_offset;
                            let mut contribution = Complex64::ZERO;
                            for (coeff_pos, coeff_index) in segment.coeff_indices.iter().enumerate()
                            {
                                contribution += coeff_values[*coeff_index]
                                    * segment.values[coeff_pos][local_offset];
                            }
                            matrix[row_offset + col] += contribution;
                            if row_plan.row != col {
                                matrix[col * self.n + row_plan.row] += contribution.conj();
                            }
                        }
                    }
                }
                return Ok(());
            }
            for (index, coefficient) in self.coefficients.iter().enumerate() {
                let value = self.coefficient_value(
                    index,
                    parameter_values,
                    t,
                    temps,
                    eval_stack,
                    scalar_stack,
                )?;
                if !coefficient.basis_row_segments.is_empty() {
                    for segment in &coefficient.basis_row_segments {
                        let row_offset = segment.row * self.n;
                        for (offset, entry) in segment.values.iter().enumerate() {
                            let col = segment.start_col + offset;
                            let contribution = value * *entry;
                            matrix[row_offset + col] += contribution;
                            if segment.row != col {
                                matrix[col * self.n + segment.row] += contribution.conj();
                            }
                        }
                    }
                } else {
                    for basis_term in &coefficient.basis_terms {
                        let contribution = value * basis_term.value;
                        matrix[basis_term.i * self.n + basis_term.j] += contribution;
                        if basis_term.i != basis_term.j {
                            matrix[basis_term.j * self.n + basis_term.i] += contribution.conj();
                        }
                    }
                }
            }
            return Ok(());
        }
        matrix.fill(Complex64::ZERO);
        temps.clear();
        for temp in &self.temps {
            temps.push(if temp.scalar_only {
                RuntimeValue::Scalar(eval_scalar_expression_into(
                    temp,
                    parameter_values,
                    t,
                    temps.as_slice(),
                    scalar_stack,
                )?)
            } else {
                eval_expression_into(temp, parameter_values, t, temps.as_slice(), eval_stack)?
            });
        }
        for entry in &self.entries {
            let value = if entry.expression.scalar_only {
                eval_scalar_expression_into(
                    &entry.expression,
                    parameter_values,
                    t,
                    temps.as_slice(),
                    scalar_stack,
                )?
            } else {
                scalar_value(eval_expression_into(
                    &entry.expression,
                    parameter_values,
                    t,
                    temps.as_slice(),
                    eval_stack,
                )?)?
            };
            matrix[entry.i * self.n + entry.j] = value;
            if entry.i != entry.j {
                matrix[entry.j * self.n + entry.i] = value.conj();
            }
        }
        Ok(())
    }

    pub fn fill_upper_into(
        &self,
        parameter_values: &[RuntimeValue],
        t: f64,
        temps: &mut Vec<RuntimeValue>,
        eval_stack: &mut Vec<RuntimeValue>,
        scalar_stack: &mut Vec<Complex64>,
        upper_layout: &UpperTriLayout,
        upper: &mut [Complex64],
    ) -> Result<(), String> {
        if upper_layout.n != self.n {
            return Err(format!(
                "upper-triangle layout dimension {} does not match Hamiltonian dimension {}",
                upper_layout.n, self.n
            ));
        }
        if self.kind == HamiltonianKind::Decomposed {
            if !self.prepared_hamiltonian_assembly {
                upper_layout.clear(upper)?;
                if let Some(dag) = &self.coefficient_dag {
                    dag.evaluate_into(parameter_values, t, temps, scalar_stack)?;
                }
                for i in 0..self.n {
                    for j in i..self.n {
                        upper[upper_layout.index(i, j)?] = self.static_matrix[i * self.n + j];
                    }
                }
                for (index, coefficient) in self.coefficients.iter().enumerate() {
                    let value = self.coefficient_value(
                        index,
                        parameter_values,
                        t,
                        temps,
                        eval_stack,
                        scalar_stack,
                    )?;
                    if !coefficient.basis_row_segments.is_empty() {
                        for segment in &coefficient.basis_row_segments {
                            for (offset, entry) in segment.values.iter().enumerate() {
                                upper[upper_layout
                                    .index(segment.row, segment.start_col + offset)?] +=
                                    value * *entry;
                            }
                        }
                    } else {
                        for term in &coefficient.basis_terms {
                            upper[upper_layout.index(term.i, term.j)?] += value * term.value;
                        }
                    }
                }
                return Ok(());
            }
            if upper.len() != self.static_upper.len() {
                return Err("Hamiltonian upper-triangle buffer length mismatch".to_string());
            }
            if let Some(dag) = &self.coefficient_dag {
                dag.evaluate_into(parameter_values, t, temps, scalar_stack)?;
            }
            upper.copy_from_slice(&self.static_upper);
            for (index, updates) in self.upper_updates.iter().enumerate() {
                let value = self.coefficient_value(
                    index,
                    parameter_values,
                    t,
                    temps,
                    eval_stack,
                    scalar_stack,
                )?;
                for &(offset, multiplier) in updates {
                    upper[offset] += value * multiplier;
                }
            }
            return Ok(());
        }

        upper_layout.clear(upper)?;
        temps.clear();
        for temp in &self.temps {
            temps.push(if temp.scalar_only {
                RuntimeValue::Scalar(eval_scalar_expression_into(
                    temp,
                    parameter_values,
                    t,
                    temps.as_slice(),
                    scalar_stack,
                )?)
            } else {
                eval_expression_into(temp, parameter_values, t, temps.as_slice(), eval_stack)?
            });
        }
        for entry in &self.entries {
            let value = if entry.expression.scalar_only {
                eval_scalar_expression_into(
                    &entry.expression,
                    parameter_values,
                    t,
                    temps.as_slice(),
                    scalar_stack,
                )?
            } else {
                scalar_value(eval_expression_into(
                    &entry.expression,
                    parameter_values,
                    t,
                    temps.as_slice(),
                    eval_stack,
                )?)?
            };
            upper[upper_layout.index(entry.i, entry.j)?] = value;
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub struct HermitianSparsePattern {
    pub n: usize,
    pub nnz: usize,
    pub row_ptrs: Vec<usize>,
    pub col_indices: Vec<usize>,
    pub col_ptrs: Vec<usize>,
    pub row_indices_csc: Vec<usize>,
    pub csc_to_csr: Vec<usize>,
}

impl HermitianSparsePattern {
    pub fn from_hamiltonian_plan(plan: &HamiltonianPlan) -> Self {
        let n = plan.n;
        let mut mask = vec![false; n * n];

        if plan.kind == HamiltonianKind::Decomposed {
            for i in 0..n {
                for j in i..n {
                    if plan.static_matrix[i * n + j] != Complex64::ZERO {
                        mask[i * n + j] = true;
                    }
                }
            }
            for coeff in &plan.coefficients {
                if !coeff.basis_row_segments.is_empty() {
                    for seg in &coeff.basis_row_segments {
                        for (offset, _) in seg.values.iter().enumerate() {
                            let col = seg.start_col + offset;
                            let (r, c) = if seg.row <= col {
                                (seg.row, col)
                            } else {
                                (col, seg.row)
                            };
                            mask[r * n + c] = true;
                        }
                    }
                } else {
                    for bt in &coeff.basis_terms {
                        let (r, c) = if bt.i <= bt.j {
                            (bt.i, bt.j)
                        } else {
                            (bt.j, bt.i)
                        };
                        mask[r * n + c] = true;
                    }
                }
            }
        } else {
            for entry in &plan.entries {
                let (r, c) = if entry.i <= entry.j {
                    (entry.i, entry.j)
                } else {
                    (entry.j, entry.i)
                };
                mask[r * n + c] = true;
            }
        }

        let mut row_ptrs = Vec::with_capacity(n + 1);
        let mut col_indices = Vec::new();
        for i in 0..n {
            row_ptrs.push(col_indices.len());
            for j in i..n {
                if mask[i * n + j] {
                    col_indices.push(j);
                }
            }
        }
        row_ptrs.push(col_indices.len());
        let nnz = col_indices.len();

        let mut col_ptrs = vec![0usize; n + 1];
        let mut row_indices_csc = Vec::with_capacity(nnz);
        let mut csc_to_csr = Vec::with_capacity(nnz);

        let mut counts = vec![0usize; n];
        for i in 0..n {
            for ptr in row_ptrs[i]..row_ptrs[i + 1] {
                let j = col_indices[ptr];
                if j > i {
                    counts[j] += 1;
                }
            }
        }
        let mut offset = 0usize;
        for j in 0..n {
            col_ptrs[j] = offset;
            offset += counts[j];
        }
        col_ptrs[n] = offset;

        row_indices_csc.resize(offset, 0);
        csc_to_csr.resize(offset, 0);
        let mut write_pos = col_ptrs.clone();
        for i in 0..n {
            for ptr in row_ptrs[i]..row_ptrs[i + 1] {
                let j = col_indices[ptr];
                if j > i {
                    let pos = write_pos[j];
                    row_indices_csc[pos] = i;
                    csc_to_csr[pos] = ptr;
                    write_pos[j] += 1;
                }
            }
        }

        Self {
            n,
            nnz,
            row_ptrs,
            col_indices,
            col_ptrs,
            row_indices_csc,
            csc_to_csr,
        }
    }
}

#[derive(Clone, Debug)]
pub struct IncomingTransfer {
    pub source: usize,
    pub rate: f64,
}

#[derive(Clone, Debug)]
pub struct ExpandedSparseTerm {
    pub input: usize,
    pub coeff_index: Option<usize>,
    pub factor: Complex64,
    pub coeff_conj: bool,
    pub input_conj: bool,
}

#[derive(Clone, Debug)]
pub struct ExpandedSparseRhsPlan {
    pub output_ptrs: Vec<usize>,
    pub terms: Vec<ExpandedSparseTerm>,
}

#[pyclass(module = "centrex_tlf.centrex_tlf_rust")]
#[derive(Clone)]
pub struct PreparedLindbladPlan {
    pub cpu_kernel: CpuKernel,
    pub cpu_kernel_requested: String,
    pub layout: PackedHermitianLayout,
    pub parameter_graph: ParameterGraph,
    pub hamiltonian_plan: HamiltonianPlan,
    pub dense_c_array: Vec<Complex64>,
    pub dense_cdagger_c: Vec<Complex64>,
    pub n_collapse: usize,
    pub source_decay_rates: Vec<f64>,
    pub incoming_transfers_by_target: Vec<Vec<IncomingTransfer>>,
    pub expanded_rhs_plan: Option<ExpandedSparseRhsPlan>,
    pub blas_config: Option<BlasConfig>,
    pub hamiltonian_sparse_pattern: HermitianSparsePattern,
    pub is_time_dependent: bool,
    pub dynamic_hamiltonian_coefficients: Vec<bool>,
}

#[pymethods]
impl PreparedLindbladPlan {
    #[getter(cpu_kernel)]
    fn requested_cpu_kernel(&self) -> &str {
        &self.cpu_kernel_requested
    }
    #[getter]
    fn resolved_cpu_kernel(&self) -> &str {
        self.cpu_kernel.as_str()
    }
}

impl PreparedLindbladPlan {
    pub fn n_states(&self) -> usize {
        self.layout.n
    }

    pub fn evaluate_hamiltonian(&self, t: f64) -> Result<Vec<Complex64>, String> {
        let mut parameter_values = Vec::new();
        let mut temps = Vec::new();
        let mut eval_stack = Vec::new();
        let mut scalar_stack = Vec::new();
        let mut matrix = vec![Complex64::ZERO; self.n_states() * self.n_states()];
        self.evaluate_hamiltonian_into(
            t,
            &mut parameter_values,
            &mut temps,
            &mut eval_stack,
            &mut scalar_stack,
            matrix.as_mut_slice(),
        )?;
        Ok(matrix)
    }

    pub fn evaluate_hamiltonian_into(
        &self,
        t: f64,
        parameter_values: &mut Vec<RuntimeValue>,
        temps: &mut Vec<RuntimeValue>,
        eval_stack: &mut Vec<RuntimeValue>,
        scalar_stack: &mut Vec<Complex64>,
        matrix: &mut [Complex64],
    ) -> Result<(), String> {
        self.parameter_graph
            .evaluate_into(t, parameter_values, eval_stack, scalar_stack)?;
        self.hamiltonian_plan.fill_into(
            parameter_values.as_slice(),
            t,
            temps,
            eval_stack,
            scalar_stack,
            matrix,
        )
    }
}

fn required_item<'py>(dict: &Bound<'py, PyDict>, key: &str) -> PyResult<Bound<'py, PyAny>> {
    dict.get_item(key)?
        .ok_or_else(|| PyErr::new::<PyKeyError, _>(format!("missing key {:?}", key)))
}

fn parse_runtime_value(obj: &Bound<'_, PyAny>) -> PyResult<RuntimeValue> {
    let dict: &Bound<'_, PyDict> = obj.cast()?;
    let kind: String = required_item(dict, "kind")?.extract()?;
    match kind.as_str() {
        "scalar" => Ok(RuntimeValue::Scalar(Complex64::new(
            required_item(dict, "re")?.extract()?,
            required_item(dict, "im")?.extract()?,
        ))),
        "tuple" => {
            let items_any = required_item(dict, "items")?;
            let items: &Bound<'_, PyList> = items_any.cast()?;
            let mut values = Vec::with_capacity(items.len());
            for item in items.iter() {
                match parse_runtime_value(&item)? {
                    RuntimeValue::Scalar(value) => values.push(value),
                    RuntimeValue::Tuple(_) => {
                        return Err(PyErr::new::<PyTypeError, _>(
                            "nested tuple runtime values are not supported",
                        ))
                    }
                }
            }
            Ok(RuntimeValue::Tuple(values))
        }
        _ => Err(PyErr::new::<PyValueError, _>(format!(
            "unknown runtime value kind {kind}"
        ))),
    }
}

fn parse_instruction(obj: &Bound<'_, PyAny>) -> PyResult<Instruction> {
    let dict: &Bound<'_, PyDict> = obj.cast()?;
    let op = InstructionOp::from_i64(required_item(dict, "op")?.extract()?)
        .map_err(PyValueError::new_err)?;
    let index = match dict.get_item("index")? {
        Some(value) => value.extract()?,
        None => 0_usize,
    };
    let argc = match dict.get_item("argc")? {
        Some(value) => value.extract()?,
        None => 0_usize,
    };
    let function = match dict.get_item("function")? {
        Some(value) => value.extract()?,
        None => 0_i64,
    };
    let re = match dict.get_item("re")? {
        Some(value) => value.extract()?,
        None => 0.0_f64,
    };
    let im = match dict.get_item("im")? {
        Some(value) => value.extract()?,
        None => 0.0_f64,
    };
    Ok(Instruction {
        op,
        index,
        argc,
        function,
        value: Complex64::new(re, im),
    })
}

pub fn parse_expression(obj: &Bound<'_, PyAny>) -> PyResult<CompiledExpression> {
    let dict: &Bound<'_, PyDict> = obj.cast()?;
    let instructions_any = required_item(dict, "instructions")?;
    let instructions_list: &Bound<'_, PyList> = instructions_any.cast()?;
    let mut instructions = Vec::with_capacity(instructions_list.len());
    for instruction in instructions_list.iter() {
        instructions.push(parse_instruction(&instruction)?);
    }
    Ok(CompiledExpression {
        instructions,
        scalar_only: dict
            .get_item("scalar_only")?
            .map(|value| value.extract())
            .transpose()?
            .unwrap_or(false),
        output_is_tuple: dict
            .get_item("output_is_tuple")?
            .map(|value| value.extract())
            .transpose()?
            .unwrap_or(false),
    })
}

pub fn parse_parameter_graph(obj: &Bound<'_, PyAny>) -> PyResult<ParameterGraph> {
    let dict: &Bound<'_, PyDict> = obj.cast()?;
    let slot_names: Vec<String> = required_item(dict, "slot_names")?.extract()?;

    let base_values_any = required_item(dict, "base_values")?;
    let base_values_list: &Bound<'_, PyList> = base_values_any.cast()?;
    let mut base_values = Vec::with_capacity(base_values_list.len());
    for value in base_values_list.iter() {
        base_values.push(parse_runtime_value(&value)?);
    }

    let compounds_any = required_item(dict, "compounds")?;
    let compounds_list: &Bound<'_, PyList> = compounds_any.cast()?;
    let mut compounds = Vec::with_capacity(compounds_list.len());
    for compound in compounds_list.iter() {
        let compound_dict: &Bound<'_, PyDict> = compound.cast()?;
        compounds.push(CompoundExpression {
            slot: required_item(compound_dict, "slot")?.extract()?,
            expression: parse_expression(&required_item(compound_dict, "expression")?)?,
        });
    }

    let n_slots = slot_names.len();
    if base_values.len() > n_slots {
        return Err(PyValueError::new_err(
            "parameter graph has more base values than slots",
        ));
    }
    for compound in &compounds {
        if compound.slot >= n_slots || compound.slot < base_values.len() {
            return Err(PyValueError::new_err(format!(
                "compound parameter slot {} is not a compound slot",
                compound.slot
            )));
        }
        compound
            .expression
            .validate(n_slots, 0)
            .map_err(PyValueError::new_err)?;
    }

    Ok(ParameterGraph {
        slot_names,
        base_values,
        compounds,
    })
}

fn parse_hamiltonian_plan(obj: &Bound<'_, PyAny>) -> PyResult<HamiltonianPlan> {
    let dict: &Bound<'_, PyDict> = obj.cast()?;
    let n: usize = required_item(dict, "n")?.extract()?;
    let kind_str: String = dict
        .get_item("kind")?
        .map(|value| value.extract())
        .transpose()?
        .unwrap_or_else(|| "entrywise".to_string());
    let kind = match kind_str.as_str() {
        "decomposed" => HamiltonianKind::Decomposed,
        "entrywise" => HamiltonianKind::Entrywise,
        other => {
            return Err(PyErr::new::<PyValueError, _>(format!(
                "unknown hamiltonian kind: {other}"
            )))
        }
    };

    if kind == HamiltonianKind::Decomposed {
        let static_matrix_any = required_item(dict, "static_matrix")?;
        let static_matrix: PyReadonlyArrayDyn<'_, Complex64> = static_matrix_any.extract()?;
        let static_values = static_matrix
            .as_slice()
            .map_err(PyValueError::new_err)?
            .to_vec();
        let coefficients_any = required_item(dict, "coefficients")?;
        let coefficients_list: &Bound<'_, PyList> = coefficients_any.cast()?;
        let mut coefficients = Vec::with_capacity(coefficients_list.len());
        for coefficient in coefficients_list.iter() {
            let coefficient_dict: &Bound<'_, PyDict> = coefficient.cast()?;
            let basis_terms_any = required_item(coefficient_dict, "basis_terms")?;
            let basis_terms_list: &Bound<'_, PyList> = basis_terms_any.cast()?;
            let mut basis_terms = Vec::with_capacity(basis_terms_list.len());
            for term in basis_terms_list.iter() {
                let term_dict: &Bound<'_, PyDict> = term.cast()?;
                basis_terms.push(BasisTerm {
                    i: required_item(term_dict, "i")?.extract()?,
                    j: required_item(term_dict, "j")?.extract()?,
                    value: Complex64::new(
                        required_item(term_dict, "re")?.extract()?,
                        required_item(term_dict, "im")?.extract()?,
                    ),
                });
            }
            let basis_row_segments = match coefficient_dict.get_item("basis_row_segments")? {
                Some(value) => {
                    let segment_list: &Bound<'_, PyList> = value.cast()?;
                    let mut segments = Vec::with_capacity(segment_list.len());
                    for segment in segment_list.iter() {
                        let segment_dict: &Bound<'_, PyDict> = segment.cast()?;
                        let values_re: Vec<f64> =
                            required_item(segment_dict, "values_re")?.extract()?;
                        let values_im: Vec<f64> =
                            required_item(segment_dict, "values_im")?.extract()?;
                        if values_re.len() != values_im.len() {
                            return Err(PyErr::new::<PyValueError, _>(
                                "basis_row_segments values_re and values_im must match",
                            ));
                        }
                        let mut values = Vec::with_capacity(values_re.len());
                        for (re, im) in values_re.into_iter().zip(values_im.into_iter()) {
                            values.push(Complex64::new(re, im));
                        }
                        segments.push(BasisRowSegment {
                            row: required_item(segment_dict, "row")?.extract()?,
                            start_col: required_item(segment_dict, "start_col")?.extract()?,
                            values,
                        });
                    }
                    segments
                }
                None => Vec::new(),
            };
            coefficients.push(DecomposedHamiltonianCoefficient {
                expression: parse_expression(&required_item(coefficient_dict, "expression")?)?,
                basis_terms,
                basis_row_segments,
            });
        }
        if static_values.len() != n * n {
            return Err(PyValueError::new_err(
                "static Hamiltonian dimension mismatch",
            ));
        }
        let prepared_hamiltonian_assembly = dict
            .get_item("prepared_hamiltonian_assembly")?
            .map(|value| value.extract::<bool>())
            .transpose()?
            .unwrap_or(true);
        let shared_coefficient_dag = dict
            .get_item("shared_coefficient_dag")?
            .map(|value| value.extract::<bool>())
            .transpose()?
            .unwrap_or(true);
        let mut static_upper = Vec::new();
        let mut upper_updates = Vec::new();
        if prepared_hamiltonian_assembly {
            let upper_layout = UpperTriLayout::new(n).map_err(PyValueError::new_err)?;
            static_upper.reserve(upper_layout.len());
            for i in 0..n {
                for j in i..n {
                    static_upper.push(static_values[i * n + j]);
                }
            }
            upper_updates.reserve(coefficients.len());
            for coefficient in &coefficients {
                let mut updates = Vec::new();
                if !coefficient.basis_row_segments.is_empty() {
                    for segment in &coefficient.basis_row_segments {
                        for (offset, &value) in segment.values.iter().enumerate() {
                            let col = segment.start_col.checked_add(offset).ok_or_else(|| {
                                PyValueError::new_err("basis column index overflow")
                            })?;
                            updates.push((
                                upper_layout
                                    .index(segment.row, col)
                                    .map_err(PyValueError::new_err)?,
                                value,
                            ));
                        }
                    }
                } else {
                    for term in &coefficient.basis_terms {
                        updates.push((
                            upper_layout
                                .index(term.i, term.j)
                                .map_err(PyValueError::new_err)?,
                            term.value,
                        ));
                    }
                }
                upper_updates.push(updates);
            }
        }
        let coefficient_dag = if shared_coefficient_dag {
            ScalarCoefficientDag::prepare(
                coefficients
                    .iter()
                    .map(|coefficient| &coefficient.expression),
            )
        } else {
            None
        };
        return Ok(HamiltonianPlan {
            n,
            temps: Vec::new(),
            entries: Vec::new(),
            kind,
            dense_fill_mode: {
                let s: String = dict
                    .get_item("dense_fill_mode")?
                    .map(|value| value.extract())
                    .transpose()?
                    .unwrap_or_else(|| "direct".to_string());
                match s.as_str() {
                    "upper_expand" => DenseFillMode::UpperExpand,
                    _ => DenseFillMode::Direct,
                }
            },
            static_matrix: static_values,
            static_upper,
            upper_updates,
            coefficient_dag,
            prepared_hamiltonian_assembly,
            coefficients,
            row_plans: {
                let row_plans = match dict.get_item("row_plans")? {
                    Some(value) => {
                        let row_plan_list: &Bound<'_, PyList> = value.cast()?;
                        let mut row_plans = Vec::with_capacity(row_plan_list.len());
                        for row_plan in row_plan_list.iter() {
                            let row_plan_dict: &Bound<'_, PyDict> = row_plan.cast()?;
                            let segments_any = required_item(row_plan_dict, "segments")?;
                            let segments_list: &Bound<'_, PyList> = segments_any.cast()?;
                            let mut segments = Vec::with_capacity(segments_list.len());
                            for segment in segments_list.iter() {
                                let segment_dict: &Bound<'_, PyDict> = segment.cast()?;
                                let coeff_indices: Vec<usize> =
                                    required_item(segment_dict, "coeff_indices")?.extract()?;
                                let values_re: Vec<Vec<f64>> =
                                    required_item(segment_dict, "values_re")?.extract()?;
                                let values_im: Vec<Vec<f64>> =
                                    required_item(segment_dict, "values_im")?.extract()?;
                                if values_re.len() != values_im.len()
                                    || values_re.len() != coeff_indices.len()
                                {
                                    return Err(PyErr::new::<PyValueError, _>(
                                        "row_plans values must align with coeff_indices",
                                    ));
                                }
                                let mut values = Vec::with_capacity(values_re.len());
                                for (row_re, row_im) in
                                    values_re.into_iter().zip(values_im.into_iter())
                                {
                                    if row_re.len() != row_im.len() {
                                        return Err(PyErr::new::<PyValueError, _>(
                                            "row_plans value rows must have matching real/imag lengths",
                                        ));
                                    }
                                    let mut entry_values = Vec::with_capacity(row_re.len());
                                    for (re, im) in row_re.into_iter().zip(row_im.into_iter()) {
                                        entry_values.push(Complex64::new(re, im));
                                    }
                                    values.push(entry_values);
                                }
                                segments.push(DenseRowSegment {
                                    start_col: required_item(segment_dict, "start_col")?
                                        .extract()?,
                                    coeff_indices,
                                    values,
                                });
                            }
                            row_plans.push(DenseRowPlan {
                                row: required_item(row_plan_dict, "row")?.extract()?,
                                segments,
                            });
                        }
                        row_plans
                    }
                    None => Vec::new(),
                };
                row_plans
            },
        });
    }

    let temps_any = required_item(dict, "temps")?;
    let temps_list: &Bound<'_, PyList> = temps_any.cast()?;
    let mut temps = Vec::with_capacity(temps_list.len());
    for temp in temps_list.iter() {
        temps.push(parse_expression(&temp)?);
    }

    let entries_any = required_item(dict, "entries")?;
    let entries_list: &Bound<'_, PyList> = entries_any.cast()?;
    let mut entries = Vec::with_capacity(entries_list.len());
    for entry in entries_list.iter() {
        let entry_dict: &Bound<'_, PyDict> = entry.cast()?;
        entries.push(HamiltonianEntry {
            i: required_item(entry_dict, "i")?.extract()?,
            j: required_item(entry_dict, "j")?.extract()?,
            expression: parse_expression(&required_item(entry_dict, "expression")?)?,
        });
    }

    Ok(HamiltonianPlan {
        n,
        temps,
        entries,
        kind,
        dense_fill_mode: {
            let s: String = dict
                .get_item("dense_fill_mode")?
                .map(|value| value.extract())
                .transpose()?
                .unwrap_or_else(|| "direct".to_string());
            match s.as_str() {
                "upper_expand" => DenseFillMode::UpperExpand,
                _ => DenseFillMode::Direct,
            }
        },
        static_matrix: vec![Complex64::ZERO; n * n],
        coefficients: Vec::new(),
        row_plans: Vec::new(),
        static_upper: Vec::new(),
        upper_updates: Vec::new(),
        coefficient_dag: None,
        prepared_hamiltonian_assembly: false,
    })
}

fn parse_blas_config(obj: &Bound<'_, PyAny>) -> PyResult<BlasConfig> {
    let dict: &Bound<'_, PyDict> = obj.cast()?;
    Ok(BlasConfig {
        library_path: required_item(dict, "library_path")?.extract()?,
        zher2k_symbol: required_item(dict, "zher2k_symbol")?.extract()?,
    })
}

fn parse_expanded_sparse_rhs_plan(
    obj: &Bound<'_, PyAny>,
    n_states: usize,
    coefficient_count: usize,
) -> PyResult<ExpandedSparseRhsPlan> {
    let dict: &Bound<'_, PyDict> = obj.cast()?;
    let kind: String = required_item(dict, "kind")?.extract()?;
    if kind != "expanded_sparse" {
        return Err(PyErr::new::<PyValueError, _>(format!(
            "unknown expanded RHS plan kind: {kind}"
        )));
    }
    let n: usize = required_item(dict, "n")?.extract()?;
    if n != n_states {
        return Err(PyErr::new::<PyValueError, _>(format!(
            "expanded RHS dimension {n} does not match n_states {n_states}"
        )));
    }
    let upper_len = n * (n + 1) / 2;
    let output_ptrs: Vec<usize> = required_item(dict, "output_ptrs")?.extract()?;
    let input_indices: Vec<usize> = required_item(dict, "input_indices")?.extract()?;
    let coeff_indices: Vec<i64> = required_item(dict, "coeff_indices")?.extract()?;
    let coeff_conj: Vec<bool> = required_item(dict, "coeff_conj")?.extract()?;
    let input_conj: Vec<bool> = required_item(dict, "input_conj")?.extract()?;
    let factors_re: Vec<f64> = required_item(dict, "factors_re")?.extract()?;
    let factors_im: Vec<f64> = required_item(dict, "factors_im")?.extract()?;
    let term_count = input_indices.len();
    if output_ptrs.len() != upper_len + 1 {
        return Err(PyErr::new::<PyValueError, _>(format!(
            "expanded RHS output_ptrs must have length {}, got {}",
            upper_len + 1,
            output_ptrs.len()
        )));
    }
    if output_ptrs.first().copied() != Some(0) || output_ptrs.last().copied() != Some(term_count) {
        return Err(PyErr::new::<PyValueError, _>(
            "expanded RHS output_ptrs must start at 0 and end at term count",
        ));
    }
    if output_ptrs.windows(2).any(|pair| pair[0] > pair[1]) {
        return Err(PyErr::new::<PyValueError, _>(
            "expanded RHS output_ptrs must be monotonic",
        ));
    }
    if coeff_indices.len() != term_count
        || coeff_conj.len() != term_count
        || input_conj.len() != term_count
        || factors_re.len() != term_count
        || factors_im.len() != term_count
    {
        return Err(PyErr::new::<PyValueError, _>(
            "expanded RHS term arrays must have matching lengths",
        ));
    }

    let mut terms = Vec::with_capacity(term_count);
    for idx in 0..term_count {
        let input = input_indices[idx];
        if input >= upper_len {
            return Err(PyErr::new::<PyValueError, _>(format!(
                "expanded RHS input index {input} out of bounds for upper length {upper_len}"
            )));
        }
        let coeff_index = if coeff_indices[idx] < 0 {
            None
        } else {
            let coeff_index = coeff_indices[idx] as usize;
            if coeff_index >= coefficient_count {
                return Err(PyErr::new::<PyValueError, _>(format!(
                    "expanded RHS coefficient index {coeff_index} out of bounds for {coefficient_count} coefficients"
                )));
            }
            Some(coeff_index)
        };
        terms.push(ExpandedSparseTerm {
            input,
            coeff_index,
            factor: Complex64::new(factors_re[idx], factors_im[idx]),
            coeff_conj: coeff_conj[idx],
            input_conj: input_conj[idx],
        });
    }

    Ok(ExpandedSparseRhsPlan { output_ptrs, terms })
}

pub fn parse_plan_payload(payload: &Bound<'_, PyAny>) -> PyResult<PreparedLindbladPlan> {
    let dict: &Bound<'_, PyDict> = payload.cast()?;
    let cpu_kernel_requested: String = dict
        .get_item("cpu_kernel")?
        .map(|v| v.extract())
        .transpose()?
        .unwrap_or_else(|| "auto".to_string());
    let cpu_kernel = CpuKernel::resolve(&cpu_kernel_requested).map_err(PyValueError::new_err)?;
    let n_states: usize = required_item(dict, "n_states")?.extract()?;
    let layout = PackedHermitianLayout::new(n_states).map_err(PyValueError::new_err)?;

    let parameter_graph = parse_parameter_graph(&required_item(dict, "parameter_graph")?)?;
    let hamiltonian_plan = parse_hamiltonian_plan(&required_item(dict, "hamiltonian_plan")?)?;
    if hamiltonian_plan.n != n_states {
        return Err(PyValueError::new_err(
            "Hamiltonian dimension does not match n_states",
        ));
    }
    hamiltonian_plan
        .validate(parameter_graph.slot_names.len())
        .map_err(PyValueError::new_err)?;

    let source_decay_array: PyReadonlyArray1<'_, f64> =
        required_item(dict, "source_decay_rates")?.extract()?;
    let source_decay_rates = source_decay_array
        .as_slice()
        .map_err(PyValueError::new_err)?
        .to_vec();

    let dense_c_array_any = required_item(dict, "dense_c_array")?;
    let dense_c_array: PyReadonlyArrayDyn<'_, Complex64> = dense_c_array_any.extract()?;
    let dense_shape = dense_c_array.shape().to_vec();
    if dense_shape.len() != 3 || dense_shape[1] != n_states || dense_shape[2] != n_states {
        return Err(PyErr::new::<PyValueError, _>(format!(
            "dense_c_array must have shape (n_collapse, {n_states}, {n_states})"
        )));
    }
    let dense_values = dense_c_array
        .as_slice()
        .map_err(PyValueError::new_err)?
        .to_vec();

    let n_collapse_count = dense_shape[0];
    if source_decay_rates.len() != n_states {
        return Err(PyValueError::new_err(
            "source_decay_rates length must match n_states",
        ));
    }
    let collapse_size = n_states * n_states;
    let zero = Complex64::ZERO;
    let mut dense_cdagger_c = vec![zero; n_collapse_count * collapse_size];
    for collapse_idx in 0..n_collapse_count {
        let base = collapse_idx * collapse_size;
        let c = &dense_values[base..(base + collapse_size)];
        let cdc = &mut dense_cdagger_c[base..(base + collapse_size)];
        for i in 0..n_states {
            for j in 0..n_states {
                let mut value = zero;
                for alpha in 0..n_states {
                    value += c[alpha * n_states + i].conj() * c[alpha * n_states + j];
                }
                cdc[i * n_states + j] = value;
            }
        }
    }

    let incoming_by_target_any = required_item(dict, "incoming_transfers_by_target")?;
    let incoming_by_target_list: &Bound<'_, PyList> = incoming_by_target_any.cast()?;
    let mut incoming_transfers_by_target = Vec::with_capacity(incoming_by_target_list.len());
    for target_entries in incoming_by_target_list.iter() {
        let target_list: &Bound<'_, PyList> = target_entries.cast()?;
        let mut transfers = Vec::with_capacity(target_list.len());
        for entry in target_list.iter() {
            let entry_dict: &Bound<'_, PyDict> = entry.cast()?;
            transfers.push(IncomingTransfer {
                source: required_item(entry_dict, "source")?.extract()?,
                rate: required_item(entry_dict, "rate")?.extract()?,
            });
        }
        incoming_transfers_by_target.push(transfers);
    }
    if incoming_transfers_by_target.len() != n_states
        || incoming_transfers_by_target
            .iter()
            .flatten()
            .any(|transfer| transfer.source >= n_states)
    {
        return Err(PyValueError::new_err(
            "invalid incoming decay transfer dimensions or source index",
        ));
    }

    let expanded_rhs_plan = match dict.get_item("expanded_rhs_plan")? {
        Some(value) if !value.is_none() => Some(parse_expanded_sparse_rhs_plan(
            &value,
            n_states,
            hamiltonian_plan.coefficients.len(),
        )?),
        _ => None,
    };

    let blas_config = match dict.get_item("blas_config")? {
        Some(value) if !value.is_none() => Some(parse_blas_config(&value)?),
        _ => None,
    };

    let hamiltonian_sparse_pattern =
        HermitianSparsePattern::from_hamiltonian_plan(&hamiltonian_plan);

    let expr_uses_time = |expr: &CompiledExpression| -> bool {
        expr.instructions
            .iter()
            .any(|instr| instr.op == InstructionOp::Time)
    };
    let mut dynamic_parameter_slots = vec![false; parameter_graph.slot_names.len()];
    for compound in &parameter_graph.compounds {
        let dynamic = expr_uses_time(&compound.expression)
            || compound.expression.instructions.iter().any(|instr| {
                instr.op == InstructionOp::Slot
                    && dynamic_parameter_slots
                        .get(instr.index)
                        .copied()
                        .unwrap_or(false)
            });
        if let Some(slot) = dynamic_parameter_slots.get_mut(compound.slot) {
            *slot = dynamic;
        }
    }
    let expression_is_dynamic = |expr: &CompiledExpression| -> bool {
        expr_uses_time(expr)
            || expr.instructions.iter().any(|instr| {
                instr.op == InstructionOp::Slot
                    && dynamic_parameter_slots
                        .get(instr.index)
                        .copied()
                        .unwrap_or(false)
            })
    };
    let dynamic_hamiltonian_coefficients = if hamiltonian_plan.kind == HamiltonianKind::Decomposed {
        hamiltonian_plan
            .coefficients
            .iter()
            .map(|coefficient| expression_is_dynamic(&coefficient.expression))
            .collect()
    } else {
        Vec::new()
    };
    let is_time_dependent = {
        let params_use_time = parameter_graph
            .compounds
            .iter()
            .any(|c| expr_uses_time(&c.expression));
        let ham_uses_time = if hamiltonian_plan.kind == HamiltonianKind::Decomposed {
            hamiltonian_plan
                .coefficients
                .iter()
                .any(|c| expr_uses_time(&c.expression))
        } else {
            hamiltonian_plan.temps.iter().any(|t| expr_uses_time(t))
                || hamiltonian_plan
                    .entries
                    .iter()
                    .any(|e| expr_uses_time(&e.expression))
        };
        params_use_time || ham_uses_time
    };

    Ok(PreparedLindbladPlan {
        cpu_kernel,
        cpu_kernel_requested,
        layout,
        parameter_graph,
        hamiltonian_plan,
        dense_c_array: dense_values,
        dense_cdagger_c,
        n_collapse: n_collapse_count,
        source_decay_rates,
        incoming_transfers_by_target,
        expanded_rhs_plan,
        blas_config,
        hamiltonian_sparse_pattern,
        is_time_dependent,
        dynamic_hamiltonian_coefficients,
    })
}
