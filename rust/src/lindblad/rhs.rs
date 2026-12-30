use crate::lindblad::blas::commutator_her2k;
use crate::lindblad::eval::RuntimeValue;
use crate::lindblad::layout::UpperTriLayout;
use crate::lindblad::plan::{ExpandedSparseRhsPlan, HermitianSparsePattern, PreparedLindbladPlan};
use num_complex::Complex64;
use std::collections::BTreeMap;
use std::time::Instant;

const NO_PACKED_IMAG_INDEX: usize = usize::MAX;
// The partitioned layout removes coefficient indirection for compact systems, but its four
// per-output streams lose cache locality once the packed upper triangle becomes large. Retained
// q1/r2 benchmarks put the crossover between 38 and 64 states.
const PARTITIONED_PACKED_MAX_STATES: usize = 40;

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum ExecutionMode {
    ReferenceDense,
    StructuredBlas,
    StructuredUpper,
    ExperimentalStructuredSparseDense,
    ExperimentalStructuredSparseDenseDiag,
    ExperimentalStructuredSparseDenseSoa,
    ExperimentalStructuredSparseDenseSingleUnpack,
    ExperimentalStructuredSparseDenseDiagSoa,
    ExperimentalStructuredSparseDenseDiagSingleUnpack,
    ExperimentalStructuredSparseDenseSoaSingleUnpack,
    ExperimentalStructuredSparseDenseDiagSoaSingleUnpack,
    ExpandedSparse,
    ExperimentalExpandedSparseBaselinePacked,
    ExperimentalExpandedSparseCurrentSplitInputs,
    ExperimentalExpandedSparseSplitCoefficients,
    ExperimentalExpandedSparseSplitInputs,
    ExperimentalExpandedSparsePrecomputedInputs,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum DensityReduction {
    Auto,
    Off,
    On,
}

impl DensityReduction {
    pub fn parse(value: &str) -> Result<Self, String> {
        match value {
            "auto" => Ok(Self::Auto),
            "on" => Ok(Self::On),
            "off" => Ok(Self::Off),
            _ => Err("density_reduction must be auto, on or off".into()),
        }
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct RhsOptions {
    pub density_reduction: DensityReduction,
    pub use_split_input_rhs: bool,
}

impl Default for RhsOptions {
    fn default() -> Self {
        Self {
            use_split_input_rhs: true,
            density_reduction: DensityReduction::Off,
        }
    }
}

impl ExecutionMode {
    pub fn from_str(value: &str) -> Result<Self, String> {
        match value {
            "reference" => Ok(Self::ReferenceDense),
            "structured" => Ok(Self::StructuredBlas),
            "structured_upper" => Ok(Self::StructuredUpper),
            "experimental_structured_sparse_dense" => Ok(Self::ExperimentalStructuredSparseDense),
            "experimental_structured_sparse_dense_diag" => {
                Ok(Self::ExperimentalStructuredSparseDenseDiag)
            }
            "experimental_structured_sparse_dense_soa" => {
                Ok(Self::ExperimentalStructuredSparseDenseSoa)
            }
            "experimental_structured_sparse_dense_single_unpack" => {
                Ok(Self::ExperimentalStructuredSparseDenseSingleUnpack)
            }
            "experimental_structured_sparse_dense_diag_soa" => {
                Ok(Self::ExperimentalStructuredSparseDenseDiagSoa)
            }
            "experimental_structured_sparse_dense_diag_single_unpack" => {
                Ok(Self::ExperimentalStructuredSparseDenseDiagSingleUnpack)
            }
            "experimental_structured_sparse_dense_soa_single_unpack" => {
                Ok(Self::ExperimentalStructuredSparseDenseSoaSingleUnpack)
            }
            "experimental_structured_sparse_dense_diag_soa_single_unpack" => {
                Ok(Self::ExperimentalStructuredSparseDenseDiagSoaSingleUnpack)
            }
            "structured_sparse_dense" => Ok(Self::ExperimentalStructuredSparseDense),
            "structured_sparse_dense_diag" => Ok(Self::ExperimentalStructuredSparseDenseDiag),
            "structured_sparse_dense_soa" => Ok(Self::ExperimentalStructuredSparseDenseSoa),
            "structured_sparse_dense_single_unpack" => {
                Ok(Self::ExperimentalStructuredSparseDenseSingleUnpack)
            }
            "structured_sparse_dense_diag_soa" => {
                Ok(Self::ExperimentalStructuredSparseDenseDiagSoa)
            }
            "structured_sparse_dense_diag_single_unpack" => {
                Ok(Self::ExperimentalStructuredSparseDenseDiagSingleUnpack)
            }
            "structured_sparse_dense_soa_single_unpack" => {
                Ok(Self::ExperimentalStructuredSparseDenseSoaSingleUnpack)
            }
            "structured_sparse_dense_diag_soa_single_unpack" => {
                Ok(Self::ExperimentalStructuredSparseDenseDiagSoaSingleUnpack)
            }
            "expanded_sparse" => Ok(Self::ExpandedSparse),
            "experimental_expanded_sparse_baseline_packed" => {
                Ok(Self::ExperimentalExpandedSparseBaselinePacked)
            }
            "experimental_expanded_sparse_current_split_inputs" => {
                Ok(Self::ExperimentalExpandedSparseCurrentSplitInputs)
            }
            "experimental_expanded_sparse_split_coefficients" => {
                Ok(Self::ExperimentalExpandedSparseSplitCoefficients)
            }
            "experimental_expanded_sparse_split_inputs" => {
                Ok(Self::ExperimentalExpandedSparseSplitInputs)
            }
            "experimental_expanded_sparse_precomputed_inputs" => {
                Ok(Self::ExperimentalExpandedSparsePrecomputedInputs)
            }
            _ => Err(format!("unsupported execution mode {:?}", value)),
        }
    }

    fn is_expanded_sparse_like(self) -> bool {
        matches!(
            self,
            Self::ExpandedSparse
                | Self::ExperimentalExpandedSparseBaselinePacked
                | Self::ExperimentalExpandedSparseCurrentSplitInputs
                | Self::ExperimentalExpandedSparseSplitCoefficients
                | Self::ExperimentalExpandedSparseSplitInputs
                | Self::ExperimentalExpandedSparsePrecomputedInputs
        )
    }

    fn uses_diag_split(self) -> bool {
        matches!(
            self,
            Self::ExperimentalStructuredSparseDenseDiag
                | Self::ExperimentalStructuredSparseDenseDiagSoa
                | Self::ExperimentalStructuredSparseDenseDiagSingleUnpack
                | Self::ExperimentalStructuredSparseDenseDiagSoaSingleUnpack
        )
    }

    fn uses_soa_scratch(self) -> bool {
        matches!(
            self,
            Self::ExperimentalStructuredSparseDenseSoa
                | Self::ExperimentalStructuredSparseDenseDiagSoa
                | Self::ExperimentalStructuredSparseDenseSoaSingleUnpack
                | Self::ExperimentalStructuredSparseDenseDiagSoaSingleUnpack
        )
    }

    fn uses_single_unpack(self) -> bool {
        matches!(
            self,
            Self::ExperimentalStructuredSparseDenseSingleUnpack
                | Self::ExperimentalStructuredSparseDenseDiagSingleUnpack
                | Self::ExperimentalStructuredSparseDenseSoaSingleUnpack
                | Self::ExperimentalStructuredSparseDenseDiagSoaSingleUnpack
        )
    }
}

#[derive(Copy, Clone, Debug)]
struct PackedUpperIndex {
    re: usize,
    im: usize,
}

#[derive(Copy, Clone, Debug)]
struct PackedTermInput {
    re: usize,
    im: usize,
    imag_sign: f64,
}

#[derive(Copy, Clone, Debug)]
struct GroupedPackedTermInput {
    term_index: usize,
    re: usize,
    im: usize,
    imag_sign: f64,
}

#[derive(Clone, Debug, Default)]
struct GroupedPackedInputs {
    real_ptrs: Vec<usize>,
    complex_ptrs: Vec<usize>,
    real_terms: Vec<GroupedPackedTermInput>,
    complex_terms: Vec<GroupedPackedTermInput>,
}

#[derive(Clone, Debug, Default)]
struct PrecomputedPackedInputs {
    real_ptrs: Vec<usize>,
    complex_ptrs: Vec<usize>,
    real_term_indices: Vec<usize>,
    real_re_indices: Vec<usize>,
    complex_term_indices: Vec<usize>,
    complex_re_indices: Vec<usize>,
    complex_im_indices: Vec<usize>,
    complex_imag_signs: Vec<f64>,
}

#[derive(Clone, Debug)]
struct StaticPackedTerm {
    source_term_indices: Vec<usize>,
    re: usize,
    im: usize,
    imag_sign: f64,
    coefficient_re: f64,
    coefficient_im: f64,
}

#[derive(Copy, Clone, Debug)]
struct DynamicPackedTerm {
    term_index: usize,
    re: usize,
    im: usize,
    imag_sign: f64,
}

#[derive(Clone, Debug, Default)]
struct PartitionedPackedInputs {
    static_real_ptrs: Vec<usize>,
    static_complex_ptrs: Vec<usize>,
    dynamic_real_ptrs: Vec<usize>,
    dynamic_complex_ptrs: Vec<usize>,
    static_real_terms: Vec<StaticPackedTerm>,
    static_complex_terms: Vec<StaticPackedTerm>,
    dynamic_real_terms: Vec<DynamicPackedTerm>,
    dynamic_complex_terms: Vec<DynamicPackedTerm>,
}

fn build_upper_to_packed_indices(n: usize, upper_layout: &UpperTriLayout) -> Vec<PackedUpperIndex> {
    let mut indices = vec![
        PackedUpperIndex {
            re: 0,
            im: NO_PACKED_IMAG_INDEX,
        };
        upper_layout.len()
    ];
    for i in 0..n {
        indices[upper_layout.index_unchecked(i, i)] = PackedUpperIndex {
            re: i,
            im: NO_PACKED_IMAG_INDEX,
        };
    }
    let mut cursor = n;
    for i in 0..n {
        for j in (i + 1)..n {
            indices[upper_layout.index_unchecked(i, j)] = PackedUpperIndex {
                re: cursor,
                im: cursor + 1,
            };
            cursor += 2;
        }
    }
    indices
}

fn build_expanded_packed_inputs(
    plan: &PreparedLindbladPlan,
    upper_to_packed: &[PackedUpperIndex],
) -> Vec<PackedTermInput> {
    let Some(rhs_plan) = plan.expanded_rhs_plan.as_ref() else {
        return Vec::new();
    };
    rhs_plan
        .terms
        .iter()
        .map(|term| {
            let index = upper_to_packed[term.input];
            if index.im == NO_PACKED_IMAG_INDEX {
                PackedTermInput {
                    re: index.re,
                    im: index.re,
                    imag_sign: 0.0,
                }
            } else {
                PackedTermInput {
                    re: index.re,
                    im: index.im,
                    imag_sign: if term.input_conj { -1.0 } else { 1.0 },
                }
            }
        })
        .collect()
}

fn build_grouped_expanded_packed_inputs(
    plan: &PreparedLindbladPlan,
    upper_to_packed: &[PackedUpperIndex],
) -> GroupedPackedInputs {
    let Some(rhs_plan) = plan.expanded_rhs_plan.as_ref() else {
        return GroupedPackedInputs::default();
    };
    let output_len = rhs_plan.output_ptrs.len().saturating_sub(1);
    let mut real_ptrs = Vec::with_capacity(output_len + 1);
    let mut complex_ptrs = Vec::with_capacity(output_len + 1);
    let mut real_terms = Vec::new();
    let mut complex_terms = Vec::new();
    real_ptrs.push(0);
    complex_ptrs.push(0);
    for window in rhs_plan.output_ptrs.windows(2) {
        for term_index in window[0]..window[1] {
            let term = &rhs_plan.terms[term_index];
            let index = upper_to_packed[term.input];
            if index.im == NO_PACKED_IMAG_INDEX {
                real_terms.push(GroupedPackedTermInput {
                    term_index,
                    re: index.re,
                    im: index.re,
                    imag_sign: 0.0,
                });
            } else {
                complex_terms.push(GroupedPackedTermInput {
                    term_index,
                    re: index.re,
                    im: index.im,
                    imag_sign: if term.input_conj { -1.0 } else { 1.0 },
                });
            }
        }
        real_ptrs.push(real_terms.len());
        complex_ptrs.push(complex_terms.len());
    }
    GroupedPackedInputs {
        real_ptrs,
        complex_ptrs,
        real_terms,
        complex_terms,
    }
}

fn build_precomputed_expanded_packed_inputs(
    plan: &PreparedLindbladPlan,
    upper_to_packed: &[PackedUpperIndex],
) -> PrecomputedPackedInputs {
    let grouped = build_grouped_expanded_packed_inputs(plan, upper_to_packed);
    let mut real_term_indices = Vec::with_capacity(grouped.real_terms.len());
    let mut real_re_indices = Vec::with_capacity(grouped.real_terms.len());
    for term in &grouped.real_terms {
        real_term_indices.push(term.term_index);
        real_re_indices.push(term.re);
    }
    let mut complex_term_indices = Vec::with_capacity(grouped.complex_terms.len());
    let mut complex_re_indices = Vec::with_capacity(grouped.complex_terms.len());
    let mut complex_im_indices = Vec::with_capacity(grouped.complex_terms.len());
    let mut complex_imag_signs = Vec::with_capacity(grouped.complex_terms.len());
    for term in &grouped.complex_terms {
        complex_term_indices.push(term.term_index);
        complex_re_indices.push(term.re);
        complex_im_indices.push(term.im);
        complex_imag_signs.push(term.imag_sign);
    }
    PrecomputedPackedInputs {
        real_ptrs: grouped.real_ptrs,
        complex_ptrs: grouped.complex_ptrs,
        real_term_indices,
        real_re_indices,
        complex_term_indices,
        complex_re_indices,
        complex_im_indices,
        complex_imag_signs,
    }
}

fn build_partitioned_expanded_packed_inputs(
    plan: &PreparedLindbladPlan,
    upper_to_packed: &[PackedUpperIndex],
) -> PartitionedPackedInputs {
    let Some(rhs_plan) = plan.expanded_rhs_plan.as_ref() else {
        return PartitionedPackedInputs::default();
    };
    let output_len = rhs_plan.output_ptrs.len().saturating_sub(1);
    let mut result = PartitionedPackedInputs::default();
    result.static_real_ptrs.reserve(output_len + 1);
    result.static_complex_ptrs.reserve(output_len + 1);
    result.dynamic_real_ptrs.reserve(output_len + 1);
    result.dynamic_complex_ptrs.reserve(output_len + 1);
    result.static_real_ptrs.push(0);
    result.static_complex_ptrs.push(0);
    result.dynamic_real_ptrs.push(0);
    result.dynamic_complex_ptrs.push(0);

    for window in rhs_plan.output_ptrs.windows(2) {
        let mut static_real: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        let mut static_complex: BTreeMap<(usize, usize, i8), Vec<usize>> = BTreeMap::new();
        let mut dynamic_real = Vec::new();
        let mut dynamic_complex = Vec::new();
        for term_index in window[0]..window[1] {
            let term = &rhs_plan.terms[term_index];
            let dynamic = term
                .coeff_index
                .and_then(|index| plan.dynamic_hamiltonian_coefficients.get(index))
                .copied()
                .unwrap_or(false);
            let index = upper_to_packed[term.input];
            if index.im == NO_PACKED_IMAG_INDEX {
                if dynamic {
                    dynamic_real.push(DynamicPackedTerm {
                        term_index,
                        re: index.re,
                        im: index.re,
                        imag_sign: 0.0,
                    });
                } else {
                    static_real.entry(index.re).or_default().push(term_index);
                }
            } else {
                let sign = if term.input_conj { -1 } else { 1 };
                if dynamic {
                    dynamic_complex.push(DynamicPackedTerm {
                        term_index,
                        re: index.re,
                        im: index.im,
                        imag_sign: f64::from(sign),
                    });
                } else {
                    static_complex
                        .entry((index.re, index.im, sign))
                        .or_default()
                        .push(term_index);
                }
            }
        }
        result.static_real_terms.extend(static_real.into_iter().map(
            |(re, source_term_indices)| StaticPackedTerm {
                source_term_indices,
                re,
                im: re,
                imag_sign: 0.0,
                coefficient_re: 0.0,
                coefficient_im: 0.0,
            },
        ));
        result
            .static_complex_terms
            .extend(
                static_complex
                    .into_iter()
                    .map(|((re, im, sign), source_term_indices)| StaticPackedTerm {
                        source_term_indices,
                        re,
                        im,
                        imag_sign: f64::from(sign),
                        coefficient_re: 0.0,
                        coefficient_im: 0.0,
                    }),
            );
        dynamic_real.sort_unstable_by_key(|term| term.re);
        dynamic_complex.sort_unstable_by_key(|term| (term.re, term.im));
        result.dynamic_real_terms.extend(dynamic_real);
        result.dynamic_complex_terms.extend(dynamic_complex);
        result.static_real_ptrs.push(result.static_real_terms.len());
        result
            .static_complex_ptrs
            .push(result.static_complex_terms.len());
        result
            .dynamic_real_ptrs
            .push(result.dynamic_real_terms.len());
        result
            .dynamic_complex_ptrs
            .push(result.dynamic_complex_terms.len());
    }
    result
}

#[inline(always)]
fn write_packed_upper_parts(
    packed: &mut [f64],
    upper_to_packed: &[PackedUpperIndex],
    upper_index: usize,
    re: f64,
    im: f64,
) {
    let index = upper_to_packed[upper_index];
    packed[index.re] = re;
    if index.im != NO_PACKED_IMAG_INDEX {
        packed[index.im] = im;
    }
}

fn matmul_into(a: &[Complex64], b: &[Complex64], out: &mut [Complex64], n: usize) {
    out.fill(Complex64::ZERO);
    for i in 0..n {
        for k in 0..n {
            let aik = a[i * n + k];
            if aik == Complex64::ZERO {
                continue;
            }
            for j in 0..n {
                out[i * n + j] += aik * b[k * n + j];
            }
        }
    }
}

fn add_commutator_dense(
    hamiltonian: &[Complex64],
    rho: &[Complex64],
    out: &mut [Complex64],
    scratch: &mut [Complex64],
    n: usize,
) {
    matmul_into(hamiltonian, rho, out, n);
    matmul_into(rho, hamiltonian, scratch, n);
    let neg_i = -Complex64::I;
    for idx in 0..out.len() {
        out[idx] = neg_i * (out[idx] - scratch[idx]);
    }
}

fn add_commutator(
    plan: &PreparedLindbladPlan,
    hamiltonian: &[Complex64],
    rho: &[Complex64],
    out: &mut [Complex64],
    scratch: &mut [Complex64],
    n: usize,
) -> Result<(), String> {
    if let Some(config) = &plan.blas_config {
        commutator_her2k(config, hamiltonian, rho, out, n)
    } else {
        add_commutator_dense(hamiltonian, rho, out, scratch, n);
        Ok(())
    }
}

fn fill_sparse_h_values(
    pattern: &HermitianSparsePattern,
    upper_layout: &UpperTriLayout,
    hamiltonian_upper: &[Complex64],
    h_sparse: &mut [Complex64],
) {
    let n = pattern.n;
    for i in 0..n {
        for ptr in pattern.row_ptrs[i]..pattern.row_ptrs[i + 1] {
            let j = pattern.col_indices[ptr];
            h_sparse[ptr] = hamiltonian_upper[upper_layout.index_unchecked(i, j)];
        }
    }
}

#[inline(always)]
fn get_rho_upper(
    upper_layout: &UpperTriLayout,
    rho_upper: &[Complex64],
    i: usize,
    j: usize,
) -> Complex64 {
    if i <= j {
        rho_upper[upper_layout.index_unchecked(i, j)]
    } else {
        rho_upper[upper_layout.index_unchecked(j, i)].conj()
    }
}

fn add_commutator_sparse_upper(
    pattern: &HermitianSparsePattern,
    h_sparse: &[Complex64],
    upper_layout: &UpperTriLayout,
    rho_upper: &[Complex64],
    drho_upper: &mut [Complex64],
) {
    let n = pattern.n;
    let neg_i = -Complex64::I;

    for i in 0..n {
        for j in i..n {
            let mut hrho = Complex64::ZERO;
            let mut rhoh = Complex64::ZERO;

            // H[i,k] nonzeros from CSR (upper triangle: k >= i)
            for ptr in pattern.row_ptrs[i]..pattern.row_ptrs[i + 1] {
                let k = pattern.col_indices[ptr];
                let h_ik = h_sparse[ptr];
                hrho += h_ik * get_rho_upper(upper_layout, rho_upper, k, j);
            }

            // H[i,k] nonzeros from lower triangle: H[i,k] = conj(H[k,i]) for k < i
            for csc_ptr in pattern.col_ptrs[i]..pattern.col_ptrs[i + 1] {
                let k = pattern.row_indices_csc[csc_ptr];
                let h_ik = h_sparse[pattern.csc_to_csr[csc_ptr]].conj();
                hrho += h_ik * get_rho_upper(upper_layout, rho_upper, k, j);
            }

            // H[k,j] nonzeros from CSR (upper triangle: k <= j, stored as row k)
            // We need column j of H. From CSC: rows k < j with H[k,j] nonzero
            for csc_ptr in pattern.col_ptrs[j]..pattern.col_ptrs[j + 1] {
                let k = pattern.row_indices_csc[csc_ptr];
                let h_kj = h_sparse[pattern.csc_to_csr[csc_ptr]];
                rhoh += get_rho_upper(upper_layout, rho_upper, i, k) * h_kj;
            }

            // H[k,j] nonzeros where k >= j (diagonal + lower): H[k,j] = conj(H[j,k]) for k > j
            // From CSR row j: columns k >= j where H[j,k] nonzero → H[k,j] = conj(H[j,k])
            for ptr in pattern.row_ptrs[j]..pattern.row_ptrs[j + 1] {
                let k = pattern.col_indices[ptr];
                let h_kj = if k == j {
                    h_sparse[ptr]
                } else {
                    h_sparse[ptr].conj()
                };
                rhoh += get_rho_upper(upper_layout, rho_upper, i, k) * h_kj;
            }

            drho_upper[upper_layout.index_unchecked(i, j)] = neg_i * (hrho - rhoh);
        }
    }
}

/// Compute A = H rho using the full row support of the Hermitian sparse pattern,
/// then form the packed upper commutator from -i(A - A†). The full density rows
/// are contiguous, so this avoids packed-index/conjugacy lookups in the sparse
/// multiply. `scratch` is the preallocated full-matrix A workspace.
fn add_commutator_sparse_dense_upper(
    pattern: &HermitianSparsePattern,
    h_sparse: &[Complex64],
    rho: &[Complex64],
    scratch: &mut [Complex64],
    upper_layout: &UpperTriLayout,
    drho_upper: &mut [Complex64],
) {
    let n = pattern.n;
    scratch.fill(Complex64::ZERO);
    for i in 0..n {
        let output_row = &mut scratch[i * n..(i + 1) * n];
        for ptr in pattern.row_ptrs[i]..pattern.row_ptrs[i + 1] {
            let h_ik = h_sparse[ptr];
            if h_ik == Complex64::ZERO {
                continue;
            }
            let k = pattern.col_indices[ptr];
            let rho_row = &rho[k * n..(k + 1) * n];
            for j in 0..n {
                output_row[j] += h_ik * rho_row[j];
            }
        }
        // CSR stores only the upper Hermitian triangle. Recover H[i,k] for
        // k < i from CSC column i, conjugating the stored H[k,i].
        for csc_ptr in pattern.col_ptrs[i]..pattern.col_ptrs[i + 1] {
            let k = pattern.row_indices_csc[csc_ptr];
            let h_ik = h_sparse[pattern.csc_to_csr[csc_ptr]].conj();
            if h_ik == Complex64::ZERO {
                continue;
            }
            let rho_row = &rho[k * n..(k + 1) * n];
            for j in 0..n {
                output_row[j] += h_ik * rho_row[j];
            }
        }
    }

    let neg_i = -Complex64::I;
    for i in 0..n {
        let diagonal = scratch[i * n + i];
        drho_upper[upper_layout.index_unchecked(i, i)] = Complex64::new(2.0 * diagonal.im, 0.0);
        for j in (i + 1)..n {
            let a_ij = scratch[i * n + j];
            let a_ji = scratch[j * n + i];
            drho_upper[upper_layout.index_unchecked(i, j)] = neg_i * (a_ij - a_ji.conj());
        }
    }
}

fn add_commutator_sparse_dense_upper_diag(
    pattern: &HermitianSparsePattern,
    h_sparse: &[Complex64],
    h_upper: &[Complex64],
    rho: &[Complex64],
    scratch: &mut [Complex64],
    upper_layout: &UpperTriLayout,
    drho_upper: &mut [Complex64],
) {
    let n = pattern.n;
    scratch.fill(Complex64::ZERO);
    for i in 0..n {
        let output_row = &mut scratch[i * n..(i + 1) * n];
        for ptr in pattern.row_ptrs[i]..pattern.row_ptrs[i + 1] {
            let k = pattern.col_indices[ptr];
            if k == i {
                continue;
            }
            let h_ik = h_sparse[ptr];
            if h_ik == Complex64::ZERO {
                continue;
            }
            let rho_row = &rho[k * n..(k + 1) * n];
            for j in 0..n {
                output_row[j] += h_ik * rho_row[j];
            }
        }
        for csc_ptr in pattern.col_ptrs[i]..pattern.col_ptrs[i + 1] {
            let k = pattern.row_indices_csc[csc_ptr];
            let h_ik = h_sparse[pattern.csc_to_csr[csc_ptr]].conj();
            if h_ik == Complex64::ZERO {
                continue;
            }
            let rho_row = &rho[k * n..(k + 1) * n];
            for j in 0..n {
                output_row[j] += h_ik * rho_row[j];
            }
        }
    }
    for i in 0..n {
        drho_upper[upper_layout.index_unchecked(i, i)] =
            Complex64::new(2.0 * scratch[i * n + i].im, 0.0);
        let h_ii = h_upper[upper_layout.index_unchecked(i, i)].re;
        for j in (i + 1)..n {
            let h_jj = h_upper[upper_layout.index_unchecked(j, j)].re;
            let direct = Complex64::new(0.0, -(h_ii - h_jj)) * rho[i * n + j];
            let a_ij = scratch[i * n + j];
            let a_ji = scratch[j * n + i];
            drho_upper[upper_layout.index_unchecked(i, j)] =
                direct + Complex64::new(0.0, -1.0) * (a_ij - a_ji.conj());
        }
    }
}

fn add_commutator_sparse_dense_upper_soa(
    pattern: &HermitianSparsePattern,
    h_sparse: &[Complex64],
    h_upper: &[Complex64],
    rho: &[Complex64],
    scratch_re: &mut [f64],
    scratch_im: &mut [f64],
    upper_layout: &UpperTriLayout,
    drho_upper: &mut [Complex64],
    split_diagonal: bool,
) {
    let n = pattern.n;
    scratch_re.fill(0.0);
    scratch_im.fill(0.0);
    for i in 0..n {
        for ptr in pattern.row_ptrs[i]..pattern.row_ptrs[i + 1] {
            let h = h_sparse[ptr];
            if split_diagonal && pattern.col_indices[ptr] == i {
                continue;
            }
            if h == Complex64::ZERO {
                continue;
            }
            let k = pattern.col_indices[ptr];
            for j in 0..n {
                let r = rho[k * n + j];
                let idx = i * n + j;
                scratch_re[idx] += h.re * r.re - h.im * r.im;
                scratch_im[idx] += h.re * r.im + h.im * r.re;
            }
        }
        for csc_ptr in pattern.col_ptrs[i]..pattern.col_ptrs[i + 1] {
            let k = pattern.row_indices_csc[csc_ptr];
            let h = h_sparse[pattern.csc_to_csr[csc_ptr]].conj();
            if h == Complex64::ZERO {
                continue;
            }
            for j in 0..n {
                let r = rho[k * n + j];
                let idx = i * n + j;
                scratch_re[idx] += h.re * r.re - h.im * r.im;
                scratch_im[idx] += h.re * r.im + h.im * r.re;
            }
        }
    }
    for i in 0..n {
        drho_upper[upper_layout.index_unchecked(i, i)] =
            Complex64::new(2.0 * scratch_im[i * n + i], 0.0);
        for j in (i + 1)..n {
            let ij = i * n + j;
            let ji = j * n + i;
            let commutator = Complex64::new(
                scratch_im[ij] + scratch_im[ji],
                scratch_re[ji] - scratch_re[ij],
            );
            let diagonal = if split_diagonal {
                let h_ii = h_upper[upper_layout.index_unchecked(i, i)].re;
                let h_jj = h_upper[upper_layout.index_unchecked(j, j)].re;
                Complex64::new(0.0, -(h_ii - h_jj)) * rho[ij]
            } else {
                Complex64::ZERO
            };
            drho_upper[upper_layout.index_unchecked(i, j)] = diagonal + commutator;
        }
    }
}

fn add_structured_dissipator_upper_dense_rho(
    plan: &PreparedLindbladPlan,
    upper_layout: &UpperTriLayout,
    rho: &[Complex64],
    out_upper: &mut [Complex64],
) {
    let n = upper_layout.n;
    for source in 0..n {
        let rate_source = plan.source_decay_rates[source];
        out_upper[upper_layout.index_unchecked(source, source)] -=
            rate_source * rho[source * n + source];
        for col in (source + 1)..n {
            let rate = 0.5 * (rate_source + plan.source_decay_rates[col]);
            out_upper[upper_layout.index_unchecked(source, col)] -= rate * rho[source * n + col];
        }
    }
    for (target, incoming) in plan.incoming_transfers_by_target.iter().enumerate() {
        let target_diag = upper_layout.index_unchecked(target, target);
        for transfer in incoming {
            out_upper[target_diag] += transfer.rate * rho[transfer.source * n + transfer.source];
        }
    }
}

fn add_expanded_sparse_rhs(
    rhs_plan: &ExpandedSparseRhsPlan,
    term_values: &[Complex64],
    rho_upper: &[Complex64],
    out_upper: &mut [Complex64],
) -> Result<(), String> {
    if rhs_plan.output_ptrs.len() != out_upper.len() + 1 {
        return Err(format!(
            "expanded RHS output_ptrs length {} does not match output length {}",
            rhs_plan.output_ptrs.len(),
            out_upper.len()
        ));
    }
    if rho_upper.len() != out_upper.len() {
        return Err(format!(
            "expanded RHS expected matching input/output upper lengths, got {} and {}",
            rho_upper.len(),
            out_upper.len()
        ));
    }
    if term_values.len() != rhs_plan.terms.len() {
        return Err(format!(
            "expanded RHS expected {} cached term values, got {}",
            rhs_plan.terms.len(),
            term_values.len()
        ));
    }
    for (output_index, out) in out_upper.iter_mut().enumerate() {
        let mut acc = Complex64::ZERO;
        for term_index in rhs_plan.output_ptrs[output_index]..rhs_plan.output_ptrs[output_index + 1]
        {
            let term = &rhs_plan.terms[term_index];
            let mut value = rho_upper[term.input];
            if term.input_conj {
                value = value.conj();
            }
            acc += term_values[term_index] * value;
        }
        *out = acc;
    }
    Ok(())
}

fn add_expanded_sparse_rhs_packed_split_coefficients(
    rhs_plan: &ExpandedSparseRhsPlan,
    term_values_re: &[f64],
    term_values_im: &[f64],
    upper_to_packed: &[PackedUpperIndex],
    packed_inputs: &[PackedTermInput],
    packed_state: &[f64],
    out: &mut [f64],
) -> Result<(), String> {
    if rhs_plan.output_ptrs.len() != upper_to_packed.len() + 1 {
        return Err(format!(
            "expanded RHS output_ptrs length {} does not match packed upper length {}",
            rhs_plan.output_ptrs.len(),
            upper_to_packed.len()
        ));
    }
    if packed_state.len() != out.len() {
        return Err(format!(
            "expanded RHS expected matching packed input/output lengths, got {} and {}",
            packed_state.len(),
            out.len()
        ));
    }
    if term_values_re.len() != rhs_plan.terms.len() || term_values_im.len() != rhs_plan.terms.len()
    {
        return Err(format!(
            "expanded RHS expected {} cached split term values, got {} and {}",
            rhs_plan.terms.len(),
            term_values_re.len(),
            term_values_im.len()
        ));
    }
    if packed_inputs.len() != rhs_plan.terms.len() {
        return Err(format!(
            "expanded RHS expected {} packed term inputs, got {}",
            rhs_plan.terms.len(),
            packed_inputs.len()
        ));
    }
    for (output_index, window) in rhs_plan.output_ptrs.windows(2).enumerate() {
        let mut acc_re = 0.0_f64;
        let mut acc_im = 0.0_f64;
        for term_index in window[0]..window[1] {
            let input = packed_inputs[term_index];
            let coefficient_re = term_values_re[term_index];
            let coefficient_im = term_values_im[term_index];
            let value_re = packed_state[input.re];
            let value_im = if input.imag_sign == 0.0 {
                0.0
            } else {
                input.imag_sign * packed_state[input.im]
            };
            acc_re += coefficient_re * value_re - coefficient_im * value_im;
            acc_im += coefficient_re * value_im + coefficient_im * value_re;
        }
        write_packed_upper_parts(out, upper_to_packed, output_index, acc_re, acc_im);
    }
    Ok(())
}

fn add_expanded_sparse_rhs_packed_split_inputs(
    rhs_plan: &ExpandedSparseRhsPlan,
    term_values_re: &[f64],
    term_values_im: &[f64],
    upper_to_packed: &[PackedUpperIndex],
    packed_inputs: &GroupedPackedInputs,
    packed_state: &[f64],
    out: &mut [f64],
) -> Result<(), String> {
    if rhs_plan.output_ptrs.len() != upper_to_packed.len() + 1 {
        return Err(format!(
            "expanded RHS output_ptrs length {} does not match packed upper length {}",
            rhs_plan.output_ptrs.len(),
            upper_to_packed.len()
        ));
    }
    if packed_state.len() != out.len() {
        return Err(format!(
            "expanded RHS expected matching packed input/output lengths, got {} and {}",
            packed_state.len(),
            out.len()
        ));
    }
    if term_values_re.len() != rhs_plan.terms.len() || term_values_im.len() != rhs_plan.terms.len()
    {
        return Err(format!(
            "expanded RHS expected {} cached split term values, got {} and {}",
            rhs_plan.terms.len(),
            term_values_re.len(),
            term_values_im.len()
        ));
    }
    if packed_inputs.real_ptrs.len() != upper_to_packed.len() + 1
        || packed_inputs.complex_ptrs.len() != upper_to_packed.len() + 1
    {
        return Err("expanded RHS grouped input pointers have wrong length".to_string());
    }
    for output_index in 0..upper_to_packed.len() {
        let mut acc_re = 0.0_f64;
        let mut acc_im = 0.0_f64;
        for term in &packed_inputs.real_terms
            [packed_inputs.real_ptrs[output_index]..packed_inputs.real_ptrs[output_index + 1]]
        {
            let coefficient_re = term_values_re[term.term_index];
            let coefficient_im = term_values_im[term.term_index];
            let value_re = packed_state[term.re];
            acc_re += coefficient_re * value_re;
            acc_im += coefficient_im * value_re;
        }
        for term in &packed_inputs.complex_terms
            [packed_inputs.complex_ptrs[output_index]..packed_inputs.complex_ptrs[output_index + 1]]
        {
            let coefficient_re = term_values_re[term.term_index];
            let coefficient_im = term_values_im[term.term_index];
            let value_re = packed_state[term.re];
            let value_im = term.imag_sign * packed_state[term.im];
            acc_re += coefficient_re * value_re - coefficient_im * value_im;
            acc_im += coefficient_re * value_im + coefficient_im * value_re;
        }
        write_packed_upper_parts(out, upper_to_packed, output_index, acc_re, acc_im);
    }
    Ok(())
}

fn add_expanded_sparse_rhs_packed_precomputed_inputs(
    rhs_plan: &ExpandedSparseRhsPlan,
    term_values_re: &[f64],
    term_values_im: &[f64],
    upper_to_packed: &[PackedUpperIndex],
    packed_inputs: &PrecomputedPackedInputs,
    packed_state: &[f64],
    out: &mut [f64],
) -> Result<(), String> {
    if rhs_plan.output_ptrs.len() != upper_to_packed.len() + 1 {
        return Err(format!(
            "expanded RHS output_ptrs length {} does not match packed upper length {}",
            rhs_plan.output_ptrs.len(),
            upper_to_packed.len()
        ));
    }
    if packed_state.len() != out.len() {
        return Err(format!(
            "expanded RHS expected matching packed input/output lengths, got {} and {}",
            packed_state.len(),
            out.len()
        ));
    }
    if term_values_re.len() != rhs_plan.terms.len() || term_values_im.len() != rhs_plan.terms.len()
    {
        return Err(format!(
            "expanded RHS expected {} cached split term values, got {} and {}",
            rhs_plan.terms.len(),
            term_values_re.len(),
            term_values_im.len()
        ));
    }
    if packed_inputs.real_ptrs.len() != upper_to_packed.len() + 1
        || packed_inputs.complex_ptrs.len() != upper_to_packed.len() + 1
    {
        return Err("expanded RHS precomputed input pointers have wrong length".to_string());
    }
    for output_index in 0..upper_to_packed.len() {
        let mut acc_re = 0.0_f64;
        let mut acc_im = 0.0_f64;
        for idx in packed_inputs.real_ptrs[output_index]..packed_inputs.real_ptrs[output_index + 1]
        {
            let term_index = packed_inputs.real_term_indices[idx];
            let value_re = packed_state[packed_inputs.real_re_indices[idx]];
            acc_re += term_values_re[term_index] * value_re;
            acc_im += term_values_im[term_index] * value_re;
        }
        for idx in
            packed_inputs.complex_ptrs[output_index]..packed_inputs.complex_ptrs[output_index + 1]
        {
            let term_index = packed_inputs.complex_term_indices[idx];
            let coefficient_re = term_values_re[term_index];
            let coefficient_im = term_values_im[term_index];
            let value_re = packed_state[packed_inputs.complex_re_indices[idx]];
            let value_im = packed_inputs.complex_imag_signs[idx]
                * packed_state[packed_inputs.complex_im_indices[idx]];
            acc_re += coefficient_re * value_re - coefficient_im * value_im;
            acc_im += coefficient_re * value_im + coefficient_im * value_re;
        }
        write_packed_upper_parts(out, upper_to_packed, output_index, acc_re, acc_im);
    }
    Ok(())
}

fn fill_expanded_sparse_term_values(
    rhs_plan: &ExpandedSparseRhsPlan,
    coeff_values: &[Complex64],
    out: &mut Vec<Complex64>,
) -> Result<(), String> {
    out.resize(rhs_plan.terms.len(), Complex64::ZERO);
    for (idx, term) in rhs_plan.terms.iter().enumerate() {
        let mut coefficient = Complex64::ONE;
        if let Some(coeff_index) = term.coeff_index {
            if coeff_index >= coeff_values.len() {
                return Err(format!(
                    "expanded RHS coefficient index {coeff_index} out of bounds for {} values",
                    coeff_values.len()
                ));
            }
            coefficient = coeff_values[coeff_index];
            if term.coeff_conj {
                coefficient = coefficient.conj();
            }
        }
        out[idx] = term.factor * coefficient;
    }
    Ok(())
}

fn fill_expanded_sparse_term_values_split(
    rhs_plan: &ExpandedSparseRhsPlan,
    coeff_values: &[Complex64],
    out_re: &mut Vec<f64>,
    out_im: &mut Vec<f64>,
) -> Result<(), String> {
    out_re.resize(rhs_plan.terms.len(), 0.0);
    out_im.resize(rhs_plan.terms.len(), 0.0);
    for (idx, term) in rhs_plan.terms.iter().enumerate() {
        let mut coefficient = Complex64::ONE;
        if let Some(coeff_index) = term.coeff_index {
            if coeff_index >= coeff_values.len() {
                return Err(format!(
                    "expanded RHS coefficient index {coeff_index} out of bounds for {} values",
                    coeff_values.len()
                ));
            }
            coefficient = coeff_values[coeff_index];
            if term.coeff_conj {
                coefficient = coefficient.conj();
            }
        }
        coefficient *= term.factor;
        out_re[idx] = coefficient.re;
        out_im[idx] = coefficient.im;
    }
    Ok(())
}

/// Refresh the split per-term values for the `ExpandedSplit` cache. Terms with
/// time-independent coefficients only change when the cache is invalidated
/// (new parameter overrides), so once it is valid only the dynamic terms are
/// rewritten; dissipator and static Hamiltonian terms are kept.
fn refresh_expanded_split_term_values(
    plan: &PreparedLindbladPlan,
    rhs_plan: &ExpandedSparseRhsPlan,
    t: f64,
    workspace: &mut RhsWorkspace,
) -> Result<(), String> {
    plan.hamiltonian_plan
        .evaluate_decomposed_coefficients_into(
            workspace.parameter_values.as_slice(),
            t,
            &mut workspace.eval_stack,
            &mut workspace.scalar_stack,
            &mut workspace.expanded_coeff_values,
        )?;
    if workspace.hamiltonian_valid_for == Some(HamiltonianCache::ExpandedSplit) {
        let coeff_values = workspace.expanded_coeff_values.as_slice();
        for &term_index in &workspace.expanded_dynamic_terms {
            let term = &rhs_plan.terms[term_index];
            let Some(coeff_index) = term.coeff_index else {
                continue;
            };
            let mut coefficient = *coeff_values.get(coeff_index).ok_or_else(|| {
                format!(
                    "expanded RHS coefficient index {coeff_index} out of bounds for {} values",
                    coeff_values.len()
                )
            })?;
            if term.coeff_conj {
                coefficient = coefficient.conj();
            }
            coefficient *= term.factor;
            workspace.expanded_term_values_re[term_index] = coefficient.re;
            workspace.expanded_term_values_im[term_index] = coefficient.im;
        }
    } else {
        fill_expanded_sparse_term_values_split(
            rhs_plan,
            workspace.expanded_coeff_values.as_slice(),
            &mut workspace.expanded_term_values_re,
            &mut workspace.expanded_term_values_im,
        )?;
        workspace.hamiltonian_valid_for = Some(HamiltonianCache::ExpandedSplit);
    }
    workspace.h_sparse_valid = false;
    Ok(())
}

fn add_expanded_sparse_rhs_packed_partitioned(
    inputs: &PartitionedPackedInputs,
    dynamic_values_re: &[f64],
    dynamic_values_im: &[f64],
    upper_to_packed: &[PackedUpperIndex],
    packed_state: &[f64],
    out: &mut [f64],
) -> Result<(), String> {
    let output_len = upper_to_packed.len();
    if inputs.static_real_ptrs.len() != output_len + 1
        || inputs.static_complex_ptrs.len() != output_len + 1
        || inputs.dynamic_real_ptrs.len() != output_len + 1
        || inputs.dynamic_complex_ptrs.len() != output_len + 1
    {
        return Err("expanded RHS partitioned input pointers have wrong length".to_string());
    }
    if packed_state.len() != out.len() {
        return Err(format!(
            "expanded RHS expected matching packed input/output lengths, got {} and {}",
            packed_state.len(),
            out.len()
        ));
    }
    for output_index in 0..output_len {
        let mut acc_re = 0.0_f64;
        let mut acc_im = 0.0_f64;
        for term in &inputs.static_real_terms
            [inputs.static_real_ptrs[output_index]..inputs.static_real_ptrs[output_index + 1]]
        {
            let value_re = packed_state[term.re];
            acc_re += term.coefficient_re * value_re;
            acc_im += term.coefficient_im * value_re;
        }
        for term in &inputs.static_complex_terms
            [inputs.static_complex_ptrs[output_index]..inputs.static_complex_ptrs[output_index + 1]]
        {
            let value_re = packed_state[term.re];
            let value_im = term.imag_sign * packed_state[term.im];
            acc_re += term.coefficient_re * value_re - term.coefficient_im * value_im;
            acc_im += term.coefficient_re * value_im + term.coefficient_im * value_re;
        }
        for term in &inputs.dynamic_real_terms
            [inputs.dynamic_real_ptrs[output_index]..inputs.dynamic_real_ptrs[output_index + 1]]
        {
            let value_re = packed_state[term.re];
            acc_re += dynamic_values_re[term.term_index] * value_re;
            acc_im += dynamic_values_im[term.term_index] * value_re;
        }
        for term in &inputs.dynamic_complex_terms[inputs.dynamic_complex_ptrs[output_index]
            ..inputs.dynamic_complex_ptrs[output_index + 1]]
        {
            let coefficient_re = dynamic_values_re[term.term_index];
            let coefficient_im = dynamic_values_im[term.term_index];
            let value_re = packed_state[term.re];
            let value_im = term.imag_sign * packed_state[term.im];
            acc_re += coefficient_re * value_re - coefficient_im * value_im;
            acc_im += coefficient_re * value_im + coefficient_im * value_re;
        }
        write_packed_upper_parts(out, upper_to_packed, output_index, acc_re, acc_im);
    }
    Ok(())
}

#[inline]
fn expanded_sparse_term_value(
    rhs_plan: &ExpandedSparseRhsPlan,
    term_index: usize,
    coeff_values: &[Complex64],
) -> Result<Complex64, String> {
    let term = &rhs_plan.terms[term_index];
    let mut coefficient = Complex64::ONE;
    if let Some(coeff_index) = term.coeff_index {
        if coeff_index >= coeff_values.len() {
            return Err(format!(
                "expanded RHS coefficient index {coeff_index} out of bounds for {} values",
                coeff_values.len()
            ));
        }
        coefficient = coeff_values[coeff_index];
        if term.coeff_conj {
            coefficient = coefficient.conj();
        }
    }
    Ok(term.factor * coefficient)
}

fn refresh_partitioned_static_terms(
    rhs_plan: &ExpandedSparseRhsPlan,
    coeff_values: &[Complex64],
    inputs: &mut PartitionedPackedInputs,
) -> Result<(), String> {
    for term in inputs
        .static_real_terms
        .iter_mut()
        .chain(inputs.static_complex_terms.iter_mut())
    {
        let mut coefficient = Complex64::ZERO;
        for &term_index in &term.source_term_indices {
            coefficient += expanded_sparse_term_value(rhs_plan, term_index, coeff_values)?;
        }
        term.coefficient_re = coefficient.re;
        term.coefficient_im = coefficient.im;
    }
    Ok(())
}

fn fill_partitioned_dynamic_term_values(
    rhs_plan: &ExpandedSparseRhsPlan,
    coeff_values: &[Complex64],
    inputs: &PartitionedPackedInputs,
    out_re: &mut Vec<f64>,
    out_im: &mut Vec<f64>,
) -> Result<(), String> {
    out_re.resize(rhs_plan.terms.len(), 0.0);
    out_im.resize(rhs_plan.terms.len(), 0.0);
    for term in inputs
        .dynamic_real_terms
        .iter()
        .chain(inputs.dynamic_complex_terms.iter())
    {
        let coefficient = expanded_sparse_term_value(rhs_plan, term.term_index, coeff_values)?;
        out_re[term.term_index] = coefficient.re;
        out_im[term.term_index] = coefficient.im;
    }
    Ok(())
}

fn add_dense_dissipator(plan: &PreparedLindbladPlan, rho: &[Complex64], out: &mut [Complex64]) {
    let n = plan.n_states();
    let collapse_size = n * n;
    let zero = Complex64::ZERO;
    for collapse_idx in 0..plan.n_collapse {
        let base = collapse_idx * collapse_size;
        let collapse = &plan.dense_c_array[base..(base + collapse_size)];
        let cdagger_c = &plan.dense_cdagger_c[base..(base + collapse_size)];

        for i in 0..n {
            for j in 0..n {
                let mut value = zero;
                for alpha in 0..n {
                    let c_ia = collapse[i * n + alpha];
                    if c_ia == zero {
                        continue;
                    }
                    for beta in 0..n {
                        value += c_ia * rho[alpha * n + beta] * collapse[j * n + beta].conj();
                    }
                }
                out[i * n + j] += value;
            }
        }

        for i in 0..n {
            for j in 0..n {
                let mut left = zero;
                let mut right = zero;
                for alpha in 0..n {
                    left += cdagger_c[i * n + alpha] * rho[alpha * n + j];
                    right += rho[i * n + alpha] * cdagger_c[alpha * n + j];
                }
                out[i * n + j] -= 0.5 * (left + right);
            }
        }
    }
}

fn add_structured_dissipator(
    plan: &PreparedLindbladPlan,
    rho: &[Complex64],
    out: &mut [Complex64],
) {
    let n = plan.n_states();
    for source in 0..n {
        let rate_source = plan.source_decay_rates[source];
        out[source * n + source] -= rate_source * rho[source * n + source];
        for col in (source + 1)..n {
            let rate = 0.5 * (rate_source + plan.source_decay_rates[col]);
            out[source * n + col] -= rate * rho[source * n + col];
        }
    }
    for (target, incoming) in plan.incoming_transfers_by_target.iter().enumerate() {
        let target_diag = target * n + target;
        for transfer in incoming {
            out[target_diag] += transfer.rate * rho[transfer.source * n + transfer.source];
        }
    }
}

fn add_structured_dissipator_upper(
    plan: &PreparedLindbladPlan,
    upper_layout: &UpperTriLayout,
    rho_upper: &[Complex64],
    out_upper: &mut [Complex64],
) {
    let n = upper_layout.n;
    for source in 0..n {
        let rate_source = plan.source_decay_rates[source];
        out_upper[upper_layout.index_unchecked(source, source)] -=
            rate_source * rho_upper[upper_layout.index_unchecked(source, source)];
        for col in (source + 1)..n {
            let rate = 0.5 * (rate_source + plan.source_decay_rates[col]);
            out_upper[upper_layout.index_unchecked(source, col)] -=
                rate * rho_upper[upper_layout.index_unchecked(source, col)];
        }
    }
    for (target, incoming) in plan.incoming_transfers_by_target.iter().enumerate() {
        let target_diag = upper_layout.index_unchecked(target, target);
        for transfer in incoming {
            out_upper[target_diag] += transfer.rate
                * rho_upper[upper_layout.index_unchecked(transfer.source, transfer.source)];
        }
    }
}

fn mirror_upper_to_lower(matrix: &mut [Complex64], n: usize) {
    for i in 0..n {
        matrix[i * n + i] = Complex64::new(matrix[i * n + i].re, 0.0);
        for j in (i + 1)..n {
            matrix[j * n + i] = matrix[i * n + j].conj();
        }
    }
}

/// Reads the clock only when profiling is enabled. `Instant::now()` maps to
/// QueryPerformanceCounter on Windows (~20-30 ns); the packed RHS takes a few
/// microseconds, so the unconditional timers were a measurable share of it.
#[inline(always)]
fn profile_timer(profile: &Option<&mut RhsProfileStats>) -> Option<Instant> {
    if profile.is_some() {
        Some(Instant::now())
    } else {
        None
    }
}

#[inline(always)]
fn add_elapsed(slot: &mut f64, start: Option<Instant>) {
    if let Some(start) = start {
        *slot += start.elapsed().as_secs_f64();
    }
}

pub struct RhsWorkspace {
    upper_layout: UpperTriLayout,
    rho: Vec<Complex64>,
    rho_upper: Vec<Complex64>,
    hamiltonian_upper: Vec<Complex64>,
    hamiltonian: Vec<Complex64>,
    drho: Vec<Complex64>,
    drho_upper: Vec<Complex64>,
    scratch: Vec<Complex64>,
    scratch_re: Vec<f64>,
    scratch_im: Vec<f64>,
    cpu_diagonal: Vec<f64>,
    h_sparse_values: Vec<Complex64>,
    expanded_coeff_values: Vec<Complex64>,
    expanded_term_values: Vec<Complex64>,
    expanded_term_values_re: Vec<f64>,
    expanded_term_values_im: Vec<f64>,
    parameter_values: Vec<RuntimeValue>,
    hamiltonian_temps: Vec<RuntimeValue>,
    eval_stack: Vec<RuntimeValue>,
    scalar_stack: Vec<Complex64>,
    parameter_overrides: Vec<(usize, RuntimeValue)>,
    split_input: Vec<Complex64>,
    split_output: Vec<Complex64>,
    upper_to_packed: Vec<PackedUpperIndex>,
    expanded_packed_inputs: Vec<PackedTermInput>,
    grouped_expanded_packed_inputs: GroupedPackedInputs,
    precomputed_expanded_packed_inputs: PrecomputedPackedInputs,
    partitioned_expanded_packed_inputs: PartitionedPackedInputs,
    /// Expanded terms whose coefficient depends on time. With a valid
    /// `ExpandedSplit` cache only these are refreshed on each call.
    expanded_dynamic_terms: Vec<usize>,
    hamiltonian_valid_for: Option<HamiltonianCache>,
    h_sparse_valid: bool,
}

/// Which of the workspace's mutually exclusive Hamiltonian caches currently holds
/// values for the cached time.
///
/// These caches are disjoint -- filling one leaves the others untouched -- so a
/// single `hamiltonian_valid: bool` was not enough to describe the state. Whichever
/// RHS flavour ran first set the flag, and the next flavour then skipped filling
/// *its own* cache and read it empty (or, for the partitioned variant, read
/// static coefficients that were still zero, which is silently wrong rather than
/// an error). Time-dependent plans also rely on it: `ExpandedSplit` (and the
/// partitioned variant) keep the static terms and refresh only the dynamic ones.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
enum HamiltonianCache {
    /// Dense `n x n` matrix in `hamiltonian`.
    Dense,
    /// Upper triangle in `hamiltonian_upper`.
    Upper,
    /// Complex per-term values in `expanded_term_values`.
    ExpandedComplex,
    /// Split real/imaginary per-term values in `expanded_term_values_re`/`_im`.
    ExpandedSplit,
    /// `ExpandedSplit`, plus the resolved static coefficients inside
    /// `partitioned_expanded_packed_inputs`. A superset, but kept distinct so
    /// arriving from `ExpandedSplit` still refreshes the static terms.
    ExpandedSplitPartitioned,
}

#[derive(Clone, Debug, Default)]
pub struct RhsProfileStats {
    pub calls: u64,
    pub total_seconds: f64,
    pub unpack_seconds: f64,
    pub parameter_eval_seconds: f64,
    pub hamiltonian_fill_seconds: f64,
    pub commutator_seconds: f64,
    pub dissipator_seconds: f64,
    pub pack_seconds: f64,
}

impl RhsWorkspace {
    pub fn new(plan: &PreparedLindbladPlan) -> Self {
        let n = plan.n_states();
        let matrix_len = n * n;
        let upper_layout = UpperTriLayout::new(n).expect("valid upper-triangle layout");
        let upper_to_packed = build_upper_to_packed_indices(n, &upper_layout);
        let expanded_packed_inputs = build_expanded_packed_inputs(plan, &upper_to_packed);
        let grouped_expanded_packed_inputs =
            build_grouped_expanded_packed_inputs(plan, &upper_to_packed);
        let precomputed_expanded_packed_inputs =
            build_precomputed_expanded_packed_inputs(plan, &upper_to_packed);
        let partitioned_expanded_packed_inputs =
            build_partitioned_expanded_packed_inputs(plan, &upper_to_packed);
        let expanded_term_capacity = plan
            .expanded_rhs_plan
            .as_ref()
            .map(|rhs_plan| rhs_plan.terms.len())
            .unwrap_or(0);
        let expanded_dynamic_terms = plan
            .expanded_rhs_plan
            .as_ref()
            .map(|rhs_plan| {
                rhs_plan
                    .terms
                    .iter()
                    .enumerate()
                    .filter(|(_, term)| match term.coeff_index {
                        // A coefficient without a classification is treated as
                        // dynamic, so a gap can only cost speed, never freeze it.
                        Some(index) => plan
                            .dynamic_hamiltonian_coefficients
                            .get(index)
                            .copied()
                            .unwrap_or(true),
                        None => false,
                    })
                    .map(|(index, _)| index)
                    .collect()
            })
            .unwrap_or_default();
        Self {
            upper_layout: upper_layout.clone(),
            rho: vec![Complex64::ZERO; matrix_len],
            rho_upper: vec![Complex64::ZERO; upper_layout.len()],
            hamiltonian_upper: vec![Complex64::ZERO; upper_layout.len()],
            hamiltonian: vec![Complex64::ZERO; matrix_len],
            drho: vec![Complex64::ZERO; matrix_len],
            drho_upper: vec![Complex64::ZERO; upper_layout.len()],
            scratch: vec![Complex64::ZERO; matrix_len],
            scratch_re: vec![0.0; matrix_len],
            scratch_im: vec![0.0; matrix_len],
            cpu_diagonal: if plan.cpu_kernel.is_original() {
                Vec::new()
            } else {
                vec![0.0; n]
            },
            h_sparse_values: vec![Complex64::ZERO; plan.hamiltonian_sparse_pattern.nnz],
            expanded_coeff_values: Vec::with_capacity(plan.hamiltonian_plan.coefficients.len()),
            expanded_term_values: Vec::with_capacity(expanded_term_capacity),
            expanded_term_values_re: Vec::with_capacity(expanded_term_capacity),
            expanded_term_values_im: Vec::with_capacity(expanded_term_capacity),
            parameter_values: Vec::with_capacity(plan.parameter_graph.slot_names.len()),
            hamiltonian_temps: Vec::with_capacity(plan.hamiltonian_plan.temps.len()),
            eval_stack: Vec::new(),
            scalar_stack: Vec::new(),
            parameter_overrides: Vec::new(),
            split_input: vec![Complex64::ZERO; matrix_len],
            split_output: vec![Complex64::ZERO; matrix_len],
            upper_to_packed,
            expanded_packed_inputs,
            grouped_expanded_packed_inputs,
            precomputed_expanded_packed_inputs,
            partitioned_expanded_packed_inputs,
            expanded_dynamic_terms,
            hamiltonian_valid_for: None,
            h_sparse_valid: false,
        }
    }

    pub fn set_scalar_parameter_overrides(
        &mut self,
        slot_indices: &[usize],
        values: &[Complex64],
    ) -> Result<(), String> {
        if slot_indices.len() != values.len() {
            return Err(format!(
                "parameter override slot count {} does not match value count {}",
                slot_indices.len(),
                values.len()
            ));
        }
        self.parameter_overrides.clear();
        self.parameter_overrides.reserve(slot_indices.len());
        for (&slot, &value) in slot_indices.iter().zip(values.iter()) {
            self.parameter_overrides
                .push((slot, RuntimeValue::Scalar(value)));
        }
        self.hamiltonian_valid_for = None;
        self.h_sparse_valid = false;
        Ok(())
    }

    fn evaluate_parameter_graph(
        &mut self,
        plan: &PreparedLindbladPlan,
        t: f64,
    ) -> Result<(), String> {
        plan.parameter_graph.evaluate_with_overrides_into(
            t,
            self.parameter_overrides.as_slice(),
            &mut self.parameter_values,
            &mut self.eval_stack,
            &mut self.scalar_stack,
        )
    }

    pub fn evaluate_runtime_expression_real(
        &mut self,
        plan: &PreparedLindbladPlan,
        expression: &crate::lindblad::eval::CompiledExpression,
        t: f64,
    ) -> Result<f64, String> {
        self.evaluate_parameter_graph(plan, t)?;
        let value = crate::lindblad::eval::eval_expression_into(
            expression,
            self.parameter_values.as_slice(),
            t,
            &[],
            &mut self.eval_stack,
        )?;
        match value {
            RuntimeValue::Scalar(value) => {
                if value.im.abs() > 1e-12 {
                    Err("event expression evaluated to a complex value".to_string())
                } else {
                    Ok(value.re)
                }
            }
            RuntimeValue::Tuple(_) => Err("event expression evaluated to a tuple".to_string()),
        }
    }
}

fn split_real_to_complex(input: &[f64], out: &mut [Complex64]) -> Result<(), String> {
    let n = out.len();
    if input.len() != 2 * n {
        return Err(format!(
            "expected split-real vector length {}, got {}",
            2 * n,
            input.len()
        ));
    }
    for idx in 0..n {
        out[idx] = Complex64::new(input[idx], input[n + idx]);
    }
    Ok(())
}

fn complex_to_split_real(input: &[Complex64], out: &mut [f64]) -> Result<(), String> {
    let n = input.len();
    if out.len() != 2 * n {
        return Err(format!(
            "expected split-real output length {}, got {}",
            2 * n,
            out.len()
        ));
    }
    for idx in 0..n {
        out[idx] = input[idx].re;
        out[n + idx] = input[idx].im;
    }
    Ok(())
}

fn rhs_from_workspace_rho(
    plan: &PreparedLindbladPlan,
    t: f64,
    mode: ExecutionMode,
    workspace: &mut RhsWorkspace,
    mut profile: Option<&mut RhsProfileStats>,
) -> Result<(), String> {
    let n = plan.n_states();
    if mode.is_expanded_sparse_like() && plan.expanded_rhs_plan.is_none() {
        return Err(
            "execution_mode='expanded_sparse' requires a decomposed Hamiltonian plan".to_string(),
        );
    }
    let total_start = profile_timer(&profile);
    // Which cache this mode is about to fill; see `HamiltonianCache`.
    let cache_kind = match mode {
        ExecutionMode::ReferenceDense | ExecutionMode::StructuredBlas => HamiltonianCache::Dense,
        ExecutionMode::StructuredUpper
        | ExecutionMode::ExperimentalStructuredSparseDense
        | ExecutionMode::ExperimentalStructuredSparseDenseDiag
        | ExecutionMode::ExperimentalStructuredSparseDenseSoa
        | ExecutionMode::ExperimentalStructuredSparseDenseSingleUnpack
        | ExecutionMode::ExperimentalStructuredSparseDenseDiagSoa
        | ExecutionMode::ExperimentalStructuredSparseDenseDiagSingleUnpack
        | ExecutionMode::ExperimentalStructuredSparseDenseSoaSingleUnpack
        | ExecutionMode::ExperimentalStructuredSparseDenseDiagSoaSingleUnpack => {
            HamiltonianCache::Upper
        }
        _ => HamiltonianCache::ExpandedComplex,
    };
    let can_skip = !plan.is_time_dependent && workspace.hamiltonian_valid_for == Some(cache_kind);
    let parameter_start = profile_timer(&profile);
    if !can_skip {
        workspace.evaluate_parameter_graph(plan, t)?;
    }
    if let Some(stats) = profile.as_mut() {
        add_elapsed(&mut stats.parameter_eval_seconds, parameter_start);
    }
    let hamiltonian_start = profile_timer(&profile);
    if !can_skip {
        match mode {
            ExecutionMode::ReferenceDense | ExecutionMode::StructuredBlas => {
                if plan.hamiltonian_plan.kind == crate::lindblad::plan::HamiltonianKind::Decomposed
                    && plan.hamiltonian_plan.dense_fill_mode
                        == crate::lindblad::plan::DenseFillMode::UpperExpand
                {
                    plan.hamiltonian_plan.fill_upper_into(
                        workspace.parameter_values.as_slice(),
                        t,
                        &mut workspace.hamiltonian_temps,
                        &mut workspace.eval_stack,
                        &mut workspace.scalar_stack,
                        &workspace.upper_layout,
                        workspace.hamiltonian_upper.as_mut_slice(),
                    )?;
                    workspace.upper_layout.expand_to_dense(
                        workspace.hamiltonian_upper.as_slice(),
                        workspace.hamiltonian.as_mut_slice(),
                    )?;
                } else {
                    plan.hamiltonian_plan.fill_into(
                        workspace.parameter_values.as_slice(),
                        t,
                        &mut workspace.hamiltonian_temps,
                        &mut workspace.eval_stack,
                        &mut workspace.scalar_stack,
                        workspace.hamiltonian.as_mut_slice(),
                    )?;
                }
            }
            ExecutionMode::StructuredUpper
            | ExecutionMode::ExperimentalStructuredSparseDense
            | ExecutionMode::ExperimentalStructuredSparseDenseDiag
            | ExecutionMode::ExperimentalStructuredSparseDenseSoa
            | ExecutionMode::ExperimentalStructuredSparseDenseSingleUnpack
            | ExecutionMode::ExperimentalStructuredSparseDenseDiagSoa
            | ExecutionMode::ExperimentalStructuredSparseDenseDiagSingleUnpack
            | ExecutionMode::ExperimentalStructuredSparseDenseSoaSingleUnpack
            | ExecutionMode::ExperimentalStructuredSparseDenseDiagSoaSingleUnpack => {
                plan.hamiltonian_plan.fill_upper_into(
                    workspace.parameter_values.as_slice(),
                    t,
                    &mut workspace.hamiltonian_temps,
                    &mut workspace.eval_stack,
                    &mut workspace.scalar_stack,
                    &workspace.upper_layout,
                    workspace.hamiltonian_upper.as_mut_slice(),
                )?;
            }
            ExecutionMode::ExpandedSparse
            | ExecutionMode::ExperimentalExpandedSparseBaselinePacked
            | ExecutionMode::ExperimentalExpandedSparseCurrentSplitInputs
            | ExecutionMode::ExperimentalExpandedSparseSplitCoefficients
            | ExecutionMode::ExperimentalExpandedSparseSplitInputs
            | ExecutionMode::ExperimentalExpandedSparsePrecomputedInputs => {
                plan.hamiltonian_plan
                    .evaluate_decomposed_coefficients_into(
                        workspace.parameter_values.as_slice(),
                        t,
                        &mut workspace.eval_stack,
                        &mut workspace.scalar_stack,
                        &mut workspace.expanded_coeff_values,
                    )?;
                fill_expanded_sparse_term_values(
                    plan.expanded_rhs_plan
                        .as_ref()
                        .expect("expanded RHS plan checked above"),
                    workspace.expanded_coeff_values.as_slice(),
                    &mut workspace.expanded_term_values,
                )?;
            }
        }
        workspace.hamiltonian_valid_for = Some(cache_kind);
        workspace.h_sparse_valid = false;
    }
    if let Some(stats) = profile.as_mut() {
        add_elapsed(&mut stats.hamiltonian_fill_seconds, hamiltonian_start);
    }
    let commutator_start = profile_timer(&profile);
    match mode {
        ExecutionMode::ReferenceDense => {
            // The reference path stays independent of any configured BLAS so it
            // can be used to check the zher2k path.
            workspace.drho.fill(Complex64::ZERO);
            add_commutator_dense(
                workspace.hamiltonian.as_slice(),
                workspace.rho.as_slice(),
                workspace.drho.as_mut_slice(),
                workspace.scratch.as_mut_slice(),
                n,
            );
        }
        ExecutionMode::StructuredBlas => {
            workspace.drho.fill(Complex64::ZERO);
            add_commutator(
                plan,
                workspace.hamiltonian.as_slice(),
                workspace.rho.as_slice(),
                workspace.drho.as_mut_slice(),
                workspace.scratch.as_mut_slice(),
                n,
            )?;
        }
        ExecutionMode::StructuredUpper => {
            workspace
                .upper_layout
                .clear(workspace.drho_upper.as_mut_slice())?;
            if !workspace.h_sparse_valid {
                fill_sparse_h_values(
                    &plan.hamiltonian_sparse_pattern,
                    &workspace.upper_layout,
                    workspace.hamiltonian_upper.as_slice(),
                    workspace.h_sparse_values.as_mut_slice(),
                );
                workspace.h_sparse_valid = true;
            }
            add_commutator_sparse_upper(
                &plan.hamiltonian_sparse_pattern,
                workspace.h_sparse_values.as_slice(),
                &workspace.upper_layout,
                workspace.rho_upper.as_slice(),
                workspace.drho_upper.as_mut_slice(),
            );
        }
        ExecutionMode::ExperimentalStructuredSparseDense => {
            workspace
                .upper_layout
                .clear(workspace.drho_upper.as_mut_slice())?;
            if !workspace.h_sparse_valid {
                fill_sparse_h_values(
                    &plan.hamiltonian_sparse_pattern,
                    &workspace.upper_layout,
                    workspace.hamiltonian_upper.as_slice(),
                    workspace.h_sparse_values.as_mut_slice(),
                );
                workspace.h_sparse_valid = true;
            }
            add_commutator_sparse_dense_upper(
                &plan.hamiltonian_sparse_pattern,
                workspace.h_sparse_values.as_slice(),
                workspace.rho.as_slice(),
                workspace.scratch.as_mut_slice(),
                &workspace.upper_layout,
                workspace.drho_upper.as_mut_slice(),
            );
        }
        ExecutionMode::ExperimentalStructuredSparseDenseDiag
        | ExecutionMode::ExperimentalStructuredSparseDenseSoa
        | ExecutionMode::ExperimentalStructuredSparseDenseSingleUnpack
        | ExecutionMode::ExperimentalStructuredSparseDenseDiagSoa
        | ExecutionMode::ExperimentalStructuredSparseDenseDiagSingleUnpack
        | ExecutionMode::ExperimentalStructuredSparseDenseSoaSingleUnpack
        | ExecutionMode::ExperimentalStructuredSparseDenseDiagSoaSingleUnpack => {
            workspace
                .upper_layout
                .clear(workspace.drho_upper.as_mut_slice())?;
            if !workspace.h_sparse_valid {
                fill_sparse_h_values(
                    &plan.hamiltonian_sparse_pattern,
                    &workspace.upper_layout,
                    workspace.hamiltonian_upper.as_slice(),
                    workspace.h_sparse_values.as_mut_slice(),
                );
                workspace.h_sparse_valid = true;
            }
            if mode.uses_soa_scratch() {
                add_commutator_sparse_dense_upper_soa(
                    &plan.hamiltonian_sparse_pattern,
                    workspace.h_sparse_values.as_slice(),
                    workspace.hamiltonian_upper.as_slice(),
                    workspace.rho.as_slice(),
                    workspace.scratch_re.as_mut_slice(),
                    workspace.scratch_im.as_mut_slice(),
                    &workspace.upper_layout,
                    workspace.drho_upper.as_mut_slice(),
                    mode.uses_diag_split(),
                )
            } else if mode.uses_diag_split() {
                add_commutator_sparse_dense_upper_diag(
                    &plan.hamiltonian_sparse_pattern,
                    workspace.h_sparse_values.as_slice(),
                    workspace.hamiltonian_upper.as_slice(),
                    workspace.rho.as_slice(),
                    workspace.scratch.as_mut_slice(),
                    &workspace.upper_layout,
                    workspace.drho_upper.as_mut_slice(),
                )
            } else {
                add_commutator_sparse_dense_upper(
                    &plan.hamiltonian_sparse_pattern,
                    workspace.h_sparse_values.as_slice(),
                    workspace.rho.as_slice(),
                    workspace.scratch.as_mut_slice(),
                    &workspace.upper_layout,
                    workspace.drho_upper.as_mut_slice(),
                )
            }
        }
        ExecutionMode::ExpandedSparse
        | ExecutionMode::ExperimentalExpandedSparseBaselinePacked
        | ExecutionMode::ExperimentalExpandedSparseCurrentSplitInputs
        | ExecutionMode::ExperimentalExpandedSparseSplitCoefficients
        | ExecutionMode::ExperimentalExpandedSparseSplitInputs
        | ExecutionMode::ExperimentalExpandedSparsePrecomputedInputs => {
            workspace
                .upper_layout
                .clear(workspace.drho_upper.as_mut_slice())?;
            add_expanded_sparse_rhs(
                plan.expanded_rhs_plan
                    .as_ref()
                    .expect("expanded RHS plan checked above"),
                workspace.expanded_term_values.as_slice(),
                workspace.rho_upper.as_slice(),
                workspace.drho_upper.as_mut_slice(),
            )?;
        }
    }
    if let Some(stats) = profile.as_mut() {
        add_elapsed(&mut stats.commutator_seconds, commutator_start);
    }
    let dissipator_start = profile_timer(&profile);
    match mode {
        ExecutionMode::ReferenceDense => add_dense_dissipator(
            plan,
            workspace.rho.as_slice(),
            workspace.drho.as_mut_slice(),
        ),
        ExecutionMode::StructuredBlas => add_structured_dissipator(
            plan,
            workspace.rho.as_slice(),
            workspace.drho.as_mut_slice(),
        ),
        ExecutionMode::StructuredUpper => add_structured_dissipator_upper(
            plan,
            &workspace.upper_layout,
            workspace.rho_upper.as_slice(),
            workspace.drho_upper.as_mut_slice(),
        ),
        ExecutionMode::ExperimentalStructuredSparseDense => add_structured_dissipator_upper(
            plan,
            &workspace.upper_layout,
            workspace.rho_upper.as_slice(),
            workspace.drho_upper.as_mut_slice(),
        ),
        ExecutionMode::ExperimentalStructuredSparseDenseDiag
        | ExecutionMode::ExperimentalStructuredSparseDenseSoa => add_structured_dissipator_upper(
            plan,
            &workspace.upper_layout,
            workspace.rho_upper.as_slice(),
            workspace.drho_upper.as_mut_slice(),
        ),
        ExecutionMode::ExperimentalStructuredSparseDenseDiagSoa => add_structured_dissipator_upper(
            plan,
            &workspace.upper_layout,
            workspace.rho_upper.as_slice(),
            workspace.drho_upper.as_mut_slice(),
        ),
        ExecutionMode::ExperimentalStructuredSparseDenseSingleUnpack => {
            add_structured_dissipator_upper_dense_rho(
                plan,
                &workspace.upper_layout,
                workspace.rho.as_slice(),
                workspace.drho_upper.as_mut_slice(),
            )
        }
        ExecutionMode::ExperimentalStructuredSparseDenseDiagSingleUnpack
        | ExecutionMode::ExperimentalStructuredSparseDenseSoaSingleUnpack
        | ExecutionMode::ExperimentalStructuredSparseDenseDiagSoaSingleUnpack => {
            add_structured_dissipator_upper_dense_rho(
                plan,
                &workspace.upper_layout,
                workspace.rho.as_slice(),
                workspace.drho_upper.as_mut_slice(),
            )
        }
        ExecutionMode::ExpandedSparse
        | ExecutionMode::ExperimentalExpandedSparseBaselinePacked
        | ExecutionMode::ExperimentalExpandedSparseCurrentSplitInputs
        | ExecutionMode::ExperimentalExpandedSparseSplitCoefficients
        | ExecutionMode::ExperimentalExpandedSparseSplitInputs
        | ExecutionMode::ExperimentalExpandedSparsePrecomputedInputs => {}
    }
    if let Some(stats) = profile.as_mut() {
        stats.calls += 1;
        add_elapsed(&mut stats.dissipator_seconds, dissipator_start);
        add_elapsed(&mut stats.total_seconds, total_start);
    }
    Ok(())
}

pub fn rhs_matrix_into_with_profile(
    plan: &PreparedLindbladPlan,
    rho: &[Complex64],
    t: f64,
    mode: ExecutionMode,
    workspace: &mut RhsWorkspace,
    out: &mut [Complex64],
    profile: Option<&mut RhsProfileStats>,
) -> Result<(), String> {
    let n = plan.n_states();
    if rho.len() != n * n {
        return Err(format!(
            "expected full matrix state length {}, got {}",
            n * n,
            rho.len()
        ));
    }
    if out.len() != n * n {
        return Err(format!(
            "expected full matrix rhs length {}, got {}",
            n * n,
            out.len()
        ));
    }
    match mode {
        ExecutionMode::ReferenceDense | ExecutionMode::StructuredBlas => {
            workspace.rho.copy_from_slice(rho);
        }
        ExecutionMode::ExperimentalStructuredSparseDense => {
            workspace.rho.copy_from_slice(rho);
            workspace
                .upper_layout
                .pack_from_dense(rho, workspace.rho_upper.as_mut_slice())?;
        }
        ExecutionMode::ExperimentalStructuredSparseDenseDiag
        | ExecutionMode::ExperimentalStructuredSparseDenseSoa
        | ExecutionMode::ExperimentalStructuredSparseDenseSingleUnpack
        | ExecutionMode::ExperimentalStructuredSparseDenseDiagSoa
        | ExecutionMode::ExperimentalStructuredSparseDenseDiagSingleUnpack
        | ExecutionMode::ExperimentalStructuredSparseDenseSoaSingleUnpack
        | ExecutionMode::ExperimentalStructuredSparseDenseDiagSoaSingleUnpack => {
            workspace.rho.copy_from_slice(rho);
            if !mode.uses_single_unpack() {
                workspace
                    .upper_layout
                    .pack_from_dense(rho, workspace.rho_upper.as_mut_slice())?;
            }
        }
        ExecutionMode::StructuredUpper
        | ExecutionMode::ExpandedSparse
        | ExecutionMode::ExperimentalExpandedSparseBaselinePacked
        | ExecutionMode::ExperimentalExpandedSparseCurrentSplitInputs
        | ExecutionMode::ExperimentalExpandedSparseSplitCoefficients
        | ExecutionMode::ExperimentalExpandedSparseSplitInputs
        | ExecutionMode::ExperimentalExpandedSparsePrecomputedInputs => {
            workspace
                .upper_layout
                .pack_from_dense(rho, workspace.rho_upper.as_mut_slice())?;
        }
    }
    rhs_from_workspace_rho(plan, t, mode, workspace, profile)?;
    match mode {
        ExecutionMode::ReferenceDense | ExecutionMode::StructuredBlas => {
            mirror_upper_to_lower(workspace.drho.as_mut_slice(), n);
            out.copy_from_slice(workspace.drho.as_slice());
        }
        ExecutionMode::ExperimentalStructuredSparseDense
        | ExecutionMode::ExperimentalStructuredSparseDenseDiag
        | ExecutionMode::ExperimentalStructuredSparseDenseSoa
        | ExecutionMode::ExperimentalStructuredSparseDenseSingleUnpack
        | ExecutionMode::ExperimentalStructuredSparseDenseDiagSoa
        | ExecutionMode::ExperimentalStructuredSparseDenseDiagSingleUnpack
        | ExecutionMode::ExperimentalStructuredSparseDenseSoaSingleUnpack
        | ExecutionMode::ExperimentalStructuredSparseDenseDiagSoaSingleUnpack
        | ExecutionMode::StructuredUpper
        | ExecutionMode::ExpandedSparse
        | ExecutionMode::ExperimentalExpandedSparseBaselinePacked
        | ExecutionMode::ExperimentalExpandedSparseCurrentSplitInputs
        | ExecutionMode::ExperimentalExpandedSparseSplitCoefficients
        | ExecutionMode::ExperimentalExpandedSparseSplitInputs
        | ExecutionMode::ExperimentalExpandedSparsePrecomputedInputs => {
            workspace
                .upper_layout
                .expand_to_dense(workspace.drho_upper.as_slice(), out)?;
        }
    }
    Ok(())
}

pub fn rhs_matrix_into(
    plan: &PreparedLindbladPlan,
    rho: &[Complex64],
    t: f64,
    mode: ExecutionMode,
    workspace: &mut RhsWorkspace,
    out: &mut [Complex64],
) -> Result<(), String> {
    rhs_matrix_into_with_profile(plan, rho, t, mode, workspace, out, None)
}

pub fn rhs_split_into_with_profile(
    plan: &PreparedLindbladPlan,
    split_state: &[f64],
    t: f64,
    mode: ExecutionMode,
    workspace: &mut RhsWorkspace,
    out: &mut [f64],
    profile: Option<&mut RhsProfileStats>,
) -> Result<(), String> {
    let mut input = std::mem::take(&mut workspace.split_input);
    let mut output = std::mem::take(&mut workspace.split_output);
    split_real_to_complex(split_state, input.as_mut_slice())?;
    rhs_matrix_into_with_profile(
        plan,
        input.as_slice(),
        t,
        mode,
        workspace,
        output.as_mut_slice(),
        profile,
    )?;
    let result = complex_to_split_real(output.as_slice(), out);
    workspace.split_input = input;
    workspace.split_output = output;
    result
}

pub fn build_split_jacobian_sparse(
    plan: &PreparedLindbladPlan,
    t: f64,
    mode: ExecutionMode,
    workspace: &mut RhsWorkspace,
    tol: f64,
) -> Result<(Vec<i64>, Vec<i64>, Vec<f64>), String> {
    let dim_complex = plan.n_states() * plan.n_states();
    let dim_split = 2 * dim_complex;
    let tol_abs = tol.abs();
    let mut rows = Vec::new();
    let mut cols = Vec::new();
    let mut values = Vec::new();
    let mut basis = vec![Complex64::ZERO; dim_complex];
    let mut output = vec![Complex64::ZERO; dim_complex];
    // The split RHS is only real-linear: `rhs_matrix_into` keeps the upper
    // triangle and conjugates it into the lower one, so f(i*e_k) != i*f(e_k).
    // Probe the real and imaginary unit separately to get each column.
    for col_complex in 0..dim_complex {
        for (probe, col) in [
            (Complex64::ONE, col_complex),
            (Complex64::I, dim_complex + col_complex),
        ] {
            basis[col_complex] = probe;
            rhs_matrix_into(
                plan,
                basis.as_slice(),
                t,
                mode,
                workspace,
                output.as_mut_slice(),
            )?;
            basis[col_complex] = Complex64::ZERO;
            for (row_complex, value) in output.iter().enumerate() {
                if value.re.abs() > tol_abs {
                    rows.push(row_complex as i64);
                    cols.push(col as i64);
                    values.push(value.re);
                }
                if value.im.abs() > tol_abs {
                    rows.push((dim_complex + row_complex) as i64);
                    cols.push(col as i64);
                    values.push(value.im);
                }
            }
        }
    }

    if rows.iter().any(|row| *row < 0 || *row >= dim_split as i64) {
        return Err("split Jacobian row index out of bounds".to_string());
    }
    if cols.iter().any(|col| *col < 0 || *col >= dim_split as i64) {
        return Err("split Jacobian column index out of bounds".to_string());
    }
    Ok((rows, cols, values))
}

/// Assemble the packed-real Jacobian directly from the expanded sparse plan.
///
/// The Lindblad RHS is linear in rho and the packed Hermitian encoding is real-linear,
/// so `build_packed_jacobian_sparse` recovers an exact Jacobian by probing basis
/// vectors. That is correct but costs `packed_len()` full RHS evaluations -- O(n^4) --
/// to recover a matrix with only ~1-2 nonzeros per column.
///
/// The superoperator is already assembled, though: `ExpandedSparseRhsPlan` is a
/// CSR-style sparse Liouvillian whose term indices are upper-triangle indices, and
/// `upper_to_packed` maps those to packed real slots. Each term is therefore a
/// Jacobian entry, and the whole matrix can be transcribed in O(nnz).
///
/// The dissipator is folded into the expanded terms (its arm in `rhs_from_workspace_rho`
/// is empty for the expanded modes), so walking `terms` covers the complete RHS.
///
/// Returns `Ok(None)` when the plan has no expanded representation -- an entrywise
/// Hamiltonian plan -- in which case only probing is possible.
pub fn build_packed_jacobian_analytic(
    plan: &PreparedLindbladPlan,
    t: f64,
    workspace: &mut RhsWorkspace,
    tol: f64,
) -> Result<Option<(Vec<i64>, Vec<i64>, Vec<f64>)>, String> {
    let Some(rhs_plan) = plan.expanded_rhs_plan.as_ref() else {
        return Ok(None);
    };

    // Same preamble the expanded RHS runs. This writes `parameter_values` and
    // `expanded_coeff_values` but none of the per-term caches, so it does not disturb
    // `hamiltonian_valid_for`: for a time-independent plan the coefficients are the
    // same at every t, and a time-dependent plan refills unconditionally anyway.
    workspace.evaluate_parameter_graph(plan, t)?;
    let mut coeff_values = std::mem::take(&mut workspace.expanded_coeff_values);
    let filled = plan.hamiltonian_plan.evaluate_decomposed_coefficients_into(
        workspace.parameter_values.as_slice(),
        t,
        &mut workspace.eval_stack,
        &mut workspace.scalar_stack,
        &mut coeff_values,
    );
    if let Err(err) = filled {
        workspace.expanded_coeff_values = coeff_values;
        return Err(err);
    }

    let upper_to_packed = workspace.upper_to_packed.as_slice();
    let output_len = rhs_plan.output_ptrs.len().saturating_sub(1);
    if output_len != upper_to_packed.len() {
        workspace.expanded_coeff_values = coeff_values;
        return Err(format!(
            "expanded RHS output_ptrs describe {} outputs, upper-triangle layout has {}",
            output_len,
            upper_to_packed.len()
        ));
    }

    let tol_abs = tol.abs();
    let mut rows: Vec<i64> = Vec::with_capacity(2 * rhs_plan.terms.len());
    let mut cols: Vec<i64> = Vec::with_capacity(2 * rhs_plan.terms.len());
    let mut values: Vec<f64> = Vec::with_capacity(2 * rhs_plan.terms.len());

    // Accumulate per output row before emitting, so terms sharing a (row, col) are
    // summed and thresholded exactly as a probed column would be.
    let mut row_re_entries: BTreeMap<usize, f64> = BTreeMap::new();
    let mut row_im_entries: BTreeMap<usize, f64> = BTreeMap::new();

    let mut result = Ok(());
    'outputs: for output_index in 0..output_len {
        row_re_entries.clear();
        row_im_entries.clear();
        let row = upper_to_packed[output_index];
        for term_index in rhs_plan.output_ptrs[output_index]..rhs_plan.output_ptrs[output_index + 1]
        {
            let coefficient =
                match expanded_sparse_term_value(rhs_plan, term_index, coeff_values.as_slice()) {
                    Ok(value) => value,
                    Err(err) => {
                        result = Err(err);
                        break 'outputs;
                    }
                };
            let term = &rhs_plan.terms[term_index];
            let input = upper_to_packed[term.input];
            if input.im == NO_PACKED_IMAG_INDEX {
                // Diagonal input: purely real, contributes only through its re slot.
                //   acc_re += c_re * v_re;  acc_im += c_im * v_re
                *row_re_entries.entry(input.re).or_insert(0.0) += coefficient.re;
                *row_im_entries.entry(input.re).or_insert(0.0) += coefficient.im;
            } else {
                // Off-diagonal input: v = v_re + i*s*v_im with s = -1 for a conjugated
                // input, and (c_re + i c_im) * v split into real and imaginary parts.
                let sign = if term.input_conj { -1.0 } else { 1.0 };
                *row_re_entries.entry(input.re).or_insert(0.0) += coefficient.re;
                *row_re_entries.entry(input.im).or_insert(0.0) += -coefficient.im * sign;
                *row_im_entries.entry(input.re).or_insert(0.0) += coefficient.im;
                *row_im_entries.entry(input.im).or_insert(0.0) += coefficient.re * sign;
            }
        }

        for (&col, &value) in row_re_entries.iter() {
            if value.abs() > tol_abs {
                rows.push(row.re as i64);
                cols.push(col as i64);
                values.push(value);
            }
        }
        // A diagonal output has no imaginary slot; `write_packed_upper_parts` drops
        // acc_im there, so the Jacobian must drop those rows too.
        if row.im != NO_PACKED_IMAG_INDEX {
            for (&col, &value) in row_im_entries.iter() {
                if value.abs() > tol_abs {
                    rows.push(row.im as i64);
                    cols.push(col as i64);
                    values.push(value);
                }
            }
        }
    }

    workspace.expanded_coeff_values = coeff_values;
    result?;
    Ok(Some((rows, cols, values)))
}

pub fn build_packed_jacobian_sparse(
    plan: &PreparedLindbladPlan,
    t: f64,
    mode: ExecutionMode,
    options: RhsOptions,
    workspace: &mut RhsWorkspace,
    tol: f64,
) -> Result<(Vec<i64>, Vec<i64>, Vec<f64>), String> {
    let dim = plan.layout.packed_len();
    let tol_abs = tol.abs();
    let mut rows = Vec::new();
    let mut cols = Vec::new();
    let mut values = Vec::new();
    let mut basis = vec![0.0_f64; dim];
    let mut output = vec![0.0_f64; dim];
    for col in 0..dim {
        basis[col] = 1.0;
        rhs_packed_into(
            plan,
            basis.as_slice(),
            t,
            mode,
            options,
            workspace,
            output.as_mut_slice(),
        )?;
        basis[col] = 0.0;
        for row in 0..dim {
            let value = output[row];
            if value.abs() > tol_abs {
                rows.push(row as i64);
                cols.push(col as i64);
                values.push(value);
            }
        }
    }
    Ok((rows, cols, values))
}

fn rhs_packed_expanded_sparse_into_with_profile(
    plan: &PreparedLindbladPlan,
    packed_state: &[f64],
    t: f64,
    _options: RhsOptions,
    workspace: &mut RhsWorkspace,
    out: &mut [f64],
    mut profile: Option<&mut RhsProfileStats>,
) -> Result<(), String> {
    let rhs_plan = plan.expanded_rhs_plan.as_ref().ok_or_else(|| {
        "execution_mode='expanded_sparse' requires a decomposed Hamiltonian plan".to_string()
    })?;
    if packed_state.len() != plan.layout.packed_len() || out.len() != plan.layout.packed_len() {
        return Err(format!(
            "expected packed input/output length {}, got {} and {}",
            plan.layout.packed_len(),
            packed_state.len(),
            out.len()
        ));
    }

    let total_start = profile_timer(&profile);
    let parameter_start = profile_timer(&profile);
    let initialize_static =
        workspace.hamiltonian_valid_for != Some(HamiltonianCache::ExpandedSplitPartitioned);
    if initialize_static || plan.is_time_dependent {
        workspace.evaluate_parameter_graph(plan, t)?;
    }
    if let Some(stats) = profile.as_mut() {
        add_elapsed(&mut stats.parameter_eval_seconds, parameter_start);
    }

    let hamiltonian_start = profile_timer(&profile);
    if initialize_static || plan.is_time_dependent {
        plan.hamiltonian_plan
            .evaluate_decomposed_coefficients_into(
                workspace.parameter_values.as_slice(),
                t,
                &mut workspace.eval_stack,
                &mut workspace.scalar_stack,
                &mut workspace.expanded_coeff_values,
            )?;
        if initialize_static {
            refresh_partitioned_static_terms(
                rhs_plan,
                workspace.expanded_coeff_values.as_slice(),
                &mut workspace.partitioned_expanded_packed_inputs,
            )?;
        }
        fill_partitioned_dynamic_term_values(
            rhs_plan,
            workspace.expanded_coeff_values.as_slice(),
            &workspace.partitioned_expanded_packed_inputs,
            &mut workspace.expanded_term_values_re,
            &mut workspace.expanded_term_values_im,
        )?;
        workspace.hamiltonian_valid_for = Some(HamiltonianCache::ExpandedSplitPartitioned);
        workspace.h_sparse_valid = false;
    }
    if let Some(stats) = profile.as_mut() {
        add_elapsed(&mut stats.hamiltonian_fill_seconds, hamiltonian_start);
    }

    let commutator_start = profile_timer(&profile);
    add_expanded_sparse_rhs_packed_partitioned(
        &workspace.partitioned_expanded_packed_inputs,
        workspace.expanded_term_values_re.as_slice(),
        workspace.expanded_term_values_im.as_slice(),
        workspace.upper_to_packed.as_slice(),
        packed_state,
        out,
    )?;
    if let Some(stats) = profile.as_mut() {
        add_elapsed(&mut stats.commutator_seconds, commutator_start);
        stats.calls += 1;
        add_elapsed(&mut stats.total_seconds, total_start);
    }
    Ok(())
}

fn rhs_packed_expanded_sparse_current_into_with_profile(
    plan: &PreparedLindbladPlan,
    packed_state: &[f64],
    t: f64,
    options: RhsOptions,
    workspace: &mut RhsWorkspace,
    out: &mut [f64],
    mut profile: Option<&mut RhsProfileStats>,
) -> Result<(), String> {
    let rhs_plan = plan.expanded_rhs_plan.as_ref().ok_or_else(|| {
        "execution_mode='expanded_sparse' requires a decomposed Hamiltonian plan".to_string()
    })?;
    if packed_state.len() != plan.layout.packed_len() {
        return Err(format!(
            "expected packed vector length {}, got {}",
            plan.layout.packed_len(),
            packed_state.len()
        ));
    }
    if out.len() != plan.layout.packed_len() {
        return Err(format!(
            "expected packed output length {}, got {}",
            plan.layout.packed_len(),
            out.len()
        ));
    }

    let total_start = profile_timer(&profile);
    let unpack_start = profile_timer(&profile);
    if let Some(stats) = profile.as_mut() {
        add_elapsed(&mut stats.unpack_seconds, unpack_start);
    }

    let can_skip = !plan.is_time_dependent
        && workspace.hamiltonian_valid_for == Some(HamiltonianCache::ExpandedSplit);
    let parameter_start = profile_timer(&profile);
    if !can_skip {
        workspace.evaluate_parameter_graph(plan, t)?;
    }
    if let Some(stats) = profile.as_mut() {
        add_elapsed(&mut stats.parameter_eval_seconds, parameter_start);
    }

    let hamiltonian_start = profile_timer(&profile);
    if !can_skip {
        refresh_expanded_split_term_values(plan, rhs_plan, t, workspace)?;
    }
    if let Some(stats) = profile.as_mut() {
        add_elapsed(&mut stats.hamiltonian_fill_seconds, hamiltonian_start);
    }

    let commutator_start = profile_timer(&profile);
    if options.use_split_input_rhs {
        add_expanded_sparse_rhs_packed_split_inputs(
            rhs_plan,
            workspace.expanded_term_values_re.as_slice(),
            workspace.expanded_term_values_im.as_slice(),
            workspace.upper_to_packed.as_slice(),
            &workspace.grouped_expanded_packed_inputs,
            packed_state,
            out,
        )?;
    } else {
        add_expanded_sparse_rhs_packed_split_coefficients(
            rhs_plan,
            workspace.expanded_term_values_re.as_slice(),
            workspace.expanded_term_values_im.as_slice(),
            workspace.upper_to_packed.as_slice(),
            workspace.expanded_packed_inputs.as_slice(),
            packed_state,
            out,
        )?;
    }
    if let Some(stats) = profile.as_mut() {
        add_elapsed(&mut stats.commutator_seconds, commutator_start);
    }

    let dissipator_start = profile_timer(&profile);
    if let Some(stats) = profile.as_mut() {
        stats.calls += 1;
        add_elapsed(&mut stats.dissipator_seconds, dissipator_start);
        add_elapsed(&mut stats.total_seconds, total_start);
    }
    Ok(())
}

fn rhs_packed_expanded_sparse_experimental_into_with_profile(
    plan: &PreparedLindbladPlan,
    packed_state: &[f64],
    t: f64,
    mode: ExecutionMode,
    workspace: &mut RhsWorkspace,
    out: &mut [f64],
    mut profile: Option<&mut RhsProfileStats>,
) -> Result<(), String> {
    let rhs_plan = plan.expanded_rhs_plan.as_ref().ok_or_else(|| {
        "execution_mode='expanded_sparse' requires a decomposed Hamiltonian plan".to_string()
    })?;
    if packed_state.len() != plan.layout.packed_len() {
        return Err(format!(
            "expected packed vector length {}, got {}",
            plan.layout.packed_len(),
            packed_state.len()
        ));
    }
    if out.len() != plan.layout.packed_len() {
        return Err(format!(
            "expected packed output length {}, got {}",
            plan.layout.packed_len(),
            out.len()
        ));
    }

    let total_start = profile_timer(&profile);
    let unpack_start = profile_timer(&profile);
    if let Some(stats) = profile.as_mut() {
        add_elapsed(&mut stats.unpack_seconds, unpack_start);
    }

    let can_skip = !plan.is_time_dependent
        && workspace.hamiltonian_valid_for == Some(HamiltonianCache::ExpandedSplit);
    let parameter_start = profile_timer(&profile);
    if !can_skip {
        workspace.evaluate_parameter_graph(plan, t)?;
    }
    if let Some(stats) = profile.as_mut() {
        add_elapsed(&mut stats.parameter_eval_seconds, parameter_start);
    }

    let hamiltonian_start = profile_timer(&profile);
    if !can_skip {
        refresh_expanded_split_term_values(plan, rhs_plan, t, workspace)?;
    }
    if let Some(stats) = profile.as_mut() {
        add_elapsed(&mut stats.hamiltonian_fill_seconds, hamiltonian_start);
    }

    let commutator_start = profile_timer(&profile);
    match mode {
        ExecutionMode::ExperimentalExpandedSparseSplitCoefficients => {
            add_expanded_sparse_rhs_packed_split_coefficients(
                rhs_plan,
                workspace.expanded_term_values_re.as_slice(),
                workspace.expanded_term_values_im.as_slice(),
                workspace.upper_to_packed.as_slice(),
                workspace.expanded_packed_inputs.as_slice(),
                packed_state,
                out,
            )?;
        }
        ExecutionMode::ExperimentalExpandedSparseSplitInputs => {
            add_expanded_sparse_rhs_packed_split_inputs(
                rhs_plan,
                workspace.expanded_term_values_re.as_slice(),
                workspace.expanded_term_values_im.as_slice(),
                workspace.upper_to_packed.as_slice(),
                &workspace.grouped_expanded_packed_inputs,
                packed_state,
                out,
            )?;
        }
        ExecutionMode::ExperimentalExpandedSparsePrecomputedInputs => {
            add_expanded_sparse_rhs_packed_precomputed_inputs(
                rhs_plan,
                workspace.expanded_term_values_re.as_slice(),
                workspace.expanded_term_values_im.as_slice(),
                workspace.upper_to_packed.as_slice(),
                &workspace.precomputed_expanded_packed_inputs,
                packed_state,
                out,
            )?;
        }
        _ => {
            return Err(format!(
                "unsupported experimental packed RHS mode: {mode:?}"
            ))
        }
    }
    if let Some(stats) = profile.as_mut() {
        add_elapsed(&mut stats.commutator_seconds, commutator_start);
    }

    let dissipator_start = profile_timer(&profile);
    if let Some(stats) = profile.as_mut() {
        stats.calls += 1;
        add_elapsed(&mut stats.dissipator_seconds, dissipator_start);
        add_elapsed(&mut stats.total_seconds, total_start);
    }
    Ok(())
}

pub(super) mod lanes;
pub(super) mod reduced;

#[inline]
fn prepare_sparse_hamiltonian(
    plan: &PreparedLindbladPlan,
    t: f64,
    workspace: &mut RhsWorkspace,
    mut profile: Option<&mut RhsProfileStats>,
) -> Result<(), String> {
    let can_skip =
        !plan.is_time_dependent && workspace.hamiltonian_valid_for == Some(HamiltonianCache::Upper);
    let parameter_start = profile_timer(&profile);
    if !can_skip {
        workspace.evaluate_parameter_graph(plan, t)?;
    }
    if let Some(stats) = profile.as_mut() {
        add_elapsed(&mut stats.parameter_eval_seconds, parameter_start);
    }
    let hamiltonian_start = profile_timer(&profile);
    if !can_skip {
        plan.hamiltonian_plan.fill_upper_into(
            &workspace.parameter_values,
            t,
            &mut workspace.hamiltonian_temps,
            &mut workspace.eval_stack,
            &mut workspace.scalar_stack,
            &workspace.upper_layout,
            &mut workspace.hamiltonian_upper,
        )?;
        workspace.hamiltonian_valid_for = Some(HamiltonianCache::Upper);
        workspace.h_sparse_valid = false;
    }
    if !workspace.h_sparse_valid {
        fill_sparse_h_values(
            &plan.hamiltonian_sparse_pattern,
            &workspace.upper_layout,
            &workspace.hamiltonian_upper,
            &mut workspace.h_sparse_values,
        );
        workspace.h_sparse_valid = true;
    }
    if let Some(stats) = profile.as_mut() {
        add_elapsed(&mut stats.hamiltonian_fill_seconds, hamiltonian_start);
    }
    Ok(())
}

/// Packed D+S+U fast path. Fused commutator/decay/packed stores are attributed
/// to commutator_seconds; they no longer have separate decay/packing passes.
fn rhs_packed_cpu_into_with_profile(
    plan: &PreparedLindbladPlan,
    packed_state: &[f64],
    t: f64,
    workspace: &mut RhsWorkspace,
    out: &mut [f64],
    mut profile: Option<&mut RhsProfileStats>,
) -> Result<(), String> {
    if out.len() != plan.layout.packed_len() {
        return Err("packed CPU RHS output length does not match n_states squared".into());
    }
    let unpack_start = profile_timer(&profile);
    plan.layout.unpack_into(packed_state, &mut workspace.rho)?;
    if let Some(stats) = profile.as_mut() {
        add_elapsed(&mut stats.unpack_seconds, unpack_start);
    }
    let total_start = profile_timer(&profile);
    prepare_sparse_hamiltonian(plan, t, workspace, profile.as_deref_mut())?;
    let commutator_start = profile_timer(&profile);
    crate::lindblad::cpu_kernel::packed_rhs(
        plan,
        &workspace.upper_layout,
        &workspace.hamiltonian_upper,
        &workspace.h_sparse_values,
        &workspace.rho,
        &mut workspace.scratch_re,
        &mut workspace.scratch_im,
        &mut workspace.cpu_diagonal,
        out,
    )?;
    if let Some(stats) = profile.as_mut() {
        stats.calls += 1;
        add_elapsed(&mut stats.commutator_seconds, commutator_start);
        add_elapsed(&mut stats.total_seconds, total_start);
    }
    Ok(())
}

pub fn rhs_packed_into_with_profile(
    plan: &PreparedLindbladPlan,
    packed_state: &[f64],
    t: f64,
    mode: ExecutionMode,
    options: RhsOptions,
    workspace: &mut RhsWorkspace,
    out: &mut [f64],
    mut profile: Option<&mut RhsProfileStats>,
) -> Result<(), String> {
    if mode == ExecutionMode::ExperimentalStructuredSparseDenseDiagSoaSingleUnpack
        && !plan.cpu_kernel.is_original()
    {
        return rhs_packed_cpu_into_with_profile(plan, packed_state, t, workspace, out, profile);
    }
    if mode == ExecutionMode::ExpandedSparse {
        if plan.n_states() <= PARTITIONED_PACKED_MAX_STATES {
            return rhs_packed_expanded_sparse_into_with_profile(
                plan,
                packed_state,
                t,
                options,
                workspace,
                out,
                profile,
            );
        }
        return rhs_packed_expanded_sparse_current_into_with_profile(
            plan,
            packed_state,
            t,
            options,
            workspace,
            out,
            profile,
        );
    }
    if mode == ExecutionMode::ExperimentalExpandedSparseCurrentSplitInputs {
        return rhs_packed_expanded_sparse_current_into_with_profile(
            plan,
            packed_state,
            t,
            options,
            workspace,
            out,
            profile,
        );
    }
    if matches!(
        mode,
        ExecutionMode::ExperimentalExpandedSparseSplitCoefficients
            | ExecutionMode::ExperimentalExpandedSparseSplitInputs
            | ExecutionMode::ExperimentalExpandedSparsePrecomputedInputs
    ) {
        return rhs_packed_expanded_sparse_experimental_into_with_profile(
            plan,
            packed_state,
            t,
            mode,
            workspace,
            out,
            profile,
        );
    }
    let unpack_start = profile_timer(&profile);
    match mode {
        ExecutionMode::ReferenceDense | ExecutionMode::StructuredBlas => {
            plan.layout
                .unpack_into(packed_state, workspace.rho.as_mut_slice())?;
        }
        ExecutionMode::ExperimentalStructuredSparseDense => {
            plan.layout
                .unpack_into(packed_state, workspace.rho.as_mut_slice())?;
            workspace
                .upper_layout
                .unpack_packed_state(packed_state, workspace.rho_upper.as_mut_slice())?;
        }
        ExecutionMode::ExperimentalStructuredSparseDenseDiag
        | ExecutionMode::ExperimentalStructuredSparseDenseSoa
        | ExecutionMode::ExperimentalStructuredSparseDenseSingleUnpack
        | ExecutionMode::ExperimentalStructuredSparseDenseDiagSoa
        | ExecutionMode::ExperimentalStructuredSparseDenseDiagSingleUnpack
        | ExecutionMode::ExperimentalStructuredSparseDenseSoaSingleUnpack
        | ExecutionMode::ExperimentalStructuredSparseDenseDiagSoaSingleUnpack => {
            plan.layout
                .unpack_into(packed_state, workspace.rho.as_mut_slice())?;
            if !mode.uses_single_unpack() {
                workspace
                    .upper_layout
                    .unpack_packed_state(packed_state, workspace.rho_upper.as_mut_slice())?;
            }
        }
        ExecutionMode::StructuredUpper
        | ExecutionMode::ExpandedSparse
        | ExecutionMode::ExperimentalExpandedSparseBaselinePacked
        | ExecutionMode::ExperimentalExpandedSparseCurrentSplitInputs
        | ExecutionMode::ExperimentalExpandedSparseSplitCoefficients
        | ExecutionMode::ExperimentalExpandedSparseSplitInputs
        | ExecutionMode::ExperimentalExpandedSparsePrecomputedInputs => {
            workspace
                .upper_layout
                .unpack_packed_state(packed_state, workspace.rho_upper.as_mut_slice())?;
        }
    }
    if let Some(stats) = profile.as_mut() {
        add_elapsed(&mut stats.unpack_seconds, unpack_start);
    }
    rhs_from_workspace_rho(plan, t, mode, workspace, profile.as_deref_mut())?;
    let pack_start = profile_timer(&profile);
    match mode {
        ExecutionMode::ReferenceDense | ExecutionMode::StructuredBlas => {
            plan.layout.pack_into(workspace.drho.as_slice(), out)?;
        }
        ExecutionMode::ExperimentalStructuredSparseDense
        | ExecutionMode::ExperimentalStructuredSparseDenseDiag
        | ExecutionMode::ExperimentalStructuredSparseDenseSoa
        | ExecutionMode::ExperimentalStructuredSparseDenseSingleUnpack
        | ExecutionMode::ExperimentalStructuredSparseDenseDiagSoa
        | ExecutionMode::ExperimentalStructuredSparseDenseDiagSingleUnpack
        | ExecutionMode::ExperimentalStructuredSparseDenseSoaSingleUnpack
        | ExecutionMode::ExperimentalStructuredSparseDenseDiagSoaSingleUnpack
        | ExecutionMode::StructuredUpper
        | ExecutionMode::ExpandedSparse
        | ExecutionMode::ExperimentalExpandedSparseBaselinePacked
        | ExecutionMode::ExperimentalExpandedSparseCurrentSplitInputs
        | ExecutionMode::ExperimentalExpandedSparseSplitCoefficients
        | ExecutionMode::ExperimentalExpandedSparseSplitInputs
        | ExecutionMode::ExperimentalExpandedSparsePrecomputedInputs => {
            workspace
                .upper_layout
                .pack_packed_state(workspace.drho_upper.as_slice(), out)?;
        }
    }
    if let Some(stats) = profile.as_mut() {
        add_elapsed(&mut stats.pack_seconds, pack_start);
    }
    Ok(())
}

pub fn rhs_packed_into(
    plan: &PreparedLindbladPlan,
    packed_state: &[f64],
    t: f64,
    mode: ExecutionMode,
    options: RhsOptions,
    workspace: &mut RhsWorkspace,
    out: &mut [f64],
) -> Result<(), String> {
    rhs_packed_into_with_profile(plan, packed_state, t, mode, options, workspace, out, None)
}

pub fn rhs_packed(
    plan: &PreparedLindbladPlan,
    packed_state: &[f64],
    t: f64,
    mode: ExecutionMode,
    options: RhsOptions,
) -> Result<Vec<f64>, String> {
    let mut workspace = RhsWorkspace::new(plan);
    let mut packed = vec![0.0; plan.layout.packed_len()];
    rhs_packed_into(
        plan,
        packed_state,
        t,
        mode,
        options,
        &mut workspace,
        packed.as_mut_slice(),
    )?;
    Ok(packed)
}
