//! Exact invariant blocks for a Hermitian commutator with population transfers.
//! Diagonal decay damps coherences, but never creates cross-block coherences.
//! Use the union over the whole drive, never an instantaneous numerical H.
use super::{
    prepare_sparse_hamiltonian, DensityReduction, ExecutionMode, PreparedLindbladPlan, RhsWorkspace,
};
use crate::lindblad::ode_impl::LindbladRhs;
use crate::ode::{
    batch::{solve_with_workspace, AdaptiveWorkspace, OdeSolver},
    output::OdeOutput,
    OdeOptions, OdeRhs, OdeStats,
};
use num_complex::Complex64;

pub(super) struct Pair {
    pub(super) ij: usize,
    pub(super) ji: usize,
    pub(super) i: usize,
    pub(super) j: usize,
    pub(super) offset: usize,
}
pub(super) struct Edge {
    pub(super) dst: usize,
    pub(super) src: usize,
    pub(super) index: usize,
    pub(super) conjugate: bool,
}
pub(super) struct Block {
    pub(super) ids: Vec<usize>,
    pub(super) pairs: Vec<Pair>,
    pub(super) edges: Vec<Edge>,
}
pub(in crate::lindblad) struct Blocks {
    pub(super) groups: Vec<Block>,
    // Compact -> public packed indices, preserving the order of the RMS sum.
    pub(in crate::lindblad) map: Vec<usize>,
}

impl Blocks {
    pub(in crate::lindblad) fn new(plan: &PreparedLindbladPlan, auto: bool) -> Option<Self> {
        let n = plan.layout.n;
        let p = &plan.hamiltonian_sparse_pattern;
        let mut labels: Vec<_> = (0..n).collect();
        for i in 0..n {
            for &j in &p.col_indices[p.row_ptrs[i]..p.row_ptrs[i + 1]] {
                let (a, b) = (labels[i], labels[j]);
                if a != b {
                    for x in &mut labels {
                        if *x == b {
                            *x = a;
                        }
                    }
                }
            }
        }
        let mut members = vec![Vec::new(); n];
        for (i, &l) in labels.iter().enumerate() {
            members[l].push(i);
        }
        let retained: usize = members.iter().map(|m| m.len() * m.len()).sum();
        // Benchmarks show losses for nearly connected models. Only dispatch
        // automatically when at least half of the real coordinates disappear.
        if auto && retained > n * n / 2 {
            return None;
        }
        let mut map: Vec<_> = (0..n).collect();
        let mut offset = vec![0; n * n];
        let mut cursor = n;
        for i in 0..n {
            for j in i + 1..n {
                if labels[i] == labels[j] {
                    offset[i * n + j] = map.len();
                    map.extend([cursor, cursor + 1]);
                }
                cursor += 2;
            }
        }
        let mut groups = vec![];
        for ids in members.into_iter().filter(|v| !v.is_empty()) {
            let m = ids.len();
            let mut pairs = vec![];
            let mut edges = vec![];
            for (r, &i) in ids.iter().enumerate() {
                for (s, &j) in ids.iter().enumerate().skip(r + 1) {
                    pairs.push(Pair {
                        ij: r * m + s,
                        ji: s * m + r,
                        i,
                        j,
                        offset: offset[i * n + j],
                    });
                }
                // Preserve CSR then conjugated CSC summation order.
                for index in p.row_ptrs[i]..p.row_ptrs[i + 1] {
                    let j = p.col_indices[index];
                    if i != j {
                        edges.push(Edge {
                            dst: r * m,
                            src: ids.binary_search(&j).ok()? * m,
                            index,
                            conjugate: false,
                        });
                    }
                }
                for k in p.col_ptrs[i]..p.col_ptrs[i + 1] {
                    let j = p.row_indices_csc[k];
                    if i != j {
                        edges.push(Edge {
                            dst: r * m,
                            src: ids.binary_search(&j).ok()? * m,
                            index: p.csc_to_csr[k],
                            conjugate: true,
                        });
                    }
                }
            }
            groups.push(Block { ids, pairs, edges });
        }
        Some(Self { groups, map })
    }

    pub(in crate::lindblad) fn supports(&self, y: &[f64]) -> bool {
        let mut next = 0;
        for &index in &self.map {
            if y[next..index].iter().any(|&v| v != 0.) {
                return false;
            }
            next = index + 1;
        }
        y[next..].iter().all(|&v| v == 0.)
    }
}

struct Reduced<'a> {
    plan: &'a PreparedLindbladPlan,
    w: &'a mut RhsWorkspace,
    blocks: &'a Blocks,
}

impl Reduced<'_> {
    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma"))]
    unsafe fn calc(&mut self, y: &[f64], out: &mut [f64]) {
        let plan = self.plan;
        let w = &mut *self.w;
        let diag = |i| w.hamiltonian_upper[w.upper_layout.index_unchecked(i, i)].re;
        let (rho, a, b) = (&mut w.rho, &mut w.scratch_re, &mut w.scratch_im);
        for bl in &self.blocks.groups {
            let m = bl.ids.len();
            a[..m * m].fill(0.);
            b[..m * m].fill(0.);
            for (r, &i) in bl.ids.iter().enumerate() {
                rho[r * m + r] = Complex64::new(y[i], 0.);
            }
            for &Pair {
                ij, ji, offset: k, ..
            } in &bl.pairs
            {
                let z = Complex64::new(y[k], y[k + 1]);
                rho[ij] = z;
                rho[ji] = z.conj();
            }
            for &Edge {
                dst,
                src,
                index,
                conjugate,
            } in &bl.edges
            {
                let h = w.h_sparse_values[index];
                if h != Complex64::ZERO {
                    #[cfg(target_arch = "x86_64")]
                    crate::lindblad::cpu_kernel::avx2_fma_row(
                        if conjugate { h.conj() } else { h },
                        &rho[src..src + m],
                        &mut a[dst..dst + m],
                        &mut b[dst..dst + m],
                    );
                    #[cfg(not(target_arch = "x86_64"))]
                    unreachable!("reduced dispatch requires AVX2/FMA");
                }
            }
            for (r, &i) in bl.ids.iter().enumerate() {
                let mut z = 2. * b[r * m + r] - plan.source_decay_rates[i] * y[i];
                for tr in &plan.incoming_transfers_by_target[i] {
                    z += tr.rate * y[tr.source];
                }
                out[i] = z;
            }
            for &Pair {
                ij,
                ji,
                i,
                j,
                offset: k,
            } in &bl.pairs
            {
                let delta = diag(i) - diag(j);
                let rate = 0.5 * (plan.source_decay_rates[i] + plan.source_decay_rates[j]);
                out[k] = (delta * y[k + 1] + (b[ij] + b[ji])) - rate * y[k];
                out[k + 1] = ((a[ji] - a[ij]) - delta * y[k]) - rate * y[k + 1];
            }
        }
    }
}
impl OdeRhs for Reduced<'_> {
    fn dim(&self) -> usize {
        self.blocks.map.len()
    }
    fn error_norm_dim(&self) -> usize {
        self.plan.layout.packed_len()
    }
    fn eval(&mut self, t: f64, y: &[f64], out: &mut [f64]) -> Result<(), String> {
        prepare_sparse_hamiltonian(self.plan, t, self.w, None)?;
        // SAFETY: solve checks the runtime-resolved AVX2/FMA kernel.
        unsafe {
            self.calc(y, out);
        }
        Ok(())
    }
}

// Reconstruct only when an output is requested. Integral weights refer to
// populations, which retain their indices. The optional last entry is quadrature.
struct Expand<'a> {
    inner: &'a mut dyn OdeOutput,
    map: &'a [usize],
    full: Vec<f64>,
}
impl OdeOutput for Expand<'_> {
    fn initialize(&mut self, t: f64, y: &[f64]) {
        for (&i, &x) in self.map.iter().zip(y) {
            self.full[i] = x;
        }
        self.inner.initialize(t, &self.full[..self.full.len() - 1]);
    }
    fn push(&mut self, t: f64, y: &[f64]) {
        for (&i, &x) in self.map.iter().zip(y) {
            self.full[i] = x;
        }
        let n = self.full.len() - 1;
        if let Some(&v) = y.get(self.map.len()) {
            self.full[n] = v;
            self.inner.push(t, &self.full);
        } else {
            self.inner.push(t, &self.full[..n]);
        }
    }
    fn times(&self) -> &[f64] {
        self.inner.times()
    }
    fn solver_integral_weights(&self) -> Option<&[(usize, f64)]> {
        self.inner.solver_integral_weights()
    }
}

#[allow(clippy::too_many_arguments)]
pub(in crate::lindblad) fn solve<O: OdeOutput>(
    rhs: &mut LindbladRhs,
    y0: &[f64],
    t0: f64,
    t1: f64,
    options: &OdeOptions,
    output: &mut O,
    solver: OdeSolver,
    workspace: &mut AdaptiveWorkspace,
) -> Result<OdeStats, String> {
    let policy = rhs.rhs_options.density_reduction;
    let auto = policy == DensityReduction::Auto;
    let eligible = rhs.mode == ExecutionMode::ExperimentalStructuredSparseDenseDiagSoaSingleUnpack
        && rhs.plan.cpu_kernel.is_avx2_fma()
        && matches!(
            solver,
            OdeSolver::Dopri5 | OdeSolver::Tsit5 | OdeSolver::Dop853
        )
        && rhs.stop_event.is_none();
    if policy != DensityReduction::Off && eligible && y0.len() == rhs.dim() {
        if let Some(blocks) = rhs.blocks.get_or_init(|| Blocks::new(rhs.plan, auto)) {
            if blocks.supports(y0) {
                let compact: Vec<_> = blocks.map.iter().map(|&i| y0[i]).collect();
                let mut reduced = Reduced {
                    plan: rhs.plan,
                    w: &mut rhs.workspace,
                    blocks,
                };
                let mut expanded = Expand {
                    inner: output,
                    map: &blocks.map,
                    full: vec![0.; y0.len() + 1],
                };
                let mut stats = solve_with_workspace(
                    &mut reduced,
                    &compact,
                    t0,
                    t1,
                    options,
                    &mut expanded,
                    solver,
                    workspace,
                )?;
                stats.reduced_trajectories = 1;
                return Ok(stats);
            } else if !auto {
                return Err("density_reduction=on cannot discard cross-block coherences".into());
            }
        }
    }
    if policy == DensityReduction::On {
        return Err("density_reduction=on requires structured AVX2/FMA dopri5, tsit5 or dop853 without a stop event".into());
    }
    solve_with_workspace(rhs, y0, t0, t1, options, output, solver, workspace)
}
