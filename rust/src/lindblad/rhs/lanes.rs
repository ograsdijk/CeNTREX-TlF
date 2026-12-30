//! RHS with the trajectory index contiguous in memory. The off-diagonal
//! Hamiltonian is shared; diagonal energies may differ between lanes.
use super::reduced::{Blocks, Edge, Pair};
use super::{prepare_sparse_hamiltonian, PreparedLindbladPlan, RhsWorkspace};
use crate::ode::OdeRhs;
use num_complex::Complex64;

/// Diagonal energies of each lane relative to the first.
struct Shifts<'a, const L: usize> {
    slots: &'a [usize],
    rows: [&'a [Complex64]; L],
    coefficients: Vec<usize>,
    time_dependent: bool,
    valid: bool,
    workspace: RhsWorkspace,
    energies: Vec<f64>,
}

pub(crate) struct Group<'a, const L: usize> {
    shifts: Option<Shifts<'a, L>>,
    shift: Vec<[f64; L]>,
    blocks: Option<&'a Blocks>,
    plan: &'a PreparedLindbladPlan,
    workspace: RhsWorkspace,
    weights: Option<&'a [(usize, f64)]>,
    rho_re: Vec<[f64; L]>,
    rho_im: Vec<[f64; L]>,
    product_re: Vec<[f64; L]>,
    product_im: Vec<[f64; L]>,
}

impl<'a, const L: usize> Group<'a, L> {
    pub(crate) fn new(
        blocks: Option<&'a Blocks>,
        plan: &'a PreparedLindbladPlan,
        weights: Option<&'a [(usize, f64)]>,
    ) -> Result<Self, String> {
        if !plan.cpu_kernel.is_avx2_fma() {
            return Err(
                "simd_lanes requires an AVX2/FMA CPU and a plan resolving to avx2_fma".into(),
            );
        }
        let scratch = blocks.map_or(plan.layout.packed_len(), |b| {
            b.groups
                .iter()
                .map(|g| g.ids.len().pow(2))
                .max()
                .unwrap_or(0)
        });
        let zero = vec![[0.; L]; scratch];
        Ok(Self {
            shifts: None,
            shift: vec![[0.; L]; plan.layout.n],
            blocks,
            plan,
            workspace: RhsWorkspace::new(plan),
            weights,
            rho_re: zero.clone(),
            rho_im: zero.clone(),
            product_re: zero.clone(),
            product_im: zero,
        })
    }

    /// Set the parameters of every lane. Lanes may differ only in parameters
    /// that reach the Hamiltonian diagonal.
    pub(crate) fn set_parameters(
        &mut self,
        slots: &'a [usize],
        rows: [&'a [Complex64]; L],
    ) -> Result<(), String> {
        self.workspace
            .set_scalar_parameter_overrides(slots, rows[0])?;
        let varying: Vec<usize> = (0..slots.len())
            .filter(|&k| rows.iter().any(|r| r[k] != rows[0][k]))
            .map(|k| slots[k])
            .collect();
        if varying.is_empty() {
            return Ok(());
        }
        let coefficients = self
            .plan
            .hamiltonian_plan
            .diagonal_coefficients(&self.plan.parameter_graph, &varying)
            .ok_or("SIMD lanes differ in an off-diagonal Hamiltonian parameter")?;
        let time_dependent = coefficients
            .iter()
            .any(|&k| self.plan.dynamic_hamiltonian_coefficients[k]);
        self.shifts = Some(Shifts {
            slots,
            rows,
            coefficients,
            time_dependent,
            valid: false,
            workspace: RhsWorkspace::new(self.plan),
            energies: vec![0.; self.plan.layout.n],
        });
        Ok(())
    }

    fn update_shifts(&mut self, t: f64) -> Result<(), String> {
        let Some(s) = &mut self.shifts else {
            return Ok(());
        };
        if s.valid && !s.time_dependent {
            return Ok(());
        }
        for lane in 0..L {
            let w = &mut s.workspace;
            w.set_scalar_parameter_overrides(s.slots, s.rows[lane])?;
            w.evaluate_parameter_graph(self.plan, t)?;
            s.energies.fill(0.);
            self.plan.hamiltonian_plan.add_diagonal(
                &s.coefficients,
                &w.parameter_values,
                t,
                &mut w.eval_stack,
                &mut w.scalar_stack,
                &mut s.energies,
            )?;
            for (shift, &energy) in self.shift.iter_mut().zip(&s.energies) {
                shift[lane] = energy;
            }
        }
        for shift in &mut self.shift {
            let first = shift[0];
            for v in shift {
                *v -= first;
            }
        }
        s.valid = true;
        Ok(())
    }

    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma"))]
    unsafe fn apply<const SHIFTED: bool>(&mut self, y: &[[f64; L]], out: &mut [[f64; L]]) {
        let plan = self.plan;
        let workspace = &self.workspace;
        let shift = &self.shift;
        let n = plan.layout.n;
        let p = &plan.hamiltonian_sparse_pattern;
        let (rho_re, rho_im, product_re, product_im) = (
            &mut self.rho_re,
            &mut self.rho_im,
            &mut self.product_re,
            &mut self.product_im,
        );
        if let Some(blocks) = self.blocks {
            // Reuse the same scratch for successive blocks. Population indices
            // remain global so transfers between blocks need no remapping.
            let diag =
                |i| workspace.hamiltonian_upper[workspace.upper_layout.index_unchecked(i, i)].re;
            let split = |i: usize, j: usize| -> [f64; L] {
                let d = diag(i) - diag(j);
                if SHIFTED {
                    std::array::from_fn(|l| d + (shift[i][l] - shift[j][l]))
                } else {
                    [d; L]
                }
            };
            for bl in &blocks.groups {
                let m = bl.ids.len();
                for (r, &i) in bl.ids.iter().enumerate() {
                    rho_re[r * m + r] = y[i];
                    rho_im[r * m + r] = [0.; L];
                }
                for &Pair {
                    ij, ji, offset: k, ..
                } in &bl.pairs
                {
                    rho_re[ij] = y[k];
                    rho_re[ji] = y[k];
                    rho_im[ij] = y[k + 1];
                    rho_im[ji] = y[k + 1].map(|v| -v);
                }
                product_re[..m * m].fill([0.; L]);
                product_im[..m * m].fill([0.; L]);
                for &Edge {
                    dst,
                    src,
                    index,
                    conjugate,
                } in &bl.edges
                {
                    let mut h = workspace.h_sparse_values[index];
                    if h == Complex64::ZERO {
                        continue;
                    }
                    if conjugate {
                        h = h.conj();
                    }
                    let ar = &mut product_re[dst..dst + m];
                    let ai = &mut product_im[dst..dst + m];
                    let rr = &rho_re[src..src + m];
                    let ri = &rho_im[src..src + m];
                    for j in 0..m {
                        for l in 0..L {
                            ar[j][l] = (-h.im).mul_add(ri[j][l], h.re.mul_add(rr[j][l], ar[j][l]));
                            ai[j][l] = h.im.mul_add(rr[j][l], h.re.mul_add(ri[j][l], ai[j][l]));
                        }
                    }
                }
                for (r, &i) in bl.ids.iter().enumerate() {
                    let rate = plan.source_decay_rates[i];
                    for l in 0..L {
                        out[i][l] = 2. * product_im[r * m + r][l] - rate * y[i][l];
                    }
                    for tr in &plan.incoming_transfers_by_target[i] {
                        for l in 0..L {
                            out[i][l] += tr.rate * y[tr.source][l];
                        }
                    }
                }
                for &Pair {
                    ij,
                    ji,
                    i,
                    j,
                    offset: k,
                } in &bl.pairs
                {
                    let d = split(i, j);
                    let g = 0.5 * (plan.source_decay_rates[i] + plan.source_decay_rates[j]);
                    for l in 0..L {
                        out[k][l] = d[l] * y[k + 1][l] + product_im[ij][l] + product_im[ji][l]
                            - g * y[k][l];
                        out[k + 1][l] = product_re[ji][l]
                            - product_re[ij][l]
                            - d[l] * y[k][l]
                            - g * y[k + 1][l];
                    }
                }
            }
        } else {
            // Reconstruct both triangles from the packed Hermitian coordinates.
            let mut cursor = n;
            for i in 0..n {
                rho_re[i * n + i] = y[i];
                for j in i + 1..n {
                    rho_re[i * n + j] = y[cursor];
                    rho_re[j * n + i] = y[cursor];
                    rho_im[i * n + j] = y[cursor + 1];
                    rho_im[j * n + i] = y[cursor + 1].map(|v| -v);
                    cursor += 2;
                }
            }
            // Multiply the off-diagonal Hamiltonian by all density matrices together.
            let hs = &workspace.h_sparse_values;
            for i in 0..n {
                let ar = &mut product_re[i * n..(i + 1) * n];
                let ai = &mut product_im[i * n..(i + 1) * n];
                ar.fill([0.; L]);
                ai.fill([0.; L]);

                let upper = (p.row_ptrs[i]..p.row_ptrs[i + 1]).map(|x| (p.col_indices[x], hs[x]));
                let lower = (p.col_ptrs[i]..p.col_ptrs[i + 1])
                    .map(|x| (p.row_indices_csc[x], hs[p.csc_to_csr[x]].conj()));
                for (k, h) in upper.chain(lower) {
                    if k == i || h == Complex64::ZERO {
                        continue;
                    }
                    let rr = &rho_re[k * n..(k + 1) * n];
                    let ri = &rho_im[k * n..(k + 1) * n];
                    for j in 0..n {
                        for l in 0..L {
                            ar[j][l] = (-h.im).mul_add(ri[j][l], h.re.mul_add(rr[j][l], ar[j][l]));
                            ai[j][l] = h.im.mul_add(rr[j][l], h.re.mul_add(ri[j][l], ai[j][l]));
                        }
                    }
                }
            }
            // Fold in diagonal energies and decay while packing -i[H, rho].
            let diag =
                |i| workspace.hamiltonian_upper[workspace.upper_layout.index_unchecked(i, i)].re;
            let split = |i: usize, j: usize| -> [f64; L] {
                let d = diag(i) - diag(j);
                if SHIFTED {
                    std::array::from_fn(|l| d + (shift[i][l] - shift[j][l]))
                } else {
                    [d; L]
                }
            };
            cursor = n;
            for i in 0..n {
                let rate = plan.source_decay_rates[i];
                for l in 0..L {
                    out[i][l] = 2. * product_im[i * n + i][l] - rate * y[i][l];
                }
                for tr in &plan.incoming_transfers_by_target[i] {
                    for l in 0..L {
                        out[i][l] += tr.rate * y[tr.source][l];
                    }
                }
                for j in i + 1..n {
                    let d = split(i, j);
                    let g = 0.5 * (rate + plan.source_decay_rates[j]);
                    for l in 0..L {
                        out[cursor][l] = d[l] * y[cursor + 1][l]
                            + product_im[i * n + j][l]
                            + product_im[j * n + i][l]
                            - g * y[cursor][l];
                        out[cursor + 1][l] = product_re[j * n + i][l]
                            - product_re[i * n + j][l]
                            - d[l] * y[cursor][l]
                            - g * y[cursor + 1][l];
                    }
                    cursor += 2;
                }
            }
        }
        if let Some(weights) = self.weights {
            for lane in 0..L {
                out[self.error_control_dim() / L][lane] =
                    weights.iter().map(|&(i, w)| w * y[i][lane]).sum();
            }
        }
    }
}
impl<const L: usize> OdeRhs for Group<'_, L> {
    const LANES: usize = L;
    fn dim(&self) -> usize {
        self.error_control_dim() + usize::from(self.weights.is_some()) * L
    }
    fn error_control_dim(&self) -> usize {
        self.blocks
            .map_or(self.plan.layout.packed_len(), |b| b.map.len())
            * L
    }
    fn error_norm_dim(&self) -> usize {
        self.plan.layout.packed_len() * L
    }
    fn eval(&mut self, t: f64, y: &[f64], out: &mut [f64]) -> Result<(), String> {
        prepare_sparse_hamiltonian(self.plan, t, &mut self.workspace, None)?;
        self.update_shifts(t)?;
        let (y, out) = (y.as_chunks::<L>().0, out.as_chunks_mut::<L>().0);
        // SAFETY: new requires the plan's runtime-validated AVX2/FMA kernel.
        unsafe {
            if self.shifts.is_some() {
                self.apply::<true>(y, out);
            } else {
                self.apply::<false>(y, out);
            }
        }
        Ok(())
    }
}
