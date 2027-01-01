//! The interpolated Liouvillian restricted to the coordinates a solve can reach.
//!
//! Dropped coordinates are exactly zero for the whole solve, or the complex
//! conjugate of one that is kept, so this changes the cost and not the equations.
use crate::effective_lindblad::plan::{
    EffectiveLindbladPlan, OperatorInterpolation, SparseOperator,
};
use crate::effective_lindblad::rhs::{
    evaluate_drives, find_interval_cached, EffectiveLindbladWorkspace,
};
use crate::ode::OdeRhs;

const OPERATORS: usize = 3;

pub struct ReducedLiouvillian {
    /// Kept coordinates plus one that stays zero and stands for all dropped ones.
    pub dim: usize,
    norm_dim: usize,
    row_ptrs: Vec<usize>,
    cols: Vec<usize>,
    /// Interval, operator, power, entry.
    coeffs: Vec<f64>,
    powers: usize,
    /// Kept coordinate and sign of every coordinate of the full split-real state.
    pub map: Vec<(usize, f64)>,
    pub y0: Vec<f64>,
}

/// Coordinate of the transposed element, and the sign it has in a Hermitian matrix.
fn transposed(k: usize, n: usize) -> (usize, f64) {
    let n2 = n * n;
    let (offset, sign) = if k < n2 { (0, 1.0) } else { (n2, -1.0) };
    let (i, j) = ((k - offset) / n, (k - offset) % n);
    (offset + j * n + i, sign)
}

fn is_hermitian(y: &[f64], n: usize) -> bool {
    let scale = y.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    (0..y.len()).all(|k| {
        let (t, sign) = transposed(k, n);
        (y[k] - sign * y[t]).abs() <= 1e-14 * scale
    })
}

fn keeps_hermiticity(op: &SparseOperator, n: usize) -> bool {
    let stride = op.nnz * 4;
    let mut scale = [0.0f64; 4];
    for (i, v) in op.pchip_coeffs.iter().enumerate() {
        scale[i % 4] = scale[i % 4].max(v.abs());
    }
    for row in 0..op.dim {
        let (partner_row, row_sign) = transposed(row, n);
        for ptr in op.row_ptrs[row]..op.row_ptrs[row + 1] {
            let (partner_col, col_sign) = transposed(op.col_indices[ptr], n);
            let partner = (op.row_ptrs[partner_row]..op.row_ptrs[partner_row + 1])
                .find(|&p| op.col_indices[p] == partner_col);
            for interval in 0..op.n_grid - 1 {
                for power in 0..4 {
                    let base = interval * stride + power;
                    let other = partner.map_or(0.0, |p| op.pchip_coeffs[base + p * 4]);
                    let value = op.pchip_coeffs[base + ptr * 4];
                    if (value - row_sign * col_sign * other).abs() > 1e-9 * scale[power] {
                        return false;
                    }
                }
            }
        }
    }
    true
}

impl ReducedLiouvillian {
    pub fn new(plan: &EffectiveLindbladPlan, y0: &[f64]) -> Result<Self, String> {
        let full = plan.real_dim;
        let n = plan.n_states;
        if y0.len() != full || full != 2 * n * n {
            return Err(format!(
                "expected state length {}, got {}",
                2 * n * n,
                y0.len()
            ));
        }
        let ops = [&plan.sparse_combined, &plan.sparse_opt, &plan.sparse_det];
        let fold = is_hermitian(y0, n) && ops.iter().all(|op| keeps_hermiticity(op, n));
        // Representative and sign of each coordinate; the upper triangle is kept.
        let representative: Vec<(usize, f64)> = (0..full)
            .map(|k| {
                let (t, sign) = transposed(k, n);
                match (fold, t.cmp(&k)) {
                    (false, _) | (true, std::cmp::Ordering::Greater) => (k, 1.0),
                    (true, std::cmp::Ordering::Less) => (t, sign),
                    (true, std::cmp::Ordering::Equal) => (k, if sign > 0.0 { 1.0 } else { 0.0 }),
                }
            })
            .collect();
        let is_kept = |k: usize| representative[k] == (k, 1.0);

        let mut reached: Vec<bool> = (0..full).map(|k| is_kept(k) && y0[k] != 0.0).collect();
        loop {
            let mut changed = false;
            for row in (0..full).filter(|&k| is_kept(k)) {
                if reached[row] {
                    continue;
                }
                if ops.iter().any(|op| {
                    op.col_indices[op.row_ptrs[row]..op.row_ptrs[row + 1]]
                        .iter()
                        .any(|&col| representative[col].1 != 0.0 && reached[representative[col].0])
                }) {
                    reached[row] = true;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }

        let kept: Vec<usize> = (0..full).filter(|&k| reached[k]).collect();
        let zero = kept.len();
        let mut position = vec![zero; full];
        for (i, &k) in kept.iter().enumerate() {
            position[k] = i;
        }
        let map: Vec<(usize, f64)> = representative
            .iter()
            .map(|&(k, sign)| match (position[k], sign) {
                (p, s) if p == zero || s == 0.0 => (zero, 0.0),
                found => found,
            })
            .collect();

        let mut row_ptrs = vec![0];
        let mut cols = Vec::new();
        for &row in &kept {
            let mut row_cols: Vec<usize> = ops
                .iter()
                .flat_map(|op| &op.col_indices[op.row_ptrs[row]..op.row_ptrs[row + 1]])
                .filter(|&&col| map[col].0 != zero)
                .map(|&col| map[col].0)
                .collect();
            row_cols.sort_unstable();
            row_cols.dedup();
            cols.extend(row_cols);
            row_ptrs.push(cols.len());
        }
        row_ptrs.push(cols.len());

        let nnz = cols.len();
        let powers = match plan.operator_interpolation {
            OperatorInterpolation::Linear
                if ops.iter().all(|op| {
                    op.pchip_coeffs
                        .chunks_exact(4)
                        .all(|c| c[2] == 0.0 && c[3] == 0.0)
                }) =>
            {
                2
            }
            _ => 4,
        };
        let intervals = plan.n_grid - 1;
        let mut coeffs = vec![0.0; intervals * OPERATORS * powers * nnz];
        for (o, op) in ops.iter().enumerate() {
            for (i, &row) in kept.iter().enumerate() {
                for ptr in op.row_ptrs[row]..op.row_ptrs[row + 1] {
                    let (col, sign) = map[op.col_indices[ptr]];
                    if col == zero {
                        continue;
                    }
                    let entry = row_ptrs[i]
                        + cols[row_ptrs[i]..row_ptrs[i + 1]]
                            .binary_search(&col)
                            .map_err(|_| "inconsistent sparse pattern".to_string())?;
                    for interval in 0..intervals {
                        for power in 0..powers {
                            coeffs[((interval * OPERATORS + o) * powers + power) * nnz + entry] +=
                                sign * op.pchip_coeffs[(interval * op.nnz + ptr) * 4 + power];
                        }
                    }
                }
            }
        }
        let mut reduced_y0: Vec<f64> = kept.iter().map(|&k| y0[k]).collect();
        reduced_y0.push(0.0);
        Ok(Self {
            dim: zero + 1,
            norm_dim: if fold { n * n } else { full },
            row_ptrs,
            cols,
            coeffs,
            powers,
            map,
            y0: reduced_y0,
        })
    }

    pub fn expand(&self, reduced: &[f64], out: &mut Vec<f64>) {
        for y in reduced.chunks_exact(self.dim) {
            out.extend(self.map.iter().map(|&(k, sign)| sign * y[k]));
        }
    }
}

#[inline(always)]
fn polynomial<const P: usize>(c: &[f64], nnz: usize, dx: f64, scale: [f64; 3], out: &mut [f64]) {
    let (combined, rest) = c.split_at(P * nnz);
    let (optical, detuning) = rest.split_at(P * nnz);
    let out = &mut out[..nnz];
    for (op, factor) in [combined, optical, detuning].into_iter().zip(scale) {
        if factor == 0.0 {
            continue;
        }
        let (c0, c1) = (&op[..nnz], &op[nnz..2 * nnz]);
        if P == 2 {
            for i in 0..nnz {
                out[i] += factor * (c0[i] + dx * c1[i]);
            }
        } else {
            let (c2, c3) = (&op[2 * nnz..3 * nnz], &op[3 * nnz..4 * nnz]);
            for i in 0..nnz {
                out[i] += factor * (c0[i] + dx * (c1[i] + dx * (c2[i] + dx * c3[i])));
            }
        }
    }
}

#[inline(always)]
fn interpolate(c: &[f64], powers: usize, nnz: usize, dx: f64, scale: [f64; 3], out: &mut [f64]) {
    out.fill(0.0);
    if powers == 2 {
        polynomial::<2>(c, nnz, dx, scale, out);
    } else {
        polynomial::<4>(c, nnz, dx, scale, out);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn interpolate_avx2(
    c: &[f64],
    powers: usize,
    nnz: usize,
    dx: f64,
    scale: [f64; 3],
    out: &mut [f64],
) {
    interpolate(c, powers, nnz, dx, scale, out);
}

pub struct ReducedRhs<'a> {
    plan: &'a EffectiveLindbladPlan,
    reduced: &'a ReducedLiouvillian,
    workspace: EffectiveLindbladWorkspace,
    values: Vec<f64>,
    /// Field, half Rabi rate and detuning that `values` belongs to.
    drives: Option<[f64; 3]>,
    avx2: bool,
}

impl<'a> ReducedRhs<'a> {
    pub fn new(
        plan: &'a EffectiveLindbladPlan,
        reduced: &'a ReducedLiouvillian,
        slot_indices: &[usize],
        values: &[f64],
    ) -> Result<Self, String> {
        let mut workspace = EffectiveLindbladWorkspace::new(plan);
        workspace.set_parameter_overrides(slot_indices, values)?;
        Ok(Self {
            plan,
            reduced,
            workspace,
            values: vec![0.0; reduced.cols.len()],
            drives: None,
            #[cfg(target_arch = "x86_64")]
            avx2: is_x86_feature_detected!("avx2"),
            #[cfg(not(target_arch = "x86_64"))]
            avx2: false,
        })
    }

    fn update_values(&mut self, t: f64) -> Result<(), String> {
        let (field, rabi, detuning) = evaluate_drives(self.plan, t, &mut self.workspace)?;
        let drives = [field, 0.5 * rabi, detuning];
        if self.drives == Some(drives) {
            return Ok(());
        }
        let (interval, _) = find_interval_cached(
            field,
            &self.plan.field_grid,
            &mut self.workspace.last_interval,
        )?;
        let dx = field - self.plan.field_grid[interval];
        let r = self.reduced;
        let nnz = r.cols.len();
        let size = OPERATORS * r.powers * nnz;
        let coeffs = &r.coeffs[interval * size..(interval + 1) * size];
        let scale = [1.0, drives[1], drives[2]];
        #[cfg(target_arch = "x86_64")]
        if self.avx2 {
            // SAFETY: AVX2 was detected; the function has no other requirement.
            unsafe { interpolate_avx2(coeffs, r.powers, nnz, dx, scale, &mut self.values) };
            self.drives = Some(drives);
            return Ok(());
        }
        interpolate(coeffs, r.powers, nnz, dx, scale, &mut self.values);
        self.drives = Some(drives);
        Ok(())
    }
}

impl OdeRhs for ReducedRhs<'_> {
    fn eval(&mut self, t: f64, y: &[f64], dy: &mut [f64]) -> Result<(), String> {
        self.update_values(t)?;
        let r = self.reduced;
        for (i, out) in dy[..r.dim].iter_mut().enumerate() {
            let range = r.row_ptrs[i]..r.row_ptrs[i + 1];
            *out = self.values[range.clone()]
                .iter()
                .zip(&r.cols[range])
                .map(|(value, &col)| value * y[col])
                .sum();
        }
        Ok(())
    }
    fn dim(&self) -> usize {
        self.reduced.dim
    }
    fn error_norm_dim(&self) -> usize {
        self.reduced.norm_dim
    }
}
