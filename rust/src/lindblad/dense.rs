//! Static Lindblad propagation in a real eigenbasis, on native threads.
//!
//! This is the scan path of `solver="dense_eig"`. It follows `_factor` and
//! `evaluate` in `centrex_tlf/lindblad/dense.py`: exact reachability reduction,
//! eigendecomposition of the active block, conditioning and residual checks,
//! and analytic sink feed. LAPACK and BLAS are the ones SciPy ships; Python
//! passes the addresses published by `scipy.linalg.cython_lapack` and
//! `cython_blas`. The caller limits BLAS to one thread.

use crate::lindblad::plan::PreparedLindbladPlan;
use crate::lindblad::rhs::{build_packed_jacobian_analytic, RhsWorkspace};
use num_complex::Complex64;
use numpy::{
    PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::ffi::c_char;
use std::sync::Mutex;
use std::time::Instant;

type Dgeev = unsafe extern "C" fn(
    *mut c_char,
    *mut c_char,
    *mut i32,
    *mut f64,
    *mut i32,
    *mut f64,
    *mut f64,
    *mut f64,
    *mut i32,
    *mut f64,
    *mut i32,
    *mut f64,
    *mut i32,
    *mut i32,
);
type Dgetrf = unsafe extern "C" fn(*mut i32, *mut i32, *mut f64, *mut i32, *mut i32, *mut i32);
type Dgetrs = unsafe extern "C" fn(
    *mut c_char,
    *mut i32,
    *mut i32,
    *mut f64,
    *mut i32,
    *mut i32,
    *mut f64,
    *mut i32,
    *mut i32,
);
type Dgecon = unsafe extern "C" fn(
    *mut c_char,
    *mut i32,
    *mut f64,
    *mut i32,
    *mut f64,
    *mut f64,
    *mut f64,
    *mut i32,
    *mut i32,
);
type Dgemm = unsafe extern "C" fn(
    *mut c_char,
    *mut c_char,
    *mut i32,
    *mut i32,
    *mut i32,
    *mut f64,
    *mut f64,
    *mut i32,
    *mut f64,
    *mut i32,
    *mut f64,
    *mut f64,
    *mut i32,
);

#[derive(Clone, Copy)]
struct Lapack {
    geev: Dgeev,
    getrf: Dgetrf,
    getrs: Dgetrs,
    gecon: Dgecon,
    gemm: Dgemm,
}

const STAT_COLUMNS: usize = 8;
const MIN_RCOND: f64 = 1e-12;
const MAX_RESIDUAL: f64 = 1e-10;
/// Upper bound on the mode table held by one thread, in f64 values.
const MODE_VALUES: usize = 1_000_000;

fn char_arg(value: u8) -> c_char {
    value as c_char
}

impl Lapack {
    /// Eigenvalues and right eigenvectors. A conjugate pair is returned as the
    /// real and imaginary parts of one vector in adjacent columns, which is the
    /// real eigenbasis used below.
    fn eig(
        &self,
        a: &mut [f64],
        m: usize,
        wr: &mut [f64],
        wi: &mut [f64],
        v: &mut [f64],
    ) -> Result<(), String> {
        assert!(a.len() == m * m && v.len() == m * m && wr.len() == m && wi.len() == m);
        let (mut n, mut one, mut info) = (m as i32, 1_i32, 0_i32);
        let (mut left, mut right) = (char_arg(b'N'), char_arg(b'V'));
        let mut unused = 0.0_f64;
        let mut size = [0.0_f64];
        let mut lwork = -1_i32;
        let mut work: Vec<f64>;
        // SAFETY: lengths are asserted above; the first call only queries the
        // workspace size, which the second call then provides.
        unsafe {
            (self.geev)(
                &mut left,
                &mut right,
                &mut n,
                a.as_mut_ptr(),
                &mut { n },
                wr.as_mut_ptr(),
                wi.as_mut_ptr(),
                &mut unused,
                &mut one,
                v.as_mut_ptr(),
                &mut { n },
                size.as_mut_ptr(),
                &mut lwork,
                &mut info,
            );
            work = vec![0.0; (size[0] as usize).max(4 * m)];
            lwork = work.len() as i32;
            (self.geev)(
                &mut left,
                &mut right,
                &mut n,
                a.as_mut_ptr(),
                &mut { n },
                wr.as_mut_ptr(),
                wi.as_mut_ptr(),
                &mut unused,
                &mut one,
                v.as_mut_ptr(),
                &mut { n },
                work.as_mut_ptr(),
                &mut lwork,
                &mut info,
            );
        }
        if info == 0 {
            Ok(())
        } else {
            Err(format!("dgeev returned {info}"))
        }
    }

    /// LU factorization in place, returning pivots and the reciprocal condition.
    fn factor(&self, lu: &mut [f64], m: usize) -> Result<(Vec<i32>, f64), String> {
        assert_eq!(lu.len(), m * m);
        let mut norm = lu
            .chunks_exact(m)
            .map(|column| column.iter().map(|x| x.abs()).sum::<f64>())
            .fold(0.0, f64::max);
        let mut pivots = vec![0_i32; m];
        let (mut work, mut iwork) = (vec![0.0; 4 * m], vec![0_i32; m]);
        let (mut n, mut info, mut rcond) = (m as i32, 0_i32, 0.0_f64);
        // SAFETY: buffers have the sizes LAPACK documents for an m x m matrix.
        unsafe {
            (self.getrf)(
                &mut n,
                &mut { n },
                lu.as_mut_ptr(),
                &mut { n },
                pivots.as_mut_ptr(),
                &mut info,
            );
            if info != 0 {
                return Err("singular eigenbasis".to_string());
            }
            (self.gecon)(
                &mut char_arg(b'1'),
                &mut n,
                lu.as_mut_ptr(),
                &mut { n },
                &mut norm,
                &mut rcond,
                work.as_mut_ptr(),
                iwork.as_mut_ptr(),
                &mut info,
            );
        }
        if info != 0 || !rcond.is_finite() || rcond < MIN_RCOND {
            return Err("ill-conditioned eigenbasis".to_string());
        }
        Ok((pivots, rcond))
    }

    fn solve(&self, lu: &mut [f64], pivots: &mut [i32], rhs: &mut [f64]) -> Result<(), String> {
        let m = pivots.len();
        assert!(lu.len() == m * m && rhs.len() % m == 0);
        let (mut n, mut count, mut info) = (m as i32, (rhs.len() / m) as i32, 0_i32);
        // SAFETY: lengths are asserted above.
        unsafe {
            (self.getrs)(
                &mut char_arg(b'N'),
                &mut n,
                &mut count,
                lu.as_mut_ptr(),
                &mut { n },
                pivots.as_mut_ptr(),
                rhs.as_mut_ptr(),
                &mut { n },
                &mut info,
            );
        }
        if info == 0 {
            Ok(())
        } else {
            Err(format!("dgetrs returned {info}"))
        }
    }

    /// `out += a @ b`, all column-major, with `a` of shape (rows, inner).
    fn multiply_add(&self, a: &mut [f64], b: &mut [f64], out: &mut [f64], inner: usize) {
        if a.is_empty() || b.is_empty() {
            return;
        }
        let (rows, cols) = (a.len() / inner, b.len() / inner);
        assert!(a.len() == rows * inner && b.len() == cols * inner && out.len() == rows * cols);
        let (mut r, mut c, mut k) = (rows as i32, cols as i32, inner as i32);
        // SAFETY: lengths are asserted above.
        unsafe {
            (self.gemm)(
                &mut char_arg(b'N'),
                &mut char_arg(b'N'),
                &mut r,
                &mut c,
                &mut k,
                &mut 1.0,
                a.as_mut_ptr(),
                &mut { r },
                b.as_mut_ptr(),
                &mut { k },
                &mut 1.0,
                out.as_mut_ptr(),
                &mut { r },
            );
        }
    }
}

fn expm1(z: Complex64) -> Complex64 {
    let half = (0.5 * z.im).sin();
    Complex64::new(
        z.re.exp_m1() * z.im.cos() - 2.0 * half * half,
        z.re.exp() * z.im.sin(),
    )
}

/// `exp(w t)` and its first and second time integrals from zero.
fn phi(w: Complex64, t: f64, order: usize) -> Complex64 {
    let wt = w * t;
    match order {
        0 => wt.exp(),
        1 if wt.norm() < 1e-7 => t * (1.0 + wt / 2.0 + wt * wt / 6.0),
        1 => expm1(wt) / w,
        _ if wt.norm() < 1e-4 => t * t * (0.5 + wt / 6.0 + wt * wt / 24.0 + wt * wt * wt / 120.0),
        _ => (expm1(wt) - wt) / (w * w),
    }
}

/// Largest absolute row sum over deterministic sign combinations of
/// `A V - V W`, relative to `|A| |V|`. Costs O(m^2) instead of a full product.
fn residual(a: &[f64], v: &[f64], wr: &[f64], wi: &[f64]) -> f64 {
    let m = wr.len();
    let mut a_norm = vec![0.0; m];
    for column in a.chunks_exact(m) {
        for (sum, x) in a_norm.iter_mut().zip(column) {
            *sum += x.abs();
        }
    }
    let (mut u_sum, mut r_sum) = (vec![0.0; m], vec![0.0; m]);
    let (mut u, mut r) = (vec![0.0; m], vec![0.0; m]);
    let mut seed = 0x9E37_79B9_7F4A_7C15_u64;
    let mut sign = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        if seed >> 63 == 0 {
            1.0
        } else {
            -1.0
        }
    };
    for _ in 0..m.min(8) {
        u.fill(0.0);
        r.fill(0.0);
        let mut j = 0;
        while j < m {
            let x = &v[j * m..(j + 1) * m];
            if wi[j] == 0.0 {
                let p: f64 = sign();
                for i in 0..m {
                    u[i] += p * x[i];
                    r[i] -= p * wr[j] * x[i];
                }
                j += 1;
            } else {
                let y = &v[(j + 1) * m..(j + 2) * m];
                let (p, q, g, h) = (sign(), sign(), wr[j], wi[j]);
                for i in 0..m {
                    u[i] += p * x[i] + q * y[i];
                    r[i] -= p * (g * x[i] - h * y[i]) + q * (g * y[i] + h * x[i]);
                }
                j += 2;
            }
        }
        for (column, factor) in a.chunks_exact(m).zip(&u) {
            for (sum, x) in r.iter_mut().zip(column) {
                *sum += x * factor;
            }
        }
        for i in 0..m {
            u_sum[i] += u[i].abs();
            r_sum[i] += r[i].abs();
        }
    }
    // NaN must fail the check, and f64::max would drop it.
    if r_sum.iter().any(|x| !x.is_finite()) {
        return f64::INFINITY;
    }
    let max = |x: &[f64]| x.iter().copied().fold(0.0, f64::max);
    max(&r_sum) / (max(&a_norm) * max(&u_sum)).max(1.0)
}

struct Problem<'a> {
    plan: &'a PreparedLindbladPlan,
    lapack: Lapack,
    slots: &'a [usize],
    parameters: &'a [Complex64],
    states: &'a [f64],
    /// Offsets and state indices per point; None shares every state.
    groups: Option<(&'a [usize], &'a [usize])>,
    shared_support: Vec<bool>,
    /// Output rows over packed coordinates; None returns every coordinate.
    rows: Option<&'a [f64]>,
    width: usize,
    order: usize,
    times: &'a [f64],
}

struct Task<'a> {
    point: usize,
    out: &'a mut [f64],
    stats: &'a mut [f64],
}

impl Problem<'_> {
    fn state(&self, group: Option<&[usize]>, k: usize) -> &[f64] {
        let n = self.plan.layout.packed_len();
        let index = group.map_or(k, |indices| indices[k]);
        &self.states[index * n..(index + 1) * n]
    }

    fn support(&self, group: Option<&[usize]>, count: usize) -> Vec<bool> {
        let mut support = vec![false; self.plan.layout.packed_len()];
        for k in 0..count {
            for (flag, x) in support.iter_mut().zip(self.state(group, k)) {
                *flag |= *x != 0.0;
            }
        }
        support
    }

    fn solve(&self, workspace: &mut RhsWorkspace, task: Task<'_>) -> Result<(), String> {
        let start = Instant::now();
        let n = self.plan.layout.packed_len();
        let levels = self.plan.n_states();
        let k = self.slots.len();
        workspace.set_scalar_parameter_overrides(
            self.slots,
            &self.parameters[task.point * k..(task.point + 1) * k],
        )?;
        let (rows, cols, values) = build_packed_jacobian_analytic(self.plan, 0.0, workspace, 0.0)?
            .ok_or("dense_eig requires a decomposed Hamiltonian plan")?;
        if values.iter().any(|x| !x.is_finite()) {
            return Err("Liouvillian contains nonfinite values".to_string());
        }
        task.stats[5] = start.elapsed().as_secs_f64();

        // Exact reduction: only coordinates reachable from the initial states.
        let start = Instant::now();
        let group = self
            .groups
            .map(|(offsets, indices)| &indices[offsets[task.point]..offsets[task.point + 1]]);
        let count = group.map_or(self.states.len() / n, <[usize]>::len);
        let mut offsets = vec![0_usize; n + 1];
        for &col in &cols {
            offsets[col as usize + 1] += 1;
        }
        for i in 0..n {
            offsets[i + 1] += offsets[i];
        }
        let mut next = offsets.clone();
        let mut targets = vec![0_usize; cols.len()];
        for (&row, &col) in rows.iter().zip(&cols) {
            targets[next[col as usize]] = row as usize;
            next[col as usize] += 1;
        }
        let mut reachable = match group {
            None => self.shared_support.clone(),
            Some(_) => self.support(group, count),
        };
        let mut frontier: Vec<usize> = (0..n).filter(|&i| reachable[i]).collect();
        while let Some(col) = frontier.pop() {
            for &row in &targets[offsets[col]..offsets[col + 1]] {
                if !reachable[row] {
                    reachable[row] = true;
                    frontier.push(row);
                }
            }
        }
        let sinks: Vec<usize> = (0..levels)
            .filter(|&i| offsets[i] == offsets[i + 1])
            .collect();
        for &sink in &sinks {
            reachable[sink] = false;
        }
        let keep: Vec<usize> = (0..n).filter(|&i| reachable[i]).collect();
        let (m, ns) = (keep.len(), sinks.len());
        const NONE: usize = usize::MAX;
        let mut active_index = vec![NONE; n];
        let mut sink_index = vec![NONE; n];
        for (i, &x) in keep.iter().enumerate() {
            active_index[x] = i;
        }
        for (i, &x) in sinks.iter().enumerate() {
            sink_index[x] = i;
        }
        let mut a = vec![0.0; m * m];
        let mut feed = Vec::new();
        for ((&row, &col), &value) in rows.iter().zip(&cols).zip(&values) {
            let (row, col) = (row as usize, active_index[col as usize]);
            if col == NONE {
                continue;
            }
            if active_index[row] != NONE {
                a[col * m + active_index[row]] += value;
            } else if sink_index[row] != NONE {
                feed.push((sink_index[row], col, value));
            }
        }

        let (mut wr, mut wi) = (vec![0.0; m], vec![0.0; m]);
        let mut basis = vec![0.0; m * m];
        let mut lu = Vec::new();
        let mut pivots = Vec::new();
        let (mut rcond, mut error) = (1.0, 0.0);
        if m > 0 {
            self.lapack
                .eig(&mut a.clone(), m, &mut wr, &mut wi, &mut basis)?;
            lu = basis.clone();
            (pivots, rcond) = self.lapack.factor(&mut lu, m)?;
            error = residual(&a, &basis, &wr, &wi);
            if error > MAX_RESIDUAL {
                return Err("factorization residual is too large".to_string());
            }
        }
        drop(a);
        let mut feed_basis = vec![0.0; ns * m];
        for &(sink, col, value) in &feed {
            for j in 0..m {
                feed_basis[j * ns + sink] += value * basis[j * m + col];
            }
        }
        task.stats[0] = m as f64;
        task.stats[1] = ns as f64;
        task.stats[2] = rcond;
        task.stats[3] = error;
        task.stats[4] = m.min(8) as f64;
        task.stats[6] = start.elapsed().as_secs_f64();

        let start = Instant::now();
        // Output maps from modes, column-major with one column per mode.
        let (active_width, sink_width) = match self.rows {
            Some(_) => (self.width, if ns > 0 { self.width } else { 0 }),
            None => (m, ns),
        };
        let (mut active_map, mut sink_map) = match self.rows {
            None => (basis, feed_basis),
            Some(output) => {
                let project = |coordinates: &[usize], source: &[f64], enabled: bool| {
                    let mut map = vec![0.0; if enabled { self.width * m } else { 0 }];
                    if enabled {
                        for o in 0..self.width {
                            for (i, &x) in coordinates.iter().enumerate() {
                                let weight = output[o * n + x];
                                if weight != 0.0 {
                                    for j in 0..m {
                                        map[j * self.width + o] +=
                                            weight * source[j * coordinates.len() + i];
                                    }
                                }
                            }
                        }
                    }
                    map
                };
                (
                    project(&keep, &basis, true),
                    project(&sinks, &feed_basis, ns > 0),
                )
            }
        };
        let nt = self.times.len();
        // One exponential per mode and time serves both integral orders.
        // On a uniform grid it is advanced by multiplication, re-anchored often.
        const ANCHOR: usize = 32;
        let uniform = nt > 2 && {
            let step = (self.times[nt - 1] - self.times[0]) / (nt - 1) as f64;
            let tolerance = 4.0 * f64::EPSILON * self.times[nt - 1].abs();
            self.times
                .iter()
                .enumerate()
                .all(|(i, &t)| (t - self.times[0] - i as f64 * step).abs() <= tolerance)
        };
        let mut active_table = vec![Complex64::ZERO; m * nt];
        let mut sink_table = vec![Complex64::ZERO; if ns > 0 { m * nt } else { 0 }];
        for j in 0..m {
            if wi[j] < 0.0 {
                continue;
            }
            let w = Complex64::new(wr[j], wi[j]);
            let inverse = 1.0 / w;
            let step = if uniform {
                (w * ((self.times[nt - 1] - self.times[0]) / (nt - 1) as f64)).exp()
            } else {
                Complex64::ZERO
            };
            let mut e = Complex64::ZERO;
            for (t, &time) in self.times.iter().enumerate() {
                let wt = w * time;
                e = if uniform && t % ANCHOR != 0 {
                    e * step
                } else {
                    wt.exp()
                };
                let at = |order: usize| {
                    if order > 0 && wt.norm_sqr() < 1.0 {
                        return phi(w, time, order);
                    }
                    match order {
                        0 => e,
                        1 => (e - 1.0) * inverse,
                        _ => (e - 1.0 - wt) * inverse * inverse,
                    }
                };
                active_table[t * m + j] = at(self.order);
                if ns > 0 {
                    sink_table[t * m + j] = at(self.order + 1);
                }
            }
        }
        let fill = |modes: &mut Vec<f64>,
                    table: &[Complex64],
                    coefficients: &[f64],
                    times: std::ops::Range<usize>| {
            modes.clear();
            for c in coefficients.chunks_exact(m) {
                for t in times.clone() {
                    let factors = &table[t * m..(t + 1) * m];
                    let mut j = 0;
                    while j < m {
                        if wi[j] == 0.0 {
                            modes.push(c[j] * factors[j].re);
                            j += 1;
                        } else {
                            let pair = Complex64::new(c[j], -c[j + 1]) * factors[j];
                            modes.push(pair.re);
                            modes.push(-pair.im);
                            j += 2;
                        }
                    }
                }
            }
        };

        let time_step = (MODE_VALUES / m.max(1)).clamp(1, nt);
        let state_step = if time_step == nt {
            (MODE_VALUES / (m.max(1) * nt)).clamp(1, count)
        } else {
            1
        };
        let mut modes = Vec::new();
        let (mut active_out, mut sink_out) = (Vec::new(), Vec::new());
        let mut coefficients = Vec::new();
        for first in (0..count).step_by(state_step) {
            let states = first..(first + state_step).min(count);
            coefficients.clear();
            for s in states.clone() {
                let state = self.state(group, s);
                coefficients.extend(keep.iter().map(|&i| state[i]));
            }
            if m > 0 {
                self.lapack.solve(&mut lu, &mut pivots, &mut coefficients)?;
            }
            for t0 in (0..nt).step_by(time_step) {
                let times = t0..(t0 + time_step).min(nt);
                let columns = states.len() * times.len();
                active_out.clear();
                active_out.resize(columns * active_width, 0.0);
                sink_out.clear();
                sink_out.resize(columns * sink_width, 0.0);
                if m > 0 {
                    fill(&mut modes, &active_table, &coefficients, times.clone());
                    self.lapack
                        .multiply_add(&mut active_map, &mut modes, &mut active_out, m);
                    if ns > 0 {
                        fill(&mut modes, &sink_table, &coefficients, times.clone());
                        self.lapack
                            .multiply_add(&mut sink_map, &mut modes, &mut sink_out, m);
                    }
                }
                for (i, s) in states.clone().enumerate() {
                    let state = self.state(group, s);
                    for (j, t) in times.clone().enumerate() {
                        let column = i * times.len() + j;
                        let base = (s * nt + t) * self.width;
                        let target = &mut task.out[base..base + self.width];
                        let active = &active_out[column * active_width..][..active_width];
                        let sink = &sink_out[column * sink_width..][..sink_width];
                        match self.rows {
                            None => {
                                for (&x, &value) in keep.iter().zip(active) {
                                    target[x] = value;
                                }
                                for (&x, &value) in sinks.iter().zip(sink) {
                                    target[x] = value + state[x];
                                }
                            }
                            Some(output) => {
                                target.copy_from_slice(active);
                                // Populations already in a sink stay there.
                                let scale = if self.order == 1 { self.times[t] } else { 1.0 };
                                if ns > 0 {
                                    for o in 0..self.width {
                                        let initial: f64 = sinks
                                            .iter()
                                            .map(|&x| output[o * n + x] * state[x])
                                            .sum();
                                        target[o] += sink[o] + initial * scale;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        task.stats[7] = start.elapsed().as_secs_f64();
        Ok(())
    }
}

/// Propagate every parameter point on native threads.
///
/// `parameters` has one row per point. `states` holds packed initial states;
/// `groups` gives offsets and state indices per point, or None when every point
/// uses all states. `rows` maps packed coordinates to outputs; None returns the
/// packed density. `order` is 1 for time-integrated outputs. Returns the values
/// flattened as (point, state, time, output), per-point statistics, and a flag
/// for each point that failed and whose values must not be used.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
#[pyfunction(signature = (plan, addresses, slots, parameters, states, groups, rows, order, times, threads))]
pub fn solve_static_dense_py<'py>(
    py: Python<'py>,
    plan: PyRef<'py, PreparedLindbladPlan>,
    addresses: [usize; 5],
    slots: Vec<usize>,
    parameters: PyReadonlyArray2<'py, Complex64>,
    states: PyReadonlyArray2<'py, f64>,
    groups: Option<(Vec<usize>, Vec<usize>)>,
    rows: Option<PyReadonlyArray2<'py, f64>>,
    order: usize,
    times: PyReadonlyArray1<'py, f64>,
    threads: usize,
) -> PyResult<(
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray2<f64>>,
    Vec<bool>,
)> {
    let invalid = |message: &str| PyValueError::new_err(message.to_string());
    if addresses.contains(&0) {
        return Err(invalid("missing LAPACK routine"));
    }
    // SAFETY: the caller passes the addresses of dgeev, dgetrf, dgetrs, dgecon
    // and dgemm with 32-bit integers, checked against SciPy's signatures.
    let lapack = unsafe {
        Lapack {
            geev: std::mem::transmute::<usize, Dgeev>(addresses[0]),
            getrf: std::mem::transmute::<usize, Dgetrf>(addresses[1]),
            getrs: std::mem::transmute::<usize, Dgetrs>(addresses[2]),
            gecon: std::mem::transmute::<usize, Dgecon>(addresses[3]),
            gemm: std::mem::transmute::<usize, Dgemm>(addresses[4]),
        }
    };
    let n = plan.layout.packed_len();
    let points = parameters.shape()[0];
    let total = states.shape()[0];
    if parameters.shape()[1] != slots.len()
        || slots
            .iter()
            .any(|&slot| slot >= plan.parameter_graph.base_values.len())
    {
        return Err(invalid("parameters must match base parameter slots"));
    }
    if states.shape()[1] != n || rows.as_ref().is_some_and(|rows| rows.shape()[1] != n) {
        return Err(invalid("states and rows must use packed coordinates"));
    }
    if order > 1 || threads == 0 || points == 0 || total == 0 || times.len() == 0 {
        return Err(invalid("invalid order, thread count or empty input"));
    }
    if let Some((offsets, indices)) = &groups {
        if offsets.len() != points + 1
            || offsets[0] != 0
            || offsets[points] != indices.len()
            || offsets.windows(2).any(|pair| pair[0] >= pair[1])
            || indices.iter().any(|&index| index >= total)
        {
            return Err(invalid("invalid state groups"));
        }
    }
    let width = rows.as_ref().map_or(n, |rows| rows.shape()[0]);
    let trajectories = groups
        .as_ref()
        .map_or(points * total, |(_, indices)| indices.len());
    let per_state = times.len() * width;
    // SAFETY: zero-initialized, and not visible to Python until returned.
    let values = PyArray1::<f64>::zeros(py, trajectories * per_state, false);
    let stats = PyArray2::<f64>::zeros(py, (points, STAT_COLUMNS), false);
    let mut failed = vec![false; points];
    {
        let mut values = values.readwrite();
        let mut stats = stats.readwrite();
        let mut values = values.as_slice_mut().map_err(PyValueError::new_err)?;
        let stats = stats.as_slice_mut().map_err(PyValueError::new_err)?;
        let mut problem = Problem {
            plan: &plan,
            lapack,
            slots: &slots,
            parameters: parameters.as_slice().map_err(PyValueError::new_err)?,
            states: states.as_slice().map_err(PyValueError::new_err)?,
            groups: groups
                .as_ref()
                .map(|(offsets, indices)| (offsets.as_slice(), indices.as_slice())),
            shared_support: Vec::new(),
            rows: match &rows {
                Some(rows) => Some(rows.as_slice().map_err(PyValueError::new_err)?),
                None => None,
            },
            width,
            order,
            times: times.as_slice().map_err(PyValueError::new_err)?,
        };
        if groups.is_none() {
            problem.shared_support = problem.support(None, total);
        }
        let mut tasks = Vec::with_capacity(points);
        for (point, (stats, failed)) in stats
            .chunks_exact_mut(STAT_COLUMNS)
            .zip(failed.iter_mut())
            .enumerate()
        {
            let count = groups
                .as_ref()
                .map_or(total, |(offsets, _)| offsets[point + 1] - offsets[point]);
            let (out, rest) = std::mem::take(&mut values).split_at_mut(count * per_state);
            values = rest;
            tasks.push((Task { point, out, stats }, failed));
        }
        let problem = &problem;
        let queue = &Mutex::new(tasks.into_iter());
        let work = move || {
            let mut workspace = RhsWorkspace::new(problem.plan);
            loop {
                let task = queue.lock().expect("a solver thread panicked").next();
                let Some((task, failed)) = task else { break };
                *failed = problem.solve(&mut workspace, task).is_err();
            }
        };
        py.detach(|| {
            std::thread::scope(|scope| {
                for _ in 1..threads.min(points) {
                    scope.spawn(work);
                }
                work();
            });
        });
    }
    Ok((values, stats, failed))
}
