//! Step propagators for time-dependent Lindblad problems (`solver="dyson"`).
//!
//! The no-jump propagator of one step is a Dyson series in the interaction
//! picture of the diagonal generator. It is tabulated as a polynomial in the
//! drive's expansion coefficients on the step, so steps of equal length under
//! equal static conditions share one table. Decay enters through tabulated
//! Hermitian forms for the time integrals of the decaying populations.
//!
//! Complex arrays are split: all real parts, then all imaginary parts.
use std::collections::{BTreeMap, HashMap};

use num_complex::Complex64;
use numpy::{
    IntoPyArray, PyArray1, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3,
    PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// Powers of the step coordinate kept per drive channel: 1, u, u^2, u^3.
const POWERS: usize = 4;
const MAX_ORDER: usize = 24;
const MAX_FORM_BYTES: usize = 256 << 20;
const MAX_SERIES_BYTES: usize = 1 << 30;
const TOO_LONG: &str = "dyson step too long for the drive strength";

/// a * b + c, fused where the caller was compiled for it.
#[inline(always)]
fn madd<const FMA: bool>(a: f64, b: f64, c: f64) -> f64 {
    if FMA {
        a.mul_add(b, c)
    } else {
        a * b + c
    }
}

#[inline(always)]
fn axpy<const FMA: bool>(y: &mut [f64], a: f64, x: &[f64]) {
    for (y, x) in y.iter_mut().zip(x) {
        *y = madd::<FMA>(a, *x, *y);
    }
}

#[inline(always)]
fn dot<const FMA: bool>(a: &[f64], b: &[f64]) -> f64 {
    let mut s = [0.0; 16];
    let (ca, cb) = (a.chunks_exact(16), b.chunks_exact(16));
    let tail: f64 = ca
        .remainder()
        .iter()
        .zip(cb.remainder())
        .map(|(x, y)| x * y)
        .sum();
    for (x, y) in ca.zip(cb) {
        for i in 0..16 {
            s[i] = madd::<FMA>(x[i], y[i], s[i]);
        }
    }
    s.iter().sum::<f64>() + tail
}

/// out = sum_m c[m] * table[m], four tables per pass.
#[inline(always)]
fn combine<const FMA: bool>(out: &mut [f64], table: &[f64], c: &[f64]) {
    let n = out.len();
    out.fill(0.0);
    let mut m = 0;
    while m + 4 <= c.len() {
        let (a, rest) = table[m * n..(m + 4) * n].split_at(n);
        let (b, rest) = rest.split_at(n);
        let (d, e) = rest.split_at(n);
        let (ca, cb, cd, ce) = (c[m], c[m + 1], c[m + 2], c[m + 3]);
        for ((((o, a), b), d), e) in out.iter_mut().zip(a).zip(b).zip(d).zip(e) {
            let x = madd::<FMA>(cb, *b, madd::<FMA>(ca, *a, *o));
            *o = madd::<FMA>(ce, *e, madd::<FMA>(cd, *d, x));
        }
        m += 4;
    }
    while m < c.len() {
        axpy::<FMA>(out, c[m], &table[m * n..(m + 1) * n]);
        m += 1;
    }
}

/// c = a b for split complex n x n matrices whose rows are stored `m` >= n apart.
/// With `upper`, columns well below the diagonal are left at zero.
#[inline(always)]
fn mul<const FMA: bool>(c: &mut [f64], a: &[f64], b: &[f64], n: usize, m: usize, upper: bool) {
    let nn = n * m;
    c.fill(0.0);
    let (cr, ci) = c.split_at_mut(nn);
    let ((ar, ai), (br, bi)) = (a.split_at(nn), b.split_at(nn));
    for i in 0..n {
        // Whole groups of four columns, so padded rows have no scalar remainder.
        let j0 = if upper { i & !3 } else { 0 };
        let len = m - j0;
        let (cr, ci) = (&mut cr[i * m + j0..][..len], &mut ci[i * m + j0..][..len]);
        let mut k = 0;
        // Two rows of b per pass halve the loads and stores of c.
        while k + 2 <= n {
            let (x, y) = (ar[i * m + k], ai[i * m + k]);
            let (v, w) = (ar[i * m + k + 1], ai[i * m + k + 1]);
            if x != 0.0 || y != 0.0 || v != 0.0 || w != 0.0 {
                let (p, q) = (&br[k * m + j0..][..len], &bi[k * m + j0..][..len]);
                let (r, s) = (
                    &br[(k + 1) * m + j0..][..len],
                    &bi[(k + 1) * m + j0..][..len],
                );
                for j in 0..len {
                    let re = madd::<FMA>(-y, q[j], madd::<FMA>(x, p[j], cr[j]));
                    let im = madd::<FMA>(y, p[j], madd::<FMA>(x, q[j], ci[j]));
                    cr[j] = madd::<FMA>(-w, s[j], madd::<FMA>(v, r[j], re));
                    ci[j] = madd::<FMA>(w, r[j], madd::<FMA>(v, s[j], im));
                }
            }
            k += 2;
        }
        if k < n {
            let (x, y) = (ar[i * m + k], ai[i * m + k]);
            let (p, q) = (&br[k * m + j0..][..len], &bi[k * m + j0..][..len]);
            for j in 0..len {
                cr[j] = madd::<FMA>(-y, q[j], madd::<FMA>(x, p[j], cr[j]));
                ci[j] = madd::<FMA>(y, p[j], madd::<FMA>(x, q[j], ci[j]));
            }
        }
    }
}

#[inline(always)]
fn adjoint(out: &mut [f64], a: &[f64], n: usize, m: usize) {
    let nn = n * m;
    for i in 0..n {
        for j in 0..n {
            out[j * m + i] = a[i * m + j];
            out[nn + j * m + i] = -a[nn + i * m + j];
        }
    }
}

/// Row stride used while stepping.
fn stride_of(n: usize) -> usize {
    n.next_multiple_of(4)
}

/// Split n x n matrix with rows padded to `stride_of(n)`.
fn padded(a: &[f64], n: usize) -> Vec<f64> {
    let m = stride_of(n);
    let mut out = vec![0.0; 2 * n * m];
    for (o, a) in out.chunks_exact_mut(m).zip(a.chunks_exact(n)) {
        o[..n].copy_from_slice(a);
    }
    out
}

/// Gauss-Legendre rule on [-1, 1] with the matrix of integrals from -1 to each node.
struct Rule {
    x: Vec<f64>,
    w: Vec<f64>,
    cumulative: Vec<f64>,
}

fn legendre(x: f64, count: usize) -> Vec<f64> {
    let mut p = vec![1.0; count.max(2)];
    p[1] = x;
    for k in 1..p.len() - 1 {
        p[k + 1] = ((2 * k + 1) as f64 * x * p[k] - k as f64 * p[k - 1]) / (k + 1) as f64;
    }
    p
}

impl Rule {
    fn new(q: usize) -> Self {
        let (mut x, mut w) = (vec![0.0; q], vec![0.0; q]);
        for i in 0..q {
            let mut z = -(std::f64::consts::PI * (i as f64 + 0.75) / (q as f64 + 0.5)).cos();
            let mut slope = 1.0;
            for _ in 0..100 {
                let p = legendre(z, q + 1);
                slope = q as f64 * (z * p[q] - p[q - 1]) / (z * z - 1.0);
                let dz = p[q] / slope;
                z -= dz;
                if dz.abs() < 1e-15 {
                    break;
                }
            }
            x[i] = z;
            w[i] = 2.0 / ((1.0 - z * z) * slope * slope);
        }
        let p: Vec<Vec<f64>> = x.iter().map(|&z| legendre(z, q + 1)).collect();
        let mut cumulative = vec![0.0; q * q];
        for i in 0..q {
            for j in 0..q {
                let mut s = 0.5 * (x[i] + 1.0);
                for k in 1..q {
                    s += 0.5 * p[j][k] * (p[i][k + 1] - p[i][k - 1]);
                }
                cumulative[i * q + j] = w[j] * s;
            }
        }
        Rule { x, w, cumulative }
    }
}

/// Static conditions between two switches: K(t) = diag(d) - i sum_c g_c(t) V_c,
/// written in the basis given by the columns of `basis`.
struct Generator {
    dre: Vec<f64>,
    dim: Vec<f64>,
    channels: Vec<Vec<(usize, usize, f64, f64)>>,
    norms: Vec<f64>,
    basis: Option<(Vec<f64>, Vec<f64>)>,
}

struct Table {
    a_terms: Vec<Vec<(usize, i32)>>,
    a: Vec<f64>,
    g_terms: Vec<Vec<(usize, i32)>>,
    g: Vec<f64>,
}

enum Drive<'a> {
    /// Largest |coefficient| for every (channel, power) used with this table.
    Tabulated(&'a [f64]),
    /// Channel values at the quadrature nodes of one particular step.
    Direct(&'a [f64]),
}

type Key = Vec<u8>;

fn sparse_key(key: &[u8]) -> Vec<(usize, i32)> {
    key.iter()
        .enumerate()
        .filter(|x| *x.1 > 0)
        .map(|(k, &e)| (k, e as i32))
        .collect()
}

fn largest(x: &[f64]) -> f64 {
    x.iter().fold(0.0, |a: f64, b| a.max(b.abs()))
}

#[inline(always)]
fn build_impl<const FMA: bool>(
    gen: &Generator,
    rule: &Rule,
    h: f64,
    drive: &Drive<'_>,
    watched: &[usize],
    eps: f64,
    max_terms: usize,
) -> Result<Table, String> {
    let n = gen.dre.len();
    let (nn, q, ne, nc) = (n * n, rule.x.len(), watched.len(), gen.channels.len());
    let stride = 2 * nn;
    let s: Vec<f64> = rule.x.iter().map(|x| 0.5 * h * (x + 1.0)).collect();
    let wq: Vec<f64> = rule.w.iter().map(|w| 0.5 * h * w).collect();
    let sm: Vec<f64> = rule.cumulative.iter().map(|c| 0.5 * h * c).collect();
    let direct = matches!(drive, Drive::Direct(_));
    let nk = if direct { 1 } else { nc * POWERS };
    // One phi row per (key, channel) pair that contributes, and the size of every key.
    let mut phi: Vec<Vec<(usize, Vec<f64>)>> = Vec::with_capacity(nk);
    let mut theta = vec![0.0; nk];
    match drive {
        Drive::Tabulated(cmax) => {
            for key in 0..nk {
                let (c, p) = (key / POWERS, (key % POWERS) as i32);
                phi.push(vec![(c, rule.x.iter().map(|x| x.powi(p)).collect())]);
                // Time integral of |u|^p over the step; the time-ordered integrals of
                // all orderings of a product add up to the product of such integrals.
                theta[key] = cmax[key] * gen.norms[c] * h / (p + 1) as f64;
            }
        }
        Drive::Direct(g) => {
            phi.push(
                (0..nc)
                    .map(|c| (c, g[c * q..(c + 1) * q].to_vec()))
                    .collect(),
            );
            theta[0] = (0..nc)
                .map(|c| largest(&g[c * q..(c + 1) * q]) * gen.norms[c] * h)
                .sum();
        }
    }
    // -i V in the interaction picture, one complex value per entry and node.
    let kernel: Vec<Vec<(f64, f64)>> = gen
        .channels
        .iter()
        .map(|entries| {
            let mut out = Vec::with_capacity(entries.len() * q);
            for &(i, j, re, im) in entries {
                for &t in &s {
                    let e = (-(gen.dre[i] - gen.dre[j]) * t).exp();
                    let (sn, cs) = (-(gen.dim[i] - gen.dim[j]) * t).sin_cos();
                    let (x, y) = (e * cs, e * sn);
                    out.push((im * x + re * y, im * y - re * x));
                }
            }
            out
        })
        .collect();
    let bound = |key: &Key| -> f64 {
        key.iter()
            .zip(&theta)
            .map(|(&m, t)| (1..=m as i32).fold(1.0, |b, k| b * t / k as f64))
            .product()
    };
    // Count the terms first; hopeless steps should fail before the work starts.
    let count = |factor: f64, limit: usize| -> bool {
        let mut level: Vec<(Key, usize, f64)> = vec![(vec![0; nk], 0, 1.0)];
        let mut total = 1;
        while !level.is_empty() {
            let mut next = Vec::new();
            for (key, first, b) in &level {
                // Raising keys from `first` on visits every key once.
                for k in *first..nk {
                    let size = b * factor * theta[k] / (key[k] + 1) as f64;
                    if size > eps {
                        let mut key = key.clone();
                        key[k] += 1;
                        next.push((key, k, size));
                    }
                }
                if total + next.len() > limit {
                    return false;
                }
            }
            total += next.len();
            level = next;
        }
        true
    };
    if theta.iter().any(|t| !(*t < 4.0))
        || !count(1.0, max_terms.min(MAX_SERIES_BYTES / (8 * q * stride)))
    {
        return Err(TOO_LONG.into());
    }
    let mut scratch = vec![0.0; stride];
    let mut finish_a = |end: &[f64]| -> Vec<f64> {
        let mut out = vec![0.0; stride];
        for i in 0..n {
            let l = (gen.dre[i] * h).exp();
            let (sn, cs) = (gen.dim[i] * h).sin_cos();
            let (x, y) = (l * cs, l * sn);
            for j in i * n..(i + 1) * n {
                out[j] = x * end[j] - y * end[nn + j];
                out[nn + j] = x * end[nn + j] + y * end[j];
            }
        }
        if let Some((b, bd)) = &gen.basis {
            mul::<FMA>(&mut scratch, b, &out, n, n, false);
            mul::<FMA>(&mut out, &scratch, bd, n, n, false);
        }
        out
    };
    // Amplitudes of the watched levels inside the step, in the original basis.
    let rows_of = |f: &[f64]| -> Vec<f64> {
        let mut y = vec![0.0; ne * q * 2 * n];
        let mut row = vec![0.0; 2 * n];
        for (e, &level) in watched.iter().enumerate() {
            for t in 0..q {
                let out = &mut y[(e * q + t) * 2 * n..][..2 * n];
                let root = wq[t].sqrt();
                let f = &f[t * stride..(t + 1) * stride];
                match &gen.basis {
                    // The phase common to the whole row cancels in the products.
                    None => {
                        let amp = (gen.dre[level] * s[t]).exp() * root;
                        for l in 0..n {
                            out[l] = amp * f[level * n + l];
                            out[n + l] = amp * f[nn + level * n + l];
                        }
                    }
                    Some((b, _)) => {
                        row.fill(0.0);
                        for k in 0..n {
                            let (br, bi) = (b[level * n + k], b[nn + level * n + k]);
                            if br == 0.0 && bi == 0.0 {
                                continue;
                            }
                            let amp = (gen.dre[k] * s[t]).exp() * root;
                            let (sn, cs) = (gen.dim[k] * s[t]).sin_cos();
                            let (x, y) = (amp * (br * cs - bi * sn), amp * (br * sn + bi * cs));
                            let (fr, fi) = (&f[k * n..][..n], &f[nn + k * n..][..n]);
                            let (rr, ri) = row.split_at_mut(n);
                            for l in 0..n {
                                rr[l] += x * fr[l] - y * fi[l];
                                ri[l] += x * fi[l] + y * fr[l];
                            }
                        }
                        for j in 0..n {
                            let (br, bi) = (&b[j * n..][..n], &b[nn + j * n..][..n]);
                            let (rr, ri) = row.split_at(n);
                            out[j] = dot::<FMA>(rr, br) + dot::<FMA>(ri, bi);
                            out[n + j] = dot::<FMA>(ri, br) - dot::<FMA>(rr, bi);
                        }
                    }
                }
            }
        }
        y
    };
    let mut start = vec![0.0; q * stride];
    for t in 0..q {
        for i in 0..n {
            start[t * stride + i * n + i] = 1.0;
        }
    }
    let mut a_terms: Vec<(Key, Vec<f64>)> = vec![(vec![0; nk], finish_a(&start[..stride]))];
    let mut rows: Vec<(Key, f64, Vec<f64>)> = vec![(vec![0; nk], 1.0, rows_of(&start))];
    let mut previous: Vec<(Key, Vec<f64>)> = vec![(vec![0; nk], start)];
    for order in 1..=MAX_ORDER {
        let mut acc: BTreeMap<Key, Vec<f64>> = BTreeMap::new();
        for (key, f) in &previous {
            for k in 0..nk {
                let mut target = key.clone();
                target[k] += 1;
                if !(bound(&target) > eps) {
                    continue;
                }
                let y = acc.entry(target).or_insert_with(|| vec![0.0; q * stride]);
                for (c, values) in &phi[k] {
                    for (z, &(i, j, _, _)) in gen.channels[*c].iter().enumerate() {
                        for t in 0..q {
                            let (kr, ki) = kernel[*c][z * q + t];
                            let (x, yy) = (kr * values[t], ki * values[t]);
                            let (fr, fi) = (
                                &f[t * stride + j * n..][..n],
                                &f[t * stride + nn + j * n..][..n],
                            );
                            let (yr, yi) = y[t * stride..(t + 1) * stride].split_at_mut(nn);
                            let (yr, yi) =
                                (&mut yr[i * n..(i + 1) * n], &mut yi[i * n..(i + 1) * n]);
                            for l in 0..n {
                                yr[l] += x * fr[l] - yy * fi[l];
                                yi[l] += x * fi[l] + yy * fr[l];
                            }
                        }
                    }
                }
            }
        }
        if acc.is_empty() {
            break;
        }
        if order == MAX_ORDER {
            return Err(TOO_LONG.into());
        }
        previous = Vec::with_capacity(acc.len());
        for (key, y) in acc {
            let mut f = vec![0.0; q * stride];
            for (t, f) in f.chunks_exact_mut(stride).enumerate() {
                combine::<FMA>(f, &y, &sm[t * q..(t + 1) * q]);
            }
            let mut end = vec![0.0; stride];
            combine::<FMA>(&mut end, &y, &wq);
            let (end, row) = (finish_a(&end), rows_of(&f));
            if direct {
                axpy::<FMA>(&mut a_terms[0].1, 1.0, &end);
                axpy::<FMA>(&mut rows[0].2, 1.0, &row);
            } else {
                a_terms.push((key.clone(), end));
                rows.push((key.clone(), bound(&key), row));
            }
            previous.push((key, f));
        }
    }
    drop(previous);
    let tri = n * (n + 1) / 2;
    let gs = ne * 2 * tri;
    let mut forms: BTreeMap<Key, Vec<f64>> = BTreeMap::new();
    for (m1, b1, y1) in &rows {
        for (m2, b2, y2) in &rows {
            if !(b1 * b2 > eps) {
                continue;
            }
            let key: Key = m1.iter().zip(m2).map(|(a, b)| a + b).collect();
            if !forms.contains_key(&key) && (forms.len() + 1) * gs * 8 > MAX_FORM_BYTES {
                return Err(TOO_LONG.into());
            }
            let g = forms.entry(key).or_insert_with(|| vec![0.0; gs]);
            for e in 0..ne {
                let (gr, gi) = g[e * 2 * tri..][..2 * tri].split_at_mut(tri);
                for t in 0..q {
                    let (p, z) = (
                        &y1[(e * q + t) * 2 * n..][..2 * n],
                        &y2[(e * q + t) * 2 * n..][..2 * n],
                    );
                    let mut at = 0;
                    for k in 0..n {
                        let (x, y) = (2.0 * p[k], 2.0 * p[n + k]);
                        let len = n - k;
                        if x != 0.0 || y != 0.0 {
                            let (gr, gi) = (&mut gr[at..at + len], &mut gi[at..at + len]);
                            let (zr, zi) = (&z[k..n], &z[n + k..2 * n]);
                            for l in 0..len {
                                gr[l] += x * zr[l] + y * zi[l];
                                gi[l] += y * zr[l] - x * zi[l];
                            }
                            gr[0] -= 0.5 * (x * zr[0] + y * zi[0]);
                        }
                        at += len;
                    }
                }
            }
        }
    }
    // Bounds are pessimistic, so drop terms that turned out not to matter.
    let size = |key: &Key| -> f64 {
        match drive {
            Drive::Tabulated(cmax) => key
                .iter()
                .zip(*cmax)
                .map(|(&m, c)| c.powi(m as i32))
                .product(),
            Drive::Direct(_) => 1.0,
        }
    };
    let mut table = Table {
        a_terms: Vec::new(),
        a: Vec::new(),
        g_terms: Vec::new(),
        g: Vec::new(),
    };
    let decay = gen.dre.iter().fold(0.0, |a: f64, b| a.max(-2.0 * b));
    for (key, a) in a_terms {
        if largest(&a) * size(&key) > 0.1 * eps {
            table.a_terms.push(sparse_key(&key));
            table.a.extend(padded(&a, n));
        }
    }
    for (key, g) in forms {
        if largest(&g) * size(&key) * decay.max(1.0 / h) > 0.1 * eps {
            table.g_terms.push(sparse_key(&key));
            table.g.extend_from_slice(&g);
        }
    }
    Ok(table)
}

struct Evolution<'a> {
    n: usize,
    /// Fraction rates from watched level e to level i, shape (n, ne).
    branch: &'a [f64],
    /// Integral weight of every watched level.
    weights: &'a [f64],
    /// Saved entries of the split density matrix and their signs.
    pick: &'a [usize],
    sign: &'a [f64],
    saves: &'a [usize],
}

struct State {
    rho: Vec<f64>,
    traces: Vec<f64>,
    integral: Vec<f64>,
    saved: Vec<f64>,
    saved_integral: Vec<f64>,
    next_save: usize,
    work: Vec<f64>,
}

impl State {
    fn save(&mut self, e: &Evolution<'_>, step: usize) {
        let (stride, width) = (2 * e.n * stride_of(e.n), e.pick.len());
        while self.next_save < e.saves.len() && e.saves[self.next_save] == step {
            for (s, q) in self.rho.chunks_exact(stride).enumerate() {
                let at = s * e.saves.len() + self.next_save;
                let out = &mut self.saved[at * width..(at + 1) * width];
                for ((o, &p), sign) in out.iter_mut().zip(e.pick).zip(e.sign) {
                    *o = sign * q[p];
                }
                self.saved_integral[at] = self.integral[s];
            }
            self.next_save += 1;
        }
    }
}

#[inline(always)]
fn step_impl<const FMA: bool>(e: &Evolution<'_>, table: &Table, c: &[f64], state: &mut State) {
    let (n, ne) = (e.n, e.weights.len());
    let m = stride_of(n);
    let (nn, tri) = (n * m, n * (n + 1) / 2);
    let gs = ne * 2 * tri;
    let (u, rest) = state.work.split_at_mut(2 * nn);
    let (ud, rest) = rest.split_at_mut(2 * nn);
    let (t, rest) = rest.split_at_mut(2 * nn);
    let (z, rest) = rest.split_at_mut(2 * nn);
    let (gg, rest) = rest.split_at_mut(gs);
    let (pk, rest) = rest.split_at_mut(2 * tri);
    let (p, rest) = rest.split_at_mut(ne);
    let (half, feed) = rest.split_at_mut(n);
    let values = |terms: &[Vec<(usize, i32)>]| -> Vec<f64> {
        terms
            .iter()
            .map(|t| t.iter().map(|&(k, e)| c[k].powi(e)).product())
            .collect()
    };
    combine::<FMA>(u, &table.a, &values(&table.a_terms));
    combine::<FMA>(gg, &table.g, &values(&table.g_terms));
    adjoint(ud, u, n, m);
    for (s, q) in state.rho.chunks_exact_mut(2 * nn).enumerate() {
        let mut at = 0;
        for i in 0..n {
            let len = n - i;
            pk[at..at + len].copy_from_slice(&q[i * m + i..i * m + n]);
            for (o, v) in pk[tri + at..tri + at + len]
                .iter_mut()
                .zip(&q[nn + i * m + i..nn + i * m + n])
            {
                *o = -v;
            }
            at += len;
        }
        for k in 0..ne {
            p[k] = dot::<FMA>(&gg[k * 2 * tri..(k + 1) * 2 * tri], pk);
        }
        for i in 0..n {
            half[i] = 0.5 * dot::<FMA>(&e.branch[i * ne..(i + 1) * ne], p);
        }
        for k in 0..ne {
            let mut at = k * 2 * tri;
            for (i, h) in half.iter().enumerate() {
                p[k] += gg[at] * h;
                at += n - i;
            }
        }
        for i in 0..n {
            q[i * m + i] += half[i];
        }
        mul::<FMA>(t, u, q, n, m, false);
        mul::<FMA>(z, t, ud, n, m, true);
        let (mut total, mut size, mut trace) = (0.0, 0.0, 0.0);
        for i in 0..n {
            feed[i] = dot::<FMA>(&e.branch[i * ne..(i + 1) * ne], p) - half[i];
            total += feed[i];
            size += feed[i].abs();
            trace += z[i * m + i];
        }
        // Decay never changes the trace, which fixes the total feed exactly.
        let f = if total > 0.5 * size && total > 1e-300 {
            (state.traces[s] - trace) / total
        } else {
            1.0
        };
        for i in 0..n {
            z[i * m + i] += f * feed[i];
            z[nn + i * m + i] = 0.0;
            for j in i..n {
                q[i * m + j] = z[i * m + j];
                q[j * m + i] = z[i * m + j];
                q[nn + i * m + j] = z[nn + i * m + j];
                q[nn + j * m + i] = -z[nn + i * m + j];
            }
        }
        state.integral[s] += dot::<FMA>(p, e.weights);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn build_avx2(
    gen: &Generator,
    rule: &Rule,
    h: f64,
    drive: &Drive<'_>,
    watched: &[usize],
    eps: f64,
    max_terms: usize,
) -> Result<Table, String> {
    build_impl::<true>(gen, rule, h, drive, watched, eps, max_terms)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn step_avx2(e: &Evolution<'_>, table: &Table, c: &[f64], state: &mut State) {
    step_impl::<true>(e, table, c, state)
}

fn has_avx2() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

fn build(
    gen: &Generator,
    rule: &Rule,
    h: f64,
    drive: &Drive<'_>,
    watched: &[usize],
    eps: f64,
    max_terms: usize,
) -> Result<Table, String> {
    #[cfg(target_arch = "x86_64")]
    if has_avx2() {
        // SAFETY: the required CPU features were detected.
        return unsafe { build_avx2(gen, rule, h, drive, watched, eps, max_terms) };
    }
    build_impl::<false>(gen, rule, h, drive, watched, eps, max_terms)
}

fn step(e: &Evolution<'_>, table: &Table, c: &[f64], state: &mut State) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2() {
        // SAFETY: the required CPU features were detected.
        return unsafe { step_avx2(e, table, c, state) };
    }
    step_impl::<false>(e, table, c, state)
}

fn split(x: impl Iterator<Item = Complex64> + Clone) -> Vec<f64> {
    x.clone().map(|z| z.re).chain(x.map(|z| z.im)).collect()
}

type GeneratorInput<'py> = (
    PyReadonlyArray1<'py, Complex64>,
    PyReadonlyArray3<'py, Complex64>,
    PyReadonlyArray1<'py, f64>,
    Option<PyReadonlyArray2<'py, Complex64>>,
);
type TableInput<'py> = (usize, f64, usize, PyReadonlyArray1<'py, f64>);
type Output<'py> = (
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    (usize, usize),
);

/// Evolve all initial states of one parameter point.
///
/// `generators`: (diagonal, channel matrices, channel norms, optional basis).
/// `tables`: (generator, step, nodes, largest coefficients), shared by steps.
/// `direct`: (generator, step, nodes, channel values at the nodes), one step each.
/// `step_table` numbers the tables first and the direct steps after them.
/// Returns the saved entries, saved integrals, final split density matrices and
/// the largest number of propagator and decay terms in a table. Fails when a
/// step needs more than `max_terms` series terms.
#[pyfunction]
#[pyo3(signature = (generators, tables, direct, step_table, coefficients, watched, branch, weights, rho, pick, sign, saves, eps, max_terms))]
#[allow(clippy::too_many_arguments)]
pub fn solve_dyson_py<'py>(
    py: Python<'py>,
    generators: Vec<GeneratorInput<'py>>,
    tables: Vec<TableInput<'py>>,
    direct: Vec<TableInput<'py>>,
    step_table: PyReadonlyArray1<'py, i64>,
    coefficients: PyReadonlyArray2<'py, f64>,
    watched: Vec<usize>,
    branch: PyReadonlyArray2<'py, f64>,
    weights: PyReadonlyArray1<'py, f64>,
    rho: PyReadonlyArray3<'py, Complex64>,
    pick: Vec<usize>,
    sign: PyReadonlyArray1<'py, f64>,
    saves: Vec<usize>,
    eps: f64,
    max_terms: usize,
) -> PyResult<Output<'py>> {
    let bad = |m: &str| PyValueError::new_err(m.to_string());
    let shape = rho.shape().to_vec();
    let (states, n, ne) = (shape[0], shape[1], watched.len());
    let nk = coefficients.shape()[1];
    let nn = n * n;
    if n == 0 || shape[2] != n || branch.shape() != [n, ne] || weights.len() != ne {
        return Err(bad("inconsistent dyson array shapes"));
    }
    if watched.iter().any(|&i| i >= n)
        || pick.iter().any(|&i| i >= 2 * nn)
        || sign.len() != pick.len()
        || coefficients.shape()[0] != step_table.len()
        || saves.windows(2).any(|w| w[1] < w[0])
        || saves.last().is_some_and(|&s| s > coefficients.shape()[0])
        || !(eps > 0.0)
    {
        return Err(bad("invalid dyson indices"));
    }
    let mut gens = Vec::with_capacity(generators.len());
    for (d, v, norms, basis) in &generators {
        let nc = v.shape()[0];
        if d.len() != n || v.shape()[1..] != [n, n] || norms.len() != nc || nc * POWERS > nk {
            return Err(bad("inconsistent dyson generator shapes"));
        }
        let (d, v) = (d.as_slice()?, v.as_slice()?);
        let channels = v
            .chunks_exact(nn)
            .map(|v| {
                v.iter()
                    .enumerate()
                    .filter(|x| x.1.re != 0.0 || x.1.im != 0.0)
                    .map(|(k, z)| (k / n, k % n, z.re, z.im))
                    .collect()
            })
            .collect();
        let basis = match basis {
            None => None,
            Some(b) if b.shape() == [n, n] => {
                let b = split(b.as_slice()?.iter().copied());
                let mut bd = vec![0.0; 2 * nn];
                adjoint(&mut bd, &b, n, n);
                Some((b, bd))
            }
            Some(_) => return Err(bad("inconsistent dyson basis shape")),
        };
        gens.push(Generator {
            dre: d.iter().map(|z| z.re).collect(),
            dim: d.iter().map(|z| z.im).collect(),
            channels,
            norms: norms.as_slice()?.to_vec(),
            basis,
        });
    }
    let own = |input: &[TableInput<'py>],
               per_node: bool|
     -> PyResult<Vec<(usize, f64, usize, Vec<f64>)>> {
        input
            .iter()
            .map(|(g, h, q, x)| {
                let nc = gens
                    .get(*g)
                    .ok_or_else(|| bad("invalid dyson generator"))?
                    .norms
                    .len();
                let expected = nc * if per_node { *q } else { POWERS };
                if x.len() != expected || !(2..=4096).contains(q) || !(*h > 0.0) {
                    return Err(bad("inconsistent dyson table input"));
                }
                Ok((*g, *h, *q, x.as_slice()?.to_vec()))
            })
            .collect()
    };
    let (tables, direct) = (own(&tables, false)?, own(&direct, true)?);
    let step_table: Vec<usize> = step_table.as_slice()?.iter().map(|&x| x as usize).collect();
    if step_table.iter().any(|&x| x >= tables.len() + direct.len()) {
        return Err(bad("invalid dyson step table"));
    }
    let coefficients = coefficients.as_slice()?.to_vec();
    let (branch, weights) = (branch.as_slice()?.to_vec(), weights.as_slice()?.to_vec());
    let sign = sign.as_slice()?.to_vec();
    let m = stride_of(n);
    let pick: Vec<usize> = pick
        .iter()
        .map(|p| (p / nn) * n * m + (p % nn) / n * m + p % n)
        .collect();
    let rho: Vec<f64> = rho
        .as_slice()?
        .chunks_exact(nn)
        .flat_map(|r| padded(&split(r.iter().copied()), n))
        .collect();
    let result = py.detach(|| -> Result<_, String> {
        let mut rules: HashMap<usize, Rule> = HashMap::new();
        for x in tables.iter().chain(&direct) {
            rules.entry(x.2).or_insert_with(|| Rule::new(x.2));
        }
        let mut terms = (0, 0);
        let mut built = Vec::with_capacity(tables.len());
        for (g, h, q, cmax) in &tables {
            let t = build(
                &gens[*g],
                &rules[q],
                *h,
                &Drive::Tabulated(cmax),
                &watched,
                eps,
                max_terms,
            )?;
            terms = (terms.0.max(t.a_terms.len()), terms.1.max(t.g_terms.len()));
            built.push(t);
        }
        let e = Evolution {
            n,
            branch: &branch,
            weights: &weights,
            pick: &pick,
            sign: &sign,
            saves: &saves,
        };
        let tri = n * (n + 1) / 2;
        let mut state = State {
            traces: rho
                .chunks_exact(2 * n * m)
                .map(|x| (0..n).map(|i| x[i * m + i]).sum())
                .collect(),
            rho,
            integral: vec![0.0; states],
            saved: vec![0.0; states * saves.len() * pick.len()],
            saved_integral: vec![0.0; states * saves.len()],
            next_save: 0,
            work: vec![0.0; 8 * n * m + ne * 2 * tri + 2 * tri + ne + 2 * n],
        };
        state.save(&e, 0);
        for (k, &x) in step_table.iter().enumerate() {
            let c = &coefficients[k * nk..(k + 1) * nk];
            if x < built.len() {
                step(&e, &built[x], c, &mut state);
            } else {
                let (g, h, q, values) = &direct[x - built.len()];
                let t = build(
                    &gens[*g],
                    &rules[q],
                    *h,
                    &Drive::Direct(values),
                    &watched,
                    eps,
                    max_terms,
                )?;
                step(&e, &t, c, &mut state);
            }
            state.save(&e, k + 1);
        }
        let rho: Vec<f64> = state
            .rho
            .chunks_exact(m)
            .flat_map(|row| row[..n].iter().copied())
            .collect();
        Ok((state.saved, state.saved_integral, rho, terms))
    });
    let (saved, integral, rho, terms) = result.map_err(PyValueError::new_err)?;
    Ok((
        saved.into_pyarray(py),
        integral.into_pyarray(py),
        rho.into_pyarray(py),
        terms,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rule_integrates_polynomials_to_every_node() {
        for q in [2, 5, 12, 48, 160] {
            let r = Rule::new(q);
            for p in 0..q.min(12) as i32 {
                for i in 0..q {
                    let s: f64 = (0..q)
                        .map(|j| r.cumulative[i * q + j] * r.x[j].powi(p))
                        .sum();
                    let exact = (r.x[i].powi(p + 1) - (-1f64).powi(p + 1)) / (p + 1) as f64;
                    assert!(
                        (s - exact).abs() < 1e-12,
                        "q {q} p {p} node {i}: {s} {exact}"
                    );
                }
            }
        }
    }

    #[test]
    fn undriven_step_is_the_diagonal_exponential() {
        let gen = Generator {
            dre: vec![0.0, -0.5],
            dim: vec![3.0, -2.0],
            channels: vec![],
            norms: vec![],
            basis: None,
        };
        let t = build(
            &gen,
            &Rule::new(12),
            0.2,
            &Drive::Tabulated(&[]),
            &[1],
            1e-14,
            1000,
        )
        .unwrap();
        assert_eq!((t.a_terms.len(), t.g_terms.len()), (1, 1));
        assert!((t.a[5] - (-0.1f64).exp() * 0.4f64.cos()).abs() < 1e-15);
        // Time integral of the decaying population, entry (1, 1) of the packed form.
        assert!((t.g[2] - (1.0 - (-0.2f64).exp())).abs() < 1e-14);
    }

    #[test]
    fn tabulated_and_direct_steps_match() {
        let v = vec![(0, 1, 0.5, 0.2), (1, 0, 0.5, -0.2)];
        let gen = Generator {
            dre: vec![0.0, -0.5],
            dim: vec![4.0, -4.0],
            channels: vec![v],
            norms: vec![0.29f64.sqrt()],
            basis: None,
        };
        let rule = Rule::new(24);
        let c = [0.7, 0.2, -0.1, 0.05];
        let g: Vec<f64> = rule
            .x
            .iter()
            .map(|x| c[0] + x * (c[1] + x * (c[2] + x * c[3])))
            .collect();
        let a = build(
            &gen,
            &rule,
            0.5,
            &Drive::Tabulated(&[0.7, 0.2, 0.1, 0.05]),
            &[1],
            1e-15,
            1000,
        )
        .unwrap();
        let b = build(&gen, &rule, 0.5, &Drive::Direct(&g), &[1], 1e-15, 1000).unwrap();
        for (terms, x, y) in [(&a.a_terms, &a.a, &b.a), (&a.g_terms, &a.g, &b.g)] {
            let c: Vec<f64> = terms
                .iter()
                .map(|t| t.iter().map(|&(k, m)| c[k].powi(m)).product())
                .collect();
            let mut out = vec![0.0; y.len()];
            combine::<false>(&mut out, x, &c);
            for (p, q) in out.iter().zip(y) {
                assert!((p - q).abs() < 1e-12, "{p} {q}");
            }
        }
    }
}
