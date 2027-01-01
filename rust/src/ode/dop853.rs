//! Dormand-Prince 8(5,3) of Hairer, Norsett and Wanner (DOP853), with its
//! seventh-order interpolant. Per right-hand-side evaluation its stable step
//! is 2.7 times that of `dopri5` for undamped oscillations, and 1.5 to 2 times
//! for the damped coherences of typical systems.
use crate::ode::common::{build_save_plan, close_to_start, hinit, sign, time_tol, Controller};
use crate::ode::output::OdeOutput;
use crate::ode::{OdeOptions, OdeRhs, OdeStats};

const BETA: f64 = 0.02;
const E3: [(usize, f64); 8] = [
    (0, -0.18980075407240762),
    (5, 4.450312892752409),
    (6, 1.8915178993145003),
    (7, -5.801203960010585),
    (8, -0.4226823213237919),
    (9, -0.1521609496625161),
    (10, 0.20136540080403034),
    (11, 0.02265179219836082),
];
const E5: [(usize, f64); 8] = [
    (0, 0.01312004499419488),
    (5, -1.2251564463762044),
    (6, -0.4957589496572502),
    (7, 1.6643771824549864),
    (8, -0.35032884874997366),
    (9, 0.3341791187130175),
    (10, 0.08192320648511571),
    (11, -0.022355307863886294),
];

fn has_avx2_fma() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    false
}

#[inline(always)]
fn sum_terms<const FMA: bool, const N: usize>(rows: &[&[f64]; N], a: &[f64; N], i: usize) -> f64 {
    let mut v = a[0] * rows[0][i];
    for j in 1..N {
        v = if FMA {
            a[j].mul_add(rows[j][i], v)
        } else {
            v + a[j] * rows[j][i]
        };
    }
    v
}

#[inline(always)]
fn combine_impl<const FMA: bool, const N: usize>(
    y: &[f64],
    h: f64,
    k: &[f64],
    terms: [(usize, f64); N],
    out: &mut [f64],
) {
    let n = y.len();
    let rows: [&[f64]; N] = std::array::from_fn(|j| &k[terms[j].0 * n..][..n]);
    let a: [f64; N] = std::array::from_fn(|j| h * terms[j].1);
    let out = &mut out[..n];
    for i in 0..n {
        out[i] = y[i] + sum_terms::<FMA, N>(&rows, &a, i);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn combine_avx2<const N: usize>(
    y: &[f64],
    h: f64,
    k: &[f64],
    terms: [(usize, f64); N],
    out: &mut [f64],
) {
    use std::arch::x86_64::*;
    let n = y.len();
    assert!(out.len() >= n && terms.iter().all(|t| (t.0 + 1) * n <= k.len()));
    let rows: [*const f64; N] = std::array::from_fn(|j| k.as_ptr().add(terms[j].0 * n));
    let a: [__m256d; N] = std::array::from_fn(|j| _mm256_set1_pd(h * terms[j].1));
    let (y, out) = (y.as_ptr(), out.as_mut_ptr());
    let mut i = 0;
    while i + 8 <= n {
        let mut u = _mm256_loadu_pd(y.add(i));
        let mut v = _mm256_loadu_pd(y.add(i + 4));
        for j in 0..N {
            u = _mm256_fmadd_pd(a[j], _mm256_loadu_pd(rows[j].add(i)), u);
            v = _mm256_fmadd_pd(a[j], _mm256_loadu_pd(rows[j].add(i + 4)), v);
        }
        _mm256_storeu_pd(out.add(i), u);
        _mm256_storeu_pd(out.add(i + 4), v);
        i += 8;
    }
    while i < n {
        let mut v = *y.add(i);
        for j in 0..N {
            v = (h * terms[j].1).mul_add(*rows[j].add(i), v);
        }
        *out.add(i) = v;
        i += 1;
    }
}

/// out = y + h * sum(a_j k_j)
#[inline]
fn combine<const N: usize>(
    simd: bool,
    y: &[f64],
    h: f64,
    k: &[f64],
    terms: [(usize, f64); N],
    out: &mut [f64],
) {
    #[cfg(target_arch = "x86_64")]
    if simd {
        // SAFETY: the caller detected AVX2 and FMA.
        return unsafe { combine_avx2(y, h, k, terms, out) };
    }
    let _ = simd;
    combine_impl::<false, N>(y, h, k, terms, out)
}

/// Combined 5th and 3rd order estimate; the worst interleaved trajectory decides.
fn worst_lane<const L: usize>(s5: [f64; 8], s3: [f64; 8], h: f64, denominator: usize) -> f64 {
    let mut worst = 0.0f64;
    for lane in 0..L {
        let s5: f64 = s5[lane..].iter().step_by(L).sum();
        let s3: f64 = s3[lane..].iter().step_by(L).sum();
        if s5 == 0.0 && s3 == 0.0 {
            continue;
        }
        let err = h.abs() * s5 / ((s5 + 0.01 * s3) * (denominator / L) as f64).sqrt();
        if !err.is_finite() {
            return err;
        }
        worst = worst.max(err);
    }
    worst
}

/// Adds the squared scaled errors of entries `start..count` to slot `i % 8`.
/// `L` divides 8, so slot `m` only ever holds trajectory `m % L`.
#[allow(clippy::too_many_arguments)]
fn add_errors(
    y: &[f64],
    yn: &[f64],
    k: &[f64],
    start: usize,
    count: usize,
    atol: f64,
    rtol: f64,
    s5: &mut [f64; 8],
    s3: &mut [f64; 8],
) {
    let n = y.len();
    for i in start..count {
        let scale = atol + y[i].abs().max(yn[i].abs()) * rtol;
        let p: f64 = E5.iter().map(|&(j, e)| e * k[j * n + i]).sum::<f64>() / scale;
        let q: f64 = E3.iter().map(|&(j, e)| e * k[j * n + i]).sum::<f64>() / scale;
        s5[i % 8] += p * p;
        s3[i % 8] += q * q;
    }
}

/// Vector part of `add_errors`; returns the first entry left to do.
#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,fma")]
unsafe fn add_errors_avx2(
    y: &[f64],
    yn: &[f64],
    k: &[f64],
    count: usize,
    atol: f64,
    rtol: f64,
    s5: &mut [f64; 8],
    s3: &mut [f64; 8],
) -> usize {
    use std::arch::x86_64::*;
    let n = y.len();
    assert!(count <= n && count <= yn.len() && 12 * n <= k.len());
    let e5: [(*const f64, __m256d); E5.len()] =
        std::array::from_fn(|j| (k.as_ptr().add(E5[j].0 * n), _mm256_set1_pd(E5[j].1)));
    let e3: [(*const f64, __m256d); E3.len()] =
        std::array::from_fn(|j| (k.as_ptr().add(E3[j].0 * n), _mm256_set1_pd(E3[j].1)));
    let (at, rt) = (_mm256_set1_pd(atol), _mm256_set1_pd(rtol));
    let sign = _mm256_set1_pd(-0.0);
    let (mut a5, mut a3) = ([_mm256_setzero_pd(); 2], [_mm256_setzero_pd(); 2]);
    let mut start = 0;
    while start + 8 <= count {
        for half in 0..2 {
            let i = start + 4 * half;
            let u = _mm256_andnot_pd(sign, _mm256_loadu_pd(y.as_ptr().add(i)));
            let v = _mm256_andnot_pd(sign, _mm256_loadu_pd(yn.as_ptr().add(i)));
            let scale = _mm256_fmadd_pd(_mm256_max_pd(u, v), rt, at);
            let (mut p, mut q) = (_mm256_setzero_pd(), _mm256_setzero_pd());
            for (row, e) in &e5 {
                p = _mm256_fmadd_pd(*e, _mm256_loadu_pd(row.add(i)), p);
            }
            for (row, e) in &e3 {
                q = _mm256_fmadd_pd(*e, _mm256_loadu_pd(row.add(i)), q);
            }
            let (p, q) = (_mm256_div_pd(p, scale), _mm256_div_pd(q, scale));
            a5[half] = _mm256_fmadd_pd(p, p, a5[half]);
            a3[half] = _mm256_fmadd_pd(q, q, a3[half]);
        }
        start += 8;
    }
    for half in 0..2 {
        _mm256_storeu_pd(s5.as_mut_ptr().add(4 * half), a5[half]);
        _mm256_storeu_pd(s3.as_mut_ptr().add(4 * half), a3[half]);
    }
    start
}

#[allow(clippy::too_many_arguments)]
fn error<const L: usize>(
    simd: bool,
    y: &[f64],
    yn: &[f64],
    h: f64,
    k: &[f64],
    count: usize,
    denominator: usize,
    atol: f64,
    rtol: f64,
) -> f64 {
    const { assert!(L == 1 || L == 2 || L == 4 || L == 8) };
    let (mut s5, mut s3) = ([0.0; 8], [0.0; 8]);
    let mut start = 0;
    #[cfg(target_arch = "x86_64")]
    if simd {
        // SAFETY: the caller detected AVX2 and FMA.
        start = unsafe { add_errors_avx2(y, yn, k, count, atol, rtol, &mut s5, &mut s3) };
    }
    let _ = simd;
    add_errors(y, yn, k, start, count, atol, rtol, &mut s5, &mut s3);
    worst_lane::<L>(s5, s3, h, denominator)
}

/// Interpolant coefficients of an accepted step; needs three more evaluations.
#[allow(clippy::too_many_arguments)]
fn prepare<R: OdeRhs>(
    rhs: &mut R,
    simd: bool,
    x: f64,
    h: f64,
    y: &[f64],
    yn: &[f64],
    k: &mut [f64],
    yt: &mut [f64],
    f: &mut Vec<f64>,
) -> Result<u64, String> {
    let dim = y.len();
    combine(
        simd,
        y,
        h,
        k,
        [
            (0, 0.056167502283047954),
            (6, 0.25350021021662483),
            (7, -0.2462390374708025),
            (8, -0.12419142326381637),
            (9, 0.15329179827876568),
            (10, 0.00820105229563469),
            (11, 0.007567897660545699),
            (12, -0.008298),
        ],
        yt,
    );
    rhs.eval(x + h * 0.1, yt, &mut k[13 * dim..14 * dim])?;
    combine(
        simd,
        y,
        h,
        k,
        [
            (0, 0.03183464816350214),
            (5, 0.028300909672366776),
            (6, 0.053541988307438566),
            (7, -0.05492374857139099),
            (10, -0.00010834732869724932),
            (11, 0.0003825710908356584),
            (12, -0.00034046500868740456),
            (13, 0.1413124436746325),
        ],
        yt,
    );
    rhs.eval(x + h * 0.2, yt, &mut k[14 * dim..15 * dim])?;
    combine(
        simd,
        y,
        h,
        k,
        [
            (0, -0.42889630158379194),
            (5, -4.697621415361164),
            (6, 7.683421196062599),
            (7, 4.06898981839711),
            (8, 0.3567271874552811),
            (12, -0.0013990241651590145),
            (13, 2.9475147891527724),
            (14, -9.15095847217987),
        ],
        yt,
    );
    rhs.eval(x + h * 0.7777777777777778, yt, &mut k[15 * dim..16 * dim])?;
    f.resize(8 * dim, 0.0);
    // The last row is the zero offset of the sums below.
    let (f, zero) = f.split_at_mut(7 * dim);
    zero.fill(0.0);
    for i in 0..dim {
        let dy = yn[i] - y[i];
        f[i] = dy;
        f[dim + i] = h * k[i] - dy;
        f[2 * dim + i] = 2.0 * dy - h * (k[12 * dim + i] + k[i]);
    }
    combine(
        simd,
        &zero[..],
        h,
        k,
        [
            (0, -8.428938276109013),
            (5, 0.5667149535193777),
            (6, -3.0689499459498917),
            (7, 2.38466765651207),
            (8, 2.117034582445028),
            (9, -0.871391583777973),
            (10, 2.2404374302607883),
            (11, 0.6315787787694688),
            (12, -0.08899033645133331),
            (13, 18.148505520854727),
            (14, -9.194632392478356),
            (15, -4.436036387594894),
        ],
        &mut f[3 * dim..4 * dim],
    );
    combine(
        simd,
        &zero[..],
        h,
        k,
        [
            (0, 10.427508642579134),
            (5, 242.28349177525817),
            (6, 165.20045171727028),
            (7, -374.5467547226902),
            (8, -22.113666853125306),
            (9, 7.733432668472264),
            (10, -30.674084731089398),
            (11, -9.332130526430229),
            (12, 15.697238121770845),
            (13, -31.139403219565178),
            (14, -9.35292435884448),
            (15, 35.81684148639408),
        ],
        &mut f[4 * dim..5 * dim],
    );
    combine(
        simd,
        &zero[..],
        h,
        k,
        [
            (0, 19.985053242002433),
            (5, -387.0373087493518),
            (6, -189.17813819516758),
            (7, 527.8081592054236),
            (8, -11.57390253995963),
            (9, 6.8812326946963),
            (10, -1.0006050966910838),
            (11, 0.7777137798053443),
            (12, -2.778205752353508),
            (13, -60.19669523126412),
            (14, 84.32040550667716),
            (15, 11.99229113618279),
        ],
        &mut f[5 * dim..6 * dim],
    );
    combine(
        simd,
        &zero[..],
        h,
        k,
        [
            (0, -25.69393346270375),
            (5, -154.18974869023643),
            (6, -231.5293791760455),
            (7, 357.6391179106141),
            (8, 93.40532418362432),
            (9, -37.45832313645163),
            (10, 104.0996495089623),
            (11, 29.8402934266605),
            (12, -43.53345659001114),
            (13, 96.32455395918828),
            (14, -39.17726167561544),
            (15, -149.72683625798564),
        ],
        &mut f[6 * dim..7 * dim],
    );
    Ok(3)
}

fn evaluate(theta: f64, y: &[f64], f: &[f64], out: &mut [f64]) {
    let dim = y.len();
    for i in 0..dim {
        let mut v = 0.0;
        for r in (0..7).rev() {
            v = (v + f[r * dim + i]) * if r % 2 == 0 { theta } else { 1.0 - theta };
        }
        out[i] = y[i] + v;
    }
}

fn crossed_zero(g0: f64, g1: f64) -> bool {
    g0 == 0.0 || g1 == 0.0 || (g0 < 0.0 && g1 > 0.0) || (g0 > 0.0 && g1 < 0.0)
}

fn push_unique<O: OdeOutput>(output: &mut O, t: f64, y: &[f64]) {
    if output
        .times()
        .last()
        .is_some_and(|&last| (last - t).abs() <= time_tol(t))
    {
        return;
    }
    output.push(t, y);
}

pub fn solve_dop853<R: OdeRhs, O: OdeOutput>(
    rhs: &mut R,
    y0: &[f64],
    t0: f64,
    t1: f64,
    opt: &OdeOptions,
    output: &mut O,
) -> Result<OdeStats, String> {
    solve_dop853_with_workspace(rhs, y0, t0, t1, opt, output, &mut Default::default())
}

pub(crate) fn solve_dop853_with_workspace<R: OdeRhs, O: OdeOutput>(
    rhs: &mut R,
    y0: &[f64],
    t0: f64,
    t1: f64,
    opt: &OdeOptions,
    output: &mut O,
    workspace: &mut crate::ode::batch::AdaptiveWorkspace,
) -> Result<OdeStats, String> {
    let dim = rhs.dim();
    let control_dim = rhs.error_control_dim().min(dim);
    let denominator = rhs.error_norm_dim();
    let simd = has_avx2_fma();
    if y0.len() != dim {
        return Err(format!("expected {dim}, got {}", y0.len()));
    }
    if opt.maxiters == 0 {
        return Err("maxiters must be positive".into());
    }
    if t1 < t0 {
        return Err("only forward integration".into());
    }
    if t1 == t0 {
        if opt.save_start {
            output.push(t0, y0);
        }
        return Ok(OdeStats::default());
    }
    if workspace.save_plan.is_none() && opt.saveat.is_some() {
        workspace.save_plan = build_save_plan(opt.saveat.as_deref(), t0, t1, opt.save_start)?;
    }
    let sp = &workspace.save_plan;
    let mut st = OdeStats::default();
    let [y, yn, yt, ds, k, f0, f1, ..] = &mut workspace.buffers;
    y.clear();
    y.extend_from_slice(y0);
    yn.resize(dim, 0.0);
    yt.resize(dim, 0.0);
    k.resize(16 * dim, 0.0);
    let mut x = t0;
    let mut h = if opt.dt.is_finite() && opt.dt > 0.0 {
        opt.dt.min(t1 - t0)
    } else {
        f0.resize(dim, 0.0);
        f1.resize(dim, 0.0);
        hinit(rhs, y, x, t1, opt.abstol, opt.reltol, f0, f1, yt)?
    };
    let mut ctrl = Controller::new(t0, t1);
    // Hairer's step factors; a small beta avoids rejections at the stability limit.
    ctrl.beta = BETA;
    ctrl.alpha = 0.125 - 0.75 * BETA;
    ctrl.facc1 = 3.0;
    ctrl.facc2 = 1.0 / 6.0;
    let pn = sign(1.0, t1 - t0);
    rhs.eval(x, y, &mut k[..dim])?;
    st.rhs_calls += 1;
    let mut event_old = rhs.event_value(x, y)?;
    let mut si = 0usize;
    if let Some(p) = sp {
        while si < p.times.len() && close_to_start(p.times[si], t0) {
            output.push(p.times[si], y);
            si += 1;
        }
    } else if opt.save_start {
        output.push(x, y);
    }
    let mut ns = 0usize;
    let mut last = false;
    while !last {
        if ns > opt.maxiters {
            return Err(format!("Stopped at x={x}. Need more than {ns} steps."));
        }
        if 0.1 * h.abs() <= f64::EPSILON * x.abs() {
            return Err(format!("Stopped at x={x}. Step size underflow."));
        }
        if (x + 1.01 * h - t1) * pn > 0.0 {
            h = t1 - x;
            last = true;
        }
        ns += 1;
        combine(simd, y, h, k, [(0, 0.05260015195876773)], yt);
        rhs.eval(x + h * 0.05260015195876773, yt, &mut k[1 * dim..2 * dim])?;
        combine(
            simd,
            y,
            h,
            k,
            [(0, 0.0197250569845379), (1, 0.0591751709536137)],
            yt,
        );
        rhs.eval(x + h * 0.0789002279381516, yt, &mut k[2 * dim..3 * dim])?;
        combine(
            simd,
            y,
            h,
            k,
            [(0, 0.02958758547680685), (2, 0.08876275643042054)],
            yt,
        );
        rhs.eval(x + h * 0.1183503419072274, yt, &mut k[3 * dim..4 * dim])?;
        combine(
            simd,
            y,
            h,
            k,
            [
                (0, 0.2413651341592667),
                (2, -0.8845494793282861),
                (3, 0.924834003261792),
            ],
            yt,
        );
        rhs.eval(x + h * 0.2816496580927726, yt, &mut k[4 * dim..5 * dim])?;
        combine(
            simd,
            y,
            h,
            k,
            [
                (0, 0.037037037037037035),
                (3, 0.17082860872947386),
                (4, 0.12546768756682242),
            ],
            yt,
        );
        rhs.eval(x + h * 0.3333333333333333, yt, &mut k[5 * dim..6 * dim])?;
        combine(
            simd,
            y,
            h,
            k,
            [
                (0, 0.037109375),
                (3, 0.17025221101954405),
                (4, 0.06021653898045596),
                (5, -0.017578125),
            ],
            yt,
        );
        rhs.eval(x + h * 0.25, yt, &mut k[6 * dim..7 * dim])?;
        combine(
            simd,
            y,
            h,
            k,
            [
                (0, 0.03709200011850479),
                (3, 0.17038392571223998),
                (4, 0.10726203044637328),
                (5, -0.015319437748624402),
                (6, 0.008273789163814023),
            ],
            yt,
        );
        rhs.eval(x + h * 0.3076923076923077, yt, &mut k[7 * dim..8 * dim])?;
        combine(
            simd,
            y,
            h,
            k,
            [
                (0, 0.6241109587160757),
                (3, -3.3608926294469414),
                (4, -0.868219346841726),
                (5, 27.59209969944671),
                (6, 20.154067550477894),
                (7, -43.48988418106996),
            ],
            yt,
        );
        rhs.eval(x + h * 0.6512820512820513, yt, &mut k[8 * dim..9 * dim])?;
        combine(
            simd,
            y,
            h,
            k,
            [
                (0, 0.47766253643826434),
                (3, -2.4881146199716677),
                (4, -0.590290826836843),
                (5, 21.230051448181193),
                (6, 15.279233632882423),
                (7, -33.28821096898486),
                (8, -0.020331201708508627),
            ],
            yt,
        );
        rhs.eval(x + h * 0.6, yt, &mut k[9 * dim..10 * dim])?;
        combine(
            simd,
            y,
            h,
            k,
            [
                (0, -0.9371424300859873),
                (3, 5.186372428844064),
                (4, 1.0914373489967295),
                (5, -8.149787010746927),
                (6, -18.52006565999696),
                (7, 22.739487099350505),
                (8, 2.4936055526796523),
                (9, -3.0467644718982196),
            ],
            yt,
        );
        rhs.eval(x + h * 0.8571428571428571, yt, &mut k[10 * dim..11 * dim])?;
        combine(
            simd,
            y,
            h,
            k,
            [
                (0, 2.273310147516538),
                (3, -10.53449546673725),
                (4, -2.0008720582248625),
                (5, -17.9589318631188),
                (6, 27.94888452941996),
                (7, -2.8589982771350235),
                (8, -8.87285693353063),
                (9, 12.360567175794303),
                (10, 0.6433927460157636),
            ],
            yt,
        );
        rhs.eval(x + h * 1.0, yt, &mut k[11 * dim..12 * dim])?;
        combine(
            simd,
            y,
            h,
            k,
            [
                (0, 0.054293734116568765),
                (5, 4.450312892752409),
                (6, 1.8915178993145003),
                (7, -5.801203960010585),
                (8, 0.3111643669578199),
                (9, -0.1521609496625161),
                (10, 0.20136540080403034),
                (11, 0.04471061572777259),
            ],
            yn,
        );
        st.rhs_calls += 11;
        let err = match R::LANES {
            2 => error::<2>(
                simd,
                y,
                yn,
                h,
                k,
                control_dim,
                denominator,
                opt.abstol,
                opt.reltol,
            ),
            4 => error::<4>(
                simd,
                y,
                yn,
                h,
                k,
                control_dim,
                denominator,
                opt.abstol,
                opt.reltol,
            ),
            8 => error::<8>(
                simd,
                y,
                yn,
                h,
                k,
                control_dim,
                denominator,
                opt.abstol,
                opt.reltol,
            ),
            _ => error::<1>(
                simd,
                y,
                yn,
                h,
                k,
                control_dim,
                denominator,
                opt.abstol,
                opt.reltol,
            ),
        };
        if !err.is_finite() && k[..dim].iter().any(|value| !value.is_finite()) {
            // The first stage is f(x, y) itself, so this is not a step that was
            // too large: shrinking h would only end in "step size underflow".
            return Err(format!(
                "RHS returned a non-finite value at x={x}; check the parameters and initial state."
            ));
        }
        let (acc, hn) = ctrl.accept(err, h);
        if acc {
            st.accepted_steps += 1;
            let xo = x;
            x += h;
            // First stage of the next step, and part of the interpolant.
            rhs.eval(x, yn, &mut k[12 * dim..13 * dim])?;
            st.rhs_calls += 1;
            let mut interpolant = false;
            let event_new = rhs.event_value(x, yn)?;
            let mut event_hit: Option<(f64, Vec<f64>)> = None;
            if let (Some(g0), Some(g1)) = (event_old, event_new) {
                if crossed_zero(g0, g1) {
                    if g0 == 0.0 {
                        event_hit = Some((xo, y.clone()));
                    } else if g1 == 0.0 {
                        event_hit = Some((x, yn.clone()));
                    } else {
                        st.rhs_calls += prepare(rhs, simd, xo, h, y, yn, k, yt, f0)?;
                        interpolant = true;
                        let mut lo = 0.0;
                        let mut hi = 1.0;
                        let mut glo = g0;
                        for _ in 0..60 {
                            let mid = 0.5 * (lo + hi);
                            ds.resize(dim, 0.0);
                            evaluate(mid, y, f0, ds);
                            let gm = rhs.event_value(xo + mid * h, ds)?.ok_or_else(|| {
                                "event disappeared during root finding".to_string()
                            })?;
                            if gm == 0.0 {
                                lo = mid;
                                hi = mid;
                                break;
                            }
                            if (glo < 0.0 && gm > 0.0) || (glo > 0.0 && gm < 0.0) {
                                hi = mid;
                            } else {
                                lo = mid;
                                glo = gm;
                            }
                        }
                        let theta = 0.5 * (lo + hi);
                        ds.resize(dim, 0.0);
                        evaluate(theta, y, f0, ds);
                        event_hit = Some((xo + theta * h, ds.clone()));
                    }
                }
            }
            if let Some(p) = sp {
                let event_time = event_hit.as_ref().map(|(t, _)| *t).unwrap_or(x);
                while si < p.times.len() && p.times[si] <= event_time + time_tol(event_time) {
                    let ts = p.times[si];
                    if ts >= xo - time_tol(xo) {
                        if (ts - xo).abs() <= time_tol(xo) {
                            output.push(ts, y);
                        } else if (ts - x).abs() <= time_tol(x) {
                            output.push(ts, yn);
                        } else {
                            ds.resize(dim, 0.0);
                            if !interpolant {
                                st.rhs_calls += prepare(rhs, simd, xo, h, y, yn, k, yt, f0)?;
                                interpolant = true;
                            }
                            evaluate((ts - xo) / h, y, f0, ds);
                            output.push(ts, ds);
                        }
                    }
                    si += 1;
                }
            } else if event_hit.is_none() {
                output.push(x, yn);
            }
            if let Some((te, ye)) = event_hit {
                push_unique(output, te, &ye);
                st.event_triggered = true;
                st.event_time = te;
                st.event_index = 0;
                break;
            }
            std::mem::swap(y, yn);
            let (f, l) = k.split_at_mut(dim);
            f.copy_from_slice(&l[11 * dim..12 * dim]);
            event_old = event_new;
            if last {
                break;
            }
        } else {
            last = false;
            if st.accepted_steps >= 1 {
                st.rejected_steps += 1;
            }
        }
        h = hn;
    }
    if let Some(p) = sp {
        if si != p.times.len() {
            if st.event_triggered {
                return Ok(st);
            }
            return Err(format!(
                "ended before all saveat: {si} of {}",
                p.times.len()
            ));
        }
    }
    Ok(st)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Oscillator;
    impl OdeRhs for Oscillator {
        fn eval(&mut self, t: f64, y: &[f64], dy: &mut [f64]) -> Result<(), String> {
            let rate = 1.0 + t.cos();
            (dy[0], dy[1]) = (-rate * y[1], rate * y[0]);
            Ok(())
        }
        fn dim(&self) -> usize {
            2
        }
    }

    #[derive(Default)]
    struct Saved {
        t: Vec<f64>,
        y: Vec<Vec<f64>>,
    }
    impl OdeOutput for Saved {
        fn push(&mut self, t: f64, y: &[f64]) {
            self.t.push(t);
            self.y.push(y.to_vec());
        }
        fn times(&self) -> &[f64] {
            &self.t
        }
    }

    #[test]
    fn steps_and_interpolant_follow_the_exact_solution() {
        let times: Vec<f64> = (0..=200).map(|i| i as f64 * 0.1).collect();
        for tol in [1e-6, 1e-9, 1e-12] {
            let options = OdeOptions {
                abstol: tol,
                reltol: tol,
                dt: f64::NAN,
                maxiters: 10_000,
                save_start: true,
                saveat: Some(times.clone()),
            };
            let mut out = Saved::default();
            let stats =
                solve_dop853(&mut Oscillator, &[1.0, 0.0], 0.0, 20.0, &options, &mut out).unwrap();
            assert_eq!(out.t, times);
            let worst = out.t.iter().zip(&out.y).fold(0.0f64, |w, (t, y)| {
                let phase = t + t.sin();
                w.max((y[0] - phase.cos()).abs())
                    .max((y[1] - phase.sin()).abs())
            });
            assert!(worst < 200.0 * tol, "{tol} {worst}");
            assert!(stats.accepted_steps < 300, "{}", stats.accepted_steps);
        }
    }

    #[test]
    fn vector_and_scalar_arithmetic_agree() {
        if !has_avx2_fma() {
            return;
        }
        for n in 1..40 {
            let y: Vec<_> = (0..n).map(|i| (i as f64).sin()).collect();
            let k: Vec<_> = (0..16 * n).map(|i| (i as f64).cos()).collect();
            let run = |simd| {
                let mut out = vec![0.0; n];
                combine(
                    simd,
                    &y,
                    0.13,
                    &k,
                    [(0, 1.1), (5, -2.3), (11, 0.7)],
                    &mut out,
                );
                let norm = error::<1>(simd, &y, &out, 0.13, &k, n, n + 3, 1e-9, 1e-7);
                (out, norm)
            };
            let (a, b) = (run(true), run(false));
            assert!(a.0.iter().zip(&b.0).all(|(p, q)| (p - q).abs() < 1e-14));
            assert!((a.1 - b.1).abs() <= 1e-11 * b.1);
        }
    }

    #[test]
    fn grouped_error_is_that_of_the_worst_trajectory() {
        fn check<const L: usize>() {
            let n = 13;
            let value = |lane: usize, i: usize| ((i * 7 + lane * 31) as f64).cos();
            let single: Vec<f64> = (0..L)
                .map(|lane| {
                    let y: Vec<_> = (0..n).map(|i| value(lane, i)).collect();
                    let k: Vec<_> = (0..16 * n)
                        .map(|i| value(lane, i + 99) * (lane + 1) as f64)
                        .collect();
                    error::<1>(true, &y, &y, 0.2, &k, n, n + 2, 1e-9, 1e-7)
                })
                .collect();
            let y: Vec<_> = (0..n * L).map(|i| value(i % L, i / L)).collect();
            let mut k: Vec<_> = (0..16 * n * L)
                .map(|i| value(i % L, i / L + 99) * (i % L + 1) as f64)
                .collect();
            let worst = single.iter().copied().fold(0.0, f64::max);
            for simd in [true, false] {
                let got = error::<L>(simd, &y, &y, 0.2, &k, n * L, (n + 2) * L, 1e-9, 1e-7);
                assert!((got - worst).abs() < 1e-11 * worst, "{L} {got} {worst}");
            }
            k[L - 1] = f64::NAN;
            let got = error::<L>(true, &y, &y, 0.2, &k, n * L, (n + 2) * L, 1e-9, 1e-7);
            assert!(!got.is_finite());
        }
        if has_avx2_fma() {
            check::<1>();
            check::<2>();
            check::<4>();
            check::<8>();
        }
    }
}
