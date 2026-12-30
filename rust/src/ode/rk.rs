//! Arithmetic shared by the adaptive fifth-order methods. Keep coefficient
//! order, rounding (no fused multiply-add), and the scalar error reduction.
use super::common::max_lane_rms;

#[derive(Clone, Copy)]
pub(super) struct Arithmetic {
    #[cfg(target_arch = "x86_64")]
    avx2: bool,
}

impl Arithmetic {
    pub fn detect() -> Self {
        Self {
            #[cfg(target_arch = "x86_64")]
            avx2: is_x86_feature_detected!("avx2"),
        }
    }

    #[inline]
    pub fn stage<const N: usize>(self, y: &[f64], h: f64, k: &[f64], a: [f64; N], out: &mut [f64]) {
        let n = y.len();
        let mut start = 0;
        #[cfg(target_arch = "x86_64")]
        if self.avx2 {
            assert!(out.len() >= n && N > 0 && n <= k.len() / N);
            // SAFETY: detected AVX2, N complete derivative rows, full output.
            start = unsafe { vector::stage(y, h, k, a, out) };
        }
        for i in start..n {
            if N == 1 {
                out[i] = y[i] + h * a[0] * k[i];
            } else {
                let mut v = a[0] * k[i];
                for j in 1..N {
                    v += a[j] * k[j * n + i];
                }
                out[i] = y[i] + h * v;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn error<const L: usize, const N: usize>(
        self,
        y: &[f64],
        yn: &[f64],
        h: f64,
        k: &[f64],
        terms: [(usize, f64); N],
        count: usize,
        denominator: usize,
        atol: f64,
        rtol: f64,
    ) -> f64 {
        let n = y.len();
        let mut sums = [0.; L];
        let mut start = 0;
        #[cfg(target_arch = "x86_64")]
        if self.avx2 && L == 1 && count >= 4 {
            assert!(
                count <= n
                    && count <= yn.len()
                    && N > 0
                    && terms.iter().all(|&(j, _)| j < k.len() / n)
            );
            // SAFETY: all referenced rows have at least count entries.
            (start, sums[0]) = unsafe { vector::error(y, yn, h, k, terms, count, atol, rtol) };
        }
        for i in start..count {
            let scale = atol + y[i].abs().max(yn[i].abs()) * rtol;
            let mut v = terms[0].1 * k[terms[0].0 * n + i];
            for &(j, e) in &terms[1..] {
                v += e * k[j * n + i];
            }
            let q = h * v / scale;
            sums[i % L] += q * q;
        }
        max_lane_rms(sums, denominator)
    }
}

#[cfg(target_arch = "x86_64")]
mod vector {
    use std::arch::x86_64::*;

    // Only process complete groups. The caller handles the scalar remainder.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn stage<const N: usize>(
        y: &[f64],
        h: f64,
        k: &[f64],
        a: [f64; N],
        out: &mut [f64],
    ) -> usize {
        let n = y.len();
        let end = n / 4 * 4;
        for i in (0..end).step_by(4) {
            let mut v = _mm256_mul_pd(
                _mm256_set1_pd(if N == 1 { h * a[0] } else { a[0] }),
                _mm256_loadu_pd(k.as_ptr().add(i)),
            );
            for (j, &c) in a.iter().enumerate().skip(1) {
                let r = _mm256_loadu_pd(k.as_ptr().add(j * n + i));
                v = _mm256_add_pd(v, _mm256_mul_pd(_mm256_set1_pd(c), r));
            }
            if N != 1 {
                v = _mm256_mul_pd(_mm256_set1_pd(h), v);
            }
            let base = _mm256_loadu_pd(y.as_ptr().add(i));
            _mm256_storeu_pd(out.as_mut_ptr().add(i), _mm256_add_pd(base, v));
        }
        end
    }

    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn error<const N: usize>(
        y: &[f64],
        yn: &[f64],
        h: f64,
        k: &[f64],
        terms: [(usize, f64); N],
        count: usize,
        atol: f64,
        rtol: f64,
    ) -> (usize, f64) {
        let n = y.len();
        let end = count / 4 * 4;
        let mut sum = 0.;
        let mask = _mm256_set1_pd(-0.);
        for i in (0..end).step_by(4) {
            let mut v = _mm256_mul_pd(
                _mm256_set1_pd(terms[0].1),
                _mm256_loadu_pd(k.as_ptr().add(terms[0].0 * n + i)),
            );
            for &(j, c) in &terms[1..] {
                let r = _mm256_loadu_pd(k.as_ptr().add(j * n + i));
                v = _mm256_add_pd(v, _mm256_mul_pd(_mm256_set1_pd(c), r));
            }
            let old = _mm256_andnot_pd(mask, _mm256_loadu_pd(y.as_ptr().add(i)));
            let new = _mm256_andnot_pd(mask, _mm256_loadu_pd(yn.as_ptr().add(i)));
            let scale = _mm256_add_pd(
                _mm256_set1_pd(atol),
                _mm256_mul_pd(_mm256_max_pd(old, new), _mm256_set1_pd(rtol)),
            );
            let q = _mm256_div_pd(_mm256_mul_pd(_mm256_set1_pd(h), v), scale);
            let mut squares = [0.; 4];
            _mm256_storeu_pd(squares.as_mut_ptr(), _mm256_mul_pd(q, q));
            for x in squares {
                sum += x;
            }
        }
        (end, sum)
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::Arithmetic;

    #[test]
    fn preserves_scalar_order_including_tails_and_integral() {
        let fast = Arithmetic::detect();
        let scalar = Arithmetic { avx2: false };
        for n in 2..40 {
            let y: Vec<_> = (0..n).map(|i| (i as f64).sin()).collect();
            let k: Vec<_> = (0..7 * n).map(|i| (i as f64).cos()).collect();
            let run = |op: Arithmetic| {
                let mut out = vec![0.; n];
                op.stage(&y, 0.13, &k, [0.12], &mut out);
                let first = out.clone();
                op.stage(&y, 0.13, &k, [1.1, -2.3, 0., -0.2, 5.1, 0.7], &mut out);
                let norm = op.error::<1, _>(
                    &y,
                    &out,
                    0.13,
                    &k,
                    [(0, 0.9), (2, 0.5), (4, -1.1), (6, -0.2)],
                    n - 1,
                    n + 5,
                    1e-9,
                    1e-7,
                );
                (first, out, norm)
            };
            assert_eq!(run(fast), run(scalar));
        }
    }
}
