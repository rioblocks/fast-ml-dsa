//! Pure safe, branchless scalar implementations of all polynomial and sampling kernels.
//!
//! This module contains zero `unsafe` code and serves both as the portable fallback
//! when the `simd` feature is disabled (or on CPUs without AVX2/AVX-512/NEON) and as
//! the reference implementation verified against all SIMD backends.

use crate::poly::{
    F_MONT, F_MONT_QINV, F_STD, F_STD_QINV, GAMMA2_32, GAMMA2_88, Poly, Q, ZETAS, ZETAS_QINV,
    caddq, fqmul_precomp, montgomery_reduce, reduce32,
};

/// Forward NTT (FIPS 204 Algorithm 41).
/// Assumes `|p[i]| < Q` on entry; guarantees `|p[i]| <= Q/2 + 8192 < Q` on exit.
pub(crate) fn ntt(p: &mut Poly) {
    let a = &mut p.0;
    let mut k = 0usize;
    let mut len = 128usize;
    while len >= 1 {
        let mut start = 0usize;
        while start < 256 {
            k += 1;
            let zeta = ZETAS[k];
            let zeta_qinv = ZETAS_QINV[k];
            let end = start + len;
            for j in start..end {
                let t = fqmul_precomp(a[j + len], zeta, zeta_qinv);
                a[j + len] = a[j] - t;
                a[j] += t;
            }
            start = end + len;
        }
        len >>= 1;
    }
    reduce32_poly(p);
}

/// Inverse NTT scaling by `256^-1 * R^2 mod q` (used after `pointwise_mul` / `pointwise_mul_acc`).
/// Assumes `|p[i]| < Q` on entry; guarantees `|p[i]| < Q` on exit.
pub(crate) fn inv_ntt_tomont(p: &mut Poly) {
    inv_ntt_scaled(p, F_MONT, F_MONT_QINV);
}

/// Inverse NTT scaling by `256^-1 * R mod q` (used on standard-domain NTT polynomials).
/// Assumes `|p[i]| < Q` on entry; guarantees `|p[i]| < Q` on exit.
pub(crate) fn inv_ntt_std(p: &mut Poly) {
    inv_ntt_scaled(p, F_STD, F_STD_QINV);
}

#[inline(always)]
fn inv_ntt_scaled(p: &mut Poly, f: i32, f_qinv: i32) {
    let a = &mut p.0;
    let mut k = 256usize;
    let mut len = 1usize;
    while len <= 128 {
        let mut start = 0usize;
        while start < 256 {
            k -= 1;
            let zeta = ZETAS[k];
            let zeta_qinv = ZETAS_QINV[k];
            let end = start + len;
            for j in start..end {
                let t = a[j];
                a[j] = t + a[j + len];
                a[j + len] = fqmul_precomp(a[j + len] - t, zeta, zeta_qinv);
            }
            start = end + len;
        }
        len <<= 1;
    }
    for x in a.iter_mut() {
        *x = fqmul_precomp(*x, f, f_qinv);
    }
}

/// Pointwise multiplication `out[i] = montgomery_reduce(a[i] * b[i])`.
pub(crate) fn pointwise_mul(a: &Poly, b: &Poly, out: &mut Poly) {
    for i in 0..256 {
        out.0[i] = montgomery_reduce((a.0[i] as i64) * (b.0[i] as i64));
    }
}

/// Pointwise dot product `out[i] = montgomery_reduce(sum_j row[j][i] * vec[j][i])`.
/// Uses a single 64-bit accumulator and one Montgomery reduction per coefficient.
pub(crate) fn pointwise_mul_acc(row: &[Poly], vec: &[Poly], out: &mut Poly) {
    debug_assert_eq!(row.len(), vec.len());
    debug_assert!(row.len() <= 8);
    let n = row.len();
    for i in 0..256 {
        let mut acc = 0i64;
        for j in 0..n {
            acc += (row[j].0[i] as i64) * (vec[j].0[i] as i64);
        }
        out.0[i] = montgomery_reduce(acc);
    }
}

/// Fused verify row: `out[i] = montgomery_reduce(sum_j row[j][i] * vec[j][i] - c[i] * t1_2d[i])`.
pub(crate) fn pointwise_mul_acc_sub(
    row: &[Poly],
    vec: &[Poly],
    c: &Poly,
    t1_2d: &Poly,
    out: &mut Poly,
) {
    debug_assert_eq!(row.len(), vec.len());
    debug_assert!(row.len() <= 7);
    let n = row.len();
    for i in 0..256 {
        let mut acc = -((c.0[i] as i64) * (t1_2d.0[i] as i64));
        for j in 0..n {
            acc += (row[j].0[i] as i64) * (vec[j].0[i] as i64);
        }
        out.0[i] = montgomery_reduce(acc);
    }
}

/// `out[i] = a[i] + b[i]` (no reduction).
#[inline]
pub(crate) fn poly_add(a: &Poly, b: &Poly, out: &mut Poly) {
    for i in 0..256 {
        out.0[i] = a.0[i] + b.0[i];
    }
}

/// `out[i] = a[i] - b[i]` (no reduction).
#[inline]
pub(crate) fn poly_sub(a: &Poly, b: &Poly, out: &mut Poly) {
    for i in 0..256 {
        out.0[i] = a.0[i] - b.0[i];
    }
}

/// Reduce all coefficients via `reduce32`.
#[inline]
pub(crate) fn reduce32_poly(p: &mut Poly) {
    for x in p.0.iter_mut() {
        *x = reduce32(*x);
    }
}

/// Map all coefficients from `(-Q, Q)` into `[0, Q)`.
#[inline]
pub(crate) fn caddq_poly(p: &mut Poly) {
    for x in p.0.iter_mut() {
        *x = caddq(*x);
    }
}

/// `a1[i] = (a[i] + (1<<12) - 1) >> 13`, `a0[i] = a[i] - (a1[i] << 13)` for `a[i] in [0, Q)`.
#[inline]
pub(crate) fn power2round(a: &Poly, a1: &mut Poly, a0: &mut Poly) {
    for i in 0..256 {
        let r = a.0[i];
        let r1 = (r + (1 << 12) - 1) >> 13;
        a1.0[i] = r1;
        a0.0[i] = r - (r1 << 13);
    }
}

/// Branchless FIPS 204 Algorithm 36 `Decompose` for `gamma2 = (q - 1) / 32 = 261_888`.
/// Requires `a[i]` in `[0, Q)`.
#[inline(always)]
pub(crate) const fn decompose_coeff_32(a: i32) -> (i32, i32) {
    let mut a1 = (a + 127) >> 7;
    a1 = (a1 * 1025 + (1 << 21)) >> 22;
    a1 &= 15;
    let mut a0 = a - a1 * (2 * GAMMA2_32);
    a0 -= (((Q - 1) / 2 - a0) >> 31) & Q;
    (a1, a0)
}

/// Branchless FIPS 204 Algorithm 36 `Decompose` for `gamma2 = (q - 1) / 88 = 95_232`.
/// Requires `a[i]` in `[0, Q)`.
#[inline(always)]
pub(crate) const fn decompose_coeff_88(a: i32) -> (i32, i32) {
    let mut a1 = (a + 127) >> 7;
    a1 = (a1 * 11_275 + (1 << 23)) >> 24;
    a1 ^= ((43 - a1) >> 31) & a1;
    let mut a0 = a - a1 * (2 * GAMMA2_88);
    a0 -= (((Q - 1) / 2 - a0) >> 31) & Q;
    (a1, a0)
}

/// Vectorized/scalar `decompose` for `gamma2 = (q - 1) / 32`.
pub(crate) fn decompose_32(a: &Poly, a1: &mut Poly, a0: &mut Poly) {
    for i in 0..256 {
        let (r1, r0) = decompose_coeff_32(a.0[i]);
        a1.0[i] = r1;
        a0.0[i] = r0;
    }
}

/// Vectorized/scalar `decompose` for `gamma2 = (q - 1) / 88`.
pub(crate) fn decompose_88(a: &Poly, a1: &mut Poly, a0: &mut Poly) {
    for i in 0..256 {
        let (r1, r0) = decompose_coeff_88(a.0[i]);
        a1.0[i] = r1;
        a0.0[i] = r0;
    }
}

/// Fast branchless `make_hint` (3 comparisons per coeff, zero decomposes).
/// Input: `a0 = w0 - cs2 + ct0` (centered), `a1 = w1`.
/// Appends set hint indices (up to remaining capacity of `out_indices`) and returns total hint count.
#[inline]
pub(crate) fn make_hint_32(
    a0: &Poly,
    a1: &Poly,
    out_indices: &mut [u8],
    written: usize,
) -> usize {
    make_hint_generic(a0, a1, GAMMA2_32, out_indices, written)
}

/// Fast branchless `make_hint` for `gamma2 = (q - 1) / 88`.
#[inline]
pub(crate) fn make_hint_88(
    a0: &Poly,
    a1: &Poly,
    out_indices: &mut [u8],
    written: usize,
) -> usize {
    make_hint_generic(a0, a1, GAMMA2_88, out_indices, written)
}

#[inline(always)]
fn make_hint_generic(
    a0: &Poly,
    a1: &Poly,
    gamma2: i32,
    out_indices: &mut [u8],
    mut written: usize,
) -> usize {
    let cap = out_indices.len();
    let mut count = 0usize;
    for i in 0..256 {
        let x0 = a0.0[i];
        let x1 = a1.0[i];
        let hint = (x0 > gamma2) | (x0 < -gamma2) | ((x0 == -gamma2) & (x1 != 0));
        if hint {
            if written < cap {
                out_indices[written] = i as u8;
                written += 1;
            }
            count += 1;
        }
    }
    count
}

/// Apply sparse hint indices (strictly increasing slice of `0..=255`) to `a` (in `[0, Q)`)
/// and write `w1` for `gamma2 = (q - 1) / 32` (`m = 16`).
pub(crate) fn use_hint_32(a: &Poly, hint_indices: &[u8], out: &mut Poly) {
    let mut hi = 0usize;
    let hlen = hint_indices.len();
    for i in 0..256 {
        let (a1, a0) = decompose_coeff_32(a.0[i]);
        let h = if hi < hlen && hint_indices[hi] as usize == i {
            hi += 1;
            true
        } else {
            false
        };
        let adj = if a0 > 0 {
            (a1 + 1) & 15
        } else {
            (a1 - 1) & 15
        };
        out.0[i] = if h { adj } else { a1 };
    }
}

/// Apply sparse hint indices (strictly increasing slice of `0..=255`) to `a` (in `[0, Q)`)
/// and write `w1` for `gamma2 = (q - 1) / 88` (`m = 44`).
pub(crate) fn use_hint_88(a: &Poly, hint_indices: &[u8], out: &mut Poly) {
    let mut hi = 0usize;
    let hlen = hint_indices.len();
    for i in 0..256 {
        let (a1, a0) = decompose_coeff_88(a.0[i]);
        let h = if hi < hlen && hint_indices[hi] as usize == i {
            hi += 1;
            true
        } else {
            false
        };
        let adj = if a0 > 0 {
            if a1 == 43 { 0 } else { a1 + 1 }
        } else if a1 == 0 {
            43
        } else {
            a1 - 1
        };
        out.0[i] = if h { adj } else { a1 };
    }
}

/// Constant-time infinity-norm check: returns `true` iff any `|p[i]| >= bound`.
/// Assumes `bound > 0` and `|p[i]| < Q` (branchless reduction, no early exit).
#[inline]
pub(crate) fn chknorm(p: &Poly, bound: i32) -> bool {
    let mut fail = 0i32;
    for i in 0..256 {
        let x = p.0[i];
        // Branchless |x|: sign = x >> 31, abs = x - (sign & (2 * x))
        let t = x >> 31;
        let abs = x - (t & (x.wrapping_add(x)));
        // Negative iff abs >= bound (i.e. bound - 1 - abs < 0)
        fail |= bound - 1 - abs;
    }
    fail < 0
}

/// Rejection-sample uniform elements `< Q` from 3-byte chunks (FIPS 204 Algorithm 30).
/// Returns new total filled count (`<= 256`).
#[inline]
pub(crate) fn rej_uniform(out: &mut [i32; 256], mut filled: usize, buf: &[u8]) -> usize {
    let mut pos = 0usize;
    let len = buf.len();
    while filled < 256 && pos + 3 <= len {
        let b0 = buf[pos] as u32;
        let b1 = buf[pos + 1] as u32;
        let b2 = (buf[pos + 2] & 0x7F) as u32;
        pos += 3;
        let z = b0 | (b1 << 8) | (b2 << 16);
        if z < Q as u32 {
            out[filled] = z as i32;
            filled += 1;
        }
    }
    filled
}

/// Rejection-sample bounded coefficients in `[-2, 2]` (FIPS 204 Algorithm 31, `eta = 2`).
/// Returns new total filled count (`<= 256`).
#[inline]
pub(crate) fn rej_eta2(out: &mut [i32; 256], mut filled: usize, buf: &[u8]) -> usize {
    let mut pos = 0usize;
    let len = buf.len();
    while filled < 256 && pos < len {
        let byte = buf[pos];
        pos += 1;
        let t0 = (byte & 0x0F) as i32;
        let t1 = (byte >> 4) as i32;
        if t0 < 15 {
            let m = t0 - ((t0 * 205) >> 10) * 5;
            out[filled] = 2 - m;
            filled += 1;
        }
        if t1 < 15 && filled < 256 {
            let m = t1 - ((t1 * 205) >> 10) * 5;
            out[filled] = 2 - m;
            filled += 1;
        }
    }
    filled
}

/// Rejection-sample bounded coefficients in `[-4, 4]` (FIPS 204 Algorithm 31, `eta = 4`).
/// Returns new total filled count (`<= 256`).
#[inline]
pub(crate) fn rej_eta4(out: &mut [i32; 256], mut filled: usize, buf: &[u8]) -> usize {
    let mut pos = 0usize;
    let len = buf.len();
    while filled < 256 && pos < len {
        let byte = buf[pos];
        pos += 1;
        let t0 = (byte & 0x0F) as i32;
        let t1 = (byte >> 4) as i32;
        if t0 < 9 {
            out[filled] = 4 - t0;
            filled += 1;
        }
        if t1 < 9 && filled < 256 {
            out[filled] = 4 - t1;
            filled += 1;
        }
    }
    filled
}
