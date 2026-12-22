//! Field constants, Montgomery twiddle tables, and 64-byte aligned polynomial storage.

use ctutils::{Choice, CtEq};

#[cfg(feature = "zeroize")]
use zeroize::Zeroize;

/// ML-DSA prime modulus `q = 2^23 - 2^13 + 1 = 8_380_417`.
pub(crate) const Q: i32 = 8_380_417;

/// `q^-1 mod 2^32 = 58_728_449` (so `Q * QINV == 1 mod 2^32`).
pub(crate) const QINV: i32 = 58_728_449;

/// Inverse NTT Montgomery scale `256^-1 * R^2 mod q` (`R = 2^32`).
/// Used when inverting products produced by `pointwise_mul` / `pointwise_mul_acc`
/// (which carry an extra factor of `R^-1`).
pub(crate) const F_MONT: i32 = 41_978;
pub(crate) const F_MONT_QINV: i32 = F_MONT.wrapping_mul(QINV);

/// Inverse NTT standard scale `256^-1 * R mod q = 2^24 mod q`.
/// Used when inverting standard-domain NTT polynomials (e.g., `s1_hat`, `s2_hat`, `t0_hat`).
pub(crate) const F_STD: i32 = 16_382;
pub(crate) const F_STD_QINV: i32 = F_STD.wrapping_mul(QINV);

/// `gamma2 = (q - 1) / 32` (ML-DSA-65 and ML-DSA-87).
pub(crate) const GAMMA2_32: i32 = 261_888;
/// `gamma2 = (q - 1) / 88` (ML-DSA-44).
pub(crate) const GAMMA2_88: i32 = 95_232;

/// Primitive 512th root of unity in `Z_q`.
const ZETA: u64 = 1753;

/// `x mod q` centered in `[-(q - 1) / 2, (q - 1) / 2]`.
const fn centered(x: u64) -> i32 {
    let q = Q as u64;
    if x > (q - 1) / 2 {
        (x as i64 - q as i64) as i32
    } else {
        x as i32
    }
}

/// Bit-reverse an 8-bit integer.
const fn bitrev8(mut x: usize) -> usize {
    let mut out = 0;
    let mut i = 0;
    while i < 8 {
        out = (out << 1) | (x & 1);
        x >>= 1;
        i += 1;
    }
    out
}

/// Precomputed twiddles `zeta^bitrev8(i) * R mod q`, centered in `(-q/2, q/2)`.
pub(crate) const ZETAS: [i32; 256] = {
    let q = Q as u64;
    let r = (1u64 << 32) % q;
    let mut pow = [0u64; 256];
    let mut acc = 1u64;
    let mut i = 0;
    while i < 256 {
        pow[i] = acc;
        acc = (acc * ZETA) % q;
        i += 1;
    }
    assert!(acc == q - 1, "zeta^256 must be -1 mod q");

    let mut out = [0i32; 256];
    let mut i = 0;
    while i < 256 {
        out[i] = centered((pow[bitrev8(i)] * r) % q);
        i += 1;
    }
    out
};

/// Precomputed `ZETAS[i] * QINV mod 2^32` for Seiler Montgomery butterfly.
pub(crate) const ZETAS_QINV: [i32; 256] = {
    let mut out = [0i32; 256];
    let mut i = 0;
    while i < 256 {
        out[i] = ZETAS[i].wrapping_mul(QINV);
        i += 1;
    }
    out
};

/// Compile-time verification of all Montgomery constants.
const _: () = {
    let q = Q as u64;
    assert!(Q.wrapping_mul(QINV) == 1);
    let r = (1u64 << 32) % q;
    let r2 = (r * r) % q;
    // 256^-1 mod q = 2^-8 mod q
    let inv2 = q.div_ceil(2);
    let mut inv256 = 1u64;
    let mut i = 0;
    while i < 8 {
        inv256 = (inv256 * inv2) % q;
        i += 1;
    }
    assert!((inv256 * r) % q == F_STD as u64);
    assert!((inv256 * r2) % q == F_MONT as u64);
    assert!(Q == (1 << 23) - (1 << 13) + 1);
    assert!((Q - 1) / 32 == GAMMA2_32);
    assert!((Q - 1) / 88 == GAMMA2_88);
};

/// A degree-255 polynomial in `R_q` or `T_q`, 64-byte aligned for AVX-512.
#[doc(hidden)]
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Poly(pub(crate) [i32; 256]);

impl Poly {
    pub(crate) const ZERO: Self = Self([0i32; 256]);
}

impl Default for Poly {
    #[inline(always)]
    fn default() -> Self {
        Self::ZERO
    }
}

impl CtEq for Poly {
    #[inline]
    fn ct_eq(&self, other: &Self) -> Choice {
        let mut diff = 0u32;
        for i in 0..256 {
            diff |= (self.0[i] ^ other.0[i]).cast_unsigned();
        }
        diff.ct_eq(&0)
    }
}

#[cfg(feature = "zeroize")]
impl Zeroize for Poly {
    #[inline]
    fn zeroize(&mut self) {
        self.0.zeroize();
    }
}

/// Scalar Montgomery reduction: `a * R^-1 mod q` in `(-q, q)` for `|a| < q * 2^31`.
#[inline(always)]
pub(crate) const fn montgomery_reduce(a: i64) -> i32 {
    let t = (a as i32).wrapping_mul(QINV);
    ((a - (t as i64) * (Q as i64)) >> 32) as i32
}

/// Seiler Montgomery multiplication with precomputed `b_qinv = b * QINV mod 2^32`.
/// Computes `a * b * R^-1 mod q` in `(-q, q)` for `|a| < 2^31` and `|b| <= (q - 1) / 2`.
#[inline(always)]
pub(crate) const fn fqmul_precomp(a: i32, b: i32, b_qinv: i32) -> i32 {
    let t = a.wrapping_mul(b_qinv);
    let hi_ab = ((a as i64) * (b as i64)) >> 32;
    let hi_tq = ((t as i64) * (Q as i64)) >> 32;
    (hi_ab - hi_tq) as i32
}

/// Barrett-like shift-only reduction: leaves `r ≡ a (mod q)` with `|r| <= 2^22 + |t| * 8191`
/// (`<= 4_268_023` for `|a| < 9 * Q`, and strictly `< Q` for `|a| < 2^31 - 2^22`).
#[inline(always)]
pub(crate) const fn reduce32(a: i32) -> i32 {
    let t = (a + (1 << 22)) >> 23;
    a - t.wrapping_mul(Q)
}

/// Map `(-q, q)` to `[0, q)`.
#[inline(always)]
pub(crate) const fn caddq(a: i32) -> i32 {
    a + ((a >> 31) & Q)
}
