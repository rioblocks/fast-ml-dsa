//! aarch64 NEON 4-lane SIMD kernels matching `scalar` bit-for-bit.

use core::arch::aarch64::*;

use crate::poly::{
    F_MONT, F_MONT_QINV, F_STD, F_STD_QINV, GAMMA2_32, GAMMA2_88, Poly, Q, QINV, ZETAS, ZETAS_QINV,
};

/// 16-byte aligned 4-lane twiddle table wrapper for `.rodata`.
#[repr(C, align(16))]
struct Align16<T>(T);

const NTT_L2_Z: Align16<[[i32; 4]; 32]> = {
    let mut out = [[0i32; 4]; 32];
    let mut b = 0;
    while b < 32 {
        let z0 = ZETAS[64 + 2 * b];
        let z1 = ZETAS[64 + 2 * b + 1];
        out[b] = [z0, z0, z1, z1];
        b += 1;
    }
    Align16(out)
};

const NTT_L2_ZQ: Align16<[[i32; 4]; 32]> = {
    let mut out = [[0i32; 4]; 32];
    let mut b = 0;
    while b < 32 {
        let z0 = ZETAS_QINV[64 + 2 * b];
        let z1 = ZETAS_QINV[64 + 2 * b + 1];
        out[b] = [z0, z0, z1, z1];
        b += 1;
    }
    Align16(out)
};

const INTT_L1_Z: Align16<[[i32; 4]; 32]> = {
    let mut out = [[0i32; 4]; 32];
    let mut b = 0;
    while b < 32 {
        let base = 255 - 4 * b;
        out[b] = [ZETAS[base], ZETAS[base - 1], ZETAS[base - 2], ZETAS[base - 3]];
        b += 1;
    }
    Align16(out)
};

const INTT_L1_ZQ: Align16<[[i32; 4]; 32]> = {
    let mut out = [[0i32; 4]; 32];
    let mut b = 0;
    while b < 32 {
        let base = 255 - 4 * b;
        out[b] = [
            ZETAS_QINV[base],
            ZETAS_QINV[base - 1],
            ZETAS_QINV[base - 2],
            ZETAS_QINV[base - 3],
        ];
        b += 1;
    }
    Align16(out)
};

const INTT_L2_Z: Align16<[[i32; 4]; 32]> = {
    let mut out = [[0i32; 4]; 32];
    let mut b = 0;
    while b < 32 {
        let z0 = ZETAS[127 - 2 * b];
        let z1 = ZETAS[126 - 2 * b];
        out[b] = [z0, z0, z1, z1];
        b += 1;
    }
    Align16(out)
};

const INTT_L2_ZQ: Align16<[[i32; 4]; 32]> = {
    let mut out = [[0i32; 4]; 32];
    let mut b = 0;
    while b < 32 {
        let z0 = ZETAS_QINV[127 - 2 * b];
        let z1 = ZETAS_QINV[126 - 2 * b];
        out[b] = [z0, z0, z1, z1];
        b += 1;
    }
    Align16(out)
};

#[cfg(target_endian = "little")]
const IDX_Z18: Align16<[u8; 16]> = Align16([0, 1, 2, 3, 2, 3, 4, 5, 4, 5, 6, 7, 6, 7, 8, 9]);
#[cfg(target_endian = "little")]
const IDX_Z20: Align16<[u8; 16]> = Align16([0, 1, 2, 3, 2, 3, 4, 5, 5, 6, 7, 8, 7, 8, 9, 10]);
#[cfg(target_endian = "little")]
const IDX_T1_LO: Align16<[u8; 16]> = Align16([0, 1, 2, 3, 1, 2, 3, 4, 2, 3, 4, 5, 3, 4, 5, 6]);
#[cfg(target_endian = "little")]
const IDX_T1_HI: Align16<[u8; 16]> =
    Align16([5, 6, 7, 8, 6, 7, 8, 9, 7, 8, 9, 10, 8, 9, 10, 11]);

#[inline(always)]
unsafe fn mont_reduce_i64(a: int64x2_t, q: int32x2_t, qinv: int32x2_t) -> int32x2_t {
    // SAFETY: Caller has enabled NEON target feature.
    unsafe {
        let a_lo = vmovn_s64(a);
        let t = vmul_s32(a_lo, qinv);
        let tq = vmull_s32(t, q);
        let diff = vsubq_s64(a, tq);
        vshrn_n_s64::<32>(diff)
    }
}

/// Seiler Montgomery multiplication: `a * b * R^-1 mod q`, bit-for-bit identical to
/// `poly::fqmul_precomp`.
#[inline(always)]
unsafe fn fqmul_vec(
    a: int32x4_t,
    b: int32x4_t,
    b_qinv: int32x4_t,
    q_lo: int32x2_t,
    q: int32x4_t,
) -> int32x4_t {
    // SAFETY: Caller has enabled NEON target feature.
    unsafe {
        let t = vmulq_s32(a, b_qinv);
        let ab_lo = vmull_s32(vget_low_s32(a), vget_low_s32(b));
        let ab_hi = vmull_high_s32(a, b);
        let tq_lo = vmull_s32(vget_low_s32(t), q_lo);
        let tq_hi = vmull_high_s32(t, q);
        let hi_ab = vshrn_high_n_s64::<32>(vshrn_n_s64::<32>(ab_lo), ab_hi);
        let hi_tq = vshrn_high_n_s64::<32>(vshrn_n_s64::<32>(tq_lo), tq_hi);
        vsubq_s32(hi_ab, hi_tq)
    }
}

#[inline(always)]
unsafe fn ct_butterfly(
    a: &mut int32x4_t,
    b: &mut int32x4_t,
    z: int32x4_t,
    zq: int32x4_t,
    q_lo: int32x2_t,
    q: int32x4_t,
) {
    // SAFETY: Caller has enabled NEON target feature.
    unsafe {
        let t = fqmul_vec(*b, z, zq, q_lo, q);
        *b = vsubq_s32(*a, t);
        *a = vaddq_s32(*a, t);
    }
}

#[inline(always)]
unsafe fn gs_butterfly(
    a: &mut int32x4_t,
    b: &mut int32x4_t,
    z: int32x4_t,
    zq: int32x4_t,
    q_lo: int32x2_t,
    q: int32x4_t,
) {
    // SAFETY: Caller has enabled NEON target feature.
    unsafe {
        let t = *a;
        *a = vaddq_s32(t, *b);
        *b = fqmul_vec(vsubq_s32(*b, t), z, zq, q_lo, q);
    }
}

#[inline(always)]
unsafe fn reduce32_vec(a: int32x4_t, q: int32x4_t, c_round: int32x4_t) -> int32x4_t {
    // SAFETY: Caller has enabled NEON target feature.
    unsafe {
        let t = vshrq_n_s32::<23>(vaddq_s32(a, c_round));
        vmlsq_s32(a, t, q)
    }
}

#[inline(always)]
unsafe fn decompose_32_vec(a: int32x4_t) -> (int32x4_t, int32x4_t) {
    // SAFETY: Caller has enabled NEON target feature.
    unsafe {
        let c127 = vdupq_n_s32(127);
        let mul = vdupq_n_s32(1025);
        let rnd = vdupq_n_s32(1 << 21);
        let m15 = vdupq_n_s32(15);
        let two_g2 = vdupq_n_s32(2 * GAMMA2_32);
        let q_half = vdupq_n_s32((Q - 1) / 2);
        let q = vdupq_n_s32(Q);
        let t = vshrq_n_s32::<7>(vaddq_s32(a, c127));
        let r1 = vandq_s32(vshrq_n_s32::<22>(vmlaq_s32(rnd, t, mul)), m15);
        let r0_raw = vmlsq_s32(a, r1, two_g2);
        let gt = vreinterpretq_s32_u32(vcgtq_s32(r0_raw, q_half));
        let r0 = vsubq_s32(r0_raw, vandq_s32(gt, q));
        (r1, r0)
    }
}

#[inline(always)]
unsafe fn decompose_88_vec(a: int32x4_t) -> (int32x4_t, int32x4_t) {
    // SAFETY: Caller has enabled NEON target feature.
    unsafe {
        let c127 = vdupq_n_s32(127);
        let mul = vdupq_n_s32(11_275);
        let rnd = vdupq_n_s32(1 << 23);
        let c43 = vdupq_n_s32(43);
        let two_g2 = vdupq_n_s32(2 * GAMMA2_88);
        let q_half = vdupq_n_s32((Q - 1) / 2);
        let q = vdupq_n_s32(Q);
        let t = vshrq_n_s32::<7>(vaddq_s32(a, c127));
        let r1_raw = vshrq_n_s32::<24>(vmlaq_s32(rnd, t, mul));
        let wrap = vcgtq_s32(r1_raw, c43);
        let r1 = vbicq_s32(r1_raw, vreinterpretq_s32_u32(wrap));
        let r0_raw = vmlsq_s32(a, r1, two_g2);
        let gt = vreinterpretq_s32_u32(vcgtq_s32(r0_raw, q_half));
        let r0 = vsubq_s32(r0_raw, vandq_s32(gt, q));
        (r1, r0)
    }
}

/// Forward NTT (FIPS 204 Algorithm 41), fused into 3 register-resident passes:
/// `(128, 64, 32)`, `(16, 8, 4)`, and `(2, 1) + reduce32`.
/// Matches `scalar::ntt` bit-for-bit.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn ntt_neon(p: &mut Poly) {
    // SAFETY: NEON is enabled; all pointer offsets are strictly < 256 within `p.0`.
    unsafe {
        let q = vdupq_n_s32(Q);
        let q_lo = vget_low_s32(q);
        let ptr = p.0.as_mut_ptr();

        // Pass 1: fused layers len = 128, 64, 32 (8 vectors per j in 0..32 step 4).
        let z1 = vdupq_n_s32(ZETAS[1]);
        let zq1 = vdupq_n_s32(ZETAS_QINV[1]);
        let z2 = vdupq_n_s32(ZETAS[2]);
        let zq2 = vdupq_n_s32(ZETAS_QINV[2]);
        let z3 = vdupq_n_s32(ZETAS[3]);
        let zq3 = vdupq_n_s32(ZETAS_QINV[3]);
        let z4 = vdupq_n_s32(ZETAS[4]);
        let zq4 = vdupq_n_s32(ZETAS_QINV[4]);
        let z5 = vdupq_n_s32(ZETAS[5]);
        let zq5 = vdupq_n_s32(ZETAS_QINV[5]);
        let z6 = vdupq_n_s32(ZETAS[6]);
        let zq6 = vdupq_n_s32(ZETAS_QINV[6]);
        let z7 = vdupq_n_s32(ZETAS[7]);
        let zq7 = vdupq_n_s32(ZETAS_QINV[7]);

        for j in (0..32).step_by(4) {
            let mut v0 = vld1q_s32(ptr.add(j));
            let mut v1 = vld1q_s32(ptr.add(j + 32));
            let mut v2 = vld1q_s32(ptr.add(j + 64));
            let mut v3 = vld1q_s32(ptr.add(j + 96));
            let mut v4 = vld1q_s32(ptr.add(j + 128));
            let mut v5 = vld1q_s32(ptr.add(j + 160));
            let mut v6 = vld1q_s32(ptr.add(j + 192));
            let mut v7 = vld1q_s32(ptr.add(j + 224));

            // len = 128
            ct_butterfly(&mut v0, &mut v4, z1, zq1, q_lo, q);
            ct_butterfly(&mut v1, &mut v5, z1, zq1, q_lo, q);
            ct_butterfly(&mut v2, &mut v6, z1, zq1, q_lo, q);
            ct_butterfly(&mut v3, &mut v7, z1, zq1, q_lo, q);

            // len = 64
            ct_butterfly(&mut v0, &mut v2, z2, zq2, q_lo, q);
            ct_butterfly(&mut v1, &mut v3, z2, zq2, q_lo, q);
            ct_butterfly(&mut v4, &mut v6, z3, zq3, q_lo, q);
            ct_butterfly(&mut v5, &mut v7, z3, zq3, q_lo, q);

            // len = 32
            ct_butterfly(&mut v0, &mut v1, z4, zq4, q_lo, q);
            ct_butterfly(&mut v2, &mut v3, z5, zq5, q_lo, q);
            ct_butterfly(&mut v4, &mut v5, z6, zq6, q_lo, q);
            ct_butterfly(&mut v6, &mut v7, z7, zq7, q_lo, q);

            vst1q_s32(ptr.add(j), v0);
            vst1q_s32(ptr.add(j + 32), v1);
            vst1q_s32(ptr.add(j + 64), v2);
            vst1q_s32(ptr.add(j + 96), v3);
            vst1q_s32(ptr.add(j + 128), v4);
            vst1q_s32(ptr.add(j + 160), v5);
            vst1q_s32(ptr.add(j + 192), v6);
            vst1q_s32(ptr.add(j + 224), v7);
        }

        // Pass 2: fused layers len = 16, 8, 4 (8 contiguous blocks of 32 coeffs).
        for b in 0..8 {
            let base = ptr.add(b * 32);
            let mut v0 = vld1q_s32(base);
            let mut v1 = vld1q_s32(base.add(4));
            let mut v2 = vld1q_s32(base.add(8));
            let mut v3 = vld1q_s32(base.add(12));
            let mut v4 = vld1q_s32(base.add(16));
            let mut v5 = vld1q_s32(base.add(20));
            let mut v6 = vld1q_s32(base.add(24));
            let mut v7 = vld1q_s32(base.add(28));

            // len = 16
            let z = vdupq_n_s32(ZETAS[8 + b]);
            let zq = vdupq_n_s32(ZETAS_QINV[8 + b]);
            ct_butterfly(&mut v0, &mut v4, z, zq, q_lo, q);
            ct_butterfly(&mut v1, &mut v5, z, zq, q_lo, q);
            ct_butterfly(&mut v2, &mut v6, z, zq, q_lo, q);
            ct_butterfly(&mut v3, &mut v7, z, zq, q_lo, q);

            // len = 8
            let k8 = 16 + 2 * b;
            let z = vdupq_n_s32(ZETAS[k8]);
            let zq = vdupq_n_s32(ZETAS_QINV[k8]);
            ct_butterfly(&mut v0, &mut v2, z, zq, q_lo, q);
            ct_butterfly(&mut v1, &mut v3, z, zq, q_lo, q);
            let z = vdupq_n_s32(ZETAS[k8 + 1]);
            let zq = vdupq_n_s32(ZETAS_QINV[k8 + 1]);
            ct_butterfly(&mut v4, &mut v6, z, zq, q_lo, q);
            ct_butterfly(&mut v5, &mut v7, z, zq, q_lo, q);

            // len = 4
            let k4 = 32 + 4 * b;
            ct_butterfly(
                &mut v0,
                &mut v1,
                vdupq_n_s32(ZETAS[k4]),
                vdupq_n_s32(ZETAS_QINV[k4]),
                q_lo,
                q,
            );
            ct_butterfly(
                &mut v2,
                &mut v3,
                vdupq_n_s32(ZETAS[k4 + 1]),
                vdupq_n_s32(ZETAS_QINV[k4 + 1]),
                q_lo,
                q,
            );
            ct_butterfly(
                &mut v4,
                &mut v5,
                vdupq_n_s32(ZETAS[k4 + 2]),
                vdupq_n_s32(ZETAS_QINV[k4 + 2]),
                q_lo,
                q,
            );
            ct_butterfly(
                &mut v6,
                &mut v7,
                vdupq_n_s32(ZETAS[k4 + 3]),
                vdupq_n_s32(ZETAS_QINV[k4 + 3]),
                q_lo,
                q,
            );

            vst1q_s32(base, v0);
            vst1q_s32(base.add(4), v1);
            vst1q_s32(base.add(8), v2);
            vst1q_s32(base.add(12), v3);
            vst1q_s32(base.add(16), v4);
            vst1q_s32(base.add(20), v5);
            vst1q_s32(base.add(24), v6);
            vst1q_s32(base.add(28), v7);
        }

        // Pass 3: fused layers len = 2, 1 + reduce32 (32 contiguous blocks of 8 coeffs).
        let c_round = vdupq_n_s32(1 << 22);
        for b in 0..32 {
            let base = ptr.add(b * 8);
            let v0 = vld1q_s32(base);
            let v1 = vld1q_s32(base.add(4));

            // len = 2: a = [c0, c1, c4, c5], b = [c2, c3, c6, c7]
            let mut a = vreinterpretq_s32_s64(vtrn1q_s64(
                vreinterpretq_s64_s32(v0),
                vreinterpretq_s64_s32(v1),
            ));
            let mut bv = vreinterpretq_s32_s64(vtrn2q_s64(
                vreinterpretq_s64_s32(v0),
                vreinterpretq_s64_s32(v1),
            ));
            let z = vld1q_s32(NTT_L2_Z.0[b].as_ptr());
            let zq = vld1q_s32(NTT_L2_ZQ.0[b].as_ptr());
            ct_butterfly(&mut a, &mut bv, z, zq, q_lo, q);

            // TRN1/TRN2 directly converts len=2 output to len=1 input:
            // [c0', c2', c4', c6'] and [c1', c3', c5', c7']
            let mut e = vtrn1q_s32(a, bv);
            let mut o = vtrn2q_s32(a, bv);
            let k1 = 128 + 4 * b;
            let z = vld1q_s32(ZETAS.as_ptr().add(k1));
            let zq = vld1q_s32(ZETAS_QINV.as_ptr().add(k1));
            ct_butterfly(&mut e, &mut o, z, zq, q_lo, q);

            let out0 = reduce32_vec(vzip1q_s32(e, o), q, c_round);
            let out1 = reduce32_vec(vzip2q_s32(e, o), q, c_round);
            vst1q_s32(base, out0);
            vst1q_s32(base.add(4), out1);
        }
    }
}

/// Inverse NTT scaling by `256^-1 * R^2 mod q`. Matches `scalar::inv_ntt_tomont` bit-for-bit.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn inv_ntt_tomont_neon(p: &mut Poly) {
    // SAFETY: NEON is enabled.
    unsafe { inv_ntt_scaled_neon(p, F_MONT, F_MONT_QINV) };
}

/// Inverse NTT scaling by `256^-1 * R mod q`. Matches `scalar::inv_ntt_std` bit-for-bit.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn inv_ntt_std_neon(p: &mut Poly) {
    // SAFETY: NEON is enabled.
    unsafe { inv_ntt_scaled_neon(p, F_STD, F_STD_QINV) };
}

#[target_feature(enable = "neon")]
unsafe fn inv_ntt_scaled_neon(p: &mut Poly, f: i32, f_qinv: i32) {
    // SAFETY: NEON is enabled; all pointer offsets are strictly < 256 within `p.0`.
    unsafe {
        let q = vdupq_n_s32(Q);
        let q_lo = vget_low_s32(q);
        let ptr = p.0.as_mut_ptr();

        // Pass 1: fused layers len = 1, 2 (32 contiguous blocks of 8 coeffs).
        for b in 0..32 {
            let base = ptr.add(b * 8);
            let v0 = vld1q_s32(base);
            let v1 = vld1q_s32(base.add(4));

            // len = 1: e = [c0, c2, c4, c6], o = [c1, c3, c5, c7]
            let mut e = vuzp1q_s32(v0, v1);
            let mut o = vuzp2q_s32(v0, v1);
            let z = vld1q_s32(INTT_L1_Z.0[b].as_ptr());
            let zq = vld1q_s32(INTT_L1_ZQ.0[b].as_ptr());
            gs_butterfly(&mut e, &mut o, z, zq, q_lo, q);

            // TRN1/TRN2 directly converts len=1 output to len=2 input:
            // [c0', c1', c4', c5'] and [c2', c3', c6', c7']
            let mut a = vtrn1q_s32(e, o);
            let mut bv = vtrn2q_s32(e, o);
            let z = vld1q_s32(INTT_L2_Z.0[b].as_ptr());
            let zq = vld1q_s32(INTT_L2_ZQ.0[b].as_ptr());
            gs_butterfly(&mut a, &mut bv, z, zq, q_lo, q);

            let out0 = vreinterpretq_s32_s64(vtrn1q_s64(
                vreinterpretq_s64_s32(a),
                vreinterpretq_s64_s32(bv),
            ));
            let out1 = vreinterpretq_s32_s64(vtrn2q_s64(
                vreinterpretq_s64_s32(a),
                vreinterpretq_s64_s32(bv),
            ));
            vst1q_s32(base, out0);
            vst1q_s32(base.add(4), out1);
        }

        // Pass 2: fused layers len = 4, 8, 16 (8 contiguous blocks of 32 coeffs).
        for b in 0..8 {
            let base = ptr.add(b * 32);
            let mut v0 = vld1q_s32(base);
            let mut v1 = vld1q_s32(base.add(4));
            let mut v2 = vld1q_s32(base.add(8));
            let mut v3 = vld1q_s32(base.add(12));
            let mut v4 = vld1q_s32(base.add(16));
            let mut v5 = vld1q_s32(base.add(20));
            let mut v6 = vld1q_s32(base.add(24));
            let mut v7 = vld1q_s32(base.add(28));

            // len = 4
            let k4 = 63 - 4 * b;
            gs_butterfly(
                &mut v0,
                &mut v1,
                vdupq_n_s32(ZETAS[k4]),
                vdupq_n_s32(ZETAS_QINV[k4]),
                q_lo,
                q,
            );
            gs_butterfly(
                &mut v2,
                &mut v3,
                vdupq_n_s32(ZETAS[k4 - 1]),
                vdupq_n_s32(ZETAS_QINV[k4 - 1]),
                q_lo,
                q,
            );
            gs_butterfly(
                &mut v4,
                &mut v5,
                vdupq_n_s32(ZETAS[k4 - 2]),
                vdupq_n_s32(ZETAS_QINV[k4 - 2]),
                q_lo,
                q,
            );
            gs_butterfly(
                &mut v6,
                &mut v7,
                vdupq_n_s32(ZETAS[k4 - 3]),
                vdupq_n_s32(ZETAS_QINV[k4 - 3]),
                q_lo,
                q,
            );

            // len = 8
            let k8 = 31 - 2 * b;
            let z = vdupq_n_s32(ZETAS[k8]);
            let zq = vdupq_n_s32(ZETAS_QINV[k8]);
            gs_butterfly(&mut v0, &mut v2, z, zq, q_lo, q);
            gs_butterfly(&mut v1, &mut v3, z, zq, q_lo, q);
            let z = vdupq_n_s32(ZETAS[k8 - 1]);
            let zq = vdupq_n_s32(ZETAS_QINV[k8 - 1]);
            gs_butterfly(&mut v4, &mut v6, z, zq, q_lo, q);
            gs_butterfly(&mut v5, &mut v7, z, zq, q_lo, q);

            // len = 16
            let k16 = 15 - b;
            let z = vdupq_n_s32(ZETAS[k16]);
            let zq = vdupq_n_s32(ZETAS_QINV[k16]);
            gs_butterfly(&mut v0, &mut v4, z, zq, q_lo, q);
            gs_butterfly(&mut v1, &mut v5, z, zq, q_lo, q);
            gs_butterfly(&mut v2, &mut v6, z, zq, q_lo, q);
            gs_butterfly(&mut v3, &mut v7, z, zq, q_lo, q);

            vst1q_s32(base, v0);
            vst1q_s32(base.add(4), v1);
            vst1q_s32(base.add(8), v2);
            vst1q_s32(base.add(12), v3);
            vst1q_s32(base.add(16), v4);
            vst1q_s32(base.add(20), v5);
            vst1q_s32(base.add(24), v6);
            vst1q_s32(base.add(28), v7);
        }

        // Pass 3: fused layers len = 32, 64, 128 + final Montgomery scale.
        let z7 = vdupq_n_s32(ZETAS[7]);
        let zq7 = vdupq_n_s32(ZETAS_QINV[7]);
        let z6 = vdupq_n_s32(ZETAS[6]);
        let zq6 = vdupq_n_s32(ZETAS_QINV[6]);
        let z5 = vdupq_n_s32(ZETAS[5]);
        let zq5 = vdupq_n_s32(ZETAS_QINV[5]);
        let z4 = vdupq_n_s32(ZETAS[4]);
        let zq4 = vdupq_n_s32(ZETAS_QINV[4]);
        let z3 = vdupq_n_s32(ZETAS[3]);
        let zq3 = vdupq_n_s32(ZETAS_QINV[3]);
        let z2 = vdupq_n_s32(ZETAS[2]);
        let zq2 = vdupq_n_s32(ZETAS_QINV[2]);
        let z1 = vdupq_n_s32(ZETAS[1]);
        let zq1 = vdupq_n_s32(ZETAS_QINV[1]);
        let fv = vdupq_n_s32(f);
        let fqv = vdupq_n_s32(f_qinv);

        for j in (0..32).step_by(4) {
            let mut v0 = vld1q_s32(ptr.add(j));
            let mut v1 = vld1q_s32(ptr.add(j + 32));
            let mut v2 = vld1q_s32(ptr.add(j + 64));
            let mut v3 = vld1q_s32(ptr.add(j + 96));
            let mut v4 = vld1q_s32(ptr.add(j + 128));
            let mut v5 = vld1q_s32(ptr.add(j + 160));
            let mut v6 = vld1q_s32(ptr.add(j + 192));
            let mut v7 = vld1q_s32(ptr.add(j + 224));

            // len = 32
            gs_butterfly(&mut v0, &mut v1, z7, zq7, q_lo, q);
            gs_butterfly(&mut v2, &mut v3, z6, zq6, q_lo, q);
            gs_butterfly(&mut v4, &mut v5, z5, zq5, q_lo, q);
            gs_butterfly(&mut v6, &mut v7, z4, zq4, q_lo, q);

            // len = 64
            gs_butterfly(&mut v0, &mut v2, z3, zq3, q_lo, q);
            gs_butterfly(&mut v1, &mut v3, z3, zq3, q_lo, q);
            gs_butterfly(&mut v4, &mut v6, z2, zq2, q_lo, q);
            gs_butterfly(&mut v5, &mut v7, z2, zq2, q_lo, q);

            // len = 128
            gs_butterfly(&mut v0, &mut v4, z1, zq1, q_lo, q);
            gs_butterfly(&mut v1, &mut v5, z1, zq1, q_lo, q);
            gs_butterfly(&mut v2, &mut v6, z1, zq1, q_lo, q);
            gs_butterfly(&mut v3, &mut v7, z1, zq1, q_lo, q);

            vst1q_s32(ptr.add(j), fqmul_vec(v0, fv, fqv, q_lo, q));
            vst1q_s32(ptr.add(j + 32), fqmul_vec(v1, fv, fqv, q_lo, q));
            vst1q_s32(ptr.add(j + 64), fqmul_vec(v2, fv, fqv, q_lo, q));
            vst1q_s32(ptr.add(j + 96), fqmul_vec(v3, fv, fqv, q_lo, q));
            vst1q_s32(ptr.add(j + 128), fqmul_vec(v4, fv, fqv, q_lo, q));
            vst1q_s32(ptr.add(j + 160), fqmul_vec(v5, fv, fqv, q_lo, q));
            vst1q_s32(ptr.add(j + 192), fqmul_vec(v6, fv, fqv, q_lo, q));
            vst1q_s32(ptr.add(j + 224), fqmul_vec(v7, fv, fqv, q_lo, q));
        }
    }
}

#[target_feature(enable = "neon")]
pub(crate) unsafe fn pointwise_mul_neon(a: &Poly, b: &Poly, out: &mut Poly) {
    // SAFETY: NEON is enabled; i ranges over 0..256 in steps of 4, staying within each 256-elem Poly.
    unsafe {
        let q = vdup_n_s32(Q);
        let qinv = vdup_n_s32(QINV);
        for i in (0..256).step_by(4) {
            let va = vld1q_s32(a.0.as_ptr().add(i));
            let vb = vld1q_s32(b.0.as_ptr().add(i));
            let p_lo = vmull_s32(vget_low_s32(va), vget_low_s32(vb));
            let p_hi = vmull_high_s32(va, vb);
            let r_lo = mont_reduce_i64(p_lo, q, qinv);
            let r_hi = mont_reduce_i64(p_hi, q, qinv);
            vst1q_s32(out.0.as_mut_ptr().add(i), vcombine_s32(r_lo, r_hi));
        }
    }
}

#[target_feature(enable = "neon")]
pub(crate) unsafe fn pointwise_mul_acc_neon(row: &[Poly], vec: &[Poly], out: &mut Poly) {
    assert_eq!(row.len(), vec.len());
    assert!(row.len() <= 8);
    // SAFETY: NEON is enabled; row.len() == vec.len() and i + 4 <= 256.
    unsafe {
        let q = vdup_n_s32(Q);
        let qinv = vdup_n_s32(QINV);
        let n = row.len().min(vec.len());
        for i in (0..256).step_by(4) {
            let mut acc_lo = vdupq_n_s64(0);
            let mut acc_hi = vdupq_n_s64(0);
            for j in 0..n {
                let a = vld1q_s32(row[j].0.as_ptr().add(i));
                let b = vld1q_s32(vec[j].0.as_ptr().add(i));
                acc_lo = vmlal_s32(acc_lo, vget_low_s32(a), vget_low_s32(b));
                acc_hi = vmlal_high_s32(acc_hi, a, b);
            }
            let r_lo = mont_reduce_i64(acc_lo, q, qinv);
            let r_hi = mont_reduce_i64(acc_hi, q, qinv);
            vst1q_s32(out.0.as_mut_ptr().add(i), vcombine_s32(r_lo, r_hi));
        }
    }
}

#[target_feature(enable = "neon")]
pub(crate) unsafe fn pointwise_mul_acc_sub_neon(
    row: &[Poly],
    vec: &[Poly],
    c: &Poly,
    t1_2d: &Poly,
    out: &mut Poly,
) {
    assert_eq!(row.len(), vec.len());
    assert!(row.len() <= 7);
    // SAFETY: NEON is enabled; row.len() == vec.len() and i + 4 <= 256.
    unsafe {
        let q = vdup_n_s32(Q);
        let qinv = vdup_n_s32(QINV);
        let n = row.len().min(vec.len());
        let zero64 = vdupq_n_s64(0);
        for i in (0..256).step_by(4) {
            let vc = vld1q_s32(c.0.as_ptr().add(i));
            let vt = vld1q_s32(t1_2d.0.as_ptr().add(i));
            let mut acc_lo = vmlsl_s32(zero64, vget_low_s32(vc), vget_low_s32(vt));
            let mut acc_hi = vmlsl_high_s32(zero64, vc, vt);
            for j in 0..n {
                let a = vld1q_s32(row[j].0.as_ptr().add(i));
                let b = vld1q_s32(vec[j].0.as_ptr().add(i));
                acc_lo = vmlal_s32(acc_lo, vget_low_s32(a), vget_low_s32(b));
                acc_hi = vmlal_high_s32(acc_hi, a, b);
            }
            let r_lo = mont_reduce_i64(acc_lo, q, qinv);
            let r_hi = mont_reduce_i64(acc_hi, q, qinv);
            vst1q_s32(out.0.as_mut_ptr().add(i), vcombine_s32(r_lo, r_hi));
        }
    }
}

#[target_feature(enable = "neon")]
pub(crate) unsafe fn poly_add_neon(a: &Poly, b: &Poly, out: &mut Poly) {
    // SAFETY: NEON is enabled; i ranges over 0..256 in steps of 4.
    unsafe {
        for i in (0..256).step_by(4) {
            let va = vld1q_s32(a.0.as_ptr().add(i));
            let vb = vld1q_s32(b.0.as_ptr().add(i));
            vst1q_s32(out.0.as_mut_ptr().add(i), vaddq_s32(va, vb));
        }
    }
}

#[target_feature(enable = "neon")]
pub(crate) unsafe fn poly_sub_neon(a: &Poly, b: &Poly, out: &mut Poly) {
    // SAFETY: NEON is enabled; i ranges over 0..256 in steps of 4.
    unsafe {
        for i in (0..256).step_by(4) {
            let va = vld1q_s32(a.0.as_ptr().add(i));
            let vb = vld1q_s32(b.0.as_ptr().add(i));
            vst1q_s32(out.0.as_mut_ptr().add(i), vsubq_s32(va, vb));
        }
    }
}

#[target_feature(enable = "neon")]
pub(crate) unsafe fn reduce32_poly_neon(p: &mut Poly) {
    // SAFETY: NEON is enabled; i ranges over 0..256 in steps of 4.
    unsafe {
        let q = vdupq_n_s32(Q);
        let c_round = vdupq_n_s32(1 << 22);
        let ptr = p.0.as_mut_ptr();
        for i in (0..256).step_by(4) {
            let a = vld1q_s32(ptr.add(i));
            vst1q_s32(ptr.add(i), reduce32_vec(a, q, c_round));
        }
    }
}

#[target_feature(enable = "neon")]
pub(crate) unsafe fn caddq_poly_neon(p: &mut Poly) {
    // SAFETY: NEON is enabled; i ranges over 0..256 in steps of 4.
    unsafe {
        let q = vdupq_n_s32(Q);
        let ptr = p.0.as_mut_ptr();
        for i in (0..256).step_by(4) {
            let a = vld1q_s32(ptr.add(i));
            let m = vreinterpretq_s32_u32(vcltzq_s32(a));
            vst1q_s32(ptr.add(i), vaddq_s32(a, vandq_s32(m, q)));
        }
    }
}

#[target_feature(enable = "neon")]
pub(crate) unsafe fn power2round_neon(a: &Poly, a1: &mut Poly, a0: &mut Poly) {
    // SAFETY: NEON is enabled; i ranges over 0..256 in steps of 4.
    unsafe {
        let off = vdupq_n_s32((1 << 12) - 1);
        for i in (0..256).step_by(4) {
            let r = vld1q_s32(a.0.as_ptr().add(i));
            let r1 = vshrq_n_s32::<13>(vaddq_s32(r, off));
            let r0 = vsubq_s32(r, vshlq_n_s32::<13>(r1));
            vst1q_s32(a1.0.as_mut_ptr().add(i), r1);
            vst1q_s32(a0.0.as_mut_ptr().add(i), r0);
        }
    }
}

#[target_feature(enable = "neon")]
pub(crate) unsafe fn decompose_32_neon(a: &Poly, a1: &mut Poly, a0: &mut Poly) {
    // SAFETY: NEON is enabled; i ranges over 0..256 in steps of 4.
    unsafe {
        for i in (0..256).step_by(4) {
            let va = vld1q_s32(a.0.as_ptr().add(i));
            let (r1, r0) = decompose_32_vec(va);
            vst1q_s32(a1.0.as_mut_ptr().add(i), r1);
            vst1q_s32(a0.0.as_mut_ptr().add(i), r0);
        }
    }
}

#[target_feature(enable = "neon")]
pub(crate) unsafe fn decompose_88_neon(a: &Poly, a1: &mut Poly, a0: &mut Poly) {
    // SAFETY: NEON is enabled; i ranges over 0..256 in steps of 4.
    unsafe {
        for i in (0..256).step_by(4) {
            let va = vld1q_s32(a.0.as_ptr().add(i));
            let (r1, r0) = decompose_88_vec(va);
            vst1q_s32(a1.0.as_mut_ptr().add(i), r1);
            vst1q_s32(a0.0.as_mut_ptr().add(i), r0);
        }
    }
}

#[target_feature(enable = "neon")]
pub(crate) unsafe fn make_hint_32_neon(
    a0: &Poly,
    a1: &Poly,
    out_indices: &mut [u8],
    written: usize,
) -> usize {
    // SAFETY: NEON is enabled.
    unsafe { make_hint_neon(a0, a1, GAMMA2_32, out_indices, written) }
}

#[target_feature(enable = "neon")]
pub(crate) unsafe fn make_hint_88_neon(
    a0: &Poly,
    a1: &Poly,
    out_indices: &mut [u8],
    written: usize,
) -> usize {
    // SAFETY: NEON is enabled.
    unsafe { make_hint_neon(a0, a1, GAMMA2_88, out_indices, written) }
}

#[target_feature(enable = "neon")]
unsafe fn make_hint_neon(
    a0: &Poly,
    a1: &Poly,
    gamma2: i32,
    out_indices: &mut [u8],
    mut written: usize,
) -> usize {
    // SAFETY: NEON is enabled; i ranges over 0..256 in steps of 4 and writes are bounds-checked.
    unsafe {
        let g2 = vdupq_n_s32(gamma2);
        let neg_g2 = vdupq_n_s32(-gamma2);
        let zero = vdupq_n_s32(0);
        let weights = vld1q_u32([1u32, 2, 4, 8].as_ptr());
        let cap = out_indices.len();
        let mut count = 0usize;

        for i in (0..256).step_by(4) {
            let x0 = vld1q_s32(a0.0.as_ptr().add(i));
            let x1 = vld1q_s32(a1.0.as_ptr().add(i));
            let gt = vcgtq_s32(x0, g2);
            let lt = vcltq_s32(x0, neg_g2);
            let eq_neg = vceqq_s32(x0, neg_g2);
            let nz = vmvnq_u32(vceqq_s32(x1, zero));
            let m = vorrq_u32(vorrq_u32(gt, lt), vandq_u32(eq_neg, nz));
            let mut bits = vaddvq_u32(vandq_u32(m, weights));
            while bits != 0 {
                let lane = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                if written < cap {
                    out_indices[written] = (i + lane) as u8;
                    written += 1;
                }
                count += 1;
            }
        }
        count
    }
}

/// Apply sparse hint indices to `a` (in `[0, Q)`) and write `w1` for `gamma2 = (q - 1) / 32`.
///
/// Precondition: `hint_indices` must be strictly increasing (`hint_indices.windows(2).all(|w| w[0] < w[1])`).
#[target_feature(enable = "neon")]
pub(crate) unsafe fn use_hint_32_neon(a: &Poly, hint_indices: &[u8], out: &mut Poly) {
    debug_assert!(hint_indices.windows(2).all(|w| w[0] < w[1]));
    // SAFETY: NEON is enabled; hmask is 256 elements and i ranges over 0..256 in steps of 4.
    unsafe {
        let mut hmask = [0u32; 256];
        for &idx in hint_indices {
            hmask[idx as usize] = u32::MAX;
        }
        let one = vdupq_n_s32(1);
        let zero = vdupq_n_s32(0);
        let m15 = vdupq_n_s32(15);

        for i in (0..256).step_by(4) {
            let va = vld1q_s32(a.0.as_ptr().add(i));
            let (a1, a0) = decompose_32_vec(va);
            let hm = vld1q_u32(hmask.as_ptr().add(i));
            let pos = vcgtq_s32(a0, zero);
            let inc = vandq_s32(vaddq_s32(a1, one), m15);
            let dec = vandq_s32(vsubq_s32(a1, one), m15);
            let adj = vbslq_s32(pos, inc, dec);
            let res = vbslq_s32(hm, adj, a1);
            vst1q_s32(out.0.as_mut_ptr().add(i), res);
        }
    }
}

/// Apply sparse hint indices to `a` (in `[0, Q)`) and write `w1` for `gamma2 = (q - 1) / 88`.
///
/// Precondition: `hint_indices` must be strictly increasing (`hint_indices.windows(2).all(|w| w[0] < w[1])`).
#[target_feature(enable = "neon")]
pub(crate) unsafe fn use_hint_88_neon(a: &Poly, hint_indices: &[u8], out: &mut Poly) {
    debug_assert!(hint_indices.windows(2).all(|w| w[0] < w[1]));
    // SAFETY: NEON is enabled; hmask is 256 elements and i ranges over 0..256 in steps of 4.
    unsafe {
        let mut hmask = [0u32; 256];
        for &idx in hint_indices {
            hmask[idx as usize] = u32::MAX;
        }
        let one = vdupq_n_s32(1);
        let zero = vdupq_n_s32(0);
        let c43 = vdupq_n_s32(43);

        for i in (0..256).step_by(4) {
            let va = vld1q_s32(a.0.as_ptr().add(i));
            let (a1, a0) = decompose_88_vec(va);
            let hm = vld1q_u32(hmask.as_ptr().add(i));
            let pos = vcgtq_s32(a0, zero);
            let inc = vbslq_s32(vceqq_s32(a1, c43), zero, vaddq_s32(a1, one));
            let dec = vbslq_s32(vceqq_s32(a1, zero), c43, vsubq_s32(a1, one));
            let adj = vbslq_s32(pos, inc, dec);
            let res = vbslq_s32(hm, adj, a1);
            vst1q_s32(out.0.as_mut_ptr().add(i), res);
        }
    }
}

/// Branchless constant-time norm check: returns `true` iff any `|p[i]| >= bound` (including `i32::MIN`).
///
/// Panics if `bound < 1 || bound >= (1 << 30)`.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn chknorm_neon(p: &Poly, bound: i32) -> bool {
    assert!(bound >= 1 && bound < (1 << 30));
    // SAFETY: NEON is enabled; i ranges over 0..256 in steps of 4.
    unsafe {
        let bm1 = vdupq_n_s32(bound - 1);
        let thresh = vdupq_n_u32((2 * bound - 1) as u32);
        let mut bad = vdupq_n_u32(0);
        for i in (0..256).step_by(4) {
            let v = vld1q_s32(p.0.as_ptr().add(i));
            bad = vorrq_u32(
                bad,
                vcgeq_u32(vreinterpretq_u32_s32(vaddq_s32(v, bm1)), thresh),
            );
        }
        vmaxvq_u32(bad) != 0
    }
}

/// Vectorized `unpack_z18` (576 bytes -> 256 centered coeffs for `gamma1 = 2^17`).
///
/// # Safety
/// - `bytes.len()` must be `576` (panics otherwise).
#[target_feature(enable = "neon")]
pub(crate) unsafe fn unpack_z18_neon(bytes: &[u8], out: &mut Poly) {
    assert_eq!(bytes.len(), 576);
    #[cfg(target_endian = "little")]
    // SAFETY: NEON is enabled, target is little-endian, and for i in 0..63 the highest byte read
    // is at 62 * 9 + 16 = 574 <= 576.
    unsafe {
        let g1 = vdupq_n_s32(1 << 17);
        let mask = vdupq_n_u32(0x3_FFFF);
        let tbl = vld1q_u8(IDX_Z18.0.as_ptr());
        let neg_shifts = vld1q_s32([0i32, -2, -4, -6].as_ptr());
        let bp = bytes.as_ptr();
        let op = out.0.as_mut_ptr();
        for i in 0..63 {
            let raw = vld1q_u8(bp.add(i * 9));
            let gathered = vqtbl1q_u8(raw, tbl);
            let shifted = vshlq_u32(vreinterpretq_u32_u8(gathered), neg_shifts);
            let val = vreinterpretq_s32_u32(vandq_u32(shifted, mask));
            vst1q_s32(op.add(i * 4), vsubq_s32(g1, val));
        }
        // Tail: coeffs 252..256 from bytes 567..576.
        let b = 567;
        let r0 = bytes[b] as i32;
        let r1 = bytes[b + 1] as i32;
        let r2 = bytes[b + 2] as i32;
        let r3 = bytes[b + 3] as i32;
        let r4 = bytes[b + 4] as i32;
        let r5 = bytes[b + 5] as i32;
        let r6 = bytes[b + 6] as i32;
        let r7 = bytes[b + 7] as i32;
        let r8 = bytes[b + 8] as i32;
        out.0[252] = (1 << 17) - ((r0 | (r1 << 8) | (r2 << 16)) & 0x3_FFFF);
        out.0[253] = (1 << 17) - (((r2 >> 2) | (r3 << 6) | (r4 << 14)) & 0x3_FFFF);
        out.0[254] = (1 << 17) - (((r4 >> 4) | (r5 << 4) | (r6 << 12)) & 0x3_FFFF);
        out.0[255] = (1 << 17) - (((r6 >> 6) | (r7 << 2) | (r8 << 10)) & 0x3_FFFF);
    }
    #[cfg(not(target_endian = "little"))]
    crate::packing::unpack_z18_scalar(bytes, out);
}

/// Vectorized `unpack_z20` (640 bytes -> 256 centered coeffs for `gamma1 = 2^19`).
///
/// # Safety
/// - `bytes.len()` must be `640` (panics otherwise).
#[target_feature(enable = "neon")]
pub(crate) unsafe fn unpack_z20_neon(bytes: &[u8], out: &mut Poly) {
    assert_eq!(bytes.len(), 640);
    #[cfg(target_endian = "little")]
    // SAFETY: NEON is enabled, target is little-endian, and for i in 0..63 the highest byte read
    // is at 62 * 10 + 16 = 636 <= 640.
    unsafe {
        let g1 = vdupq_n_s32(1 << 19);
        let mask = vdupq_n_u32(0xF_FFFF);
        let tbl = vld1q_u8(IDX_Z20.0.as_ptr());
        let neg_shifts = vld1q_s32([0i32, -4, 0, -4].as_ptr());
        let bp = bytes.as_ptr();
        let op = out.0.as_mut_ptr();
        for i in 0..63 {
            let raw = vld1q_u8(bp.add(i * 10));
            let gathered = vqtbl1q_u8(raw, tbl);
            let shifted = vshlq_u32(vreinterpretq_u32_u8(gathered), neg_shifts);
            let val = vreinterpretq_s32_u32(vandq_u32(shifted, mask));
            vst1q_s32(op.add(i * 4), vsubq_s32(g1, val));
        }
        // Tail: coeffs 252..256 from bytes 630..640.
        let b = 630;
        let r0 = bytes[b] as i32;
        let r1 = bytes[b + 1] as i32;
        let r2 = bytes[b + 2] as i32;
        let r3 = bytes[b + 3] as i32;
        let r4 = bytes[b + 4] as i32;
        let r5 = bytes[b + 5] as i32;
        let r6 = bytes[b + 6] as i32;
        let r7 = bytes[b + 7] as i32;
        let r8 = bytes[b + 8] as i32;
        let r9 = bytes[b + 9] as i32;
        out.0[252] = (1 << 19) - ((r0 | (r1 << 8) | (r2 << 16)) & 0xF_FFFF);
        out.0[253] = (1 << 19) - (((r2 >> 4) | (r3 << 4) | (r4 << 12)) & 0xF_FFFF);
        out.0[254] = (1 << 19) - ((r5 | (r6 << 8) | (r7 << 16)) & 0xF_FFFF);
        out.0[255] = (1 << 19) - (((r7 >> 4) | (r8 << 4) | (r9 << 12)) & 0xF_FFFF);
    }
    #[cfg(not(target_endian = "little"))]
    crate::packing::unpack_z20_scalar(bytes, out);
}

/// Vectorized `pack_w1_4` (4 bits/coeff -> 128 bytes).
///
/// # Safety
/// - `out.len()` must be `128` (panics otherwise).
#[target_feature(enable = "neon")]
pub(crate) unsafe fn pack_w1_4_neon(p: &Poly, out: &mut [u8]) {
    assert_eq!(out.len(), 128);
    // SAFETY: NEON is enabled; i ranges over 0..8, reading 256 i32s and writing 128 u8s.
    unsafe {
        let ip = p.0.as_ptr();
        let op = out.as_mut_ptr();
        for i in 0..8 {
            let base = ip.add(i * 32);
            let v0 = vreinterpretq_u32_s32(vld1q_s32(base));
            let v1 = vreinterpretq_u32_s32(vld1q_s32(base.add(4)));
            let v2 = vreinterpretq_u32_s32(vld1q_s32(base.add(8)));
            let v3 = vreinterpretq_u32_s32(vld1q_s32(base.add(12)));
            let v4 = vreinterpretq_u32_s32(vld1q_s32(base.add(16)));
            let v5 = vreinterpretq_u32_s32(vld1q_s32(base.add(20)));
            let v6 = vreinterpretq_u32_s32(vld1q_s32(base.add(24)));
            let v7 = vreinterpretq_u32_s32(vld1q_s32(base.add(28)));

            let h0 = vmovn_high_u32(vmovn_u32(v0), v1);
            let h1 = vmovn_high_u32(vmovn_u32(v2), v3);
            let h2 = vmovn_high_u32(vmovn_u32(v4), v5);
            let h3 = vmovn_high_u32(vmovn_u32(v6), v7);

            let b0 = vmovn_high_u16(vmovn_u16(h0), h1);
            let b1 = vmovn_high_u16(vmovn_u16(h2), h3);

            let even = vuzp1q_u8(b0, b1);
            let odd = vuzp2q_u8(b0, b1);
            vst1q_u8(op.add(i * 16), vorrq_u8(even, vshlq_n_u8::<4>(odd)));
        }
    }
}

/// Vectorized `unpack_t1_shiftl13` (320 bytes -> 256 coeffs shifted left by 13).
///
/// # Safety
/// - `bytes.len()` must be `320` (panics otherwise).
#[target_feature(enable = "neon")]
pub(crate) unsafe fn unpack_t1_shiftl13_neon(bytes: &[u8], out: &mut Poly) {
    assert_eq!(bytes.len(), 320);
    #[cfg(target_endian = "little")]
    // SAFETY: NEON is enabled, target is little-endian, and for i in 0..31 the highest byte read
    // is at 30 * 10 + 16 = 316 <= 320.
    unsafe {
        let mask = vdupq_n_u32(0x3FF);
        let tbl_lo = vld1q_u8(IDX_T1_LO.0.as_ptr());
        let tbl_hi = vld1q_u8(IDX_T1_HI.0.as_ptr());
        let neg_shifts = vld1q_s32([0i32, -2, -4, -6].as_ptr());
        let bp = bytes.as_ptr();
        let op = out.0.as_mut_ptr();
        for i in 0..31 {
            let raw = vld1q_u8(bp.add(i * 10));
            let lo = vshlq_u32(
                vreinterpretq_u32_u8(vqtbl1q_u8(raw, tbl_lo)),
                neg_shifts,
            );
            let hi = vshlq_u32(
                vreinterpretq_u32_u8(vqtbl1q_u8(raw, tbl_hi)),
                neg_shifts,
            );
            vst1q_s32(
                op.add(i * 8),
                vreinterpretq_s32_u32(vshlq_n_u32::<13>(vandq_u32(lo, mask))),
            );
            vst1q_s32(
                op.add(i * 8 + 4),
                vreinterpretq_s32_u32(vshlq_n_u32::<13>(vandq_u32(hi, mask))),
            );
        }
        // Tail: coeffs 248..256 from bytes 310..320.
        for t in 0..2 {
            let b = 310 + 5 * t;
            let b0 = bytes[b] as i32;
            let b1 = bytes[b + 1] as i32;
            let b2 = bytes[b + 2] as i32;
            let b3 = bytes[b + 3] as i32;
            let b4 = bytes[b + 4] as i32;
            let base = 248 + 4 * t;
            out.0[base] = ((b0 | (b1 << 8)) & 0x3FF) << 13;
            out.0[base + 1] = (((b1 >> 2) | (b2 << 6)) & 0x3FF) << 13;
            out.0[base + 2] = (((b2 >> 4) | (b3 << 4)) & 0x3FF) << 13;
            out.0[base + 3] = (((b3 >> 6) | (b4 << 2)) & 0x3FF) << 13;
        }
    }
    #[cfg(not(target_endian = "little"))]
    crate::packing::unpack_t1_shiftl13_scalar(bytes, out);
}
