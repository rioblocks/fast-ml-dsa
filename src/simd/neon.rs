//! aarch64 NEON 4-lane SIMD kernels matching `scalar` bit-for-bit.

#![allow(clippy::undocumented_unsafe_blocks)]

use core::arch::aarch64::*;

use crate::poly::{GAMMA2_32, GAMMA2_88, Poly, Q, QINV};

#[inline(always)]
unsafe fn mont_reduce_i64(a: int64x2_t, q: int32x2_t, qinv: int32x2_t) -> int32x2_t {
    unsafe {
        let a_lo = vmovn_s64(a);
        let t = vmul_s32(a_lo, qinv);
        let tq = vmull_s32(t, q);
        let diff = vsubq_s64(a, tq);
        vshrn_n_s64::<32>(diff)
    }
}

#[target_feature(enable = "neon")]
pub(crate) unsafe fn pointwise_mul_acc_neon(row: &[Poly], vec: &[Poly], out: &mut Poly) {
    unsafe {
        let q = vdup_n_s32(Q);
        let qinv = vdup_n_s32(QINV);
        let n = row.len();
        for i in (0..256).step_by(4) {
            let mut acc_lo = vdupq_n_s64(0);
            let mut acc_hi = vdupq_n_s64(0);
            for j in 0..n {
                let a = vld1q_s32(row[j].0.as_ptr().add(i));
                let b = vld1q_s32(vec[j].0.as_ptr().add(i));
                acc_lo = vmlal_s32(acc_lo, vget_low_s32(a), vget_low_s32(b));
                acc_hi = vmlal_s32(acc_hi, vget_high_s32(a), vget_high_s32(b));
            }
            let r_lo = mont_reduce_i64(acc_lo, q, qinv);
            let r_hi = mont_reduce_i64(acc_hi, q, qinv);
            vst1q_s32(out.0.as_mut_ptr().add(i), vcombine_s32(r_lo, r_hi));
        }
    }
}

#[target_feature(enable = "neon")]
pub(crate) unsafe fn poly_add_neon(a: &Poly, b: &Poly, out: &mut Poly) {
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
    unsafe {
        let q = vdupq_n_s32(Q);
        let c_round = vdupq_n_s32(1 << 22);
        let ptr = p.0.as_mut_ptr();
        for i in (0..256).step_by(4) {
            let a = vld1q_s32(ptr.add(i));
            let t = vshrq_n_s32::<23>(vaddq_s32(a, c_round));
            vst1q_s32(ptr.add(i), vmlsq_s32(a, t, q));
        }
    }
}

#[target_feature(enable = "neon")]
pub(crate) unsafe fn caddq_poly_neon(p: &mut Poly) {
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
pub(crate) unsafe fn decompose_32_neon(a: &Poly, a1: &mut Poly, a0: &mut Poly) {
    unsafe {
        let c127 = vdupq_n_s32(127);
        let mul = vdupq_n_s32(1025);
        let rnd = vdupq_n_s32(1 << 21);
        let m15 = vdupq_n_s32(15);
        let two_g2 = vdupq_n_s32(2 * GAMMA2_32);
        let q_half = vdupq_n_s32((Q - 1) / 2);
        let q = vdupq_n_s32(Q);
        for i in (0..256).step_by(4) {
            let va = vld1q_s32(a.0.as_ptr().add(i));
            let t = vshrq_n_s32::<7>(vaddq_s32(va, c127));
            let r1 = vandq_s32(vshrq_n_s32::<22>(vmlaq_s32(rnd, t, mul)), m15);
            let r0_raw = vmlsq_s32(va, r1, two_g2);
            let gt = vreinterpretq_s32_u32(vcgtq_s32(r0_raw, q_half));
            let r0 = vsubq_s32(r0_raw, vandq_s32(gt, q));
            vst1q_s32(a1.0.as_mut_ptr().add(i), r1);
            vst1q_s32(a0.0.as_mut_ptr().add(i), r0);
        }
    }
}

#[target_feature(enable = "neon")]
pub(crate) unsafe fn decompose_88_neon(a: &Poly, a1: &mut Poly, a0: &mut Poly) {
    unsafe {
        let c127 = vdupq_n_s32(127);
        let mul = vdupq_n_s32(11_275);
        let rnd = vdupq_n_s32(1 << 23);
        let c43 = vdupq_n_s32(43);
        let two_g2 = vdupq_n_s32(2 * GAMMA2_88);
        let q_half = vdupq_n_s32((Q - 1) / 2);
        let q = vdupq_n_s32(Q);
        for i in (0..256).step_by(4) {
            let va = vld1q_s32(a.0.as_ptr().add(i));
            let t = vshrq_n_s32::<7>(vaddq_s32(va, c127));
            let r1_raw = vshrq_n_s32::<24>(vmlaq_s32(rnd, t, mul));
            let wrap = vcgtq_s32(r1_raw, c43);
            let r1 = vbicq_s32(r1_raw, vreinterpretq_s32_u32(wrap));
            let r0_raw = vmlsq_s32(va, r1, two_g2);
            let gt = vreinterpretq_s32_u32(vcgtq_s32(r0_raw, q_half));
            let r0 = vsubq_s32(r0_raw, vandq_s32(gt, q));
            vst1q_s32(a1.0.as_mut_ptr().add(i), r1);
            vst1q_s32(a0.0.as_mut_ptr().add(i), r0);
        }
    }
}

#[target_feature(enable = "neon")]
pub(crate) unsafe fn chknorm_neon(p: &Poly, bound: i32) -> bool {
    unsafe {
        let bm1 = vdupq_n_s32(bound - 1);
        let mut bad = vdupq_n_u32(0);
        for i in (0..256).step_by(4) {
            let v = vld1q_s32(p.0.as_ptr().add(i));
            let abs = vabsq_s32(v);
            bad = vorrq_u32(bad, vcgtq_s32(abs, bm1));
        }
        vmaxvq_u32(bad) != 0
    }
}
