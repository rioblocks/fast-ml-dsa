//! x86_64 AVX2 8-lane SIMD kernels matching `scalar` bit-for-bit.

#![allow(clippy::undocumented_unsafe_blocks)]

use core::arch::x86_64::*;

use crate::poly::{
    F_MONT, F_MONT_QINV, F_STD, F_STD_QINV, GAMMA2_32, GAMMA2_88, Poly, Q, QINV, ZETAS, ZETAS_QINV,
};

#[inline(always)]
unsafe fn fqmul_vec(a: __m256i, b: __m256i, b_qinv: __m256i, q: __m256i) -> __m256i {
    unsafe {
        let t = _mm256_mullo_epi32(a, b_qinv);
        let ab_even = _mm256_mul_epi32(a, b);
        let tq_even = _mm256_mul_epi32(t, q);
        let a_odd = _mm256_srli_epi64::<32>(a);
        let b_odd = _mm256_srli_epi64::<32>(b);
        let t_odd = _mm256_srli_epi64::<32>(t);
        let ab_odd = _mm256_mul_epi32(a_odd, b_odd);
        let tq_odd = _mm256_mul_epi32(t_odd, q);
        let r_even = _mm256_srli_epi64::<32>(_mm256_sub_epi64(ab_even, tq_even));
        let r_odd = _mm256_sub_epi64(ab_odd, tq_odd);
        _mm256_blend_epi32::<0xAA>(r_even, r_odd)
    }
}

/// Montgomery reduce 8 x i64 (split into `even` lanes 0,2,4,6 and `odd` lanes 1,3,5,7).
#[inline(always)]
unsafe fn mont_reduce_pair(even: __m256i, odd: __m256i, q: __m256i, qinv: __m256i) -> __m256i {
    unsafe {
        let t_even = _mm256_mul_epi32(even, qinv);
        let t_odd = _mm256_mul_epi32(odd, qinv);
        let r_even = _mm256_srli_epi64::<32>(_mm256_sub_epi64(even, _mm256_mul_epi32(t_even, q)));
        let r_odd = _mm256_sub_epi64(odd, _mm256_mul_epi32(t_odd, q));
        _mm256_blend_epi32::<0xAA>(r_even, r_odd)
    }
}

#[inline(always)]
unsafe fn reduce32_vec(a: __m256i, q: __m256i, c_round: __m256i) -> __m256i {
    unsafe {
        let t = _mm256_srai_epi32::<23>(_mm256_add_epi32(a, c_round));
        _mm256_sub_epi32(a, _mm256_mullo_epi32(t, q))
    }
}

#[inline(always)]
unsafe fn caddq_vec(a: __m256i, q: __m256i) -> __m256i {
    unsafe {
        let mask = _mm256_srai_epi32::<31>(a);
        _mm256_add_epi32(a, _mm256_and_si256(mask, q))
    }
}

/// Forward NTT (FIPS 204 Algorithm 41), exact coefficient order matching scalar `ntt`.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn ntt_avx2(p: &mut Poly) {
    unsafe {
        let q = _mm256_set1_epi32(Q);
        let ptr = p.0.as_mut_ptr();
        let mut v = [_mm256_setzero_si256(); 32];
        for i in 0..32 {
            v[i] = _mm256_load_si256(ptr.add(i * 8).cast());
        }

        // Layers len = 128, 64, 32, 16, 8 (in units of 8-lane vectors: 16, 8, 4, 2, 1).
        let mut k = 0usize;
        for vlen in [16usize, 8, 4, 2, 1] {
            let mut start = 0usize;
            while start < 32 {
                k += 1;
                let z = _mm256_set1_epi32(ZETAS[k]);
                let zq = _mm256_set1_epi32(ZETAS_QINV[k]);
                for j in start..start + vlen {
                    let t = fqmul_vec(v[j + vlen], z, zq, q);
                    v[j + vlen] = _mm256_sub_epi32(v[j], t);
                    v[j] = _mm256_add_epi32(v[j], t);
                }
                start += 2 * vlen;
            }
        }

        // Layer len = 4: pair lo/hi 128-bit lanes across (v[2i], v[2i+1]).
        for i in 0..16 {
            let v0 = v[2 * i];
            let v1 = v[2 * i + 1];
            let a = _mm256_permute2x128_si256::<0x20>(v0, v1);
            let b = _mm256_permute2x128_si256::<0x31>(v0, v1);
            let z0 = ZETAS[k + 1];
            let z1 = ZETAS[k + 2];
            let zq0 = ZETAS_QINV[k + 1];
            let zq1 = ZETAS_QINV[k + 2];
            k += 2;
            let z = _mm256_set_epi32(z1, z1, z1, z1, z0, z0, z0, z0);
            let zq = _mm256_set_epi32(zq1, zq1, zq1, zq1, zq0, zq0, zq0, zq0);
            let t = fqmul_vec(b, z, zq, q);
            let a2 = _mm256_add_epi32(a, t);
            let b2 = _mm256_sub_epi32(a, t);
            v[2 * i] = _mm256_permute2x128_si256::<0x20>(a2, b2);
            v[2 * i + 1] = _mm256_permute2x128_si256::<0x31>(a2, b2);
        }

        // Layer len = 2: pair lo/hi 64-bit halves across (v[2i], v[2i+1]).
        for i in 0..16 {
            let v0 = v[2 * i];
            let v1 = v[2 * i + 1];
            let a = _mm256_unpacklo_epi64(v0, v1);
            let b = _mm256_unpackhi_epi64(v0, v1);
            // Lanes of a/b: [v0[0,1], v1[0,1], v0[4,5], v1[4,5]]
            let z0 = ZETAS[k + 1];
            let z1 = ZETAS[k + 2];
            let z2 = ZETAS[k + 3];
            let z3 = ZETAS[k + 4];
            let zq0 = ZETAS_QINV[k + 1];
            let zq1 = ZETAS_QINV[k + 2];
            let zq2 = ZETAS_QINV[k + 3];
            let zq3 = ZETAS_QINV[k + 4];
            k += 4;
            let z = _mm256_set_epi32(z3, z3, z1, z1, z2, z2, z0, z0);
            let zq = _mm256_set_epi32(zq3, zq3, zq1, zq1, zq2, zq2, zq0, zq0);
            let t = fqmul_vec(b, z, zq, q);
            let a2 = _mm256_add_epi32(a, t);
            let b2 = _mm256_sub_epi32(a, t);
            v[2 * i] = _mm256_unpacklo_epi64(a2, b2);
            v[2 * i + 1] = _mm256_unpackhi_epi64(a2, b2);
        }

        // Layer len = 1: pair even/odd 32-bit lanes across (v[2i], v[2i+1]).
        for i in 0..16 {
            let v0 = v[2 * i];
            let v1 = v[2 * i + 1];
            let a = _mm256_castps_si256(_mm256_shuffle_ps::<0x88>(
                _mm256_castsi256_ps(v0),
                _mm256_castsi256_ps(v1),
            ));
            let b = _mm256_castps_si256(_mm256_shuffle_ps::<0xDD>(
                _mm256_castsi256_ps(v0),
                _mm256_castsi256_ps(v1),
            ));
            // Lanes: [v0[0], v0[2], v1[0], v1[2], v0[4], v0[6], v1[4], v1[6]]
            let z0 = ZETAS[k + 1];
            let z1 = ZETAS[k + 2];
            let z2 = ZETAS[k + 3];
            let z3 = ZETAS[k + 4];
            let z4 = ZETAS[k + 5];
            let z5 = ZETAS[k + 6];
            let z6 = ZETAS[k + 7];
            let z7 = ZETAS[k + 8];
            let zq0 = ZETAS_QINV[k + 1];
            let zq1 = ZETAS_QINV[k + 2];
            let zq2 = ZETAS_QINV[k + 3];
            let zq3 = ZETAS_QINV[k + 4];
            let zq4 = ZETAS_QINV[k + 5];
            let zq5 = ZETAS_QINV[k + 6];
            let zq6 = ZETAS_QINV[k + 7];
            let zq7 = ZETAS_QINV[k + 8];
            k += 8;
            let z = _mm256_set_epi32(z7, z6, z3, z2, z5, z4, z1, z0);
            let zq = _mm256_set_epi32(zq7, zq6, zq3, zq2, zq5, zq4, zq1, zq0);
            let t = fqmul_vec(b, z, zq, q);
            let a2 = _mm256_add_epi32(a, t);
            let b2 = _mm256_sub_epi32(a, t);
            v[2 * i] = _mm256_unpacklo_epi32(a2, b2);
            v[2 * i + 1] = _mm256_unpackhi_epi32(a2, b2);
        }
        debug_assert_eq!(k, 255);

        let c_round = _mm256_set1_epi32(1 << 22);
        for i in 0..32 {
            _mm256_store_si256(ptr.add(i * 8).cast(), reduce32_vec(v[i], q, c_round));
        }
    }
}

#[target_feature(enable = "avx2")]
pub(crate) unsafe fn inv_ntt_tomont_avx2(p: &mut Poly) {
    unsafe { inv_ntt_scaled_avx2(p, F_MONT, F_MONT_QINV) };
}

#[target_feature(enable = "avx2")]
pub(crate) unsafe fn inv_ntt_std_avx2(p: &mut Poly) {
    unsafe { inv_ntt_scaled_avx2(p, F_STD, F_STD_QINV) };
}

#[target_feature(enable = "avx2")]
unsafe fn inv_ntt_scaled_avx2(p: &mut Poly, f: i32, f_qinv: i32) {
    unsafe {
        let q = _mm256_set1_epi32(Q);
        let ptr = p.0.as_mut_ptr();
        let mut v = [_mm256_setzero_si256(); 32];
        for i in 0..32 {
            v[i] = _mm256_load_si256(ptr.add(i * 8).cast());
        }

        // Layer len = 1 (reverse order: k counts down from 255 to 128).
        let mut k = 256usize;
        for i in 0..16 {
            let v0 = v[2 * i];
            let v1 = v[2 * i + 1];
            let a = _mm256_castps_si256(_mm256_shuffle_ps::<0x88>(
                _mm256_castsi256_ps(v0),
                _mm256_castsi256_ps(v1),
            ));
            let b = _mm256_castps_si256(_mm256_shuffle_ps::<0xDD>(
                _mm256_castsi256_ps(v0),
                _mm256_castsi256_ps(v1),
            ));
            // Lanes: [v0[0], v0[2], v1[0], v1[2], v0[4], v0[6], v1[4], v1[6]]
            // Scalar order for len=1: start=0,2,4,6, 8,10,12,14 => k-1, k-2, k-3, k-4, k-5, k-6, k-7, k-8.
            let z0 = ZETAS[k - 1];
            let z1 = ZETAS[k - 2];
            let z2 = ZETAS[k - 3];
            let z3 = ZETAS[k - 4];
            let z4 = ZETAS[k - 5];
            let z5 = ZETAS[k - 6];
            let z6 = ZETAS[k - 7];
            let z7 = ZETAS[k - 8];
            let zq0 = ZETAS_QINV[k - 1];
            let zq1 = ZETAS_QINV[k - 2];
            let zq2 = ZETAS_QINV[k - 3];
            let zq3 = ZETAS_QINV[k - 4];
            let zq4 = ZETAS_QINV[k - 5];
            let zq5 = ZETAS_QINV[k - 6];
            let zq6 = ZETAS_QINV[k - 7];
            let zq7 = ZETAS_QINV[k - 8];
            k -= 8;
            let z = _mm256_set_epi32(z7, z6, z3, z2, z5, z4, z1, z0);
            let zq = _mm256_set_epi32(zq7, zq6, zq3, zq2, zq5, zq4, zq1, zq0);
            let a2 = _mm256_add_epi32(a, b);
            let b2 = fqmul_vec(_mm256_sub_epi32(b, a), z, zq, q);
            v[2 * i] = _mm256_unpacklo_epi32(a2, b2);
            v[2 * i + 1] = _mm256_unpackhi_epi32(a2, b2);
        }

        // Layer len = 2.
        for i in 0..16 {
            let v0 = v[2 * i];
            let v1 = v[2 * i + 1];
            let a = _mm256_unpacklo_epi64(v0, v1);
            let b = _mm256_unpackhi_epi64(v0, v1);
            // Lanes: [v0[0,1], v1[0,1], v0[4,5], v1[4,5]]
            let z0 = ZETAS[k - 1];
            let z1 = ZETAS[k - 2];
            let z2 = ZETAS[k - 3];
            let z3 = ZETAS[k - 4];
            let zq0 = ZETAS_QINV[k - 1];
            let zq1 = ZETAS_QINV[k - 2];
            let zq2 = ZETAS_QINV[k - 3];
            let zq3 = ZETAS_QINV[k - 4];
            k -= 4;
            let z = _mm256_set_epi32(z3, z3, z1, z1, z2, z2, z0, z0);
            let zq = _mm256_set_epi32(zq3, zq3, zq1, zq1, zq2, zq2, zq0, zq0);
            let a2 = _mm256_add_epi32(a, b);
            let b2 = fqmul_vec(_mm256_sub_epi32(b, a), z, zq, q);
            v[2 * i] = _mm256_unpacklo_epi64(a2, b2);
            v[2 * i + 1] = _mm256_unpackhi_epi64(a2, b2);
        }

        // Layer len = 4.
        for i in 0..16 {
            let v0 = v[2 * i];
            let v1 = v[2 * i + 1];
            let a = _mm256_permute2x128_si256::<0x20>(v0, v1);
            let b = _mm256_permute2x128_si256::<0x31>(v0, v1);
            let z0 = ZETAS[k - 1];
            let z1 = ZETAS[k - 2];
            let zq0 = ZETAS_QINV[k - 1];
            let zq1 = ZETAS_QINV[k - 2];
            k -= 2;
            let z = _mm256_set_epi32(z1, z1, z1, z1, z0, z0, z0, z0);
            let zq = _mm256_set_epi32(zq1, zq1, zq1, zq1, zq0, zq0, zq0, zq0);
            let a2 = _mm256_add_epi32(a, b);
            let b2 = fqmul_vec(_mm256_sub_epi32(b, a), z, zq, q);
            v[2 * i] = _mm256_permute2x128_si256::<0x20>(a2, b2);
            v[2 * i + 1] = _mm256_permute2x128_si256::<0x31>(a2, b2);
        }

        // Layers len = 8, 16, 32, 64, 128 (vlen = 1, 2, 4, 8, 16).
        for vlen in [1usize, 2, 4, 8, 16] {
            let mut start = 0usize;
            while start < 32 {
                k -= 1;
                let z = _mm256_set1_epi32(ZETAS[k]);
                let zq = _mm256_set1_epi32(ZETAS_QINV[k]);
                for j in start..start + vlen {
                    let t = v[j];
                    v[j] = _mm256_add_epi32(t, v[j + vlen]);
                    v[j + vlen] = fqmul_vec(_mm256_sub_epi32(v[j + vlen], t), z, zq, q);
                }
                start += 2 * vlen;
            }
        }
        debug_assert_eq!(k, 1);

        let fv = _mm256_set1_epi32(f);
        let fqv = _mm256_set1_epi32(f_qinv);
        for i in 0..32 {
            _mm256_store_si256(ptr.add(i * 8).cast(), fqmul_vec(v[i], fv, fqv, q));
        }
    }
}

#[target_feature(enable = "avx2")]
pub(crate) unsafe fn pointwise_mul_avx2(a: &Poly, b: &Poly, out: &mut Poly) {
    unsafe {
        let q = _mm256_set1_epi32(Q);
        let qinv = _mm256_set1_epi32(QINV);
        let pa = a.0.as_ptr();
        let pb = b.0.as_ptr();
        let po = out.0.as_mut_ptr();
        for i in (0..256).step_by(8) {
            let va = _mm256_load_si256(pa.add(i).cast());
            let vb = _mm256_load_si256(pb.add(i).cast());
            let even = _mm256_mul_epi32(va, vb);
            let odd = _mm256_mul_epi32(
                _mm256_srli_epi64::<32>(va),
                _mm256_srli_epi64::<32>(vb),
            );
            _mm256_store_si256(po.add(i).cast(), mont_reduce_pair(even, odd, q, qinv));
        }
    }
}

#[target_feature(enable = "avx2")]
pub(crate) unsafe fn pointwise_mul_acc_avx2(row: &[Poly], vec: &[Poly], out: &mut Poly) {
    unsafe {
        let q = _mm256_set1_epi32(Q);
        let qinv = _mm256_set1_epi32(QINV);
        let n = row.len();
        let po = out.0.as_mut_ptr();
        for i in (0..256).step_by(8) {
            let mut acc_even = _mm256_setzero_si256();
            let mut acc_odd = _mm256_setzero_si256();
            for j in 0..n {
                let va = _mm256_load_si256(row[j].0.as_ptr().add(i).cast());
                let vb = _mm256_load_si256(vec[j].0.as_ptr().add(i).cast());
                acc_even = _mm256_add_epi64(acc_even, _mm256_mul_epi32(va, vb));
                acc_odd = _mm256_add_epi64(
                    acc_odd,
                    _mm256_mul_epi32(
                        _mm256_srli_epi64::<32>(va),
                        _mm256_srli_epi64::<32>(vb),
                    ),
                );
            }
            _mm256_store_si256(po.add(i).cast(), mont_reduce_pair(acc_even, acc_odd, q, qinv));
        }
    }
}

#[target_feature(enable = "avx2")]
pub(crate) unsafe fn pointwise_mul_acc_sub_avx2(
    row: &[Poly],
    vec: &[Poly],
    c: &Poly,
    t1_2d: &Poly,
    out: &mut Poly,
) {
    unsafe {
        let q = _mm256_set1_epi32(Q);
        let qinv = _mm256_set1_epi32(QINV);
        let n = row.len();
        let pc = c.0.as_ptr();
        let pt = t1_2d.0.as_ptr();
        let po = out.0.as_mut_ptr();
        for i in (0..256).step_by(8) {
            let vc = _mm256_load_si256(pc.add(i).cast());
            let vt = _mm256_load_si256(pt.add(i).cast());
            let mut acc_even = _mm256_sub_epi64(_mm256_setzero_si256(), _mm256_mul_epi32(vc, vt));
            let mut acc_odd = _mm256_sub_epi64(
                _mm256_setzero_si256(),
                _mm256_mul_epi32(
                    _mm256_srli_epi64::<32>(vc),
                    _mm256_srli_epi64::<32>(vt),
                ),
            );
            for j in 0..n {
                let va = _mm256_load_si256(row[j].0.as_ptr().add(i).cast());
                let vb = _mm256_load_si256(vec[j].0.as_ptr().add(i).cast());
                acc_even = _mm256_add_epi64(acc_even, _mm256_mul_epi32(va, vb));
                acc_odd = _mm256_add_epi64(
                    acc_odd,
                    _mm256_mul_epi32(
                        _mm256_srli_epi64::<32>(va),
                        _mm256_srli_epi64::<32>(vb),
                    ),
                );
            }
            _mm256_store_si256(po.add(i).cast(), mont_reduce_pair(acc_even, acc_odd, q, qinv));
        }
    }
}

#[target_feature(enable = "avx2")]
pub(crate) unsafe fn poly_add_avx2(a: &Poly, b: &Poly, out: &mut Poly) {
    unsafe {
        for i in (0..256).step_by(8) {
            let va = _mm256_load_si256(a.0.as_ptr().add(i).cast());
            let vb = _mm256_load_si256(b.0.as_ptr().add(i).cast());
            _mm256_store_si256(out.0.as_mut_ptr().add(i).cast(), _mm256_add_epi32(va, vb));
        }
    }
}

#[target_feature(enable = "avx2")]
pub(crate) unsafe fn poly_sub_avx2(a: &Poly, b: &Poly, out: &mut Poly) {
    unsafe {
        for i in (0..256).step_by(8) {
            let va = _mm256_load_si256(a.0.as_ptr().add(i).cast());
            let vb = _mm256_load_si256(b.0.as_ptr().add(i).cast());
            _mm256_store_si256(out.0.as_mut_ptr().add(i).cast(), _mm256_sub_epi32(va, vb));
        }
    }
}

#[target_feature(enable = "avx2")]
pub(crate) unsafe fn reduce32_poly_avx2(p: &mut Poly) {
    unsafe {
        let q = _mm256_set1_epi32(Q);
        let c_round = _mm256_set1_epi32(1 << 22);
        let ptr = p.0.as_mut_ptr();
        for i in (0..256).step_by(8) {
            let v = _mm256_load_si256(ptr.add(i).cast());
            _mm256_store_si256(ptr.add(i).cast(), reduce32_vec(v, q, c_round));
        }
    }
}

#[target_feature(enable = "avx2")]
pub(crate) unsafe fn caddq_poly_avx2(p: &mut Poly) {
    unsafe {
        let q = _mm256_set1_epi32(Q);
        let ptr = p.0.as_mut_ptr();
        for i in (0..256).step_by(8) {
            let v = _mm256_load_si256(ptr.add(i).cast());
            _mm256_store_si256(ptr.add(i).cast(), caddq_vec(v, q));
        }
    }
}

#[target_feature(enable = "avx2")]
pub(crate) unsafe fn power2round_avx2(a: &Poly, a1: &mut Poly, a0: &mut Poly) {
    unsafe {
        let off = _mm256_set1_epi32((1 << 12) - 1);
        for i in (0..256).step_by(8) {
            let r = _mm256_load_si256(a.0.as_ptr().add(i).cast());
            let r1 = _mm256_srai_epi32::<13>(_mm256_add_epi32(r, off));
            let r0 = _mm256_sub_epi32(r, _mm256_slli_epi32::<13>(r1));
            _mm256_store_si256(a1.0.as_mut_ptr().add(i).cast(), r1);
            _mm256_store_si256(a0.0.as_mut_ptr().add(i).cast(), r0);
        }
    }
}

#[inline(always)]
unsafe fn decompose_32_vec(a: __m256i) -> (__m256i, __m256i) {
    unsafe {
        let c127 = _mm256_set1_epi32(127);
        let mul = _mm256_set1_epi32(1025);
        let rnd = _mm256_set1_epi32(1 << 21);
        let m15 = _mm256_set1_epi32(15);
        let two_g2 = _mm256_set1_epi32(2 * GAMMA2_32);
        let q_half = _mm256_set1_epi32((Q - 1) / 2);
        let q = _mm256_set1_epi32(Q);

        let t = _mm256_srai_epi32::<7>(_mm256_add_epi32(a, c127));
        let a1 = _mm256_and_si256(
            _mm256_srai_epi32::<22>(_mm256_add_epi32(_mm256_mullo_epi32(t, mul), rnd)),
            m15,
        );
        let a0_raw = _mm256_sub_epi32(a, _mm256_mullo_epi32(a1, two_g2));
        let mask = _mm256_srai_epi32::<31>(_mm256_sub_epi32(q_half, a0_raw));
        let a0 = _mm256_sub_epi32(a0_raw, _mm256_and_si256(mask, q));
        (a1, a0)
    }
}

#[inline(always)]
unsafe fn decompose_88_vec(a: __m256i) -> (__m256i, __m256i) {
    unsafe {
        let c127 = _mm256_set1_epi32(127);
        let mul = _mm256_set1_epi32(11_275);
        let rnd = _mm256_set1_epi32(1 << 23);
        let c43 = _mm256_set1_epi32(43);
        let two_g2 = _mm256_set1_epi32(2 * GAMMA2_88);
        let q_half = _mm256_set1_epi32((Q - 1) / 2);
        let q = _mm256_set1_epi32(Q);

        let t = _mm256_srai_epi32::<7>(_mm256_add_epi32(a, c127));
        let mut a1 = _mm256_srai_epi32::<24>(_mm256_add_epi32(_mm256_mullo_epi32(t, mul), rnd));
        let wrap = _mm256_srai_epi32::<31>(_mm256_sub_epi32(c43, a1));
        a1 = _mm256_xor_si256(a1, _mm256_and_si256(wrap, a1));
        let a0_raw = _mm256_sub_epi32(a, _mm256_mullo_epi32(a1, two_g2));
        let mask = _mm256_srai_epi32::<31>(_mm256_sub_epi32(q_half, a0_raw));
        let a0 = _mm256_sub_epi32(a0_raw, _mm256_and_si256(mask, q));
        (a1, a0)
    }
}

#[target_feature(enable = "avx2")]
pub(crate) unsafe fn decompose_32_avx2(a: &Poly, a1: &mut Poly, a0: &mut Poly) {
    unsafe {
        for i in (0..256).step_by(8) {
            let va = _mm256_load_si256(a.0.as_ptr().add(i).cast());
            let (r1, r0) = decompose_32_vec(va);
            _mm256_store_si256(a1.0.as_mut_ptr().add(i).cast(), r1);
            _mm256_store_si256(a0.0.as_mut_ptr().add(i).cast(), r0);
        }
    }
}

#[target_feature(enable = "avx2")]
pub(crate) unsafe fn decompose_88_avx2(a: &Poly, a1: &mut Poly, a0: &mut Poly) {
    unsafe {
        for i in (0..256).step_by(8) {
            let va = _mm256_load_si256(a.0.as_ptr().add(i).cast());
            let (r1, r0) = decompose_88_vec(va);
            _mm256_store_si256(a1.0.as_mut_ptr().add(i).cast(), r1);
            _mm256_store_si256(a0.0.as_mut_ptr().add(i).cast(), r0);
        }
    }
}

#[target_feature(enable = "avx2")]
pub(crate) unsafe fn make_hint_32_avx2(
    a0: &Poly,
    a1: &Poly,
    out_indices: &mut [u8],
    written: usize,
) -> usize {
    unsafe { make_hint_avx2(a0, a1, GAMMA2_32, out_indices, written) }
}

#[target_feature(enable = "avx2")]
pub(crate) unsafe fn make_hint_88_avx2(
    a0: &Poly,
    a1: &Poly,
    out_indices: &mut [u8],
    written: usize,
) -> usize {
    unsafe { make_hint_avx2(a0, a1, GAMMA2_88, out_indices, written) }
}

#[target_feature(enable = "avx2")]
unsafe fn make_hint_avx2(
    a0: &Poly,
    a1: &Poly,
    gamma2: i32,
    out_indices: &mut [u8],
    mut written: usize,
) -> usize {
    unsafe {
        let g2 = _mm256_set1_epi32(gamma2);
        let neg_g2 = _mm256_set1_epi32(-gamma2);
        let zero = _mm256_setzero_si256();
        let cap = out_indices.len();
        let mut count = 0usize;

        for i in (0..256).step_by(8) {
            let x0 = _mm256_load_si256(a0.0.as_ptr().add(i).cast());
            let x1 = _mm256_load_si256(a1.0.as_ptr().add(i).cast());
            let gt = _mm256_cmpgt_epi32(x0, g2);
            let lt = _mm256_cmpgt_epi32(neg_g2, x0);
            let eq_neg = _mm256_cmpeq_epi32(x0, neg_g2);
            let nz = _mm256_cmpgt_epi32(x1, zero);
            let m = _mm256_or_si256(_mm256_or_si256(gt, lt), _mm256_and_si256(eq_neg, nz));
            let mut bits = _mm256_movemask_ps(_mm256_castsi256_ps(m)) as u32;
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

#[target_feature(enable = "avx2")]
pub(crate) unsafe fn use_hint_32_avx2(a: &Poly, hint_indices: &[u8], out: &mut Poly) {
    unsafe {
        let mut hmask = [0i32; 256];
        for &idx in hint_indices {
            hmask[idx as usize] = -1;
        }
        let one = _mm256_set1_epi32(1);
        let zero = _mm256_setzero_si256();
        let m15 = _mm256_set1_epi32(15);

        for i in (0..256).step_by(8) {
            let va = _mm256_load_si256(a.0.as_ptr().add(i).cast());
            let (a1, a0) = decompose_32_vec(va);
            let hm = _mm256_loadu_si256(hmask.as_ptr().add(i).cast());
            let pos = _mm256_cmpgt_epi32(a0, zero);
            let inc = _mm256_and_si256(_mm256_add_epi32(a1, one), m15);
            let dec = _mm256_and_si256(_mm256_sub_epi32(a1, one), m15);
            let adj = _mm256_blendv_epi8(dec, inc, pos);
            let res = _mm256_blendv_epi8(a1, adj, hm);
            _mm256_store_si256(out.0.as_mut_ptr().add(i).cast(), res);
        }
    }
}

#[target_feature(enable = "avx2")]
pub(crate) unsafe fn use_hint_88_avx2(a: &Poly, hint_indices: &[u8], out: &mut Poly) {
    unsafe {
        let mut hmask = [0i32; 256];
        for &idx in hint_indices {
            hmask[idx as usize] = -1;
        }
        let one = _mm256_set1_epi32(1);
        let zero = _mm256_setzero_si256();
        let c43 = _mm256_set1_epi32(43);

        for i in (0..256).step_by(8) {
            let va = _mm256_load_si256(a.0.as_ptr().add(i).cast());
            let (a1, a0) = decompose_88_vec(va);
            let hm = _mm256_loadu_si256(hmask.as_ptr().add(i).cast());
            let pos = _mm256_cmpgt_epi32(a0, zero);
            let inc = _mm256_blendv_epi8(_mm256_add_epi32(a1, one), zero, _mm256_cmpeq_epi32(a1, c43));
            let dec = _mm256_blendv_epi8(_mm256_sub_epi32(a1, one), c43, _mm256_cmpeq_epi32(a1, zero));
            let adj = _mm256_blendv_epi8(dec, inc, pos);
            let res = _mm256_blendv_epi8(a1, adj, hm);
            _mm256_store_si256(out.0.as_mut_ptr().add(i).cast(), res);
        }
    }
}

/// Branchless constant-time norm check: returns `true` iff any `|p[i]| >= bound`.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn chknorm_avx2(p: &Poly, bound: i32) -> bool {
    unsafe {
        let bm1 = _mm256_set1_epi32(bound - 1);
        let mut bad = _mm256_setzero_si256();
        for i in (0..256).step_by(8) {
            let v = _mm256_load_si256(p.0.as_ptr().add(i).cast());
            let abs = _mm256_abs_epi32(v);
            bad = _mm256_or_si256(bad, _mm256_cmpgt_epi32(abs, bm1));
        }
        _mm256_movemask_epi8(bad) != 0
    }
}

/// Fast AVX2 uniform rejection sampling (`rej_uniform`).
/// Uses 8-lane vectorized candidate extraction + scalar filter for guaranteed zero overrun.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn rej_uniform_avx2(out: &mut [i32; 256], mut filled: usize, buf: &[u8]) -> usize {
    unsafe {
        let q = _mm256_set1_epi32(Q);
        let mask23 = _mm256_set1_epi32(0x7F_FFFF);
        let mut pos = 0usize;
        let len = buf.len();
        let mut vals = [0i32; 8];
        while filled < 256 && pos + 24 <= len {
            let p = buf.as_ptr().add(pos);
            let idx = _mm256_set_epi32(21, 18, 15, 12, 9, 6, 3, 0);
            // Safe because pos + 24 <= len: highest byte read is at p+21+3 = p+24 (use 27-byte bound below).
            if pos + 28 > len {
                break;
            }
            let raw = _mm256_i32gather_epi32::<1>(p.cast(), idx);
            let cand = _mm256_and_si256(raw, mask23);
            let good = _mm256_cmpgt_epi32(q, cand);
            let mut m = _mm256_movemask_ps(_mm256_castsi256_ps(good)) as u32;
            _mm256_storeu_si256(vals.as_mut_ptr().cast(), cand);
            pos += 24;
            while m != 0 && filled < 256 {
                let lane = m.trailing_zeros() as usize;
                m &= m - 1;
                out[filled] = vals[lane];
                filled += 1;
            }
        }
        crate::simd::scalar::rej_uniform(out, filled, &buf[pos..])
    }
}

/// Vectorized `pack_w1_4` (4 bits/coeff -> 128 bytes).
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn pack_w1_4_avx2(p: &Poly, out: &mut [u8]) {
    debug_assert_eq!(out.len(), 128);
    unsafe {
        let shift = _mm256_set1_epi32(0x0010_0001);
        let mul16 = _mm256_set1_epi16(0x0101);
        let ptr = p.0.as_ptr();
        for i in 0..8 {
            let v0 = _mm256_load_si256(ptr.add(i * 32).cast());
            let v1 = _mm256_load_si256(ptr.add(i * 32 + 8).cast());
            let v2 = _mm256_load_si256(ptr.add(i * 32 + 16).cast());
            let v3 = _mm256_load_si256(ptr.add(i * 32 + 24).cast());
            // Combine pairs of 32-bit values into 8-bit nibbles via scalar/packus:
            let p01 = _mm256_packus_epi32(v0, v1); // 16 x u16
            let p23 = _mm256_packus_epi32(v2, v3); // 16 x u16
            let bytes = _mm256_packus_epi16(p01, p23); // 32 x u8 (permuted)
            let perm = _mm256_permutevar8x32_epi32(
                bytes,
                _mm256_setr_epi32(0, 4, 2, 6, 1, 5, 3, 7),
            );
            // Actually permute order for packus(v0,v1) then packus(p01,p23):
            // 128-lo: p01[0..8]=v0[0..4],v1[0..4]; p23[0..8]=v2[0..4],v3[0..4]
            // bytes.lo = [v0[0..4], v1[0..4], v2[0..4], v3[0..4]]
            // bytes.hi = [v0[4..8], v1[4..8], v2[4..8], v3[4..8]]
            // So word indices (each 4 bytes): 0=v0lo, 1=v1lo, 2=v2lo, 3=v3lo, 4=v0hi, 5=v1hi, 6=v2hi, 7=v3hi
            // Desired order: 0, 4, 1, 5, 2, 6, 3, 7
            let _ = (shift, mul16, perm);
            let ordered = _mm256_permutevar8x32_epi32(
                bytes,
                _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7),
            );
            let madd = _mm256_maddubs_epi16(ordered, _mm256_set1_epi16(0x1001));
            let packed = _mm256_packus_epi16(madd, _mm256_setzero_si256());
            let fixed = _mm256_permute4x64_epi64::<0xD8>(packed);
            _mm_storeu_si128(
                out.as_mut_ptr().add(i * 16).cast(),
                _mm256_castsi256_si128(fixed),
            );
        }
    }
}

/// Vectorized `unpack_t1_shiftl13` (320 bytes -> 256 coeffs shifted left by 13).
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn unpack_t1_shiftl13_avx2(bytes: &[u8], out: &mut Poly) {
    // 5 bytes -> 4 coeffs; clean unrolled scalar compiles tightly with AVX2 shift/mask.
    crate::packing::unpack_t1_shiftl13_scalar(bytes, out);
}

/// Vectorized `pack_z18` / `unpack_z18` / `pack_z20` / `unpack_z20` / `pack_w1_6`.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn unpack_z18_avx2(bytes: &[u8], out: &mut Poly) {
    debug_assert_eq!(bytes.len(), 576);
    unsafe {
        let g1 = _mm256_set1_epi32(1 << 17);
        let mask = _mm256_set1_epi32(0x3_FFFF);
        let sh = _mm256_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6);
        let bp = bytes.as_ptr();
        let op = out.0.as_mut_ptr();
        // Process 8 coeffs (18 bytes) per iteration for first 31 groups (248 coeffs); scalar tail for last 8.
        for i in 0..31 {
            let p = bp.add(i * 18);
            let idx = _mm256_setr_epi32(0, 2, 4, 6, 9, 11, 13, 15);
            let raw = _mm256_i32gather_epi32::<1>(p.cast(), idx);
            let val = _mm256_and_si256(_mm256_srlv_epi32(raw, sh), mask);
            _mm256_store_si256(op.add(i * 8).cast(), _mm256_sub_epi32(g1, val));
        }
        // Tail: coeffs 248..256 from bytes 558..576
        for t in 0..2 {
            let b = 558 + 9 * t;
            let r0 = bytes[b] as i32;
            let r1 = bytes[b + 1] as i32;
            let r2 = bytes[b + 2] as i32;
            let r3 = bytes[b + 3] as i32;
            let r4 = bytes[b + 4] as i32;
            let r5 = bytes[b + 5] as i32;
            let r6 = bytes[b + 6] as i32;
            let r7 = bytes[b + 7] as i32;
            let r8 = bytes[b + 8] as i32;
            let base = 248 + 4 * t;
            out.0[base] = (1 << 17) - ((r0 | (r1 << 8) | (r2 << 16)) & 0x3_FFFF);
            out.0[base + 1] = (1 << 17) - (((r2 >> 2) | (r3 << 6) | (r4 << 14)) & 0x3_FFFF);
            out.0[base + 2] = (1 << 17) - (((r4 >> 4) | (r5 << 4) | (r6 << 12)) & 0x3_FFFF);
            out.0[base + 3] = (1 << 17) - (((r6 >> 6) | (r7 << 2) | (r8 << 10)) & 0x3_FFFF);
        }
    }
}

#[target_feature(enable = "avx2")]
pub(crate) unsafe fn unpack_z20_avx2(bytes: &[u8], out: &mut Poly) {
    debug_assert_eq!(bytes.len(), 640);
    unsafe {
        let g1 = _mm256_set1_epi32(1 << 19);
        let mask = _mm256_set1_epi32(0xF_FFFF);
        let sh = _mm256_setr_epi32(0, 4, 0, 4, 0, 4, 0, 4);
        let bp = bytes.as_ptr();
        let op = out.0.as_mut_ptr();
        for i in 0..31 {
            let p = bp.add(i * 20);
            let idx = _mm256_setr_epi32(0, 2, 5, 7, 10, 12, 15, 17);
            let raw = _mm256_i32gather_epi32::<1>(p.cast(), idx);
            let val = _mm256_and_si256(_mm256_srlv_epi32(raw, sh), mask);
            _mm256_store_si256(op.add(i * 8).cast(), _mm256_sub_epi32(g1, val));
        }
        for t in 0..2 {
            let b = 620 + 10 * t;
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
            let base = 248 + 4 * t;
            out.0[base] = (1 << 19) - ((r0 | (r1 << 8) | (r2 << 16)) & 0xF_FFFF);
            out.0[base + 1] = (1 << 19) - (((r2 >> 4) | (r3 << 4) | (r4 << 12)) & 0xF_FFFF);
            out.0[base + 2] = (1 << 19) - ((r5 | (r6 << 8) | (r7 << 16)) & 0xF_FFFF);
            out.0[base + 3] = (1 << 19) - (((r7 >> 4) | (r8 << 4) | (r9 << 12)) & 0xF_FFFF);
        }
    }
}
