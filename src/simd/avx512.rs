//! x86_64 AVX-512 16-lane SIMD kernels matching `scalar` and `avx2` bit-for-bit.
//!
//! All 256 polynomial coefficients reside in 16 ZMM registers across all 8 NTT/InvNTT
//! layers. Rejection sampling uses `vpcompressd` (`_mm512_mask_compressstoreu_epi32`),
//! hints use `__mmask16` bit-scanning, and `chknorm` uses constant-time mask reduction.

#![allow(clippy::undocumented_unsafe_blocks)]

use core::arch::x86_64::*;

use crate::poly::{
    F_MONT, F_MONT_QINV, F_STD, F_STD_QINV, GAMMA2_32, GAMMA2_88, Poly, Q, QINV, ZETAS, ZETAS_QINV,
};

#[inline(always)]
unsafe fn fqmul_vec(a: __m512i, b: __m512i, b_qinv: __m512i, q: __m512i) -> __m512i {
    unsafe {
        let t = _mm512_mullo_epi32(a, b_qinv);
        let ab_even = _mm512_mul_epi32(a, b);
        let tq_even = _mm512_mul_epi32(t, q);
        let a_odd = _mm512_srli_epi64::<32>(a);
        let b_odd = _mm512_srli_epi64::<32>(b);
        let t_odd = _mm512_srli_epi64::<32>(t);
        let ab_odd = _mm512_mul_epi32(a_odd, b_odd);
        let tq_odd = _mm512_mul_epi32(t_odd, q);
        let r_even = _mm512_srli_epi64::<32>(_mm512_sub_epi64(ab_even, tq_even));
        let r_odd = _mm512_sub_epi64(ab_odd, tq_odd);
        _mm512_mask_blend_epi32(0xAAAA, r_even, r_odd)
    }
}

#[inline(always)]
unsafe fn mont_reduce_pair(even: __m512i, odd: __m512i, q: __m512i, qinv: __m512i) -> __m512i {
    unsafe {
        let t_even = _mm512_mul_epi32(even, qinv);
        let t_odd = _mm512_mul_epi32(odd, qinv);
        let r_even = _mm512_srli_epi64::<32>(_mm512_sub_epi64(even, _mm512_mul_epi32(t_even, q)));
        let r_odd = _mm512_sub_epi64(odd, _mm512_mul_epi32(t_odd, q));
        _mm512_mask_blend_epi32(0xAAAA, r_even, r_odd)
    }
}

#[inline(always)]
unsafe fn reduce32_vec(a: __m512i, q: __m512i, c_round: __m512i) -> __m512i {
    unsafe {
        let t = _mm512_srai_epi32::<23>(_mm512_add_epi32(a, c_round));
        _mm512_sub_epi32(a, _mm512_mullo_epi32(t, q))
    }
}

#[inline(always)]
unsafe fn caddq_vec(a: __m512i, q: __m512i) -> __m512i {
    unsafe {
        let neg = _mm512_cmplt_epi32_mask(a, _mm512_setzero_si512());
        _mm512_mask_add_epi32(a, neg, a, q)
    }
}

/// Forward NTT (FIPS 204 Algorithm 41), all 256 coefficients resident in 16 ZMM registers.
#[target_feature(enable = "avx512f,avx512vl,avx512dq,avx512bw")]
pub(crate) unsafe fn ntt_avx512(p: &mut Poly) {
    unsafe {
        let q = _mm512_set1_epi32(Q);
        let ptr = p.0.as_mut_ptr();
        let mut v = [_mm512_setzero_si512(); 16];
        for i in 0..16 {
            v[i] = _mm512_load_si512(ptr.add(i * 16).cast());
        }

        // Layers len = 128, 64, 32, 16 (vlen = 8, 4, 2, 1 ZMM vectors).
        let mut k = 0usize;
        for vlen in [8usize, 4, 2, 1] {
            let mut start = 0usize;
            while start < 16 {
                k += 1;
                let z = _mm512_set1_epi32(ZETAS[k]);
                let zq = _mm512_set1_epi32(ZETAS_QINV[k]);
                for j in start..start + vlen {
                    let t = fqmul_vec(v[j + vlen], z, zq, q);
                    v[j + vlen] = _mm512_sub_epi32(v[j], t);
                    v[j] = _mm512_add_epi32(v[j], t);
                }
                start += 2 * vlen;
            }
        }

        // Layer len = 8: swap 256-bit halves across (v[2i], v[2i+1]).
        for i in 0..8 {
            let v0 = v[2 * i];
            let v1 = v[2 * i + 1];
            let a = _mm512_shuffle_i64x2::<0x44>(v0, v1); // [v0[0..8], v1[0..8]]
            let b = _mm512_shuffle_i64x2::<0xEE>(v0, v1); // [v0[8..16], v1[8..16]]
            let z0 = ZETAS[k + 1];
            let z1 = ZETAS[k + 2];
            let zq0 = ZETAS_QINV[k + 1];
            let zq1 = ZETAS_QINV[k + 2];
            k += 2;
            let z = _mm512_mask_blend_epi32(0xFF00, _mm512_set1_epi32(z0), _mm512_set1_epi32(z1));
            let zq =
                _mm512_mask_blend_epi32(0xFF00, _mm512_set1_epi32(zq0), _mm512_set1_epi32(zq1));
            let t = fqmul_vec(b, z, zq, q);
            let a2 = _mm512_add_epi32(a, t);
            let b2 = _mm512_sub_epi32(a, t);
            v[2 * i] = _mm512_shuffle_i64x2::<0x44>(a2, b2);
            v[2 * i + 1] = _mm512_shuffle_i64x2::<0xEE>(a2, b2);
        }

        // Layer len = 4: swap 128-bit quarters across (v[2i], v[2i+1]).
        for i in 0..8 {
            let v0 = v[2 * i];
            let v1 = v[2 * i + 1];
            let a = _mm512_shuffle_i32x4::<0x88>(v0, v1); // [v0.q0, v0.q2, v1.q0, v1.q2]
            let b = _mm512_shuffle_i32x4::<0xDD>(v0, v1); // [v0.q1, v0.q3, v1.q1, v1.q3]
            let za = [
                ZETAS[k + 1], ZETAS[k + 1], ZETAS[k + 1], ZETAS[k + 1],
                ZETAS[k + 2], ZETAS[k + 2], ZETAS[k + 2], ZETAS[k + 2],
                ZETAS[k + 3], ZETAS[k + 3], ZETAS[k + 3], ZETAS[k + 3],
                ZETAS[k + 4], ZETAS[k + 4], ZETAS[k + 4], ZETAS[k + 4],
            ];
            let zqa = [
                ZETAS_QINV[k + 1], ZETAS_QINV[k + 1], ZETAS_QINV[k + 1], ZETAS_QINV[k + 1],
                ZETAS_QINV[k + 2], ZETAS_QINV[k + 2], ZETAS_QINV[k + 2], ZETAS_QINV[k + 2],
                ZETAS_QINV[k + 3], ZETAS_QINV[k + 3], ZETAS_QINV[k + 3], ZETAS_QINV[k + 3],
                ZETAS_QINV[k + 4], ZETAS_QINV[k + 4], ZETAS_QINV[k + 4], ZETAS_QINV[k + 4],
            ];
            k += 4;
            let z = _mm512_loadu_si512(za.as_ptr().cast());
            let zq = _mm512_loadu_si512(zqa.as_ptr().cast());
            let t = fqmul_vec(b, z, zq, q);
            let a2 = _mm512_add_epi32(a, t);
            let b2 = _mm512_sub_epi32(a, t);
            let t0 = _mm512_shuffle_i32x4::<0x44>(a2, b2); // [v0.q0, v0.q2, v0.q1, v0.q3]
            let t1 = _mm512_shuffle_i32x4::<0xEE>(a2, b2); // [v1.q0, v1.q2, v1.q1, v1.q3]
            v[2 * i] = _mm512_shuffle_i64x2::<0xD8>(t0, t0);
            v[2 * i + 1] = _mm512_shuffle_i64x2::<0xD8>(t1, t1);
        }

        // Layer len = 2: pair 64-bit halves across (v[2i], v[2i+1]).
        for i in 0..8 {
            let v0 = v[2 * i];
            let v1 = v[2 * i + 1];
            let a = _mm512_unpacklo_epi64(v0, v1);
            let b = _mm512_unpackhi_epi64(v0, v1);
            // Lanes: [v0[0,1], v1[0,1], v0[4,5], v1[4,5], v0[8,9], v1[8,9], v0[12,13], v1[12,13]]
            let za = [
                ZETAS[k + 1], ZETAS[k + 1], ZETAS[k + 5], ZETAS[k + 5],
                ZETAS[k + 2], ZETAS[k + 2], ZETAS[k + 6], ZETAS[k + 6],
                ZETAS[k + 3], ZETAS[k + 3], ZETAS[k + 7], ZETAS[k + 7],
                ZETAS[k + 4], ZETAS[k + 4], ZETAS[k + 8], ZETAS[k + 8],
            ];
            let zqa = [
                ZETAS_QINV[k + 1], ZETAS_QINV[k + 1], ZETAS_QINV[k + 5], ZETAS_QINV[k + 5],
                ZETAS_QINV[k + 2], ZETAS_QINV[k + 2], ZETAS_QINV[k + 6], ZETAS_QINV[k + 6],
                ZETAS_QINV[k + 3], ZETAS_QINV[k + 3], ZETAS_QINV[k + 7], ZETAS_QINV[k + 7],
                ZETAS_QINV[k + 4], ZETAS_QINV[k + 4], ZETAS_QINV[k + 8], ZETAS_QINV[k + 8],
            ];
            k += 8;
            let z = _mm512_loadu_si512(za.as_ptr().cast());
            let zq = _mm512_loadu_si512(zqa.as_ptr().cast());
            let t = fqmul_vec(b, z, zq, q);
            let a2 = _mm512_add_epi32(a, t);
            let b2 = _mm512_sub_epi32(a, t);
            v[2 * i] = _mm512_unpacklo_epi64(a2, b2);
            v[2 * i + 1] = _mm512_unpackhi_epi64(a2, b2);
        }

        // Layer len = 1: pair even/odd 32-bit lanes across (v[2i], v[2i+1]).
        for i in 0..8 {
            let v0 = v[2 * i];
            let v1 = v[2 * i + 1];
            let a = _mm512_castps_si512(_mm512_shuffle_ps::<0x88>(
                _mm512_castsi512_ps(v0),
                _mm512_castsi512_ps(v1),
            ));
            let b = _mm512_castps_si512(_mm512_shuffle_ps::<0xDD>(
                _mm512_castsi512_ps(v0),
                _mm512_castsi512_ps(v1),
            ));
            // Lanes: [v0[0,2], v1[0,2], v0[4,6], v1[4,6], v0[8,10], v1[8,10], v0[12,14], v1[12,14]]
            let za = [
                ZETAS[k + 1], ZETAS[k + 2], ZETAS[k + 9], ZETAS[k + 10],
                ZETAS[k + 3], ZETAS[k + 4], ZETAS[k + 11], ZETAS[k + 12],
                ZETAS[k + 5], ZETAS[k + 6], ZETAS[k + 13], ZETAS[k + 14],
                ZETAS[k + 7], ZETAS[k + 8], ZETAS[k + 15], ZETAS[k + 16],
            ];
            let zqa = [
                ZETAS_QINV[k + 1], ZETAS_QINV[k + 2], ZETAS_QINV[k + 9], ZETAS_QINV[k + 10],
                ZETAS_QINV[k + 3], ZETAS_QINV[k + 4], ZETAS_QINV[k + 11], ZETAS_QINV[k + 12],
                ZETAS_QINV[k + 5], ZETAS_QINV[k + 6], ZETAS_QINV[k + 13], ZETAS_QINV[k + 14],
                ZETAS_QINV[k + 7], ZETAS_QINV[k + 8], ZETAS_QINV[k + 15], ZETAS_QINV[k + 16],
            ];
            k += 16;
            let z = _mm512_loadu_si512(za.as_ptr().cast());
            let zq = _mm512_loadu_si512(zqa.as_ptr().cast());
            let t = fqmul_vec(b, z, zq, q);
            let a2 = _mm512_add_epi32(a, t);
            let b2 = _mm512_sub_epi32(a, t);
            v[2 * i] = _mm512_unpacklo_epi32(a2, b2);
            v[2 * i + 1] = _mm512_unpackhi_epi32(a2, b2);
        }
        debug_assert_eq!(k, 255);

        let c_round = _mm512_set1_epi32(1 << 22);
        for i in 0..16 {
            _mm512_store_si512(ptr.add(i * 16).cast(), reduce32_vec(v[i], q, c_round));
        }
    }
}

#[target_feature(enable = "avx512f,avx512vl,avx512dq,avx512bw")]
pub(crate) unsafe fn inv_ntt_tomont_avx512(p: &mut Poly) {
    unsafe { inv_ntt_scaled_avx512(p, F_MONT, F_MONT_QINV) };
}

#[target_feature(enable = "avx512f,avx512vl,avx512dq,avx512bw")]
pub(crate) unsafe fn inv_ntt_std_avx512(p: &mut Poly) {
    unsafe { inv_ntt_scaled_avx512(p, F_STD, F_STD_QINV) };
}

#[target_feature(enable = "avx512f,avx512vl,avx512dq,avx512bw")]
unsafe fn inv_ntt_scaled_avx512(p: &mut Poly, f: i32, f_qinv: i32) {
    unsafe {
        let q = _mm512_set1_epi32(Q);
        let ptr = p.0.as_mut_ptr();
        let mut v = [_mm512_setzero_si512(); 16];
        for i in 0..16 {
            v[i] = _mm512_load_si512(ptr.add(i * 16).cast());
        }

        // Layer len = 1 (reverse k: 255..128).
        let mut k = 256usize;
        for i in 0..8 {
            let v0 = v[2 * i];
            let v1 = v[2 * i + 1];
            let a = _mm512_castps_si512(_mm512_shuffle_ps::<0x88>(
                _mm512_castsi512_ps(v0),
                _mm512_castsi512_ps(v1),
            ));
            let b = _mm512_castps_si512(_mm512_shuffle_ps::<0xDD>(
                _mm512_castsi512_ps(v0),
                _mm512_castsi512_ps(v1),
            ));
            let za = [
                ZETAS[k - 1], ZETAS[k - 2], ZETAS[k - 9], ZETAS[k - 10],
                ZETAS[k - 3], ZETAS[k - 4], ZETAS[k - 11], ZETAS[k - 12],
                ZETAS[k - 5], ZETAS[k - 6], ZETAS[k - 13], ZETAS[k - 14],
                ZETAS[k - 7], ZETAS[k - 8], ZETAS[k - 15], ZETAS[k - 16],
            ];
            let zqa = [
                ZETAS_QINV[k - 1], ZETAS_QINV[k - 2], ZETAS_QINV[k - 9], ZETAS_QINV[k - 10],
                ZETAS_QINV[k - 3], ZETAS_QINV[k - 4], ZETAS_QINV[k - 11], ZETAS_QINV[k - 12],
                ZETAS_QINV[k - 5], ZETAS_QINV[k - 6], ZETAS_QINV[k - 13], ZETAS_QINV[k - 14],
                ZETAS_QINV[k - 7], ZETAS_QINV[k - 8], ZETAS_QINV[k - 15], ZETAS_QINV[k - 16],
            ];
            k -= 16;
            let z = _mm512_loadu_si512(za.as_ptr().cast());
            let zq = _mm512_loadu_si512(zqa.as_ptr().cast());
            let a2 = _mm512_add_epi32(a, b);
            let b2 = fqmul_vec(_mm512_sub_epi32(b, a), z, zq, q);
            v[2 * i] = _mm512_unpacklo_epi32(a2, b2);
            v[2 * i + 1] = _mm512_unpackhi_epi32(a2, b2);
        }

        // Layer len = 2.
        for i in 0..8 {
            let v0 = v[2 * i];
            let v1 = v[2 * i + 1];
            let a = _mm512_unpacklo_epi64(v0, v1);
            let b = _mm512_unpackhi_epi64(v0, v1);
            let za = [
                ZETAS[k - 1], ZETAS[k - 1], ZETAS[k - 5], ZETAS[k - 5],
                ZETAS[k - 2], ZETAS[k - 2], ZETAS[k - 6], ZETAS[k - 6],
                ZETAS[k - 3], ZETAS[k - 3], ZETAS[k - 7], ZETAS[k - 7],
                ZETAS[k - 4], ZETAS[k - 4], ZETAS[k - 8], ZETAS[k - 8],
            ];
            let zqa = [
                ZETAS_QINV[k - 1], ZETAS_QINV[k - 1], ZETAS_QINV[k - 5], ZETAS_QINV[k - 5],
                ZETAS_QINV[k - 2], ZETAS_QINV[k - 2], ZETAS_QINV[k - 6], ZETAS_QINV[k - 6],
                ZETAS_QINV[k - 3], ZETAS_QINV[k - 3], ZETAS_QINV[k - 7], ZETAS_QINV[k - 7],
                ZETAS_QINV[k - 4], ZETAS_QINV[k - 4], ZETAS_QINV[k - 8], ZETAS_QINV[k - 8],
            ];
            k -= 8;
            let z = _mm512_loadu_si512(za.as_ptr().cast());
            let zq = _mm512_loadu_si512(zqa.as_ptr().cast());
            let a2 = _mm512_add_epi32(a, b);
            let b2 = fqmul_vec(_mm512_sub_epi32(b, a), z, zq, q);
            v[2 * i] = _mm512_unpacklo_epi64(a2, b2);
            v[2 * i + 1] = _mm512_unpackhi_epi64(a2, b2);
        }

        // Layer len = 4.
        for i in 0..8 {
            let v0 = v[2 * i];
            let v1 = v[2 * i + 1];
            let a = _mm512_shuffle_i32x4::<0x88>(v0, v1);
            let b = _mm512_shuffle_i32x4::<0xDD>(v0, v1);
            let za = [
                ZETAS[k - 1], ZETAS[k - 1], ZETAS[k - 1], ZETAS[k - 1],
                ZETAS[k - 2], ZETAS[k - 2], ZETAS[k - 2], ZETAS[k - 2],
                ZETAS[k - 3], ZETAS[k - 3], ZETAS[k - 3], ZETAS[k - 3],
                ZETAS[k - 4], ZETAS[k - 4], ZETAS[k - 4], ZETAS[k - 4],
            ];
            let zqa = [
                ZETAS_QINV[k - 1], ZETAS_QINV[k - 1], ZETAS_QINV[k - 1], ZETAS_QINV[k - 1],
                ZETAS_QINV[k - 2], ZETAS_QINV[k - 2], ZETAS_QINV[k - 2], ZETAS_QINV[k - 2],
                ZETAS_QINV[k - 3], ZETAS_QINV[k - 3], ZETAS_QINV[k - 3], ZETAS_QINV[k - 3],
                ZETAS_QINV[k - 4], ZETAS_QINV[k - 4], ZETAS_QINV[k - 4], ZETAS_QINV[k - 4],
            ];
            k -= 4;
            let z = _mm512_loadu_si512(za.as_ptr().cast());
            let zq = _mm512_loadu_si512(zqa.as_ptr().cast());
            let a2 = _mm512_add_epi32(a, b);
            let b2 = fqmul_vec(_mm512_sub_epi32(b, a), z, zq, q);
            let t0 = _mm512_shuffle_i32x4::<0x44>(a2, b2);
            let t1 = _mm512_shuffle_i32x4::<0xEE>(a2, b2);
            v[2 * i] = _mm512_shuffle_i64x2::<0xD8>(t0, t0);
            v[2 * i + 1] = _mm512_shuffle_i64x2::<0xD8>(t1, t1);
        }

        // Layer len = 8.
        for i in 0..8 {
            let v0 = v[2 * i];
            let v1 = v[2 * i + 1];
            let a = _mm512_shuffle_i64x2::<0x44>(v0, v1);
            let b = _mm512_shuffle_i64x2::<0xEE>(v0, v1);
            let z0 = ZETAS[k - 1];
            let z1 = ZETAS[k - 2];
            let zq0 = ZETAS_QINV[k - 1];
            let zq1 = ZETAS_QINV[k - 2];
            k -= 2;
            let z = _mm512_mask_blend_epi32(0xFF00, _mm512_set1_epi32(z0), _mm512_set1_epi32(z1));
            let zq =
                _mm512_mask_blend_epi32(0xFF00, _mm512_set1_epi32(zq0), _mm512_set1_epi32(zq1));
            let a2 = _mm512_add_epi32(a, b);
            let b2 = fqmul_vec(_mm512_sub_epi32(b, a), z, zq, q);
            v[2 * i] = _mm512_shuffle_i64x2::<0x44>(a2, b2);
            v[2 * i + 1] = _mm512_shuffle_i64x2::<0xEE>(a2, b2);
        }

        // Layers len = 16, 32, 64, 128 (vlen = 1, 2, 4, 8).
        for vlen in [1usize, 2, 4, 8] {
            let mut start = 0usize;
            while start < 16 {
                k -= 1;
                let z = _mm512_set1_epi32(ZETAS[k]);
                let zq = _mm512_set1_epi32(ZETAS_QINV[k]);
                for j in start..start + vlen {
                    let t = v[j];
                    v[j] = _mm512_add_epi32(t, v[j + vlen]);
                    v[j + vlen] = fqmul_vec(_mm512_sub_epi32(v[j + vlen], t), z, zq, q);
                }
                start += 2 * vlen;
            }
        }
        debug_assert_eq!(k, 1);

        let fv = _mm512_set1_epi32(f);
        let fqv = _mm512_set1_epi32(f_qinv);
        for i in 0..16 {
            _mm512_store_si512(ptr.add(i * 16).cast(), fqmul_vec(v[i], fv, fqv, q));
        }
    }
}

#[target_feature(enable = "avx512f,avx512vl,avx512dq,avx512bw")]
pub(crate) unsafe fn pointwise_mul_avx512(a: &Poly, b: &Poly, out: &mut Poly) {
    unsafe {
        let q = _mm512_set1_epi32(Q);
        let qinv = _mm512_set1_epi32(QINV);
        let pa = a.0.as_ptr();
        let pb = b.0.as_ptr();
        let po = out.0.as_mut_ptr();
        for i in (0..256).step_by(16) {
            let va = _mm512_load_si512(pa.add(i).cast());
            let vb = _mm512_load_si512(pb.add(i).cast());
            let even = _mm512_mul_epi32(va, vb);
            let odd = _mm512_mul_epi32(
                _mm512_srli_epi64::<32>(va),
                _mm512_srli_epi64::<32>(vb),
            );
            _mm512_store_si512(po.add(i).cast(), mont_reduce_pair(even, odd, q, qinv));
        }
    }
}

#[target_feature(enable = "avx512f,avx512vl,avx512dq,avx512bw")]
pub(crate) unsafe fn pointwise_mul_acc_avx512(row: &[Poly], vec: &[Poly], out: &mut Poly) {
    unsafe {
        let q = _mm512_set1_epi32(Q);
        let qinv = _mm512_set1_epi32(QINV);
        let n = row.len();
        let po = out.0.as_mut_ptr();
        for i in (0..256).step_by(16) {
            let mut acc_even = _mm512_setzero_si512();
            let mut acc_odd = _mm512_setzero_si512();
            for j in 0..n {
                let va = _mm512_load_si512(row[j].0.as_ptr().add(i).cast());
                let vb = _mm512_load_si512(vec[j].0.as_ptr().add(i).cast());
                acc_even = _mm512_add_epi64(acc_even, _mm512_mul_epi32(va, vb));
                acc_odd = _mm512_add_epi64(
                    acc_odd,
                    _mm512_mul_epi32(
                        _mm512_srli_epi64::<32>(va),
                        _mm512_srli_epi64::<32>(vb),
                    ),
                );
            }
            _mm512_store_si512(po.add(i).cast(), mont_reduce_pair(acc_even, acc_odd, q, qinv));
        }
    }
}

#[target_feature(enable = "avx512f,avx512vl,avx512dq,avx512bw")]
pub(crate) unsafe fn pointwise_mul_acc_sub_avx512(
    row: &[Poly],
    vec: &[Poly],
    c: &Poly,
    t1_2d: &Poly,
    out: &mut Poly,
) {
    unsafe {
        let q = _mm512_set1_epi32(Q);
        let qinv = _mm512_set1_epi32(QINV);
        let n = row.len();
        let pc = c.0.as_ptr();
        let pt = t1_2d.0.as_ptr();
        let po = out.0.as_mut_ptr();
        for i in (0..256).step_by(16) {
            let vc = _mm512_load_si512(pc.add(i).cast());
            let vt = _mm512_load_si512(pt.add(i).cast());
            let mut acc_even = _mm512_sub_epi64(_mm512_setzero_si512(), _mm512_mul_epi32(vc, vt));
            let mut acc_odd = _mm512_sub_epi64(
                _mm512_setzero_si512(),
                _mm512_mul_epi32(
                    _mm512_srli_epi64::<32>(vc),
                    _mm512_srli_epi64::<32>(vt),
                ),
            );
            for j in 0..n {
                let va = _mm512_load_si512(row[j].0.as_ptr().add(i).cast());
                let vb = _mm512_load_si512(vec[j].0.as_ptr().add(i).cast());
                acc_even = _mm512_add_epi64(acc_even, _mm512_mul_epi32(va, vb));
                acc_odd = _mm512_add_epi64(
                    acc_odd,
                    _mm512_mul_epi32(
                        _mm512_srli_epi64::<32>(va),
                        _mm512_srli_epi64::<32>(vb),
                    ),
                );
            }
            _mm512_store_si512(po.add(i).cast(), mont_reduce_pair(acc_even, acc_odd, q, qinv));
        }
    }
}

#[target_feature(enable = "avx512f,avx512vl,avx512dq,avx512bw")]
pub(crate) unsafe fn poly_add_avx512(a: &Poly, b: &Poly, out: &mut Poly) {
    unsafe {
        for i in (0..256).step_by(16) {
            let va = _mm512_load_si512(a.0.as_ptr().add(i).cast());
            let vb = _mm512_load_si512(b.0.as_ptr().add(i).cast());
            _mm512_store_si512(out.0.as_mut_ptr().add(i).cast(), _mm512_add_epi32(va, vb));
        }
    }
}

#[target_feature(enable = "avx512f,avx512vl,avx512dq,avx512bw")]
pub(crate) unsafe fn poly_sub_avx512(a: &Poly, b: &Poly, out: &mut Poly) {
    unsafe {
        for i in (0..256).step_by(16) {
            let va = _mm512_load_si512(a.0.as_ptr().add(i).cast());
            let vb = _mm512_load_si512(b.0.as_ptr().add(i).cast());
            _mm512_store_si512(out.0.as_mut_ptr().add(i).cast(), _mm512_sub_epi32(va, vb));
        }
    }
}

#[target_feature(enable = "avx512f,avx512vl,avx512dq,avx512bw")]
pub(crate) unsafe fn reduce32_poly_avx512(p: &mut Poly) {
    unsafe {
        let q = _mm512_set1_epi32(Q);
        let c_round = _mm512_set1_epi32(1 << 22);
        let ptr = p.0.as_mut_ptr();
        for i in (0..256).step_by(16) {
            let v = _mm512_load_si512(ptr.add(i).cast());
            _mm512_store_si512(ptr.add(i).cast(), reduce32_vec(v, q, c_round));
        }
    }
}

#[target_feature(enable = "avx512f,avx512vl,avx512dq,avx512bw")]
pub(crate) unsafe fn caddq_poly_avx512(p: &mut Poly) {
    unsafe {
        let q = _mm512_set1_epi32(Q);
        let ptr = p.0.as_mut_ptr();
        for i in (0..256).step_by(16) {
            let v = _mm512_load_si512(ptr.add(i).cast());
            _mm512_store_si512(ptr.add(i).cast(), caddq_vec(v, q));
        }
    }
}

#[target_feature(enable = "avx512f,avx512vl,avx512dq,avx512bw")]
pub(crate) unsafe fn power2round_avx512(a: &Poly, a1: &mut Poly, a0: &mut Poly) {
    unsafe {
        let off = _mm512_set1_epi32((1 << 12) - 1);
        for i in (0..256).step_by(16) {
            let r = _mm512_load_si512(a.0.as_ptr().add(i).cast());
            let r1 = _mm512_srai_epi32::<13>(_mm512_add_epi32(r, off));
            let r0 = _mm512_sub_epi32(r, _mm512_slli_epi32::<13>(r1));
            _mm512_store_si512(a1.0.as_mut_ptr().add(i).cast(), r1);
            _mm512_store_si512(a0.0.as_mut_ptr().add(i).cast(), r0);
        }
    }
}

#[inline(always)]
unsafe fn decompose_32_vec(a: __m512i) -> (__m512i, __m512i) {
    unsafe {
        let c127 = _mm512_set1_epi32(127);
        let mul = _mm512_set1_epi32(1025);
        let rnd = _mm512_set1_epi32(1 << 21);
        let m15 = _mm512_set1_epi32(15);
        let two_g2 = _mm512_set1_epi32(2 * GAMMA2_32);
        let q_half = _mm512_set1_epi32((Q - 1) / 2);
        let q = _mm512_set1_epi32(Q);

        let t = _mm512_srai_epi32::<7>(_mm512_add_epi32(a, c127));
        let a1 = _mm512_and_si512(
            _mm512_srai_epi32::<22>(_mm512_add_epi32(_mm512_mullo_epi32(t, mul), rnd)),
            m15,
        );
        let a0_raw = _mm512_sub_epi32(a, _mm512_mullo_epi32(a1, two_g2));
        let gt = _mm512_cmpgt_epi32_mask(a0_raw, q_half);
        let a0 = _mm512_mask_sub_epi32(a0_raw, gt, a0_raw, q);
        (a1, a0)
    }
}

#[inline(always)]
unsafe fn decompose_88_vec(a: __m512i) -> (__m512i, __m512i) {
    unsafe {
        let c127 = _mm512_set1_epi32(127);
        let mul = _mm512_set1_epi32(11_275);
        let rnd = _mm512_set1_epi32(1 << 23);
        let c43 = _mm512_set1_epi32(43);
        let two_g2 = _mm512_set1_epi32(2 * GAMMA2_88);
        let q_half = _mm512_set1_epi32((Q - 1) / 2);
        let q = _mm512_set1_epi32(Q);
        let zero = _mm512_setzero_si512();

        let t = _mm512_srai_epi32::<7>(_mm512_add_epi32(a, c127));
        let mut a1 = _mm512_srai_epi32::<24>(_mm512_add_epi32(_mm512_mullo_epi32(t, mul), rnd));
        let wrap = _mm512_cmpgt_epi32_mask(a1, c43);
        a1 = _mm512_mask_mov_epi32(a1, wrap, zero);
        let a0_raw = _mm512_sub_epi32(a, _mm512_mullo_epi32(a1, two_g2));
        let gt = _mm512_cmpgt_epi32_mask(a0_raw, q_half);
        let a0 = _mm512_mask_sub_epi32(a0_raw, gt, a0_raw, q);
        (a1, a0)
    }
}

#[target_feature(enable = "avx512f,avx512vl,avx512dq,avx512bw")]
pub(crate) unsafe fn decompose_32_avx512(a: &Poly, a1: &mut Poly, a0: &mut Poly) {
    unsafe {
        for i in (0..256).step_by(16) {
            let va = _mm512_load_si512(a.0.as_ptr().add(i).cast());
            let (r1, r0) = decompose_32_vec(va);
            _mm512_store_si512(a1.0.as_mut_ptr().add(i).cast(), r1);
            _mm512_store_si512(a0.0.as_mut_ptr().add(i).cast(), r0);
        }
    }
}

#[target_feature(enable = "avx512f,avx512vl,avx512dq,avx512bw")]
pub(crate) unsafe fn decompose_88_avx512(a: &Poly, a1: &mut Poly, a0: &mut Poly) {
    unsafe {
        for i in (0..256).step_by(16) {
            let va = _mm512_load_si512(a.0.as_ptr().add(i).cast());
            let (r1, r0) = decompose_88_vec(va);
            _mm512_store_si512(a1.0.as_mut_ptr().add(i).cast(), r1);
            _mm512_store_si512(a0.0.as_mut_ptr().add(i).cast(), r0);
        }
    }
}

#[target_feature(enable = "avx512f,avx512vl,avx512dq,avx512bw")]
pub(crate) unsafe fn make_hint_32_avx512(
    a0: &Poly,
    a1: &Poly,
    out_indices: &mut [u8],
    written: usize,
) -> usize {
    unsafe { make_hint_avx512(a0, a1, GAMMA2_32, out_indices, written) }
}

#[target_feature(enable = "avx512f,avx512vl,avx512dq,avx512bw")]
pub(crate) unsafe fn make_hint_88_avx512(
    a0: &Poly,
    a1: &Poly,
    out_indices: &mut [u8],
    written: usize,
) -> usize {
    unsafe { make_hint_avx512(a0, a1, GAMMA2_88, out_indices, written) }
}

#[target_feature(enable = "avx512f,avx512vl,avx512dq,avx512bw")]
unsafe fn make_hint_avx512(
    a0: &Poly,
    a1: &Poly,
    gamma2: i32,
    out_indices: &mut [u8],
    mut written: usize,
) -> usize {
    unsafe {
        let g2 = _mm512_set1_epi32(gamma2);
        let neg_g2 = _mm512_set1_epi32(-gamma2);
        let zero = _mm512_setzero_si512();
        let cap = out_indices.len();
        let mut count = 0usize;

        for i in (0..256).step_by(16) {
            let x0 = _mm512_load_si512(a0.0.as_ptr().add(i).cast());
            let x1 = _mm512_load_si512(a1.0.as_ptr().add(i).cast());
            let m_gt = _mm512_cmpgt_epi32_mask(x0, g2);
            let m_lt = _mm512_cmplt_epi32_mask(x0, neg_g2);
            let m_eq = _mm512_cmpeq_epi32_mask(x0, neg_g2);
            let m_nz = _mm512_cmpneq_epi32_mask(x1, zero);
            let mut bits = m_gt | m_lt | (m_eq & m_nz);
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

#[target_feature(enable = "avx512f,avx512vl,avx512dq,avx512bw")]
pub(crate) unsafe fn use_hint_32_avx512(a: &Poly, hint_indices: &[u8], out: &mut Poly) {
    unsafe {
        let mut bits = [0u16; 16];
        for &idx in hint_indices {
            bits[(idx as usize) >> 4] |= 1u16 << (idx & 15);
        }
        let one = _mm512_set1_epi32(1);
        let zero = _mm512_setzero_si512();
        let m15 = _mm512_set1_epi32(15);

        for chunk in 0..16 {
            let i = chunk * 16;
            let va = _mm512_load_si512(a.0.as_ptr().add(i).cast());
            let (a1, a0) = decompose_32_vec(va);
            let hm = bits[chunk];
            if hm != 0 {
                let pos = _mm512_cmpgt_epi32_mask(a0, zero);
                let inc = _mm512_and_si512(_mm512_add_epi32(a1, one), m15);
                let dec = _mm512_and_si512(_mm512_sub_epi32(a1, one), m15);
                let adj = _mm512_mask_mov_epi32(dec, pos, inc);
                let res = _mm512_mask_mov_epi32(a1, hm, adj);
                _mm512_store_si512(out.0.as_mut_ptr().add(i).cast(), res);
            } else {
                _mm512_store_si512(out.0.as_mut_ptr().add(i).cast(), a1);
            }
        }
    }
}

#[target_feature(enable = "avx512f,avx512vl,avx512dq,avx512bw")]
pub(crate) unsafe fn use_hint_88_avx512(a: &Poly, hint_indices: &[u8], out: &mut Poly) {
    unsafe {
        let mut bits = [0u16; 16];
        for &idx in hint_indices {
            bits[(idx as usize) >> 4] |= 1u16 << (idx & 15);
        }
        let one = _mm512_set1_epi32(1);
        let zero = _mm512_setzero_si512();
        let c43 = _mm512_set1_epi32(43);

        for chunk in 0..16 {
            let i = chunk * 16;
            let va = _mm512_load_si512(a.0.as_ptr().add(i).cast());
            let (a1, a0) = decompose_88_vec(va);
            let hm = bits[chunk];
            if hm != 0 {
                let pos = _mm512_cmpgt_epi32_mask(a0, zero);
                let eq43 = _mm512_cmpeq_epi32_mask(a1, c43);
                let eq0 = _mm512_cmpeq_epi32_mask(a1, zero);
                let inc = _mm512_mask_mov_epi32(_mm512_add_epi32(a1, one), eq43, zero);
                let dec = _mm512_mask_mov_epi32(_mm512_sub_epi32(a1, one), eq0, c43);
                let adj = _mm512_mask_mov_epi32(dec, pos, inc);
                let res = _mm512_mask_mov_epi32(a1, hm, adj);
                _mm512_store_si512(out.0.as_mut_ptr().add(i).cast(), res);
            } else {
                _mm512_store_si512(out.0.as_mut_ptr().add(i).cast(), a1);
            }
        }
    }
}

/// Branchless constant-time norm check: returns `true` iff any `|p[i]| >= bound`.
#[target_feature(enable = "avx512f,avx512vl,avx512dq,avx512bw")]
pub(crate) unsafe fn chknorm_avx512(p: &Poly, bound: i32) -> bool {
    unsafe {
        let b = _mm512_set1_epi32(bound);
        let mut bad = 0u16;
        for i in (0..256).step_by(16) {
            let v = _mm512_load_si512(p.0.as_ptr().add(i).cast());
            let abs = _mm512_abs_epi32(v);
            bad |= _mm512_cmpge_epi32_mask(abs, b);
        }
        bad != 0
    }
}

/// AVX-512 uniform rejection sampling using `vpcompressd` (`_mm512_mask_compressstoreu_epi32`).
#[target_feature(enable = "avx512f,avx512vl,avx512dq,avx512bw")]
pub(crate) unsafe fn rej_uniform_avx512(
    out: &mut [i32; 256],
    mut filled: usize,
    buf: &[u8],
) -> usize {
    unsafe {
        let q = _mm512_set1_epi32(Q);
        let mask23 = _mm512_set1_epi32(0x7F_FFFF);
        let idx = _mm512_setr_epi32(
            0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 36, 39, 42, 45,
        );
        // Safe scratch avoids any bounds branch on `vpcompressd` (max 255 + 16 = 271 <= 272).
        let mut scratch = [0i32; 272];
        if filled > 0 {
            scratch[..filled].copy_from_slice(&out[..filled]);
        }
        let mut pos = 0usize;
        let len = buf.len();
        while filled < 256 && pos + 52 <= len {
            let raw = _mm512_i32gather_epi32::<1>(idx, buf.as_ptr().add(pos).cast());
            let cand = _mm512_and_si512(raw, mask23);
            let good = _mm512_cmplt_epi32_mask(cand, q);
            _mm512_mask_compressstoreu_epi32(scratch.as_mut_ptr().add(filled).cast(), good, cand);
            filled += good.count_ones() as usize;
            pos += 48;
        }
        if filled >= 256 {
            out.copy_from_slice(&scratch[..256]);
            return 256;
        }
        out[..filled].copy_from_slice(&scratch[..filled]);
        crate::simd::scalar::rej_uniform(out, filled, &buf[pos..])
    }
}

/// AVX-512 bounded rejection sampling (`eta = 2`) using `vpcompressd`.
#[target_feature(enable = "avx512f,avx512vl,avx512dq,avx512bw")]
pub(crate) unsafe fn rej_eta2_avx512(
    out: &mut [i32; 256],
    mut filled: usize,
    buf: &[u8],
) -> usize {
    unsafe {
        let mut scratch = [0i32; 272];
        if filled > 0 {
            scratch[..filled].copy_from_slice(&out[..filled]);
        }
        let c15 = _mm512_set1_epi32(15);
        let c205 = _mm512_set1_epi32(205);
        let c5 = _mm512_set1_epi32(5);
        let c2 = _mm512_set1_epi32(2);
        let m0f = _mm512_set1_epi32(0x0F);

        let mut pos = 0usize;
        let len = buf.len();
        while filled < 256 && pos + 8 <= len {
            let bytes = _mm_loadl_epi64(buf.as_ptr().add(pos).cast());
            let b32 = _mm512_cvtepu8_epi32(_mm_unpacklo_epi8(bytes, bytes)); // [b0,b0, b1,b1, ...]
            let shift = _mm512_setr_epi32(0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4);
            let nib = _mm512_and_si512(_mm512_srlv_epi32(b32, shift), m0f);
            let good = _mm512_cmplt_epi32_mask(nib, c15);
            let q = _mm512_srai_epi32::<10>(_mm512_mullo_epi32(nib, c205));
            let m = _mm512_sub_epi32(nib, _mm512_mullo_epi32(q, c5));
            let val = _mm512_sub_epi32(c2, m);
            _mm512_mask_compressstoreu_epi32(scratch.as_mut_ptr().add(filled).cast(), good, val);
            filled += good.count_ones() as usize;
            pos += 8;
        }
        if filled >= 256 {
            out.copy_from_slice(&scratch[..256]);
            return 256;
        }
        out[..filled].copy_from_slice(&scratch[..filled]);
        crate::simd::scalar::rej_eta2(out, filled, &buf[pos..])
    }
}

/// AVX-512 bounded rejection sampling (`eta = 4`) using `vpcompressd`.
#[target_feature(enable = "avx512f,avx512vl,avx512dq,avx512bw")]
pub(crate) unsafe fn rej_eta4_avx512(
    out: &mut [i32; 256],
    mut filled: usize,
    buf: &[u8],
) -> usize {
    unsafe {
        let mut scratch = [0i32; 272];
        if filled > 0 {
            scratch[..filled].copy_from_slice(&out[..filled]);
        }
        let c9 = _mm512_set1_epi32(9);
        let c4 = _mm512_set1_epi32(4);
        let m0f = _mm512_set1_epi32(0x0F);

        let mut pos = 0usize;
        let len = buf.len();
        while filled < 256 && pos + 8 <= len {
            let bytes = _mm_loadl_epi64(buf.as_ptr().add(pos).cast());
            let b32 = _mm512_cvtepu8_epi32(_mm_unpacklo_epi8(bytes, bytes));
            let shift = _mm512_setr_epi32(0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4);
            let nib = _mm512_and_si512(_mm512_srlv_epi32(b32, shift), m0f);
            let good = _mm512_cmplt_epi32_mask(nib, c9);
            let val = _mm512_sub_epi32(c4, nib);
            _mm512_mask_compressstoreu_epi32(scratch.as_mut_ptr().add(filled).cast(), good, val);
            filled += good.count_ones() as usize;
            pos += 8;
        }
        if filled >= 256 {
            out.copy_from_slice(&scratch[..256]);
            return 256;
        }
        out[..filled].copy_from_slice(&scratch[..filled]);
        crate::simd::scalar::rej_eta4(out, filled, &buf[pos..])
    }
}

/// AVX-512 `unpack_z18` (576 bytes -> 256 centered coeffs).
#[target_feature(enable = "avx512f,avx512vl,avx512dq,avx512bw")]
pub(crate) unsafe fn unpack_z18_avx512(bytes: &[u8], out: &mut Poly) {
    debug_assert_eq!(bytes.len(), 576);
    unsafe {
        let g1 = _mm512_set1_epi32(1 << 17);
        let mask = _mm512_set1_epi32(0x3_FFFF);
        let sh = _mm512_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6, 0, 2, 4, 6, 0, 2, 4, 6);
        let idx = _mm512_setr_epi32(0, 2, 4, 6, 9, 11, 13, 15, 18, 20, 22, 24, 27, 29, 31, 33);
        let bp = bytes.as_ptr();
        let op = out.0.as_mut_ptr();
        // 15 full 16-coeff (36-byte) groups = 240 coeffs; max read for i=14: 14*36 + 33 + 4 = 541 <= 576.
        for i in 0..15 {
            let raw = _mm512_i32gather_epi32::<1>(idx, bp.add(i * 36).cast());
            let val = _mm512_and_si512(_mm512_srlv_epi32(raw, sh), mask);
            _mm512_store_si512(op.add(i * 16).cast(), _mm512_sub_epi32(g1, val));
        }
        // Scalar tail: coeffs 240..256 (bytes 540..576).
        for t in 0..4 {
            let b = 540 + 9 * t;
            let r0 = bytes[b] as i32;
            let r1 = bytes[b + 1] as i32;
            let r2 = bytes[b + 2] as i32;
            let r3 = bytes[b + 3] as i32;
            let r4 = bytes[b + 4] as i32;
            let r5 = bytes[b + 5] as i32;
            let r6 = bytes[b + 6] as i32;
            let r7 = bytes[b + 7] as i32;
            let r8 = bytes[b + 8] as i32;
            let base = 240 + 4 * t;
            out.0[base] = (1 << 17) - ((r0 | (r1 << 8) | (r2 << 16)) & 0x3_FFFF);
            out.0[base + 1] = (1 << 17) - (((r2 >> 2) | (r3 << 6) | (r4 << 14)) & 0x3_FFFF);
            out.0[base + 2] = (1 << 17) - (((r4 >> 4) | (r5 << 4) | (r6 << 12)) & 0x3_FFFF);
            out.0[base + 3] = (1 << 17) - (((r6 >> 6) | (r7 << 2) | (r8 << 10)) & 0x3_FFFF);
        }
    }
}

/// AVX-512 `unpack_z20` (640 bytes -> 256 centered coeffs).
#[target_feature(enable = "avx512f,avx512vl,avx512dq,avx512bw")]
pub(crate) unsafe fn unpack_z20_avx512(bytes: &[u8], out: &mut Poly) {
    debug_assert_eq!(bytes.len(), 640);
    unsafe {
        let g1 = _mm512_set1_epi32(1 << 19);
        let mask = _mm512_set1_epi32(0xF_FFFF);
        let sh = _mm512_setr_epi32(0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4);
        let idx = _mm512_setr_epi32(0, 2, 5, 7, 10, 12, 15, 17, 20, 22, 25, 27, 30, 32, 35, 37);
        let bp = bytes.as_ptr();
        let op = out.0.as_mut_ptr();
        // 15 full 16-coeff (40-byte) groups = 240 coeffs; max read for i=14: 14*40 + 37 + 4 = 601 <= 640.
        for i in 0..15 {
            let raw = _mm512_i32gather_epi32::<1>(idx, bp.add(i * 40).cast());
            let val = _mm512_and_si512(_mm512_srlv_epi32(raw, sh), mask);
            _mm512_store_si512(op.add(i * 16).cast(), _mm512_sub_epi32(g1, val));
        }
        // Scalar tail: coeffs 240..256 (bytes 600..640).
        for t in 0..4 {
            let b = 600 + 10 * t;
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
            let base = 240 + 4 * t;
            out.0[base] = (1 << 19) - ((r0 | (r1 << 8) | (r2 << 16)) & 0xF_FFFF);
            out.0[base + 1] = (1 << 19) - (((r2 >> 4) | (r3 << 4) | (r4 << 12)) & 0xF_FFFF);
            out.0[base + 2] = (1 << 19) - ((r5 | (r6 << 8) | (r7 << 16)) & 0xF_FFFF);
            out.0[base + 3] = (1 << 19) - (((r7 >> 4) | (r8 << 4) | (r9 << 12)) & 0xF_FFFF);
        }
    }
}

/// AVX-512 `pack_w1_4` (4 bits/coeff -> 128 bytes).
#[target_feature(enable = "avx512f,avx512vl,avx512dq,avx512bw")]
pub(crate) unsafe fn pack_w1_4_avx512(p: &Poly, out: &mut [u8]) {
    debug_assert_eq!(out.len(), 128);
    unsafe {
        let ptr = p.0.as_ptr();
        let shift_ev = _mm512_set1_epi32(0);
        let _ = shift_ev;
        for i in (0..256).step_by(32) {
            let lo = _mm512_load_si512(ptr.add(i).cast()); // 16 coeffs
            let hi = _mm512_load_si512(ptr.add(i + 16).cast()); // 16 coeffs
            let ev = _mm512_permutex2var_epi32(
                lo,
                _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30),
                hi,
            );
            let od = _mm512_permutex2var_epi32(
                lo,
                _mm512_setr_epi32(1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31),
                hi,
            );
            let packed32 = _mm512_or_si512(ev, _mm512_slli_epi32::<4>(od));
            _mm_storeu_si128(
                out.as_mut_ptr().add(i / 2).cast(),
                _mm512_cvtepi32_epi8(packed32),
            );
        }
    }
}

/// AVX-512 `unpack_t1_shiftl13` (320 bytes -> 256 coeffs shifted left by 13).
#[target_feature(enable = "avx512f,avx512vl,avx512dq,avx512bw")]
pub(crate) unsafe fn unpack_t1_shiftl13_avx512(bytes: &[u8], out: &mut Poly) {
    debug_assert_eq!(bytes.len(), 320);
    unsafe {
        let mask10 = _mm512_set1_epi32(0x3FF);
        let sh = _mm512_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6, 0, 2, 4, 6, 0, 2, 4, 6);
        let idx = _mm512_setr_epi32(0, 1, 2, 3, 5, 6, 7, 8, 10, 11, 12, 13, 15, 16, 17, 18);
        let bp = bytes.as_ptr();
        let op = out.0.as_mut_ptr();
        // 15 full 16-coeff (20-byte) groups = 240 coeffs; max read: 14*20 + 18 + 4 = 302 <= 320.
        for i in 0..15 {
            let raw = _mm512_i32gather_epi32::<1>(idx, bp.add(i * 20).cast());
            let val = _mm512_and_si512(_mm512_srlv_epi32(raw, sh), mask10);
            _mm512_store_si512(op.add(i * 16).cast(), _mm512_slli_epi32::<13>(val));
        }
        // Tail: coeffs 240..256 (bytes 300..320).
        for t in 0..4 {
            let b = 300 + 5 * t;
            let b0 = bytes[b] as i32;
            let b1 = bytes[b + 1] as i32;
            let b2 = bytes[b + 2] as i32;
            let b3 = bytes[b + 3] as i32;
            let b4 = bytes[b + 4] as i32;
            let base = 240 + 4 * t;
            out.0[base] = ((b0 | (b1 << 8)) & 0x3FF) << 13;
            out.0[base + 1] = (((b1 >> 2) | (b2 << 6)) & 0x3FF) << 13;
            out.0[base + 2] = (((b2 >> 4) | (b3 << 4)) & 0x3FF) << 13;
            out.0[base + 3] = (((b3 >> 6) | (b4 << 2)) & 0x3FF) << 13;
        }
    }
}
