//! x86_64 AVX-512 16-lane SIMD kernels matching `scalar` and `avx2` bit-for-bit.
//!
//! All 256 polynomial coefficients reside in 16 ZMM registers across all 8 NTT/InvNTT
//! layers, using static 64-byte-aligned `.rodata` twiddle tables with zero stack arrays.
//! Rejection sampling uses `vpcompressd` (`_mm512_mask_compressstoreu_epi32`),
//! hints use `__mmask16` bit-scanning, and `chknorm` uses constant-time mask reduction.

use core::arch::x86_64::*;

#[cfg(feature = "zeroize")]
use zeroize::Zeroize;

use crate::poly::{
    F_MONT, F_MONT_QINV, F_STD, F_STD_QINV, GAMMA2_32, GAMMA2_88, Poly, Q, QINV, ZETAS, ZETAS_QINV,
};

/// 64-byte-aligned table of `N` ZMM vectors (`[i32; 16]`) stored in `.rodata`.
#[repr(C, align(64))]
struct ZmmTable<const N: usize>([[i32; 16]; N]);

const fn make_ntt_l8(src: &[i32; 256]) -> ZmmTable<8> {
    let mut out = [[0i32; 16]; 8];
    let mut i = 0;
    while i < 8 {
        let z0 = src[16 + 2 * i];
        let z1 = src[17 + 2 * i];
        out[i] = [
            z0, z0, z0, z0, z0, z0, z0, z0, z1, z1, z1, z1, z1, z1, z1, z1,
        ];
        i += 1;
    }
    ZmmTable(out)
}

const fn make_ntt_l4(src: &[i32; 256]) -> ZmmTable<8> {
    let mut out = [[0i32; 16]; 8];
    let mut i = 0;
    while i < 8 {
        let b = 32 + 4 * i;
        out[i] = [
            src[b], src[b], src[b], src[b], src[b + 1], src[b + 1], src[b + 1], src[b + 1],
            src[b + 2], src[b + 2], src[b + 2], src[b + 2], src[b + 3], src[b + 3], src[b + 3],
            src[b + 3],
        ];
        i += 1;
    }
    ZmmTable(out)
}

const fn make_ntt_l2(src: &[i32; 256]) -> ZmmTable<8> {
    let mut out = [[0i32; 16]; 8];
    let mut i = 0;
    while i < 8 {
        let b = 64 + 8 * i;
        out[i] = [
            src[b], src[b], src[b + 4], src[b + 4], src[b + 1], src[b + 1], src[b + 5], src[b + 5],
            src[b + 2], src[b + 2], src[b + 6], src[b + 6], src[b + 3], src[b + 3], src[b + 7],
            src[b + 7],
        ];
        i += 1;
    }
    ZmmTable(out)
}

const fn make_ntt_l1(src: &[i32; 256]) -> ZmmTable<8> {
    let mut out = [[0i32; 16]; 8];
    let mut i = 0;
    while i < 8 {
        let b = 128 + 16 * i;
        out[i] = [
            src[b],
            src[b + 1],
            src[b + 8],
            src[b + 9],
            src[b + 2],
            src[b + 3],
            src[b + 10],
            src[b + 11],
            src[b + 4],
            src[b + 5],
            src[b + 12],
            src[b + 13],
            src[b + 6],
            src[b + 7],
            src[b + 14],
            src[b + 15],
        ];
        i += 1;
    }
    ZmmTable(out)
}

const fn make_inv_l1(src: &[i32; 256]) -> ZmmTable<8> {
    let mut out = [[0i32; 16]; 8];
    let mut i = 0;
    while i < 8 {
        let b = 256 - 16 * i;
        out[i] = [
            src[b - 1],
            src[b - 2],
            src[b - 9],
            src[b - 10],
            src[b - 3],
            src[b - 4],
            src[b - 11],
            src[b - 12],
            src[b - 5],
            src[b - 6],
            src[b - 13],
            src[b - 14],
            src[b - 7],
            src[b - 8],
            src[b - 15],
            src[b - 16],
        ];
        i += 1;
    }
    ZmmTable(out)
}

const fn make_inv_l2(src: &[i32; 256]) -> ZmmTable<8> {
    let mut out = [[0i32; 16]; 8];
    let mut i = 0;
    while i < 8 {
        let b = 128 - 8 * i;
        out[i] = [
            src[b - 1], src[b - 1], src[b - 5], src[b - 5], src[b - 2], src[b - 2], src[b - 6],
            src[b - 6], src[b - 3], src[b - 3], src[b - 7], src[b - 7], src[b - 4], src[b - 4],
            src[b - 8], src[b - 8],
        ];
        i += 1;
    }
    ZmmTable(out)
}

const fn make_inv_l4(src: &[i32; 256]) -> ZmmTable<8> {
    let mut out = [[0i32; 16]; 8];
    let mut i = 0;
    while i < 8 {
        let b = 64 - 4 * i;
        out[i] = [
            src[b - 1], src[b - 1], src[b - 1], src[b - 1], src[b - 2], src[b - 2], src[b - 2],
            src[b - 2], src[b - 3], src[b - 3], src[b - 3], src[b - 3], src[b - 4], src[b - 4],
            src[b - 4], src[b - 4],
        ];
        i += 1;
    }
    ZmmTable(out)
}

const fn make_inv_l8(src: &[i32; 256]) -> ZmmTable<8> {
    let mut out = [[0i32; 16]; 8];
    let mut i = 0;
    while i < 8 {
        let b = 32 - 2 * i;
        let z0 = src[b - 1];
        let z1 = src[b - 2];
        out[i] = [
            z0, z0, z0, z0, z0, z0, z0, z0, z1, z1, z1, z1, z1, z1, z1, z1,
        ];
        i += 1;
    }
    ZmmTable(out)
}

static NTT_L8_Z: ZmmTable<8> = make_ntt_l8(&ZETAS);
static NTT_L8_ZQ: ZmmTable<8> = make_ntt_l8(&ZETAS_QINV);
static NTT_L4_Z: ZmmTable<8> = make_ntt_l4(&ZETAS);
static NTT_L4_ZQ: ZmmTable<8> = make_ntt_l4(&ZETAS_QINV);
static NTT_L2_Z: ZmmTable<8> = make_ntt_l2(&ZETAS);
static NTT_L2_ZQ: ZmmTable<8> = make_ntt_l2(&ZETAS_QINV);
static NTT_L1_Z: ZmmTable<8> = make_ntt_l1(&ZETAS);
static NTT_L1_ZQ: ZmmTable<8> = make_ntt_l1(&ZETAS_QINV);

static INV_L1_Z: ZmmTable<8> = make_inv_l1(&ZETAS);
static INV_L1_ZQ: ZmmTable<8> = make_inv_l1(&ZETAS_QINV);
static INV_L2_Z: ZmmTable<8> = make_inv_l2(&ZETAS);
static INV_L2_ZQ: ZmmTable<8> = make_inv_l2(&ZETAS_QINV);
static INV_L4_Z: ZmmTable<8> = make_inv_l4(&ZETAS);
static INV_L4_ZQ: ZmmTable<8> = make_inv_l4(&ZETAS_QINV);
static INV_L8_Z: ZmmTable<8> = make_inv_l8(&ZETAS);
static INV_L8_ZQ: ZmmTable<8> = make_inv_l8(&ZETAS_QINV);

#[target_feature(enable = "avx512f,avx512vl,avx512dq,avx512bw")]
#[inline]
unsafe fn load_zmm(row: &[i32; 16]) -> __m512i {
    // SAFETY: Caller ensures AVX-512F and `row` comes from a 64-byte-aligned `ZmmTable`.
    unsafe { _mm512_load_si512(row.as_ptr().cast()) }
}

/// Seiler Montgomery multiply where `b` has identical even/odd 32-bit lanes (`len >= 2` or broadcast).
#[target_feature(enable = "avx512f,avx512vl,avx512dq,avx512bw")]
#[inline]
unsafe fn fqmul_vec_dup(a: __m512i, b: __m512i, b_qinv: __m512i, q: __m512i) -> __m512i {
    // SAFETY: Caller guarantees AVX-512F/VL/DQ/BW.
    // Because `a*b ≡ t*q (mod 2^32)`, the low 32 bits of `ab_odd` and `tq_odd` cancel with zero
    // borrow into bit 32, so masked 32-bit subtraction extracts the exact odd-lane high words.
    let t = _mm512_mullo_epi32(a, b_qinv);
    let ab_even = _mm512_mul_epi32(a, b);
    let tq_even = _mm512_mul_epi32(t, q);
    let a_odd = _mm512_srli_epi64::<32>(a);
    let t_odd = _mm512_srli_epi64::<32>(t);
    let ab_odd = _mm512_mul_epi32(a_odd, b);
    let tq_odd = _mm512_mul_epi32(t_odd, q);
    let r_even = _mm512_srli_epi64::<32>(_mm512_sub_epi64(ab_even, tq_even));
    _mm512_mask_sub_epi32(r_even, 0xAAAA, ab_odd, tq_odd)
}

/// Seiler Montgomery multiply for arbitrary per-lane `b` (used in layer `len = 1`).
#[target_feature(enable = "avx512f,avx512vl,avx512dq,avx512bw")]
#[inline]
unsafe fn fqmul_vec(a: __m512i, b: __m512i, b_qinv: __m512i, q: __m512i) -> __m512i {
    // SAFETY: Caller guarantees AVX-512F/VL/DQ/BW; same zero-borrow odd-lane property as `fqmul_vec_dup`.
    let t = _mm512_mullo_epi32(a, b_qinv);
    let ab_even = _mm512_mul_epi32(a, b);
    let tq_even = _mm512_mul_epi32(t, q);
    let a_odd = _mm512_srli_epi64::<32>(a);
    let b_odd = _mm512_srli_epi64::<32>(b);
    let t_odd = _mm512_srli_epi64::<32>(t);
    let ab_odd = _mm512_mul_epi32(a_odd, b_odd);
    let tq_odd = _mm512_mul_epi32(t_odd, q);
    let r_even = _mm512_srli_epi64::<32>(_mm512_sub_epi64(ab_even, tq_even));
    _mm512_mask_sub_epi32(r_even, 0xAAAA, ab_odd, tq_odd)
}

#[inline(always)]
unsafe fn mont_reduce_pair(even: __m512i, odd: __m512i, q: __m512i, qinv: __m512i) -> __m512i {
    // SAFETY: Caller guarantees AVX-512F/VL/DQ/BW.
    // `t*q ≡ input (mod 2^32)`, so low 32 bits cancel with zero borrow in both even and odd lanes.
    unsafe {
        let t_even = _mm512_mul_epi32(even, qinv);
        let t_odd = _mm512_mul_epi32(odd, qinv);
        let r_even = _mm512_srli_epi64::<32>(_mm512_sub_epi64(even, _mm512_mul_epi32(t_even, q)));
        _mm512_mask_sub_epi32(r_even, 0xAAAA, odd, _mm512_mul_epi32(t_odd, q))
    }
}

#[target_feature(enable = "avx512f,avx512vl,avx512dq,avx512bw")]
#[inline]
unsafe fn reduce32_vec(a: __m512i, q: __m512i, c_round: __m512i) -> __m512i {
    // SAFETY: Caller guarantees AVX-512F.
    let t = _mm512_srai_epi32::<23>(_mm512_add_epi32(a, c_round));
    _mm512_sub_epi32(a, _mm512_mullo_epi32(t, q))
}

#[inline(always)]
unsafe fn caddq_vec(a: __m512i, q: __m512i) -> __m512i {
    // SAFETY: Caller guarantees AVX-512F.
    unsafe {
        let neg = _mm512_cmplt_epi32_mask(a, _mm512_setzero_si512());
        _mm512_mask_add_epi32(a, neg, a, q)
    }
}

/// Forward NTT (FIPS 204 Algorithm 41), all 256 coefficients resident in 16 ZMM registers.
///
/// # Safety
/// Caller must ensure CPU supports `avx512f`, `avx512vl`, `avx512dq`, and `avx512bw`.
#[target_feature(enable = "avx512f,avx512vl,avx512dq,avx512bw")]
pub(crate) unsafe fn ntt_avx512(p: &mut Poly) {
    // SAFETY: `Poly` is `#[repr(C, align(64))] [i32; 256]`, so all 16 aligned 64-byte loads/stores
    // stay strictly in bounds. All ZMM twiddle tables are `#[repr(C, align(64))]` in `.rodata`.
    unsafe {
        let q = _mm512_set1_epi32(Q);
        let ptr = p.0.as_mut_ptr();
        let mut v0 = _mm512_load_si512(ptr.cast());
        let mut v1 = _mm512_load_si512(ptr.add(16).cast());
        let mut v2 = _mm512_load_si512(ptr.add(32).cast());
        let mut v3 = _mm512_load_si512(ptr.add(48).cast());
        let mut v4 = _mm512_load_si512(ptr.add(64).cast());
        let mut v5 = _mm512_load_si512(ptr.add(80).cast());
        let mut v6 = _mm512_load_si512(ptr.add(96).cast());
        let mut v7 = _mm512_load_si512(ptr.add(112).cast());
        let mut v8 = _mm512_load_si512(ptr.add(128).cast());
        let mut v9 = _mm512_load_si512(ptr.add(144).cast());
        let mut v10 = _mm512_load_si512(ptr.add(160).cast());
        let mut v11 = _mm512_load_si512(ptr.add(176).cast());
        let mut v12 = _mm512_load_si512(ptr.add(192).cast());
        let mut v13 = _mm512_load_si512(ptr.add(208).cast());
        let mut v14 = _mm512_load_si512(ptr.add(224).cast());
        let mut v15 = _mm512_load_si512(ptr.add(240).cast());

        macro_rules! ct_bf {
            ($a:ident, $b:ident, $z:expr, $zq:expr) => {{
                let t = fqmul_vec_dup($b, $z, $zq, q);
                $b = _mm512_sub_epi32($a, t);
                $a = _mm512_add_epi32($a, t);
            }};
        }
        macro_rules! pair_l8 {
            ($a:ident, $b:ident, $i:expr) => {{
                let a = _mm512_shuffle_i64x2::<0x44>($a, $b);
                let b = _mm512_shuffle_i64x2::<0xEE>($a, $b);
                let z = load_zmm(&NTT_L8_Z.0[$i]);
                let zq = load_zmm(&NTT_L8_ZQ.0[$i]);
                let t = fqmul_vec_dup(b, z, zq, q);
                let a2 = _mm512_add_epi32(a, t);
                let b2 = _mm512_sub_epi32(a, t);
                $a = _mm512_shuffle_i64x2::<0x44>(a2, b2);
                $b = _mm512_shuffle_i64x2::<0xEE>(a2, b2);
            }};
        }
        macro_rules! pair_l4 {
            ($a:ident, $b:ident, $i:expr) => {{
                let a = _mm512_shuffle_i32x4::<0x88>($a, $b);
                let b = _mm512_shuffle_i32x4::<0xDD>($a, $b);
                let z = load_zmm(&NTT_L4_Z.0[$i]);
                let zq = load_zmm(&NTT_L4_ZQ.0[$i]);
                let t = fqmul_vec_dup(b, z, zq, q);
                let a2 = _mm512_add_epi32(a, t);
                let b2 = _mm512_sub_epi32(a, t);
                let t0 = _mm512_shuffle_i32x4::<0x44>(a2, b2);
                let t1 = _mm512_shuffle_i32x4::<0xEE>(a2, b2);
                $a = _mm512_shuffle_i64x2::<0xD8>(t0, t0);
                $b = _mm512_shuffle_i64x2::<0xD8>(t1, t1);
            }};
        }
        macro_rules! pair_l2 {
            ($a:ident, $b:ident, $i:expr) => {{
                let a = _mm512_unpacklo_epi64($a, $b);
                let b = _mm512_unpackhi_epi64($a, $b);
                let z = load_zmm(&NTT_L2_Z.0[$i]);
                let zq = load_zmm(&NTT_L2_ZQ.0[$i]);
                let t = fqmul_vec_dup(b, z, zq, q);
                let a2 = _mm512_add_epi32(a, t);
                let b2 = _mm512_sub_epi32(a, t);
                $a = _mm512_unpacklo_epi64(a2, b2);
                $b = _mm512_unpackhi_epi64(a2, b2);
            }};
        }
        macro_rules! pair_l1 {
            ($a:ident, $b:ident, $i:expr) => {{
                let a = _mm512_castps_si512(_mm512_shuffle_ps::<0x88>(
                    _mm512_castsi512_ps($a),
                    _mm512_castsi512_ps($b),
                ));
                let b = _mm512_castps_si512(_mm512_shuffle_ps::<0xDD>(
                    _mm512_castsi512_ps($a),
                    _mm512_castsi512_ps($b),
                ));
                let z = load_zmm(&NTT_L1_Z.0[$i]);
                let zq = load_zmm(&NTT_L1_ZQ.0[$i]);
                let t = fqmul_vec(b, z, zq, q);
                let a2 = _mm512_add_epi32(a, t);
                let b2 = _mm512_sub_epi32(a, t);
                $a = _mm512_unpacklo_epi32(a2, b2);
                $b = _mm512_unpackhi_epi32(a2, b2);
            }};
        }

        // Layer len = 128 (vlen = 8, k = 1).
        {
            let z = _mm512_set1_epi32(ZETAS[1]);
            let zq = _mm512_set1_epi32(ZETAS_QINV[1]);
            ct_bf!(v0, v8, z, zq);
            ct_bf!(v1, v9, z, zq);
            ct_bf!(v2, v10, z, zq);
            ct_bf!(v3, v11, z, zq);
            ct_bf!(v4, v12, z, zq);
            ct_bf!(v5, v13, z, zq);
            ct_bf!(v6, v14, z, zq);
            ct_bf!(v7, v15, z, zq);
        }
        // Layer len = 64 (vlen = 4, k = 2, 3).
        {
            let z = _mm512_set1_epi32(ZETAS[2]);
            let zq = _mm512_set1_epi32(ZETAS_QINV[2]);
            ct_bf!(v0, v4, z, zq);
            ct_bf!(v1, v5, z, zq);
            ct_bf!(v2, v6, z, zq);
            ct_bf!(v3, v7, z, zq);
            let z = _mm512_set1_epi32(ZETAS[3]);
            let zq = _mm512_set1_epi32(ZETAS_QINV[3]);
            ct_bf!(v8, v12, z, zq);
            ct_bf!(v9, v13, z, zq);
            ct_bf!(v10, v14, z, zq);
            ct_bf!(v11, v15, z, zq);
        }
        // Layer len = 32 (vlen = 2, k = 4..8).
        {
            let z = _mm512_set1_epi32(ZETAS[4]);
            let zq = _mm512_set1_epi32(ZETAS_QINV[4]);
            ct_bf!(v0, v2, z, zq);
            ct_bf!(v1, v3, z, zq);
            let z = _mm512_set1_epi32(ZETAS[5]);
            let zq = _mm512_set1_epi32(ZETAS_QINV[5]);
            ct_bf!(v4, v6, z, zq);
            ct_bf!(v5, v7, z, zq);
            let z = _mm512_set1_epi32(ZETAS[6]);
            let zq = _mm512_set1_epi32(ZETAS_QINV[6]);
            ct_bf!(v8, v10, z, zq);
            ct_bf!(v9, v11, z, zq);
            let z = _mm512_set1_epi32(ZETAS[7]);
            let zq = _mm512_set1_epi32(ZETAS_QINV[7]);
            ct_bf!(v12, v14, z, zq);
            ct_bf!(v13, v15, z, zq);
        }
        // Layer len = 16 (vlen = 1, k = 8..16).
        ct_bf!(v0, v1, _mm512_set1_epi32(ZETAS[8]), _mm512_set1_epi32(ZETAS_QINV[8]));
        ct_bf!(v2, v3, _mm512_set1_epi32(ZETAS[9]), _mm512_set1_epi32(ZETAS_QINV[9]));
        ct_bf!(v4, v5, _mm512_set1_epi32(ZETAS[10]), _mm512_set1_epi32(ZETAS_QINV[10]));
        ct_bf!(v6, v7, _mm512_set1_epi32(ZETAS[11]), _mm512_set1_epi32(ZETAS_QINV[11]));
        ct_bf!(v8, v9, _mm512_set1_epi32(ZETAS[12]), _mm512_set1_epi32(ZETAS_QINV[12]));
        ct_bf!(v10, v11, _mm512_set1_epi32(ZETAS[13]), _mm512_set1_epi32(ZETAS_QINV[13]));
        ct_bf!(v12, v13, _mm512_set1_epi32(ZETAS[14]), _mm512_set1_epi32(ZETAS_QINV[14]));
        ct_bf!(v14, v15, _mm512_set1_epi32(ZETAS[15]), _mm512_set1_epi32(ZETAS_QINV[15]));

        // Layer len = 8: swap 256-bit halves across (v[2i], v[2i+1]).
        pair_l8!(v0, v1, 0);
        pair_l8!(v2, v3, 1);
        pair_l8!(v4, v5, 2);
        pair_l8!(v6, v7, 3);
        pair_l8!(v8, v9, 4);
        pair_l8!(v10, v11, 5);
        pair_l8!(v12, v13, 6);
        pair_l8!(v14, v15, 7);

        // Layer len = 4: swap 128-bit quarters across (v[2i], v[2i+1]).
        pair_l4!(v0, v1, 0);
        pair_l4!(v2, v3, 1);
        pair_l4!(v4, v5, 2);
        pair_l4!(v6, v7, 3);
        pair_l4!(v8, v9, 4);
        pair_l4!(v10, v11, 5);
        pair_l4!(v12, v13, 6);
        pair_l4!(v14, v15, 7);

        // Layer len = 2: pair 64-bit halves across (v[2i], v[2i+1]).
        pair_l2!(v0, v1, 0);
        pair_l2!(v2, v3, 1);
        pair_l2!(v4, v5, 2);
        pair_l2!(v6, v7, 3);
        pair_l2!(v8, v9, 4);
        pair_l2!(v10, v11, 5);
        pair_l2!(v12, v13, 6);
        pair_l2!(v14, v15, 7);

        // Layer len = 1: pair even/odd 32-bit lanes across (v[2i], v[2i+1]).
        pair_l1!(v0, v1, 0);
        pair_l1!(v2, v3, 1);
        pair_l1!(v4, v5, 2);
        pair_l1!(v6, v7, 3);
        pair_l1!(v8, v9, 4);
        pair_l1!(v10, v11, 5);
        pair_l1!(v12, v13, 6);
        pair_l1!(v14, v15, 7);

        let c_round = _mm512_set1_epi32(1 << 22);
        _mm512_store_si512(ptr.cast(), reduce32_vec(v0, q, c_round));
        _mm512_store_si512(ptr.add(16).cast(), reduce32_vec(v1, q, c_round));
        _mm512_store_si512(ptr.add(32).cast(), reduce32_vec(v2, q, c_round));
        _mm512_store_si512(ptr.add(48).cast(), reduce32_vec(v3, q, c_round));
        _mm512_store_si512(ptr.add(64).cast(), reduce32_vec(v4, q, c_round));
        _mm512_store_si512(ptr.add(80).cast(), reduce32_vec(v5, q, c_round));
        _mm512_store_si512(ptr.add(96).cast(), reduce32_vec(v6, q, c_round));
        _mm512_store_si512(ptr.add(112).cast(), reduce32_vec(v7, q, c_round));
        _mm512_store_si512(ptr.add(128).cast(), reduce32_vec(v8, q, c_round));
        _mm512_store_si512(ptr.add(144).cast(), reduce32_vec(v9, q, c_round));
        _mm512_store_si512(ptr.add(160).cast(), reduce32_vec(v10, q, c_round));
        _mm512_store_si512(ptr.add(176).cast(), reduce32_vec(v11, q, c_round));
        _mm512_store_si512(ptr.add(192).cast(), reduce32_vec(v12, q, c_round));
        _mm512_store_si512(ptr.add(208).cast(), reduce32_vec(v13, q, c_round));
        _mm512_store_si512(ptr.add(224).cast(), reduce32_vec(v14, q, c_round));
        _mm512_store_si512(ptr.add(240).cast(), reduce32_vec(v15, q, c_round));
    }
}

/// Inverse NTT scaled to Montgomery domain (`256^-1 * R^2 mod q`).
///
/// # Safety
/// Caller must ensure CPU supports `avx512f`, `avx512vl`, `avx512dq`, and `avx512bw`.
#[target_feature(enable = "avx512f,avx512vl,avx512dq,avx512bw")]
pub(crate) unsafe fn inv_ntt_tomont_avx512(p: &mut Poly) {
    // SAFETY: Target features match `inv_ntt_scaled_avx512`.
    unsafe { inv_ntt_scaled_avx512::<F_MONT, F_MONT_QINV>(p) };
}

/// Inverse NTT scaled to standard domain (`256^-1 * R mod q`).
///
/// # Safety
/// Caller must ensure CPU supports `avx512f`, `avx512vl`, `avx512dq`, and `avx512bw`.
#[target_feature(enable = "avx512f,avx512vl,avx512dq,avx512bw")]
pub(crate) unsafe fn inv_ntt_std_avx512(p: &mut Poly) {
    // SAFETY: Target features match `inv_ntt_scaled_avx512`.
    unsafe { inv_ntt_scaled_avx512::<F_STD, F_STD_QINV>(p) };
}

#[target_feature(enable = "avx512f,avx512vl,avx512dq,avx512bw")]
#[inline]
unsafe fn inv_ntt_scaled_avx512<const F: i32, const F_QINV: i32>(p: &mut Poly) {
    // SAFETY: Caller guarantees AVX-512F/VL/DQ/BW. `Poly` is 64-byte aligned with 256 `i32`s, and
    // all twiddle tables are `#[repr(C, align(64))]` in `.rodata`.
    unsafe {
        let q = _mm512_set1_epi32(Q);
        let ptr = p.0.as_mut_ptr();
        let mut v0 = _mm512_load_si512(ptr.cast());
        let mut v1 = _mm512_load_si512(ptr.add(16).cast());
        let mut v2 = _mm512_load_si512(ptr.add(32).cast());
        let mut v3 = _mm512_load_si512(ptr.add(48).cast());
        let mut v4 = _mm512_load_si512(ptr.add(64).cast());
        let mut v5 = _mm512_load_si512(ptr.add(80).cast());
        let mut v6 = _mm512_load_si512(ptr.add(96).cast());
        let mut v7 = _mm512_load_si512(ptr.add(112).cast());
        let mut v8 = _mm512_load_si512(ptr.add(128).cast());
        let mut v9 = _mm512_load_si512(ptr.add(144).cast());
        let mut v10 = _mm512_load_si512(ptr.add(160).cast());
        let mut v11 = _mm512_load_si512(ptr.add(176).cast());
        let mut v12 = _mm512_load_si512(ptr.add(192).cast());
        let mut v13 = _mm512_load_si512(ptr.add(208).cast());
        let mut v14 = _mm512_load_si512(ptr.add(224).cast());
        let mut v15 = _mm512_load_si512(ptr.add(240).cast());

        macro_rules! pair_l1 {
            ($a:ident, $b:ident, $i:expr) => {{
                let a = _mm512_castps_si512(_mm512_shuffle_ps::<0x88>(
                    _mm512_castsi512_ps($a),
                    _mm512_castsi512_ps($b),
                ));
                let b = _mm512_castps_si512(_mm512_shuffle_ps::<0xDD>(
                    _mm512_castsi512_ps($a),
                    _mm512_castsi512_ps($b),
                ));
                let z = load_zmm(&INV_L1_Z.0[$i]);
                let zq = load_zmm(&INV_L1_ZQ.0[$i]);
                let a2 = _mm512_add_epi32(a, b);
                let b2 = fqmul_vec(_mm512_sub_epi32(b, a), z, zq, q);
                $a = _mm512_unpacklo_epi32(a2, b2);
                $b = _mm512_unpackhi_epi32(a2, b2);
            }};
        }
        macro_rules! pair_l2 {
            ($a:ident, $b:ident, $i:expr) => {{
                let a = _mm512_unpacklo_epi64($a, $b);
                let b = _mm512_unpackhi_epi64($a, $b);
                let z = load_zmm(&INV_L2_Z.0[$i]);
                let zq = load_zmm(&INV_L2_ZQ.0[$i]);
                let a2 = _mm512_add_epi32(a, b);
                let b2 = fqmul_vec_dup(_mm512_sub_epi32(b, a), z, zq, q);
                $a = _mm512_unpacklo_epi64(a2, b2);
                $b = _mm512_unpackhi_epi64(a2, b2);
            }};
        }
        macro_rules! pair_l4 {
            ($a:ident, $b:ident, $i:expr) => {{
                let a = _mm512_shuffle_i32x4::<0x88>($a, $b);
                let b = _mm512_shuffle_i32x4::<0xDD>($a, $b);
                let z = load_zmm(&INV_L4_Z.0[$i]);
                let zq = load_zmm(&INV_L4_ZQ.0[$i]);
                let a2 = _mm512_add_epi32(a, b);
                let b2 = fqmul_vec_dup(_mm512_sub_epi32(b, a), z, zq, q);
                let t0 = _mm512_shuffle_i32x4::<0x44>(a2, b2);
                let t1 = _mm512_shuffle_i32x4::<0xEE>(a2, b2);
                $a = _mm512_shuffle_i64x2::<0xD8>(t0, t0);
                $b = _mm512_shuffle_i64x2::<0xD8>(t1, t1);
            }};
        }
        macro_rules! pair_l8 {
            ($a:ident, $b:ident, $i:expr) => {{
                let a = _mm512_shuffle_i64x2::<0x44>($a, $b);
                let b = _mm512_shuffle_i64x2::<0xEE>($a, $b);
                let z = load_zmm(&INV_L8_Z.0[$i]);
                let zq = load_zmm(&INV_L8_ZQ.0[$i]);
                let a2 = _mm512_add_epi32(a, b);
                let b2 = fqmul_vec_dup(_mm512_sub_epi32(b, a), z, zq, q);
                $a = _mm512_shuffle_i64x2::<0x44>(a2, b2);
                $b = _mm512_shuffle_i64x2::<0xEE>(a2, b2);
            }};
        }
        macro_rules! gs_bf {
            ($a:ident, $b:ident, $z:expr, $zq:expr) => {{
                let t = $a;
                $a = _mm512_add_epi32(t, $b);
                $b = fqmul_vec_dup(_mm512_sub_epi32($b, t), $z, $zq, q);
            }};
        }

        // Layer len = 1 (reverse k: 255..128).
        pair_l1!(v0, v1, 0);
        pair_l1!(v2, v3, 1);
        pair_l1!(v4, v5, 2);
        pair_l1!(v6, v7, 3);
        pair_l1!(v8, v9, 4);
        pair_l1!(v10, v11, 5);
        pair_l1!(v12, v13, 6);
        pair_l1!(v14, v15, 7);

        // Layer len = 2.
        pair_l2!(v0, v1, 0);
        pair_l2!(v2, v3, 1);
        pair_l2!(v4, v5, 2);
        pair_l2!(v6, v7, 3);
        pair_l2!(v8, v9, 4);
        pair_l2!(v10, v11, 5);
        pair_l2!(v12, v13, 6);
        pair_l2!(v14, v15, 7);

        // Layer len = 4.
        pair_l4!(v0, v1, 0);
        pair_l4!(v2, v3, 1);
        pair_l4!(v4, v5, 2);
        pair_l4!(v6, v7, 3);
        pair_l4!(v8, v9, 4);
        pair_l4!(v10, v11, 5);
        pair_l4!(v12, v13, 6);
        pair_l4!(v14, v15, 7);

        // Layer len = 8.
        pair_l8!(v0, v1, 0);
        pair_l8!(v2, v3, 1);
        pair_l8!(v4, v5, 2);
        pair_l8!(v6, v7, 3);
        pair_l8!(v8, v9, 4);
        pair_l8!(v10, v11, 5);
        pair_l8!(v12, v13, 6);
        pair_l8!(v14, v15, 7);

        // Layer len = 16 (vlen = 1, k = 15 down to 8).
        gs_bf!(v0, v1, _mm512_set1_epi32(ZETAS[15]), _mm512_set1_epi32(ZETAS_QINV[15]));
        gs_bf!(v2, v3, _mm512_set1_epi32(ZETAS[14]), _mm512_set1_epi32(ZETAS_QINV[14]));
        gs_bf!(v4, v5, _mm512_set1_epi32(ZETAS[13]), _mm512_set1_epi32(ZETAS_QINV[13]));
        gs_bf!(v6, v7, _mm512_set1_epi32(ZETAS[12]), _mm512_set1_epi32(ZETAS_QINV[12]));
        gs_bf!(v8, v9, _mm512_set1_epi32(ZETAS[11]), _mm512_set1_epi32(ZETAS_QINV[11]));
        gs_bf!(v10, v11, _mm512_set1_epi32(ZETAS[10]), _mm512_set1_epi32(ZETAS_QINV[10]));
        gs_bf!(v12, v13, _mm512_set1_epi32(ZETAS[9]), _mm512_set1_epi32(ZETAS_QINV[9]));
        gs_bf!(v14, v15, _mm512_set1_epi32(ZETAS[8]), _mm512_set1_epi32(ZETAS_QINV[8]));

        // Layer len = 32 (vlen = 2, k = 7 down to 4).
        {
            let z = _mm512_set1_epi32(ZETAS[7]);
            let zq = _mm512_set1_epi32(ZETAS_QINV[7]);
            gs_bf!(v0, v2, z, zq);
            gs_bf!(v1, v3, z, zq);
            let z = _mm512_set1_epi32(ZETAS[6]);
            let zq = _mm512_set1_epi32(ZETAS_QINV[6]);
            gs_bf!(v4, v6, z, zq);
            gs_bf!(v5, v7, z, zq);
            let z = _mm512_set1_epi32(ZETAS[5]);
            let zq = _mm512_set1_epi32(ZETAS_QINV[5]);
            gs_bf!(v8, v10, z, zq);
            gs_bf!(v9, v11, z, zq);
            let z = _mm512_set1_epi32(ZETAS[4]);
            let zq = _mm512_set1_epi32(ZETAS_QINV[4]);
            gs_bf!(v12, v14, z, zq);
            gs_bf!(v13, v15, z, zq);
        }

        // Layer len = 64 (vlen = 4, k = 3, 2).
        {
            let z = _mm512_set1_epi32(ZETAS[3]);
            let zq = _mm512_set1_epi32(ZETAS_QINV[3]);
            gs_bf!(v0, v4, z, zq);
            gs_bf!(v1, v5, z, zq);
            gs_bf!(v2, v6, z, zq);
            gs_bf!(v3, v7, z, zq);
            let z = _mm512_set1_epi32(ZETAS[2]);
            let zq = _mm512_set1_epi32(ZETAS_QINV[2]);
            gs_bf!(v8, v12, z, zq);
            gs_bf!(v9, v13, z, zq);
            gs_bf!(v10, v14, z, zq);
            gs_bf!(v11, v15, z, zq);
        }

        // Layer len = 128 (vlen = 8, k = 1).
        {
            let z = _mm512_set1_epi32(ZETAS[1]);
            let zq = _mm512_set1_epi32(ZETAS_QINV[1]);
            gs_bf!(v0, v8, z, zq);
            gs_bf!(v1, v9, z, zq);
            gs_bf!(v2, v10, z, zq);
            gs_bf!(v3, v11, z, zq);
            gs_bf!(v4, v12, z, zq);
            gs_bf!(v5, v13, z, zq);
            gs_bf!(v6, v14, z, zq);
            gs_bf!(v7, v15, z, zq);
        }

        let fv = _mm512_set1_epi32(F);
        let fqv = _mm512_set1_epi32(F_QINV);
        _mm512_store_si512(ptr.cast(), fqmul_vec_dup(v0, fv, fqv, q));
        _mm512_store_si512(ptr.add(16).cast(), fqmul_vec_dup(v1, fv, fqv, q));
        _mm512_store_si512(ptr.add(32).cast(), fqmul_vec_dup(v2, fv, fqv, q));
        _mm512_store_si512(ptr.add(48).cast(), fqmul_vec_dup(v3, fv, fqv, q));
        _mm512_store_si512(ptr.add(64).cast(), fqmul_vec_dup(v4, fv, fqv, q));
        _mm512_store_si512(ptr.add(80).cast(), fqmul_vec_dup(v5, fv, fqv, q));
        _mm512_store_si512(ptr.add(96).cast(), fqmul_vec_dup(v6, fv, fqv, q));
        _mm512_store_si512(ptr.add(112).cast(), fqmul_vec_dup(v7, fv, fqv, q));
        _mm512_store_si512(ptr.add(128).cast(), fqmul_vec_dup(v8, fv, fqv, q));
        _mm512_store_si512(ptr.add(144).cast(), fqmul_vec_dup(v9, fv, fqv, q));
        _mm512_store_si512(ptr.add(160).cast(), fqmul_vec_dup(v10, fv, fqv, q));
        _mm512_store_si512(ptr.add(176).cast(), fqmul_vec_dup(v11, fv, fqv, q));
        _mm512_store_si512(ptr.add(192).cast(), fqmul_vec_dup(v12, fv, fqv, q));
        _mm512_store_si512(ptr.add(208).cast(), fqmul_vec_dup(v13, fv, fqv, q));
        _mm512_store_si512(ptr.add(224).cast(), fqmul_vec_dup(v14, fv, fqv, q));
        _mm512_store_si512(ptr.add(240).cast(), fqmul_vec_dup(v15, fv, fqv, q));
    }
}

/// Pointwise Montgomery multiplication in the NTT domain.
///
/// # Safety
/// Caller must ensure CPU supports `avx512f`, `avx512vl`, `avx512dq`, and `avx512bw`.
#[target_feature(enable = "avx512f,avx512vl,avx512dq,avx512bw")]
pub(crate) unsafe fn pointwise_mul_avx512(a: &Poly, b: &Poly, out: &mut Poly) {
    // SAFETY: All `Poly` operands are 64-byte aligned with 256 `i32`s; offsets are in `0..256`.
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

/// Inner product `sum_j row[j] * vec[j]` in the NTT domain with single Montgomery reduction.
///
/// # Safety
/// Caller must ensure CPU supports `avx512f`, `avx512vl`, `avx512dq`, and `avx512bw`.
#[target_feature(enable = "avx512f,avx512vl,avx512dq,avx512bw")]
pub(crate) unsafe fn pointwise_mul_acc_avx512(row: &[Poly], vec: &[Poly], out: &mut Poly) {
    assert_eq!(row.len(), vec.len());
    assert!(row.len() <= 8);
    // SAFETY: All `Poly` operands are 64-byte aligned with 256 `i32`s; `j < row.len() == vec.len()`.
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

/// Fused `sum_j row[j] * vec[j] - c * t1_2d` in the NTT domain.
///
/// # Safety
/// Caller must ensure CPU supports `avx512f`, `avx512vl`, `avx512dq`, and `avx512bw`.
#[target_feature(enable = "avx512f,avx512vl,avx512dq,avx512bw")]
pub(crate) unsafe fn pointwise_mul_acc_sub_avx512(
    row: &[Poly],
    vec: &[Poly],
    c: &Poly,
    t1_2d: &Poly,
    out: &mut Poly,
) {
    assert_eq!(row.len(), vec.len());
    assert!(row.len() <= 7);
    // SAFETY: All `Poly` operands are 64-byte aligned with 256 `i32`s; `j < row.len() == vec.len()`.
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

/// Coefficient-wise polynomial addition (`out = a + b`).
///
/// # Safety
/// Caller must ensure CPU supports `avx512f`, `avx512vl`, `avx512dq`, and `avx512bw`.
#[target_feature(enable = "avx512f,avx512vl,avx512dq,avx512bw")]
pub(crate) unsafe fn poly_add_avx512(a: &Poly, b: &Poly, out: &mut Poly) {
    // SAFETY: All `Poly` operands are 64-byte aligned with 256 `i32`s.
    unsafe {
        for i in (0..256).step_by(16) {
            let va = _mm512_load_si512(a.0.as_ptr().add(i).cast());
            let vb = _mm512_load_si512(b.0.as_ptr().add(i).cast());
            _mm512_store_si512(out.0.as_mut_ptr().add(i).cast(), _mm512_add_epi32(va, vb));
        }
    }
}

/// Coefficient-wise polynomial subtraction (`out = a - b`).
///
/// # Safety
/// Caller must ensure CPU supports `avx512f`, `avx512vl`, `avx512dq`, and `avx512bw`.
#[target_feature(enable = "avx512f,avx512vl,avx512dq,avx512bw")]
pub(crate) unsafe fn poly_sub_avx512(a: &Poly, b: &Poly, out: &mut Poly) {
    // SAFETY: All `Poly` operands are 64-byte aligned with 256 `i32`s.
    unsafe {
        for i in (0..256).step_by(16) {
            let va = _mm512_load_si512(a.0.as_ptr().add(i).cast());
            let vb = _mm512_load_si512(b.0.as_ptr().add(i).cast());
            _mm512_store_si512(out.0.as_mut_ptr().add(i).cast(), _mm512_sub_epi32(va, vb));
        }
    }
}

/// In-place shift-only reduction modulo `q`.
///
/// # Safety
/// Caller must ensure CPU supports `avx512f`, `avx512vl`, `avx512dq`, and `avx512bw`.
#[target_feature(enable = "avx512f,avx512vl,avx512dq,avx512bw")]
pub(crate) unsafe fn reduce32_poly_avx512(p: &mut Poly) {
    // SAFETY: `Poly` is 64-byte aligned with 256 `i32`s.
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

/// In-place conditional addition of `q` mapping `(-q, q)` to `[0, q)`.
///
/// # Safety
/// Caller must ensure CPU supports `avx512f`, `avx512vl`, `avx512dq`, and `avx512bw`.
#[target_feature(enable = "avx512f,avx512vl,avx512dq,avx512bw")]
pub(crate) unsafe fn caddq_poly_avx512(p: &mut Poly) {
    // SAFETY: `Poly` is 64-byte aligned with 256 `i32`s.
    unsafe {
        let q = _mm512_set1_epi32(Q);
        let ptr = p.0.as_mut_ptr();
        for i in (0..256).step_by(16) {
            let v = _mm512_load_si512(ptr.add(i).cast());
            _mm512_store_si512(ptr.add(i).cast(), caddq_vec(v, q));
        }
    }
}

/// FIPS 204 Algorithm 35 (`Power2Round`) over all 256 coefficients.
///
/// # Safety
/// Caller must ensure CPU supports `avx512f`, `avx512vl`, `avx512dq`, and `avx512bw`.
#[target_feature(enable = "avx512f,avx512vl,avx512dq,avx512bw")]
pub(crate) unsafe fn power2round_avx512(a: &Poly, a1: &mut Poly, a0: &mut Poly) {
    // SAFETY: All `Poly` operands are 64-byte aligned with 256 `i32`s.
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
    // SAFETY: Caller guarantees AVX-512F/VL/DQ/BW.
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
    // SAFETY: Caller guarantees AVX-512F/VL/DQ/BW.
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

/// FIPS 204 Algorithm 36 (`Decompose`) for `gamma2 = (q - 1) / 32`.
///
/// # Safety
/// Caller must ensure CPU supports `avx512f`, `avx512vl`, `avx512dq`, and `avx512bw`.
#[target_feature(enable = "avx512f,avx512vl,avx512dq,avx512bw")]
pub(crate) unsafe fn decompose_32_avx512(a: &Poly, a1: &mut Poly, a0: &mut Poly) {
    // SAFETY: All `Poly` operands are 64-byte aligned with 256 `i32`s.
    unsafe {
        for i in (0..256).step_by(16) {
            let va = _mm512_load_si512(a.0.as_ptr().add(i).cast());
            let (r1, r0) = decompose_32_vec(va);
            _mm512_store_si512(a1.0.as_mut_ptr().add(i).cast(), r1);
            _mm512_store_si512(a0.0.as_mut_ptr().add(i).cast(), r0);
        }
    }
}

/// FIPS 204 Algorithm 36 (`Decompose`) for `gamma2 = (q - 1) / 88`.
///
/// # Safety
/// Caller must ensure CPU supports `avx512f`, `avx512vl`, `avx512dq`, and `avx512bw`.
#[target_feature(enable = "avx512f,avx512vl,avx512dq,avx512bw")]
pub(crate) unsafe fn decompose_88_avx512(a: &Poly, a1: &mut Poly, a0: &mut Poly) {
    // SAFETY: All `Poly` operands are 64-byte aligned with 256 `i32`s.
    unsafe {
        for i in (0..256).step_by(16) {
            let va = _mm512_load_si512(a.0.as_ptr().add(i).cast());
            let (r1, r0) = decompose_88_vec(va);
            _mm512_store_si512(a1.0.as_mut_ptr().add(i).cast(), r1);
            _mm512_store_si512(a0.0.as_mut_ptr().add(i).cast(), r0);
        }
    }
}

/// FIPS 204 `MakeHint` for `gamma2 = (q - 1) / 32`.
///
/// # Safety
/// Caller must ensure CPU supports `avx512f`, `avx512vl`, `avx512dq`, and `avx512bw`.
#[target_feature(enable = "avx512f,avx512vl,avx512dq,avx512bw")]
pub(crate) unsafe fn make_hint_32_avx512(
    a0: &Poly,
    a1: &Poly,
    out_indices: &mut [u8],
    written: usize,
) -> usize {
    // SAFETY: Target features match `make_hint_avx512`.
    unsafe { make_hint_avx512(a0, a1, GAMMA2_32, out_indices, written) }
}

/// FIPS 204 `MakeHint` for `gamma2 = (q - 1) / 88`.
///
/// # Safety
/// Caller must ensure CPU supports `avx512f`, `avx512vl`, `avx512dq`, and `avx512bw`.
#[target_feature(enable = "avx512f,avx512vl,avx512dq,avx512bw")]
pub(crate) unsafe fn make_hint_88_avx512(
    a0: &Poly,
    a1: &Poly,
    out_indices: &mut [u8],
    written: usize,
) -> usize {
    // SAFETY: Target features match `make_hint_avx512`.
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
    // SAFETY: All `Poly` operands are 64-byte aligned with 256 `i32`s; `out_indices[written]` is
    // bounds-checked against `cap = out_indices.len()`.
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

/// FIPS 204 `UseHint` for `gamma2 = (q - 1) / 32`.
///
/// Precondition: `hint_indices` must be strictly increasing (`hint_indices.windows(2).all(|w| w[0] < w[1])`).
///
/// # Safety
/// Caller must ensure CPU supports `avx512f`, `avx512vl`, `avx512dq`, and `avx512bw`.
#[target_feature(enable = "avx512f,avx512vl,avx512dq,avx512bw")]
pub(crate) unsafe fn use_hint_32_avx512(a: &Poly, hint_indices: &[u8], out: &mut Poly) {
    debug_assert!(hint_indices.windows(2).all(|w| w[0] < w[1]));
    // SAFETY: `a` and `out` are 64-byte aligned with 256 `i32`s; `idx >> 4 < 16` for all `u8`.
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

/// FIPS 204 `UseHint` for `gamma2 = (q - 1) / 88`.
///
/// Precondition: `hint_indices` must be strictly increasing (`hint_indices.windows(2).all(|w| w[0] < w[1])`).
///
/// # Safety
/// Caller must ensure CPU supports `avx512f`, `avx512vl`, `avx512dq`, and `avx512bw`.
#[target_feature(enable = "avx512f,avx512vl,avx512dq,avx512bw")]
pub(crate) unsafe fn use_hint_88_avx512(a: &Poly, hint_indices: &[u8], out: &mut Poly) {
    debug_assert!(hint_indices.windows(2).all(|w| w[0] < w[1]));
    // SAFETY: `a` and `out` are 64-byte aligned with 256 `i32`s; `idx >> 4 < 16` for all `u8`.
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

/// Branchless constant-time norm check: returns `true` iff any `|p[i]| >= bound` (including `i32::MIN`).
///
/// Panics if `bound < 1 || bound >= (1 << 30)`.
///
/// # Safety
/// Caller must ensure CPU supports `avx512f`, `avx512vl`, `avx512dq`, and `avx512bw`.
#[target_feature(enable = "avx512f,avx512vl,avx512dq,avx512bw")]
pub(crate) unsafe fn chknorm_avx512(p: &Poly, bound: i32) -> bool {
    assert!(bound >= 1 && bound < (1 << 30));
    // SAFETY: `p` is 64-byte aligned with 256 `i32`s.
    unsafe {
        let bm1 = _mm512_set1_epi32(bound - 1);
        let thresh = _mm512_set1_epi32(2 * bound - 1);
        let mut bad = 0u16;
        for i in (0..256).step_by(16) {
            let v = _mm512_load_si512(p.0.as_ptr().add(i).cast());
            bad |= _mm512_cmpge_epu32_mask(_mm512_add_epi32(v, bm1), thresh);
        }
        bad != 0
    }
}

/// AVX-512 uniform rejection sampling using `vpcompressd` (`_mm512_mask_compressstoreu_epi32`).
///
/// # Safety
/// Caller must ensure CPU supports `avx512f`, `avx512vl`, `avx512dq`, and `avx512bw`.
#[target_feature(enable = "avx512f,avx512vl,avx512dq,avx512bw")]
pub(crate) unsafe fn rej_uniform_avx512(
    out: &mut [i32; 256],
    mut filled: usize,
    buf: &[u8],
) -> usize {
    // SAFETY: Gather offsets are in `0..=45` (4-byte reads up to `pos + 49 <= pos + 52 <= len`).
    // `scratch` has length 272, and loop enters only with `filled < 256`, so compressstore writes
    // at most 16 elements starting at `filled <= 255` (max index 270 < 272).
    unsafe {
        let q = _mm512_set1_epi32(Q);
        let mask23 = _mm512_set1_epi32(0x7F_FFFF);
        let idx = _mm512_setr_epi32(
            0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 36, 39, 42, 45,
        );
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
///
/// # Safety
/// Caller must ensure CPU supports `avx512f`, `avx512vl`, `avx512dq`, and `avx512bw`.
#[target_feature(enable = "avx512f,avx512vl,avx512dq,avx512bw")]
pub(crate) unsafe fn rej_eta2_avx512(
    out: &mut [i32; 256],
    mut filled: usize,
    buf: &[u8],
) -> usize {
    // SAFETY: Loop guard `pos + 8 <= len` ensures 8-byte loads stay in bounds.
    // `filled < 256` ensures compressstore into `scratch[filled..]` writes within length 272.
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
        let shift = _mm512_setr_epi32(0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4);

        let mut pos = 0usize;
        let len = buf.len();
        while filled < 256 && pos + 8 <= len {
            let bytes = _mm_loadl_epi64(buf.as_ptr().add(pos).cast());
            let b32 = _mm512_cvtepu8_epi32(_mm_unpacklo_epi8(bytes, bytes)); // [b0,b0, b1,b1, ...]
            let nib = _mm512_and_si512(_mm512_srlv_epi32(b32, shift), m0f);
            let good = _mm512_cmplt_epi32_mask(nib, c15);
            let q = _mm512_srai_epi32::<10>(_mm512_mullo_epi32(nib, c205));
            let m = _mm512_sub_epi32(nib, _mm512_mullo_epi32(q, c5));
            let val = _mm512_sub_epi32(c2, m);
            _mm512_mask_compressstoreu_epi32(scratch.as_mut_ptr().add(filled).cast(), good, val);
            filled += good.count_ones() as usize;
            pos += 8;
        }
        let ret = if filled >= 256 {
            out.copy_from_slice(&scratch[..256]);
            256
        } else {
            out[..filled].copy_from_slice(&scratch[..filled]);
            crate::simd::scalar::rej_eta2(out, filled, &buf[pos..])
        };
        #[cfg(feature = "zeroize")]
        scratch.zeroize();
        ret
    }
}

/// AVX-512 bounded rejection sampling (`eta = 4`) using `vpcompressd`.
///
/// # Safety
/// Caller must ensure CPU supports `avx512f`, `avx512vl`, `avx512dq`, and `avx512bw`.
#[target_feature(enable = "avx512f,avx512vl,avx512dq,avx512bw")]
pub(crate) unsafe fn rej_eta4_avx512(
    out: &mut [i32; 256],
    mut filled: usize,
    buf: &[u8],
) -> usize {
    // SAFETY: Loop guard `pos + 8 <= len` ensures 8-byte loads stay in bounds.
    // `filled < 256` ensures compressstore into `scratch[filled..]` writes within length 272.
    unsafe {
        let mut scratch = [0i32; 272];
        if filled > 0 {
            scratch[..filled].copy_from_slice(&out[..filled]);
        }
        let c9 = _mm512_set1_epi32(9);
        let c4 = _mm512_set1_epi32(4);
        let m0f = _mm512_set1_epi32(0x0F);
        let shift = _mm512_setr_epi32(0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4);

        let mut pos = 0usize;
        let len = buf.len();
        while filled < 256 && pos + 8 <= len {
            let bytes = _mm_loadl_epi64(buf.as_ptr().add(pos).cast());
            let b32 = _mm512_cvtepu8_epi32(_mm_unpacklo_epi8(bytes, bytes));
            let nib = _mm512_and_si512(_mm512_srlv_epi32(b32, shift), m0f);
            let good = _mm512_cmplt_epi32_mask(nib, c9);
            let val = _mm512_sub_epi32(c4, nib);
            _mm512_mask_compressstoreu_epi32(scratch.as_mut_ptr().add(filled).cast(), good, val);
            filled += good.count_ones() as usize;
            pos += 8;
        }
        let ret = if filled >= 256 {
            out.copy_from_slice(&scratch[..256]);
            256
        } else {
            out[..filled].copy_from_slice(&scratch[..filled]);
            crate::simd::scalar::rej_eta4(out, filled, &buf[pos..])
        };
        #[cfg(feature = "zeroize")]
        scratch.zeroize();
        ret
    }
}

/// AVX-512 `pack_z18` (256 centered coeffs -> 576 bytes, 18 bits/coeff).
/// Constant-time, branchless, zero tail.
///
/// # Safety
/// Caller must ensure CPU supports `avx512f`, `avx512vl`, `avx512dq`, and `avx512bw`,
/// and that `out.len() == 576` (checked unconditionally via `assert_eq!`).
#[target_feature(enable = "avx512f,avx512vl,avx512dq,avx512bw")]
pub(crate) unsafe fn pack_z18_avx512(p: &Poly, out: &mut [u8]) {
    assert_eq!(out.len(), 576);
    // SAFETY: `p` is 64-byte aligned with 256 `i32`s. Each of 16 iterations writes 9 `u32`s
    // (36 bytes) at offset `i * 36` via mask `0x01FF`; max end offset is `15 * 36 + 36 = 576`.
    unsafe {
        let g1 = _mm512_set1_epi32(1 << 17);
        let idx_lo = _mm512_setr_epi32(0, 1, 3, 5, 7, 8, 10, 12, 14, 0, 0, 0, 0, 0, 0, 0);
        let shr_lo = _mm512_setr_epi32(0, 14, 10, 6, 2, 16, 12, 8, 4, 32, 32, 32, 32, 32, 32, 32);
        let idx_mid = _mm512_setr_epi32(1, 2, 4, 6, 8, 9, 11, 13, 15, 0, 0, 0, 0, 0, 0, 0);
        let shl_mid = _mm512_setr_epi32(18, 4, 8, 12, 16, 2, 6, 10, 14, 32, 32, 32, 32, 32, 32, 32);
        let idx_hi = _mm512_setr_epi32(0, 3, 5, 7, 0, 10, 12, 14, 0, 0, 0, 0, 0, 0, 0, 0);
        let shl_hi = _mm512_setr_epi32(32, 22, 26, 30, 32, 20, 24, 28, 32, 32, 32, 32, 32, 32, 32, 32);
        let pp = p.0.as_ptr();
        let op = out.as_mut_ptr();
        for i in 0..16 {
            let t = _mm512_sub_epi32(g1, _mm512_load_si512(pp.add(i * 16).cast()));
            let lo = _mm512_srlv_epi32(_mm512_permutexvar_epi32(idx_lo, t), shr_lo);
            let mid = _mm512_sllv_epi32(_mm512_permutexvar_epi32(idx_mid, t), shl_mid);
            let hi = _mm512_sllv_epi32(_mm512_permutexvar_epi32(idx_hi, t), shl_hi);
            let packed = _mm512_ternarylogic_epi32::<0xFE>(lo, mid, hi);
            _mm512_mask_storeu_epi32(op.add(i * 36).cast(), 0x01FF, packed);
        }
    }
}

/// AVX-512 `unpack_z18` (576 bytes -> 256 centered coeffs).
///
/// # Safety
/// Caller must ensure CPU supports `avx512f`, `avx512vl`, `avx512dq`, and `avx512bw`,
/// and that `bytes.len() == 576` (checked unconditionally via `assert_eq!`).
#[target_feature(enable = "avx512f,avx512vl,avx512dq,avx512bw")]
pub(crate) unsafe fn unpack_z18_avx512(bytes: &[u8], out: &mut Poly) {
    assert_eq!(bytes.len(), 576);
    // SAFETY: 15 full 16-coeff (36-byte) groups = 240 coeffs; max read at `i = 14`:
    // `14 * 36 + 33 + 4 = 541 <= 576`. `out` is 64-byte aligned with 256 `i32`s.
    unsafe {
        let g1 = _mm512_set1_epi32(1 << 17);
        let mask = _mm512_set1_epi32(0x3_FFFF);
        let sh = _mm512_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6, 0, 2, 4, 6, 0, 2, 4, 6);
        let idx = _mm512_setr_epi32(0, 2, 4, 6, 9, 11, 13, 15, 18, 20, 22, 24, 27, 29, 31, 33);
        let bp = bytes.as_ptr();
        let op = out.0.as_mut_ptr();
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

/// AVX-512 `pack_z20` (256 centered coeffs -> 640 bytes, 20 bits/coeff).
/// Constant-time, branchless, zero tail.
///
/// # Safety
/// Caller must ensure CPU supports `avx512f`, `avx512vl`, `avx512dq`, and `avx512bw`,
/// and that `out.len() == 640` (checked unconditionally via `assert_eq!`).
#[target_feature(enable = "avx512f,avx512vl,avx512dq,avx512bw")]
pub(crate) unsafe fn pack_z20_avx512(p: &Poly, out: &mut [u8]) {
    assert_eq!(out.len(), 640);
    // SAFETY: `p` is 64-byte aligned with 256 `i32`s. Each of 16 iterations writes 10 `u32`s
    // (40 bytes) at offset `i * 40` via mask `0x03FF`; max end offset is `15 * 40 + 40 = 640`.
    unsafe {
        let g1 = _mm512_set1_epi32(1 << 19);
        let idx_lo = _mm512_setr_epi32(0, 1, 3, 4, 6, 8, 9, 11, 12, 14, 0, 0, 0, 0, 0, 0);
        let shr_lo = _mm512_setr_epi32(0, 12, 4, 16, 8, 0, 12, 4, 16, 8, 32, 32, 32, 32, 32, 32);
        let idx_mid = _mm512_setr_epi32(1, 2, 4, 5, 7, 9, 10, 12, 13, 15, 0, 0, 0, 0, 0, 0);
        let shl_mid = _mm512_setr_epi32(20, 8, 16, 4, 12, 20, 8, 16, 4, 12, 32, 32, 32, 32, 32, 32);
        let idx_hi = _mm512_setr_epi32(0, 3, 0, 6, 0, 0, 11, 0, 14, 0, 0, 0, 0, 0, 0, 0);
        let shl_hi = _mm512_setr_epi32(32, 28, 32, 24, 32, 32, 28, 32, 24, 32, 32, 32, 32, 32, 32, 32);
        let pp = p.0.as_ptr();
        let op = out.as_mut_ptr();
        for i in 0..16 {
            let t = _mm512_sub_epi32(g1, _mm512_load_si512(pp.add(i * 16).cast()));
            let lo = _mm512_srlv_epi32(_mm512_permutexvar_epi32(idx_lo, t), shr_lo);
            let mid = _mm512_sllv_epi32(_mm512_permutexvar_epi32(idx_mid, t), shl_mid);
            let hi = _mm512_sllv_epi32(_mm512_permutexvar_epi32(idx_hi, t), shl_hi);
            let packed = _mm512_ternarylogic_epi32::<0xFE>(lo, mid, hi);
            _mm512_mask_storeu_epi32(op.add(i * 40).cast(), 0x03FF, packed);
        }
    }
}

/// AVX-512 `unpack_z20` (640 bytes -> 256 centered coeffs).
///
/// # Safety
/// Caller must ensure CPU supports `avx512f`, `avx512vl`, `avx512dq`, and `avx512bw`,
/// and that `bytes.len() == 640` (checked unconditionally via `assert_eq!`).
#[target_feature(enable = "avx512f,avx512vl,avx512dq,avx512bw")]
pub(crate) unsafe fn unpack_z20_avx512(bytes: &[u8], out: &mut Poly) {
    assert_eq!(bytes.len(), 640);
    // SAFETY: 15 full 16-coeff (40-byte) groups = 240 coeffs; max read at `i = 14`:
    // `14 * 40 + 37 + 4 = 601 <= 640`. `out` is 64-byte aligned with 256 `i32`s.
    unsafe {
        let g1 = _mm512_set1_epi32(1 << 19);
        let mask = _mm512_set1_epi32(0xF_FFFF);
        let sh = _mm512_setr_epi32(0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4);
        let idx = _mm512_setr_epi32(0, 2, 5, 7, 10, 12, 15, 17, 20, 22, 25, 27, 30, 32, 35, 37);
        let bp = bytes.as_ptr();
        let op = out.0.as_mut_ptr();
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
///
/// # Safety
/// Caller must ensure CPU supports `avx512f`, `avx512vl`, `avx512dq`, and `avx512bw`,
/// and that `out.len() == 128` (checked unconditionally via `assert_eq!`).
#[target_feature(enable = "avx512f,avx512vl,avx512dq,avx512bw")]
pub(crate) unsafe fn pack_w1_4_avx512(p: &Poly, out: &mut [u8]) {
    assert_eq!(out.len(), 128);
    // SAFETY: `p` is 64-byte aligned with 256 `i32`s; stores write 16 bytes at `i / 2` for
    // `i in (0..256).step_by(32)`, max end offset `112 + 16 = 128`.
    unsafe {
        let ptr = p.0.as_ptr();
        let ev_idx = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
        let od_idx = _mm512_setr_epi32(1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31);
        for i in (0..256).step_by(32) {
            let lo = _mm512_load_si512(ptr.add(i).cast()); // 16 coeffs
            let hi = _mm512_load_si512(ptr.add(i + 16).cast()); // 16 coeffs
            let ev = _mm512_permutex2var_epi32(lo, ev_idx, hi);
            let od = _mm512_permutex2var_epi32(lo, od_idx, hi);
            let packed32 = _mm512_or_si512(ev, _mm512_slli_epi32::<4>(od));
            _mm_storeu_si128(
                out.as_mut_ptr().add(i / 2).cast(),
                _mm512_cvtepi32_epi8(packed32),
            );
        }
    }
}

/// AVX-512 `pack_w1_6` (6 bits/coeff -> 192 bytes). Zero tail.
///
/// # Safety
/// Caller must ensure CPU supports `avx512f`, `avx512vl`, `avx512dq`, and `avx512bw`,
/// and that `out.len() == 192` (checked unconditionally via `assert_eq!`).
#[target_feature(enable = "avx512f,avx512vl,avx512dq,avx512bw")]
pub(crate) unsafe fn pack_w1_6_avx512(p: &Poly, out: &mut [u8]) {
    assert_eq!(out.len(), 192);
    // SAFETY: `p` is 64-byte aligned with 256 `i32`s. Each of 4 iterations reads 64 coeffs
    // (`4 * 16`) and writes 12 `u32`s (48 bytes) via mask `0x0FFF`; max end offset `3 * 48 + 48 = 192`.
    unsafe {
        let m1 = _mm512_set1_epi16(0x4001u16 as i16); // [1, 64]
        let m2 = _mm512_set1_epi32(0x1000_0001u32 as i32); // [1, 4096]
        let lo_idx = _mm512_setr_epi32(0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, 0, 0, 0, 0);
        let lo_shr = _mm512_setr_epi32(0, 8, 16, 0, 8, 16, 0, 8, 16, 0, 8, 16, 32, 32, 32, 32);
        let hi_idx = _mm512_setr_epi32(1, 2, 3, 5, 6, 7, 9, 10, 11, 13, 14, 15, 0, 0, 0, 0);
        let hi_shl = _mm512_setr_epi32(24, 16, 8, 24, 16, 8, 24, 16, 8, 24, 16, 8, 32, 32, 32, 32);
        let pp = p.0.as_ptr();
        let op = out.as_mut_ptr();
        for i in 0..4 {
            let b0 = _mm512_cvtepi32_epi8(_mm512_load_si512(pp.add(i * 64).cast()));
            let b1 = _mm512_cvtepi32_epi8(_mm512_load_si512(pp.add(i * 64 + 16).cast()));
            let b2 = _mm512_cvtepi32_epi8(_mm512_load_si512(pp.add(i * 64 + 32).cast()));
            let b3 = _mm512_cvtepi32_epi8(_mm512_load_si512(pp.add(i * 64 + 48).cast()));
            let y01 = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(b0), b1);
            let y23 = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(b2), b3);
            let z = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(y01), y23);
            let w16 = _mm512_maddubs_epi16(z, m1);
            let w32 = _mm512_madd_epi16(w16, m2);
            let lo = _mm512_srlv_epi32(_mm512_permutexvar_epi32(lo_idx, w32), lo_shr);
            let hi = _mm512_sllv_epi32(_mm512_permutexvar_epi32(hi_idx, w32), hi_shl);
            _mm512_mask_storeu_epi32(op.add(i * 48).cast(), 0x0FFF, _mm512_or_si512(lo, hi));
        }
    }
}

/// AVX-512 `unpack_t1_shiftl13` (320 bytes -> 256 coeffs shifted left by 13).
///
/// # Safety
/// Caller must ensure CPU supports `avx512f`, `avx512vl`, `avx512dq`, and `avx512bw`,
/// and that `bytes.len() == 320` (checked unconditionally via `assert_eq!`).
#[target_feature(enable = "avx512f,avx512vl,avx512dq,avx512bw")]
pub(crate) unsafe fn unpack_t1_shiftl13_avx512(bytes: &[u8], out: &mut Poly) {
    assert_eq!(bytes.len(), 320);
    // SAFETY: 15 full 16-coeff (20-byte) groups = 240 coeffs; max read at `i = 14`:
    // `14 * 20 + 18 + 4 = 302 <= 320`. `out` is 64-byte aligned with 256 `i32`s.
    unsafe {
        let mask10 = _mm512_set1_epi32(0x3FF);
        let sh = _mm512_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6, 0, 2, 4, 6, 0, 2, 4, 6);
        let idx = _mm512_setr_epi32(0, 1, 2, 3, 5, 6, 7, 8, 10, 11, 12, 13, 15, 16, 17, 18);
        let bp = bytes.as_ptr();
        let op = out.0.as_mut_ptr();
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
