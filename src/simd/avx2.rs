//! x86_64 AVX2 8-lane SIMD kernels matching `scalar` bit-for-bit.

use core::arch::x86_64::*;

use crate::poly::{
    F_MONT, F_MONT_QINV, F_STD, F_STD_QINV, GAMMA2_32, GAMMA2_88, Poly, Q, QINV, ZETAS, ZETAS_QINV,
};

#[cfg(feature = "zeroize")]
use zeroize::Zeroize;

#[repr(C, align(32))]
struct Align32<T>(T);

// Precomputed 32-byte-aligned broadcast twiddles for layers len = 128..8 (k = 1..32).
// Prevents LLVM from spilling hoisted `_mm256_set1_epi32` broadcasts to the stack in Win64 AVX2.
static Z_BCAST: Align32<[[i32; 8]; 32]> = {
    let mut out = [[0i32; 8]; 32];
    let mut k = 0;
    while k < 32 {
        out[k] = [ZETAS[k]; 8];
        k += 1;
    }
    Align32(out)
};

static ZQ_BCAST: Align32<[[i32; 8]; 32]> = {
    let mut out = [[0i32; 8]; 32];
    let mut k = 0;
    while k < 32 {
        out[k] = [ZETAS_QINV[k]; 8];
        k += 1;
    }
    Align32(out)
};

// Precomputed 32-byte-aligned twiddle tables in `.rodata` (zero stack construction in loops).
// For len = 4 and len = 2, even and odd 32-bit lanes within each 64-bit pair are identical.
static NTT_L4_Z: Align32<[[i32; 8]; 16]> = {
    let mut out = [[0i32; 8]; 16];
    let mut p = 0;
    while p < 16 {
        let k = 31 + 2 * p;
        let z0 = ZETAS[k + 1];
        let z1 = ZETAS[k + 2];
        out[p] = [z0, z0, z0, z0, z1, z1, z1, z1];
        p += 1;
    }
    Align32(out)
};

static NTT_L4_ZQ: Align32<[[i32; 8]; 16]> = {
    let mut out = [[0i32; 8]; 16];
    let mut p = 0;
    while p < 16 {
        let k = 31 + 2 * p;
        let z0 = ZETAS_QINV[k + 1];
        let z1 = ZETAS_QINV[k + 2];
        out[p] = [z0, z0, z0, z0, z1, z1, z1, z1];
        p += 1;
    }
    Align32(out)
};

static NTT_L2_Z: Align32<[[i32; 8]; 16]> = {
    let mut out = [[0i32; 8]; 16];
    let mut p = 0;
    while p < 16 {
        let k = 63 + 4 * p;
        let z0 = ZETAS[k + 1];
        let z1 = ZETAS[k + 2];
        let z2 = ZETAS[k + 3];
        let z3 = ZETAS[k + 4];
        out[p] = [z0, z0, z2, z2, z1, z1, z3, z3];
        p += 1;
    }
    Align32(out)
};

static NTT_L2_ZQ: Align32<[[i32; 8]; 16]> = {
    let mut out = [[0i32; 8]; 16];
    let mut p = 0;
    while p < 16 {
        let k = 63 + 4 * p;
        let z0 = ZETAS_QINV[k + 1];
        let z1 = ZETAS_QINV[k + 2];
        let z2 = ZETAS_QINV[k + 3];
        let z3 = ZETAS_QINV[k + 4];
        out[p] = [z0, z0, z2, z2, z1, z1, z3, z3];
        p += 1;
    }
    Align32(out)
};

static NTT_L1_Z: Align32<[[i32; 8]; 16]> = {
    let mut out = [[0i32; 8]; 16];
    let mut p = 0;
    while p < 16 {
        let k = 127 + 8 * p;
        let z0 = ZETAS[k + 1];
        let z1 = ZETAS[k + 2];
        let z2 = ZETAS[k + 3];
        let z3 = ZETAS[k + 4];
        let z4 = ZETAS[k + 5];
        let z5 = ZETAS[k + 6];
        let z6 = ZETAS[k + 7];
        let z7 = ZETAS[k + 8];
        out[p] = [z0, z1, z4, z5, z2, z3, z6, z7];
        p += 1;
    }
    Align32(out)
};

static NTT_L1_Z_ODD: Align32<[[i32; 8]; 16]> = {
    let mut out = [[0i32; 8]; 16];
    let mut p = 0;
    while p < 16 {
        let k = 127 + 8 * p;
        let z1 = ZETAS[k + 2];
        let z3 = ZETAS[k + 4];
        let z5 = ZETAS[k + 6];
        let z7 = ZETAS[k + 8];
        out[p] = [z1, z1, z5, z5, z3, z3, z7, z7];
        p += 1;
    }
    Align32(out)
};

static NTT_L1_ZQ: Align32<[[i32; 8]; 16]> = {
    let mut out = [[0i32; 8]; 16];
    let mut p = 0;
    while p < 16 {
        let k = 127 + 8 * p;
        let z0 = ZETAS_QINV[k + 1];
        let z1 = ZETAS_QINV[k + 2];
        let z2 = ZETAS_QINV[k + 3];
        let z3 = ZETAS_QINV[k + 4];
        let z4 = ZETAS_QINV[k + 5];
        let z5 = ZETAS_QINV[k + 6];
        let z6 = ZETAS_QINV[k + 7];
        let z7 = ZETAS_QINV[k + 8];
        out[p] = [z0, z1, z4, z5, z2, z3, z6, z7];
        p += 1;
    }
    Align32(out)
};

static INV_L1_Z: Align32<[[i32; 8]; 16]> = {
    let mut out = [[0i32; 8]; 16];
    let mut p = 0;
    while p < 16 {
        let k = 256 - 8 * p;
        let z0 = ZETAS[k - 1];
        let z1 = ZETAS[k - 2];
        let z2 = ZETAS[k - 3];
        let z3 = ZETAS[k - 4];
        let z4 = ZETAS[k - 5];
        let z5 = ZETAS[k - 6];
        let z6 = ZETAS[k - 7];
        let z7 = ZETAS[k - 8];
        out[p] = [z0, z1, z4, z5, z2, z3, z6, z7];
        p += 1;
    }
    Align32(out)
};

static INV_L1_Z_ODD: Align32<[[i32; 8]; 16]> = {
    let mut out = [[0i32; 8]; 16];
    let mut p = 0;
    while p < 16 {
        let k = 256 - 8 * p;
        let z1 = ZETAS[k - 2];
        let z3 = ZETAS[k - 4];
        let z5 = ZETAS[k - 6];
        let z7 = ZETAS[k - 8];
        out[p] = [z1, z1, z5, z5, z3, z3, z7, z7];
        p += 1;
    }
    Align32(out)
};

static INV_L1_ZQ: Align32<[[i32; 8]; 16]> = {
    let mut out = [[0i32; 8]; 16];
    let mut p = 0;
    while p < 16 {
        let k = 256 - 8 * p;
        let z0 = ZETAS_QINV[k - 1];
        let z1 = ZETAS_QINV[k - 2];
        let z2 = ZETAS_QINV[k - 3];
        let z3 = ZETAS_QINV[k - 4];
        let z4 = ZETAS_QINV[k - 5];
        let z5 = ZETAS_QINV[k - 6];
        let z6 = ZETAS_QINV[k - 7];
        let z7 = ZETAS_QINV[k - 8];
        out[p] = [z0, z1, z4, z5, z2, z3, z6, z7];
        p += 1;
    }
    Align32(out)
};

static INV_L2_Z: Align32<[[i32; 8]; 16]> = {
    let mut out = [[0i32; 8]; 16];
    let mut p = 0;
    while p < 16 {
        let k = 128 - 4 * p;
        let z0 = ZETAS[k - 1];
        let z1 = ZETAS[k - 2];
        let z2 = ZETAS[k - 3];
        let z3 = ZETAS[k - 4];
        out[p] = [z0, z0, z2, z2, z1, z1, z3, z3];
        p += 1;
    }
    Align32(out)
};

static INV_L2_ZQ: Align32<[[i32; 8]; 16]> = {
    let mut out = [[0i32; 8]; 16];
    let mut p = 0;
    while p < 16 {
        let k = 128 - 4 * p;
        let z0 = ZETAS_QINV[k - 1];
        let z1 = ZETAS_QINV[k - 2];
        let z2 = ZETAS_QINV[k - 3];
        let z3 = ZETAS_QINV[k - 4];
        out[p] = [z0, z0, z2, z2, z1, z1, z3, z3];
        p += 1;
    }
    Align32(out)
};

static INV_L4_Z: Align32<[[i32; 8]; 16]> = {
    let mut out = [[0i32; 8]; 16];
    let mut p = 0;
    while p < 16 {
        let k = 64 - 2 * p;
        let z0 = ZETAS[k - 1];
        let z1 = ZETAS[k - 2];
        out[p] = [z0, z0, z0, z0, z1, z1, z1, z1];
        p += 1;
    }
    Align32(out)
};

static INV_L4_ZQ: Align32<[[i32; 8]; 16]> = {
    let mut out = [[0i32; 8]; 16];
    let mut p = 0;
    while p < 16 {
        let k = 64 - 2 * p;
        let z0 = ZETAS_QINV[k - 1];
        let z1 = ZETAS_QINV[k - 2];
        out[p] = [z0, z0, z0, z0, z1, z1, z1, z1];
        p += 1;
    }
    Align32(out)
};

// 8-bit acceptance mask -> 8-byte PSHUFB shuffle indices for compacting up to 8 valid i8 lanes.
#[repr(C, align(32))]
struct Align32U64([u64; 256]);

static REJ_LUT_8: Align32U64 = {
    let mut lut = [0u64; 256];
    let mut m = 0usize;
    while m < 256 {
        let mut entry = 0x8080_8080_8080_8080u64;
        let mut dst = 0usize;
        let mut bit = 0usize;
        while bit < 8 {
            if (m & (1 << bit)) != 0 {
                let shift = dst * 8;
                entry &= !(0xFFu64 << shift);
                entry |= (bit as u64) << shift;
                dst += 1;
            }
            bit += 1;
        }
        lut[m] = entry;
        m += 1;
    }
    Align32U64(lut)
};

// 4-bit acceptance mask -> 16-byte PSHUFB shuffle mask for compacting up to 4 valid i32 lanes.
#[repr(C, align(16))]
struct Align16U8([[u8; 16]; 16]);

static REJ_UNIFORM_LUT_4: Align16U8 = {
    let mut lut = [[0x80u8; 16]; 16];
    let mut m = 0usize;
    while m < 16 {
        let mut dst = 0usize;
        let mut bit = 0usize;
        while bit < 4 {
            if (m & (1 << bit)) != 0 {
                let s = (bit * 4) as u8;
                lut[m][dst * 4] = s;
                lut[m][dst * 4 + 1] = s + 1;
                lut[m][dst * 4 + 2] = s + 2;
                lut[m][dst * 4 + 3] = s + 3;
                dst += 1;
            }
            bit += 1;
        }
        m += 1;
    }
    Align16U8(lut)
};

/// Seiler Montgomery multiply `a * z * R^-1 mod q` with precomputed `z_qinv = z * QINV mod 2^32`.
/// Computes `t = a * z_qinv` in parallel with `a * z`, avoiding the 3-multiply serial dependency chain.
/// Requires `z_even` and `z_odd` to hold the same twiddle in lanes `(0,2,4,6)` and `(1,3,5,7)` respectively.
#[inline(always)]
unsafe fn fqmul_split_vec(
    a: __m256i,
    z_even: __m256i,
    z_odd: __m256i,
    z_qinv: __m256i,
    q: __m256i,
) -> __m256i {
    // SAFETY: Caller has enabled `avx2` target feature.
    unsafe {
        let t = _mm256_mullo_epi32(a, z_qinv);
        let ab_even = _mm256_mul_epi32(a, z_even);
        let a_odd = _mm256_srli_epi64::<32>(a);
        let tq_even = _mm256_mul_epi32(t, q);
        let ab_odd = _mm256_mul_epi32(a_odd, z_odd);
        let t_odd = _mm256_srli_epi64::<32>(t);
        let tq_odd = _mm256_mul_epi32(t_odd, q);
        let r_even = _mm256_srli_epi64::<32>(_mm256_sub_epi64(ab_even, tq_even));
        let r_odd = _mm256_sub_epi64(ab_odd, tq_odd);
        _mm256_blend_epi32::<0xAA>(r_even, r_odd)
    }
}

/// Montgomery multiply when even and odd lanes share the same twiddle (`len >= 2`).
#[inline(always)]
unsafe fn fqmul_same_vec(a: __m256i, z: __m256i, z_qinv: __m256i, q: __m256i) -> __m256i {
    // SAFETY: Caller has enabled `avx2` target feature.
    unsafe { fqmul_split_vec(a, z, z, z_qinv, q) }
}

/// Montgomery reduce 8 x i64 (split into `even` lanes 0,2,4,6 and `odd` lanes 1,3,5,7).
#[inline(always)]
unsafe fn mont_reduce_pair(even: __m256i, odd: __m256i, q: __m256i, qinv: __m256i) -> __m256i {
    // SAFETY: Caller has enabled `avx2` target feature.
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
    // SAFETY: Caller has enabled `avx2` target feature.
    unsafe {
        let t = _mm256_srai_epi32::<23>(_mm256_add_epi32(a, c_round));
        _mm256_sub_epi32(a, _mm256_mullo_epi32(t, q))
    }
}

#[inline(always)]
unsafe fn caddq_vec(a: __m256i, q: __m256i) -> __m256i {
    // SAFETY: Caller has enabled `avx2` target feature.
    unsafe {
        let mask = _mm256_srai_epi32::<31>(a);
        _mm256_add_epi32(a, _mm256_and_si256(mask, q))
    }
}

#[inline(always)]
unsafe fn ct_btf_same(
    a: &mut __m256i,
    b: &mut __m256i,
    z: __m256i,
    zq: __m256i,
    q: __m256i,
) {
    // SAFETY: Caller has enabled `avx2` target feature.
    unsafe {
        let t = fqmul_same_vec(*b, z, zq, q);
        *b = _mm256_sub_epi32(*a, t);
        *a = _mm256_add_epi32(*a, t);
    }
}

#[inline(always)]
unsafe fn gs_btf_same(
    a: &mut __m256i,
    b: &mut __m256i,
    z: __m256i,
    zq: __m256i,
    q: __m256i,
) {
    // SAFETY: Caller has enabled `avx2` target feature.
    unsafe {
        let t = *a;
        *a = _mm256_add_epi32(t, *b);
        *b = fqmul_same_vec(_mm256_sub_epi32(*b, t), z, zq, q);
    }
}

/// Forward NTT (FIPS 204 Algorithm 41), register-resident fused 3+5 layers,
/// exact coefficient order and arithmetic matching `scalar::ntt`.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn ntt_avx2(p: &mut Poly) {
    // SAFETY: Function requires `avx2`. `Poly` is 64-byte aligned (32-byte aligned) and has 256 `i32`s.
    // All static twiddle tables are `Align32` and indexed strictly within bounds (`b < 8`, `2*b+1 < 16`).
    unsafe {
        let q = _mm256_set1_epi32(Q);
        let ptr = p.0.as_mut_ptr();

        // Pass 1: Fuse layers len = 128, 64, 32 in 8-register stride-4 blocks (4 iterations).
        for j in 0..4usize {
            let off = j * 8;
            let mut r0 = _mm256_load_si256(ptr.add(off).cast());
            let mut r1 = _mm256_load_si256(ptr.add(off + 32).cast());
            let mut r2 = _mm256_load_si256(ptr.add(off + 64).cast());
            let mut r3 = _mm256_load_si256(ptr.add(off + 96).cast());
            let mut r4 = _mm256_load_si256(ptr.add(off + 128).cast());
            let mut r5 = _mm256_load_si256(ptr.add(off + 160).cast());
            let mut r6 = _mm256_load_si256(ptr.add(off + 192).cast());
            let mut r7 = _mm256_load_si256(ptr.add(off + 224).cast());

            // len = 128
            {
                let z = _mm256_load_si256(Z_BCAST.0[1].as_ptr().cast());
                let zq = _mm256_load_si256(ZQ_BCAST.0[1].as_ptr().cast());
                ct_btf_same(&mut r0, &mut r4, z, zq, q);
                ct_btf_same(&mut r1, &mut r5, z, zq, q);
                ct_btf_same(&mut r2, &mut r6, z, zq, q);
                ct_btf_same(&mut r3, &mut r7, z, zq, q);
            }

            // len = 64
            {
                let z = _mm256_load_si256(Z_BCAST.0[2].as_ptr().cast());
                let zq = _mm256_load_si256(ZQ_BCAST.0[2].as_ptr().cast());
                ct_btf_same(&mut r0, &mut r2, z, zq, q);
                ct_btf_same(&mut r1, &mut r3, z, zq, q);

                let z = _mm256_load_si256(Z_BCAST.0[3].as_ptr().cast());
                let zq = _mm256_load_si256(ZQ_BCAST.0[3].as_ptr().cast());
                ct_btf_same(&mut r4, &mut r6, z, zq, q);
                ct_btf_same(&mut r5, &mut r7, z, zq, q);
            }

            // len = 32
            ct_btf_same(
                &mut r0,
                &mut r1,
                _mm256_load_si256(Z_BCAST.0[4].as_ptr().cast()),
                _mm256_load_si256(ZQ_BCAST.0[4].as_ptr().cast()),
                q,
            );
            ct_btf_same(
                &mut r2,
                &mut r3,
                _mm256_load_si256(Z_BCAST.0[5].as_ptr().cast()),
                _mm256_load_si256(ZQ_BCAST.0[5].as_ptr().cast()),
                q,
            );
            ct_btf_same(
                &mut r4,
                &mut r5,
                _mm256_load_si256(Z_BCAST.0[6].as_ptr().cast()),
                _mm256_load_si256(ZQ_BCAST.0[6].as_ptr().cast()),
                q,
            );
            ct_btf_same(
                &mut r6,
                &mut r7,
                _mm256_load_si256(Z_BCAST.0[7].as_ptr().cast()),
                _mm256_load_si256(ZQ_BCAST.0[7].as_ptr().cast()),
                q,
            );

            _mm256_store_si256(ptr.add(off).cast(), r0);
            _mm256_store_si256(ptr.add(off + 32).cast(), r1);
            _mm256_store_si256(ptr.add(off + 64).cast(), r2);
            _mm256_store_si256(ptr.add(off + 96).cast(), r3);
            _mm256_store_si256(ptr.add(off + 128).cast(), r4);
            _mm256_store_si256(ptr.add(off + 160).cast(), r5);
            _mm256_store_si256(ptr.add(off + 192).cast(), r6);
            _mm256_store_si256(ptr.add(off + 224).cast(), r7);
        }

        // Pass 2: Fuse layers len = 16, 8, 4, 2, 1 + reduce32 in 4-register contiguous blocks (8 blocks).
        let c_round = _mm256_set1_epi32(1 << 22);
        for b in 0..8usize {
            let off = b * 32;
            let p2 = b * 2;
            let mut v0 = _mm256_load_si256(ptr.add(off).cast());
            let mut v1 = _mm256_load_si256(ptr.add(off + 8).cast());
            let mut v2 = _mm256_load_si256(ptr.add(off + 16).cast());
            let mut v3 = _mm256_load_si256(ptr.add(off + 24).cast());

            // len = 16
            let z16 = _mm256_load_si256(Z_BCAST.0[8 + b].as_ptr().cast());
            let zq16 = _mm256_load_si256(ZQ_BCAST.0[8 + b].as_ptr().cast());
            ct_btf_same(&mut v0, &mut v2, z16, zq16, q);
            ct_btf_same(&mut v1, &mut v3, z16, zq16, q);

            // len = 8
            ct_btf_same(
                &mut v0,
                &mut v1,
                _mm256_load_si256(Z_BCAST.0[16 + p2].as_ptr().cast()),
                _mm256_load_si256(ZQ_BCAST.0[16 + p2].as_ptr().cast()),
                q,
            );
            ct_btf_same(
                &mut v2,
                &mut v3,
                _mm256_load_si256(Z_BCAST.0[17 + p2].as_ptr().cast()),
                _mm256_load_si256(ZQ_BCAST.0[17 + p2].as_ptr().cast()),
                q,
            );

            // len = 4
            {
                let z = _mm256_load_si256(NTT_L4_Z.0[p2].as_ptr().cast());
                let zq = _mm256_load_si256(NTT_L4_ZQ.0[p2].as_ptr().cast());
                let a = _mm256_permute2x128_si256::<0x20>(v0, v1);
                let bb = _mm256_permute2x128_si256::<0x31>(v0, v1);
                let t = fqmul_same_vec(bb, z, zq, q);
                let a2 = _mm256_add_epi32(a, t);
                let b2 = _mm256_sub_epi32(a, t);
                v0 = _mm256_permute2x128_si256::<0x20>(a2, b2);
                v1 = _mm256_permute2x128_si256::<0x31>(a2, b2);

                let z = _mm256_load_si256(NTT_L4_Z.0[p2 + 1].as_ptr().cast());
                let zq = _mm256_load_si256(NTT_L4_ZQ.0[p2 + 1].as_ptr().cast());
                let a = _mm256_permute2x128_si256::<0x20>(v2, v3);
                let bb = _mm256_permute2x128_si256::<0x31>(v2, v3);
                let t = fqmul_same_vec(bb, z, zq, q);
                let a2 = _mm256_add_epi32(a, t);
                let b2 = _mm256_sub_epi32(a, t);
                v2 = _mm256_permute2x128_si256::<0x20>(a2, b2);
                v3 = _mm256_permute2x128_si256::<0x31>(a2, b2);
            }

            // len = 2
            {
                let z = _mm256_load_si256(NTT_L2_Z.0[p2].as_ptr().cast());
                let zq = _mm256_load_si256(NTT_L2_ZQ.0[p2].as_ptr().cast());
                let a = _mm256_unpacklo_epi64(v0, v1);
                let bb = _mm256_unpackhi_epi64(v0, v1);
                let t = fqmul_same_vec(bb, z, zq, q);
                let a2 = _mm256_add_epi32(a, t);
                let b2 = _mm256_sub_epi32(a, t);
                v0 = _mm256_unpacklo_epi64(a2, b2);
                v1 = _mm256_unpackhi_epi64(a2, b2);

                let z = _mm256_load_si256(NTT_L2_Z.0[p2 + 1].as_ptr().cast());
                let zq = _mm256_load_si256(NTT_L2_ZQ.0[p2 + 1].as_ptr().cast());
                let a = _mm256_unpacklo_epi64(v2, v3);
                let bb = _mm256_unpackhi_epi64(v2, v3);
                let t = fqmul_same_vec(bb, z, zq, q);
                let a2 = _mm256_add_epi32(a, t);
                let b2 = _mm256_sub_epi32(a, t);
                v2 = _mm256_unpacklo_epi64(a2, b2);
                v3 = _mm256_unpackhi_epi64(a2, b2);
            }

            // len = 1
            {
                let z = _mm256_load_si256(NTT_L1_Z.0[p2].as_ptr().cast());
                let zo = _mm256_load_si256(NTT_L1_Z_ODD.0[p2].as_ptr().cast());
                let zq = _mm256_load_si256(NTT_L1_ZQ.0[p2].as_ptr().cast());
                let a = _mm256_castps_si256(_mm256_shuffle_ps::<0x88>(
                    _mm256_castsi256_ps(v0),
                    _mm256_castsi256_ps(v1),
                ));
                let bb = _mm256_castps_si256(_mm256_shuffle_ps::<0xDD>(
                    _mm256_castsi256_ps(v0),
                    _mm256_castsi256_ps(v1),
                ));
                let t = fqmul_split_vec(bb, z, zo, zq, q);
                let a2 = _mm256_add_epi32(a, t);
                let b2 = _mm256_sub_epi32(a, t);
                v0 = _mm256_unpacklo_epi32(a2, b2);
                v1 = _mm256_unpackhi_epi32(a2, b2);

                let z = _mm256_load_si256(NTT_L1_Z.0[p2 + 1].as_ptr().cast());
                let zo = _mm256_load_si256(NTT_L1_Z_ODD.0[p2 + 1].as_ptr().cast());
                let zq = _mm256_load_si256(NTT_L1_ZQ.0[p2 + 1].as_ptr().cast());
                let a = _mm256_castps_si256(_mm256_shuffle_ps::<0x88>(
                    _mm256_castsi256_ps(v2),
                    _mm256_castsi256_ps(v3),
                ));
                let bb = _mm256_castps_si256(_mm256_shuffle_ps::<0xDD>(
                    _mm256_castsi256_ps(v2),
                    _mm256_castsi256_ps(v3),
                ));
                let t = fqmul_split_vec(bb, z, zo, zq, q);
                let a2 = _mm256_add_epi32(a, t);
                let b2 = _mm256_sub_epi32(a, t);
                v2 = _mm256_unpacklo_epi32(a2, b2);
                v3 = _mm256_unpackhi_epi32(a2, b2);
            }

            _mm256_store_si256(ptr.add(off).cast(), reduce32_vec(v0, q, c_round));
            _mm256_store_si256(ptr.add(off + 8).cast(), reduce32_vec(v1, q, c_round));
            _mm256_store_si256(ptr.add(off + 16).cast(), reduce32_vec(v2, q, c_round));
            _mm256_store_si256(ptr.add(off + 24).cast(), reduce32_vec(v3, q, c_round));
        }
    }
}

#[target_feature(enable = "avx2")]
pub(crate) unsafe fn inv_ntt_tomont_avx2(p: &mut Poly) {
    // SAFETY: Function requires `avx2`.
    unsafe { inv_ntt_scaled_avx2(p, F_MONT, F_MONT_QINV) };
}

#[target_feature(enable = "avx2")]
pub(crate) unsafe fn inv_ntt_std_avx2(p: &mut Poly) {
    // SAFETY: Function requires `avx2`.
    unsafe { inv_ntt_scaled_avx2(p, F_STD, F_STD_QINV) };
}

/// Inverse NTT (register-resident fused 5+3 layers + fused final scaling),
/// matching `scalar::inv_ntt_scaled` bit-for-bit.
#[target_feature(enable = "avx2")]
unsafe fn inv_ntt_scaled_avx2(p: &mut Poly, f: i32, f_qinv: i32) {
    // SAFETY: Function requires `avx2`. `Poly` is 64-byte aligned (32-byte aligned) and has 256 `i32`s.
    // All static twiddle tables are `Align32` and indexed strictly within bounds (`b < 8`, `2*b+1 < 16`).
    unsafe {
        let q = _mm256_set1_epi32(Q);
        let ptr = p.0.as_mut_ptr();

        // Pass 1: Fuse layers len = 1, 2, 4, 8, 16 in 4-register contiguous blocks (8 blocks).
        for b in 0..8usize {
            let off = b * 32;
            let p2 = b * 2;
            let mut v0 = _mm256_load_si256(ptr.add(off).cast());
            let mut v1 = _mm256_load_si256(ptr.add(off + 8).cast());
            let mut v2 = _mm256_load_si256(ptr.add(off + 16).cast());
            let mut v3 = _mm256_load_si256(ptr.add(off + 24).cast());

            // len = 1
            {
                let z = _mm256_load_si256(INV_L1_Z.0[p2].as_ptr().cast());
                let zo = _mm256_load_si256(INV_L1_Z_ODD.0[p2].as_ptr().cast());
                let zq = _mm256_load_si256(INV_L1_ZQ.0[p2].as_ptr().cast());
                let a = _mm256_castps_si256(_mm256_shuffle_ps::<0x88>(
                    _mm256_castsi256_ps(v0),
                    _mm256_castsi256_ps(v1),
                ));
                let bb = _mm256_castps_si256(_mm256_shuffle_ps::<0xDD>(
                    _mm256_castsi256_ps(v0),
                    _mm256_castsi256_ps(v1),
                ));
                let a2 = _mm256_add_epi32(a, bb);
                let b2 = fqmul_split_vec(_mm256_sub_epi32(bb, a), z, zo, zq, q);
                v0 = _mm256_unpacklo_epi32(a2, b2);
                v1 = _mm256_unpackhi_epi32(a2, b2);

                let z = _mm256_load_si256(INV_L1_Z.0[p2 + 1].as_ptr().cast());
                let zo = _mm256_load_si256(INV_L1_Z_ODD.0[p2 + 1].as_ptr().cast());
                let zq = _mm256_load_si256(INV_L1_ZQ.0[p2 + 1].as_ptr().cast());
                let a = _mm256_castps_si256(_mm256_shuffle_ps::<0x88>(
                    _mm256_castsi256_ps(v2),
                    _mm256_castsi256_ps(v3),
                ));
                let bb = _mm256_castps_si256(_mm256_shuffle_ps::<0xDD>(
                    _mm256_castsi256_ps(v2),
                    _mm256_castsi256_ps(v3),
                ));
                let a2 = _mm256_add_epi32(a, bb);
                let b2 = fqmul_split_vec(_mm256_sub_epi32(bb, a), z, zo, zq, q);
                v2 = _mm256_unpacklo_epi32(a2, b2);
                v3 = _mm256_unpackhi_epi32(a2, b2);
            }

            // len = 2
            {
                let z = _mm256_load_si256(INV_L2_Z.0[p2].as_ptr().cast());
                let zq = _mm256_load_si256(INV_L2_ZQ.0[p2].as_ptr().cast());
                let a = _mm256_unpacklo_epi64(v0, v1);
                let bb = _mm256_unpackhi_epi64(v0, v1);
                let a2 = _mm256_add_epi32(a, bb);
                let b2 = fqmul_same_vec(_mm256_sub_epi32(bb, a), z, zq, q);
                v0 = _mm256_unpacklo_epi64(a2, b2);
                v1 = _mm256_unpackhi_epi64(a2, b2);

                let z = _mm256_load_si256(INV_L2_Z.0[p2 + 1].as_ptr().cast());
                let zq = _mm256_load_si256(INV_L2_ZQ.0[p2 + 1].as_ptr().cast());
                let a = _mm256_unpacklo_epi64(v2, v3);
                let bb = _mm256_unpackhi_epi64(v2, v3);
                let a2 = _mm256_add_epi32(a, bb);
                let b2 = fqmul_same_vec(_mm256_sub_epi32(bb, a), z, zq, q);
                v2 = _mm256_unpacklo_epi64(a2, b2);
                v3 = _mm256_unpackhi_epi64(a2, b2);
            }

            // len = 4
            {
                let z = _mm256_load_si256(INV_L4_Z.0[p2].as_ptr().cast());
                let zq = _mm256_load_si256(INV_L4_ZQ.0[p2].as_ptr().cast());
                let a = _mm256_permute2x128_si256::<0x20>(v0, v1);
                let bb = _mm256_permute2x128_si256::<0x31>(v0, v1);
                let a2 = _mm256_add_epi32(a, bb);
                let b2 = fqmul_same_vec(_mm256_sub_epi32(bb, a), z, zq, q);
                v0 = _mm256_permute2x128_si256::<0x20>(a2, b2);
                v1 = _mm256_permute2x128_si256::<0x31>(a2, b2);

                let z = _mm256_load_si256(INV_L4_Z.0[p2 + 1].as_ptr().cast());
                let zq = _mm256_load_si256(INV_L4_ZQ.0[p2 + 1].as_ptr().cast());
                let a = _mm256_permute2x128_si256::<0x20>(v2, v3);
                let bb = _mm256_permute2x128_si256::<0x31>(v2, v3);
                let a2 = _mm256_add_epi32(a, bb);
                let b2 = fqmul_same_vec(_mm256_sub_epi32(bb, a), z, zq, q);
                v2 = _mm256_permute2x128_si256::<0x20>(a2, b2);
                v3 = _mm256_permute2x128_si256::<0x31>(a2, b2);
            }

            // len = 8
            gs_btf_same(
                &mut v0,
                &mut v1,
                _mm256_load_si256(Z_BCAST.0[31 - p2].as_ptr().cast()),
                _mm256_load_si256(ZQ_BCAST.0[31 - p2].as_ptr().cast()),
                q,
            );
            gs_btf_same(
                &mut v2,
                &mut v3,
                _mm256_load_si256(Z_BCAST.0[30 - p2].as_ptr().cast()),
                _mm256_load_si256(ZQ_BCAST.0[30 - p2].as_ptr().cast()),
                q,
            );

            // len = 16
            let z16 = _mm256_load_si256(Z_BCAST.0[15 - b].as_ptr().cast());
            let zq16 = _mm256_load_si256(ZQ_BCAST.0[15 - b].as_ptr().cast());
            gs_btf_same(&mut v0, &mut v2, z16, zq16, q);
            gs_btf_same(&mut v1, &mut v3, z16, zq16, q);

            _mm256_store_si256(ptr.add(off).cast(), v0);
            _mm256_store_si256(ptr.add(off + 8).cast(), v1);
            _mm256_store_si256(ptr.add(off + 16).cast(), v2);
            _mm256_store_si256(ptr.add(off + 24).cast(), v3);
        }

        // Pass 2: Fuse layers len = 32, 64, 128 + final scaling in 8-register stride-4 blocks.
        let fv = _mm256_set1_epi32(f);
        let fqv = _mm256_set1_epi32(f_qinv);

        for j in 0..4usize {
            let off = j * 8;
            let mut r0 = _mm256_load_si256(ptr.add(off).cast());
            let mut r1 = _mm256_load_si256(ptr.add(off + 32).cast());
            let mut r2 = _mm256_load_si256(ptr.add(off + 64).cast());
            let mut r3 = _mm256_load_si256(ptr.add(off + 96).cast());
            let mut r4 = _mm256_load_si256(ptr.add(off + 128).cast());
            let mut r5 = _mm256_load_si256(ptr.add(off + 160).cast());
            let mut r6 = _mm256_load_si256(ptr.add(off + 192).cast());
            let mut r7 = _mm256_load_si256(ptr.add(off + 224).cast());

            // len = 32
            gs_btf_same(
                &mut r0,
                &mut r1,
                _mm256_load_si256(Z_BCAST.0[7].as_ptr().cast()),
                _mm256_load_si256(ZQ_BCAST.0[7].as_ptr().cast()),
                q,
            );
            gs_btf_same(
                &mut r2,
                &mut r3,
                _mm256_load_si256(Z_BCAST.0[6].as_ptr().cast()),
                _mm256_load_si256(ZQ_BCAST.0[6].as_ptr().cast()),
                q,
            );
            gs_btf_same(
                &mut r4,
                &mut r5,
                _mm256_load_si256(Z_BCAST.0[5].as_ptr().cast()),
                _mm256_load_si256(ZQ_BCAST.0[5].as_ptr().cast()),
                q,
            );
            gs_btf_same(
                &mut r6,
                &mut r7,
                _mm256_load_si256(Z_BCAST.0[4].as_ptr().cast()),
                _mm256_load_si256(ZQ_BCAST.0[4].as_ptr().cast()),
                q,
            );

            // len = 64
            {
                let z = _mm256_load_si256(Z_BCAST.0[3].as_ptr().cast());
                let zq = _mm256_load_si256(ZQ_BCAST.0[3].as_ptr().cast());
                gs_btf_same(&mut r0, &mut r2, z, zq, q);
                gs_btf_same(&mut r1, &mut r3, z, zq, q);

                let z = _mm256_load_si256(Z_BCAST.0[2].as_ptr().cast());
                let zq = _mm256_load_si256(ZQ_BCAST.0[2].as_ptr().cast());
                gs_btf_same(&mut r4, &mut r6, z, zq, q);
                gs_btf_same(&mut r5, &mut r7, z, zq, q);
            }

            // len = 128
            {
                let z = _mm256_load_si256(Z_BCAST.0[1].as_ptr().cast());
                let zq = _mm256_load_si256(ZQ_BCAST.0[1].as_ptr().cast());
                gs_btf_same(&mut r0, &mut r4, z, zq, q);
                gs_btf_same(&mut r1, &mut r5, z, zq, q);
                gs_btf_same(&mut r2, &mut r6, z, zq, q);
                gs_btf_same(&mut r3, &mut r7, z, zq, q);
            }

            // Fused final scaling
            _mm256_store_si256(ptr.add(off).cast(), fqmul_same_vec(r0, fv, fqv, q));
            _mm256_store_si256(ptr.add(off + 32).cast(), fqmul_same_vec(r1, fv, fqv, q));
            _mm256_store_si256(ptr.add(off + 64).cast(), fqmul_same_vec(r2, fv, fqv, q));
            _mm256_store_si256(ptr.add(off + 96).cast(), fqmul_same_vec(r3, fv, fqv, q));
            _mm256_store_si256(ptr.add(off + 128).cast(), fqmul_same_vec(r4, fv, fqv, q));
            _mm256_store_si256(ptr.add(off + 160).cast(), fqmul_same_vec(r5, fv, fqv, q));
            _mm256_store_si256(ptr.add(off + 192).cast(), fqmul_same_vec(r6, fv, fqv, q));
            _mm256_store_si256(ptr.add(off + 224).cast(), fqmul_same_vec(r7, fv, fqv, q));
        }
    }
}

#[target_feature(enable = "avx2")]
pub(crate) unsafe fn pointwise_mul_avx2(a: &Poly, b: &Poly, out: &mut Poly) {
    // SAFETY: Function requires `avx2`. All `Poly` buffers are 64-byte aligned with 256 `i32`s.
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
    assert_eq!(row.len(), vec.len());
    assert!(row.len() <= 8);
    // SAFETY: Function requires `avx2`. `row.len() == vec.len()`, all `Poly` buffers are 64-byte aligned.
    unsafe {
        let q = _mm256_set1_epi32(Q);
        let qinv = _mm256_set1_epi32(QINV);
        let n = row.len();
        let po = out.0.as_mut_ptr();
        if n == 0 {
            let zero = _mm256_setzero_si256();
            for i in (0..256).step_by(8) {
                _mm256_store_si256(po.add(i).cast(), zero);
            }
            return;
        }
        for i in (0..256).step_by(16) {
            let va0 = _mm256_load_si256(row[0].0.as_ptr().add(i).cast());
            let vb0 = _mm256_load_si256(vec[0].0.as_ptr().add(i).cast());
            let mut e0 = _mm256_mul_epi32(va0, vb0);
            let mut o0 = _mm256_mul_epi32(
                _mm256_srli_epi64::<32>(va0),
                _mm256_srli_epi64::<32>(vb0),
            );

            let va1 = _mm256_load_si256(row[0].0.as_ptr().add(i + 8).cast());
            let vb1 = _mm256_load_si256(vec[0].0.as_ptr().add(i + 8).cast());
            let mut e1 = _mm256_mul_epi32(va1, vb1);
            let mut o1 = _mm256_mul_epi32(
                _mm256_srli_epi64::<32>(va1),
                _mm256_srli_epi64::<32>(vb1),
            );

            for j in 1..n {
                let ra = row[j].0.as_ptr().add(i);
                let rb = vec[j].0.as_ptr().add(i);

                let va0 = _mm256_load_si256(ra.cast());
                let vb0 = _mm256_load_si256(rb.cast());
                e0 = _mm256_add_epi64(e0, _mm256_mul_epi32(va0, vb0));
                o0 = _mm256_add_epi64(
                    o0,
                    _mm256_mul_epi32(
                        _mm256_srli_epi64::<32>(va0),
                        _mm256_srli_epi64::<32>(vb0),
                    ),
                );

                let va1 = _mm256_load_si256(ra.add(8).cast());
                let vb1 = _mm256_load_si256(rb.add(8).cast());
                e1 = _mm256_add_epi64(e1, _mm256_mul_epi32(va1, vb1));
                o1 = _mm256_add_epi64(
                    o1,
                    _mm256_mul_epi32(
                        _mm256_srli_epi64::<32>(va1),
                        _mm256_srli_epi64::<32>(vb1),
                    ),
                );
            }
            _mm256_store_si256(po.add(i).cast(), mont_reduce_pair(e0, o0, q, qinv));
            _mm256_store_si256(po.add(i + 8).cast(), mont_reduce_pair(e1, o1, q, qinv));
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
    assert_eq!(row.len(), vec.len());
    assert!(row.len() <= 7);
    // SAFETY: Function requires `avx2`. `row.len() == vec.len()`, all `Poly` buffers are 64-byte aligned.
    unsafe {
        let q = _mm256_set1_epi32(Q);
        let qinv = _mm256_set1_epi32(QINV);
        let n = row.len();
        let pc = c.0.as_ptr();
        let pt = t1_2d.0.as_ptr();
        let po = out.0.as_mut_ptr();
        let zero = _mm256_setzero_si256();
        for i in (0..256).step_by(16) {
            let vc0 = _mm256_load_si256(pc.add(i).cast());
            let vt0 = _mm256_load_si256(pt.add(i).cast());
            let mut e0 = _mm256_sub_epi64(zero, _mm256_mul_epi32(vc0, vt0));
            let mut o0 = _mm256_sub_epi64(
                zero,
                _mm256_mul_epi32(
                    _mm256_srli_epi64::<32>(vc0),
                    _mm256_srli_epi64::<32>(vt0),
                ),
            );

            let vc1 = _mm256_load_si256(pc.add(i + 8).cast());
            let vt1 = _mm256_load_si256(pt.add(i + 8).cast());
            let mut e1 = _mm256_sub_epi64(zero, _mm256_mul_epi32(vc1, vt1));
            let mut o1 = _mm256_sub_epi64(
                zero,
                _mm256_mul_epi32(
                    _mm256_srli_epi64::<32>(vc1),
                    _mm256_srli_epi64::<32>(vt1),
                ),
            );

            for j in 0..n {
                let ra = row[j].0.as_ptr().add(i);
                let rb = vec[j].0.as_ptr().add(i);

                let va0 = _mm256_load_si256(ra.cast());
                let vb0 = _mm256_load_si256(rb.cast());
                e0 = _mm256_add_epi64(e0, _mm256_mul_epi32(va0, vb0));
                o0 = _mm256_add_epi64(
                    o0,
                    _mm256_mul_epi32(
                        _mm256_srli_epi64::<32>(va0),
                        _mm256_srli_epi64::<32>(vb0),
                    ),
                );

                let va1 = _mm256_load_si256(ra.add(8).cast());
                let vb1 = _mm256_load_si256(rb.add(8).cast());
                e1 = _mm256_add_epi64(e1, _mm256_mul_epi32(va1, vb1));
                o1 = _mm256_add_epi64(
                    o1,
                    _mm256_mul_epi32(
                        _mm256_srli_epi64::<32>(va1),
                        _mm256_srli_epi64::<32>(vb1),
                    ),
                );
            }
            _mm256_store_si256(po.add(i).cast(), mont_reduce_pair(e0, o0, q, qinv));
            _mm256_store_si256(po.add(i + 8).cast(), mont_reduce_pair(e1, o1, q, qinv));
        }
    }
}

#[target_feature(enable = "avx2")]
pub(crate) unsafe fn poly_add_avx2(a: &Poly, b: &Poly, out: &mut Poly) {
    // SAFETY: Function requires `avx2`. All `Poly` buffers are 64-byte aligned with 256 `i32`s.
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
    // SAFETY: Function requires `avx2`. All `Poly` buffers are 64-byte aligned with 256 `i32`s.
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
    // SAFETY: Function requires `avx2`. `Poly` is 64-byte aligned with 256 `i32`s.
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
    // SAFETY: Function requires `avx2`. `Poly` is 64-byte aligned with 256 `i32`s.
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
    // SAFETY: Function requires `avx2`. All `Poly` buffers are 64-byte aligned with 256 `i32`s.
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
    // SAFETY: Caller has enabled `avx2` target feature.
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
    // SAFETY: Caller has enabled `avx2` target feature.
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
    // SAFETY: Function requires `avx2`. All `Poly` buffers are 64-byte aligned with 256 `i32`s.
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
    // SAFETY: Function requires `avx2`. All `Poly` buffers are 64-byte aligned with 256 `i32`s.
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
    // SAFETY: Function requires `avx2`.
    unsafe { make_hint_avx2(a0, a1, GAMMA2_32, out_indices, written) }
}

#[target_feature(enable = "avx2")]
pub(crate) unsafe fn make_hint_88_avx2(
    a0: &Poly,
    a1: &Poly,
    out_indices: &mut [u8],
    written: usize,
) -> usize {
    // SAFETY: Function requires `avx2`.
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
    // SAFETY: Function requires `avx2`. Both `Poly` buffers are 64-byte aligned with 256 `i32`s.
    // Writes to `out_indices` are bounds-checked with `written < cap`.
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
            // `(x0 == -gamma2) & (x1 != 0)` matches scalar for all `i32` values (including negative `x1`).
            let eq_nz = _mm256_andnot_si256(_mm256_cmpeq_epi32(x1, zero), eq_neg);
            let m = _mm256_or_si256(_mm256_or_si256(gt, lt), eq_nz);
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

/// Apply sparse hint indices to `a` (in `[0, Q)`) and write `w1` for `gamma2 = (q - 1) / 32`.
///
/// Precondition: `hint_indices` must be strictly increasing (`hint_indices.windows(2).all(|w| w[0] < w[1])`).
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn use_hint_32_avx2(a: &Poly, hint_indices: &[u8], out: &mut Poly) {
    debug_assert!(hint_indices.windows(2).all(|w| w[0] < w[1]));
    // SAFETY: Function requires `avx2`. `a` and `out` are 64-byte aligned 256-`i32` arrays;
    // `hmask` is a 256-`i32` stack array indexed by `u8` (0..=255) and read via unaligned loads.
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

/// Apply sparse hint indices to `a` (in `[0, Q)`) and write `w1` for `gamma2 = (q - 1) / 88`.
///
/// Precondition: `hint_indices` must be strictly increasing (`hint_indices.windows(2).all(|w| w[0] < w[1])`).
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn use_hint_88_avx2(a: &Poly, hint_indices: &[u8], out: &mut Poly) {
    debug_assert!(hint_indices.windows(2).all(|w| w[0] < w[1]));
    // SAFETY: Function requires `avx2`. `a` and `out` are 64-byte aligned 256-`i32` arrays;
    // `hmask` is a 256-`i32` stack array indexed by `u8` (0..=255) and read via unaligned loads.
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

/// Branchless constant-time norm check: returns `true` iff any `|p[i]| >= bound` (including `i32::MIN`).
///
/// Panics if `bound < 1 || bound >= (1 << 30)`.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn chknorm_avx2(p: &Poly, bound: i32) -> bool {
    assert!(bound >= 1 && bound < (1 << 30));
    // SAFETY: Function requires `avx2`. `Poly` is 64-byte aligned with 256 `i32`s.
    unsafe {
        let bm1 = _mm256_set1_epi32(bound - 1);
        let sign = _mm256_set1_epi32(i32::MIN);
        let thresh = _mm256_set1_epi32((2 * bound - 2) ^ i32::MIN);
        let mut bad = _mm256_setzero_si256();
        for i in (0..256).step_by(8) {
            let v = _mm256_load_si256(p.0.as_ptr().add(i).cast());
            let lhs = _mm256_xor_si256(_mm256_add_epi32(v, bm1), sign);
            bad = _mm256_or_si256(bad, _mm256_cmpgt_epi32(lhs, thresh));
        }
        _mm256_movemask_epi8(bad) != 0
    }
}

/// Gather-free AVX2 uniform rejection sampling (`rej_uniform`) using PSHUFB shuffle LUTs.
/// Matches `scalar::rej_uniform` bit-for-bit without modifying `out[new_filled..256]`.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn rej_uniform_avx2(out: &mut [i32; 256], mut filled: usize, buf: &[u8]) -> usize {
    if filled >= 256 {
        return filled;
    }
    // SAFETY: Function requires `avx2`. `scratch` has length 272 (`max filled 255 + 8 <= 263`).
    // Unaligned 16-byte loads are guarded by `pos + 16 <= len` (24-byte batch guarded by `pos + 28 <= len`).
    // `REJ_UNIFORM_LUT_4` is indexed by 4-bit movemask (0..16).
    unsafe {
        let q = _mm256_set1_epi32(Q);
        let mask23 = _mm256_set1_epi32(0x7F_FFFF);
        let unpack_shuf = _mm256_setr_epi8(
            0, 1, 2, -1, 3, 4, 5, -1, 6, 7, 8, -1, 9, 10, 11, -1,
            0, 1, 2, -1, 3, 4, 5, -1, 6, 7, 8, -1, 9, 10, 11, -1,
        );

        let mut scratch = [0i32; 272];
        if filled > 0 {
            scratch[..filled].copy_from_slice(&out[..filled]);
        }

        let mut pos = 0usize;
        let len = buf.len();
        let bp = buf.as_ptr();
        let sp = scratch.as_mut_ptr();

        // Process 8 candidates (24 bytes) per iteration; highest read is `pos + 12 + 16 = pos + 28`.
        while filled < 256 && pos + 28 <= len {
            let lo = _mm_loadu_si128(bp.add(pos).cast());
            let hi = _mm_loadu_si128(bp.add(pos + 12).cast());
            let raw = _mm256_set_m128i(hi, lo);
            let cand = _mm256_and_si256(_mm256_shuffle_epi8(raw, unpack_shuf), mask23);
            let good = _mm256_cmpgt_epi32(q, cand);
            let m = _mm256_movemask_ps(_mm256_castsi256_ps(good)) as usize;

            let m_lo = m & 0x0F;
            let m_hi = m >> 4;
            let lut_lo = _mm_load_si128(REJ_UNIFORM_LUT_4.0[m_lo].as_ptr().cast());
            let lut_hi = _mm_load_si128(REJ_UNIFORM_LUT_4.0[m_hi].as_ptr().cast());
            let c_lo = _mm_shuffle_epi8(_mm256_castsi256_si128(cand), lut_lo);
            let c_hi = _mm_shuffle_epi8(_mm256_extracti128_si256::<1>(cand), lut_hi);

            _mm_storeu_si128(sp.add(filled).cast(), c_lo);
            filled += m_lo.count_ones() as usize;
            _mm_storeu_si128(sp.add(filled).cast(), c_hi);
            filled += m_hi.count_ones() as usize;
            pos += 24;
        }

        // Optional single 4-candidate (12-byte) step when 16 <= remaining < 28.
        if filled < 256 && pos + 16 <= len {
            let raw = _mm_loadu_si128(bp.add(pos).cast());
            let shuf128 = _mm256_castsi256_si128(unpack_shuf);
            let cand = _mm_and_si128(
                _mm_shuffle_epi8(raw, shuf128),
                _mm256_castsi256_si128(mask23),
            );
            let good = _mm_cmpgt_epi32(_mm256_castsi256_si128(q), cand);
            let m = _mm_movemask_ps(_mm_castsi128_ps(good)) as usize;
            let lut = _mm_load_si128(REJ_UNIFORM_LUT_4.0[m].as_ptr().cast());
            _mm_storeu_si128(sp.add(filled).cast(), _mm_shuffle_epi8(cand, lut));
            filled += m.count_ones() as usize;
            pos += 12;
        }

        if filled >= 256 {
            out.copy_from_slice(&scratch[..256]);
            return 256;
        }
        out[..filled].copy_from_slice(&scratch[..filled]);
        crate::simd::scalar::rej_uniform(out, filled, &buf[pos..])
    }
}

/// AVX2 bounded rejection sampling (`eta = 2`) using PSHUFB shuffle LUTs.
/// Matches `scalar::rej_eta2` bit-for-bit without modifying `out[new_filled..256]`.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn rej_eta2_avx2(out: &mut [i32; 256], mut filled: usize, buf: &[u8]) -> usize {
    if filled >= 256 {
        return filled;
    }
    // SAFETY: Function requires `avx2`. `scratch` has length 272 (`max filled 255 + 16 = 271 <= 272`).
    // 8-byte loads are guarded by `pos + 8 <= len`. `REJ_LUT_8` is indexed by 8-bit movemask (0..256).
    unsafe {
        let mut scratch = [0i32; 272];
        if filled > 0 {
            scratch[..filled].copy_from_slice(&out[..filled]);
        }

        let m0f = _mm_set1_epi8(0x0F);
        let c15 = _mm_set1_epi8(15);
        // Computes `2 - (n % 5)` for `n in 0..15` directly in a single PSHUFB instruction.
        let eta2_lut = _mm_setr_epi8(2, 1, 0, -1, -2, 2, 1, 0, -1, -2, 2, 1, 0, -1, -2, 0);

        let mut pos = 0usize;
        let len = buf.len();
        let bp = buf.as_ptr();
        let sp = scratch.as_mut_ptr();

        while filled < 256 && pos + 8 <= len {
            let bytes = _mm_loadl_epi64(bp.add(pos).cast());
            let lo = _mm_and_si128(bytes, m0f);
            let hi = _mm_and_si128(_mm_srli_epi16::<4>(bytes), m0f);
            let nib = _mm_unpacklo_epi8(lo, hi); // 16 consecutive nibbles
            let good = _mm_cmplt_epi8(nib, c15);
            let vals = _mm_shuffle_epi8(eta2_lut, nib);
            let m = _mm_movemask_epi8(good) as usize;

            let m_lo = m & 0xFF;
            let m_hi = m >> 8;
            let shuf_lo = _mm_cvtsi64_si128(REJ_LUT_8.0[m_lo] as i64);
            let shuf_hi = _mm_cvtsi64_si128(REJ_LUT_8.0[m_hi] as i64);

            let c_lo = _mm_shuffle_epi8(vals, shuf_lo);
            _mm256_storeu_si256(sp.add(filled).cast(), _mm256_cvtepi8_epi32(c_lo));
            filled += m_lo.count_ones() as usize;

            let c_hi = _mm_shuffle_epi8(_mm_srli_si128::<8>(vals), shuf_hi);
            _mm256_storeu_si256(sp.add(filled).cast(), _mm256_cvtepi8_epi32(c_hi));
            filled += m_hi.count_ones() as usize;

            pos += 8;
        }

        if filled >= 256 {
            out.copy_from_slice(&scratch[..256]);
            #[cfg(feature = "zeroize")]
            scratch.zeroize();
            return 256;
        }
        out[..filled].copy_from_slice(&scratch[..filled]);
        #[cfg(feature = "zeroize")]
        scratch.zeroize();
        crate::simd::scalar::rej_eta2(out, filled, &buf[pos..])
    }
}

/// AVX2 bounded rejection sampling (`eta = 4`) using PSHUFB shuffle LUTs.
/// Matches `scalar::rej_eta4` bit-for-bit without modifying `out[new_filled..256]`.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn rej_eta4_avx2(out: &mut [i32; 256], mut filled: usize, buf: &[u8]) -> usize {
    if filled >= 256 {
        return filled;
    }
    // SAFETY: Function requires `avx2`. `scratch` has length 272 (`max filled 255 + 16 = 271 <= 272`).
    // 8-byte loads are guarded by `pos + 8 <= len`. `REJ_LUT_8` is indexed by 8-bit movemask (0..256).
    unsafe {
        let mut scratch = [0i32; 272];
        if filled > 0 {
            scratch[..filled].copy_from_slice(&out[..filled]);
        }

        let m0f = _mm_set1_epi8(0x0F);
        let c9 = _mm_set1_epi8(9);
        let c4 = _mm_set1_epi8(4);

        let mut pos = 0usize;
        let len = buf.len();
        let bp = buf.as_ptr();
        let sp = scratch.as_mut_ptr();

        while filled < 256 && pos + 8 <= len {
            let bytes = _mm_loadl_epi64(bp.add(pos).cast());
            let lo = _mm_and_si128(bytes, m0f);
            let hi = _mm_and_si128(_mm_srli_epi16::<4>(bytes), m0f);
            let nib = _mm_unpacklo_epi8(lo, hi); // 16 consecutive nibbles
            let good = _mm_cmplt_epi8(nib, c9);
            let vals = _mm_sub_epi8(c4, nib);
            let m = _mm_movemask_epi8(good) as usize;

            let m_lo = m & 0xFF;
            let m_hi = m >> 8;
            let shuf_lo = _mm_cvtsi64_si128(REJ_LUT_8.0[m_lo] as i64);
            let shuf_hi = _mm_cvtsi64_si128(REJ_LUT_8.0[m_hi] as i64);

            let c_lo = _mm_shuffle_epi8(vals, shuf_lo);
            _mm256_storeu_si256(sp.add(filled).cast(), _mm256_cvtepi8_epi32(c_lo));
            filled += m_lo.count_ones() as usize;

            let c_hi = _mm_shuffle_epi8(_mm_srli_si128::<8>(vals), shuf_hi);
            _mm256_storeu_si256(sp.add(filled).cast(), _mm256_cvtepi8_epi32(c_hi));
            filled += m_hi.count_ones() as usize;

            pos += 8;
        }

        if filled >= 256 {
            out.copy_from_slice(&scratch[..256]);
            #[cfg(feature = "zeroize")]
            scratch.zeroize();
            return 256;
        }
        out[..filled].copy_from_slice(&scratch[..filled]);
        #[cfg(feature = "zeroize")]
        scratch.zeroize();
        crate::simd::scalar::rej_eta4(out, filled, &buf[pos..])
    }
}

/// Vectorized `pack_w1_4` (4 bits/coeff -> 128 bytes).
///
/// # Safety
/// Caller must ensure AVX2 is supported. `out.len()` must be `128`.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn pack_w1_4_avx2(p: &Poly, out: &mut [u8]) {
    assert_eq!(out.len(), 128);
    // SAFETY: Function requires `avx2`. `p` is 64-byte aligned with 256 `i32`s; `out` has length 128
    // (`8 * 16 = 128`).
    unsafe {
        let perm_idx = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
        let mul = _mm256_set1_epi16(0x1001);
        let zero = _mm256_setzero_si256();
        let ptr = p.0.as_ptr();
        let op = out.as_mut_ptr();
        for i in 0..8 {
            let v0 = _mm256_load_si256(ptr.add(i * 32).cast());
            let v1 = _mm256_load_si256(ptr.add(i * 32 + 8).cast());
            let v2 = _mm256_load_si256(ptr.add(i * 32 + 16).cast());
            let v3 = _mm256_load_si256(ptr.add(i * 32 + 24).cast());
            let p01 = _mm256_packus_epi32(v0, v1);
            let p23 = _mm256_packus_epi32(v2, v3);
            let bytes = _mm256_packus_epi16(p01, p23);
            let ordered = _mm256_permutevar8x32_epi32(bytes, perm_idx);
            let madd = _mm256_maddubs_epi16(ordered, mul);
            let packed = _mm256_packus_epi16(madd, zero);
            let fixed = _mm256_permute4x64_epi64::<0xD8>(packed);
            _mm_storeu_si128(op.add(i * 16).cast(), _mm256_castsi256_si128(fixed));
        }
    }
}

/// Vectorized `pack_w1_6` (6 bits/coeff in `0..=43` -> 192 bytes).
///
/// # Safety
/// Caller must ensure AVX2 is supported. `out.len()` must be `192`.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn pack_w1_6_avx2(p: &Poly, out: &mut [u8]) {
    assert_eq!(out.len(), 192);
    // SAFETY: Function requires `avx2`. `p` is 64-byte aligned with 256 `i32`s; `out` has length 192
    // (`8 * 24 = 192`). Each iteration writes exact 24 bytes (two 12-byte halves via `u64` + `u32`).
    unsafe {
        let perm_idx = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
        let mul64 = _mm256_set1_epi16(0x4001);
        let mul4096 = _mm256_set1_epi32(0x1000_0001);
        let shuf = _mm256_setr_epi8(
            0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, -1, -1, -1, -1,
            0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, -1, -1, -1, -1,
        );
        let ptr = p.0.as_ptr();
        let op = out.as_mut_ptr();
        for i in 0..8 {
            let v0 = _mm256_load_si256(ptr.add(i * 32).cast());
            let v1 = _mm256_load_si256(ptr.add(i * 32 + 8).cast());
            let v2 = _mm256_load_si256(ptr.add(i * 32 + 16).cast());
            let v3 = _mm256_load_si256(ptr.add(i * 32 + 24).cast());
            let p01 = _mm256_packus_epi32(v0, v1);
            let p23 = _mm256_packus_epi32(v2, v3);
            let bytes = _mm256_packus_epi16(p01, p23);
            let ordered = _mm256_permutevar8x32_epi32(bytes, perm_idx);
            let p12 = _mm256_maddubs_epi16(ordered, mul64);
            let p24 = _mm256_madd_epi16(p12, mul4096);
            let s = _mm256_shuffle_epi8(p24, shuf);
            let lo = _mm256_castsi256_si128(s);
            let hi = _mm256_extracti128_si256::<1>(s);
            let dst = op.add(i * 24);
            dst.cast::<u64>().write_unaligned((_mm_cvtsi128_si64(lo) as u64).to_le());
            dst.add(8).cast::<u32>().write_unaligned((_mm_extract_epi32::<2>(lo) as u32).to_le());
            dst.add(12).cast::<u64>().write_unaligned((_mm_cvtsi128_si64(hi) as u64).to_le());
            dst.add(20).cast::<u32>().write_unaligned((_mm_extract_epi32::<2>(hi) as u32).to_le());
        }
    }
}

/// Vectorized `unpack_t1_shiftl13` (320 bytes -> 256 coeffs shifted left by 13), gather-free.
///
/// # Safety
/// Caller must ensure AVX2 is supported. `bytes.len()` must be `320`.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn unpack_t1_shiftl13_avx2(bytes: &[u8], out: &mut Poly) {
    assert_eq!(bytes.len(), 320);
    // SAFETY: Function requires `avx2`. Loop reads 16 bytes at `i * 10` for `i in 0..31`
    // (max offset `30 * 10 + 16 = 316 <= 320`). Tail reads `bytes[310..320]`.
    // `out` is 64-byte aligned with 256 `i32`s.
    unsafe {
        let shuf = _mm_setr_epi8(0, 1, 1, 2, 2, 3, 3, 4, 5, 6, 6, 7, 7, 8, 8, 9);
        // `(x >> s) << 13 == x << (13 - s)` for `s in {0, 2, 4, 6}` on zero-extended `u16`s.
        let lshift = _mm256_setr_epi32(13, 11, 9, 7, 13, 11, 9, 7);
        let mask = _mm256_set1_epi32(0x3FF << 13);
        let bp = bytes.as_ptr();
        let op = out.0.as_mut_ptr();
        for i in 0..31 {
            let raw = _mm_loadu_si128(bp.add(i * 10).cast());
            let pairs = _mm_shuffle_epi8(raw, shuf);
            let wide = _mm256_cvtepu16_epi32(pairs);
            let val = _mm256_and_si256(_mm256_sllv_epi32(wide, lshift), mask);
            _mm256_store_si256(op.add(i * 8).cast(), val);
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
}

/// Vectorized `pack_z18` (256 centered coeffs -> 576 bytes, 18 bits/coeff).
///
/// # Safety
/// Caller must ensure AVX2 is supported. `out.len()` must be `576`.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn pack_z18_avx2(p: &Poly, out: &mut [u8]) {
    assert_eq!(out.len(), 576);
    // SAFETY: Function requires `avx2`. `p` is 64-byte aligned with 256 `i32`s; `out` has length 576
    // (`32 * 18 = 576`). Each iteration writes exact 18 bytes (`2 * (8 + 1)`).
    unsafe {
        let g1 = _mm256_set1_epi32(1 << 17);
        let mask32 = _mm256_set1_epi64x(0xFFFF_FFFF);
        let ptr = p.0.as_ptr();
        let op = out.as_mut_ptr();
        for i in 0..32 {
            let v = _mm256_load_si256(ptr.add(i * 8).cast());
            let t = _mm256_sub_epi32(g1, v);
            let even = _mm256_and_si256(t, mask32);
            let odd = _mm256_srli_epi64::<32>(t);
            let pair = _mm256_or_si256(even, _mm256_slli_epi64::<18>(odd));
            let perm = _mm256_permute4x64_epi64::<0xD8>(pair); // [p0, p2, p1, p3]
            let p_lo = _mm256_castsi256_si128(perm);
            let p_hi = _mm256_extracti128_si256::<1>(perm);
            let out64 = _mm_or_si128(p_lo, _mm_slli_epi64::<36>(p_hi));
            let out8 = _mm_srli_epi64::<28>(p_hi);

            let dst = op.add(i * 18);
            dst.cast::<u64>().write_unaligned((_mm_cvtsi128_si64(out64) as u64).to_le());
            *dst.add(8) = _mm_extract_epi8::<0>(out8) as u8;
            dst.add(9).cast::<u64>().write_unaligned((_mm_extract_epi64::<1>(out64) as u64).to_le());
            *dst.add(17) = _mm_extract_epi8::<8>(out8) as u8;
        }
    }
}

/// Vectorized `pack_z20` (256 centered coeffs -> 640 bytes, 20 bits/coeff).
///
/// # Safety
/// Caller must ensure AVX2 is supported. `out.len()` must be `640`.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn pack_z20_avx2(p: &Poly, out: &mut [u8]) {
    assert_eq!(out.len(), 640);
    // SAFETY: Function requires `avx2`. `p` is 64-byte aligned with 256 `i32`s; `out` has length 640
    // (`32 * 20 = 640`). Each iteration writes exact 20 bytes (`2 * (8 + 2)`).
    unsafe {
        let g1 = _mm256_set1_epi32(1 << 19);
        let mask32 = _mm256_set1_epi64x(0xFFFF_FFFF);
        let ptr = p.0.as_ptr();
        let op = out.as_mut_ptr();
        for i in 0..32 {
            let v = _mm256_load_si256(ptr.add(i * 8).cast());
            let t = _mm256_sub_epi32(g1, v);
            let even = _mm256_and_si256(t, mask32);
            let odd = _mm256_srli_epi64::<32>(t);
            let pair = _mm256_or_si256(even, _mm256_slli_epi64::<20>(odd));
            let perm = _mm256_permute4x64_epi64::<0xD8>(pair); // [p0, p2, p1, p3]
            let p_lo = _mm256_castsi256_si128(perm);
            let p_hi = _mm256_extracti128_si256::<1>(perm);
            let out64 = _mm_or_si128(p_lo, _mm_slli_epi64::<40>(p_hi));
            let out16 = _mm_srli_epi64::<24>(p_hi);

            let dst = op.add(i * 20);
            dst.cast::<u64>().write_unaligned((_mm_cvtsi128_si64(out64) as u64).to_le());
            dst.add(8).cast::<u16>().write_unaligned((_mm_extract_epi16::<0>(out16) as u16).to_le());
            dst.add(10).cast::<u64>().write_unaligned((_mm_extract_epi64::<1>(out64) as u64).to_le());
            dst.add(18).cast::<u16>().write_unaligned((_mm_extract_epi16::<4>(out16) as u16).to_le());
        }
    }
}

/// Vectorized `unpack_z18` (576 bytes -> 256 centered coeffs), gather-free.
///
/// # Safety
/// Caller must ensure AVX2 is supported. `bytes.len()` must be `576`.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn unpack_z18_avx2(bytes: &[u8], out: &mut Poly) {
    assert_eq!(bytes.len(), 576);
    // SAFETY: Function requires `avx2`. Each iteration loads two unaligned 16-byte chunks at
    // `i * 18` and `i * 18 + 9` for `i in 0..31` (max read `30 * 18 + 9 + 16 = 565 <= 576`).
    // Tail reads `bytes[558..576]`. `out` is 64-byte aligned with 256 `i32`s.
    unsafe {
        let g1 = _mm256_set1_epi32(1 << 17);
        let mask = _mm256_set1_epi32(0x3_FFFF);
        let sh = _mm256_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6);
        let shuf = _mm256_setr_epi8(
            0, 1, 2, -1, 2, 3, 4, -1, 4, 5, 6, -1, 6, 7, 8, -1,
            0, 1, 2, -1, 2, 3, 4, -1, 4, 5, 6, -1, 6, 7, 8, -1,
        );
        let bp = bytes.as_ptr();
        let op = out.0.as_mut_ptr();
        for i in 0..31 {
            let p = bp.add(i * 18);
            let lo = _mm_loadu_si128(p.cast());
            let hi = _mm_loadu_si128(p.add(9).cast());
            let raw = _mm256_shuffle_epi8(_mm256_set_m128i(hi, lo), shuf);
            let val = _mm256_and_si256(_mm256_srlv_epi32(raw, sh), mask);
            _mm256_store_si256(op.add(i * 8).cast(), _mm256_sub_epi32(g1, val));
        }
        // Tail: coeffs 248..256 from bytes 558..576.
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

/// Vectorized `unpack_z20` (640 bytes -> 256 centered coeffs), gather-free.
///
/// # Safety
/// Caller must ensure AVX2 is supported. `bytes.len()` must be `640`.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn unpack_z20_avx2(bytes: &[u8], out: &mut Poly) {
    assert_eq!(bytes.len(), 640);
    // SAFETY: Function requires `avx2`. Each iteration loads two unaligned 16-byte chunks at
    // `i * 20` and `i * 20 + 10` for `i in 0..31` (max read `30 * 20 + 10 + 16 = 626 <= 640`).
    // Tail reads `bytes[620..640]`. `out` is 64-byte aligned with 256 `i32`s.
    unsafe {
        let g1 = _mm256_set1_epi32(1 << 19);
        let mask = _mm256_set1_epi32(0xF_FFFF);
        let sh = _mm256_setr_epi32(0, 4, 0, 4, 0, 4, 0, 4);
        let shuf = _mm256_setr_epi8(
            0, 1, 2, -1, 2, 3, 4, -1, 5, 6, 7, -1, 7, 8, 9, -1,
            0, 1, 2, -1, 2, 3, 4, -1, 5, 6, 7, -1, 7, 8, 9, -1,
        );
        let bp = bytes.as_ptr();
        let op = out.0.as_mut_ptr();
        for i in 0..31 {
            let p = bp.add(i * 20);
            let lo = _mm_loadu_si128(p.cast());
            let hi = _mm_loadu_si128(p.add(10).cast());
            let raw = _mm256_shuffle_epi8(_mm256_set_m128i(hi, lo), shuf);
            let val = _mm256_and_si256(_mm256_srlv_epi32(raw, sh), mask);
            _mm256_store_si256(op.add(i * 8).cast(), _mm256_sub_epi32(g1, val));
        }
        // Tail: coeffs 248..256 from bytes 620..640.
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
