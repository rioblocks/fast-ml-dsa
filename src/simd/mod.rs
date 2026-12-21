//! Internal SIMD backend seam and runtime CPU feature dispatch.
//!
//! All scalar operations live in [`scalar`] with zero `unsafe` code, making the core
//! straightforward to audit or verify with tools such as Kani, Verus, or hax.

pub(crate) mod scalar;

#[cfg_attr(fast_ml_dsa_backend = "scalar", allow(dead_code))]
#[cfg(all(
    feature = "simd",
    target_arch = "x86_64",
    any(test, not(fast_ml_dsa_backend = "scalar"))
))]
pub(crate) mod avx2;
#[cfg_attr(fast_ml_dsa_backend = "scalar", allow(dead_code))]
#[cfg(all(
    feature = "simd",
    target_arch = "x86_64",
    any(
        test,
        all(not(fast_ml_dsa_backend = "scalar"), not(fast_ml_dsa_backend = "avx2"))
    )
))]
pub(crate) mod avx512;
#[cfg_attr(fast_ml_dsa_backend = "scalar", allow(dead_code))]
#[cfg(all(
    feature = "simd",
    target_arch = "aarch64",
    target_feature = "neon",
    any(test, not(fast_ml_dsa_backend = "scalar"))
))]
pub(crate) mod neon;

use crate::poly::Poly;

#[cfg(all(
    feature = "simd",
    target_arch = "x86_64",
    not(fast_ml_dsa_backend = "scalar"),
    not(fast_ml_dsa_backend = "avx2")
))]
cpufeatures::new!(cpuid_avx512, "avx512f", "avx512vl", "avx512dq", "avx512bw");
#[cfg(all(
    feature = "simd",
    target_arch = "x86_64",
    not(fast_ml_dsa_backend = "scalar")
))]
cpufeatures::new!(cpuid_avx2, "avx2");

#[inline]
pub(crate) fn ntt(p: &mut Poly) {
    #[cfg(all(
        feature = "simd",
        target_arch = "x86_64",
        not(fast_ml_dsa_backend = "scalar"),
        not(fast_ml_dsa_backend = "avx2")
    ))]
    {
        if cpuid_avx512::get() {
            // SAFETY: cpuid_avx512 verified AVX-512F/VL/DQ/BW support.
            return unsafe { avx512::ntt_avx512(p) };
        }
    }
    #[cfg(all(
        feature = "simd",
        target_arch = "x86_64",
        not(fast_ml_dsa_backend = "scalar")
    ))]
    {
        if cpuid_avx2::get() {
            // SAFETY: cpuid_avx2 verified AVX2 support.
            return unsafe { avx2::ntt_avx2(p) };
        }
    }
    #[cfg(all(
        feature = "simd",
        target_arch = "aarch64",
        target_feature = "neon",
        not(fast_ml_dsa_backend = "scalar")
    ))]
    {
        // SAFETY: NEON is baseline on all AArch64 CPUs.
        return unsafe { neon::ntt_neon(p) };
    }
    #[allow(unreachable_code)]
    scalar::ntt(p);
}

#[inline]
pub(crate) fn inv_ntt_tomont(p: &mut Poly) {
    #[cfg(all(
        feature = "simd",
        target_arch = "x86_64",
        not(fast_ml_dsa_backend = "scalar"),
        not(fast_ml_dsa_backend = "avx2")
    ))]
    {
        if cpuid_avx512::get() {
            // SAFETY: cpuid_avx512 verified AVX-512F/VL/DQ/BW support.
            return unsafe { avx512::inv_ntt_tomont_avx512(p) };
        }
    }
    #[cfg(all(
        feature = "simd",
        target_arch = "x86_64",
        not(fast_ml_dsa_backend = "scalar")
    ))]
    {
        if cpuid_avx2::get() {
            // SAFETY: cpuid_avx2 verified AVX2 support.
            return unsafe { avx2::inv_ntt_tomont_avx2(p) };
        }
    }
    #[cfg(all(
        feature = "simd",
        target_arch = "aarch64",
        target_feature = "neon",
        not(fast_ml_dsa_backend = "scalar")
    ))]
    {
        // SAFETY: NEON is baseline on all AArch64 CPUs.
        return unsafe { neon::inv_ntt_tomont_neon(p) };
    }
    #[allow(unreachable_code)]
    scalar::inv_ntt_tomont(p);
}

#[inline]
pub(crate) fn inv_ntt_std(p: &mut Poly) {
    #[cfg(all(
        feature = "simd",
        target_arch = "x86_64",
        not(fast_ml_dsa_backend = "scalar"),
        not(fast_ml_dsa_backend = "avx2")
    ))]
    {
        if cpuid_avx512::get() {
            // SAFETY: cpuid_avx512 verified AVX-512F/VL/DQ/BW support.
            return unsafe { avx512::inv_ntt_std_avx512(p) };
        }
    }
    #[cfg(all(
        feature = "simd",
        target_arch = "x86_64",
        not(fast_ml_dsa_backend = "scalar")
    ))]
    {
        if cpuid_avx2::get() {
            // SAFETY: cpuid_avx2 verified AVX2 support.
            return unsafe { avx2::inv_ntt_std_avx2(p) };
        }
    }
    #[cfg(all(
        feature = "simd",
        target_arch = "aarch64",
        target_feature = "neon",
        not(fast_ml_dsa_backend = "scalar")
    ))]
    {
        // SAFETY: NEON is baseline on all AArch64 CPUs.
        return unsafe { neon::inv_ntt_std_neon(p) };
    }
    #[allow(unreachable_code)]
    scalar::inv_ntt_std(p);
}

#[inline]
pub(crate) fn pointwise_mul(a: &Poly, b: &Poly, out: &mut Poly) {
    #[cfg(all(
        feature = "simd",
        target_arch = "x86_64",
        not(fast_ml_dsa_backend = "scalar"),
        not(fast_ml_dsa_backend = "avx2")
    ))]
    {
        if cpuid_avx512::get() {
            // SAFETY: cpuid_avx512 verified AVX-512F/VL/DQ/BW support.
            return unsafe { avx512::pointwise_mul_avx512(a, b, out) };
        }
    }
    #[cfg(all(
        feature = "simd",
        target_arch = "x86_64",
        not(fast_ml_dsa_backend = "scalar")
    ))]
    {
        if cpuid_avx2::get() {
            // SAFETY: cpuid_avx2 verified AVX2 support.
            return unsafe { avx2::pointwise_mul_avx2(a, b, out) };
        }
    }
    #[cfg(all(
        feature = "simd",
        target_arch = "aarch64",
        target_feature = "neon",
        not(fast_ml_dsa_backend = "scalar")
    ))]
    {
        // SAFETY: NEON is baseline on all AArch64 CPUs.
        return unsafe { neon::pointwise_mul_neon(a, b, out) };
    }
    #[allow(unreachable_code)]
    scalar::pointwise_mul(a, b, out);
}

#[inline]
pub(crate) fn pointwise_mul_acc(row: &[Poly], vec: &[Poly], out: &mut Poly) {
    #[cfg(all(
        feature = "simd",
        target_arch = "x86_64",
        not(fast_ml_dsa_backend = "scalar"),
        not(fast_ml_dsa_backend = "avx2")
    ))]
    {
        if cpuid_avx512::get() {
            // SAFETY: cpuid_avx512 verified AVX-512F/VL/DQ/BW support.
            return unsafe { avx512::pointwise_mul_acc_avx512(row, vec, out) };
        }
    }
    #[cfg(all(
        feature = "simd",
        target_arch = "x86_64",
        not(fast_ml_dsa_backend = "scalar")
    ))]
    {
        if cpuid_avx2::get() {
            // SAFETY: cpuid_avx2 verified AVX2 support.
            return unsafe { avx2::pointwise_mul_acc_avx2(row, vec, out) };
        }
    }
    #[cfg(all(
        feature = "simd",
        target_arch = "aarch64",
        target_feature = "neon",
        not(fast_ml_dsa_backend = "scalar")
    ))]
    {
        // SAFETY: NEON is baseline on all AArch64 CPUs.
        return unsafe { neon::pointwise_mul_acc_neon(row, vec, out) };
    }
    #[allow(unreachable_code)]
    scalar::pointwise_mul_acc(row, vec, out);
}

#[inline]
pub(crate) fn pointwise_mul_acc_sub(
    row: &[Poly],
    vec: &[Poly],
    c: &Poly,
    t1_2d: &Poly,
    out: &mut Poly,
) {
    #[cfg(all(
        feature = "simd",
        target_arch = "x86_64",
        not(fast_ml_dsa_backend = "scalar"),
        not(fast_ml_dsa_backend = "avx2")
    ))]
    {
        if cpuid_avx512::get() {
            // SAFETY: cpuid_avx512 verified AVX-512F/VL/DQ/BW support.
            return unsafe { avx512::pointwise_mul_acc_sub_avx512(row, vec, c, t1_2d, out) };
        }
    }
    #[cfg(all(
        feature = "simd",
        target_arch = "x86_64",
        not(fast_ml_dsa_backend = "scalar")
    ))]
    {
        if cpuid_avx2::get() {
            // SAFETY: cpuid_avx2 verified AVX2 support.
            return unsafe { avx2::pointwise_mul_acc_sub_avx2(row, vec, c, t1_2d, out) };
        }
    }
    #[cfg(all(
        feature = "simd",
        target_arch = "aarch64",
        target_feature = "neon",
        not(fast_ml_dsa_backend = "scalar")
    ))]
    {
        // SAFETY: NEON is baseline on all AArch64 CPUs.
        return unsafe { neon::pointwise_mul_acc_sub_neon(row, vec, c, t1_2d, out) };
    }
    #[allow(unreachable_code)]
    scalar::pointwise_mul_acc_sub(row, vec, c, t1_2d, out);
}

#[inline]
pub(crate) fn poly_add(a: &Poly, b: &Poly, out: &mut Poly) {
    #[cfg(all(
        feature = "simd",
        target_arch = "x86_64",
        not(fast_ml_dsa_backend = "scalar"),
        not(fast_ml_dsa_backend = "avx2")
    ))]
    {
        if cpuid_avx512::get() {
            // SAFETY: cpuid_avx512 verified AVX-512F/VL/DQ/BW support.
            return unsafe { avx512::poly_add_avx512(a, b, out) };
        }
    }
    #[cfg(all(
        feature = "simd",
        target_arch = "x86_64",
        not(fast_ml_dsa_backend = "scalar")
    ))]
    {
        if cpuid_avx2::get() {
            // SAFETY: cpuid_avx2 verified AVX2 support.
            return unsafe { avx2::poly_add_avx2(a, b, out) };
        }
    }
    #[cfg(all(
        feature = "simd",
        target_arch = "aarch64",
        target_feature = "neon",
        not(fast_ml_dsa_backend = "scalar")
    ))]
    {
        // SAFETY: NEON is baseline on all AArch64 CPUs.
        return unsafe { neon::poly_add_neon(a, b, out) };
    }
    #[allow(unreachable_code)]
    scalar::poly_add(a, b, out);
}

#[inline]
pub(crate) fn poly_sub(a: &Poly, b: &Poly, out: &mut Poly) {
    #[cfg(all(
        feature = "simd",
        target_arch = "x86_64",
        not(fast_ml_dsa_backend = "scalar"),
        not(fast_ml_dsa_backend = "avx2")
    ))]
    {
        if cpuid_avx512::get() {
            // SAFETY: cpuid_avx512 verified AVX-512F/VL/DQ/BW support.
            return unsafe { avx512::poly_sub_avx512(a, b, out) };
        }
    }
    #[cfg(all(
        feature = "simd",
        target_arch = "x86_64",
        not(fast_ml_dsa_backend = "scalar")
    ))]
    {
        if cpuid_avx2::get() {
            // SAFETY: cpuid_avx2 verified AVX2 support.
            return unsafe { avx2::poly_sub_avx2(a, b, out) };
        }
    }
    #[cfg(all(
        feature = "simd",
        target_arch = "aarch64",
        target_feature = "neon",
        not(fast_ml_dsa_backend = "scalar")
    ))]
    {
        // SAFETY: NEON is baseline on all AArch64 CPUs.
        return unsafe { neon::poly_sub_neon(a, b, out) };
    }
    #[allow(unreachable_code)]
    scalar::poly_sub(a, b, out);
}

#[inline]
pub(crate) fn reduce32_poly(p: &mut Poly) {
    #[cfg(all(
        feature = "simd",
        target_arch = "x86_64",
        not(fast_ml_dsa_backend = "scalar"),
        not(fast_ml_dsa_backend = "avx2")
    ))]
    {
        if cpuid_avx512::get() {
            // SAFETY: cpuid_avx512 verified AVX-512F/VL/DQ/BW support.
            return unsafe { avx512::reduce32_poly_avx512(p) };
        }
    }
    #[cfg(all(
        feature = "simd",
        target_arch = "x86_64",
        not(fast_ml_dsa_backend = "scalar")
    ))]
    {
        if cpuid_avx2::get() {
            // SAFETY: cpuid_avx2 verified AVX2 support.
            return unsafe { avx2::reduce32_poly_avx2(p) };
        }
    }
    #[cfg(all(
        feature = "simd",
        target_arch = "aarch64",
        target_feature = "neon",
        not(fast_ml_dsa_backend = "scalar")
    ))]
    {
        // SAFETY: NEON is baseline on all AArch64 CPUs.
        return unsafe { neon::reduce32_poly_neon(p) };
    }
    #[allow(unreachable_code)]
    scalar::reduce32_poly(p);
}

#[inline]
pub(crate) fn caddq_poly(p: &mut Poly) {
    #[cfg(all(
        feature = "simd",
        target_arch = "x86_64",
        not(fast_ml_dsa_backend = "scalar"),
        not(fast_ml_dsa_backend = "avx2")
    ))]
    {
        if cpuid_avx512::get() {
            // SAFETY: cpuid_avx512 verified AVX-512F/VL/DQ/BW support.
            return unsafe { avx512::caddq_poly_avx512(p) };
        }
    }
    #[cfg(all(
        feature = "simd",
        target_arch = "x86_64",
        not(fast_ml_dsa_backend = "scalar")
    ))]
    {
        if cpuid_avx2::get() {
            // SAFETY: cpuid_avx2 verified AVX2 support.
            return unsafe { avx2::caddq_poly_avx2(p) };
        }
    }
    #[cfg(all(
        feature = "simd",
        target_arch = "aarch64",
        target_feature = "neon",
        not(fast_ml_dsa_backend = "scalar")
    ))]
    {
        // SAFETY: NEON is baseline on all AArch64 CPUs.
        return unsafe { neon::caddq_poly_neon(p) };
    }
    #[allow(unreachable_code)]
    scalar::caddq_poly(p);
}

#[inline]
pub(crate) fn power2round(a: &Poly, a1: &mut Poly, a0: &mut Poly) {
    #[cfg(all(
        feature = "simd",
        target_arch = "x86_64",
        not(fast_ml_dsa_backend = "scalar"),
        not(fast_ml_dsa_backend = "avx2")
    ))]
    {
        if cpuid_avx512::get() {
            // SAFETY: cpuid_avx512 verified AVX-512F/VL/DQ/BW support.
            return unsafe { avx512::power2round_avx512(a, a1, a0) };
        }
    }
    #[cfg(all(
        feature = "simd",
        target_arch = "x86_64",
        not(fast_ml_dsa_backend = "scalar")
    ))]
    {
        if cpuid_avx2::get() {
            // SAFETY: cpuid_avx2 verified AVX2 support.
            return unsafe { avx2::power2round_avx2(a, a1, a0) };
        }
    }
    #[cfg(all(
        feature = "simd",
        target_arch = "aarch64",
        target_feature = "neon",
        not(fast_ml_dsa_backend = "scalar")
    ))]
    {
        // SAFETY: NEON is baseline on all AArch64 CPUs.
        return unsafe { neon::power2round_neon(a, a1, a0) };
    }
    #[allow(unreachable_code)]
    scalar::power2round(a, a1, a0);
}

#[inline]
pub(crate) fn decompose_32(a: &Poly, a1: &mut Poly, a0: &mut Poly) {
    #[cfg(all(
        feature = "simd",
        target_arch = "x86_64",
        not(fast_ml_dsa_backend = "scalar"),
        not(fast_ml_dsa_backend = "avx2")
    ))]
    {
        if cpuid_avx512::get() {
            // SAFETY: cpuid_avx512 verified AVX-512F/VL/DQ/BW support.
            return unsafe { avx512::decompose_32_avx512(a, a1, a0) };
        }
    }
    #[cfg(all(
        feature = "simd",
        target_arch = "x86_64",
        not(fast_ml_dsa_backend = "scalar")
    ))]
    {
        if cpuid_avx2::get() {
            // SAFETY: cpuid_avx2 verified AVX2 support.
            return unsafe { avx2::decompose_32_avx2(a, a1, a0) };
        }
    }
    #[cfg(all(
        feature = "simd",
        target_arch = "aarch64",
        target_feature = "neon",
        not(fast_ml_dsa_backend = "scalar")
    ))]
    {
        // SAFETY: NEON is baseline on all AArch64 CPUs.
        return unsafe { neon::decompose_32_neon(a, a1, a0) };
    }
    #[allow(unreachable_code)]
    scalar::decompose_32(a, a1, a0);
}

#[inline]
pub(crate) fn decompose_88(a: &Poly, a1: &mut Poly, a0: &mut Poly) {
    #[cfg(all(
        feature = "simd",
        target_arch = "x86_64",
        not(fast_ml_dsa_backend = "scalar"),
        not(fast_ml_dsa_backend = "avx2")
    ))]
    {
        if cpuid_avx512::get() {
            // SAFETY: cpuid_avx512 verified AVX-512F/VL/DQ/BW support.
            return unsafe { avx512::decompose_88_avx512(a, a1, a0) };
        }
    }
    #[cfg(all(
        feature = "simd",
        target_arch = "x86_64",
        not(fast_ml_dsa_backend = "scalar")
    ))]
    {
        if cpuid_avx2::get() {
            // SAFETY: cpuid_avx2 verified AVX2 support.
            return unsafe { avx2::decompose_88_avx2(a, a1, a0) };
        }
    }
    #[cfg(all(
        feature = "simd",
        target_arch = "aarch64",
        target_feature = "neon",
        not(fast_ml_dsa_backend = "scalar")
    ))]
    {
        // SAFETY: NEON is baseline on all AArch64 CPUs.
        return unsafe { neon::decompose_88_neon(a, a1, a0) };
    }
    #[allow(unreachable_code)]
    scalar::decompose_88(a, a1, a0);
}

#[inline]
pub(crate) fn make_hint_32(a0: &Poly, a1: &Poly, out_indices: &mut [u8], written: usize) -> usize {
    #[cfg(all(
        feature = "simd",
        target_arch = "x86_64",
        not(fast_ml_dsa_backend = "scalar"),
        not(fast_ml_dsa_backend = "avx2")
    ))]
    {
        if cpuid_avx512::get() {
            // SAFETY: cpuid_avx512 verified AVX-512F/VL/DQ/BW support.
            return unsafe { avx512::make_hint_32_avx512(a0, a1, out_indices, written) };
        }
    }
    #[cfg(all(
        feature = "simd",
        target_arch = "x86_64",
        not(fast_ml_dsa_backend = "scalar")
    ))]
    {
        if cpuid_avx2::get() {
            // SAFETY: cpuid_avx2 verified AVX2 support.
            return unsafe { avx2::make_hint_32_avx2(a0, a1, out_indices, written) };
        }
    }
    #[cfg(all(
        feature = "simd",
        target_arch = "aarch64",
        target_feature = "neon",
        not(fast_ml_dsa_backend = "scalar")
    ))]
    {
        // SAFETY: NEON is baseline on all AArch64 CPUs.
        return unsafe { neon::make_hint_32_neon(a0, a1, out_indices, written) };
    }
    #[allow(unreachable_code)]
    scalar::make_hint_32(a0, a1, out_indices, written)
}

#[inline]
pub(crate) fn make_hint_88(a0: &Poly, a1: &Poly, out_indices: &mut [u8], written: usize) -> usize {
    #[cfg(all(
        feature = "simd",
        target_arch = "x86_64",
        not(fast_ml_dsa_backend = "scalar"),
        not(fast_ml_dsa_backend = "avx2")
    ))]
    {
        if cpuid_avx512::get() {
            // SAFETY: cpuid_avx512 verified AVX-512F/VL/DQ/BW support.
            return unsafe { avx512::make_hint_88_avx512(a0, a1, out_indices, written) };
        }
    }
    #[cfg(all(
        feature = "simd",
        target_arch = "x86_64",
        not(fast_ml_dsa_backend = "scalar")
    ))]
    {
        if cpuid_avx2::get() {
            // SAFETY: cpuid_avx2 verified AVX2 support.
            return unsafe { avx2::make_hint_88_avx2(a0, a1, out_indices, written) };
        }
    }
    #[cfg(all(
        feature = "simd",
        target_arch = "aarch64",
        target_feature = "neon",
        not(fast_ml_dsa_backend = "scalar")
    ))]
    {
        // SAFETY: NEON is baseline on all AArch64 CPUs.
        return unsafe { neon::make_hint_88_neon(a0, a1, out_indices, written) };
    }
    #[allow(unreachable_code)]
    scalar::make_hint_88(a0, a1, out_indices, written)
}

#[inline]
pub(crate) fn use_hint_32(a: &Poly, hint_indices: &[u8], out: &mut Poly) {
    #[cfg(all(
        feature = "simd",
        target_arch = "x86_64",
        not(fast_ml_dsa_backend = "scalar"),
        not(fast_ml_dsa_backend = "avx2")
    ))]
    {
        if cpuid_avx512::get() {
            // SAFETY: cpuid_avx512 verified AVX-512F/VL/DQ/BW support.
            return unsafe { avx512::use_hint_32_avx512(a, hint_indices, out) };
        }
    }
    #[cfg(all(
        feature = "simd",
        target_arch = "x86_64",
        not(fast_ml_dsa_backend = "scalar")
    ))]
    {
        if cpuid_avx2::get() {
            // SAFETY: cpuid_avx2 verified AVX2 support.
            return unsafe { avx2::use_hint_32_avx2(a, hint_indices, out) };
        }
    }
    #[cfg(all(
        feature = "simd",
        target_arch = "aarch64",
        target_feature = "neon",
        not(fast_ml_dsa_backend = "scalar")
    ))]
    {
        // SAFETY: NEON is baseline on all AArch64 CPUs.
        return unsafe { neon::use_hint_32_neon(a, hint_indices, out) };
    }
    #[allow(unreachable_code)]
    scalar::use_hint_32(a, hint_indices, out);
}

#[inline]
pub(crate) fn use_hint_88(a: &Poly, hint_indices: &[u8], out: &mut Poly) {
    #[cfg(all(
        feature = "simd",
        target_arch = "x86_64",
        not(fast_ml_dsa_backend = "scalar"),
        not(fast_ml_dsa_backend = "avx2")
    ))]
    {
        if cpuid_avx512::get() {
            // SAFETY: cpuid_avx512 verified AVX-512F/VL/DQ/BW support.
            return unsafe { avx512::use_hint_88_avx512(a, hint_indices, out) };
        }
    }
    #[cfg(all(
        feature = "simd",
        target_arch = "x86_64",
        not(fast_ml_dsa_backend = "scalar")
    ))]
    {
        if cpuid_avx2::get() {
            // SAFETY: cpuid_avx2 verified AVX2 support.
            return unsafe { avx2::use_hint_88_avx2(a, hint_indices, out) };
        }
    }
    #[cfg(all(
        feature = "simd",
        target_arch = "aarch64",
        target_feature = "neon",
        not(fast_ml_dsa_backend = "scalar")
    ))]
    {
        // SAFETY: NEON is baseline on all AArch64 CPUs.
        return unsafe { neon::use_hint_88_neon(a, hint_indices, out) };
    }
    #[allow(unreachable_code)]
    scalar::use_hint_88(a, hint_indices, out);
}

#[inline]
pub(crate) fn chknorm(p: &Poly, bound: i32) -> bool {
    #[cfg(all(
        feature = "simd",
        target_arch = "x86_64",
        not(fast_ml_dsa_backend = "scalar"),
        not(fast_ml_dsa_backend = "avx2")
    ))]
    {
        if cpuid_avx512::get() {
            // SAFETY: cpuid_avx512 verified AVX-512F/VL/DQ/BW support.
            return unsafe { avx512::chknorm_avx512(p, bound) };
        }
    }
    #[cfg(all(
        feature = "simd",
        target_arch = "x86_64",
        not(fast_ml_dsa_backend = "scalar")
    ))]
    {
        if cpuid_avx2::get() {
            // SAFETY: cpuid_avx2 verified AVX2 support.
            return unsafe { avx2::chknorm_avx2(p, bound) };
        }
    }
    #[cfg(all(
        feature = "simd",
        target_arch = "aarch64",
        target_feature = "neon",
        not(fast_ml_dsa_backend = "scalar")
    ))]
    {
        // SAFETY: NEON is baseline on all AArch64 CPUs.
        return unsafe { neon::chknorm_neon(p, bound) };
    }
    #[allow(unreachable_code)]
    scalar::chknorm(p, bound)
}

#[inline]
pub(crate) fn rej_uniform(out: &mut [i32; 256], filled: usize, buf: &[u8]) -> usize {
    #[cfg(all(
        feature = "simd",
        target_arch = "x86_64",
        not(fast_ml_dsa_backend = "scalar"),
        not(fast_ml_dsa_backend = "avx2")
    ))]
    {
        if cpuid_avx512::get() {
            // SAFETY: cpuid_avx512 verified AVX-512F/VL/DQ/BW support.
            return unsafe { avx512::rej_uniform_avx512(out, filled, buf) };
        }
    }
    #[cfg(all(
        feature = "simd",
        target_arch = "x86_64",
        not(fast_ml_dsa_backend = "scalar")
    ))]
    {
        if cpuid_avx2::get() {
            // SAFETY: cpuid_avx2 verified AVX2 support.
            return unsafe { avx2::rej_uniform_avx2(out, filled, buf) };
        }
    }
    scalar::rej_uniform(out, filled, buf)
}

#[inline]
pub(crate) fn rej_eta2(out: &mut [i32; 256], filled: usize, buf: &[u8]) -> usize {
    #[cfg(all(
        feature = "simd",
        target_arch = "x86_64",
        not(fast_ml_dsa_backend = "scalar"),
        not(fast_ml_dsa_backend = "avx2")
    ))]
    {
        if cpuid_avx512::get() {
            // SAFETY: cpuid_avx512 verified AVX-512F/VL/DQ/BW support.
            return unsafe { avx512::rej_eta2_avx512(out, filled, buf) };
        }
    }
    #[cfg(all(
        feature = "simd",
        target_arch = "x86_64",
        not(fast_ml_dsa_backend = "scalar")
    ))]
    {
        if cpuid_avx2::get() {
            // SAFETY: cpuid_avx2 verified AVX2 support.
            return unsafe { avx2::rej_eta2_avx2(out, filled, buf) };
        }
    }
    scalar::rej_eta2(out, filled, buf)
}

#[inline]
pub(crate) fn rej_eta4(out: &mut [i32; 256], filled: usize, buf: &[u8]) -> usize {
    #[cfg(all(
        feature = "simd",
        target_arch = "x86_64",
        not(fast_ml_dsa_backend = "scalar"),
        not(fast_ml_dsa_backend = "avx2")
    ))]
    {
        if cpuid_avx512::get() {
            // SAFETY: cpuid_avx512 verified AVX-512F/VL/DQ/BW support.
            return unsafe { avx512::rej_eta4_avx512(out, filled, buf) };
        }
    }
    #[cfg(all(
        feature = "simd",
        target_arch = "x86_64",
        not(fast_ml_dsa_backend = "scalar")
    ))]
    {
        if cpuid_avx2::get() {
            // SAFETY: cpuid_avx2 verified AVX2 support.
            return unsafe { avx2::rej_eta4_avx2(out, filled, buf) };
        }
    }
    scalar::rej_eta4(out, filled, buf)
}

#[inline]
pub(crate) fn pack_z18(p: &Poly, out: &mut [u8]) {
    #[cfg(all(
        feature = "simd",
        target_arch = "x86_64",
        not(fast_ml_dsa_backend = "scalar"),
        not(fast_ml_dsa_backend = "avx2")
    ))]
    {
        if cpuid_avx512::get() {
            // SAFETY: cpuid_avx512 verified AVX-512F/VL/DQ/BW support; `pack_z18_avx512` checks `out.len()`.
            return unsafe { avx512::pack_z18_avx512(p, out) };
        }
    }
    #[cfg(all(
        feature = "simd",
        target_arch = "x86_64",
        not(fast_ml_dsa_backend = "scalar")
    ))]
    {
        if cpuid_avx2::get() {
            // SAFETY: cpuid_avx2 verified AVX2 support; `pack_z18_avx2` checks `out.len()`.
            return unsafe { avx2::pack_z18_avx2(p, out) };
        }
    }
    crate::packing::pack_z18_scalar(p, out);
}

#[inline]
pub(crate) fn unpack_z18(bytes: &[u8], out: &mut Poly) {
    #[cfg(all(
        feature = "simd",
        target_arch = "x86_64",
        not(fast_ml_dsa_backend = "scalar"),
        not(fast_ml_dsa_backend = "avx2")
    ))]
    {
        if cpuid_avx512::get() {
            // SAFETY: cpuid_avx512 verified AVX-512F/VL/DQ/BW support; `unpack_z18_avx512` checks `bytes.len()`.
            return unsafe { avx512::unpack_z18_avx512(bytes, out) };
        }
    }
    #[cfg(all(
        feature = "simd",
        target_arch = "x86_64",
        not(fast_ml_dsa_backend = "scalar")
    ))]
    {
        if cpuid_avx2::get() {
            // SAFETY: cpuid_avx2 verified AVX2 support.
            return unsafe { avx2::unpack_z18_avx2(bytes, out) };
        }
    }
    #[cfg(all(
        feature = "simd",
        target_arch = "aarch64",
        target_feature = "neon",
        not(fast_ml_dsa_backend = "scalar")
    ))]
    {
        // SAFETY: NEON is baseline on all AArch64 CPUs.
        return unsafe { neon::unpack_z18_neon(bytes, out) };
    }
    #[allow(unreachable_code)]
    crate::packing::unpack_z18_scalar(bytes, out);
}

#[inline]
pub(crate) fn pack_z20(p: &Poly, out: &mut [u8]) {
    #[cfg(all(
        feature = "simd",
        target_arch = "x86_64",
        not(fast_ml_dsa_backend = "scalar"),
        not(fast_ml_dsa_backend = "avx2")
    ))]
    {
        if cpuid_avx512::get() {
            // SAFETY: cpuid_avx512 verified AVX-512F/VL/DQ/BW support; `pack_z20_avx512` checks `out.len()`.
            return unsafe { avx512::pack_z20_avx512(p, out) };
        }
    }
    #[cfg(all(
        feature = "simd",
        target_arch = "x86_64",
        not(fast_ml_dsa_backend = "scalar")
    ))]
    {
        if cpuid_avx2::get() {
            // SAFETY: cpuid_avx2 verified AVX2 support; `pack_z20_avx2` checks `out.len()`.
            return unsafe { avx2::pack_z20_avx2(p, out) };
        }
    }
    crate::packing::pack_z20_scalar(p, out);
}

#[inline]
pub(crate) fn unpack_z20(bytes: &[u8], out: &mut Poly) {
    #[cfg(all(
        feature = "simd",
        target_arch = "x86_64",
        not(fast_ml_dsa_backend = "scalar"),
        not(fast_ml_dsa_backend = "avx2")
    ))]
    {
        if cpuid_avx512::get() {
            // SAFETY: cpuid_avx512 verified AVX-512F/VL/DQ/BW support; `unpack_z20_avx512` checks `bytes.len()`.
            return unsafe { avx512::unpack_z20_avx512(bytes, out) };
        }
    }
    #[cfg(all(
        feature = "simd",
        target_arch = "x86_64",
        not(fast_ml_dsa_backend = "scalar")
    ))]
    {
        if cpuid_avx2::get() {
            // SAFETY: cpuid_avx2 verified AVX2 support.
            return unsafe { avx2::unpack_z20_avx2(bytes, out) };
        }
    }
    #[cfg(all(
        feature = "simd",
        target_arch = "aarch64",
        target_feature = "neon",
        not(fast_ml_dsa_backend = "scalar")
    ))]
    {
        // SAFETY: NEON is baseline on all AArch64 CPUs.
        return unsafe { neon::unpack_z20_neon(bytes, out) };
    }
    #[allow(unreachable_code)]
    crate::packing::unpack_z20_scalar(bytes, out);
}

#[inline]
pub(crate) fn pack_w1_4(p: &Poly, out: &mut [u8]) {
    #[cfg(all(
        feature = "simd",
        target_arch = "x86_64",
        not(fast_ml_dsa_backend = "scalar"),
        not(fast_ml_dsa_backend = "avx2")
    ))]
    {
        if cpuid_avx512::get() {
            // SAFETY: cpuid_avx512 verified AVX-512F/VL/DQ/BW support; `pack_w1_4_avx512` checks `out.len()`.
            return unsafe { avx512::pack_w1_4_avx512(p, out) };
        }
    }
    #[cfg(all(
        feature = "simd",
        target_arch = "x86_64",
        not(fast_ml_dsa_backend = "scalar")
    ))]
    {
        if cpuid_avx2::get() {
            // SAFETY: cpuid_avx2 verified AVX2 support.
            return unsafe { avx2::pack_w1_4_avx2(p, out) };
        }
    }
    #[cfg(all(
        feature = "simd",
        target_arch = "aarch64",
        target_feature = "neon",
        not(fast_ml_dsa_backend = "scalar")
    ))]
    {
        // SAFETY: NEON is baseline on all AArch64 CPUs.
        return unsafe { neon::pack_w1_4_neon(p, out) };
    }
    #[allow(unreachable_code)]
    crate::packing::pack_w1_4_scalar(p, out);
}

#[inline]
pub(crate) fn pack_w1_6(p: &Poly, out: &mut [u8]) {
    #[cfg(all(
        feature = "simd",
        target_arch = "x86_64",
        not(fast_ml_dsa_backend = "scalar"),
        not(fast_ml_dsa_backend = "avx2")
    ))]
    {
        if cpuid_avx512::get() {
            // SAFETY: cpuid_avx512 verified AVX-512F/VL/DQ/BW support; `pack_w1_6_avx512` checks `out.len()`.
            return unsafe { avx512::pack_w1_6_avx512(p, out) };
        }
    }
    #[cfg(all(
        feature = "simd",
        target_arch = "x86_64",
        not(fast_ml_dsa_backend = "scalar")
    ))]
    {
        if cpuid_avx2::get() {
            // SAFETY: cpuid_avx2 verified AVX2 support; `pack_w1_6_avx2` checks `out.len()`.
            return unsafe { avx2::pack_w1_6_avx2(p, out) };
        }
    }
    crate::packing::pack_w1_6_scalar(p, out);
}

#[inline]
pub(crate) fn unpack_t1_shiftl13(bytes: &[u8], out: &mut Poly) {
    #[cfg(all(
        feature = "simd",
        target_arch = "x86_64",
        not(fast_ml_dsa_backend = "scalar"),
        not(fast_ml_dsa_backend = "avx2")
    ))]
    {
        if cpuid_avx512::get() {
            // SAFETY: cpuid_avx512 verified AVX-512F/VL/DQ/BW support; `unpack_t1_shiftl13_avx512` checks `bytes.len()`.
            return unsafe { avx512::unpack_t1_shiftl13_avx512(bytes, out) };
        }
    }
    #[cfg(all(
        feature = "simd",
        target_arch = "x86_64",
        not(fast_ml_dsa_backend = "scalar")
    ))]
    {
        if cpuid_avx2::get() {
            // SAFETY: cpuid_avx2 verified AVX2 support.
            return unsafe { avx2::unpack_t1_shiftl13_avx2(bytes, out) };
        }
    }
    #[cfg(all(
        feature = "simd",
        target_arch = "aarch64",
        target_feature = "neon",
        not(fast_ml_dsa_backend = "scalar")
    ))]
    {
        // SAFETY: NEON is baseline on all AArch64 CPUs.
        return unsafe { neon::unpack_t1_shiftl13_neon(bytes, out) };
    }
    #[allow(unreachable_code)]
    crate::packing::unpack_t1_shiftl13_scalar(bytes, out);
}
