//! Keccak-f\[1600\] / SHAKE128 / SHAKE256 dispatch (AVX-512 x8, AVX2 x4, NEON x2, scalar x1).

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

#[allow(unused_imports)]
pub(crate) use scalar::{
    SHAKE128_RATE, SHAKE256_RATE, Shake128State, Shake256State, keccak_f1600_x1,
};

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

/// Expand up to 8 SHAKE128 streams (`rho || s[i] || r[i]`, 34 bytes each) for `ExpandA`,
/// writing `5 * 168 = 840` bytes into each active output buffer.
#[inline]
pub(crate) fn shake128_34_x8_5blk(
    rho: &[u8; 32],
    sr: &[(u8, u8); 8],
    outs: &mut [[u8; 5 * SHAKE128_RATE]; 8],
    active: usize,
) {
    debug_assert!(active <= 8);
    #[cfg(all(
        feature = "simd",
        target_arch = "x86_64",
        not(fast_ml_dsa_backend = "scalar"),
        not(fast_ml_dsa_backend = "avx2")
    ))]
    {
        if cpuid_avx512::get() {
            // SAFETY: cpuid_avx512 verified AVX-512F/VL/DQ/BW support.
            unsafe { avx512::shake128_34_x8_5blk(rho, sr, outs, active) };
            return;
        }
    }
    #[cfg(all(
        feature = "simd",
        target_arch = "x86_64",
        not(fast_ml_dsa_backend = "scalar")
    ))]
    {
        if cpuid_avx2::get() {
            let mut idx = 0usize;
            while idx < active {
                let cnt = (active - idx).min(4);
                let mut sr4 = [(0u8, 0u8); 4];
                sr4[..cnt].copy_from_slice(&sr[idx..idx + cnt]);
                // SAFETY: cpuid_avx2 verified AVX2 support; `outs[idx..idx + cnt]` has length `cnt`.
                unsafe { avx2::shake128_34_x4_5blk(rho, &sr4, &mut outs[idx..idx + cnt], cnt) };
                idx += cnt;
            }
            return;
        }
    }
    #[cfg(all(
        feature = "simd",
        target_arch = "aarch64",
        target_feature = "neon",
        not(fast_ml_dsa_backend = "scalar")
    ))]
    {
        let mut idx = 0usize;
        while idx < active {
            let cnt = (active - idx).min(2);
            let mut sr2 = [(0u8, 0u8); 2];
            sr2[..cnt].copy_from_slice(&sr[idx..idx + cnt]);
            // SAFETY: NEON is baseline on aarch64 and `outs[idx..idx + cnt]` has length `cnt <= 2`.
            unsafe { neon::shake128_34_x2_5blk(rho, &sr2, &mut outs[idx..idx + cnt], cnt) };
            idx += cnt;
        }
        return;
    }
    #[allow(unreachable_code)]
    for i in 0..active {
        let _ = scalar::shake128_34_squeeze_blocks::<5>(rho, sr[i].0, sr[i].1, &mut outs[i]);
    }
}

/// Expand up to 8 SHAKE256 streams (`rhop || nonce[i]`, 66 bytes each),
/// writing `BLOCKS * 136` bytes into each active output buffer.
#[inline]
pub(crate) fn shake256_66_x8_blocks<const BLOCKS: usize, const BUF_LEN: usize>(
    rhop: &[u8; 64],
    nonces: &[u16; 8],
    outs: &mut [[u8; BUF_LEN]],
    active: usize,
) {
    debug_assert!(active <= 8 && outs.len() >= active && BUF_LEN == BLOCKS * SHAKE256_RATE);
    #[cfg(all(
        feature = "simd",
        target_arch = "x86_64",
        not(fast_ml_dsa_backend = "scalar"),
        not(fast_ml_dsa_backend = "avx2")
    ))]
    {
        if cpuid_avx512::get() {
            // SAFETY: cpuid_avx512 verified AVX-512F/VL/DQ/BW support.
            unsafe {
                avx512::shake256_66_x8_blocks::<BLOCKS, BUF_LEN>(rhop, nonces, outs, active);
            }
            return;
        }
    }
    #[cfg(all(
        feature = "simd",
        target_arch = "x86_64",
        not(fast_ml_dsa_backend = "scalar")
    ))]
    {
        if cpuid_avx2::get() {
            let mut idx = 0usize;
            while idx < active {
                let cnt = (active - idx).min(4);
                let mut n4 = [0u16; 4];
                n4[..cnt].copy_from_slice(&nonces[idx..idx + cnt]);
                // SAFETY: cpuid_avx2 verified AVX2 support.
                unsafe {
                    avx2::shake256_66_x4_blocks::<BLOCKS, BUF_LEN>(
                        rhop,
                        &n4,
                        &mut outs[idx..idx + cnt],
                        cnt,
                    );
                }
                idx += cnt;
            }
            return;
        }
    }
    #[cfg(all(
        feature = "simd",
        target_arch = "aarch64",
        target_feature = "neon",
        not(fast_ml_dsa_backend = "scalar")
    ))]
    {
        let mut idx = 0usize;
        while idx < active {
            let cnt = (active - idx).min(2);
            let mut n2 = [0u16; 2];
            n2[..cnt].copy_from_slice(&nonces[idx..idx + cnt]);
            // SAFETY: NEON is baseline on aarch64 and `outs[idx..idx + cnt]` has length `cnt <= 2`.
            unsafe {
                neon::shake256_66_x2_blocks::<BLOCKS, BUF_LEN>(
                    rhop,
                    &n2,
                    &mut outs[idx..idx + cnt],
                    cnt,
                );
            }
            idx += cnt;
        }
        return;
    }
    #[allow(unreachable_code)]
    for i in 0..active {
        let _ = scalar::shake256_66_squeeze_blocks::<BLOCKS>(rhop, nonces[i], &mut outs[i]);
    }
}

/// Squeeze `out` from `SHAKE256(a || b)`.
#[inline]
pub(crate) fn shake256_2(a: &[u8], b: &[u8], out: &mut [u8]) {
    let mut st = Shake256State::new();
    st.absorb(a);
    st.absorb(b);
    st.finalize();
    st.squeeze(out);
}

/// Squeeze `out` from `SHAKE256(a || b || c)`.
#[inline]
pub(crate) fn shake256_3(a: &[u8], b: &[u8], c: &[u8], out: &mut [u8]) {
    let mut st = Shake256State::new();
    st.absorb(a);
    st.absorb(b);
    st.absorb(c);
    st.finalize();
    st.squeeze(out);
}
