//! FIPS 204 sampling routines (`ExpandA`, `ExpandS`, `ExpandMask`, `SampleInBall`)
//! using batched multi-way Keccak-f\[1600\] and SIMD rejection sampling.

use crate::{
    keccak::{self, SHAKE128_RATE, SHAKE256_RATE, Shake256State},
    param::ParamSpec,
    poly::Poly,
    simd,
};

#[cfg(feature = "zeroize")]
use zeroize::Zeroizing;

/// Sample a single polynomial with `rej_ntt_poly` fallback (only triggered if 840 bytes
/// fail to yield 256 elements < Q, probability ~10^-44).
#[cold]
#[inline(never)]
fn rej_ntt_poly_fallback(rho: &[u8; 32], s: u8, r: u8, out: &mut Poly, mut filled: usize) {
    let mut st = keccak::scalar::shake128_34_squeeze_blocks::<5>(rho, s, r, &mut [0u8; 5 * SHAKE128_RATE]);
    let mut block = [0u8; SHAKE128_RATE];
    while filled < 256 {
        st.squeeze_block(&mut block);
        filled = simd::rej_uniform(&mut out.0, filled, &block);
    }
}

/// Sample a single polynomial with `rej_bounded_poly` fallback (for `eta = 2` or `eta = 4`).
#[cold]
#[inline(never)]
fn rej_bounded_poly_fallback<const BLOCKS: usize, const BUF_LEN: usize>(
    rhop: &[u8; 64],
    nonce: u16,
    eta: usize,
    out: &mut Poly,
    mut filled: usize,
) {
    debug_assert_eq!(BUF_LEN, BLOCKS * SHAKE256_RATE);
    let mut st = {
        #[cfg(feature = "zeroize")]
        let mut dummy = Zeroizing::new([0u8; BUF_LEN]);
        #[cfg(not(feature = "zeroize"))]
        let mut dummy = [0u8; BUF_LEN];
        keccak::scalar::shake256_66_squeeze_blocks::<BLOCKS>(rhop, nonce, dummy.as_mut_slice())
    };
    #[cfg(feature = "zeroize")]
    let mut block = Zeroizing::new([0u8; SHAKE256_RATE]);
    #[cfg(not(feature = "zeroize"))]
    let mut block = [0u8; SHAKE256_RATE];
    while filled < 256 {
        #[cfg(feature = "zeroize")]
        st.squeeze_block(&mut *block);
        #[cfg(not(feature = "zeroize"))]
        st.squeeze_block(&mut block);
        filled = if eta == 2 {
            simd::rej_eta2(&mut out.0, filled, block.as_slice())
        } else {
            simd::rej_eta4(&mut out.0, filled, block.as_slice())
        };
    }
}

/// Expand the full `K x L` matrix `A_hat` (row-major) in place using 8-way batched SHAKE128.
pub(crate) fn expand_a_into<P: ParamSpec>(rho: &[u8; 32], a_hat: &mut [Poly]) {
    debug_assert_eq!(a_hat.len(), P::K * P::L);
    let total = P::K * P::L;
    let mut sr = [(0u8, 0u8); 8];
    let mut bufs = [[0u8; 5 * SHAKE128_RATE]; 8];

    let mut idx = 0usize;
    while idx < total {
        let count = (total - idx).min(8);
        for lane in 0..count {
            let entry = idx + lane;
            let r = (entry / P::L) as u8;
            let s = (entry % P::L) as u8;
            sr[lane] = (s, r);
        }
        keccak::shake128_34_x8_5blk(rho, &sr, &mut bufs, count);
        for lane in 0..count {
            let out = &mut a_hat[idx + lane];
            let filled = simd::rej_uniform(&mut out.0, 0, &bufs[lane]);
            if filled < 256 {
                rej_ntt_poly_fallback(rho, sr[lane].0, sr[lane].1, out, filled);
            }
        }
        idx += count;
    }
}

/// Streaming cold verification helper: computes `w'_approx = A_hat * z_hat - c_hat * t1_2d_hat`
/// directly from `rho`, `z_hat`, `c_hat`, `t1_2d_hat` without storing the `K x L` matrix `A_hat`.
/// Batches across rows in full groups of 8 polynomials via multi-way Keccak-f\[1600\]
/// (2 calls for ML-DSA-44, 4 for ML-DSA-65, 7 for ML-DSA-87 instead of `K` partially filled calls).
pub(crate) fn expand_a_mul_acc_sub<P: ParamSpec>(
    rho: &[u8; 32],
    z_hat: &[Poly],
    c_hat: &Poly,
    t1_2d_hat: &[Poly],
    out: &mut [Poly],
) {
    debug_assert_eq!(z_hat.len(), P::L);
    debug_assert_eq!(t1_2d_hat.len(), P::K);
    debug_assert_eq!(out.len(), P::K);

    let total = P::K * P::L;
    let mut sr = [(0u8, 0u8); 8];
    let mut rs = [(0usize, 0usize); 8];
    let mut bufs = [[0u8; 5 * SHAKE128_RATE]; 8];
    let mut a_poly = Poly::ZERO;
    let mut prod = Poly::ZERO;

    // Initialize out[r] = -c_hat * t1_2d_hat[r] (sum of <= L+1 terms in (-Q, Q) stays << i32::MAX).
    for r in 0..P::K {
        simd::pointwise_mul(c_hat, &t1_2d_hat[r], &mut prod);
        for i in 0..256 {
            out[r].0[i] = -prod.0[i];
        }
    }

    let mut idx = 0usize;
    while idx < total {
        let count = (total - idx).min(8);
        for lane in 0..count {
            let entry = idx + lane;
            let r = entry / P::L;
            let s = entry % P::L;
            sr[lane] = (s as u8, r as u8);
            rs[lane] = (r, s);
        }
        keccak::shake128_34_x8_5blk(rho, &sr, &mut bufs, count);
        for lane in 0..count {
            let filled = simd::rej_uniform(&mut a_poly.0, 0, &bufs[lane]);
            if filled < 256 {
                rej_ntt_poly_fallback(rho, sr[lane].0, sr[lane].1, &mut a_poly, filled);
            }
            let (r, s) = rs[lane];
            simd::pointwise_mul(&a_poly, &z_hat[s], &mut prod);
            let dst = &mut out[r].0;
            for (d, &p) in dst.iter_mut().zip(prod.0.iter()) {
                *d += p;
            }
        }
        idx += count;
    }

    for row in out.iter_mut() {
        simd::reduce32_poly(row);
    }
}

/// Expand both `s1` (`L` polys, nonces `0..L`) and `s2` (`K` polys, nonces `L..L+K`) in place.
/// Uses 1 SHAKE256 block (136 B) for `eta = 2` and 2 blocks (272 B) for `eta = 4`.
pub(crate) fn expand_s_into<P: ParamSpec>(rhop: &[u8; 64], s1: &mut [Poly], s2: &mut [Poly]) {
    debug_assert_eq!(s1.len(), P::L);
    debug_assert_eq!(s2.len(), P::K);
    if P::ETA == 2 {
        expand_s_blocks::<1, SHAKE256_RATE>(rhop, 2, s1, s2);
    } else {
        expand_s_blocks::<2, { 2 * SHAKE256_RATE }>(rhop, 4, s1, s2);
    }
}

fn expand_s_blocks<const BLOCKS: usize, const BUF_LEN: usize>(
    rhop: &[u8; 64],
    eta: usize,
    s1: &mut [Poly],
    s2: &mut [Poly],
) {
    let l = s1.len();
    let total = l + s2.len();
    let mut nonces = [0u16; 8];
    #[cfg(feature = "zeroize")]
    let mut bufs = Zeroizing::new([[0u8; BUF_LEN]; 8]);
    #[cfg(not(feature = "zeroize"))]
    let mut bufs = [[0u8; BUF_LEN]; 8];

    let mut idx = 0usize;
    while idx < total {
        let count = (total - idx).min(8);
        for lane in 0..count {
            nonces[lane] = (idx + lane) as u16;
        }
        keccak::shake256_66_x8_blocks::<BLOCKS, BUF_LEN>(rhop, &nonces, &mut bufs[..count], count);
        for lane in 0..count {
            let entry = idx + lane;
            let dst = if entry < l {
                &mut s1[entry]
            } else {
                &mut s2[entry - l]
            };
            let filled = if eta == 2 {
                simd::rej_eta2(&mut dst.0, 0, &bufs[lane])
            } else {
                simd::rej_eta4(&mut dst.0, 0, &bufs[lane])
            };
            if filled < 256 {
                rej_bounded_poly_fallback::<BLOCKS, BUF_LEN>(rhop, nonces[lane], eta, dst, filled);
            }
        }
        idx += count;
    }
}

/// Expand all `L` masking polynomials `y` (nonces `kappa..kappa+L`) in a single
/// batched multi-way SHAKE256 call (`L <= 7 <= 8` across all FIPS 204 parameter sets).
pub(crate) fn expand_mask_into<P: ParamSpec>(rhopp: &[u8; 64], kappa: u16, y: &mut [Poly]) {
    debug_assert_eq!(y.len(), P::L);
    debug_assert!(P::L <= 8);

    // Both Z_POLY_BYTES = 576 (ML-DSA-44) and 640 (ML-DSA-65/87) fit in 5 SHAKE256 blocks (680 B).
    let mut nonces = [0u16; 8];
    for r in 0..P::L {
        nonces[r] = kappa + r as u16;
    }
    #[cfg(feature = "zeroize")]
    let mut bufs = Zeroizing::new([[0u8; 5 * SHAKE256_RATE]; 8]);
    #[cfg(not(feature = "zeroize"))]
    let mut bufs = [[0u8; 5 * SHAKE256_RATE]; 8];
    keccak::shake256_66_x8_blocks::<5, { 5 * SHAKE256_RATE }>(rhopp, &nonces, &mut bufs[..P::L], P::L);

    if P::Z_POLY_BYTES == 576 {
        for r in 0..P::L {
            simd::unpack_z18(&bufs[r][..576], &mut y[r]);
        }
    } else {
        for r in 0..P::L {
            simd::unpack_z20(&bufs[r][..640], &mut y[r]);
        }
    }
}

/// FIPS 204 Algorithm 29 `SampleInBall`.
/// Writes a challenge polynomial with `tau` nonzero entries in `{-1, +1}` into `c`.
pub(crate) fn sample_in_ball(c_tilde: &[u8], tau: usize, c: &mut Poly) {
    *c = Poly::ZERO;
    let mut st = Shake256State::new();
    st.absorb(c_tilde);
    st.finalize();

    let mut buf = [0u8; SHAKE256_RATE];
    st.squeeze_block(&mut buf);

    let mut signs = u64::from_le_bytes([
        buf[0], buf[1], buf[2], buf[3], buf[4], buf[5], buf[6], buf[7],
    ]);
    let mut pos = 8usize;

    for i in (256 - tau)..256 {
        let j = loop {
            if pos >= SHAKE256_RATE {
                st.squeeze_block(&mut buf);
                pos = 0;
            }
            let b = buf[pos] as usize;
            pos += 1;
            if b <= i {
                break b;
            }
        };
        c.0[i] = c.0[j];
        // Branchless sign: 1 if LSB == 0, -1 if LSB == 1.
        c.0[j] = 1 - 2 * ((signs & 1) as i32);
        signs >>= 1;
    }
}

#[cfg(test)]
mod fallback_tests {
    use super::*;
    use shake::{ExtendableOutput, Shake128, Shake256, Update, XofReader};
    extern crate std;
    use std::{vec, vec::Vec};

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
            z ^ (z >> 31)
        }
        fn fill(&mut self, b: &mut [u8]) {
            for x in b.iter_mut() {
                *x = self.next() as u8;
            }
        }
    }

    fn ref_ntt_coeffs(stream: &[u8]) -> Vec<i32> {
        stream
            .chunks_exact(3)
            .filter_map(|c| {
                let v = (c[0] as i32) | ((c[1] as i32) << 8) | (((c[2] & 0x7f) as i32) << 16);
                (v < 8380417).then_some(v)
            })
            .collect()
    }

    fn ref_eta_coeffs(stream: &[u8], eta: usize) -> Vec<i32> {
        let mut v = Vec::new();
        for &b in stream {
            for nib in [b & 15, b >> 4] {
                if eta == 2 && nib < 15 {
                    v.push(2 - (nib % 5) as i32);
                } else if eta == 4 && nib < 9 {
                    v.push(4 - nib as i32);
                }
            }
        }
        v
    }

    #[test]
    fn ntt_fallback_matches_reference_stream() {
        let mut rng = Rng(0xA11CE);
        for it in 0..3000 {
            let mut rho = [0u8; 32];
            rng.fill(&mut rho);
            let (s, r) = (rng.next() as u8, rng.next() as u8);
            let mut h = Shake128::default();
            h.update(&rho);
            h.update(&[s, r]);
            let mut stream = vec![0u8; 840 + 168 * 12];
            h.finalize_xof().read(&mut stream);
            let tail = ref_ntt_coeffs(&stream[840..]);
            let filled = match it % 5 {
                0 => 0,
                1 => 255,
                2 => 256 - 56,
                3 => 256 - 57,
                _ => (rng.next() % 256) as usize,
            };
            let mut out = Poly([-7; 256]);
            rej_ntt_poly_fallback(&rho, s, r, &mut out, filled);
            assert!(out.0[..filled].iter().all(|&x| x == -7));
            assert_eq!(&out.0[filled..], &tail[..256 - filled], "it={it} filled={filled}");
            // The natural ExpandA path agrees with the reference stream too.
            if it < 50 {
                let mut a = [Poly([0; 256]); 30];
                expand_a_into::<crate::param::MlDsa65>(&rho, &mut a);
                for (idx, p) in a.iter().enumerate() {
                    let (rr, ss) = ((idx / 5) as u8, (idx % 5) as u8);
                    let mut h = Shake128::default();
                    h.update(&rho);
                    h.update(&[ss, rr]);
                    let mut st = vec![0u8; 840 * 2];
                    h.finalize_xof().read(&mut st);
                    assert_eq!(&p.0[..], &ref_ntt_coeffs(&st)[..256]);
                }
            }
        }
    }

    #[test]
    fn bounded_fallback_matches_reference_stream() {
        let mut rng = Rng(0xB0B);
        for it in 0..6000 {
            let mut rhop = [0u8; 64];
            rng.fill(&mut rhop);
            let nonce = rng.next() as u16;
            let mut h = Shake256::default();
            h.update(&rhop);
            h.update(&nonce.to_le_bytes());
            let mut stream = vec![0u8; 136 * 12];
            h.finalize_xof().read(&mut stream);
            let filled = match it % 4 {
                0 => 0,
                1 => 255,
                _ => (rng.next() % 256) as usize,
            };
            let mut out = Poly([99; 256]);
            rej_bounded_poly_fallback::<1, 136>(&rhop, nonce, 2, &mut out, filled);
            let tail = ref_eta_coeffs(&stream[136..], 2);
            assert!(out.0[..filled].iter().all(|&x| x == 99));
            assert_eq!(&out.0[filled..], &tail[..256 - filled], "eta2 it={it} filled={filled}");

            let mut out = Poly([99; 256]);
            rej_bounded_poly_fallback::<2, 272>(&rhop, nonce, 4, &mut out, filled);
            let tail = ref_eta_coeffs(&stream[272..], 4);
            assert!(out.0[..filled].iter().all(|&x| x == 99));
            assert_eq!(&out.0[filled..], &tail[..256 - filled], "eta4 it={it} filled={filled}");
        }
    }
}
