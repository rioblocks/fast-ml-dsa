#![no_std]
#![cfg_attr(not(feature = "simd"), forbid(unsafe_code))]
#![allow(non_snake_case)]

//! High-performance pure-Rust implementation of FIPS 204 ML-DSA (formerly CRYSTALS-Dilithium).
//!
//! Provides the `ml-dsa` v0.1.3 API, except that `SigningKey` does not implement
//! `AsRef<VerifyingKey<P>>` or `signature::KeypairRef`, while delivering:
//! - Zero heap allocations (`#![no_std]`, flat 64-byte aligned inline storage)
//! - Runtime-dispatched pure-Rust `core::arch` SIMD (AVX-512, AVX2, NEON) with a safe scalar fallback
//! - Multi-way batched Keccak-f\[1600\] (x8 on AVX-512, x4 on AVX2, x2 on NEON)
//! - Fast streaming cold verification (`VerifyingKey::verify_encoded`) and one-shot keygen/sign APIs

#[cfg(feature = "alloc")]
extern crate alloc;

#[cfg(feature = "pkcs8")]
pub mod pkcs8;

pub(crate) mod keccak;
pub(crate) mod packing;
pub(crate) mod param;
pub(crate) mod poly;
pub(crate) mod sampling;
pub(crate) mod simd;
pub(crate) mod signing;
mod verifying;

pub use crate::{
    param::{
        EncodedSignature, EncodedVerifyingKey, ExpandedSigningKeyBytes, MlDsa44, MlDsa65, MlDsa87,
        MlDsaParams,
    },
    signing::{ExpandedSigningKey, SigningKey},
    verifying::VerifyingKey,
};
pub use common::{self, KeyExport, KeyInit, KeySizeUser};
pub use signature::{self, Error, Keypair, SignatureEncoding, Signer, Verifier};

#[cfg(feature = "rand_core")]
pub use common::Generate;

use crate::{
    keccak::Shake256State,
    poly::Poly,
};
use core::convert::{TryFrom, TryInto};
use hybrid_array::{
    Array,
    sizes::{U32, U64},
};
use shake::{
    Shake256,
    digest::{ExtendableOutput, XofReader},
};

/// A 32-byte array.
pub type B32 = Array<u8, U32>;

/// A 64-byte array.
pub(crate) type B64 = Array<u8, U64>;

/// ML-DSA seeds are 32-byte private keys across all security levels.
pub type Seed = B32;

/// An ML-DSA signature stored in canonical encoded form (zero heap allocations).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Signature<P: MlDsaParams> {
    pub(crate) c_tilde: Array<u8, P::Lambda>,
    pub(crate) bytes: EncodedSignature<P>,
}

impl<P: MlDsaParams> Signature<P> {
    /// Construct a `Signature` from already-validated canonical bytes.
    #[inline]
    pub(crate) fn from_valid_bytes(bytes: EncodedSignature<P>) -> Self {
        let c_tilde = Array::try_from(&bytes.as_slice()[..P::LAMBDA]).expect("lambda <= sig size");
        Self { c_tilde, bytes }
    }

    /// Encode the signature in a fixed-size byte array (FIPS 204 Algorithm 26 `sigEncode`).
    #[inline]
    #[must_use]
    pub fn encode(&self) -> EncodedSignature<P> {
        self.bytes.clone()
    }

    /// Decode and validate a signature from bytes (FIPS 204 Algorithm 27 `sigDecode`).
    #[must_use]
    pub fn decode(enc: &EncodedSignature<P>) -> Option<Self> {
        let bytes = enc.as_slice();
        let c_tilde_len = P::LAMBDA;
        let z_total_len = P::L * P::Z_POLY_BYTES;
        let hint_off = c_tilde_len + z_total_len;

        if !packing::validate_hint_bytes(&bytes[hint_off..], P::K, P::OMEGA) {
            return None;
        }

        // Validate ||z||_inf < gamma1 - beta.
        let z_bytes = &bytes[c_tilde_len..hint_off];
        let mut p = Poly::ZERO;
        let bound = P::GAMMA1 - P::BETA;
        if P::Z_POLY_BYTES == 576 {
            for j in 0..P::L {
                simd::unpack_z18(&z_bytes[j * 576..(j + 1) * 576], &mut p);
                if simd::chknorm(&p, bound) {
                    return None;
                }
            }
        } else {
            for j in 0..P::L {
                simd::unpack_z20(&z_bytes[j * 640..(j + 1) * 640], &mut p);
                if simd::chknorm(&p, bound) {
                    return None;
                }
            }
        }

        Some(Self::from_valid_bytes(enc.clone()))
    }

    /// Access the challenge hash `c_tilde`.
    #[inline]
    #[must_use]
    pub fn c_tilde(&self) -> &Array<u8, P::Lambda> {
        &self.c_tilde
    }
}

impl<'a, P: MlDsaParams> TryFrom<&'a [u8]> for Signature<P> {
    type Error = Error;

    fn try_from(value: &'a [u8]) -> Result<Self, Self::Error> {
        let enc = EncodedSignature::<P>::try_from(value).map_err(|_| Error::new())?;
        Self::decode(&enc).ok_or(Error::new())
    }
}

impl<P: MlDsaParams> TryInto<EncodedSignature<P>> for Signature<P> {
    type Error = Error;

    fn try_into(self) -> Result<EncodedSignature<P>, Self::Error> {
        Ok(self.encode())
    }
}

impl<P: MlDsaParams> SignatureEncoding for Signature<P> {
    type Repr = EncodedSignature<P>;
}

impl<P: MlDsaParams> core::hash::Hash for Signature<P> {
    fn hash<H: core::hash::Hasher>(&self, state: &mut H) {
        self.bytes.hash(state);
    }
}

pub(crate) struct MuBuilder(Shake256State);

impl MuBuilder {
    #[inline]
    pub(crate) fn new(tr: &[u8], ctx: &[u8]) -> Self {
        debug_assert!(ctx.len() <= 255);
        let mut s = Shake256State::new();
        s.absorb(tr);
        s.absorb(&[0u8, ctx.len() as u8]);
        s.absorb(ctx);
        Self(s)
    }

    #[inline]
    pub(crate) fn internal(tr: &[u8], Mp: &[&[u8]]) -> B64 {
        let mut s = Shake256State::new();
        s.absorb(tr);
        for m in Mp {
            s.absorb(m);
        }
        s.finalize();
        let mut out = [0u8; 64];
        s.squeeze(&mut out);
        B64::from(out)
    }

    #[inline]
    pub(crate) fn message(mut self, M: &[&[u8]]) -> B64 {
        for m in M {
            self.0.absorb(m);
        }
        self.0.finalize();
        let mut out = [0u8; 64];
        self.0.squeeze(&mut out);
        B64::from(out)
    }
}

#[inline]
pub(crate) fn finalize_shake_to_b64(s: Shake256) -> B64 {
    let mut out = [0u8; 64];
    s.finalize_xof().read(&mut out);
    B64::from(out)
}

#[cfg(all(test, feature = "simd", target_arch = "x86_64"))]
mod simd_differential_tests;

#[cfg(test)]
mod unit_tests {
    use super::*;
    use crate::poly::{GAMMA2_32, GAMMA2_88, Q, caddq, montgomery_reduce};

    /// Exhaustively prove `power2round` across ALL `0..Q` (8,380,417 field elements).
    #[test]
    fn exhaustive_power2round() {
        for r in 0..Q {
            let (r1, r0) = simd::scalar::power2round_coeff(r);
            assert!(r0 > -(1 << 12) && r0 <= (1 << 12), "r0 range failed for {r}");
            assert!((0..1024).contains(&r1), "r1 range failed for {r}");
            assert_eq!(r1 * (1 << 13) + r0, r, "reconstruct failed for {r}");
        }
    }

    /// Exhaustively prove `decompose_coeff_32` and `decompose_coeff_88` across ALL `0..Q`.
    #[test]
    fn exhaustive_decompose_scalar() {
        for r in 0..Q {
            let (r1, r0) = simd::scalar::decompose_coeff_32(r);
            assert!((0..16).contains(&r1), "r1_32 out of range for {r}: {r1}");
            assert!(
                (-GAMMA2_32..=GAMMA2_32).contains(&r0),
                "r0_32 out of range for {r}: {r0}"
            );
            let rec = (r1 as i64 * (2 * GAMMA2_32) as i64 + r0 as i64).rem_euclid(Q as i64);
            assert_eq!(rec, r as i64, "reconstruct_32 failed for {r}");
            if r1 == 0 {
                assert!(r0 <= GAMMA2_32 && r0 >= -GAMMA2_32);
            }

            let (r1, r0) = simd::scalar::decompose_coeff_88(r);
            assert!((0..44).contains(&r1), "r1_88 out of range for {r}: {r1}");
            assert!(
                (-GAMMA2_88..=GAMMA2_88).contains(&r0),
                "r0_88 out of range for {r}: {r0}"
            );
            let rec = (r1 as i64 * (2 * GAMMA2_88) as i64 + r0 as i64).rem_euclid(Q as i64);
            assert_eq!(rec, r as i64, "reconstruct_88 failed for {r}");
        }
    }

    /// Verify `ntt` + `inv_ntt_std` identity, homomorphism, and adversarial max-magnitude bounds.
    #[test]
    fn ntt_basis_and_adversarial() {
        // Test all 256 basis vectors e_k
        for k in 0..256 {
            let mut p = Poly::ZERO;
            p.0[k] = 1;
            let orig = p;
            simd::scalar::ntt(&mut p);
            for &x in &p.0 {
                assert!(x.abs() < Q, "ntt coeff overflow on basis {k}");
            }
            simd::scalar::inv_ntt_std(&mut p);
            for x in &mut p.0 {
                *x = caddq(*x);
            }
            assert_eq!(p, orig, "NTT^-1(NTT(e_{k})) mismatch");
        }

        // Schoolbook multiply check on pseudo-random polynomial
        let mut a = Poly::ZERO;
        let mut b = Poly::ZERO;
        for i in 0..256 {
            a.0[i] = ((i as i64 * 123_457 + 19) % Q as i64) as i32;
            b.0[i] = ((i as i64 * 654_321 + 7) % Q as i64) as i32;
        }
        let mut expected = [0i64; 256];
        for i in 0..256 {
            for j in 0..256 {
                let prod = (a.0[i] as i64) * (b.0[j] as i64);
                if i + j < 256 {
                    expected[i + j] = (expected[i + j] + prod).rem_euclid(Q as i64);
                } else {
                    expected[i + j - 256] = (expected[i + j - 256] - prod).rem_euclid(Q as i64);
                }
            }
        }
        let mut a_hat = a;
        let mut b_hat = b;
        simd::scalar::ntt(&mut a_hat);
        simd::scalar::ntt(&mut b_hat);
        let mut c = Poly::ZERO;
        simd::scalar::pointwise_mul(&a_hat, &b_hat, &mut c);
        simd::scalar::inv_ntt_tomont(&mut c);
        for i in 0..256 {
            assert_eq!(caddq(c.0[i]) as i64, expected[i], "schoolbook mismatch at {i}");
        }

        // Adversarial max-magnitude inputs: +(Q-1) and -(Q-1)
        for val in [Q - 1, -(Q - 1), Q / 2, -(Q / 2)] {
            let mut p = Poly([val; 256]);
            simd::scalar::ntt(&mut p);
            for &x in &p.0 {
                assert!(x.abs() < Q);
            }
            simd::scalar::inv_ntt_std(&mut p);
            for i in 0..256 {
                let want = (val as i64).rem_euclid(Q as i64);
                assert_eq!(caddq(p.0[i]) as i64, want);
            }
        }

        // Check montgomery_reduce at extreme 7-term dot product bound
        let max_sum = 7i64 * (Q as i64 - 1) * (Q as i64 - 1);
        assert!(montgomery_reduce(max_sum).abs() < Q);
        assert!(montgomery_reduce(-max_sum).abs() < Q);
    }

    /// Cross-check our scalar SHAKE128/SHAKE256 against `shake 0.1.0`.
    #[test]
    fn keccak_matches_shake_crate() {
        use shake::{Shake128, Shake256, Update};
        let mut src = [0u8; 1952];
        for (i, b) in src.iter_mut().enumerate() {
            *b = (i.wrapping_mul(37) ^ 0xA5) as u8;
        }
        for len in [0usize, 1, 7, 8, 34, 66, 135, 136, 137, 167, 168, 169, 400, 1952] {
            let input = &src[..len];
            let mut ref128 = Shake128::default();
            ref128.update(&input);
            let mut exp128 = [0u8; 500];
            ref128.finalize_xof().read(&mut exp128);

            let mut our128 = keccak::Shake128State::new();
            our128.absorb(&input);
            our128.finalize();
            let mut got128 = [0u8; 500];
            our128.squeeze(&mut got128);
            assert_eq!(got128, exp128, "SHAKE128 mismatch for len={len}");

            let mut ref256 = Shake256::default();
            ref256.update(&input);
            let mut exp256 = [0u8; 700];
            ref256.finalize_xof().read(&mut exp256);

            let mut our256 = keccak::Shake256State::new();
            our256.absorb(&input);
            our256.finalize();
            let mut got256 = [0u8; 700];
            our256.squeeze(&mut got256);
            assert_eq!(got256, exp256, "SHAKE256 mismatch for len={len}");
        }
    }

    /// Verify packing round-trips for t1, t0, eta2, eta4, z18, z20, w1_4, w1_6.
    #[test]
    fn packing_round_trips() {
        let mut p = Poly::ZERO;
        // t1
        for i in 0..256 {
            p.0[i] = (i * 7 % 1024) as i32;
        }
        let mut b320 = [0u8; 320];
        let mut out = Poly::ZERO;
        packing::pack_t1(&p, &mut b320);
        packing::unpack_t1(&b320, &mut out);
        assert_eq!(out, p);
        packing::unpack_t1_shiftl13_scalar(&b320, &mut out);
        for i in 0..256 {
            assert_eq!(out.0[i], p.0[i] << 13);
        }

        // t0
        for i in 0..256 {
            p.0[i] = ((i * 53) % 8192) as i32 - 4095;
        }
        let mut b416 = [0u8; 416];
        packing::pack_t0(&p, &mut b416);
        packing::unpack_t0(&b416, &mut out);
        assert_eq!(out, p);

        // eta2
        for i in 0..256 {
            p.0[i] = (i % 5) as i32 - 2;
        }
        let mut b96 = [0u8; 96];
        packing::pack_eta2(&p, &mut b96);
        packing::unpack_eta2(&b96, &mut out);
        assert_eq!(out, p);

        // eta4
        for i in 0..256 {
            p.0[i] = (i % 9) as i32 - 4;
        }
        let mut b128 = [0u8; 128];
        packing::pack_eta4(&p, &mut b128);
        packing::unpack_eta4(&b128, &mut out);
        assert_eq!(out, p);

        // z18
        for i in 0..256 {
            p.0[i] = ((i * 1999) % ((1 << 18) - 1)) as i32 - ((1 << 17) - 1);
        }
        let mut b576 = [0u8; 576];
        packing::pack_z18_scalar(&p, &mut b576);
        packing::unpack_z18_scalar(&b576, &mut out);
        assert_eq!(out, p);

        // z20
        for i in 0..256 {
            p.0[i] = ((i * 7919) % ((1 << 20) - 1)) as i32 - ((1 << 19) - 1);
        }
        let mut b640 = [0u8; 640];
        packing::pack_z20_scalar(&p, &mut b640);
        packing::unpack_z20_scalar(&b640, &mut out);
        assert_eq!(out, p);
    }

    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    #[test]
    fn avx2_matches_scalar_bit_for_bit() {
        extern crate std;
        if !std::is_x86_feature_detected!("avx2") {
            let msg = "[SKIPPED] avx2_matches_scalar_bit_for_bit: host CPU lacks avx2";
            if std::env::var_os("FAST_ML_DSA_REQUIRE_SIMD").is_some() {
                panic!("{msg}");
            }
            std::eprintln!("{msg}");
            return;
        }
        let mut p = Poly::ZERO;
        let mut b = Poly::ZERO;
        for i in 0..256 {
            p.0[i] = ((i as i64 * 123_457 + 19) % Q as i64) as i32;
            b.0[i] = ((i as i64 * 654_321 + 7) % Q as i64) as i32;
        }

        // Forward NTT + InvNTT (both tomont and std)
        let mut s_ntt = p;
        let mut a_ntt = p;
        simd::scalar::ntt(&mut s_ntt);
        unsafe { simd::avx2::ntt_avx2(&mut a_ntt) };
        assert_eq!(a_ntt, s_ntt, "ntt_avx2 mismatch");

        let mut s_it = s_ntt;
        let mut a_it = a_ntt;
        simd::scalar::inv_ntt_tomont(&mut s_it);
        unsafe { simd::avx2::inv_ntt_tomont_avx2(&mut a_it) };
        assert_eq!(a_it, s_it, "inv_ntt_tomont_avx2 mismatch");

        let mut s_is = s_ntt;
        let mut a_is = a_ntt;
        simd::scalar::inv_ntt_std(&mut s_is);
        unsafe { simd::avx2::inv_ntt_std_avx2(&mut a_is) };
        assert_eq!(a_is, s_is, "inv_ntt_std_avx2 mismatch");

        // All 256 basis vectors
        for k in 0..256 {
            let mut e1 = Poly::ZERO;
            e1.0[k] = 1;
            let mut e2 = e1;
            simd::scalar::ntt(&mut e1);
            unsafe { simd::avx2::ntt_avx2(&mut e2) };
            assert_eq!(e1, e2, "basis {k} ntt_avx2 mismatch");
        }

        // Pointwise mul / acc / acc_sub
        let mut b_ntt = b;
        simd::scalar::ntt(&mut b_ntt);
        let mut sp = Poly::ZERO;
        let mut ap = Poly::ZERO;
        simd::scalar::pointwise_mul(&s_ntt, &b_ntt, &mut sp);
        unsafe { simd::avx2::pointwise_mul_avx2(&s_ntt, &b_ntt, &mut ap) };
        assert_eq!(ap, sp, "pointwise_mul_avx2 mismatch");

        let row = [s_ntt, b_ntt, s_ntt, b_ntt, s_ntt, b_ntt, s_ntt];
        let vec = [b_ntt, s_ntt, b_ntt, s_ntt, b_ntt, s_ntt, b_ntt];
        simd::scalar::pointwise_mul_acc(&row, &vec, &mut sp);
        unsafe { simd::avx2::pointwise_mul_acc_avx2(&row, &vec, &mut ap) };
        assert_eq!(ap, sp, "pointwise_mul_acc_avx2 mismatch");

        simd::scalar::pointwise_mul_acc_sub(&row, &vec, &s_ntt, &b_ntt, &mut sp);
        unsafe { simd::avx2::pointwise_mul_acc_sub_avx2(&row, &vec, &s_ntt, &b_ntt, &mut ap) };
        assert_eq!(ap, sp, "pointwise_mul_acc_sub_avx2 mismatch");

        // Exhaustive 0..Q decompose_32, decompose_88, power2round, use_hint
        let mut chunk = Poly::ZERO;
        let (mut s1, mut s0, mut a1, mut a0) = (Poly::ZERO, Poly::ZERO, Poly::ZERO, Poly::ZERO);
        let (mut sh, mut ah) = (Poly::ZERO, Poly::ZERO);
        let hints = [0u8, 1, 5, 17, 63, 128, 254, 255];
        for base in (0..Q).step_by(256) {
            for i in 0..256 {
                chunk.0[i] = (base + i as i32).min(Q - 1);
            }
            simd::scalar::power2round(&chunk, &mut s1, &mut s0);
            unsafe { simd::avx2::power2round_avx2(&chunk, &mut a1, &mut a0) };
            assert_eq!(a1, s1, "p2r a1 mismatch at {base}");
            assert_eq!(a0, s0, "p2r a0 mismatch at {base}");

            simd::scalar::decompose_32(&chunk, &mut s1, &mut s0);
            unsafe { simd::avx2::decompose_32_avx2(&chunk, &mut a1, &mut a0) };
            assert_eq!(a1, s1, "dec32 a1 mismatch at {base}");
            assert_eq!(a0, s0, "dec32 a0 mismatch at {base}");

            simd::scalar::decompose_88(&chunk, &mut s1, &mut s0);
            unsafe { simd::avx2::decompose_88_avx2(&chunk, &mut a1, &mut a0) };
            assert_eq!(a1, s1, "dec88 a1 mismatch at {base}");
            assert_eq!(a0, s0, "dec88 a0 mismatch at {base}");

            if base % (256 * 256) == 0 {
                simd::scalar::use_hint_32(&chunk, &hints, &mut sh);
                unsafe { simd::avx2::use_hint_32_avx2(&chunk, &hints, &mut ah) };
                assert_eq!(ah, sh, "use_hint_32 mismatch at {base}");
                simd::scalar::use_hint_88(&chunk, &hints, &mut sh);
                unsafe { simd::avx2::use_hint_88_avx2(&chunk, &hints, &mut ah) };
                assert_eq!(ah, sh, "use_hint_88 mismatch at {base}");
            }
        }

        // make_hint + chknorm + pack_w1_4 + unpack_z18/z20
        let mut h_s = [0u8; 80];
        let mut h_a = [0u8; 80];
        let mut a0_h = Poly::ZERO;
        let mut a1_h = Poly::ZERO;
        for i in 0..256 {
            a0_h.0[i] = match i % 5 {
                0 => GAMMA2_32 + 1,
                1 => -GAMMA2_32,
                2 => -GAMMA2_32 - 1,
                3 => GAMMA2_32,
                _ => 0,
            };
            a1_h.0[i] = (i % 16) as i32;
        }
        let cs = simd::scalar::make_hint_32(&a0_h, &a1_h, &mut h_s, 0);
        let ca = unsafe { simd::avx2::make_hint_32_avx2(&a0_h, &a1_h, &mut h_a, 0) };
        assert_eq!(ca, cs);
        assert_eq!(h_a, h_s);

        // Verify negative x1 with x0 == -GAMMA2_32 matches scalar (`x1 != 0`, not `x1 > 0`, F-05).
        let mut a1_neg = a1_h;
        a1_neg.0[1] = -1;
        a1_neg.0[6] = -42;
        let mut hn_s = [0u8; 80];
        let mut hn_a = [0u8; 80];
        let cns = simd::scalar::make_hint_32(&a0_h, &a1_neg, &mut hn_s, 0);
        let cna = unsafe { simd::avx2::make_hint_32_avx2(&a0_h, &a1_neg, &mut hn_a, 0) };
        assert_eq!(cna, cns, "make_hint_32_avx2 negative x1 count mismatch");
        assert_eq!(hn_a, hn_s, "make_hint_32_avx2 negative x1 mismatch");

        let mut w_s = [0u8; 128];
        let mut w_a = [0u8; 128];
        packing::pack_w1_4_scalar(&a1_h, &mut w_s);
        unsafe { simd::avx2::pack_w1_4_avx2(&a1_h, &mut w_a) };
        assert_eq!(w_a, w_s, "pack_w1_4_avx2 mismatch");

        let mut z18 = [0u8; 576];
        let mut z20 = [0u8; 640];
        for i in 0..576 {
            z18[i] = (i * 31) as u8;
        }
        for i in 0..640 {
            z20[i] = (i * 43) as u8;
        }
        packing::unpack_z18_scalar(&z18, &mut s0);
        unsafe { simd::avx2::unpack_z18_avx2(&z18, &mut a0) };
        assert_eq!(a0, s0, "unpack_z18_avx2 mismatch");
        packing::unpack_z20_scalar(&z20, &mut s0);
        unsafe { simd::avx2::unpack_z20_avx2(&z20, &mut a0) };
        assert_eq!(a0, s0, "unpack_z20_avx2 mismatch");

        assert_eq!(
            unsafe { simd::avx2::chknorm_avx2(&p, Q / 2) },
            simd::scalar::chknorm(&p, Q / 2)
        );
        assert_eq!(
            unsafe { simd::avx2::chknorm_avx2(&a1_h, 16) },
            simd::scalar::chknorm(&a1_h, 16)
        );
        assert_eq!(
            unsafe { simd::avx2::chknorm_avx2(&a1_h, 15) },
            simd::scalar::chknorm(&a1_h, 15)
        );
        for &bound in &[1i32, 16, Q / 2, (1 << 17) - 78, (1 << 19) - 140] {
            for &(val, expected) in &[
                (i32::MIN, true),
                (i32::MAX, true),
                (-bound, true),
                (-(bound - 1), false),
                (bound - 1, false),
                (bound, true),
            ] {
                let mut bp = Poly::ZERO;
                bp.0[137] = val;
                let s_res = simd::scalar::chknorm(&bp, bound);
                let a_res = unsafe { simd::avx2::chknorm_avx2(&bp, bound) };
                assert_eq!(s_res, expected, "scalar chknorm bound={bound} val={val}");
                assert_eq!(a_res, s_res, "avx2 chknorm bound={bound} val={val}");
            }
        }

        // Keccak x4 vs x1 across active = 1..=4 (check inactive lanes untouched)
        let rho = [0x42u8; 32];
        let sr = [(0, 0), (1, 2), (3, 4), (6, 7)];
        let mut outs_a = [[0u8; 5 * keccak::SHAKE128_RATE]; 4];
        for active in 1..=4 {
            outs_a = [[0xAAu8; 5 * keccak::SHAKE128_RATE]; 4];
            unsafe { keccak::avx2::shake128_34_x4_5blk(&rho, &sr, &mut outs_a[..active], active) };
            for l in 0..active {
                let mut outs_s = [0u8; 5 * keccak::SHAKE128_RATE];
                let _ = keccak::scalar::shake128_34_squeeze_blocks::<5>(
                    &rho, sr[l].0, sr[l].1, &mut outs_s,
                );
                assert_eq!(outs_a[l], outs_s, "shake128_x4 active={active} lane {l} mismatch");
            }
            for l in active..4 {
                assert!(outs_a[l].iter().all(|&x| x == 0xAA), "shake128_x4 clobbered inactive lane {l}");
            }
        }
        let rhop = [0x99u8; 64];
        let nonces = [0u16, 1, 255, 1024];
        let mut outs256_a = [[0u8; 5 * keccak::SHAKE256_RATE]; 4];
        for active in 1..=4 {
            outs256_a = [[0x55u8; 5 * keccak::SHAKE256_RATE]; 4];
            unsafe {
                keccak::avx2::shake256_66_x4_blocks::<5, { 5 * keccak::SHAKE256_RATE }>(
                    &rhop,
                    &nonces,
                    &mut outs256_a[..active],
                    active,
                );
            }
            for l in 0..active {
                let mut outs_s = [0u8; 5 * keccak::SHAKE256_RATE];
                let _ = keccak::scalar::shake256_66_squeeze_blocks::<5>(&rhop, nonces[l], &mut outs_s);
                assert_eq!(outs256_a[l], outs_s, "shake256_x4 active={active} lane {l} mismatch");
            }
            for l in active..4 {
                assert!(outs256_a[l].iter().all(|&x| x == 0x55), "shake256_x4 clobbered inactive lane {l}");
            }
        }

        // rej_uniform_avx2 vs scalar (including partial, filled > 0, and sentinel tail)
        for &(init, end) in &[(0usize, 0usize), (0, 11), (0, 16), (0, 27), (0, 28), (0, 840), (17, 168), (240, 840), (255, 840)] {
            let mut ru_s = [0x1234_5678i32; 256];
            let mut ru_a = [0x1234_5678i32; 256];
            let fs = simd::scalar::rej_uniform(&mut ru_s, init, &outs_a[0][..end]);
            let fa = unsafe { simd::avx2::rej_uniform_avx2(&mut ru_a, init, &outs_a[0][..end]) };
            assert_eq!(fa, fs, "rej_uniform_avx2 count mismatch init={init} end={end}");
            assert_eq!(ru_a, ru_s, "rej_uniform_avx2 mismatch init={init} end={end}");
        }

        // rej_eta2_avx2 & rej_eta4_avx2 vs scalar (all byte values 0..=255 + SHAKE + edge fills)
        let mut all_bytes = [0u8; 256];
        for i in 0..256 {
            all_bytes[i] = i as u8;
        }
        for &(init, buf) in &[
            (0usize, &all_bytes[..0]),
            (0, &all_bytes[..7]),
            (0, &all_bytes[..8]),
            (0, &all_bytes[..15]),
            (0, &all_bytes[..256]),
            (0, &outs256_a[0][..136]),
            (0, &outs256_a[1][..272]),
            (13, &outs256_a[2][..136]),
            (240, &all_bytes[..]),
            (251, &all_bytes[..]),
            (255, &all_bytes[..]),
        ] {
            let mut s2 = [-999i32; 256];
            let mut a2 = [-999i32; 256];
            let cs = simd::scalar::rej_eta2(&mut s2, init, buf);
            let ca = unsafe { simd::avx2::rej_eta2_avx2(&mut a2, init, buf) };
            assert_eq!(ca, cs, "rej_eta2_avx2 count mismatch init={init} len={}", buf.len());
            assert_eq!(a2, s2, "rej_eta2_avx2 mismatch init={init} len={}", buf.len());

            let mut s4 = [-999i32; 256];
            let mut a4 = [-999i32; 256];
            let cs = simd::scalar::rej_eta4(&mut s4, init, buf);
            let ca = unsafe { simd::avx2::rej_eta4_avx2(&mut a4, init, buf) };
            assert_eq!(ca, cs, "rej_eta4_avx2 count mismatch init={init} len={}", buf.len());
            assert_eq!(a4, s4, "rej_eta4_avx2 mismatch init={init} len={}", buf.len());
        }

        // unpack_t1_shiftl13_avx2 vs scalar
        let mut t1b = [0u8; 320];
        for i in 0..320 {
            t1b[i] = (i * 59 + 7) as u8;
        }
        packing::unpack_t1_shiftl13_scalar(&t1b, &mut s0);
        unsafe { simd::avx2::unpack_t1_shiftl13_avx2(&t1b, &mut a0) };
        assert_eq!(a0, s0, "unpack_t1_shiftl13_avx2 mismatch");

        // pack_z18_avx2 & pack_z20_avx2 vs scalar (including exact boundaries)
        let mut z18p = Poly::ZERO;
        let mut z20p = Poly::ZERO;
        for i in 0..256 {
            z18p.0[i] = match i {
                0 => -(1 << 17) + 1,
                1 => 1 << 17,
                2 => 0,
                3 => -1,
                _ => ((i * 1999) % ((1 << 18) - 1)) as i32 - ((1 << 17) - 1),
            };
            z20p.0[i] = match i {
                0 => -(1 << 19) + 1,
                1 => 1 << 19,
                2 => 0,
                3 => -1,
                _ => ((i * 7919) % ((1 << 20) - 1)) as i32 - ((1 << 19) - 1),
            };
        }
        let mut z18_s = [0u8; 576];
        let mut z18_a = [0u8; 576];
        packing::pack_z18_scalar(&z18p, &mut z18_s);
        unsafe { simd::avx2::pack_z18_avx2(&z18p, &mut z18_a) };
        assert_eq!(z18_a, z18_s, "pack_z18_avx2 mismatch");
        unsafe { simd::avx2::unpack_z18_avx2(&z18_a, &mut a0) };
        assert_eq!(a0, z18p, "pack/unpack z18 round-trip mismatch");

        let mut z20_s = [0u8; 640];
        let mut z20_a = [0u8; 640];
        packing::pack_z20_scalar(&z20p, &mut z20_s);
        unsafe { simd::avx2::pack_z20_avx2(&z20p, &mut z20_a) };
        assert_eq!(z20_a, z20_s, "pack_z20_avx2 mismatch");
        unsafe { simd::avx2::unpack_z20_avx2(&z20_a, &mut a0) };
        assert_eq!(a0, z20p, "pack/unpack z20 round-trip mismatch");

        // pack_w1_6_avx2 vs scalar (0..=43 and 0..=63)
        let mut w1_6p = Poly::ZERO;
        for i in 0..256 {
            w1_6p.0[i] = (i % 44) as i32;
        }
        let mut w6_s = [0u8; 192];
        let mut w6_a = [0u8; 192];
        packing::pack_w1_6_scalar(&w1_6p, &mut w6_s);
        unsafe { simd::avx2::pack_w1_6_avx2(&w1_6p, &mut w6_a) };
        assert_eq!(w6_a, w6_s, "pack_w1_6_avx2 (0..44) mismatch");
        for i in 0..256 {
            w1_6p.0[i] = (i % 64) as i32;
        }
        packing::pack_w1_6_scalar(&w1_6p, &mut w6_s);
        unsafe { simd::avx2::pack_w1_6_avx2(&w1_6p, &mut w6_a) };
        assert_eq!(w6_a, w6_s, "pack_w1_6_avx2 (0..64) mismatch");
    }

    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    #[test]
    fn avx512_matches_scalar_bit_for_bit() {
        extern crate std;
        if !(std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512vl")
            && std::is_x86_feature_detected!("avx512dq")
            && std::is_x86_feature_detected!("avx512bw"))
        {
            let msg = "[SKIPPED] avx512_matches_scalar_bit_for_bit: host CPU lacks avx512f/vl/dq/bw";
            if std::env::var_os("FAST_ML_DSA_REQUIRE_SIMD").is_some() {
                panic!("{msg}");
            }
            std::eprintln!("{msg}");
            return;
        }
        let mut p = Poly::ZERO;
        let mut b = Poly::ZERO;
        for i in 0..256 {
            p.0[i] = ((i as i64 * 123_457 + 19) % Q as i64) as i32;
            b.0[i] = ((i as i64 * 654_321 + 7) % Q as i64) as i32;
        }

        // Forward NTT + InvNTT (tomont & std) + 256 basis vectors
        let mut s_ntt = p;
        let mut a_ntt = p;
        simd::scalar::ntt(&mut s_ntt);
        unsafe { simd::avx512::ntt_avx512(&mut a_ntt) };
        assert_eq!(a_ntt, s_ntt, "ntt_avx512 mismatch");

        let mut s_it = s_ntt;
        let mut a_it = a_ntt;
        simd::scalar::inv_ntt_tomont(&mut s_it);
        unsafe { simd::avx512::inv_ntt_tomont_avx512(&mut a_it) };
        assert_eq!(a_it, s_it, "inv_ntt_tomont_avx512 mismatch");

        let mut s_is = s_ntt;
        let mut a_is = a_ntt;
        simd::scalar::inv_ntt_std(&mut s_is);
        unsafe { simd::avx512::inv_ntt_std_avx512(&mut a_is) };
        assert_eq!(a_is, s_is, "inv_ntt_std_avx512 mismatch");

        for k in 0..256 {
            let mut e1 = Poly::ZERO;
            e1.0[k] = 1;
            let mut e2 = e1;
            simd::scalar::ntt(&mut e1);
            unsafe { simd::avx512::ntt_avx512(&mut e2) };
            assert_eq!(e1, e2, "basis {k} ntt_avx512 mismatch");
        }

        // Pointwise mul / acc / acc_sub
        let mut b_ntt = b;
        simd::scalar::ntt(&mut b_ntt);
        let mut sp = Poly::ZERO;
        let mut ap = Poly::ZERO;
        simd::scalar::pointwise_mul(&s_ntt, &b_ntt, &mut sp);
        unsafe { simd::avx512::pointwise_mul_avx512(&s_ntt, &b_ntt, &mut ap) };
        assert_eq!(ap, sp, "pointwise_mul_avx512 mismatch");

        let row = [s_ntt, b_ntt, s_ntt, b_ntt, s_ntt, b_ntt, s_ntt];
        let vec = [b_ntt, s_ntt, b_ntt, s_ntt, b_ntt, s_ntt, b_ntt];
        simd::scalar::pointwise_mul_acc(&row, &vec, &mut sp);
        unsafe { simd::avx512::pointwise_mul_acc_avx512(&row, &vec, &mut ap) };
        assert_eq!(ap, sp, "pointwise_mul_acc_avx512 mismatch");

        simd::scalar::pointwise_mul_acc_sub(&row, &vec, &s_ntt, &b_ntt, &mut sp);
        unsafe { simd::avx512::pointwise_mul_acc_sub_avx512(&row, &vec, &s_ntt, &b_ntt, &mut ap) };
        assert_eq!(ap, sp, "pointwise_mul_acc_sub_avx512 mismatch");

        // Exhaustive 0..Q decompose_32, decompose_88, power2round, use_hint
        let mut chunk = Poly::ZERO;
        let (mut s1, mut s0, mut a1, mut a0) = (Poly::ZERO, Poly::ZERO, Poly::ZERO, Poly::ZERO);
        let (mut sh, mut ah) = (Poly::ZERO, Poly::ZERO);
        let hints = [0u8, 1, 5, 17, 63, 128, 254, 255];
        for base in (0..Q).step_by(256) {
            for i in 0..256 {
                chunk.0[i] = (base + i as i32).min(Q - 1);
            }
            simd::scalar::power2round(&chunk, &mut s1, &mut s0);
            unsafe { simd::avx512::power2round_avx512(&chunk, &mut a1, &mut a0) };
            assert_eq!(a1, s1, "p2r_avx512 a1 mismatch at {base}");
            assert_eq!(a0, s0, "p2r_avx512 a0 mismatch at {base}");

            simd::scalar::decompose_32(&chunk, &mut s1, &mut s0);
            unsafe { simd::avx512::decompose_32_avx512(&chunk, &mut a1, &mut a0) };
            assert_eq!(a1, s1, "dec32_avx512 a1 mismatch at {base}");
            assert_eq!(a0, s0, "dec32_avx512 a0 mismatch at {base}");

            simd::scalar::decompose_88(&chunk, &mut s1, &mut s0);
            unsafe { simd::avx512::decompose_88_avx512(&chunk, &mut a1, &mut a0) };
            assert_eq!(a1, s1, "dec88_avx512 a1 mismatch at {base}");
            assert_eq!(a0, s0, "dec88_avx512 a0 mismatch at {base}");

            if base % (256 * 256) == 0 {
                simd::scalar::use_hint_32(&chunk, &hints, &mut sh);
                unsafe { simd::avx512::use_hint_32_avx512(&chunk, &hints, &mut ah) };
                assert_eq!(ah, sh, "use_hint_32_avx512 mismatch at {base}");
                simd::scalar::use_hint_88(&chunk, &hints, &mut sh);
                unsafe { simd::avx512::use_hint_88_avx512(&chunk, &hints, &mut ah) };
                assert_eq!(ah, sh, "use_hint_88_avx512 mismatch at {base}");
            }
        }

        // make_hint + chknorm + pack_w1_4 + unpack_z18/z20 + unpack_t1_shiftl13
        let mut h_s = [0u8; 80];
        let mut h_a = [0u8; 80];
        let mut a0_h = Poly::ZERO;
        let mut a1_h = Poly::ZERO;
        for i in 0..256 {
            a0_h.0[i] = match i % 5 {
                0 => GAMMA2_32 + 1,
                1 => -GAMMA2_32,
                2 => -GAMMA2_32 - 1,
                3 => GAMMA2_32,
                _ => 0,
            };
            a1_h.0[i] = (i % 16) as i32;
        }
        let cs = simd::scalar::make_hint_32(&a0_h, &a1_h, &mut h_s, 0);
        let ca = unsafe { simd::avx512::make_hint_32_avx512(&a0_h, &a1_h, &mut h_a, 0) };
        assert_eq!(ca, cs);
        assert_eq!(h_a, h_s);

        let mut w_s = [0u8; 128];
        let mut w_a = [0u8; 128];
        packing::pack_w1_4_scalar(&a1_h, &mut w_s);
        unsafe { simd::avx512::pack_w1_4_avx512(&a1_h, &mut w_a) };
        assert_eq!(w_a, w_s, "pack_w1_4_avx512 mismatch");

        let mut w6_in = Poly::ZERO;
        for i in 0..256 {
            w6_in.0[i] = (i % 44) as i32;
        }
        let mut w6_s = [0u8; 192];
        let mut w6_a = [0u8; 192];
        packing::pack_w1_6_scalar(&w6_in, &mut w6_s);
        unsafe { simd::avx512::pack_w1_6_avx512(&w6_in, &mut w6_a) };
        assert_eq!(w6_a, w6_s, "pack_w1_6_avx512 mismatch");

        let mut w6_edge = Poly::ZERO;
        for i in 0..256 {
            w6_edge.0[i] = ((i * 13) % 64) as i32;
        }
        packing::pack_w1_6_scalar(&w6_edge, &mut w6_s);
        unsafe { simd::avx512::pack_w1_6_avx512(&w6_edge, &mut w6_a) };
        assert_eq!(w6_a, w6_s, "pack_w1_6_avx512 full-6bit mismatch");

        // poly_add / poly_sub / reduce32 / caddq / make_hint_88
        let mut add_s = Poly::ZERO;
        let mut add_a = Poly::ZERO;
        simd::scalar::poly_add(&p, &b, &mut add_s);
        unsafe { simd::avx512::poly_add_avx512(&p, &b, &mut add_a) };
        assert_eq!(add_a, add_s, "poly_add_avx512 mismatch");

        simd::scalar::poly_sub(&p, &b, &mut add_s);
        unsafe { simd::avx512::poly_sub_avx512(&p, &b, &mut add_a) };
        assert_eq!(add_a, add_s, "poly_sub_avx512 mismatch");

        let mut red_s = p;
        let mut red_a = p;
        simd::scalar::reduce32_poly(&mut red_s);
        unsafe { simd::avx512::reduce32_poly_avx512(&mut red_a) };
        assert_eq!(red_a, red_s, "reduce32_poly_avx512 mismatch");

        let mut neg_s = Poly::ZERO;
        for i in 0..256 {
            neg_s.0[i] = if i % 2 == 0 { -(Q - 1) + (i as i32) } else { (i as i32) * 1000 };
        }
        let mut neg_a = neg_s;
        simd::scalar::caddq_poly(&mut neg_s);
        unsafe { simd::avx512::caddq_poly_avx512(&mut neg_a) };
        assert_eq!(neg_a, neg_s, "caddq_poly_avx512 mismatch");

        let mut a0_88 = Poly::ZERO;
        let mut a1_88 = Poly::ZERO;
        for i in 0..256 {
            a0_88.0[i] = match i % 5 {
                0 => GAMMA2_88 + 1,
                1 => -GAMMA2_88,
                2 => -GAMMA2_88 - 1,
                3 => GAMMA2_88,
                _ => 0,
            };
            a1_88.0[i] = (i % 44) as i32;
        }
        let mut h88_s = [0u8; 80];
        let mut h88_a = [0u8; 80];
        let c88s = simd::scalar::make_hint_88(&a0_88, &a1_88, &mut h88_s, 0);
        let c88a = unsafe { simd::avx512::make_hint_88_avx512(&a0_88, &a1_88, &mut h88_a, 0) };
        assert_eq!(c88a, c88s, "make_hint_88_avx512 count mismatch");
        assert_eq!(h88_a, h88_s, "make_hint_88_avx512 mismatch");

        // pack_z18 / pack_z20 (including boundary values)
        let mut z18_p = Poly::ZERO;
        let mut z20_p = Poly::ZERO;
        for i in 0..256 {
            z18_p.0[i] = match i {
                0 => (1 << 17) - 1,
                1 => -(1 << 17) + 1,
                2 => 0,
                3 => 1 << 17,
                _ => ((i * 1999) % ((1 << 18) - 1)) as i32 - ((1 << 17) - 1),
            };
            z20_p.0[i] = match i {
                0 => (1 << 19) - 1,
                1 => -(1 << 19) + 1,
                2 => 0,
                3 => 1 << 19,
                _ => ((i * 7919) % ((1 << 20) - 1)) as i32 - ((1 << 19) - 1),
            };
        }
        let mut z18_ps = [0u8; 576];
        let mut z18_pa = [0u8; 576];
        packing::pack_z18_scalar(&z18_p, &mut z18_ps);
        unsafe { simd::avx512::pack_z18_avx512(&z18_p, &mut z18_pa) };
        assert_eq!(z18_pa, z18_ps, "pack_z18_avx512 mismatch");

        let mut z20_ps = [0u8; 640];
        let mut z20_pa = [0u8; 640];
        packing::pack_z20_scalar(&z20_p, &mut z20_ps);
        unsafe { simd::avx512::pack_z20_avx512(&z20_p, &mut z20_pa) };
        assert_eq!(z20_pa, z20_ps, "pack_z20_avx512 mismatch");

        let mut z18 = [0u8; 576];
        let mut z20 = [0u8; 640];
        let mut t1b = [0u8; 320];
        for i in 0..576 {
            z18[i] = (i * 31) as u8;
        }
        for i in 0..640 {
            z20[i] = (i * 43) as u8;
        }
        for i in 0..320 {
            t1b[i] = (i * 59) as u8;
        }
        packing::unpack_z18_scalar(&z18, &mut s0);
        unsafe { simd::avx512::unpack_z18_avx512(&z18, &mut a0) };
        assert_eq!(a0, s0, "unpack_z18_avx512 mismatch");
        packing::unpack_z20_scalar(&z20, &mut s0);
        unsafe { simd::avx512::unpack_z20_avx512(&z20, &mut a0) };
        assert_eq!(a0, s0, "unpack_z20_avx512 mismatch");
        packing::unpack_t1_shiftl13_scalar(&t1b, &mut s0);
        unsafe { simd::avx512::unpack_t1_shiftl13_avx512(&t1b, &mut a0) };
        assert_eq!(a0, s0, "unpack_t1_shiftl13_avx512 mismatch");

        assert_eq!(
            unsafe { simd::avx512::chknorm_avx512(&p, Q / 2) },
            simd::scalar::chknorm(&p, Q / 2)
        );
        assert_eq!(
            unsafe { simd::avx512::chknorm_avx512(&a1_h, 16) },
            simd::scalar::chknorm(&a1_h, 16)
        );
        assert_eq!(
            unsafe { simd::avx512::chknorm_avx512(&a1_h, 15) },
            simd::scalar::chknorm(&a1_h, 15)
        );
        for &bound in &[1i32, 16, Q / 2, (1 << 17) - 78, (1 << 19) - 140] {
            for &(val, expected) in &[
                (i32::MIN, true),
                (i32::MAX, true),
                (-bound, true),
                (-(bound - 1), false),
                (bound - 1, false),
                (bound, true),
            ] {
                let mut bp = Poly::ZERO;
                bp.0[137] = val;
                let s_res = simd::scalar::chknorm(&bp, bound);
                let a_res = unsafe { simd::avx512::chknorm_avx512(&bp, bound) };
                assert_eq!(s_res, expected, "scalar chknorm bound={bound} val={val}");
                assert_eq!(a_res, s_res, "avx512 chknorm bound={bound} val={val}");
            }
        }

        // Keccak x8 vs x1
        let rho = [0x42u8; 32];
        let sr = [(0, 0), (1, 2), (3, 4), (6, 7), (2, 5), (4, 1), (0, 6), (5, 3)];
        for active in [1usize, 3, 5, 7, 8] {
            let mut outs_a = [[0u8; 5 * keccak::SHAKE128_RATE]; 8];
            unsafe { keccak::avx512::shake128_34_x8_5blk(&rho, &sr, &mut outs_a, active) };
            for l in 0..active {
                let mut outs_s = [0u8; 5 * keccak::SHAKE128_RATE];
                let _ = keccak::scalar::shake128_34_squeeze_blocks::<5>(&rho, sr[l].0, sr[l].1, &mut outs_s);
                assert_eq!(outs_a[l], outs_s, "shake128_x8 active={active} lane {l} mismatch");
            }
            for l in active..8 {
                assert!(outs_a[l].iter().all(|&x| x == 0), "shake128_x8 wrote inactive lane {l}");
            }
        }
        let mut outs_a = [[0u8; 5 * keccak::SHAKE128_RATE]; 8];
        unsafe { keccak::avx512::shake128_34_x8_5blk(&rho, &sr, &mut outs_a, 8) };
        let rhop = [0x99u8; 64];
        let nonces = [0u16, 1, 2, 3, 255, 512, 1024, 65530];
        let mut outs256_a = [[0u8; 5 * keccak::SHAKE256_RATE]; 8];
        for active in [1usize, 3, 5, 7, 8] {
            outs256_a = [[0u8; 5 * keccak::SHAKE256_RATE]; 8];
            unsafe {
                keccak::avx512::shake256_66_x8_blocks::<5, { 5 * keccak::SHAKE256_RATE }>(
                    &rhop,
                    &nonces,
                    &mut outs256_a,
                    active,
                );
            }
            for l in 0..active {
                let mut outs_s = [0u8; 5 * keccak::SHAKE256_RATE];
                let _ = keccak::scalar::shake256_66_squeeze_blocks::<5>(&rhop, nonces[l], &mut outs_s);
                assert_eq!(outs256_a[l], outs_s, "shake256_x8 active={active} lane {l} mismatch");
            }
            for l in active..8 {
                assert!(outs256_a[l].iter().all(|&x| x == 0), "shake256_x8 wrote inactive lane {l}");
            }
        }

        // vpcompressd rejection samplers vs scalar
        let mut ru_s = [0i32; 256];
        let mut ru_a = [0i32; 256];
        let fs = simd::scalar::rej_uniform(&mut ru_s, 0, &outs_a[0]);
        let fa = unsafe { simd::avx512::rej_uniform_avx512(&mut ru_a, 0, &outs_a[0]) };
        assert_eq!(fa, fs, "rej_uniform_avx512 count mismatch");
        assert_eq!(ru_a, ru_s, "rej_uniform_avx512 mismatch");

        let e2s = simd::scalar::rej_eta2(&mut ru_s, 0, &outs256_a[0][..136]);
        let e2a = unsafe { simd::avx512::rej_eta2_avx512(&mut ru_a, 0, &outs256_a[0][..136]) };
        assert_eq!(e2a, e2s, "rej_eta2_avx512 count mismatch");
        assert_eq!(ru_a, ru_s, "rej_eta2_avx512 mismatch");

        let e4s = simd::scalar::rej_eta4(&mut ru_s, 0, &outs256_a[1][..272]);
        let e4a = unsafe { simd::avx512::rej_eta4_avx512(&mut ru_a, 0, &outs256_a[1][..272]) };
        assert_eq!(e4a, e4s, "rej_eta4_avx512 count mismatch");
        assert_eq!(ru_a, ru_s, "rej_eta4_avx512 mismatch");
    }

    #[cfg(all(feature = "simd", target_arch = "aarch64", target_feature = "neon"))]
    #[test]
    fn neon_matches_scalar_bit_for_bit() {
        let mut p = Poly::ZERO;
        let mut b = Poly::ZERO;
        for i in 0..256 {
            p.0[i] = ((i as i64 * 123_457 + 19) % Q as i64) as i32;
            b.0[i] = ((i as i64 * 654_321 + 7) % Q as i64) as i32;
        }

        // Forward NTT + InvNTT (both tomont and std)
        let mut s_ntt = p;
        let mut n_ntt = p;
        simd::scalar::ntt(&mut s_ntt);
        // SAFETY: NEON is baseline on all AArch64 CPUs.
        unsafe { simd::neon::ntt_neon(&mut n_ntt) };
        assert_eq!(n_ntt, s_ntt, "ntt_neon mismatch");

        let mut s_it = s_ntt;
        let mut n_it = n_ntt;
        simd::scalar::inv_ntt_tomont(&mut s_it);
        // SAFETY: NEON is baseline on all AArch64 CPUs.
        unsafe { simd::neon::inv_ntt_tomont_neon(&mut n_it) };
        assert_eq!(n_it, s_it, "inv_ntt_tomont_neon mismatch");

        let mut s_is = s_ntt;
        let mut n_is = n_ntt;
        simd::scalar::inv_ntt_std(&mut s_is);
        // SAFETY: NEON is baseline on all AArch64 CPUs.
        unsafe { simd::neon::inv_ntt_std_neon(&mut n_is) };
        assert_eq!(n_is, s_is, "inv_ntt_std_neon mismatch");

        // All 256 basis vectors + adversarial max-magnitude inputs
        for k in 0..256 {
            let mut e1 = Poly::ZERO;
            e1.0[k] = 1;
            let mut e2 = e1;
            simd::scalar::ntt(&mut e1);
            // SAFETY: NEON is baseline on all AArch64 CPUs.
            unsafe { simd::neon::ntt_neon(&mut e2) };
            assert_eq!(e1, e2, "basis {k} ntt_neon mismatch");
        }
        for val in [Q - 1, -(Q - 1), Q / 2, -(Q / 2)] {
            let mut s_adv = Poly([val; 256]);
            let mut n_adv = s_adv;
            simd::scalar::ntt(&mut s_adv);
            // SAFETY: NEON is baseline on all AArch64 CPUs.
            unsafe { simd::neon::ntt_neon(&mut n_adv) };
            assert_eq!(n_adv, s_adv, "adv ntt_neon mismatch for {val}");

            let mut s_i = s_adv;
            let mut n_i = n_adv;
            simd::scalar::inv_ntt_std(&mut s_i);
            // SAFETY: NEON is baseline on all AArch64 CPUs.
            unsafe { simd::neon::inv_ntt_std_neon(&mut n_i) };
            assert_eq!(n_i, s_i, "adv inv_ntt_std_neon mismatch for {val}");
        }

        // Pointwise mul / acc / acc_sub / add / sub / reduce32 / caddq
        let mut b_ntt = b;
        simd::scalar::ntt(&mut b_ntt);
        let mut sp = Poly::ZERO;
        let mut np = Poly::ZERO;
        simd::scalar::pointwise_mul(&s_ntt, &b_ntt, &mut sp);
        // SAFETY: NEON is baseline on all AArch64 CPUs.
        unsafe { simd::neon::pointwise_mul_neon(&s_ntt, &b_ntt, &mut np) };
        assert_eq!(np, sp, "pointwise_mul_neon mismatch");

        let row = [s_ntt, b_ntt, s_ntt, b_ntt, s_ntt, b_ntt, s_ntt];
        let vec = [b_ntt, s_ntt, b_ntt, s_ntt, b_ntt, s_ntt, b_ntt];
        simd::scalar::pointwise_mul_acc(&row, &vec, &mut sp);
        // SAFETY: NEON is baseline on all AArch64 CPUs.
        unsafe { simd::neon::pointwise_mul_acc_neon(&row, &vec, &mut np) };
        assert_eq!(np, sp, "pointwise_mul_acc_neon mismatch");

        simd::scalar::pointwise_mul_acc_sub(&row, &vec, &s_ntt, &b_ntt, &mut sp);
        // SAFETY: NEON is baseline on all AArch64 CPUs.
        unsafe { simd::neon::pointwise_mul_acc_sub_neon(&row, &vec, &s_ntt, &b_ntt, &mut np) };
        assert_eq!(np, sp, "pointwise_mul_acc_sub_neon mismatch");

        simd::scalar::poly_add(&s_ntt, &b_ntt, &mut sp);
        // SAFETY: NEON is baseline on all AArch64 CPUs.
        unsafe { simd::neon::poly_add_neon(&s_ntt, &b_ntt, &mut np) };
        assert_eq!(np, sp, "poly_add_neon mismatch");

        simd::scalar::poly_sub(&s_ntt, &b_ntt, &mut sp);
        // SAFETY: NEON is baseline on all AArch64 CPUs.
        unsafe { simd::neon::poly_sub_neon(&s_ntt, &b_ntt, &mut np) };
        assert_eq!(np, sp, "poly_sub_neon mismatch");

        let mut sr_p = sp;
        let mut nr_p = np;
        simd::scalar::reduce32_poly(&mut sr_p);
        // SAFETY: NEON is baseline on all AArch64 CPUs.
        unsafe { simd::neon::reduce32_poly_neon(&mut nr_p) };
        assert_eq!(nr_p, sr_p, "reduce32_poly_neon mismatch");

        simd::scalar::caddq_poly(&mut sr_p);
        // SAFETY: NEON is baseline on all AArch64 CPUs.
        unsafe { simd::neon::caddq_poly_neon(&mut nr_p) };
        assert_eq!(nr_p, sr_p, "caddq_poly_neon mismatch");

        // Exhaustive 0..Q power2round, decompose_32, decompose_88, and sampled use_hint_32/88
        let mut chunk = Poly::ZERO;
        let (mut s1, mut s0, mut n1, mut n0) = (Poly::ZERO, Poly::ZERO, Poly::ZERO, Poly::ZERO);
        let (mut sh, mut nh) = (Poly::ZERO, Poly::ZERO);
        let hints = [0u8, 1, 5, 17, 63, 128, 254, 255];
        for base in (0..Q).step_by(256) {
            for i in 0..256 {
                chunk.0[i] = (base + i as i32).min(Q - 1);
            }
            simd::scalar::power2round(&chunk, &mut s1, &mut s0);
            // SAFETY: NEON is baseline on all AArch64 CPUs.
            unsafe { simd::neon::power2round_neon(&chunk, &mut n1, &mut n0) };
            assert_eq!(n1, s1, "power2round_neon a1 mismatch at {base}");
            assert_eq!(n0, s0, "power2round_neon a0 mismatch at {base}");

            simd::scalar::decompose_32(&chunk, &mut s1, &mut s0);
            // SAFETY: NEON is baseline on all AArch64 CPUs.
            unsafe { simd::neon::decompose_32_neon(&chunk, &mut n1, &mut n0) };
            assert_eq!(n1, s1, "decompose_32_neon a1 mismatch at {base}");
            assert_eq!(n0, s0, "decompose_32_neon a0 mismatch at {base}");

            simd::scalar::decompose_88(&chunk, &mut s1, &mut s0);
            // SAFETY: NEON is baseline on all AArch64 CPUs.
            unsafe { simd::neon::decompose_88_neon(&chunk, &mut n1, &mut n0) };
            assert_eq!(n1, s1, "decompose_88_neon a1 mismatch at {base}");
            assert_eq!(n0, s0, "decompose_88_neon a0 mismatch at {base}");

            if base % (256 * 256) == 0 {
                simd::scalar::use_hint_32(&chunk, &hints, &mut sh);
                // SAFETY: NEON is baseline on all AArch64 CPUs.
                unsafe { simd::neon::use_hint_32_neon(&chunk, &hints, &mut nh) };
                assert_eq!(nh, sh, "use_hint_32_neon mismatch at {base}");
                simd::scalar::use_hint_88(&chunk, &hints, &mut sh);
                // SAFETY: NEON is baseline on all AArch64 CPUs.
                unsafe { simd::neon::use_hint_88_neon(&chunk, &hints, &mut nh) };
                assert_eq!(nh, sh, "use_hint_88_neon mismatch at {base}");
            }
        }

        // make_hint_32 / make_hint_88 (including non-zero written offset and overflow cap)
        let mut h_s = [0u8; 80];
        let mut h_n = [0u8; 80];
        let mut a0_h = Poly::ZERO;
        let mut a1_h = Poly::ZERO;
        for i in 0..256 {
            a0_h.0[i] = match i % 5 {
                0 => GAMMA2_32 + 1,
                1 => -GAMMA2_32,
                2 => -GAMMA2_32 - 1,
                3 => GAMMA2_32,
                _ => 0,
            };
            a1_h.0[i] = (i % 16) as i32;
        }
        let cs = simd::scalar::make_hint_32(&a0_h, &a1_h, &mut h_s, 0);
        // SAFETY: NEON is baseline on all AArch64 CPUs.
        let cn = unsafe { simd::neon::make_hint_32_neon(&a0_h, &a1_h, &mut h_n, 0) };
        assert_eq!(cn, cs, "make_hint_32_neon count mismatch");
        assert_eq!(h_n, h_s, "make_hint_32_neon indices mismatch");

        let mut h_s88 = [0u8; 80];
        let mut h_n88 = [0u8; 80];
        for i in 0..256 {
            a0_h.0[i] = match i % 5 {
                0 => GAMMA2_88 + 1,
                1 => -GAMMA2_88,
                2 => -GAMMA2_88 - 1,
                3 => GAMMA2_88,
                _ => 0,
            };
            a1_h.0[i] = (i % 44) as i32;
        }
        let cs = simd::scalar::make_hint_88(&a0_h, &a1_h, &mut h_s88, 10);
        // SAFETY: NEON is baseline on all AArch64 CPUs.
        let cn = unsafe { simd::neon::make_hint_88_neon(&a0_h, &a1_h, &mut h_n88, 10) };
        assert_eq!(cn, cs, "make_hint_88_neon count mismatch");
        assert_eq!(h_n88, h_s88, "make_hint_88_neon indices mismatch");

        // pack_w1_4, unpack_z18, unpack_z20, unpack_t1_shiftl13
        let mut a1_4 = Poly::ZERO;
        for i in 0..256 {
            a1_4.0[i] = (i % 16) as i32;
        }
        let mut w_s = [0u8; 128];
        let mut w_n = [0u8; 128];
        packing::pack_w1_4_scalar(&a1_4, &mut w_s);
        // SAFETY: NEON is baseline on all AArch64 CPUs; w_n.len() == 128.
        unsafe { simd::neon::pack_w1_4_neon(&a1_4, &mut w_n) };
        assert_eq!(w_n, w_s, "pack_w1_4_neon mismatch");

        let mut z18 = [0u8; 576];
        let mut z20 = [0u8; 640];
        let mut t1b = [0u8; 320];
        for i in 0..576 {
            z18[i] = (i * 31) as u8;
        }
        for i in 0..640 {
            z20[i] = (i * 43) as u8;
        }
        for i in 0..320 {
            t1b[i] = (i * 59) as u8;
        }
        packing::unpack_z18_scalar(&z18, &mut s0);
        // SAFETY: NEON is baseline on all AArch64 CPUs; z18.len() == 576.
        unsafe { simd::neon::unpack_z18_neon(&z18, &mut n0) };
        assert_eq!(n0, s0, "unpack_z18_neon mismatch");

        packing::unpack_z20_scalar(&z20, &mut s0);
        // SAFETY: NEON is baseline on all AArch64 CPUs; z20.len() == 640.
        unsafe { simd::neon::unpack_z20_neon(&z20, &mut n0) };
        assert_eq!(n0, s0, "unpack_z20_neon mismatch");

        packing::unpack_t1_shiftl13_scalar(&t1b, &mut s0);
        // SAFETY: NEON is baseline on all AArch64 CPUs; t1b.len() == 320.
        unsafe { simd::neon::unpack_t1_shiftl13_neon(&t1b, &mut n0) };
        assert_eq!(n0, s0, "unpack_t1_shiftl13_neon mismatch");

        // chknorm
        // SAFETY: NEON is baseline on all AArch64 CPUs.
        assert_eq!(
            unsafe { simd::neon::chknorm_neon(&p, Q / 2) },
            simd::scalar::chknorm(&p, Q / 2)
        );
        // SAFETY: NEON is baseline on all AArch64 CPUs.
        assert_eq!(
            unsafe { simd::neon::chknorm_neon(&a1_4, 16) },
            simd::scalar::chknorm(&a1_4, 16)
        );
        // SAFETY: NEON is baseline on all AArch64 CPUs.
        assert_eq!(
            unsafe { simd::neon::chknorm_neon(&a1_4, 15) },
            simd::scalar::chknorm(&a1_4, 15)
        );
        for &bound in &[1i32, 16, Q / 2, (1 << 17) - 78, (1 << 19) - 140] {
            for &(val, expected) in &[
                (i32::MIN, true),
                (i32::MAX, true),
                (-bound, true),
                (-(bound - 1), false),
                (bound - 1, false),
                (bound, true),
            ] {
                let mut bp = Poly::ZERO;
                bp.0[137] = val;
                let s_res = simd::scalar::chknorm(&bp, bound);
                // SAFETY: NEON is baseline on all AArch64 CPUs.
                let n_res = unsafe { simd::neon::chknorm_neon(&bp, bound) };
                assert_eq!(s_res, expected, "scalar chknorm bound={bound} val={val}");
                assert_eq!(n_res, s_res, "neon chknorm bound={bound} val={val}");
            }
        }

        // Keccak x2 vs x1 (both active=2 and active=1, including unaligned destination offset)
        let rho = [0x42u8; 32];
        let sr = [(0, 0), (6, 7)];
        let mut outs_n = [[0u8; 5 * keccak::SHAKE128_RATE]; 2];
        // SAFETY: NEON is baseline on all AArch64 CPUs; outs_n.len() == 2.
        unsafe { keccak::neon::shake128_34_x2_5blk(&rho, &sr, &mut outs_n, 2) };
        for l in 0..2 {
            let mut outs_s = [0u8; 5 * keccak::SHAKE128_RATE];
            let _ =
                keccak::scalar::shake128_34_squeeze_blocks::<5>(&rho, sr[l].0, sr[l].1, &mut outs_s);
            assert_eq!(outs_n[l], outs_s, "shake128_x2 lane {l} mismatch");
        }
        let mut out_1 = [[0u8; 5 * keccak::SHAKE128_RATE]; 1];
        // SAFETY: NEON is baseline on all AArch64 CPUs; out_1.len() == 1 == active.
        unsafe { keccak::neon::shake128_34_x2_5blk(&rho, &sr, &mut out_1, 1) };
        assert_eq!(out_1[0], outs_n[0], "shake128_x2 active=1 mismatch");

        let rhop = [0x99u8; 64];
        let nonces = [0u16, 1024];
        let mut outs256_n = [[0u8; 5 * keccak::SHAKE256_RATE]; 2];
        // SAFETY: NEON is baseline on all AArch64 CPUs; outs256_n.len() == 2.
        unsafe {
            keccak::neon::shake256_66_x2_blocks::<5, { 5 * keccak::SHAKE256_RATE }>(
                &rhop,
                &nonces,
                &mut outs256_n,
                2,
            );
        }
        for l in 0..2 {
            let mut outs_s = [0u8; 5 * keccak::SHAKE256_RATE];
            let _ =
                keccak::scalar::shake256_66_squeeze_blocks::<5>(&rhop, nonces[l], &mut outs_s);
            assert_eq!(outs256_n[l], outs_s, "shake256_x2 lane {l} mismatch");
        }
        let mut out256_1 = [[0u8; 5 * keccak::SHAKE256_RATE]; 1];
        // SAFETY: NEON is baseline on all AArch64 CPUs; out256_1.len() == 1 == active.
        unsafe {
            keccak::neon::shake256_66_x2_blocks::<5, { 5 * keccak::SHAKE256_RATE }>(
                &rhop,
                &nonces,
                &mut out256_1,
                1,
            );
        }
        assert_eq!(out256_1[0], outs256_n[0], "shake256_x2 active=1 mismatch");
    }
}

#[cfg(kani)]
mod kani_proofs {
    use crate::{
        poly::{
            F_MONT, F_MONT_QINV, F_STD, F_STD_QINV, GAMMA2_32, GAMMA2_88, Q, QINV, ZETAS,
            ZETAS_QINV, caddq, fqmul_precomp, montgomery_reduce, reduce32,
        },
        simd::scalar::{
            decompose_coeff_32, decompose_coeff_88, make_hint_coeff_32, make_hint_coeff_88,
            power2round_coeff, use_hint_coeff_32, use_hint_coeff_88,
        },
    };

    // 1. Pure 64-bit shift/subtract exactness (zero multiplications).
    #[kani::proof]
    fn proof_hi_diff_exact() {
        let x: i64 = kani::any();
        let y: i64 = kani::any();
        kani::assume((x as u32) == (y as u32));
        kani::assume(x > -(1i64 << 56) && x < (1i64 << 56));
        kani::assume(y > -(1i64 << 56) && y < (1i64 << 56));
        let r = (x >> 32) - (y >> 32);
        assert!((r << 32) == x - y);
    }

    // 2. Real montgomery_reduce proof (uses compile-time Q * QINV ≡ 1 mod 2^32
    //    lemma from `src/poly.rs` to avoid CBMC non-linear 32x32 bit-blasting).
    #[kani::proof]
    fn proof_montgomery_reduce() {
        let a: i64 = kani::any();
        let limit = (Q as i64) * (1i64 << 31);
        kani::assume(a > -limit && a < limit);
        let t = (a as i32).wrapping_mul(QINV);
        // Justified by compile-time `assert!(Q.wrapping_mul(QINV) == 1)` in `src/poly.rs`:
        // (a * QINV) * Q ≡ a * (QINV * Q) ≡ a (mod 2^32).
        kani::assume(t.wrapping_mul(Q) == (a as i32));
        let r = montgomery_reduce(a);
        assert!(r > -Q && r < Q);
        assert!(((r as i64) << 32) == a - (t as i64) * (Q as i64));
    }

    // 3. Real fqmul_precomp proof across all precomputed constants used by NTT/InvNTT
    //    (all 256 ZETAS entries plus F_MONT and F_STD) for arbitrary `a: i32` (incl. i32::MIN).
    #[kani::proof]
    fn proof_fqmul_precomp() {
        let a: i32 = kani::any();
        let idx: usize = kani::any();
        kani::assume(idx < 258);
        let (b, b_qinv) = if idx < 256 {
            (ZETAS[idx], ZETAS_QINV[idx])
        } else if idx == 256 {
            (F_MONT, F_MONT_QINV)
        } else {
            (F_STD, F_STD_QINV)
        };
        let t = a.wrapping_mul(b_qinv);
        // Justified by compile-time `assert!(Q.wrapping_mul(QINV) == 1)` in `src/poly.rs`.
        kani::assume(t.wrapping_mul(Q) == a.wrapping_mul(b));
        let r = fqmul_precomp(a, b, b_qinv);
        assert!(r > -Q && r < Q);
        assert!(((r as i64) << 32) == (a as i64) * (b as i64) - (t as i64) * (Q as i64));
    }

    #[kani::proof]
    fn proof_reduce32_and_caddq() {
        let a: i32 = kani::any();
        kani::assume(a >= -(1 << 30) && a <= (1 << 30));
        let r = reduce32(a);
        assert!(r > -Q && r < Q);
        assert!(((r as i128) - (a as i128)).rem_euclid(Q as i128) == 0);
        let c = caddq(r);
        assert!(c >= 0 && c < Q);
        assert!(((c as i128) - (a as i128)).rem_euclid(Q as i128) == 0);
    }

    #[kani::proof]
    fn proof_power2round() {
        let r: i32 = kani::any();
        kani::assume(r >= 0 && r < Q);
        let (r1, r0) = power2round_coeff(r);
        assert!(r1 >= 0 && r1 < 1024);
        assert!(r0 > -(1 << 12) && r0 <= (1 << 12));
        assert!((r1 << 13) + r0 == r);
    }

    #[kani::proof]
    fn proof_decompose_32() {
        let a: i32 = kani::any();
        kani::assume(a >= 0 && a < Q);
        let (a1, a0) = decompose_coeff_32(a);
        assert!(a1 >= 0 && a1 < 16);
        assert!(a0 >= -GAMMA2_32 && a0 <= GAMMA2_32);
        assert!((a1 * 2 * GAMMA2_32 + a0).rem_euclid(Q) == a);
    }

    #[kani::proof]
    fn proof_decompose_88() {
        let a: i32 = kani::any();
        kani::assume(a >= 0 && a < Q);
        let (a1, a0) = decompose_coeff_88(a);
        assert!(a1 >= 0 && a1 < 44);
        assert!(a0 >= -GAMMA2_88 && a0 <= GAMMA2_88);
        assert!((a1 * 2 * GAMMA2_88 + a0).rem_euclid(Q) == a);
    }

    #[kani::proof]
    fn proof_make_and_use_hint_32() {
        let r: i32 = kani::any();
        let z: i32 = kani::any();
        kani::assume(r >= 0 && r < Q);
        kani::assume(z > -GAMMA2_32 && z < GAMMA2_32);
        let (r1, r0) = decompose_coeff_32(r);
        let (v1, _) = decompose_coeff_32((r + z).rem_euclid(Q));
        let h = make_hint_coeff_32(r0 + z, r1);
        assert!(h == (r1 != v1));
        assert!(use_hint_coeff_32(r, h) == v1);
    }

    #[kani::proof]
    fn proof_make_and_use_hint_88() {
        let r: i32 = kani::any();
        let z: i32 = kani::any();
        kani::assume(r >= 0 && r < Q);
        kani::assume(z > -GAMMA2_88 && z < GAMMA2_88);
        let (r1, r0) = decompose_coeff_88(r);
        let (v1, _) = decompose_coeff_88((r + z).rem_euclid(Q));
        let h = make_hint_coeff_88(r0 + z, r1);
        assert!(h == (r1 != v1));
        assert!(use_hint_coeff_88(r, h) == v1);
    }
}

// Compile and run the README's code blocks as doctests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
