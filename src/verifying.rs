//! ML-DSA `VerifyingKey` with both cached-matrix warm verification and zero-alloc
//! streaming cold verification (`verify_encoded`, `verify_encoded_mu`).

use crate::{
    B32, B64, EncodedSignature, EncodedVerifyingKey, MlDsaParams, MuBuilder, Signature,
    keccak,
    packing,
    poly::{GAMMA2_32, Poly},
    sampling::{expand_a_into, expand_a_mul_acc_sub, sample_in_ball},
    simd,
};
use common::{Key, KeyExport, KeyInit, KeySizeUser};
use ctutils::CtEq;
use shake::Shake256;
use signature::{DigestVerifier, Error, MultipartVerifier};

/// An ML-DSA verification key with precomputed `tr`, `t1_2d_hat`, and `A_hat`.
///
/// Flat inline 64-byte aligned storage with zero heap allocations.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VerifyingKey<P: MlDsaParams> {
    rho: B32,
    t1_packed: P::T1Packed,
    tr: B64,
    t1_2d_hat: P::VecK,
    a_hat: P::MatKL,
}

impl<P: MlDsaParams> VerifyingKey<P> {
    /// Construct a `VerifyingKey` reusing an already-expanded `A_hat` and precomputed `tr`
    /// (used by `SigningKey::verifying_key` with zero redundant hashing or matrix expansion).
    #[inline(never)]
    pub(crate) fn from_parts(
        rho: B32,
        t1_packed: &P::T1Packed,
        tr: B64,
        a_hat: &P::MatKL,
    ) -> Self {
        let mut t1_2d_hat = P::zero_vec_k();
        for i in 0..P::K {
            let p = &mut t1_2d_hat.as_mut()[i];
            simd::unpack_t1_shiftl13(&t1_packed.as_ref()[i * 320..(i + 1) * 320], p);
            simd::ntt(p);
        }
        Self {
            rho,
            t1_packed: t1_packed.clone(),
            tr,
            t1_2d_hat,
            a_hat: a_hat.clone(),
        }
    }

    /// Computes `mu` according to FIPS 204 for use in `ML-DSA.Sign` and `ML-DSA.Verify`.
    ///
    /// # Errors
    /// Returns [`Error`] if `ctx.len() > 255` or `Mp` returns an error.
    pub fn compute_mu<F: FnOnce(&mut Shake256) -> Result<(), Error>>(
        &self,
        Mp: F,
        ctx: &[u8],
    ) -> Result<B64, Error> {
        if ctx.len() > 255 {
            return Err(Error::new());
        }
        use shake::digest::Update;
        let mut s = Shake256::default();
        s.update(self.tr.as_slice());
        s.update(&[0u8, ctx.len() as u8]);
        s.update(ctx);
        Mp(&mut s)?;
        Ok(crate::finalize_shake_to_b64(s))
    }

    /// FIPS 204 Algorithm 8: `ML-DSA.Verify_internal`.
    #[must_use]
    pub fn verify_internal(&self, M: &[u8], sigma: &Signature<P>) -> bool {
        let mu = MuBuilder::internal(self.tr.as_slice(), &[M]);
        self.raw_verify_mu_bytes(&mu, &sigma.bytes)
    }

    /// FIPS 204 Algorithm 3: `ML-DSA.Verify` with explicit context string.
    #[must_use]
    pub fn verify_with_context(&self, M: &[u8], ctx: &[u8], sigma: &Signature<P>) -> bool {
        self.raw_verify_with_context(&[M], ctx, &sigma.bytes)
    }

    /// FIPS 204 Algorithm 3: `ML-DSA.Verify` with precomputed `mu`.
    #[must_use]
    pub fn verify_mu(&self, mu: &B64, sigma: &Signature<P>) -> bool {
        self.raw_verify_mu_bytes(mu, &sigma.bytes)
    }

    /// Verify raw encoded signature bytes directly against this warm `VerifyingKey`
    /// (avoids materializing a separate `Signature<P>`).
    #[must_use]
    pub fn verify_encoded_sig(&self, msg: &[u8], ctx: &[u8], sig: &EncodedSignature<P>) -> bool {
        self.raw_verify_with_context(&[msg], ctx, sig)
    }

    /// Streaming zero-allocation cold verification directly from wire `pk` and `sig` bytes.
    ///
    /// Never stores the `K x L` matrix `A_hat` (expands one row at a time via batched Keccak
    /// and accumulates directly into `w'_approx`).
    #[must_use]
    pub fn verify_encoded(
        pk: &EncodedVerifyingKey<P>,
        msg: &[u8],
        ctx: &[u8],
        sig: &EncodedSignature<P>,
    ) -> bool {
        if ctx.len() > 255 {
            return false;
        }
        let mut tr = [0u8; 64];
        keccak::shake256_2(pk.as_ref(), &[], &mut tr);
        let mu = MuBuilder::new(&tr, ctx).message(&[msg]);
        Self::verify_encoded_mu(pk, &mu, sig)
    }

    /// Streaming zero-allocation cold verification directly from wire `pk`, precomputed `mu`,
    /// and wire `sig` bytes.
    #[must_use]
    pub fn verify_encoded_mu(
        pk: &EncodedVerifyingKey<P>,
        mu: &B64,
        sig: &EncodedSignature<P>,
    ) -> bool {
        let sig_bytes = sig.as_slice();
        let c_tilde_len = P::LAMBDA;
        let z_total_len = P::L * P::Z_POLY_BYTES;
        let hint_off = c_tilde_len + z_total_len;

        let c_tilde = &sig_bytes[..c_tilde_len];
        let z_bytes = &sig_bytes[c_tilde_len..hint_off];
        let hint_bytes = &sig_bytes[hint_off..];

        // 1. Validate hint encoding strictly (FIPS 204 Algorithm 21).
        if !packing::validate_hint_bytes(hint_bytes, P::K, P::OMEGA) {
            return false;
        }

        // 2. Unpack z and check ||z||_inf < gamma1 - beta before transforming.
        let mut z_hat = P::zero_vec_l();
        let bound = P::GAMMA1 - P::BETA;
        if P::Z_POLY_BYTES == 576 {
            for j in 0..P::L {
                let p = &mut z_hat.as_mut()[j];
                simd::unpack_z18(&z_bytes[j * 576..(j + 1) * 576], p);
                if simd::chknorm(p, bound) {
                    return false;
                }
                simd::ntt(p);
            }
        } else {
            for j in 0..P::L {
                let p = &mut z_hat.as_mut()[j];
                simd::unpack_z20(&z_bytes[j * 640..(j + 1) * 640], p);
                if simd::chknorm(p, bound) {
                    return false;
                }
                simd::ntt(p);
            }
        }

        // 3. Parse rho and t1_2d_hat.
        let pk_bytes = pk.as_slice();
        let mut rho = [0u8; 32];
        rho.copy_from_slice(&pk_bytes[..32]);
        let t1_bytes = &pk_bytes[32..];
        let mut t1_2d_hat = P::zero_vec_k();
        for i in 0..P::K {
            let p = &mut t1_2d_hat.as_mut()[i];
            simd::unpack_t1_shiftl13(&t1_bytes[i * 320..(i + 1) * 320], p);
            simd::ntt(p);
        }

        // 4. Sample challenge c and NTT.
        let mut c_hat = Poly::ZERO;
        sample_in_ball(c_tilde, P::TAU, &mut c_hat);
        simd::ntt(&mut c_hat);

        // 5. Stream A_hat row-by-row and compute A_hat * z_hat - c_hat * t1_2d_hat.
        let mut w_approx = P::zero_vec_k();
        expand_a_mul_acc_sub::<P>(
            &rho,
            z_hat.as_ref(),
            &c_hat,
            t1_2d_hat.as_ref(),
            w_approx.as_mut(),
        );

        // 6. InvNTT, caddq, UseHint, pack w1, hash and compare c_tilde.
        finish_verify::<P>(mu, c_tilde, hint_bytes, w_approx.as_mut())
    }

    fn raw_verify_with_context(&self, M: &[&[u8]], ctx: &[u8], sig: &EncodedSignature<P>) -> bool {
        if ctx.len() > 255 {
            return false;
        }
        let mu = MuBuilder::new(self.tr.as_slice(), ctx).message(M);
        self.raw_verify_mu_bytes(&mu, sig)
    }

    fn raw_verify_mu_bytes(&self, mu: &B64, sig: &EncodedSignature<P>) -> bool {
        let sig_bytes = sig.as_slice();
        let c_tilde_len = P::LAMBDA;
        let z_total_len = P::L * P::Z_POLY_BYTES;
        let hint_off = c_tilde_len + z_total_len;

        let c_tilde = &sig_bytes[..c_tilde_len];
        let z_bytes = &sig_bytes[c_tilde_len..hint_off];
        let hint_bytes = &sig_bytes[hint_off..];

        if !packing::validate_hint_bytes(hint_bytes, P::K, P::OMEGA) {
            return false;
        }

        let mut z_hat = P::zero_vec_l();
        let bound = P::GAMMA1 - P::BETA;
        if P::Z_POLY_BYTES == 576 {
            for j in 0..P::L {
                let p = &mut z_hat.as_mut()[j];
                simd::unpack_z18(&z_bytes[j * 576..(j + 1) * 576], p);
                if simd::chknorm(p, bound) {
                    return false;
                }
                simd::ntt(p);
            }
        } else {
            for j in 0..P::L {
                let p = &mut z_hat.as_mut()[j];
                simd::unpack_z20(&z_bytes[j * 640..(j + 1) * 640], p);
                if simd::chknorm(p, bound) {
                    return false;
                }
                simd::ntt(p);
            }
        }

        let mut c_hat = Poly::ZERO;
        sample_in_ball(c_tilde, P::TAU, &mut c_hat);
        simd::ntt(&mut c_hat);

        let mut w_approx = P::zero_vec_k();
        let a_rows = self.a_hat.as_ref();
        for i in 0..P::K {
            let row = &a_rows[i * P::L..(i + 1) * P::L];
            simd::pointwise_mul_acc_sub(
                row,
                z_hat.as_ref(),
                &c_hat,
                &self.t1_2d_hat.as_ref()[i],
                &mut w_approx.as_mut()[i],
            );
        }

        finish_verify::<P>(mu, c_tilde, hint_bytes, w_approx.as_mut())
    }

    /// Encode the verifying key in FIPS 204 Algorithm 22 format (`pkEncode`).
    #[must_use]
    pub fn encode(&self) -> EncodedVerifyingKey<P> {
        let mut out = EncodedVerifyingKey::<P>::default();
        let bytes = out.as_mut_slice();
        bytes[..32].copy_from_slice(self.rho.as_slice());
        bytes[32..].copy_from_slice(self.t1_packed.as_ref());
        out
    }

    /// Decode the verifying key from FIPS 204 Algorithm 23 format (`pkDecode`).
    #[inline(never)]
    #[must_use]
    pub fn decode(enc: &EncodedVerifyingKey<P>) -> Self {
        let bytes = enc.as_slice();
        let mut rho = [0u8; 32];
        rho.copy_from_slice(&bytes[..32]);
        let mut t1_packed = P::zero_t1_packed();
        t1_packed.as_mut().copy_from_slice(&bytes[32..]);

        let mut tr = [0u8; 64];
        keccak::shake256_2(bytes, &[], &mut tr);

        let mut vk = Self {
            rho: B32::from(rho),
            t1_packed,
            tr: B64::from(tr),
            t1_2d_hat: P::zero_vec_k(),
            a_hat: P::zero_mat_kl(),
        };

        for i in 0..P::K {
            let p = &mut vk.t1_2d_hat.as_mut()[i];
            simd::unpack_t1_shiftl13(&vk.t1_packed.as_ref()[i * 320..(i + 1) * 320], p);
            simd::ntt(p);
        }
        expand_a_into::<P>(&rho, vk.a_hat.as_mut());
        vk
    }
}

#[inline]
fn finish_verify<P: MlDsaParams>(
    mu: &B64,
    c_tilde: &[u8],
    hint_bytes: &[u8],
    w_approx: &mut [Poly],
) -> bool {
    let (indices, cuts) = hint_bytes.split_at(P::OMEGA);
    let mut w1_buf = P::zero_w1_packed();
    let mut w1_poly = Poly::ZERO;
    let mut start = 0usize;

    for i in 0..P::K {
        let end = cuts[i] as usize;
        let h_slice = &indices[start..end];
        start = end;

        let wi = &mut w_approx[i];
        simd::inv_ntt_tomont(wi);
        simd::caddq_poly(wi);
        if P::GAMMA2 == GAMMA2_32 {
            simd::use_hint_32(wi, h_slice, &mut w1_poly);
            simd::pack_w1_4(&w1_poly, &mut w1_buf.as_mut()[i * 128..(i + 1) * 128]);
        } else {
            simd::use_hint_88(wi, h_slice, &mut w1_poly);
            simd::pack_w1_6(&w1_poly, &mut w1_buf.as_mut()[i * 192..(i + 1) * 192]);
        }
    }

    let mut cp_tilde = [0u8; 64];
    keccak::shake256_2(mu.as_slice(), w1_buf.as_ref(), &mut cp_tilde[..P::LAMBDA]);
    bool::from(c_tilde.ct_eq(&cp_tilde[..P::LAMBDA]))
}

impl<P: MlDsaParams> KeySizeUser for VerifyingKey<P> {
    type KeySize = P::VerifyingKeySize;
}

impl<P: MlDsaParams> KeyInit for VerifyingKey<P> {
    fn new(key: &Key<Self>) -> Self {
        Self::decode(key)
    }
}

impl<P: MlDsaParams> KeyExport for VerifyingKey<P> {
    fn to_bytes(&self) -> Key<Self> {
        self.encode()
    }
}

impl<P: MlDsaParams> core::hash::Hash for VerifyingKey<P> {
    fn hash<H: core::hash::Hasher>(&self, state: &mut H) {
        self.encode().hash(state);
    }
}

impl<P: MlDsaParams> signature::Verifier<Signature<P>> for VerifyingKey<P> {
    fn verify(&self, msg: &[u8], signature: &Signature<P>) -> Result<(), Error> {
        self.multipart_verify(&[msg], signature)
    }
}

impl<P: MlDsaParams> MultipartVerifier<Signature<P>> for VerifyingKey<P> {
    fn multipart_verify(&self, msg: &[&[u8]], signature: &Signature<P>) -> Result<(), Error> {
        self.raw_verify_with_context(msg, &[], &signature.bytes)
            .then_some(())
            .ok_or(Error::new())
    }
}

impl<P: MlDsaParams> DigestVerifier<Shake256, Signature<P>> for VerifyingKey<P> {
    fn verify_digest<F: Fn(&mut Shake256) -> Result<(), Error>>(
        &self,
        f: F,
        signature: &Signature<P>,
    ) -> Result<(), Error> {
        use shake::digest::Update;
        let mut s = Shake256::default();
        s.update(self.tr.as_slice());
        s.update(&[0u8, 0u8]);
        f(&mut s)?;
        let mu = crate::finalize_shake_to_b64(s);
        self.raw_verify_mu_bytes(&mu, &signature.bytes)
            .then_some(())
            .ok_or(Error::new())
    }
}
