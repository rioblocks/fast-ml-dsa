//! ML-DSA `SigningKey` and `ExpandedSigningKey` with zero heap allocations.

use crate::{
    B32, B64, EncodedSignature, EncodedVerifyingKey, ExpandedSigningKeyBytes, MlDsaParams,
    MuBuilder, Seed, Signature, VerifyingKey,
    keccak,
    packing,
    poly::Poly,
    sampling::{expand_a_into, expand_mask_into, expand_s_into, sample_in_ball},
    simd,
};
use common::{KeyExport, KeyInit, KeySizeUser, typenum::U32};
use core::fmt;
use ctutils::{Choice, CtEq};
use shake::Shake256;
use signature::{DigestSigner, Error, MultipartSigner, Signer};

#[cfg(feature = "rand_core")]
use {
    common::Generate,
    signature::{
        RandomizedDigestSigner, RandomizedMultipartSigner, RandomizedSigner,
        rand_core::TryCryptoRng,
    },
};

#[cfg(feature = "zeroize")]
use zeroize::{Zeroize, ZeroizeOnDrop};

/// ML-DSA signing key (private seed + expanded signing state + packed `t1`).
///
/// Stored completely flat inline with 64-byte alignment — zero heap allocations.
#[derive(Clone)]
pub struct SigningKey<P: MlDsaParams> {
    seed: Seed,
    expanded_key: ExpandedSigningKey<P>,
    t1_packed: P::T1Packed,
}

impl<P: MlDsaParams> SigningKey<P> {
    /// Deterministically generate a signing key pair from the specified [`Seed`] (FIPS 204 Algorithm 6).
    #[inline(never)]
    #[must_use]
    pub fn from_seed(xi: &Seed) -> Self {
        let mut sk = Self {
            seed: *xi,
            expanded_key: ExpandedSigningKey::zeroed(),
            t1_packed: P::zero_t1_packed(),
        };
        Self::init_from_seed(&mut sk, xi);
        sk
    }

    /// Initialize `dst` in place from `xi` to minimize stack usage even at `opt-level = 0`.
    fn init_from_seed(dst: &mut Self, xi: &Seed) {
        ExpandedSigningKey::init_from_seed_into(&mut dst.expanded_key, xi, &mut dst.t1_packed);
    }

    /// Generate an encoded verifying key and expanded signing key bytes directly from a seed.
    #[must_use]
    pub fn generate_keypair_encoded(
        seed: &Seed,
    ) -> (EncodedVerifyingKey<P>, ExpandedSigningKeyBytes<P>) {
        let sk = Self::from_seed(seed);
        let pk = sk.verifying_key_encoded();
        #[allow(deprecated)]
        let sk_bytes = sk.expanded_key.to_expanded();
        (pk, sk_bytes)
    }

    /// Encode the associated verifying key without constructing a full `VerifyingKey`.
    #[must_use]
    pub fn verifying_key_encoded(&self) -> EncodedVerifyingKey<P> {
        let mut out = EncodedVerifyingKey::<P>::default();
        let bytes = out.as_mut_slice();
        bytes[..32].copy_from_slice(self.expanded_key.rho.as_slice());
        bytes[32..].copy_from_slice(self.t1_packed.as_ref());
        out
    }

    /// One-shot sign directly from a 32-byte seed, returning the encoded signature bytes.
    ///
    /// # Errors
    /// Returns [`Error`] if `ctx.len() > 255` or rejection sampling is exhausted.
    pub fn sign_from_seed(
        seed: &Seed,
        msg: &[u8],
        ctx: &[u8],
        rnd: &B32,
    ) -> Result<EncodedSignature<P>, Error> {
        if ctx.len() > 255 {
            return Err(Error::new());
        }
        let sk = Self::from_seed(seed);
        let mu = MuBuilder::new(sk.expanded_key.tr.as_slice(), ctx).message(&[msg]);
        let sig = sk.expanded_key.try_raw_sign_mu(&mu, rnd)?;
        Ok(sig.encode())
    }

    /// Borrow the [`Seed`] value (32 bytes).
    #[inline]
    #[must_use]
    pub fn as_seed(&self) -> &Seed {
        &self.seed
    }

    /// Copy out the [`Seed`] value (32 bytes).
    #[inline]
    #[must_use]
    pub fn to_seed(&self) -> Seed {
        self.seed
    }

    /// Access the expanded form of the signing key.
    #[doc(hidden)]
    #[must_use]
    pub fn expanded_key(&self) -> &ExpandedSigningKey<P> {
        &self.expanded_key
    }
}

impl<P: MlDsaParams> KeySizeUser for SigningKey<P> {
    type KeySize = U32;
}

impl<P: MlDsaParams> KeyInit for SigningKey<P> {
    fn new(seed: &Seed) -> Self {
        Self::from_seed(seed)
    }
}

impl<P: MlDsaParams> KeyExport for SigningKey<P> {
    fn to_bytes(&self) -> Seed {
        self.to_seed()
    }
}

#[cfg(feature = "rand_core")]
impl<P: MlDsaParams> Generate for SigningKey<P> {
    fn try_generate_from_rng<R: TryCryptoRng + ?Sized>(rng: &mut R) -> Result<Self, R::Error> {
        let seed = Seed::try_generate_from_rng(rng)?;
        Ok(Self::from_seed(&seed))
    }
}

impl<P: MlDsaParams> fmt::Debug for SigningKey<P> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SigningKey").finish_non_exhaustive()
    }
}

impl<P: MlDsaParams> signature::Keypair for SigningKey<P> {
    type VerifyingKey = VerifyingKey<P>;

    fn verifying_key(&self) -> VerifyingKey<P> {
        VerifyingKey::from_parts(
            self.expanded_key.rho,
            &self.t1_packed,
            self.expanded_key.tr,
            &self.expanded_key.a_hat,
        )
    }
}

impl<P: MlDsaParams> Signer<Signature<P>> for SigningKey<P> {
    fn try_sign(&self, msg: &[u8]) -> Result<Signature<P>, Error> {
        self.try_multipart_sign(&[msg])
    }
}

impl<P: MlDsaParams> MultipartSigner<Signature<P>> for SigningKey<P> {
    fn try_multipart_sign(&self, msg: &[&[u8]]) -> Result<Signature<P>, Error> {
        self.expanded_key.raw_sign_deterministic(msg, &[])
    }
}

impl<P: MlDsaParams> DigestSigner<Shake256, Signature<P>> for SigningKey<P> {
    fn try_sign_digest<F: Fn(&mut Shake256) -> Result<(), Error>>(
        &self,
        f: F,
    ) -> Result<Signature<P>, Error> {
        self.expanded_key.try_sign_digest(&f)
    }
}

impl<P: MlDsaParams> PartialEq for SigningKey<P> {
    fn eq(&self, other: &Self) -> bool {
        self.ct_eq(other).into()
    }
}

impl<P: MlDsaParams> CtEq for SigningKey<P> {
    fn ct_eq(&self, other: &Self) -> Choice {
        self.expanded_key
            .ct_eq(&other.expanded_key)
            .and(self.seed.ct_eq(&other.seed))
    }
}

impl<P: MlDsaParams> Drop for SigningKey<P> {
    fn drop(&mut self) {
        #[cfg(feature = "zeroize")]
        self.seed.zeroize();
    }
}

#[cfg(feature = "zeroize")]
impl<P: MlDsaParams> ZeroizeOnDrop for SigningKey<P> {}

/// Expanded ML-DSA signing key storing canonical NTT-domain secrets and matrix `A_hat`.
///
/// Flat inline 64-byte aligned storage with zero heap allocations.
#[derive(Clone)]
pub struct ExpandedSigningKey<P: MlDsaParams> {
    pub(crate) rho: B32,
    pub(crate) k: B32,
    pub(crate) tr: B64,
    pub(crate) s1_hat: P::VecL,
    pub(crate) s2_hat: P::VecK,
    pub(crate) t0_hat: P::VecK,
    pub(crate) a_hat: P::MatKL,
}

impl<P: MlDsaParams> ExpandedSigningKey<P> {
    fn zeroed() -> Self {
        Self {
            rho: B32::default(),
            k: B32::default(),
            tr: B64::default(),
            s1_hat: P::zero_vec_l(),
            s2_hat: P::zero_vec_k(),
            t0_hat: P::zero_vec_k(),
            a_hat: P::zero_mat_kl(),
        }
    }

    fn init_from_seed_into(esk: &mut Self, xi: &Seed, t1_packed: &mut P::T1Packed) {
        let mut seedbuf = [0u8; 128];
        keccak::shake256_3(xi.as_slice(), &[P::K as u8], &[P::L as u8], &mut seedbuf);
        let mut rho = [0u8; 32];
        let mut rhop = [0u8; 64];
        let mut k_bytes = [0u8; 32];
        rho.copy_from_slice(&seedbuf[..32]);
        rhop.copy_from_slice(&seedbuf[32..96]);
        k_bytes.copy_from_slice(&seedbuf[96..128]);
        #[cfg(feature = "zeroize")]
        seedbuf.zeroize();

        esk.rho = B32::from(rho);
        esk.k = B32::from(k_bytes);
        #[cfg(feature = "zeroize")]
        k_bytes.zeroize();

        expand_a_into::<P>(&rho, esk.a_hat.as_mut());
        expand_s_into::<P>(&rhop, esk.s1_hat.as_mut(), esk.s2_hat.as_mut());
        #[cfg(feature = "zeroize")]
        rhop.zeroize();

        // Transform s1 -> s1_hat first; leave s2 untransformed until after adding to A*s1.
        for p in esk.s1_hat.as_mut() {
            simd::ntt(p);
        }

        let mut w_row = Poly::ZERO;
        let mut sum_row = Poly::ZERO;
        let mut t1_row = Poly::ZERO;
        let mut t0_row = Poly::ZERO;
        let a_rows = esk.a_hat.as_ref();
        for i in 0..P::K {
            let row = &a_rows[i * P::L..(i + 1) * P::L];
            simd::pointwise_mul_acc(row, esk.s1_hat.as_ref(), &mut w_row);
            simd::inv_ntt_tomont(&mut w_row);

            // esk.s2_hat[i] still holds raw s2[i]: add BEFORE transforming to NTT in place.
            // Eliminates all K redundant inv_ntt_std calls during KeyGen!
            let s2_row = &mut esk.s2_hat.as_mut()[i];
            simd::poly_add(&w_row, s2_row, &mut sum_row);
            simd::ntt(s2_row);
            simd::caddq_poly(&mut sum_row);

            simd::power2round(&sum_row, &mut t1_row, &mut t0_row);
            packing::pack_t1(&t1_row, &mut t1_packed.as_mut()[i * 320..(i + 1) * 320]);
            simd::ntt(&mut t0_row);
            esk.t0_hat.as_mut()[i] = t0_row;
        }
        #[cfg(feature = "zeroize")]
        {
            w_row.zeroize();
            sum_row.zeroize();
            t1_row.zeroize();
            t0_row.zeroize();
        }

        let mut tr = [0u8; 64];
        keccak::shake256_2(&rho, t1_packed.as_ref(), &mut tr);
        esk.tr = B64::from(tr);
    }

    /// Deterministically generate an expanded signing key from the specified seed.
    #[inline(never)]
    #[must_use]
    pub fn from_seed(seed: &Seed) -> Self {
        let mut esk = Self::zeroed();
        let mut t1_packed = P::zero_t1_packed();
        Self::init_from_seed_into(&mut esk, seed, &mut t1_packed);
        esk
    }

    /// Implementation of FIPS 204 Algorithm 7 (`ML-DSA.Sign_internal`).
    ///
    /// # Panics
    /// Panics if the rejection sampling loop exhausts all permitted nonces.
    #[must_use]
    pub fn sign_internal(&self, Mp: &[&[u8]], rnd: &B32) -> Signature<P> {
        let mu = MuBuilder::internal(self.tr.as_slice(), Mp);
        self.raw_sign_mu(&mu, rnd)
    }

    pub(crate) fn raw_sign_mu(&self, mu: &B64, rnd: &B32) -> Signature<P> {
        self.try_raw_sign_mu(mu, rnd)
            .expect("Rejection sampling failed to find a valid signature")
    }

    #[inline(never)]
    fn try_raw_sign_mu(&self, mu: &B64, rnd: &B32) -> Result<Signature<P>, Error> {
        let mut rhopp = [0u8; 64];
        keccak::shake256_3(self.k.as_slice(), rnd.as_slice(), mu.as_slice(), &mut rhopp);

        // Compact L1D-friendly scratch layout (~28 KB max for ML-DSA-87):
        // - `y_hat` is reused as `z` after step 3.
        // - `w_poly` is decomposed immediately per row into `(w1[i], w0[i])`.
        // - `w0` is overwritten in place with `r0 = w0 - cs2` in step 6.
        let mut y = P::zero_vec_l();
        let mut y_hat_or_z = P::zero_vec_l();
        let mut w_poly = Poly::ZERO;
        let mut w1 = P::zero_vec_k();
        let mut w0_or_r0 = P::zero_vec_k();
        let mut w1_buf = P::zero_w1_packed();
        let mut ct0 = Poly::ZERO;
        let mut c = Poly::ZERO;
        let mut tmp = Poly::ZERO;
        let mut h_in = Poly::ZERO;

        let mut sig_bytes = EncodedSignature::<P>::default();
        let c_tilde_len = P::LAMBDA;
        let z_total_len = P::L * P::Z_POLY_BYTES;
        let hint_off = c_tilde_len + z_total_len;

        let mut c_tilde = [0u8; 64];
        let a_rows = self.a_hat.as_ref();

        let gamma1_minus_beta = P::GAMMA1 - P::BETA;
        let gamma2_minus_beta = P::GAMMA2 - P::BETA;
        let gamma2 = P::GAMMA2;

        let max_kappa = u16::MAX - (P::L as u16 - 1);
        let mut kappa = 0u16;

        let result = loop {
            // 1. Expand masking vector y (single batched 8-way SHAKE256 + unpack).
            expand_mask_into::<P>(&rhopp, kappa, y.as_mut());

            // 2. Compute y_hat = NTT(y).
            for j in 0..P::L {
                y_hat_or_z.as_mut()[j] = y.as_ref()[j];
                simd::ntt(&mut y_hat_or_z.as_mut()[j]);
            }

            // 3. Compute w = inv_ntt_tomont(A_hat * y_hat), caddq, fused decompose -> (w1, w0), and pack w1.
            for i in 0..P::K {
                let row = &a_rows[i * P::L..(i + 1) * P::L];
                simd::pointwise_mul_acc(row, y_hat_or_z.as_ref(), &mut w_poly);
                simd::inv_ntt_tomont(&mut w_poly);
                simd::caddq_poly(&mut w_poly);
                if P::GAMMA2 == crate::poly::GAMMA2_32 {
                    simd::decompose_32(&w_poly, &mut w1.as_mut()[i], &mut w0_or_r0.as_mut()[i]);
                    simd::pack_w1_4(
                        &w1.as_ref()[i],
                        &mut w1_buf.as_mut()[i * 128..(i + 1) * 128],
                    );
                } else {
                    simd::decompose_88(&w_poly, &mut w1.as_mut()[i], &mut w0_or_r0.as_mut()[i]);
                    simd::pack_w1_6(
                        &w1.as_ref()[i],
                        &mut w1_buf.as_mut()[i * 192..(i + 1) * 192],
                    );
                }
            }

            // 4. Compute challenge hash c_tilde = H(mu || w1_packed) and sample c_hat = NTT(SampleInBall(c_tilde)).
            keccak::shake256_2(mu.as_slice(), w1_buf.as_ref(), &mut c_tilde[..c_tilde_len]);
            sample_in_ball(&c_tilde[..c_tilde_len], P::TAU, &mut c);
            simd::ntt(&mut c);

            // 5. Compute z = y + c*s1 directly into y_hat_or_z and EARLY-REJECT if ||z||_inf >= gamma1 - beta.
            let mut z_reject = false;
            for j in 0..P::L {
                simd::pointwise_mul(&c, &self.s1_hat.as_ref()[j], &mut tmp);
                simd::inv_ntt_tomont(&mut tmp);
                let zj = &mut y_hat_or_z.as_mut()[j];
                simd::poly_add(&y.as_ref()[j], &tmp, zj);
                simd::reduce32_poly(zj);
                z_reject |= simd::chknorm(zj, gamma1_minus_beta);
            }
            if !z_reject {
                // 6. Compute r0 = w0 - c*s2 in place inside w0_or_r0 and reject if ||r0||_inf >= gamma2 - beta.
                let mut r0_reject = false;
                for i in 0..P::K {
                    simd::pointwise_mul(&c, &self.s2_hat.as_ref()[i], &mut tmp);
                    simd::inv_ntt_tomont(&mut tmp);
                    simd::poly_sub(&w0_or_r0.as_ref()[i], &tmp, &mut w_poly);
                    simd::reduce32_poly(&mut w_poly);
                    r0_reject |= simd::chknorm(&w_poly, gamma2_minus_beta);
                    w0_or_r0.as_mut()[i] = w_poly;
                }
                if !r0_reject {
                    // 7. Compute ct0, check ||ct0||_inf < gamma2, and construct packed hint directly.
                    let hint_slice = &mut sig_bytes.as_mut_slice()[hint_off..];
                    hint_slice.fill(0);
                    let mut written = 0usize;
                    let mut ok = true;

                    for i in 0..P::K {
                        simd::pointwise_mul(&c, &self.t0_hat.as_ref()[i], &mut ct0);
                        simd::inv_ntt_tomont(&mut ct0);
                        simd::reduce32_poly(&mut ct0);
                        if simd::chknorm(&ct0, gamma2) {
                            ok = false;
                            break;
                        }
                        simd::poly_add(&w0_or_r0.as_ref()[i], &ct0, &mut h_in);
                        let added = if P::GAMMA2 == crate::poly::GAMMA2_32 {
                            simd::make_hint_32(
                                &h_in,
                                &w1.as_ref()[i],
                                &mut hint_slice[..P::OMEGA],
                                written,
                            )
                        } else {
                            simd::make_hint_88(
                                &h_in,
                                &w1.as_ref()[i],
                                &mut hint_slice[..P::OMEGA],
                                written,
                            )
                        };
                        written += added;
                        if written > P::OMEGA {
                            ok = false;
                            break;
                        }
                        hint_slice[P::OMEGA + i] = written as u8;
                    }

                    if ok {
                        let out = sig_bytes.as_mut_slice();
                        out[..c_tilde_len].copy_from_slice(&c_tilde[..c_tilde_len]);
                        if P::Z_POLY_BYTES == 576 {
                            for j in 0..P::L {
                                let off = c_tilde_len + j * 576;
                                simd::pack_z18(&y_hat_or_z.as_ref()[j], &mut out[off..off + 576]);
                            }
                        } else {
                            for j in 0..P::L {
                                let off = c_tilde_len + j * 640;
                                simd::pack_z20(&y_hat_or_z.as_ref()[j], &mut out[off..off + 640]);
                            }
                        }
                        break Ok(Signature::from_valid_bytes(sig_bytes));
                    }
                }
            }

            match kappa.checked_add(P::L as u16) {
                Some(next) if next <= max_kappa => kappa = next,
                _ => break Err(Error::new()),
            }
        };

        #[cfg(feature = "zeroize")]
        {
            rhopp.zeroize();
            c_tilde.zeroize();
            w1_buf.as_mut().zeroize();
            for p in y.as_mut() {
                p.zeroize();
            }
            for p in y_hat_or_z.as_mut() {
                p.zeroize();
            }
            w_poly.zeroize();
            for p in w1.as_mut() {
                p.zeroize();
            }
            for p in w0_or_r0.as_mut() {
                p.zeroize();
            }
            ct0.zeroize();
            c.zeroize();
            tmp.zeroize();
            h_in.zeroize();
        }

        result
    }

    /// Randomized `ML-DSA.Sign` (FIPS 204 Algorithm 2).
    ///
    /// # Errors
    /// Returns [`Error`] if `ctx.len() > 255`, the RNG fails, or rejection sampling exhausts nonces.
    #[cfg(feature = "rand_core")]
    pub fn sign_randomized<R: TryCryptoRng + ?Sized>(
        &self,
        M: &[u8],
        ctx: &[u8],
        rng: &mut R,
    ) -> Result<Signature<P>, Error> {
        self.raw_sign_randomized(&[M], ctx, rng)
    }

    #[cfg(feature = "rand_core")]
    fn raw_sign_randomized<R: TryCryptoRng + ?Sized>(
        &self,
        Mp: &[&[u8]],
        ctx: &[u8],
        rng: &mut R,
    ) -> Result<Signature<P>, Error> {
        if ctx.len() > 255 {
            return Err(Error::new());
        }
        let mut rnd = B32::default();
        rng.try_fill_bytes(&mut rnd).map_err(|_| Error::new())?;
        let mu = MuBuilder::new(self.tr.as_slice(), ctx).message(Mp);
        self.try_raw_sign_mu(&mu, &rnd)
    }

    /// Randomized `ML-DSA.Sign` with a precomputed `mu`.
    ///
    /// # Errors
    /// Returns [`Error`] if the RNG fails or rejection sampling exhausts nonces.
    #[cfg(feature = "rand_core")]
    pub fn sign_mu_randomized<R: TryCryptoRng + ?Sized>(
        &self,
        mu: &B64,
        rng: &mut R,
    ) -> Result<Signature<P>, Error> {
        let mut rnd = B32::default();
        rng.try_fill_bytes(&mut rnd).map_err(|_| Error::new())?;
        self.try_raw_sign_mu(mu, &rnd)
    }

    /// Deterministic `ML-DSA.Sign` (FIPS 204 Algorithm 2, optional deterministic variant).
    ///
    /// # Errors
    /// Returns [`Error`] if `ctx.len() > 255` or rejection sampling exhausts nonces.
    pub fn sign_deterministic(&self, M: &[u8], ctx: &[u8]) -> Result<Signature<P>, Error> {
        self.raw_sign_deterministic(&[M], ctx)
    }

    /// Deterministic `ML-DSA.Sign` with a precomputed `mu`.
    ///
    /// # Panics
    /// Panics if rejection sampling exhausts nonces.
    #[must_use]
    pub fn sign_mu_deterministic(&self, mu: &B64) -> Signature<P> {
        self.raw_sign_mu(mu, &B32::default())
    }

    fn raw_sign_deterministic(&self, Mp: &[&[u8]], ctx: &[u8]) -> Result<Signature<P>, Error> {
        if ctx.len() > 255 {
            return Err(Error::new());
        }
        let mu = MuBuilder::new(self.tr.as_slice(), ctx).message(Mp);
        self.try_raw_sign_mu(&mu, &B32::default())
    }

    /// Derive the associated [`VerifyingKey`] from this expanded signing key.
    #[must_use]
    pub fn verifying_key(&self) -> VerifyingKey<P> {
        let mut t1_packed = P::zero_t1_packed();
        let mut w_row = Poly::ZERO;
        let mut sum_row = Poly::ZERO;
        let mut t1_row = Poly::ZERO;
        let mut t0_row = Poly::ZERO;
        let a_rows = self.a_hat.as_ref();
        for i in 0..P::K {
            let row = &a_rows[i * P::L..(i + 1) * P::L];
            simd::pointwise_mul_acc(row, self.s1_hat.as_ref(), &mut w_row);
            simd::inv_ntt_tomont(&mut w_row);
            let mut s2_row = self.s2_hat.as_ref()[i];
            simd::inv_ntt_std(&mut s2_row);
            simd::poly_add(&w_row, &s2_row, &mut sum_row);
            simd::caddq_poly(&mut sum_row);
            simd::power2round(&sum_row, &mut t1_row, &mut t0_row);
            packing::pack_t1(&t1_row, &mut t1_packed.as_mut()[i * 320..(i + 1) * 320]);
            #[cfg(feature = "zeroize")]
            s2_row.zeroize();
        }
        #[cfg(feature = "zeroize")]
        {
            w_row.zeroize();
            sum_row.zeroize();
            t1_row.zeroize();
            t0_row.zeroize();
        }
        let mut tr = [0u8; 64];
        keccak::shake256_2(self.rho.as_slice(), t1_packed.as_ref(), &mut tr);
        VerifyingKey::from_parts(self.rho, &t1_packed, B64::from(tr), &self.a_hat)
    }

    /// DEPRECATED: decode an expanded signing key from FIPS 204 Algorithm 25 bytes.
    #[deprecated(since = "0.1.0", note = "use `ExpandedSigningKey::from_seed` instead")]
    #[inline(never)]
    #[must_use]
    pub fn from_expanded(enc: &ExpandedSigningKeyBytes<P>) -> Self {
        let mut esk = Self::zeroed();
        let bytes = enc.as_slice();
        let mut rho = [0u8; 32];
        rho.copy_from_slice(&bytes[..32]);
        esk.rho = B32::from(rho);
        esk.k = B32::try_from(&bytes[32..64]).unwrap();
        esk.tr = B64::try_from(&bytes[64..128]).unwrap();

        let s1_off = 128;
        let s2_off = s1_off + P::L * P::ETA_POLY_BYTES;
        let t0_off = s2_off + P::K * P::ETA_POLY_BYTES;

        for j in 0..P::L {
            let p = &mut esk.s1_hat.as_mut()[j];
            let sl = &bytes[s1_off + j * P::ETA_POLY_BYTES..s1_off + (j + 1) * P::ETA_POLY_BYTES];
            if P::ETA == 2 {
                packing::unpack_eta2(sl, p);
            } else {
                packing::unpack_eta4(sl, p);
            }
            simd::ntt(p);
        }
        for i in 0..P::K {
            let p = &mut esk.s2_hat.as_mut()[i];
            let sl = &bytes[s2_off + i * P::ETA_POLY_BYTES..s2_off + (i + 1) * P::ETA_POLY_BYTES];
            if P::ETA == 2 {
                packing::unpack_eta2(sl, p);
            } else {
                packing::unpack_eta4(sl, p);
            }
            simd::ntt(p);
        }
        for i in 0..P::K {
            let p = &mut esk.t0_hat.as_mut()[i];
            let sl = &bytes[t0_off + i * 416..t0_off + (i + 1) * 416];
            packing::unpack_t0(sl, p);
            simd::ntt(p);
        }

        expand_a_into::<P>(&rho, esk.a_hat.as_mut());
        esk
    }

    /// DEPRECATED: encode an expanded signing key to FIPS 204 Algorithm 24 bytes.
    #[deprecated(since = "0.1.0", note = "use `SigningKey::to_seed` instead")]
    #[must_use]
    pub fn to_expanded(&self) -> ExpandedSigningKeyBytes<P> {
        let mut out = ExpandedSigningKeyBytes::<P>::default();
        let bytes = out.as_mut_slice();
        bytes[..32].copy_from_slice(self.rho.as_slice());
        bytes[32..64].copy_from_slice(self.k.as_slice());
        bytes[64..128].copy_from_slice(self.tr.as_slice());

        let s1_off = 128;
        let s2_off = s1_off + P::L * P::ETA_POLY_BYTES;
        let t0_off = s2_off + P::K * P::ETA_POLY_BYTES;

        for j in 0..P::L {
            let mut p = self.s1_hat.as_ref()[j];
            simd::inv_ntt_std(&mut p);
            let dst = &mut bytes[s1_off + j * P::ETA_POLY_BYTES..s1_off + (j + 1) * P::ETA_POLY_BYTES];
            if P::ETA == 2 {
                packing::pack_eta2(&p, dst);
            } else {
                packing::pack_eta4(&p, dst);
            }
            #[cfg(feature = "zeroize")]
            p.zeroize();
        }
        for i in 0..P::K {
            let mut p = self.s2_hat.as_ref()[i];
            simd::inv_ntt_std(&mut p);
            let dst = &mut bytes[s2_off + i * P::ETA_POLY_BYTES..s2_off + (i + 1) * P::ETA_POLY_BYTES];
            if P::ETA == 2 {
                packing::pack_eta2(&p, dst);
            } else {
                packing::pack_eta4(&p, dst);
            }
            #[cfg(feature = "zeroize")]
            p.zeroize();
        }
        for i in 0..P::K {
            let mut p = self.t0_hat.as_ref()[i];
            simd::inv_ntt_std(&mut p);
            packing::pack_t0(&p, &mut bytes[t0_off + i * 416..t0_off + (i + 1) * 416]);
            #[cfg(feature = "zeroize")]
            p.zeroize();
        }
        out
    }
}

impl<P: MlDsaParams> Signer<Signature<P>> for ExpandedSigningKey<P> {
    fn try_sign(&self, msg: &[u8]) -> Result<Signature<P>, Error> {
        self.try_multipart_sign(&[msg])
    }
}

impl<P: MlDsaParams> MultipartSigner<Signature<P>> for ExpandedSigningKey<P> {
    fn try_multipart_sign(&self, msg: &[&[u8]]) -> Result<Signature<P>, Error> {
        self.raw_sign_deterministic(msg, &[])
    }
}

impl<P: MlDsaParams> DigestSigner<Shake256, Signature<P>> for ExpandedSigningKey<P> {
    fn try_sign_digest<F: Fn(&mut Shake256) -> Result<(), Error>>(
        &self,
        f: F,
    ) -> Result<Signature<P>, Error> {
        use shake::digest::Update;
        let mut s = shake::Shake256::default();
        s.update(self.tr.as_slice());
        s.update(&[0, 0]);
        f(&mut s)?;
        let mu = crate::finalize_shake_to_b64(s);
        self.try_raw_sign_mu(&mu, &B32::default())
    }
}

impl<P: MlDsaParams> signature::Keypair for ExpandedSigningKey<P> {
    type VerifyingKey = VerifyingKey<P>;

    fn verifying_key(&self) -> Self::VerifyingKey {
        ExpandedSigningKey::verifying_key(self)
    }
}

#[cfg(feature = "rand_core")]
impl<P: MlDsaParams> RandomizedSigner<Signature<P>> for ExpandedSigningKey<P> {
    fn try_sign_with_rng<R: TryCryptoRng + ?Sized>(
        &self,
        rng: &mut R,
        msg: &[u8],
    ) -> Result<Signature<P>, Error> {
        self.try_multipart_sign_with_rng(rng, &[msg])
    }
}

#[cfg(feature = "rand_core")]
impl<P: MlDsaParams> RandomizedMultipartSigner<Signature<P>> for ExpandedSigningKey<P> {
    fn try_multipart_sign_with_rng<R: TryCryptoRng + ?Sized>(
        &self,
        rng: &mut R,
        msg: &[&[u8]],
    ) -> Result<Signature<P>, Error> {
        self.raw_sign_randomized(msg, &[], rng)
    }
}

#[cfg(feature = "rand_core")]
impl<P: MlDsaParams> RandomizedDigestSigner<Shake256, Signature<P>> for ExpandedSigningKey<P> {
    fn try_sign_digest_with_rng<
        R: TryCryptoRng + ?Sized,
        F: Fn(&mut Shake256) -> Result<(), Error>,
    >(
        &self,
        rng: &mut R,
        f: F,
    ) -> Result<Signature<P>, Error> {
        use shake::digest::Update;
        let mut s = shake::Shake256::default();
        s.update(self.tr.as_slice());
        s.update(&[0, 0]);
        f(&mut s)?;
        let mu = crate::finalize_shake_to_b64(s);
        self.sign_mu_randomized(&mu, rng)
    }
}

impl<P: MlDsaParams> PartialEq for ExpandedSigningKey<P> {
    fn eq(&self, other: &Self) -> bool {
        self.ct_eq(other).into()
    }
}

impl<P: MlDsaParams> CtEq for ExpandedSigningKey<P> {
    fn ct_eq(&self, other: &Self) -> Choice {
        let mut eq = self
            .rho
            .ct_eq(&other.rho)
            .and(self.k.ct_eq(&other.k))
            .and(self.tr.ct_eq(&other.tr));
        for (a, b) in self.s1_hat.as_ref().iter().zip(other.s1_hat.as_ref()) {
            eq = eq.and(a.ct_eq(b));
        }
        for (a, b) in self.s2_hat.as_ref().iter().zip(other.s2_hat.as_ref()) {
            eq = eq.and(a.ct_eq(b));
        }
        for (a, b) in self.t0_hat.as_ref().iter().zip(other.t0_hat.as_ref()) {
            eq = eq.and(a.ct_eq(b));
        }
        eq
    }
}

impl<P: MlDsaParams> fmt::Debug for ExpandedSigningKey<P> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ExpandedSigningKey").finish_non_exhaustive()
    }
}

impl<P: MlDsaParams> Drop for ExpandedSigningKey<P> {
    fn drop(&mut self) {
        #[cfg(feature = "zeroize")]
        {
            self.rho.zeroize();
            self.k.zeroize();
            self.tr.zeroize();
            for p in self.s1_hat.as_mut() {
                p.zeroize();
            }
            for p in self.s2_hat.as_mut() {
                p.zeroize();
            }
            for p in self.t0_hat.as_mut() {
                p.zeroize();
            }
        }
    }
}

#[cfg(feature = "zeroize")]
impl<P: MlDsaParams> ZeroizeOnDrop for ExpandedSigningKey<P> {}
