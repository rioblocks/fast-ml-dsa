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
use zeroize::{Zeroize, ZeroizeOnDrop, Zeroizing as Scratch};

#[cfg(not(feature = "zeroize"))]
#[repr(transparent)]
struct Scratch<T>(T);

#[cfg(not(feature = "zeroize"))]
impl<T> Scratch<T> {
    #[inline(always)]
    const fn new(value: T) -> Self {
        Self(value)
    }
}

#[cfg(not(feature = "zeroize"))]
impl<T> core::ops::Deref for Scratch<T> {
    type Target = T;
    #[inline(always)]
    fn deref(&self) -> &T {
        &self.0
    }
}

#[cfg(not(feature = "zeroize"))]
impl<T> core::ops::DerefMut for Scratch<T> {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut T {
        &mut self.0
    }
}

/// Panic-safe stack scratch container for `try_raw_sign_mu`.
struct SignScratch<P: MlDsaParams> {
    rhopp: [u8; 64],
    c_tilde: [u8; 64],
    w1_buf: P::W1Packed,
    y: P::VecL,
    y_hat_or_z: P::VecL,
    w_poly: Poly,
    w1: P::VecK,
    w0_or_r0: P::VecK,
    ct0: Poly,
    c: Poly,
    tmp: Poly,
    h_in: Poly,
}

impl<P: MlDsaParams> SignScratch<P> {
    #[inline]
    fn zeroed() -> Self {
        Self {
            rhopp: [0u8; 64],
            c_tilde: [0u8; 64],
            w1_buf: P::zero_w1_packed(),
            y: P::zero_vec_l(),
            y_hat_or_z: P::zero_vec_l(),
            w_poly: Poly::ZERO,
            w1: P::zero_vec_k(),
            w0_or_r0: P::zero_vec_k(),
            ct0: Poly::ZERO,
            c: Poly::ZERO,
            tmp: Poly::ZERO,
            h_in: Poly::ZERO,
        }
    }
}

#[cfg(feature = "zeroize")]
impl<P: MlDsaParams> Drop for SignScratch<P> {
    fn drop(&mut self) {
        self.rhopp.zeroize();
        self.c_tilde.zeroize();
        self.w1_buf.as_mut().zeroize();
        for p in self.y.as_mut() {
            p.zeroize();
        }
        for p in self.y_hat_or_z.as_mut() {
            p.zeroize();
        }
        self.w_poly.zeroize();
        for p in self.w1.as_mut() {
            p.zeroize();
        }
        for p in self.w0_or_r0.as_mut() {
            p.zeroize();
        }
        self.ct0.zeroize();
        self.c.zeroize();
        self.tmp.zeroize();
        self.h_in.zeroize();
    }
}

/// Panic-safe guard that wipes a caller-owned `Seed` buffer in place on drop.
#[cfg(all(feature = "zeroize", any(feature = "rand_core", feature = "pkcs8")))]
struct SeedWipeGuard<'a>(&'a mut Seed);

#[cfg(all(feature = "zeroize", any(feature = "rand_core", feature = "pkcs8")))]
impl Drop for SeedWipeGuard<'_> {
    fn drop(&mut self) {
        self.0.zeroize();
    }
}

/// ML-DSA signing key (private seed + expanded signing state + packed `t1`).
///
/// Stored completely flat inline with 64-byte alignment — zero heap allocations.
pub struct SigningKey<P: MlDsaParams> {
    seed: Seed,
    expanded_key: ExpandedSigningKey<P>,
    t1_packed: P::T1Packed,
}

impl<P: MlDsaParams> Clone for SigningKey<P> {
    // Never inlined, and written as a single struct literal whose expanded key
    // comes from another never-inlined call: the same shape as `from_seed`.
    // Building the copy in a named local and returning it relies on the
    // compiler eliding the final move. Rust 1.89 to 1.91 do not elide it, and
    // an unwiped copy of the whole key stays behind on the stack.
    #[inline(never)]
    fn clone(&self) -> Self {
        Self {
            seed: self.seed,
            expanded_key: self.expanded_key.clone(),
            t1_packed: self.t1_packed,
        }
    }
}

impl<P: MlDsaParams> SigningKey<P> {
    /// Deterministically generate a signing key pair from the specified [`Seed`] (FIPS 204 Algorithm 6).
    #[inline(never)]
    #[must_use]
    pub fn from_seed(xi: &Seed) -> Self {
        let mut t1_packed = P::zero_t1_packed();
        Self {
            seed: *xi,
            expanded_key: ExpandedSigningKey::from_seed_with_t1(xi, &mut t1_packed),
            t1_packed,
        }
    }

    #[cfg(any(feature = "rand_core", feature = "pkcs8"))]
    #[inline(never)]
    pub(crate) fn from_seed_and_wipe(xi: &mut Seed) -> Self {
        let mut t1_packed = P::zero_t1_packed();
        Self {
            seed: *xi,
            expanded_key: ExpandedSigningKey::from_seed_with_t1_and_wipe(xi, &mut t1_packed),
            t1_packed,
        }
    }

    /// Generate an encoded verifying key and expanded signing key bytes directly into
    /// caller-owned buffers.
    ///
    /// Avoids returning encoded secret key bytes by value (at `opt-level = "z"`, this
    /// eliminates the full-key return copy and `K`, though small residual fragments may
    /// still remain).
    #[inline(never)]
    pub fn generate_keypair_encoded_into(
        seed: &Seed,
        pk: &mut EncodedVerifyingKey<P>,
        sk_bytes: &mut ExpandedSigningKeyBytes<P>,
    ) {
        let mut esk = ExpandedSigningKey::<P>::zeroed();
        let mut t1_packed = P::zero_t1_packed();
        ExpandedSigningKey::init_from_seed_into(&mut esk, seed, &mut t1_packed);
        let bytes = pk.as_mut_slice();
        bytes[..32].copy_from_slice(esk.rho.as_slice());
        bytes[32..].copy_from_slice(t1_packed.as_ref());
        #[allow(deprecated)]
        esk.to_expanded_into(sk_bytes);
    }

    /// Generate an encoded verifying key and expanded signing key bytes directly from a seed.
    #[inline(never)]
    #[must_use]
    pub fn generate_keypair_encoded(
        seed: &Seed,
    ) -> (EncodedVerifyingKey<P>, ExpandedSigningKeyBytes<P>) {
        let mut pk = EncodedVerifyingKey::<P>::default();
        let mut sk_bytes = Scratch::new(ExpandedSigningKeyBytes::<P>::default());
        Self::generate_keypair_encoded_into(seed, &mut pk, &mut sk_bytes);
        #[cfg(feature = "zeroize")]
        {
            (pk, (*sk_bytes).clone())
        }
        #[cfg(not(feature = "zeroize"))]
        {
            (pk, sk_bytes.0)
        }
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

    #[inline(never)]
    fn sign_from_seed_inner(
        seed: &Seed,
        msg: &[u8],
        ctx: &[u8],
        rnd: &B32,
    ) -> Result<EncodedSignature<P>, Error> {
        let mut esk = ExpandedSigningKey::<P>::zeroed();
        let mut t1_packed = P::zero_t1_packed();
        ExpandedSigningKey::init_from_seed_into(&mut esk, seed, &mut t1_packed);
        let mu = MuBuilder::new(esk.tr.as_slice(), ctx).message(&[msg]);
        let sig = esk.try_raw_sign_mu(&mu, rnd)?;
        Ok(sig.encode())
    }

    /// One-shot sign directly from a 32-byte seed, returning the encoded signature bytes.
    ///
    /// # Errors
    /// Returns [`Error`] if `ctx.len() > 255` or rejection sampling is exhausted.
    #[inline(never)]
    pub fn sign_from_seed(
        seed: &Seed,
        msg: &[u8],
        ctx: &[u8],
        rnd: &B32,
    ) -> Result<EncodedSignature<P>, Error> {
        if ctx.len() > 255 {
            return Err(Error::new());
        }
        Self::sign_from_seed_inner(seed, msg, ctx, rnd)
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
        let mut seed = Seed::default();
        if let Err(e) = rng.try_fill_bytes(seed.as_mut_slice()) {
            #[cfg(feature = "zeroize")]
            seed.zeroize();
            return Err(e);
        }
        Ok(Self::from_seed_and_wipe(&mut seed))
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
pub struct ExpandedSigningKey<P: MlDsaParams> {
    pub(crate) rho: B32,
    pub(crate) k: B32,
    pub(crate) tr: B64,
    pub(crate) s1_hat: P::VecL,
    pub(crate) s2_hat: P::VecK,
    pub(crate) t0_hat: P::VecK,
    pub(crate) a_hat: P::MatKL,
}

impl<P: MlDsaParams> Clone for ExpandedSigningKey<P> {
    // Never inlined: see `SigningKey::clone`.
    #[inline(never)]
    fn clone(&self) -> Self {
        Self {
            rho: self.rho,
            k: self.k,
            tr: self.tr,
            s1_hat: self.s1_hat,
            s2_hat: self.s2_hat,
            t0_hat: self.t0_hat,
            a_hat: self.a_hat,
        }
    }
}

impl<P: MlDsaParams> ExpandedSigningKey<P> {
    #[inline(always)]
    pub(crate) fn zeroed() -> Self {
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

    #[inline(never)]
    pub(crate) fn init_from_seed_into(esk: &mut Self, xi: &Seed, t1_packed: &mut P::T1Packed) {
        let mut rho = [0u8; 32];
        {
            let mut seedbuf = Scratch::new([0u8; 128]);
            keccak::shake256_3(
                xi.as_slice(),
                &[P::K as u8],
                &[P::L as u8],
                seedbuf.as_mut_slice(),
            );
            rho.copy_from_slice(&seedbuf[..32]);
            esk.rho.as_mut_slice().copy_from_slice(&rho);
            esk.k.as_mut_slice().copy_from_slice(&seedbuf[96..128]);
            let rhop: &[u8; 64] = seedbuf[32..96].try_into().unwrap();
            expand_s_into::<P>(rhop, esk.s1_hat.as_mut(), esk.s2_hat.as_mut());
            // `seedbuf` drops and zeroizes in place here.
        }

        expand_a_into::<P>(&rho, esk.a_hat.as_mut());

        // Transform s1 -> s1_hat first; leave s2 untransformed until after adding to A*s1.
        for p in esk.s1_hat.as_mut() {
            simd::ntt(p);
        }

        {
            let (mut w_row, mut sum_row, mut t1_row) = (
                Scratch::new(Poly::ZERO),
                Scratch::new(Poly::ZERO),
                Scratch::new(Poly::ZERO),
            );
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

                let t0_row = &mut esk.t0_hat.as_mut()[i];
                simd::power2round(&sum_row, &mut t1_row, t0_row);
                packing::pack_t1(&t1_row, &mut t1_packed.as_mut()[i * 320..(i + 1) * 320]);
                simd::ntt(t0_row);
            }
            // `w_row`, `sum_row`, `t1_row` drop and zeroize in place here.
        }

        let mut tr = [0u8; 64];
        keccak::shake256_2(&rho, t1_packed.as_ref(), &mut tr);
        esk.tr.as_mut_slice().copy_from_slice(&tr);
    }

    #[inline(never)]
    pub(crate) fn init_from_seed_discard_t1(esk: &mut Self, xi: &Seed) {
        let mut t1_packed = P::zero_t1_packed();
        Self::init_from_seed_into(esk, xi, &mut t1_packed);
    }

    #[inline(never)]
    pub(crate) fn from_seed_with_t1(xi: &Seed, t1_packed: &mut P::T1Packed) -> Self {
        let mut esk = Self::zeroed();
        Self::init_from_seed_into(&mut esk, xi, t1_packed);
        #[cfg(feature = "zeroize")]
        {
            Self {
                rho: esk.rho,
                k: esk.k,
                tr: esk.tr,
                s1_hat: esk.s1_hat,
                s2_hat: esk.s2_hat,
                t0_hat: esk.t0_hat,
                a_hat: esk.a_hat,
            }
        }
        #[cfg(not(feature = "zeroize"))]
        {
            esk
        }
    }

    #[cfg(any(feature = "rand_core", feature = "pkcs8"))]
    #[inline(never)]
    pub(crate) fn from_seed_with_t1_and_wipe(xi: &mut Seed, t1_packed: &mut P::T1Packed) -> Self {
        #[cfg(feature = "zeroize")]
        {
            let _wipe = SeedWipeGuard(xi);
            let mut esk = Self::zeroed();
            Self::init_from_seed_into(&mut esk, _wipe.0, t1_packed);
            Self {
                rho: esk.rho,
                k: esk.k,
                tr: esk.tr,
                s1_hat: esk.s1_hat,
                s2_hat: esk.s2_hat,
                t0_hat: esk.t0_hat,
                a_hat: esk.a_hat,
            }
        }
        #[cfg(not(feature = "zeroize"))]
        {
            Self::from_seed_with_t1(xi, t1_packed)
        }
    }

    #[cfg(feature = "pkcs8")]
    #[inline(never)]
    pub(crate) fn from_seed_and_wipe(xi: &mut Seed) -> Self {
        #[cfg(feature = "zeroize")]
        {
            let _wipe = SeedWipeGuard(xi);
            let mut esk = Self::zeroed();
            Self::init_from_seed_discard_t1(&mut esk, _wipe.0);
            Self {
                rho: esk.rho,
                k: esk.k,
                tr: esk.tr,
                s1_hat: esk.s1_hat,
                s2_hat: esk.s2_hat,
                t0_hat: esk.t0_hat,
                a_hat: esk.a_hat,
            }
        }
        #[cfg(not(feature = "zeroize"))]
        {
            Self::from_seed(xi)
        }
    }

    /// Deterministically generate an expanded signing key from the specified seed.
    #[inline(never)]
    #[must_use]
    pub fn from_seed(seed: &Seed) -> Self {
        let mut esk = Self::zeroed();
        Self::init_from_seed_discard_t1(&mut esk, seed);
        #[cfg(feature = "zeroize")]
        {
            Self {
                rho: esk.rho,
                k: esk.k,
                tr: esk.tr,
                s1_hat: esk.s1_hat,
                s2_hat: esk.s2_hat,
                t0_hat: esk.t0_hat,
                a_hat: esk.a_hat,
            }
        }
        #[cfg(not(feature = "zeroize"))]
        {
            esk
        }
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
        // Compact L1D-friendly scratch layout (~28 KB max for ML-DSA-87), wiped on Drop
        // (including panic unwind) when feature `zeroize` is enabled:
        // - `y_hat` is reused as `z` after step 3.
        // - `w_poly` is decomposed immediately per row into `(w1[i], w0[i])`.
        // - `w0` is overwritten in place with `r0 = w0 - cs2` in step 6.
        let mut s = SignScratch::<P>::zeroed();
        keccak::shake256_3(
            self.k.as_slice(),
            rnd.as_slice(),
            mu.as_slice(),
            &mut s.rhopp,
        );

        let mut sig_bytes = EncodedSignature::<P>::default();
        let c_tilde_len = P::LAMBDA;
        let z_total_len = P::L * P::Z_POLY_BYTES;
        let hint_off = c_tilde_len + z_total_len;

        let a_rows = self.a_hat.as_ref();

        let gamma1_minus_beta = P::GAMMA1 - P::BETA;
        let gamma2_minus_beta = P::GAMMA2 - P::BETA;
        let gamma2 = P::GAMMA2;

        let max_kappa = u16::MAX - (P::L as u16 - 1);
        let mut kappa = 0u16;

        loop {
            // 1. Expand masking vector y (single batched 8-way SHAKE256 + unpack).
            expand_mask_into::<P>(&s.rhopp, kappa, s.y.as_mut());

            // 2. Compute y_hat = NTT(y).
            for j in 0..P::L {
                s.y_hat_or_z.as_mut()[j] = s.y.as_ref()[j];
                simd::ntt(&mut s.y_hat_or_z.as_mut()[j]);
            }

            // 3. Compute w = inv_ntt_tomont(A_hat * y_hat), caddq, fused decompose -> (w1, w0), and pack w1.
            for i in 0..P::K {
                let row = &a_rows[i * P::L..(i + 1) * P::L];
                simd::pointwise_mul_acc(row, s.y_hat_or_z.as_ref(), &mut s.w_poly);
                simd::inv_ntt_tomont(&mut s.w_poly);
                simd::caddq_poly(&mut s.w_poly);
                if P::GAMMA2 == crate::poly::GAMMA2_32 {
                    simd::decompose_32(
                        &s.w_poly,
                        &mut s.w1.as_mut()[i],
                        &mut s.w0_or_r0.as_mut()[i],
                    );
                    simd::pack_w1_4(
                        &s.w1.as_ref()[i],
                        &mut s.w1_buf.as_mut()[i * 128..(i + 1) * 128],
                    );
                } else {
                    simd::decompose_88(
                        &s.w_poly,
                        &mut s.w1.as_mut()[i],
                        &mut s.w0_or_r0.as_mut()[i],
                    );
                    simd::pack_w1_6(
                        &s.w1.as_ref()[i],
                        &mut s.w1_buf.as_mut()[i * 192..(i + 1) * 192],
                    );
                }
            }

            // 4. Compute challenge hash c_tilde = H(mu || w1_packed) and sample c_hat = NTT(SampleInBall(c_tilde)).
            keccak::shake256_2(
                mu.as_slice(),
                s.w1_buf.as_ref(),
                &mut s.c_tilde[..c_tilde_len],
            );
            sample_in_ball(&s.c_tilde[..c_tilde_len], P::TAU, &mut s.c);
            simd::ntt(&mut s.c);

            // 5. Compute z = y + c*s1 directly into y_hat_or_z and EARLY-REJECT if ||z||_inf >= gamma1 - beta.
            let mut z_reject = false;
            for j in 0..P::L {
                simd::pointwise_mul(&s.c, &self.s1_hat.as_ref()[j], &mut s.tmp);
                simd::inv_ntt_tomont(&mut s.tmp);
                let zj = &mut s.y_hat_or_z.as_mut()[j];
                simd::poly_add(&s.y.as_ref()[j], &s.tmp, zj);
                simd::reduce32_poly(zj);
                z_reject |= simd::chknorm(zj, gamma1_minus_beta);
            }
            if !z_reject {
                // 6. Compute r0 = w0 - c*s2 in place inside w0_or_r0 and reject if ||r0||_inf >= gamma2 - beta.
                let mut r0_reject = false;
                for i in 0..P::K {
                    simd::pointwise_mul(&s.c, &self.s2_hat.as_ref()[i], &mut s.tmp);
                    simd::inv_ntt_tomont(&mut s.tmp);
                    simd::poly_sub(&s.w0_or_r0.as_ref()[i], &s.tmp, &mut s.w_poly);
                    simd::reduce32_poly(&mut s.w_poly);
                    r0_reject |= simd::chknorm(&s.w_poly, gamma2_minus_beta);
                    s.w0_or_r0.as_mut()[i] = s.w_poly;
                }
                if !r0_reject {
                    // 7. Compute ct0, check ||ct0||_inf < gamma2, and construct packed hint directly.
                    let hint_slice = &mut sig_bytes.as_mut_slice()[hint_off..];
                    hint_slice.fill(0);
                    let mut written = 0usize;
                    let mut ok = true;

                    for i in 0..P::K {
                        simd::pointwise_mul(&s.c, &self.t0_hat.as_ref()[i], &mut s.ct0);
                        simd::inv_ntt_tomont(&mut s.ct0);
                        simd::reduce32_poly(&mut s.ct0);
                        if simd::chknorm(&s.ct0, gamma2) {
                            ok = false;
                            break;
                        }
                        simd::poly_add(&s.w0_or_r0.as_ref()[i], &s.ct0, &mut s.h_in);
                        let added = if P::GAMMA2 == crate::poly::GAMMA2_32 {
                            simd::make_hint_32(
                                &s.h_in,
                                &s.w1.as_ref()[i],
                                &mut hint_slice[..P::OMEGA],
                                written,
                            )
                        } else {
                            simd::make_hint_88(
                                &s.h_in,
                                &s.w1.as_ref()[i],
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
                        out[..c_tilde_len].copy_from_slice(&s.c_tilde[..c_tilde_len]);
                        if P::Z_POLY_BYTES == 576 {
                            for j in 0..P::L {
                                let off = c_tilde_len + j * 576;
                                simd::pack_z18(&s.y_hat_or_z.as_ref()[j], &mut out[off..off + 576]);
                            }
                        } else {
                            for j in 0..P::L {
                                let off = c_tilde_len + j * 640;
                                simd::pack_z20(&s.y_hat_or_z.as_ref()[j], &mut out[off..off + 640]);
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
        }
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
        let mut rnd = Scratch::new(B32::default());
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
        let mut rnd = Scratch::new(B32::default());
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
        {
            let (mut w_row, mut sum_row, mut t1_row, mut t0_row, mut s2_row) = (
                Scratch::new(Poly::ZERO),
                Scratch::new(Poly::ZERO),
                Scratch::new(Poly::ZERO),
                Scratch::new(Poly::ZERO),
                Scratch::new(Poly::ZERO),
            );
            let a_rows = self.a_hat.as_ref();
            for i in 0..P::K {
                let row = &a_rows[i * P::L..(i + 1) * P::L];
                simd::pointwise_mul_acc(row, self.s1_hat.as_ref(), &mut w_row);
                simd::inv_ntt_tomont(&mut w_row);
                *s2_row = self.s2_hat.as_ref()[i];
                simd::inv_ntt_std(&mut s2_row);
                simd::poly_add(&w_row, &s2_row, &mut sum_row);
                simd::caddq_poly(&mut sum_row);
                simd::power2round(&sum_row, &mut t1_row, &mut t0_row);
                packing::pack_t1(&t1_row, &mut t1_packed.as_mut()[i * 320..(i + 1) * 320]);
            }
            // Scratch polynomials drop and zeroize in place here.
        }
        let mut tr = [0u8; 64];
        keccak::shake256_2(self.rho.as_slice(), t1_packed.as_ref(), &mut tr);
        VerifyingKey::from_parts(self.rho, &t1_packed, B64::from(tr), &self.a_hat)
    }

    #[inline(never)]
    fn validate_expanded_inner(enc: &ExpandedSigningKeyBytes<P>) -> Result<(), Error> {
        let bytes = enc.as_slice();
        let s1_off = 128;
        let s2_off = s1_off + P::L * P::ETA_POLY_BYTES;

        let bad = {
            let mut p = Scratch::new(Poly::ZERO);
            let mut bad = 0u32;
            for j in 0..P::L {
                let sl =
                    &bytes[s1_off + j * P::ETA_POLY_BYTES..s1_off + (j + 1) * P::ETA_POLY_BYTES];
                if P::ETA == 2 {
                    bad |= packing::unpack_eta2_checked(sl, &mut p);
                } else {
                    bad |= packing::unpack_eta4_checked(sl, &mut p);
                }
            }
            for i in 0..P::K {
                let sl =
                    &bytes[s2_off + i * P::ETA_POLY_BYTES..s2_off + (i + 1) * P::ETA_POLY_BYTES];
                if P::ETA == 2 {
                    bad |= packing::unpack_eta2_checked(sl, &mut p);
                } else {
                    bad |= packing::unpack_eta4_checked(sl, &mut p);
                }
            }
            bad
            // `p` drops and zeroizes in place here.
        };
        if bad != 0 {
            return Err(Error::new());
        }
        Ok(())
    }

    #[inline(never)]
    fn init_from_valid_expanded_inner(esk: &mut Self, enc: &ExpandedSigningKeyBytes<P>) {
        let bytes = enc.as_slice();
        let mut rho = [0u8; 32];
        rho.copy_from_slice(&bytes[..32]);
        esk.rho.as_mut_slice().copy_from_slice(&rho);
        esk.k.as_mut_slice().copy_from_slice(&bytes[32..64]);
        esk.tr.as_mut_slice().copy_from_slice(&bytes[64..128]);

        let s1_off = 128;
        let s2_off = s1_off + P::L * P::ETA_POLY_BYTES;
        let t0_off = s2_off + P::K * P::ETA_POLY_BYTES;

        for j in 0..P::L {
            let p = &mut esk.s1_hat.as_mut()[j];
            let sl = &bytes[s1_off + j * P::ETA_POLY_BYTES..s1_off + (j + 1) * P::ETA_POLY_BYTES];
            if P::ETA == 2 {
                let _ = packing::unpack_eta2_checked(sl, p);
            } else {
                let _ = packing::unpack_eta4_checked(sl, p);
            }
            simd::ntt(p);
        }
        for i in 0..P::K {
            let p = &mut esk.s2_hat.as_mut()[i];
            let sl = &bytes[s2_off + i * P::ETA_POLY_BYTES..s2_off + (i + 1) * P::ETA_POLY_BYTES];
            if P::ETA == 2 {
                let _ = packing::unpack_eta2_checked(sl, p);
            } else {
                let _ = packing::unpack_eta4_checked(sl, p);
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
    }

    #[inline(never)]
    fn from_valid_expanded(enc: &ExpandedSigningKeyBytes<P>) -> Self {
        let mut esk = Self::zeroed();
        Self::init_from_valid_expanded_inner(&mut esk, enc);
        #[cfg(feature = "zeroize")]
        {
            Self {
                rho: esk.rho,
                k: esk.k,
                tr: esk.tr,
                s1_hat: esk.s1_hat,
                s2_hat: esk.s2_hat,
                t0_hat: esk.t0_hat,
                a_hat: esk.a_hat,
            }
        }
        #[cfg(not(feature = "zeroize"))]
        {
            esk
        }
    }

    /// Decode and validate an expanded signing key from FIPS 204 Algorithm 25 bytes.
    ///
    /// Checks all `s1` and `s2` coefficients lie in `[-η, η]` in constant time without
    /// early exit. Returns [`Error`] if any coefficient is out of range (any partially
    /// decoded key state is zeroized on drop when feature `zeroize` is enabled).
    ///
    /// **Note:** consistent with `ml-dsa` v0.1.3, this does not verify that `tr` or `t0`
    /// are consistent with `s1` and `s2`. Only pass trusted expanded key bytes (or check
    /// the derived `verifying_key()`). Prefer seed-based keys
    /// ([`ExpandedSigningKey::from_seed`]) for new code.
    #[inline(never)]
    pub fn try_from_expanded(enc: &ExpandedSigningKeyBytes<P>) -> Result<Self, Error> {
        Self::validate_expanded_inner(enc)?;
        Ok(Self::from_valid_expanded(enc))
    }

    /// DEPRECATED: decode an expanded signing key from FIPS 204 Algorithm 25 bytes.
    ///
    /// # Panics
    /// Panics if any `s1` or `s2` coefficient lies outside `[-η, η]` (matches `ml-dsa` 0.1.3).
    #[deprecated(since = "0.1.0", note = "use `ExpandedSigningKey::from_seed` instead")]
    #[inline(never)]
    #[must_use]
    pub fn from_expanded(enc: &ExpandedSigningKeyBytes<P>) -> Self {
        Self::validate_expanded_inner(enc)
            .expect("invalid expanded signing key: s1/s2 coefficient out of range");
        Self::from_valid_expanded(enc)
    }

    /// DEPRECATED: encode an expanded signing key to FIPS 204 Algorithm 24 bytes directly
    /// into a caller-owned buffer.
    ///
    /// Avoids returning encoded secret key bytes by value (at `opt-level = "z"`, this
    /// eliminates the full-key return copy and `K`, though small residual fragments may
    /// still remain).
    #[deprecated(since = "0.1.0", note = "use `SigningKey::to_seed` instead")]
    #[inline(never)]
    pub fn to_expanded_into(&self, out: &mut ExpandedSigningKeyBytes<P>) {
        let bytes = out.as_mut_slice();
        bytes[..32].copy_from_slice(self.rho.as_slice());
        bytes[32..64].copy_from_slice(self.k.as_slice());
        bytes[64..128].copy_from_slice(self.tr.as_slice());

        let s1_off = 128;
        let s2_off = s1_off + P::L * P::ETA_POLY_BYTES;
        let t0_off = s2_off + P::K * P::ETA_POLY_BYTES;

        let mut p = Scratch::new(Poly::ZERO);
        for j in 0..P::L {
            *p = self.s1_hat.as_ref()[j];
            simd::inv_ntt_std(&mut p);
            let dst = &mut bytes[s1_off + j * P::ETA_POLY_BYTES..s1_off + (j + 1) * P::ETA_POLY_BYTES];
            if P::ETA == 2 {
                packing::pack_eta2(&p, dst);
            } else {
                packing::pack_eta4(&p, dst);
            }
        }
        for i in 0..P::K {
            *p = self.s2_hat.as_ref()[i];
            simd::inv_ntt_std(&mut p);
            let dst = &mut bytes[s2_off + i * P::ETA_POLY_BYTES..s2_off + (i + 1) * P::ETA_POLY_BYTES];
            if P::ETA == 2 {
                packing::pack_eta2(&p, dst);
            } else {
                packing::pack_eta4(&p, dst);
            }
        }
        for i in 0..P::K {
            *p = self.t0_hat.as_ref()[i];
            simd::inv_ntt_std(&mut p);
            packing::pack_t0(&p, &mut bytes[t0_off + i * 416..t0_off + (i + 1) * 416]);
        }
    }

    /// DEPRECATED: encode an expanded signing key to FIPS 204 Algorithm 24 bytes.
    #[deprecated(since = "0.1.0", note = "use `SigningKey::to_seed` instead")]
    #[inline(never)]
    #[must_use]
    pub fn to_expanded(&self) -> ExpandedSigningKeyBytes<P> {
        let mut out = Scratch::new(ExpandedSigningKeyBytes::<P>::default());
        #[allow(deprecated)]
        self.to_expanded_into(&mut out);
        #[cfg(feature = "zeroize")]
        {
            (*out).clone()
        }
        #[cfg(not(feature = "zeroize"))]
        {
            out.0
        }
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

// Reads dropped storage through `ManuallyDrop::drop` (unsafe), so it needs a build that allows `unsafe`.
#[cfg(all(test, feature = "zeroize", feature = "simd"))]
mod wipe_tests {
    use super::*;
    use crate::{MlDsa44, MlDsa65, MlDsa87};
    use core::mem::ManuallyDrop;

    const FILL: i32 = 0x5A5A_5A5A;

    fn is_zero(polys: &[Poly]) -> bool {
        polys.iter().all(|p| p.0.iter().all(|&c| c == 0))
    }

    /// The patterns below name every field, so adding one without deciding whether it is
    /// wiped fails to compile.
    fn sign_scratch_is_wiped<P: MlDsaParams>() {
        let mut scratch = ManuallyDrop::new(SignScratch::<P>::zeroed());
        {
            let SignScratch {
                rhopp,
                c_tilde,
                w1_buf,
                y,
                y_hat_or_z,
                w_poly,
                w1,
                w0_or_r0,
                ct0,
                c,
                tmp,
                h_in,
            } = &mut *scratch;
            rhopp.fill(0x5A);
            c_tilde.fill(0x5A);
            w1_buf.as_mut().fill(0x5A);
            for v in [y.as_mut(), y_hat_or_z.as_mut(), w1.as_mut(), w0_or_r0.as_mut()] {
                v.fill(Poly([FILL; 256]));
            }
            for p in [w_poly, ct0, c, tmp, h_in] {
                *p = Poly([FILL; 256]);
            }
        }
        core::hint::black_box(&mut *scratch);
        // SAFETY: dropped exactly once. The fields are plain arrays with no drop glue, so
        // their storage stays initialized and readable afterwards.
        unsafe { ManuallyDrop::drop(&mut scratch) };
        let SignScratch {
            rhopp,
            c_tilde,
            w1_buf,
            y,
            y_hat_or_z,
            w_poly,
            w1,
            w0_or_r0,
            ct0,
            c,
            tmp,
            h_in,
        } = core::hint::black_box(&*scratch);
        assert!(rhopp.iter().all(|&b| b == 0), "rho'' not wiped");
        assert!(c_tilde.iter().all(|&b| b == 0), "c_tilde not wiped");
        assert!(w1_buf.as_ref().iter().all(|&b| b == 0), "w1_buf not wiped");
        assert!(is_zero(y.as_ref()), "y not wiped");
        assert!(is_zero(y_hat_or_z.as_ref()), "y_hat/z not wiped");
        assert!(is_zero(w1.as_ref()), "w1 not wiped");
        assert!(is_zero(w0_or_r0.as_ref()), "w0/r0 not wiped");
        assert!(
            is_zero(&[*w_poly, *ct0, *c, *tmp, *h_in]),
            "scratch poly not wiped"
        );
    }

    fn assert_expanded_key_zeroed<P: MlDsaParams>(key: &ExpandedSigningKey<P>) {
        // `a_hat` is expanded from the public `rho`, so it is not wiped.
        let ExpandedSigningKey {
            rho,
            k,
            tr,
            s1_hat,
            s2_hat,
            t0_hat,
            a_hat: _,
        } = core::hint::black_box(key);
        assert!(rho.iter().all(|&b| b == 0), "rho not wiped");
        assert!(k.iter().all(|&b| b == 0), "K not wiped");
        assert!(tr.iter().all(|&b| b == 0), "tr not wiped");
        assert!(is_zero(s1_hat.as_ref()), "s1_hat not wiped");
        assert!(is_zero(s2_hat.as_ref()), "s2_hat not wiped");
        assert!(is_zero(t0_hat.as_ref()), "t0_hat not wiped");
    }

    fn expanded_key_is_wiped<P: MlDsaParams>() {
        let mut key = ManuallyDrop::new(ExpandedSigningKey::<P>::from_seed(&Seed::from([7; 32])));
        assert!(!is_zero(key.s1_hat.as_ref()));
        assert!(!is_zero(key.s2_hat.as_ref()));
        assert!(!is_zero(key.t0_hat.as_ref()));
        // SAFETY: as above.
        unsafe { ManuallyDrop::drop(&mut key) };
        assert_expanded_key_zeroed(&key);
    }

    fn signing_key_is_wiped<P: MlDsaParams>() {
        let mut key = ManuallyDrop::new(SigningKey::<P>::from_seed(&Seed::from([9; 32])));
        assert!(key.seed.iter().any(|&b| b != 0));
        assert!(!is_zero(key.expanded_key.s1_hat.as_ref()));
        // SAFETY: as above; `SigningKey::drop` wipes `seed` and Rust drops `expanded_key` in place.
        unsafe { ManuallyDrop::drop(&mut key) };
        let SigningKey {
            seed,
            expanded_key,
            t1_packed: _,
        } = core::hint::black_box(&*key);
        assert!(seed.iter().all(|&b| b == 0), "seed not wiped");
        assert_expanded_key_zeroed(expanded_key);
    }

    #[test]
    fn sign_scratch_is_wiped_on_drop() {
        sign_scratch_is_wiped::<MlDsa44>();
        sign_scratch_is_wiped::<MlDsa65>();
        sign_scratch_is_wiped::<MlDsa87>();
    }

    #[test]
    fn expanded_key_is_wiped_on_drop() {
        expanded_key_is_wiped::<MlDsa44>();
        expanded_key_is_wiped::<MlDsa65>();
        expanded_key_is_wiped::<MlDsa87>();
    }

    #[test]
    fn signing_key_is_wiped_on_drop() {
        signing_key_is_wiped::<MlDsa44>();
        signing_key_is_wiped::<MlDsa65>();
        signing_key_is_wiped::<MlDsa87>();
    }
}
