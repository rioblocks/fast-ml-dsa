//! FIPS 204 ML-DSA parameter sets and compile-time size traits.
//!
//! Provides drop-in compatible `MlDsaParams`, `EncodedVerifyingKey`, `EncodedSignature`,
//! and `ExpandedSigningKeyBytes` types matching `ml-dsa` v0.1.3 without depending on
//! `module-lattice`.

use core::fmt::Debug;
use hybrid_array::{
    Array, ArraySize,
    sizes::{
        U4, U5, U6, U7, U8, U32, U48, U55, U64, U75, U80, U1312, U1952, U2420, U2560, U2592, U3309,
        U4032, U4627, U4896,
    },
};

use crate::poly::Poly;

/// Sealed internal specification carrying plain `const` parameters for fast,
/// zero-abstraction code generation.
pub(crate) mod private {
    use super::*;

    pub trait Sealed {}

    #[doc(hidden)]
    pub trait ParamSpec: Sealed + Clone + Copy + Debug + Default + PartialEq + Eq + 'static {
        const K: usize;
        const L: usize;
        const ETA: usize;
        const GAMMA1: i32;
        const GAMMA2: i32;
        const BETA: i32;
        const OMEGA: usize;
        const LAMBDA: usize;

        const Z_POLY_BYTES: usize;
        const W1_POLY_BYTES: usize;
        const ETA_POLY_BYTES: usize;
        const T0_POLY_BYTES: usize;
        const T1_POLY_BYTES: usize;

        const PK_BYTES: usize;
        const SK_BYTES: usize;
        const SIG_BYTES: usize;
        const W1_VEC_BYTES: usize;

        /// Inline fixed-size vector of `K` polynomials (64-byte aligned).
        type VecK: AsRef<[Poly]> + AsMut<[Poly]> + Copy + Clone + Debug + PartialEq + Eq;
        /// Inline fixed-size vector of `L` polynomials (64-byte aligned).
        type VecL: AsRef<[Poly]> + AsMut<[Poly]> + Copy + Clone + Debug + PartialEq + Eq;
        /// Inline fixed-size `K x L` matrix of NTT polynomials stored row-major.
        type MatKL: AsRef<[Poly]> + AsMut<[Poly]> + Copy + Clone + Debug + PartialEq + Eq;
        /// Inline fixed-size packed `t1` buffer (`K * 320` bytes).
        type T1Packed: AsRef<[u8]> + AsMut<[u8]> + Copy + Clone + Debug + PartialEq + Eq;
        /// Inline fixed-size packed `w1` buffer (`K * W1_POLY_BYTES` bytes).
        type W1Packed: AsRef<[u8]> + AsMut<[u8]> + Copy + Clone + Debug + PartialEq + Eq;

        fn zero_vec_k() -> Self::VecK;
        fn zero_vec_l() -> Self::VecL;
        fn zero_mat_kl() -> Self::MatKL;
        fn zero_t1_packed() -> Self::T1Packed;
        fn zero_w1_packed() -> Self::W1Packed;
    }
}

pub(crate) use private::ParamSpec;

/// Public trait identifying an ML-DSA parameter set and its encoded byte sizes.
pub trait MlDsaParams: private::ParamSpec {
    /// Number of rows in matrix `A`.
    type K: ArraySize;
    /// Number of columns in matrix `A`.
    type L: ArraySize;
    /// Collision strength of `c_tilde` in bytes (`lambda / 4`).
    type Lambda: ArraySize;
    /// Max Hamming weight of the hint vector `h`.
    type Omega: ArraySize;
    /// Encoded verifying (public) key byte length.
    type VerifyingKeySize: ArraySize;
    /// Encoded expanded signing (secret) key byte length.
    type SigningKeySize: ArraySize;
    /// Encoded signature byte length.
    type SignatureSize: ArraySize;

    /// Number of nonzero coefficients in challenge polynomial `c`.
    const TAU: usize;
    /// `gamma1 - beta` norm bound for `z`.
    const GAMMA1_MINUS_BETA: u32;
    /// `gamma2 - beta` norm bound for `r0`.
    const GAMMA2_MINUS_BETA: u32;
}

/// An encoded verifying key byte array.
pub type EncodedVerifyingKey<P> = Array<u8, <P as MlDsaParams>::VerifyingKeySize>;

/// An encoded expanded signing key byte array.
pub type ExpandedSigningKeyBytes<P> = Array<u8, <P as MlDsaParams>::SigningKeySize>;

/// An encoded signature byte array.
pub type EncodedSignature<P> = Array<u8, <P as MlDsaParams>::SignatureSize>;

/// `MlDsa44` parameter set (FIPS 204, NIST security category 2).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MlDsa44;

/// `MlDsa65` parameter set (FIPS 204, NIST security category 3, recommended).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MlDsa65;

/// `MlDsa87` parameter set (FIPS 204, NIST security category 5).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MlDsa87;

macro_rules! impl_param_set {
    (
        $ty:ident,
        K = $K:expr, KType = $KType:ty,
        L = $L:expr, LType = $LType:ty,
        ETA = $ETA:expr,
        GAMMA1 = $GAMMA1:expr,
        GAMMA2 = $GAMMA2:expr,
        TAU = $TAU:expr,
        OMEGA = $OMEGA:expr, OmegaType = $OmegaType:ty,
        LAMBDA = $LAMBDA:expr, LambdaType = $LambdaType:ty,
        Z_POLY = $Z_POLY:expr,
        W1_POLY = $W1_POLY:expr,
        ETA_POLY = $ETA_POLY:expr,
        PK = $PK:expr, PkType = $PkType:ty,
        SK = $SK:expr, SkType = $SkType:ty,
        SIG = $SIG:expr, SigType = $SigType:ty
    ) => {
        impl private::Sealed for $ty {}

        impl MlDsaParams for $ty {
            type K = $KType;
            type L = $LType;
            type Lambda = $LambdaType;
            type Omega = $OmegaType;
            type VerifyingKeySize = $PkType;
            type SigningKeySize = $SkType;
            type SignatureSize = $SigType;

            const TAU: usize = $TAU;
            const GAMMA1_MINUS_BETA: u32 = ($GAMMA1 - ($TAU as i32 * $ETA as i32)) as u32;
            const GAMMA2_MINUS_BETA: u32 = ($GAMMA2 - ($TAU as i32 * $ETA as i32)) as u32;
        }

        impl private::ParamSpec for $ty {
            const K: usize = $K;
            const L: usize = $L;
            const ETA: usize = $ETA;
            const GAMMA1: i32 = $GAMMA1;
            const GAMMA2: i32 = $GAMMA2;
            const BETA: i32 = ($TAU as i32) * ($ETA as i32);
            const OMEGA: usize = $OMEGA;
            const LAMBDA: usize = $LAMBDA;

            const Z_POLY_BYTES: usize = $Z_POLY;
            const W1_POLY_BYTES: usize = $W1_POLY;
            const ETA_POLY_BYTES: usize = $ETA_POLY;
            const T0_POLY_BYTES: usize = 416;
            const T1_POLY_BYTES: usize = 320;

            const PK_BYTES: usize = $PK;
            const SK_BYTES: usize = $SK;
            const SIG_BYTES: usize = $SIG;
            const W1_VEC_BYTES: usize = $K * $W1_POLY;

            type VecK = [Poly; $K];
            type VecL = [Poly; $L];
            type MatKL = [Poly; $K * $L];
            type T1Packed = [u8; $K * 320];
            type W1Packed = [u8; $K * $W1_POLY];

            #[inline(always)]
            fn zero_vec_k() -> Self::VecK {
                [Poly::ZERO; $K]
            }

            #[inline(always)]
            fn zero_vec_l() -> Self::VecL {
                [Poly::ZERO; $L]
            }

            #[inline(always)]
            fn zero_mat_kl() -> Self::MatKL {
                [Poly::ZERO; $K * $L]
            }

            #[inline(always)]
            fn zero_t1_packed() -> Self::T1Packed {
                [0u8; $K * 320]
            }

            #[inline(always)]
            fn zero_w1_packed() -> Self::W1Packed {
                [0u8; $K * $W1_POLY]
            }
        }

        const _: () = {
            assert!($PK == 32 + $K * 320);
            assert!($SK == 32 + 32 + 64 + $L * $ETA_POLY + $K * $ETA_POLY + $K * 416);
            assert!($SIG == $LAMBDA + $L * $Z_POLY + $OMEGA + $K);
        };
    };
}

impl_param_set!(
    MlDsa44,
    K = 4, KType = U4,
    L = 4, LType = U4,
    ETA = 2,
    GAMMA1 = 1 << 17,
    GAMMA2 = 95_232, // (Q - 1) / 88
    TAU = 39,
    OMEGA = 80, OmegaType = U80,
    LAMBDA = 32, LambdaType = U32,
    Z_POLY = 576,
    W1_POLY = 192,
    ETA_POLY = 96,
    PK = 1312, PkType = U1312,
    SK = 2560, SkType = U2560,
    SIG = 2420, SigType = U2420
);

impl_param_set!(
    MlDsa65,
    K = 6, KType = U6,
    L = 5, LType = U5,
    ETA = 4,
    GAMMA1 = 1 << 19,
    GAMMA2 = 261_888, // (Q - 1) / 32
    TAU = 49,
    OMEGA = 55, OmegaType = U55,
    LAMBDA = 48, LambdaType = U48,
    Z_POLY = 640,
    W1_POLY = 128,
    ETA_POLY = 128,
    PK = 1952, PkType = U1952,
    SK = 4032, SkType = U4032,
    SIG = 3309, SigType = U3309
);

impl_param_set!(
    MlDsa87,
    K = 8, KType = U8,
    L = 7, LType = U7,
    ETA = 2,
    GAMMA1 = 1 << 19,
    GAMMA2 = 261_888, // (Q - 1) / 32
    TAU = 60,
    OMEGA = 75, OmegaType = U75,
    LAMBDA = 64, LambdaType = U64,
    Z_POLY = 640,
    W1_POLY = 128,
    ETA_POLY = 96,
    PK = 2592, PkType = U2592,
    SK = 4896, SkType = U4896,
    SIG = 4627, SigType = U4627
);
