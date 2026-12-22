//! Verification key lifetimes, caching, and derivation tests.

use fast_ml_dsa::{MlDsa44, MlDsa65, MlDsa87, MlDsaParams, Seed, SigningKey, VerifyingKey};
use signature::Keypair;

fn check<P: MlDsaParams>() {
    for fill in [0, 1, 0x7f, 0xff] {
        let seed = Seed::from([fill; 32]);
        let sk = SigningKey::<P>::from_seed(&seed);
        let vk = sk.verifying_key();
        let derived = sk.expanded_key().verifying_key();
        let decoded = VerifyingKey::decode(&vk.encode());
        assert_eq!(vk, derived);
        assert_eq!(vk, decoded);

        let cloned = sk.clone();
        drop(sk);
        assert_eq!(cloned.verifying_key(), vk);
        assert_eq!(cloned.to_seed(), seed);

        for (msg, ctx) in [(&[][..], &[][..]), (&[0x42; 1024][..], &[0x24; 255][..])] {
            let sig = cloned
                .expanded_key()
                .sign_deterministic(msg, ctx)
                .unwrap();
            assert!(vk.verify_with_context(msg, ctx, &sig));
            assert!(derived.verify_with_context(msg, ctx, &sig));
            assert!(decoded.verify_with_context(msg, ctx, &sig));
            assert!(!vk.verify_with_context(b"wrong message", ctx, &sig));
            assert!(!vk.verify_with_context(msg, b"wrong context", &sig));
        }
    }
}

#[test]
fn key_cache_44() {
    check::<MlDsa44>();
}

#[test]
fn key_cache_65() {
    check::<MlDsa65>();
}

#[test]
fn key_cache_87() {
    check::<MlDsa87>();
}

fn check_malformed_expanded_s1<P: fast_ml_dsa::MlDsaParams>(
    l_val: usize,
    eta_poly_bytes: usize,
    eta: usize,
) {
    let seed = Seed::from([0x5A; 32]);
    let sk = SigningKey::<P>::from_seed(&seed);
    #[allow(deprecated)]
    let valid_bytes = sk.expanded_key().to_expanded();
    assert!(
        fast_ml_dsa::ExpandedSigningKey::<P>::try_from_expanded(&valid_bytes).is_ok(),
        "valid expanded key must decode"
    );

    // Out-of-range encoded values:
    // - For eta=2 (3-bit), 5..=7 are invalid; the last byte `r2` stores `v7` in bits 5..=7,
    //   so `0b1010_0000` sets `v7 = 5` (exact boundary) and `0b1110_0000` sets `v7 = 7`.
    // - For eta=4 (4-bit nibble), 9..=15 are invalid (`0x09` and `0x0F`).
    let bad_bytes: &[u8] = if eta == 2 {
        &[0b1010_0000, 0b1110_0000]
    } else {
        &[0x09, 0x0F]
    };
    let s1_off = 128;

    for &bad_byte in bad_bytes {
        let mut bad_s1 = valid_bytes.clone();
        bad_s1.as_mut_slice()[s1_off + l_val * eta_poly_bytes - 1] = bad_byte;
        assert!(
            fast_ml_dsa::ExpandedSigningKey::<P>::try_from_expanded(&bad_s1).is_err(),
            "malformed s1 (byte {bad_byte:#x}) must return Err"
        );
        let panic_s1 = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            #[allow(deprecated)]
            let _ = fast_ml_dsa::ExpandedSigningKey::<P>::from_expanded(&bad_s1);
        }));
        assert!(
            panic_s1.is_err(),
            "from_expanded must panic on malformed s1 (byte {bad_byte:#x})"
        );
    }
}

fn check_malformed_expanded_s2<P: fast_ml_dsa::MlDsaParams>(
    k_val: usize,
    l_val: usize,
    eta_poly_bytes: usize,
    eta: usize,
) {
    let seed = Seed::from([0x5A; 32]);
    let sk = SigningKey::<P>::from_seed(&seed);
    #[allow(deprecated)]
    let valid_bytes = sk.expanded_key().to_expanded();
    assert!(
        fast_ml_dsa::ExpandedSigningKey::<P>::try_from_expanded(&valid_bytes).is_ok(),
        "valid expanded key must decode"
    );

    let bad_bytes: &[u8] = if eta == 2 {
        &[0b1010_0000, 0b1110_0000]
    } else {
        &[0x09, 0x0F]
    };
    let s2_off = 128 + l_val * eta_poly_bytes;

    for &bad_byte in bad_bytes {
        let mut bad_s2 = valid_bytes.clone();
        bad_s2.as_mut_slice()[s2_off + k_val * eta_poly_bytes - 1] = bad_byte;
        assert!(
            fast_ml_dsa::ExpandedSigningKey::<P>::try_from_expanded(&bad_s2).is_err(),
            "malformed s2 (byte {bad_byte:#x}) must return Err"
        );
        let panic_s2 = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            #[allow(deprecated)]
            let _ = fast_ml_dsa::ExpandedSigningKey::<P>::from_expanded(&bad_s2);
        }));
        assert!(
            panic_s2.is_err(),
            "from_expanded must panic on malformed s2 (byte {bad_byte:#x})"
        );
    }
}

#[test]
fn malformed_expanded_44_s1() {
    check_malformed_expanded_s1::<MlDsa44>(4, 96, 2);
}

#[test]
fn malformed_expanded_44_s2() {
    check_malformed_expanded_s2::<MlDsa44>(4, 4, 96, 2);
}

#[test]
fn malformed_expanded_65_s1() {
    check_malformed_expanded_s1::<MlDsa65>(5, 128, 4);
}

#[test]
fn malformed_expanded_65_s2() {
    check_malformed_expanded_s2::<MlDsa65>(6, 5, 128, 4);
}

#[test]
fn malformed_expanded_87_s1() {
    check_malformed_expanded_s1::<MlDsa87>(7, 96, 2);
}

#[test]
fn malformed_expanded_87_s2() {
    check_malformed_expanded_s2::<MlDsa87>(8, 7, 96, 2);
}

#[test]
fn context_over_255_rejected() {
    fn check_ctx<P: MlDsaParams>() {
        let seed = Seed::from([0x33; 32]);
        let sk = SigningKey::<P>::from_seed(&seed);
        let msg = b"context limit test";
        let ctx_256 = [0xAAu8; 256];
        let rnd = fast_ml_dsa::B32::default();
        assert!(sk.expanded_key().sign_deterministic(msg, &ctx_256).is_err());
        assert!(SigningKey::<P>::sign_from_seed(&seed, msg, &ctx_256, &rnd).is_err());
        #[cfg(feature = "rand_core")]
        {
            struct ZeroRng;
            impl signature::rand_core::TryRng for ZeroRng {
                type Error = core::convert::Infallible;
                fn try_next_u32(&mut self) -> Result<u32, Self::Error> {
                    Ok(0)
                }
                fn try_next_u64(&mut self) -> Result<u64, Self::Error> {
                    Ok(0)
                }
                fn try_fill_bytes(&mut self, dest: &mut [u8]) -> Result<(), Self::Error> {
                    dest.fill(0);
                    Ok(())
                }
            }
            impl signature::rand_core::TryCryptoRng for ZeroRng {}
            let mut rng = ZeroRng;
            assert!(
                sk.expanded_key()
                    .sign_randomized(msg, &ctx_256, &mut rng)
                    .is_err()
            );
        }
    }
    check_ctx::<MlDsa44>();
    check_ctx::<MlDsa65>();
    check_ctx::<MlDsa87>();
}
