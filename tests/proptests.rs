//! Property-based round-trip tests.

macro_rules! mldsa_proptests {
    ($name:ident, $alg:ident) => {
        mod $name {
            use fast_ml_dsa::{
                Signature, SigningKey, VerifyingKey,
                signature::{DigestSigner, DigestVerifier, Keypair, digest::Update},
                $alg,
            };
            use proptest::{collection, prelude::*};

            #[cfg(feature = "rand_core")]
            use fast_ml_dsa::signature::RandomizedDigestSigner;

            proptest! {
                #![proptest_config(ProptestConfig::with_cases(32))]

                #[test]
                fn round_trip_test(
                    seed in any::<[u8; 32]>(),
                    msg in collection::vec(0u8..=u8::MAX, 0..16384),
                    rnd in any::<[u8; 32]>()
                ) {
                    let kp = SigningKey::<$alg>::from_seed(&seed.into());
                    let sk = kp.expanded_key();
                    let vk = kp.verifying_key();

                    let sig = sk.sign_internal(&[&msg], &rnd.into());
                    let sig_enc = sig.encode();
                    let sig_dec = Signature::<$alg>::decode(&sig_enc).unwrap();
                    prop_assert_eq!(&sig_dec, &sig);
                    prop_assert!(vk.verify_internal(&msg, &sig_dec));
                }

                #[test]
                fn round_trip_digest_test(
                    seed in any::<[u8; 32]>(),
                    msg in collection::vec(0u8..=u8::MAX, 0..16384),
                ) {
                    let kp = SigningKey::<$alg>::from_seed(&seed.into());
                    let sk = kp.expanded_key();
                    let vk = kp.verifying_key();

                    let sig = sk.sign_digest(|digest| digest.update(&msg));
                    let sig_enc = sig.encode();
                    let sig_dec = Signature::<$alg>::decode(&sig_enc).unwrap();
                    prop_assert!(vk.verify_digest(|digest| Ok(digest.update(&msg)), &sig_dec).is_ok());
                    prop_assert!(VerifyingKey::<$alg>::verify_encoded(&vk.encode(), &msg, &[], &sig_enc));
                }

                #[cfg(feature = "rand_core")]
                #[test]
                fn round_trip_randomized_digest_test(
                    seed in any::<[u8; 32]>(),
                    msg in collection::vec(0u8..=u8::MAX, 0..16384),
                ) {
                    let kp = SigningKey::<$alg>::from_seed(&seed.into());
                    let sk = kp.expanded_key();
                    let vk = kp.verifying_key();

                    let mut rng = signature::rand_core::UnwrapErr(getrandom::SysRng);
                    let sig = sk.sign_digest_with_rng(&mut rng, |digest| digest.update(&msg));
                    let sig_enc = sig.encode();
                    let sig_dec = Signature::<$alg>::decode(&sig_enc).unwrap();
                    prop_assert!(vk.verify_digest(|digest| Ok(digest.update(&msg)), &sig_dec).is_ok());
                }
            }
        }
    };
}

mldsa_proptests!(mldsa44, MlDsa44);
mldsa_proptests!(mldsa65, MlDsa65);
mldsa_proptests!(mldsa87, MlDsa87);
