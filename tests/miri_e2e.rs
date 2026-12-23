//! Minimal end-to-end path (keygen, sign, verify, expanded-key round-trip, clone/drop) that is
//! small enough to run under Miri:
//!
//! ```text
//! RUSTFLAGS="-C target-feature=+avx2" cargo +nightly miri test --all-features --test miri_e2e
//! ```
use fast_ml_dsa::{B32, Keypair, MlDsa44, MlDsa65, MlDsa87, Seed, Signature, SigningKey, VerifyingKey};

macro_rules! e2e {
    ($name:ident, $p:ident) => {
        #[test]
        fn $name() {
            let seed = Seed::from([0x5au8; 32]);
            let sk = SigningKey::<$p>::from_seed(&seed);
            let vk = sk.verifying_key();
            let vkb = vk.encode();
            let sig = sk.expanded_key().sign_deterministic(b"miri", b"ctx").unwrap();
            let enc = sig.encode();
            assert!(VerifyingKey::<$p>::verify_encoded(&vkb, b"miri", b"ctx", &enc));
            let dec = Signature::<$p>::decode(&enc).unwrap();
            assert!(vk.verify_with_context(b"miri", b"ctx", &dec));
            let hedged = SigningKey::<$p>::sign_from_seed(&seed, b"miri", b"ctx", &B32::from([9u8; 32])).unwrap();
            assert!(vk.verify_encoded_sig(b"miri", b"ctx", &hedged));
            let mut bad = enc.clone();
            bad[40] ^= 1;
            assert!(!vk.verify_encoded_sig(b"miri", b"ctx", &bad));
            #[allow(deprecated)]
            let exp = sk.expanded_key().to_expanded();
            #[allow(deprecated)]
            let esk = fast_ml_dsa::ExpandedSigningKey::<$p>::from_expanded(&exp);
            assert!(esk == *sk.expanded_key());
            let sk2 = sk.clone();
            assert!(sk2 == sk);
            drop(sk2);
        }
    };
}
e2e!(e2e_44, MlDsa44);
e2e!(e2e_65, MlDsa65);
e2e!(e2e_87, MlDsa87);
