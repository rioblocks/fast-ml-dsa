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
