//! Edge-case signature / context / hint validation tests.

use fast_ml_dsa::{
    EncodedSignature, Keypair, MlDsa44, MlDsa65, MlDsa87, MlDsaParams, Seed, Signature,
    SigningKey, VerifyingKey,
};
use hybrid_array::typenum::Unsigned;
use signature::digest::Update;

fn check_edges<P: MlDsaParams>() {
    let sk = SigningKey::<P>::from_seed(&Seed::from([0x11; 32]));
    let esk = sk.expanded_key();
    let vk = sk.verifying_key();
    let vk_bytes = vk.encode();
    let msg = b"FIPS 204 edge case validation";

    // Context length validation (255 ok, 256 rejected).
    let ctx_ok = [0xAAu8; 255];
    let ctx_long = [0xAAu8; 256];
    assert!(esk.sign_deterministic(msg, &ctx_long).is_err());
    let sig = esk.sign_deterministic(msg, &ctx_ok).unwrap();
    let sig_bytes = sig.encode();
    assert!(vk.verify_with_context(msg, &ctx_ok, &sig));
    assert!(!vk.verify_with_context(msg, &ctx_long, &sig));
    assert!(VerifyingKey::<P>::verify_encoded(&vk_bytes, msg, &ctx_ok, &sig_bytes));
    assert!(!VerifyingKey::<P>::verify_encoded(&vk_bytes, msg, &ctx_long, &sig_bytes));

    // compute_mu rejects oversized context before calling closure.
    assert!(
        vk.compute_mu(
            |_| panic!("must not call closure for oversized context"),
            &ctx_long,
        )
        .is_err()
    );
    let mu = vk
        .compute_mu(
            |h| {
                h.update(msg);
                Ok(())
            },
            &ctx_ok,
        )
        .unwrap();
    assert!(vk.verify_mu(&mu, &sig));
    assert!(VerifyingKey::<P>::verify_encoded_mu(&vk_bytes, &mu, &sig_bytes));
    assert_eq!(esk.sign_mu_deterministic(&mu).encode(), sig_bytes);

    // Hint malleability rejections (non-monotonic cuts, cut > omega, non-zero trailing byte).
    let sig_len = P::SignatureSize::USIZE;
    let k = P::K::USIZE;
    let omega = P::Omega::USIZE;
    let hint_off = sig_len - omega - k;

    // 1. Cut > omega
    let mut bad = sig_bytes.clone();
    bad[sig_len - 1] = (omega + 1) as u8;
    assert!(Signature::<P>::decode(&bad).is_none());
    assert!(!VerifyingKey::<P>::verify_encoded(&vk_bytes, msg, &ctx_ok, &bad));

    // 2. Non-monotonic cuts
    let mut bad = sig_bytes.clone();
    bad[hint_off + omega] = 5;
    bad[hint_off + omega + 1] = 3;
    assert!(Signature::<P>::decode(&bad).is_none());
    assert!(!VerifyingKey::<P>::verify_encoded(&vk_bytes, msg, &ctx_ok, &bad));

    // 3. Non-zero trailing index byte past last cut
    let mut bad = sig_bytes.clone();
    let last_cut = bad[sig_len - 1] as usize;
    if last_cut < omega {
        bad[hint_off + last_cut] = 1;
        assert!(Signature::<P>::decode(&bad).is_none());
        assert!(!VerifyingKey::<P>::verify_encoded(&vk_bytes, msg, &ctx_ok, &bad));
    }

    // 4. Duplicate index within a polynomial
    let mut bad = sig_bytes.clone();
    for i in 0..k {
        bad[hint_off + omega + i] = 2;
    }
    bad[hint_off] = 7;
    bad[hint_off + 1] = 7;
    for i in 2..omega {
        bad[hint_off + i] = 0;
    }
    assert!(Signature::<P>::decode(&bad).is_none());
    assert!(!VerifyingKey::<P>::verify_encoded(&vk_bytes, msg, &ctx_ok, &bad));

    // 5. Wrong length slice rejected by TryFrom
    let short = [0u8; 10];
    assert!(Signature::<P>::try_from(&short[..]).is_err());

    // 6. c_tilde getter matches encoded prefix
    assert_eq!(sig.c_tilde().as_slice(), &sig_bytes[..P::Lambda::USIZE]);

    // 7. All-zero signature decoding
    let zero_sig = EncodedSignature::<P>::default();
    let _ = Signature::<P>::decode(&zero_sig);
}

#[test]
fn edge_cases_44() {
    check_edges::<MlDsa44>();
}

#[test]
fn edge_cases_65() {
    check_edges::<MlDsa65>();
}

#[test]
fn edge_cases_87() {
    check_edges::<MlDsa87>();
}
