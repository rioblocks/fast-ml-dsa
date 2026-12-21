//! Stack-usage regression tests verifying zero-allocation operations fit comfortably
//! in a 512 KB worker thread stack in both `opt-level = 0` debug and `--release` builds.

use fast_ml_dsa::{MlDsa44, MlDsa65, MlDsa87, Signature, SigningKey, VerifyingKey};

macro_rules! small_stack {
    ($name:ident, $params:ty) => {
        #[test]
        fn $name() {
            // Worker 1 (512 KB): KeyGen + Sign + export compact wire bytes.
            let (vk_bytes, sig_bytes) = std::thread::Builder::new()
                .stack_size(512 * 1024)
                .spawn(|| {
                    let key = SigningKey::<$params>::from_seed(&[7; 32].into());
                    let vk_bytes = key.verifying_key_encoded();
                    let sig = key
                        .expanded_key()
                        .sign_deterministic(b"message", b"context")
                        .expect("sign");
                    let sig_bytes = sig.encode();
                    (vk_bytes, sig_bytes)
                })
                .expect("create signing worker")
                .join()
                .expect("signing worker panicked");

            // Worker 2 (512 KB): Streaming cold verify + decoded warm verify.
            std::thread::Builder::new()
                .stack_size(512 * 1024)
                .spawn(move || {
                    assert!(VerifyingKey::<$params>::verify_encoded(
                        &vk_bytes,
                        b"message",
                        b"context",
                        &sig_bytes
                    ));
                    assert!(!VerifyingKey::<$params>::verify_encoded(
                        &vk_bytes,
                        b"changed",
                        b"context",
                        &sig_bytes
                    ));
                    let decoded = VerifyingKey::<$params>::decode(&vk_bytes);
                    let sig = Signature::<$params>::decode(&sig_bytes).expect("decode sig");
                    assert!(decoded.verify_with_context(b"message", b"context", &sig));
                    assert!(!decoded.verify_with_context(b"changed", b"context", &sig));
                })
                .expect("create verify worker")
                .join()
                .expect("verify worker panicked");
        }
    };
}

small_stack!(ml_dsa_44_small_stack, MlDsa44);
small_stack!(ml_dsa_65_small_stack, MlDsa65);
small_stack!(ml_dsa_87_small_stack, MlDsa87);
