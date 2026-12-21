//! Stack-usage regression tests verifying zero-allocation operations fit comfortably
//! inside a 512 KB worker thread stack in `--release` builds (and 1 MiB at `opt-level = 0`
//! debug, where unoptimized frames do not apply call-slot elision for flat-return wiping).

use fast_ml_dsa::{
    ExpandedSigningKey, MlDsa44, MlDsa65, MlDsa87, Signature, SigningKey, VerifyingKey,
};

#[cfg(not(debug_assertions))]
const WORKER_STACK_BYTES: usize = 512 * 1024;
#[cfg(debug_assertions)]
const WORKER_STACK_BYTES: usize = 1024 * 1024;

macro_rules! small_stack {
    ($name:ident, $params:ty) => {
        #[test]
        #[allow(deprecated)]
        fn $name() {
            // Prepare compact encoded inputs on the main thread.
            let (exp_bytes, pkcs8_der) = {
                let key = SigningKey::<$params>::from_seed(&[7; 32].into());
                let exp = key.expanded_key().to_expanded();
                #[cfg(all(feature = "pkcs8", feature = "alloc"))]
                let der = {
                    use pkcs8::EncodePrivateKey;
                    key.to_pkcs8_der().expect("encode pkcs8").as_bytes().to_vec()
                };
                #[cfg(not(all(feature = "pkcs8", feature = "alloc")))]
                let der: Vec<u8> = Vec::new();
                (exp, der)
            };

            // Worker 1: KeyGen + Sign + export compact wire bytes.
            let (vk_bytes, sig_bytes) = std::thread::Builder::new()
                .stack_size(WORKER_STACK_BYTES)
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

            // Worker 2: Streaming cold verify + decoded warm verify.
            std::thread::Builder::new()
                .stack_size(WORKER_STACK_BYTES)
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

            // Worker 3: ExpandedSigningKey::try_from_expanded.
            std::thread::Builder::new()
                .stack_size(WORKER_STACK_BYTES)
                .spawn(move || {
                    let esk = ExpandedSigningKey::<$params>::try_from_expanded(&exp_bytes)
                        .expect("try_from_expanded");
                    let _sig = esk
                        .sign_deterministic(b"message", b"context")
                        .expect("sign");
                })
                .expect("create try_from_expanded worker")
                .join()
                .expect("try_from_expanded worker panicked");

            // Workers 4 & 5: PKCS#8 SigningKey & ExpandedSigningKey decoding.
            #[cfg(all(feature = "pkcs8", feature = "alloc"))]
            {
                use pkcs8::DecodePrivateKey;
                let der_for_sk = pkcs8_der.clone();
                std::thread::Builder::new()
                    .stack_size(WORKER_STACK_BYTES)
                    .spawn(move || {
                        let sk = SigningKey::<$params>::from_pkcs8_der(&der_for_sk)
                            .expect("SigningKey::from_pkcs8_der");
                        let _vk = sk.verifying_key_encoded();
                    })
                    .expect("create pkcs8 sk worker")
                    .join()
                    .expect("pkcs8 sk worker panicked");

                std::thread::Builder::new()
                    .stack_size(WORKER_STACK_BYTES)
                    .spawn(move || {
                        let esk = ExpandedSigningKey::<$params>::from_pkcs8_der(&pkcs8_der)
                            .expect("ExpandedSigningKey::from_pkcs8_der");
                        let _sig = esk
                            .sign_deterministic(b"message", b"context")
                            .expect("sign");
                    })
                    .expect("create pkcs8 esk worker")
                    .join()
                    .expect("pkcs8 esk worker panicked");
            }
            #[cfg(not(all(feature = "pkcs8", feature = "alloc")))]
            let _ = pkcs8_der;
            // Worker 6: SigningKey::generate (system CSPRNG).
            #[cfg(feature = "getrandom")]
            std::thread::Builder::new()
                .stack_size(WORKER_STACK_BYTES)
                .spawn(|| {
                    use fast_ml_dsa::Generate;
                    let sk = SigningKey::<$params>::generate();
                    let _vk = sk.verifying_key_encoded();
                })
                .expect("create generate worker")
                .join()
                .expect("generate worker panicked");
        }
    };
}

small_stack!(ml_dsa_44_small_stack, MlDsa44);
small_stack!(ml_dsa_65_small_stack, MlDsa65);
small_stack!(ml_dsa_87_small_stack, MlDsa87);
