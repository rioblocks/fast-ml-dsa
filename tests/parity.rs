//! Exhaustive byte-for-byte parity tests across `fast-ml-dsa`, `ml-dsa` v0.1.3,
//! and `libcrux-ml-dsa` v0.0.13 for all three FIPS 204 parameter sets.

use fast_ml_dsa::{
    B32, ExpandedSigningKey, Keypair, MlDsa44, MlDsa65, MlDsa87, MlDsaParams, Seed, Signature,
    SigningKey, VerifyingKey,
};
use signature::{Signer, Verifier};

fn splitmix(seed: u64, out: &mut [u8]) {
    let mut x = seed;
    for chunk in out.chunks_mut(8) {
        x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = x;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        let b = z.to_le_bytes();
        let n = chunk.len();
        chunk.copy_from_slice(&b[..n]);
    }
}

macro_rules! parity_suite {
    ($name:ident, $fp:ident, $mp:ident, $lc:ident, $count:expr) => {
        #[test]
        #[allow(deprecated)]
        fn $name() {
            for i in 0..$count {
                let mut seed = [0u8; 32];
                let mut msg = [0u8; 137];
                let mut ctx = [0u8; 19];
                let mut rnd = [0u8; 32];
                splitmix(i as u64 + 1, &mut seed);
                splitmix(i as u64 + 1000, &mut msg);
                splitmix(i as u64 + 2000, &mut ctx);
                splitmix(i as u64 + 3000, &mut rnd);
                let msg_slice = &msg[..(i * 17) % msg.len()];
                let ctx_slice = &ctx[..(i * 5) % ctx.len()];

                // fast-ml-dsa
                let f_seed = Seed::from(seed);
                let f_sk = SigningKey::<$fp>::from_seed(&f_seed);
                let f_vk = f_sk.verifying_key();
                let f_vk_bytes = f_vk.encode();
                let f_sk_bytes = f_sk.expanded_key().to_expanded();
                let f_sig = f_sk
                    .expanded_key()
                    .sign_deterministic(msg_slice, ctx_slice)
                    .unwrap();
                let f_sig_bytes = f_sig.encode();

                // One-shot & streaming APIs
                let (f_vk2, f_sk2) = SigningKey::<$fp>::generate_keypair_encoded(&f_seed);
                assert_eq!(f_vk2, f_vk_bytes);
                assert_eq!(f_sk2, f_sk_bytes);
                assert_eq!(f_sk.verifying_key_encoded(), f_vk_bytes);
                assert_eq!(
                    SigningKey::<$fp>::sign_from_seed(&f_seed, msg_slice, ctx_slice, &B32::default()).unwrap(),
                    f_sig_bytes
                );
                assert!(VerifyingKey::<$fp>::verify_encoded(&f_vk_bytes, msg_slice, ctx_slice, &f_sig_bytes));
                assert!(f_vk.verify_encoded_sig(msg_slice, ctx_slice, &f_sig_bytes));

                // Decode round-trips
                let f_vk_dec = VerifyingKey::<$fp>::decode(&f_vk_bytes);
                assert_eq!(f_vk_dec.encode(), f_vk_bytes);
                let f_sig_dec = Signature::<$fp>::decode(&f_sig_bytes).unwrap();
                assert_eq!(f_sig_dec.encode(), f_sig_bytes);
                assert!(f_vk_dec.verify_with_context(msg_slice, ctx_slice, &f_sig_dec));

                // from_expanded round-trip
                let f_esk_dec = ExpandedSigningKey::<$fp>::from_expanded(&f_sk_bytes);
                assert_eq!(f_esk_dec.to_expanded(), f_sk_bytes);
                assert!(f_esk_dec == *f_sk.expanded_key());
                assert_eq!(
                    f_esk_dec.sign_deterministic(msg_slice, ctx_slice).unwrap().encode(),
                    f_sig_bytes
                );
                assert_eq!(f_esk_dec.verifying_key().encode(), f_vk_bytes);

                // Randomized/internal sign check
                let f_sig_int = f_sk.expanded_key().sign_internal(&[msg_slice], &B32::from(rnd));
                assert!(f_vk.verify_internal(msg_slice, &f_sig_int));

                // ml-dsa 0.1.3 baseline parity
                let m_sk = ml_dsa::SigningKey::<ml_dsa::$mp>::from_seed(&seed.into());
                let m_vk = ml_dsa::Keypair::verifying_key(&m_sk);
                let m_sig = m_sk
                    .expanded_key()
                    .sign_deterministic(msg_slice, ctx_slice)
                    .unwrap();
                let m_sig_int = m_sk
                    .expanded_key()
                    .sign_internal(&[msg_slice], &rnd.into());

                assert_eq!(f_vk_bytes.as_slice(), m_vk.encode().as_slice(), "vk vs ml-dsa i={i}");
                assert_eq!(
                    f_sk_bytes.as_slice(),
                    m_sk.expanded_key().to_expanded().as_slice(),
                    "sk vs ml-dsa i={i}"
                );
                assert_eq!(f_sig_bytes.as_slice(), m_sig.encode().as_slice(), "det sig vs ml-dsa i={i}");
                assert_eq!(
                    f_sig_int.encode().as_slice(),
                    m_sig_int.encode().as_slice(),
                    "int sig vs ml-dsa i={i}"
                );

                // libcrux-ml-dsa parity
                let l_kp = libcrux_ml_dsa::$lc::generate_key_pair(seed);
                let l_sig = libcrux_ml_dsa::$lc::sign(
                    &l_kp.signing_key,
                    msg_slice,
                    ctx_slice,
                    [0u8; 32],
                )
                .unwrap();
                assert_eq!(f_vk_bytes.as_slice(), l_kp.verification_key.as_ref(), "vk vs libcrux i={i}");
                assert_eq!(f_sig_bytes.as_slice(), l_sig.as_ref(), "det sig vs libcrux i={i}");

                // Signer / Verifier traits (empty ctx)
                let t_sig = f_sk.sign(msg_slice);
                assert!(f_vk.verify(msg_slice, &t_sig).is_ok());
                let mut bad_msg = msg_slice.to_vec();
                bad_msg.push(0xFF);
                assert!(f_vk.verify(&bad_msg, &t_sig).is_err());
                let mut bad_sig_bytes = f_sig_bytes;
                bad_sig_bytes[0] ^= 0x01;
                assert!(!VerifyingKey::<$fp>::verify_encoded(&f_vk_bytes, msg_slice, ctx_slice, &bad_sig_bytes));
            }
        }
    };
}

parity_suite!(parity_ml_dsa_44, MlDsa44, MlDsa44, ml_dsa_44, 64);
parity_suite!(parity_ml_dsa_65, MlDsa65, MlDsa65, ml_dsa_65, 64);
parity_suite!(parity_ml_dsa_87, MlDsa87, MlDsa87, ml_dsa_87, 64);

#[test]
fn output_sizes_match_fips204() {
    use hybrid_array::typenum::Unsigned;
    assert_eq!(<MlDsa44 as MlDsaParams>::SigningKeySize::USIZE, 2560);
    assert_eq!(<MlDsa44 as MlDsaParams>::VerifyingKeySize::USIZE, 1312);
    assert_eq!(<MlDsa44 as MlDsaParams>::SignatureSize::USIZE, 2420);

    assert_eq!(<MlDsa65 as MlDsaParams>::SigningKeySize::USIZE, 4032);
    assert_eq!(<MlDsa65 as MlDsaParams>::VerifyingKeySize::USIZE, 1952);
    assert_eq!(<MlDsa65 as MlDsaParams>::SignatureSize::USIZE, 3309);

    assert_eq!(<MlDsa87 as MlDsaParams>::SigningKeySize::USIZE, 4896);
    assert_eq!(<MlDsa87 as MlDsaParams>::VerifyingKeySize::USIZE, 2592);
    assert_eq!(<MlDsa87 as MlDsaParams>::SignatureSize::USIZE, 4627);
}
