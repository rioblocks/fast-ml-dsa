//! Cross-engine deterministic vectors, structured signature/key/message/context
//! mutations, and PKCS#8/SPKI DER mutation tests (S-10).
//!
//! # External NIST ACVP & Wycheproof Corpora
//! Official NIST ACVP (`ML-DSA-keyGen-FIPS204`, `ML-DSA-sigGen-FIPS204`,
//! `ML-DSA-sigVer-FIPS204`) and Google Wycheproof (`mldsa_*_test.json`) corpora
//! are not vendored in this repository. To run them locally against this crate:
//! 1. Download the JSON files from `usnistgov/ACVP-Server` and
//!    `C2SP/wycheproof` into a scratch directory outside the repo root (so they
//!    are not packaged).
//! 2. Feed each vector into `SigningKey::from_seed`, `sign_deterministic`,
//!    `sign_internal`, `sign_mu_deterministic`, `Signature::decode`,
//!    `VerifyingKey::verify_encoded`, `verify_encoded_mu`, and
//!    `verify_with_context`, comparing against expected outputs and
//!    `ml-dsa 0.1.3` / `libcrux-ml-dsa 0.0.13`.
//!
//! This integration test provides self-contained deterministic cross-engine
//! vectors (no synthetic NIST hex) plus exhaustive structured mutations for all
//! three FIPS 204 parameter sets.

use fast_ml_dsa::{
    B32, EncodedSignature, EncodedVerifyingKey, MlDsa44, MlDsa65, MlDsa87, MlDsaParams, Seed,
    Signature, SigningKey, VerifyingKey,
};
use hybrid_array::typenum::Unsigned;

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

/// Write a single signed `z` coefficient into a packed `z` polynomial slice
/// using the FIPS 204 encoding `t = gamma1 - z` (LSB-first, 18 or 20 bits).
fn set_z_coeff(z_poly: &mut [u8], bits: usize, idx: usize, gamma1: i32, z_val: i32) {
    let t = (gamma1 - z_val) as u32;
    let mask = (1u32 << bits) - 1;
    let t = t & mask;
    let bit_off = idx * bits;
    for b in 0..bits {
        let abs_bit = bit_off + b;
        let byte_idx = abs_bit / 8;
        let bit_idx = abs_bit % 8;
        if ((t >> b) & 1) != 0 {
            z_poly[byte_idx] |= 1u8 << bit_idx;
        } else {
            z_poly[byte_idx] &= !(1u8 << bit_idx);
        }
    }
}

/// Write an arbitrary raw unsigned `t` value (`0..2^bits`) into a packed `z` poly.
fn set_z_raw(z_poly: &mut [u8], bits: usize, idx: usize, raw_t: u32) {
    let bit_off = idx * bits;
    for b in 0..bits {
        let abs_bit = bit_off + b;
        let byte_idx = abs_bit / 8;
        let bit_idx = abs_bit % 8;
        if ((raw_t >> b) & 1) != 0 {
            z_poly[byte_idx] |= 1u8 << bit_idx;
        } else {
            z_poly[byte_idx] &= !(1u8 << bit_idx);
        }
    }
}

macro_rules! cross_engine_suite {
    ($mod_name:ident, $fp:ident, $mp:ident, $lc:ident, $lvk:ident, $lsig:ident, $gamma1:expr, $z_bits:expr, $z_poly_bytes:expr) => {
        mod $mod_name {
            use super::*;
            use fast_ml_dsa::Keypair;

            type FVk = VerifyingKey<$fp>;
            type FSk = SigningKey<$fp>;
            type FSig = Signature<$fp>;
            type FEncSig = EncodedSignature<$fp>;
            type FEncVk = EncodedVerifyingKey<$fp>;

            type MVk = ml_dsa::VerifyingKey<ml_dsa::$mp>;
            type MSk = ml_dsa::SigningKey<ml_dsa::$mp>;
            type MSig = ml_dsa::Signature<ml_dsa::$mp>;
            type MEncSig = ml_dsa::EncodedSignature<ml_dsa::$mp>;
            type MEncVk = ml_dsa::EncodedVerifyingKey<ml_dsa::$mp>;

            fn check_five_paths(
                label: &str,
                f_vk: &FVk,
                f_vk_bytes: &FEncVk,
                m_vk: &MVk,
                l_vk: &libcrux_ml_dsa::$lc::$lvk,
                msg: &[u8],
                ctx: &[u8],
                sig_bytes: &[u8],
                expect_decode: Option<bool>,
                expect_verify: Option<bool>,
            ) {
                let f_enc = FEncSig::try_from(sig_bytes).expect("exact sig len");
                let m_enc = MEncSig::try_from(sig_bytes).expect("exact sig len");

                let f_cold = FVk::verify_encoded(f_vk_bytes, msg, ctx, &f_enc);
                let f_warm = f_vk.verify_encoded_sig(msg, ctx, &f_enc);
                let f_dec = FSig::decode(&f_enc);
                let f_dec_ver = f_dec
                    .as_ref()
                    .is_some_and(|s| f_vk.verify_with_context(msg, ctx, s));

                let m_dec = MSig::decode(&m_enc);
                let m_dec_ver = m_dec
                    .as_ref()
                    .is_some_and(|s| m_vk.verify_with_context(msg, ctx, s));

                let l_sig = libcrux_ml_dsa::$lc::$lsig::new(
                    sig_bytes.try_into().expect("exact sig array"),
                );
                let l_ver = libcrux_ml_dsa::$lc::verify(l_vk, msg, ctx, &l_sig).is_ok();

                assert_eq!(
                    f_dec.is_some(),
                    m_dec.is_some(),
                    "{label}: decode mismatch fast={} ml-dsa={}",
                    f_dec.is_some(),
                    m_dec.is_some()
                );
                if let Some(ed) = expect_decode {
                    assert_eq!(f_dec.is_some(), ed, "{label}: unexpected decode result");
                }
                assert_eq!(f_cold, f_warm, "{label}: fast cold vs warm mismatch");
                assert_eq!(f_cold, f_dec_ver, "{label}: fast cold vs decode+verify mismatch");
                assert_eq!(f_cold, m_dec_ver, "{label}: fast vs ml-dsa verify mismatch");
                assert_eq!(f_cold, l_ver, "{label}: fast vs libcrux verify mismatch");
                if let Some(ev) = expect_verify {
                    assert_eq!(f_cold, ev, "{label}: unexpected verify result");
                }
            }

            #[test]
            #[allow(deprecated)]
            fn deterministic_cross_engine_vectors() {
                // Covers external (msg + ctx, det + hedged), internal (Mp + rnd),
                // and external-mu (precomputed mu) interfaces.
                // Note: libcrux-ml-dsa 0.0.13 exposes sign_internal/verify_internal
                // only behind `feature = "acvp"`, so libcrux cross-checks external mode.
                for i in 0..16u64 {
                    let mut seed = [0u8; 32];
                    let mut msg = [0u8; 97];
                    let mut ctx = [0u8; 32];
                    let mut rnd = [0u8; 32];
                    splitmix(0x1000 + i, &mut seed);
                    splitmix(0x2000 + i, &mut msg);
                    splitmix(0x3000 + i, &mut ctx);
                    splitmix(0x4000 + i, &mut rnd);

                    let msg_slice = &msg[..((i as usize * 13) % msg.len())];
                    let ctx_slice = if i == 0 {
                        &[][..]
                    } else if i == 1 {
                        &[0xA5u8; 255][..]
                    } else {
                        &ctx[..((i as usize * 7) % ctx.len())]
                    };

                    let f_sk = FSk::from_seed(&Seed::from(seed));
                    let f_vk = f_sk.verifying_key();
                    let f_vk_bytes = f_vk.encode();
                    let f_sk_bytes = f_sk.expanded_key().to_expanded();

                    let m_sk = MSk::from_seed(&seed.into());
                    let m_vk = ml_dsa::Keypair::verifying_key(&m_sk);

                    let l_kp = libcrux_ml_dsa::$lc::generate_key_pair(seed);

                    assert_eq!(f_vk_bytes.as_slice(), m_vk.encode().as_slice(), "pk vs ml-dsa i={i}");
                    assert_eq!(f_vk_bytes.as_slice(), l_kp.verification_key.as_ref(), "pk vs libcrux i={i}");
                    assert_eq!(
                        f_sk_bytes.as_slice(),
                        m_sk.expanded_key().to_expanded().as_slice(),
                        "sk vs ml-dsa i={i}"
                    );

                    // 1. External deterministic (rnd = 0)
                    let f_sig_det = f_sk
                        .expanded_key()
                        .sign_deterministic(msg_slice, ctx_slice)
                        .unwrap();
                    let m_sig_det = m_sk
                        .expanded_key()
                        .sign_deterministic(msg_slice, ctx_slice)
                        .unwrap();
                    let l_sig_det = libcrux_ml_dsa::$lc::sign(
                        &l_kp.signing_key,
                        msg_slice,
                        ctx_slice,
                        [0u8; 32],
                    )
                    .unwrap();
                    assert_eq!(f_sig_det.encode().as_slice(), m_sig_det.encode().as_slice(), "ext det vs ml-dsa i={i}");
                    assert_eq!(f_sig_det.encode().as_slice(), l_sig_det.as_ref(), "ext det vs libcrux i={i}");
                    check_five_paths(
                        "ext_det_valid",
                        &f_vk,
                        &f_vk_bytes,
                        &m_vk,
                        &l_kp.verification_key,
                        msg_slice,
                        ctx_slice,
                        f_sig_det.encode().as_slice(),
                        Some(true),
                        Some(true),
                    );

                    // 2. External hedged (non-zero rnd) via sign_from_seed vs libcrux
                    let f_sig_hedged = FSk::sign_from_seed(
                        &Seed::from(seed),
                        msg_slice,
                        ctx_slice,
                        &B32::from(rnd),
                    )
                    .unwrap();
                    let l_sig_hedged = libcrux_ml_dsa::$lc::sign(
                        &l_kp.signing_key,
                        msg_slice,
                        ctx_slice,
                        rnd,
                    )
                    .unwrap();
                    assert_eq!(f_sig_hedged.as_slice(), l_sig_hedged.as_ref(), "ext hedged vs libcrux i={i}");
                    check_five_paths(
                        "ext_hedged_valid",
                        &f_vk,
                        &f_vk_bytes,
                        &m_vk,
                        &l_kp.verification_key,
                        msg_slice,
                        ctx_slice,
                        f_sig_hedged.as_slice(),
                        Some(true),
                        Some(true),
                    );

                    // 3. Internal interface (multi-part message + non-zero rnd)
                    let split = msg_slice.len() / 2;
                    let mp = [&msg_slice[..split], &msg_slice[split..]];
                    let f_sig_int = f_sk.expanded_key().sign_internal(&mp, &B32::from(rnd));
                    let m_sig_int = m_sk.expanded_key().sign_internal(&mp, &rnd.into());
                    assert_eq!(f_sig_int.encode().as_slice(), m_sig_int.encode().as_slice(), "int vs ml-dsa i={i}");
                    assert!(f_vk.verify_internal(msg_slice, &f_sig_int));
                    assert!(m_vk.verify_internal(msg_slice, &m_sig_int));

                    // 4. External-mu interface (compute_mu + sign_mu_deterministic + verify_mu)
                    let f_mu = f_vk
                        .compute_mu(
                            |h| {
                                use signature::digest::Update;
                                h.update(msg_slice);
                                Ok(())
                            },
                            ctx_slice,
                        )
                        .unwrap();
                    let m_mu = m_vk
                        .compute_mu(
                            |h| {
                                use signature::digest::Update;
                                h.update(msg_slice);
                                Ok(())
                            },
                            ctx_slice,
                        )
                        .unwrap();
                    assert_eq!(f_mu.as_slice(), m_mu.as_slice(), "mu mismatch i={i}");
                    let f_sig_mu = f_sk.expanded_key().sign_mu_deterministic(&f_mu);
                    let m_sig_mu = m_sk.expanded_key().sign_mu_deterministic(&m_mu);
                    assert_eq!(f_sig_mu.encode().as_slice(), m_sig_mu.encode().as_slice(), "ext mu sig mismatch i={i}");
                    assert_eq!(f_sig_mu.encode().as_slice(), f_sig_det.encode().as_slice(), "ext mu == ext det i={i}");
                    assert!(f_vk.verify_mu(&f_mu, &f_sig_mu));
                    assert!(FVk::verify_encoded_mu(&f_vk_bytes, &f_mu, &f_sig_mu.encode()));
                    assert!(m_vk.verify_mu(&m_mu, &m_sig_mu));
                }
            }

            #[test]
            fn structured_signature_key_msg_ctx_mutations() {
                let mut seed = [0u8; 32];
                splitmix(0xCAFE_BABE, &mut seed);
                let msg = b"structured mutation corpus for FIPS 204 ML-DSA";
                let ctx = b"audit-ctx";

                let f_sk = FSk::from_seed(&Seed::from(seed));
                let f_vk = f_sk.verifying_key();
                let f_vk_bytes = f_vk.encode();
                let m_sk = MSk::from_seed(&seed.into());
                let m_vk = ml_dsa::Keypair::verifying_key(&m_sk);
                let l_kp = libcrux_ml_dsa::$lc::generate_key_pair(seed);

                let sig = f_sk.expanded_key().sign_deterministic(msg, ctx).unwrap();
                let sig_bytes = sig.encode();
                let sig_len = <$fp as MlDsaParams>::SignatureSize::USIZE;
                let lambda = <$fp as MlDsaParams>::Lambda::USIZE;
                let k = <$fp as MlDsaParams>::K::USIZE;
                let l = <$fp as MlDsaParams>::L::USIZE;
                let omega = <$fp as MlDsaParams>::Omega::USIZE;
                let hint_off = lambda + l * $z_poly_bytes;
                let bound = <$fp as MlDsaParams>::GAMMA1_MINUS_BETA as i32;

                // Baseline valid
                check_five_paths(
                    "baseline",
                    &f_vk,
                    &f_vk_bytes,
                    &m_vk,
                    &l_kp.verification_key,
                    msg,
                    ctx,
                    sig_bytes.as_slice(),
                    Some(true),
                    Some(true),
                );

                // A. Bit flips sampled densely across c_tilde, z, and hint regions
                let mut flip_positions = Vec::new();
                // Every byte of c_tilde
                for pos in 0..lambda {
                    flip_positions.push(pos);
                }
                // Strided positions across every z polynomial + edges
                for j in 0..l {
                    let base = lambda + j * $z_poly_bytes;
                    for off in (0..$z_poly_bytes).step_by(37) {
                        flip_positions.push(base + off);
                    }
                    flip_positions.push(base + $z_poly_bytes - 1);
                }
                // Every byte of hint region
                for pos in hint_off..sig_len {
                    flip_positions.push(pos);
                }

                for &pos in &flip_positions {
                    for bit in [0x01u8, 0x80u8] {
                        let mut bad = sig_bytes.clone();
                        bad[pos] ^= bit;
                        check_five_paths(
                            "sig_bit_flip",
                            &f_vk,
                            &f_vk_bytes,
                            &m_vk,
                            &l_kp.verification_key,
                            msg,
                            ctx,
                            bad.as_slice(),
                            None,
                            Some(false),
                        );
                    }
                }

                // B. Message & context mutations
                let mut bad_msg = msg.to_vec();
                bad_msg[0] ^= 0x01;
                check_five_paths("msg_flip", &f_vk, &f_vk_bytes, &m_vk, &l_kp.verification_key, &bad_msg, ctx, sig_bytes.as_slice(), Some(true), Some(false));
                check_five_paths("msg_empty", &f_vk, &f_vk_bytes, &m_vk, &l_kp.verification_key, &[], ctx, sig_bytes.as_slice(), Some(true), Some(false));

                let mut bad_ctx = ctx.to_vec();
                bad_ctx[0] ^= 0x01;
                check_five_paths("ctx_flip", &f_vk, &f_vk_bytes, &m_vk, &l_kp.verification_key, msg, &bad_ctx, sig_bytes.as_slice(), Some(true), Some(false));
                check_five_paths("ctx_empty", &f_vk, &f_vk_bytes, &m_vk, &l_kp.verification_key, msg, &[], sig_bytes.as_slice(), Some(true), Some(false));

                // Oversized context (256 bytes) must be rejected by fast-ml-dsa and libcrux
                let long_ctx = [0x42u8; 256];
                assert!(!FVk::verify_encoded(&f_vk_bytes, msg, &long_ctx, &sig_bytes));
                assert!(!f_vk.verify_encoded_sig(msg, &long_ctx, &sig_bytes));
                assert!(!f_vk.verify_with_context(msg, &long_ctx, &sig));
                assert!(!m_vk.verify_with_context(msg, &long_ctx, &MSig::decode(&MEncSig::try_from(sig_bytes.as_slice()).unwrap()).unwrap()));
                let l_sig = libcrux_ml_dsa::$lc::$lsig::new(sig_bytes.as_slice().try_into().unwrap());
                assert!(libcrux_ml_dsa::$lc::verify(&l_kp.verification_key, msg, &long_ctx, &l_sig).is_err());

                // C. Verifying-key mutations (rho and t1)
                for &vk_pos in &[0usize, 15, 31, 32, f_vk_bytes.len() / 2, f_vk_bytes.len() - 1] {
                    let mut bad_vk = f_vk_bytes.clone();
                    bad_vk[vk_pos] ^= 0x01;
                    let bf_vk = FVk::decode(&bad_vk);
                    let bm_vk = MVk::decode(&MEncVk::try_from(bad_vk.as_slice()).unwrap());
                    let bl_vk = libcrux_ml_dsa::$lc::$lvk::new(
                        bad_vk.as_slice().try_into().unwrap(),
                    );
                    check_five_paths("vk_flip", &bf_vk, &bad_vk, &bm_vk, &bl_vk, msg, ctx, sig_bytes.as_slice(), Some(true), Some(false));
                }

                // D. z-coefficient norm boundary checks around gamma1 - beta
                for poly_idx in [0usize, l - 1] {
                    for coeff_idx in [0usize, 1, 127, 255] {
                        let z_base = lambda + poly_idx * $z_poly_bytes;
                        let z_end = z_base + $z_poly_bytes;

                        // Valid norm bounds: decode MUST succeed on both, verify MUST fail
                        for &(z_val, lbl) in &[
                            (0, "z_zero"),
                            (bound - 1, "z_pos_bound_minus_1"),
                            (-(bound - 1), "z_neg_bound_minus_1"),
                        ] {
                            let mut mut_sig = sig_bytes.clone();
                            set_z_coeff(&mut mut_sig[z_base..z_end], $z_bits, coeff_idx, $gamma1, z_val);
                            check_five_paths(lbl, &f_vk, &f_vk_bytes, &m_vk, &l_kp.verification_key, msg, ctx, mut_sig.as_slice(), Some(true), Some(false));
                        }

                        // Invalid norm bounds: decode MUST fail on both, verify MUST fail on all 5
                        for &(z_val, lbl) in &[
                            (bound, "z_pos_bound"),
                            (-bound, "z_neg_bound"),
                            (bound + 1, "z_pos_bound_plus_1"),
                            (-(bound + 1), "z_neg_bound_plus_1"),
                        ] {
                            let mut mut_sig = sig_bytes.clone();
                            set_z_coeff(&mut mut_sig[z_base..z_end], $z_bits, coeff_idx, $gamma1, z_val);
                            check_five_paths(lbl, &f_vk, &f_vk_bytes, &m_vk, &l_kp.verification_key, msg, ctx, mut_sig.as_slice(), Some(false), Some(false));
                        }

                        // Extreme raw packed encodings (t = 0 => z = gamma1, t = 2^bits - 1)
                        let max_raw = (1u32 << $z_bits) - 1;
                        for &(raw_t, lbl) in &[
                            (0u32, "z_raw_zero"),
                            ((2 * $gamma1 - 1) as u32, "z_raw_2gamma1_m1"),
                            (max_raw, "z_raw_max"),
                        ] {
                            let mut mut_sig = sig_bytes.clone();
                            set_z_raw(&mut mut_sig[z_base..z_end], $z_bits, coeff_idx, raw_t);
                            check_five_paths(lbl, &f_vk, &f_vk_bytes, &m_vk, &l_kp.verification_key, msg, ctx, mut_sig.as_slice(), Some(false), Some(false));
                        }
                    }
                }

                // E. All 12 structured hint corruption classes
                let clear_hint = |buf: &mut FEncSig| {
                    for b in &mut buf[hint_off..sig_len] {
                        *b = 0;
                    }
                };

                // 1. Cut > omega
                let mut h1 = sig_bytes.clone();
                clear_hint(&mut h1);
                h1[sig_len - 1] = (omega + 1) as u8;
                check_five_paths("hint_01_cut_gt_omega", &f_vk, &f_vk_bytes, &m_vk, &l_kp.verification_key, msg, ctx, h1.as_slice(), Some(false), Some(false));

                // 2. Non-monotonic (decreasing) cuts
                let mut h2 = sig_bytes.clone();
                clear_hint(&mut h2);
                h2[hint_off + omega] = 5;
                h2[hint_off + omega + 1] = 3;
                h2[sig_len - 1] = 5;
                check_five_paths("hint_02_non_monotonic_cuts", &f_vk, &f_vk_bytes, &m_vk, &l_kp.verification_key, msg, ctx, h2.as_slice(), Some(false), Some(false));

                // 3. Unsorted indices within a polynomial
                let mut h3 = sig_bytes.clone();
                clear_hint(&mut h3);
                h3[hint_off] = 10;
                h3[hint_off + 1] = 5;
                for i in 0..k {
                    h3[hint_off + omega + i] = 2;
                }
                check_five_paths("hint_03_unsorted_indices", &f_vk, &f_vk_bytes, &m_vk, &l_kp.verification_key, msg, ctx, h3.as_slice(), Some(false), Some(false));

                // 4. Duplicate indices within a polynomial
                let mut h4 = sig_bytes.clone();
                clear_hint(&mut h4);
                h4[hint_off] = 7;
                h4[hint_off + 1] = 7;
                for i in 0..k {
                    h4[hint_off + omega + i] = 2;
                }
                check_five_paths("hint_04_duplicate_indices", &f_vk, &f_vk_bytes, &m_vk, &l_kp.verification_key, msg, ctx, h4.as_slice(), Some(false), Some(false));

                // 5. Non-zero padding immediately after last cut
                let mut h5 = sig_bytes.clone();
                clear_hint(&mut h5);
                h5[hint_off] = 3;
                for i in 0..k {
                    h5[hint_off + omega + i] = 1;
                }
                h5[hint_off + 1] = 1; // illegal padding right after cut=1
                check_five_paths("hint_05_nonzero_pad_after_cut", &f_vk, &f_vk_bytes, &m_vk, &l_kp.verification_key, msg, ctx, h5.as_slice(), Some(false), Some(false));

                // 6. Non-zero padding at very end of index area (omega - 1)
                let mut h6 = sig_bytes.clone();
                clear_hint(&mut h6);
                h6[hint_off] = 3;
                for i in 0..k {
                    h6[hint_off + omega + i] = 1;
                }
                h6[hint_off + omega - 1] = 0x01;
                check_five_paths("hint_06_nonzero_pad_end", &f_vk, &f_vk_bytes, &m_vk, &l_kp.verification_key, msg, ctx, h6.as_slice(), Some(false), Some(false));

                // 7. Appended extra index (count bumped with uninitialized 0 index < prev)
                let mut h7 = sig_bytes.clone();
                clear_hint(&mut h7);
                h7[hint_off] = 42;
                for i in 0..k {
                    h7[hint_off + omega + i] = 2;
                }
                // h7[hint_off + 1] == 0 < 42
                check_five_paths("hint_07_appended_extra_index", &f_vk, &f_vk_bytes, &m_vk, &l_kp.verification_key, msg, ctx, h7.as_slice(), Some(false), Some(false));

                // 8. Dropped index (cut decremented leaving trailing non-zero byte)
                let mut h8 = sig_bytes.clone();
                clear_hint(&mut h8);
                h8[hint_off] = 2;
                h8[hint_off + 1] = 9;
                for i in 0..k {
                    h8[hint_off + omega + i] = 1; // dropped second index
                }
                check_five_paths("hint_08_dropped_index", &f_vk, &f_vk_bytes, &m_vk, &l_kp.verification_key, msg, ctx, h8.as_slice(), Some(false), Some(false));

                // 9. Wrong cut shifting boundary between adjacent polynomials
                // 9a: shifting cut turns valid adjacent entries [4] | [2] into unsorted [4, 2]
                let mut h9a = sig_bytes.clone();
                clear_hint(&mut h9a);
                h9a[hint_off] = 4;
                h9a[hint_off + 1] = 2;
                h9a[hint_off + omega] = 2;
                for i in 1..k {
                    h9a[hint_off + omega + i] = 2;
                }
                check_five_paths("hint_09a_wrong_cut_unsorted", &f_vk, &f_vk_bytes, &m_vk, &l_kp.verification_key, msg, ctx, h9a.as_slice(), Some(false), Some(false));
                // 9b: shifted cut stays canonically sorted [4, 9] | [] (decode ok, verify false)
                let mut h9b = sig_bytes.clone();
                clear_hint(&mut h9b);
                h9b[hint_off] = 4;
                h9b[hint_off + 1] = 9;
                for i in 0..k {
                    h9b[hint_off + omega + i] = 2;
                }
                check_five_paths("hint_09b_wrong_cut_sorted", &f_vk, &f_vk_bytes, &m_vk, &l_kp.verification_key, msg, ctx, h9b.as_slice(), Some(true), Some(false));

                // 10. Overflow count (u8::MAX = 255)
                let mut h10 = sig_bytes.clone();
                clear_hint(&mut h10);
                for i in 0..k {
                    h10[hint_off + omega + i] = u8::MAX;
                }
                check_five_paths("hint_10_overflow_count_255", &f_vk, &f_vk_bytes, &m_vk, &l_kp.verification_key, msg, ctx, h10.as_slice(), Some(false), Some(false));

                // 11. Zeroed cuts with non-zero hint data
                let mut h11 = sig_bytes.clone();
                clear_hint(&mut h11);
                h11[hint_off] = 1;
                check_five_paths("hint_11_truncated_zero_cuts", &f_vk, &f_vk_bytes, &m_vk, &l_kp.verification_key, msg, ctx, h11.as_slice(), Some(false), Some(false));

                // 12. All-0xFF hint block
                let mut h12 = sig_bytes.clone();
                for b in &mut h12[hint_off..sig_len] {
                    *b = 0xFF;
                }
                check_five_paths("hint_12_all_ff", &f_vk, &f_vk_bytes, &m_vk, &l_kp.verification_key, msg, ctx, h12.as_slice(), Some(false), Some(false));

                // F. Deterministic pseudo-random signature mutations
                for r in 0..128u64 {
                    let mut rng_buf = [0u8; 16];
                    splitmix(0xDEAD_0000 + r, &mut rng_buf);
                    let mut bad = sig_bytes.clone();
                    let count = 1 + (rng_buf[0] as usize % 4);
                    for j in 0..count {
                        let raw = u16::from_le_bytes([rng_buf[2 + j * 2], rng_buf[3 + j * 2]]) as usize;
                        let pos = raw % sig_len;
                        let mask = rng_buf[10 + j] | 1;
                        bad[pos] ^= mask;
                    }
                    check_five_paths("sig_prng_mut", &f_vk, &f_vk_bytes, &m_vk, &l_kp.verification_key, msg, ctx, bad.as_slice(), None, Some(false));
                }
            }
        }
    };
}

cross_engine_suite!(mldsa44, MlDsa44, MlDsa44, ml_dsa_44, MLDSA44VerificationKey, MLDSA44Signature, 1 << 17, 18, 576);
cross_engine_suite!(mldsa65, MlDsa65, MlDsa65, ml_dsa_65, MLDSA65VerificationKey, MLDSA65Signature, 1 << 19, 20, 640);
cross_engine_suite!(mldsa87, MlDsa87, MlDsa87, ml_dsa_87, MLDSA87VerificationKey, MLDSA87Signature, 1 << 19, 20, 640);

#[cfg(all(feature = "pkcs8", feature = "alloc"))]
mod pkcs8_der_mutations {
    use super::*;
    use core::panic::AssertUnwindSafe;
    use fast_ml_dsa::{ExpandedSigningKey, Keypair};
    use pkcs8::{
        DecodePrivateKey, DecodePublicKey, EncodePrivateKey, EncodePublicKey, PrivateKeyInfoRef,
        der::{
            AnyRef, Encode,
            asn1::{BitStringRef, OctetStringRef},
        },
        spki::{AssociatedAlgorithmIdentifier, SubjectPublicKeyInfoRef},
    };

    #[allow(deprecated)]
    fn check_pkcs8_der<FP, MP>(label: &str, der: &[u8])
    where
        FP: MlDsaParams + AssociatedAlgorithmIdentifier<Params = AnyRef<'static>>,
        MP: ml_dsa::MlDsaParams + AssociatedAlgorithmIdentifier<Params = AnyRef<'static>>,
    {
        let f_sk: Option<[u8; 32]> = {
            let res = std::panic::catch_unwind(AssertUnwindSafe(|| {
                SigningKey::<FP>::from_pkcs8_der(der).map(|k| {
                    let mut out = [0u8; 32];
                    out.copy_from_slice(k.to_seed().as_slice());
                    out
                })
            }));
            assert!(res.is_ok(), "{label}: fast SigningKey::from_pkcs8_der panicked");
            res.unwrap().ok()
        };

        let f_esk: Option<Vec<u8>> = {
            let res = std::panic::catch_unwind(AssertUnwindSafe(|| {
                ExpandedSigningKey::<FP>::from_pkcs8_der(der)
                    .map(|k| k.to_expanded().as_slice().to_vec())
            }));
            assert!(res.is_ok(), "{label}: fast ExpandedSigningKey::from_pkcs8_der panicked");
            res.unwrap().ok()
        };

        let m_sk: Option<[u8; 32]> = ml_dsa::SigningKey::<MP>::from_pkcs8_der(der)
            .ok()
            .map(|k| {
                let mut out = [0u8; 32];
                out.copy_from_slice(k.to_seed().as_slice());
                out
            });
        let m_esk: Option<Vec<u8>> = ml_dsa::ExpandedSigningKey::<MP>::from_pkcs8_der(der)
            .ok()
            .map(|k| k.to_expanded().as_slice().to_vec());

        assert_eq!(f_sk.is_some(), m_sk.is_some(), "{label}: SigningKey Ok/Err mismatch");
        assert_eq!(f_esk.is_some(), m_esk.is_some(), "{label}: ExpandedSigningKey Ok/Err mismatch");

        if let (Some(fs), Some(ms)) = (f_sk, m_sk) {
            assert_eq!(fs, ms, "{label}: seed mismatch");
        }
        if let (Some(fe), Some(me)) = (f_esk, m_esk) {
            assert_eq!(fe, me, "{label}: expanded key mismatch");
        }
    }

    fn check_spki_der<FP, MP>(label: &str, der: &[u8])
    where
        FP: MlDsaParams + AssociatedAlgorithmIdentifier<Params = AnyRef<'static>>,
        MP: ml_dsa::MlDsaParams + AssociatedAlgorithmIdentifier<Params = AnyRef<'static>>,
    {
        let f_vk: Option<Vec<u8>> = {
            let res = std::panic::catch_unwind(AssertUnwindSafe(|| {
                VerifyingKey::<FP>::from_public_key_der(der)
                    .map(|k| k.encode().as_slice().to_vec())
            }));
            assert!(res.is_ok(), "{label}: fast VerifyingKey::from_public_key_der panicked");
            res.unwrap().ok()
        };

        let m_vk: Option<Vec<u8>> = ml_dsa::VerifyingKey::<MP>::from_public_key_der(der)
            .ok()
            .map(|k| k.encode().as_slice().to_vec());

        assert_eq!(f_vk.is_some(), m_vk.is_some(), "{label}: VerifyingKey Ok/Err mismatch");
        if let (Some(fv), Some(mv)) = (f_vk, m_vk) {
            assert_eq!(fv, mv, "{label}: vk mismatch");
        }
    }

    fn run_der_suite<FP, MP>(name: &str, other_sk_der: &[u8], other_pk_der: &[u8])
    where
        FP: MlDsaParams + AssociatedAlgorithmIdentifier<Params = AnyRef<'static>>,
        MP: ml_dsa::MlDsaParams + AssociatedAlgorithmIdentifier<Params = AnyRef<'static>>,
    {
        let (sk_bytes, pk_bytes, raw_pk) = {
            let sk = SigningKey::<FP>::from_seed(&Seed::from([0x5Au8; 32]));
            let vk = sk.verifying_key();
            let sk_der = sk.to_pkcs8_der().expect("encode pkcs8");
            let pk_der = vk.to_public_key_der().expect("encode spki");
            (
                sk_der.as_bytes().to_vec(),
                pk_der.as_bytes().to_vec(),
                vk.encode().as_slice().to_vec(),
            )
        };
        let sk_bytes = sk_bytes.as_slice();
        let pk_bytes = pk_bytes.as_slice();

        // 1. Valid baseline
        check_pkcs8_der::<FP, MP>(&format!("{name}_sk_valid"), sk_bytes);
        check_spki_der::<FP, MP>(&format!("{name}_pk_valid"), pk_bytes);

        // 2. Empty input
        check_pkcs8_der::<FP, MP>(&format!("{name}_sk_empty"), &[]);
        check_spki_der::<FP, MP>(&format!("{name}_pk_empty"), &[]);

        // 3. Cross-parameter-set OID mismatch
        check_pkcs8_der::<FP, MP>(&format!("{name}_sk_wrong_oid"), other_sk_der);
        check_spki_der::<FP, MP>(&format!("{name}_pk_wrong_oid"), other_pk_der);

        // 4. AlgorithmIdentifier.parameters = Some(NULL)
        let mut pki = PrivateKeyInfoRef::try_from(sk_bytes).unwrap();
        pki.algorithm.parameters = Some(AnyRef::NULL);
        let pki_null = pki.to_der().unwrap();
        check_pkcs8_der::<FP, MP>(&format!("{name}_sk_null_params"), &pki_null);

        let mut spki = SubjectPublicKeyInfoRef::try_from(pk_bytes).unwrap();
        spki.algorithm.parameters = Some(AnyRef::NULL);
        let spki_null = spki.to_der().unwrap();
        check_spki_der::<FP, MP>(&format!("{name}_pk_null_params"), &spki_null);

        // 5. Wrong PKCS#8 seed length (31 and 33 bytes)
        for bad_len in [31usize, 33] {
            let bad_seed = vec![0x11u8; bad_len];
            let inner = OctetStringRef::new(&bad_seed).unwrap().to_der().unwrap();
            let mut pki = PrivateKeyInfoRef::try_from(sk_bytes).unwrap();
            pki.private_key = OctetStringRef::new(&inner).unwrap();
            let der = pki.to_der().unwrap();
            check_pkcs8_der::<FP, MP>(&format!("{name}_sk_seed_len_{bad_len}"), &der);
        }

        // 6. Trailing byte inside private_key OCTET STRING after valid seed
        let mut inner_trailing = Vec::from([0x04u8, 32]);
        inner_trailing.extend_from_slice(&[0x5Au8; 32]);
        inner_trailing.push(0x00);
        let mut pki = PrivateKeyInfoRef::try_from(sk_bytes).unwrap();
        pki.private_key = OctetStringRef::new(&inner_trailing).unwrap();
        let der = pki.to_der().unwrap();
        check_pkcs8_der::<FP, MP>(&format!("{name}_sk_inner_trailing"), &der);

        // 7. Trailing bytes appended to outer DER
        for tail in [0x00u8, 0xFF] {
            let mut sk_t = sk_bytes.to_vec();
            sk_t.push(tail);
            check_pkcs8_der::<FP, MP>(&format!("{name}_sk_trailing_{tail:02x}"), &sk_t);

            let mut pk_t = pk_bytes.to_vec();
            pk_t.push(tail);
            check_spki_der::<FP, MP>(&format!("{name}_pk_trailing_{tail:02x}"), &pk_t);
        }

        // 8. Truncated prefixes
        for len in 0..sk_bytes.len() {
            check_pkcs8_der::<FP, MP>(&format!("{name}_sk_trunc_{len}"), &sk_bytes[..len]);
        }
        for len in (0..pk_bytes.len()).step_by(17) {
            check_spki_der::<FP, MP>(&format!("{name}_pk_trunc_{len}"), &pk_bytes[..len]);
        }
        check_spki_der::<FP, MP>(&format!("{name}_pk_trunc_last"), &pk_bytes[..pk_bytes.len() - 1]);

        // 9. Non-zero BitString unused bits in SPKI
        let mut spki = SubjectPublicKeyInfoRef::try_from(pk_bytes).unwrap();
        spki.subject_public_key = BitStringRef::new(1, raw_pk.as_slice()).unwrap();
        let der = spki.to_der().unwrap();
        check_spki_der::<FP, MP>(&format!("{name}_pk_unused_bits"), &der);

        // 10. Wrong SPKI key length (short by 1, long by 1)
        let mut short_pk = raw_pk.clone();
        short_pk.pop();
        spki.subject_public_key = BitStringRef::from_bytes(&short_pk).unwrap();
        check_spki_der::<FP, MP>(&format!("{name}_pk_short"), &spki.to_der().unwrap());

        let mut long_pk = raw_pk.clone();
        long_pk.push(0x00);
        spki.subject_public_key = BitStringRef::from_bytes(&long_pk).unwrap();
        check_spki_der::<FP, MP>(&format!("{name}_pk_long"), &spki.to_der().unwrap());

        // 11. Single-byte bit flips across PKCS#8 DER and sampled SPKI DER
        for pos in 0..sk_bytes.len() {
            let mut bad = sk_bytes.to_vec();
            bad[pos] ^= 0x01;
            check_pkcs8_der::<FP, MP>(&format!("{name}_sk_flip_{pos}"), &bad);
        }
        for pos in (0..pk_bytes.len()).step_by(19) {
            let mut bad = pk_bytes.to_vec();
            bad[pos] ^= 0x01;
            check_spki_der::<FP, MP>(&format!("{name}_pk_flip_{pos}"), &bad);
        }

        // 12. Deterministic pseudo-random DER mutations
        for i in 0..128u64 {
            let mut buf = [0u8; 8];
            splitmix(0xBEEF_0000 + i, &mut buf);

            let mut bad_sk = sk_bytes.to_vec();
            let pos = (buf[0] as usize) % bad_sk.len();
            bad_sk[pos] ^= buf[1] | 1;
            let pos2 = (buf[2] as usize) % bad_sk.len();
            bad_sk[pos2] ^= buf[3];
            check_pkcs8_der::<FP, MP>(&format!("{name}_sk_prng_{i}"), &bad_sk);

            let mut bad_pk = pk_bytes.to_vec();
            let pos = (u16::from_le_bytes([buf[4], buf[5]]) as usize) % bad_pk.len();
            bad_pk[pos] ^= buf[6] | 1;
            check_spki_der::<FP, MP>(&format!("{name}_pk_prng_{i}"), &bad_pk);
        }
    }

    #[test]
    fn mutated_pkcs8_and_spki_match_upstream() {
        let (sk44_der, pk44_der) = {
            let sk = SigningKey::<MlDsa44>::from_seed(&Seed::from([0x5Au8; 32]));
            (
                sk.to_pkcs8_der().unwrap().as_bytes().to_vec(),
                sk.verifying_key().to_public_key_der().unwrap().as_bytes().to_vec(),
            )
        };
        let (sk65_der, pk65_der) = {
            let sk = SigningKey::<MlDsa65>::from_seed(&Seed::from([0x5Au8; 32]));
            (
                sk.to_pkcs8_der().unwrap().as_bytes().to_vec(),
                sk.verifying_key().to_public_key_der().unwrap().as_bytes().to_vec(),
            )
        };

        run_der_suite::<MlDsa44, ml_dsa::MlDsa44>("mldsa44", &sk65_der, &pk65_der);
        run_der_suite::<MlDsa65, ml_dsa::MlDsa65>("mldsa65", &sk44_der, &pk44_der);
        run_der_suite::<MlDsa87, ml_dsa::MlDsa87>("mldsa87", &sk44_der, &pk44_der);
    }
}
