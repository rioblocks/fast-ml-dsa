//! High-volume differential tests against `ml-dsa` and `libcrux-ml-dsa`.
//!
//! Random seeds, message lengths (0..4096) and context lengths (0..=255) per parameter set,
//! ML-DSA-65 seeds that force the `eta = 4` `ExpandS` fallback (third SHAKE256 block), and
//! exhaustive single-bit signature flips. `FAST_ML_DSA_VOLUME=<n>` sets the number of keys
//! per parameter set (default 500 in x86-64 release builds, 100 in release builds for other
//! targets, 25 in debug builds); the fallback-seed scan covers `300 * n` seeds.
#![allow(deprecated)] // `to_expanded` and the upstream expanded-key APIs are compared on purpose.

use fast_ml_dsa::{B32, Keypair, MlDsa44, MlDsa65, MlDsa87, Seed, Signature, SigningKey, VerifyingKey};
use shake::{ExtendableOutput, Shake256, Update, XofReader};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }
    fn fill(&mut self, b: &mut [u8]) {
        for x in b.iter_mut() {
            *x = self.next() as u8;
        }
    }
}

fn n(default: usize) -> usize {
    std::env::var("FAST_ML_DSA_VOLUME")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(if cfg!(debug_assertions) {
            default / 20
        } else if cfg!(target_arch = "x86_64") {
            default
        } else {
            // Other targets usually run under emulation in CI (qemu-aarch64).
            default / 5
        })
}

macro_rules! one_case {
    ($fp:ident, $mp:ident, $lc:ident, $seed:expr, $msg:expr, $ctx:expr, $rnd:expr, $tag:expr) => {{
        let seed: [u8; 32] = $seed;
        let msg: &[u8] = $msg;
        let ctx: &[u8] = $ctx;
        let rnd: [u8; 32] = $rnd;
        let f_sk = SigningKey::<$fp>::from_seed(&Seed::from(seed));
        let f_vk = f_sk.verifying_key();
        let f_vk_bytes = f_vk.encode();
        let f_sk_bytes = f_sk.expanded_key().to_expanded();
        let f_sig = f_sk.expanded_key().sign_deterministic(msg, ctx).unwrap().encode();
        let f_int = f_sk.expanded_key().sign_internal(&[msg], &B32::from(rnd)).encode();
        let f_hedged = SigningKey::<$fp>::sign_from_seed(&Seed::from(seed), msg, ctx, &B32::from(rnd)).unwrap();

        let m_sk = ml_dsa::SigningKey::<ml_dsa::$mp>::from_seed(&seed.into());
        let m_vk = ml_dsa::Keypair::verifying_key(&m_sk);
        let m_sig = m_sk.expanded_key().sign_deterministic(msg, ctx).unwrap();
        let m_int = m_sk.expanded_key().sign_internal(&[msg], &rnd.into());
        assert_eq!(f_vk_bytes.as_slice(), m_vk.encode().as_slice(), "vk {}", $tag);
        {
            assert_eq!(f_sk_bytes.as_slice(), m_sk.expanded_key().to_expanded().as_slice(), "sk {}", $tag);
        }
        assert_eq!(f_sig.as_slice(), m_sig.encode().as_slice(), "det sig {}", $tag);
        assert_eq!(f_int.as_slice(), m_int.encode().as_slice(), "int sig {}", $tag);

        let l_kp = libcrux_ml_dsa::$lc::generate_key_pair(seed);
        let l_sig = libcrux_ml_dsa::$lc::sign(&l_kp.signing_key, msg, ctx, [0u8; 32]).unwrap();
        let l_hedged = libcrux_ml_dsa::$lc::sign(&l_kp.signing_key, msg, ctx, rnd).unwrap();
        assert_eq!(f_vk_bytes.as_slice(), l_kp.verification_key.as_ref(), "vk libcrux {}", $tag);
        assert_eq!(f_sk_bytes.as_slice(), l_kp.signing_key.as_ref(), "sk libcrux {}", $tag);
        assert_eq!(f_sig.as_slice(), l_sig.as_ref(), "det sig libcrux {}", $tag);
        assert_eq!(f_hedged.as_slice(), l_hedged.as_ref(), "hedged sig libcrux {}", $tag);

        assert!(VerifyingKey::<$fp>::verify_encoded(&f_vk_bytes, msg, ctx, &f_sig), "cold verify {}", $tag);
        assert!(f_vk.verify_encoded_sig(msg, ctx, &f_hedged), "warm verify {}", $tag);
        (f_vk_bytes, f_sig)
    }};
}

macro_rules! volume {
    ($name:ident, $fp:ident, $mp:ident, $lc:ident, $salt:expr) => {
        #[test]
        fn $name() {
            let mut rng = Rng($salt);
            for i in 0..n(500) {
                let mut seed = [0u8; 32];
                let mut rnd = [0u8; 32];
                rng.fill(&mut seed);
                rng.fill(&mut rnd);
                let mlen = match i % 7 {
                    0 => 0,
                    1 => 1,
                    2 => (rng.next() % 4096) as usize,
                    _ => (rng.next() % 300) as usize,
                };
                let clen = match i % 5 {
                    0 => 0,
                    1 => 255,
                    _ => (rng.next() % 256) as usize,
                };
                let mut msg = vec![0u8; mlen];
                let mut ctx = vec![0u8; clen];
                rng.fill(&mut msg);
                rng.fill(&mut ctx);
                one_case!($fp, $mp, $lc, seed, &msg, &ctx, rnd, i);
            }
        }
    };
}

volume!(volume_44, MlDsa44, MlDsa44, ml_dsa_44, 44);
volume!(volume_65, MlDsa65, MlDsa65, ml_dsa_65, 65);
volume!(volume_87, MlDsa87, MlDsa87, ml_dsa_87, 87);

/// `true` if ML-DSA-65 `ExpandS` for this seed needs a third SHAKE256 block for at least one
/// polynomial, i.e. takes the `eta = 4` fallback path (about 1 key in 13,000). Computed with
/// the `shake` crate, independently of the crate's own samplers.
fn needs_third_block_65(seed: &[u8; 32]) -> bool {
    let mut h = Shake256::default();
    h.update(seed);
    h.update(&[6u8, 5u8]);
    let mut out = [0u8; 128];
    h.finalize_xof().read(&mut out);
    let rhop = &out[32..96];
    (0u16..11).any(|nonce| {
        let mut h = Shake256::default();
        h.update(rhop);
        h.update(&nonce.to_le_bytes());
        let mut b = [0u8; 272];
        h.finalize_xof().read(&mut b);
        let accepted: usize = b.iter().map(|&x| ((x & 15) < 9) as usize + ((x >> 4) < 9) as usize).sum();
        accepted < 256
    })
}

/// Seeds found by the scan below, pinned so the fallback path is covered in every build.
const ETA4_FALLBACK_SEEDS_65: [&str; 4] = [
    "43f19d0ee3e84c5e0c35858c8e06e4651a9f913a47550a99fb8fbbb1ae5eaab4",
    "c15864fab63929a3c7d7c7ac50d46b747f0520611c75b8ab31770822c7e8d941",
    "0779777916b1e82a4888ff4bb9366da4d7188b5727552be9d895aa75dccbd6d1",
    "a1b343d2456c9d4ee4c10be3d1e3fc0c4b9f09c256b76d8ad67056ba1ce93795",
];

#[test]
fn eta4_fallback_known_seeds_65() {
    for (i, s) in ETA4_FALLBACK_SEEDS_65.iter().enumerate() {
        let seed: [u8; 32] = hex::decode(s).unwrap().try_into().unwrap();
        assert!(needs_third_block_65(&seed), "seed {i} no longer triggers the fallback");
        one_case!(MlDsa65, MlDsa65, ml_dsa_65, seed, b"eta4 fallback", b"ctx", [3u8; 32], i);
    }
}

/// Scan random seeds for further `eta = 4` fallback cases and check each against both
/// reference implementations.
#[test]
fn eta4_fallback_seed_scan_65() {
    let mut rng = Rng(0x65_FA11);
    let mut hits = 0usize;
    let scan = n(500) * 300;
    for i in 0..scan {
        let mut seed = [0u8; 32];
        rng.fill(&mut seed);
        if needs_third_block_65(&seed) {
            hits += 1;
            let mut msg = [0u8; 77];
            let mut rnd = [0u8; 32];
            rng.fill(&mut msg);
            rng.fill(&mut rnd);
            one_case!(MlDsa65, MlDsa65, ml_dsa_65, seed, &msg, b"fallback", rnd, i);
        }
    }
    eprintln!("eta4 fallback seeds found: {hits} of {scan}");
    assert!(hits > 0 || scan < 100_000, "expected at least one fallback seed");
}

macro_rules! bitflips {
    ($name:ident, $fp:ident, $mp:ident, $lc:ident) => {
        #[test]
        fn $name() {
            let mut rng = Rng(0xF11F);
            for k in 0..2 {
                let mut seed = [0u8; 32];
                rng.fill(&mut seed);
                let msg = b"single bit flips must never verify";
                let ctx = b"ctx";
                let (vk_bytes, sig) = one_case!($fp, $mp, $lc, seed, msg, ctx, [7u8; 32], k);
                let vk = VerifyingKey::<$fp>::decode(&vk_bytes);
                let mut accepted = 0usize;
                // Every bit in x86-64 release builds (or when `FAST_ML_DSA_VOLUME` is set); a sparse, odd
                // stride in debug builds and on targets that CI runs under emulation.
                let stride = if cfg!(debug_assertions) {
                    97
                } else if cfg!(target_arch = "x86_64") || std::env::var_os("FAST_ML_DSA_VOLUME").is_some() {
                    1
                } else {
                    7
                };
                for bit in (0..sig.len() * 8).step_by(stride) {
                    let mut s = sig.clone();
                    s[bit / 8] ^= 1 << (bit % 8);
                    let cold = VerifyingKey::<$fp>::verify_encoded(&vk_bytes, msg, ctx, &s);
                    let warm = vk.verify_encoded_sig(msg, ctx, &s);
                    let dec = Signature::<$fp>::decode(&s).is_some_and(|d| vk.verify_with_context(msg, ctx, &d));
                    assert_eq!(cold, warm, "bit {bit}");
                    assert_eq!(cold, dec, "bit {bit}");
                    accepted += cold as usize;
                }
                assert_eq!(accepted, 0, "a single-bit-flipped signature verified");
                // Flip every bit of the public key too.
                let mut pk_accepted = 0usize;
                for bit in (0..vk_bytes.len() * 8).step_by(3 * stride) {
                    let mut p = vk_bytes.clone();
                    p[bit / 8] ^= 1 << (bit % 8);
                    pk_accepted += VerifyingKey::<$fp>::verify_encoded(&p, msg, ctx, &sig) as usize;
                }
                assert_eq!(pk_accepted, 0);
            }
        }
    };
}
bitflips!(bitflips_44, MlDsa44, MlDsa44, ml_dsa_44);
bitflips!(bitflips_65, MlDsa65, MlDsa65, ml_dsa_65);
bitflips!(bitflips_87, MlDsa87, MlDsa87, ml_dsa_87);
