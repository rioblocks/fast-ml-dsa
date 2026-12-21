//! Dead-stack secret-residue regression tests (N-1).
//!
//! Paints a thread's unused stack with a marker pattern, runs each keygen,
//! import, PKCS#8 decode, signing, and key-encoding operation, drops any
//! returned key/encoding in place via `ManuallyDrop::drop` (never moving it
//! onto the caller's stack), and scans the touched dead stack region for
//! leftover copies of `xi`, `K`, `rho'`, `rho''`, and sampled 16-byte chunks
//! of the secret polynomials (`s1_hat`, `s2_hat`, `t0_hat`) and packed key.
//!
//! Always runs drop-in-place and positive-control canary checks. The
//! dead-stack zero-residue assertions run in optimized (non-debug) builds,
//! since `opt-level = 0` emits unoptimized spill slots outside the scrubbed
//! frames.

#![cfg(all(feature = "zeroize", not(miri)))]

use core::mem::{ManuallyDrop, size_of_val};
use core::ptr;
use fast_ml_dsa::{
    B32, ExpandedSigningKey, Keypair, MlDsa44, MlDsa65, MlDsa87, MlDsaParams, Seed, SigningKey,
};
use shake::{
    Shake256,
    digest::{ExtendableOutput, Update, XofReader},
};
use zeroize::Zeroize;

const STACK_PROBE_BYTES: usize = 448 * 1024;
const THREAD_STACK_BYTES: usize = 2 * 1024 * 1024;
const MARKER: u8 = 0xA5;

#[inline(never)]
fn paint_stack() {
    let mut buf = [MARKER; STACK_PROBE_BYTES];
    // Prevent dead-store elimination of the paint fill.
    for chunk in buf.chunks_mut(64) {
        unsafe {
            ptr::write_volatile(chunk.as_mut_ptr(), MARKER);
        }
    }
    core::hint::black_box(&mut buf);
}

#[inline(never)]
fn find_in_dead_stack(needles: &[(&'static str, Vec<u8>)]) -> Vec<(&'static str, usize, usize)> {
    // Allocate the probe buffer inside a slightly shallower frame? No, allocate it here
    // and DO NOT call any large-stack helper before reading. Use a heap snapshot.
    let buf = core::mem::MaybeUninit::<[u8; STACK_PROBE_BYTES]>::uninit();
    let base = buf.as_ptr() as *const u8;
    // Skip the top 16 KB (this function's own prologue / saved regs) is unnecessary when we
    // scan everything; note Windows __chkstk only reads (or writes 0 to) 1 byte per 4 KB page
    // only on untouched pages — wait, let's scan via raw read_volatile into a Vec.
    let mut snapshot = vec![0u8; STACK_PROBE_BYTES];
    for (i, dst) in snapshot.iter_mut().enumerate() {
        // SAFETY: Reading our own thread's stack frame inside the freshly allocated
        // buffer that overlaps the previously painted dead stack region.
        *dst = unsafe { ptr::read_volatile(base.add(i)) };
    }
    let first_touched = snapshot
        .iter()
        .position(|&b| b != MARKER)
        .unwrap_or(snapshot.len());
    let region = &snapshot[first_touched..];

    let mut hits = Vec::new();
    for (label, needle) in needles {
        if needle.is_empty() || needle.iter().all(|&b| b == 0) {
            continue;
        }
        let mut count = 0usize;
        let mut max_depth = 0usize;
        let mut pos = 0usize;
        while pos + needle.len() <= region.len() {
            if let Some(rel) = region[pos..].windows(needle.len()).position(|w| w == needle.as_slice()) {
                let abs_idx = first_touched + pos + rel;
                let depth_from_top = STACK_PROBE_BYTES - abs_idx;
                if depth_from_top > max_depth {
                    max_depth = depth_from_top;
                }
                count += 1;
                pos += rel + needle.len();
            } else {
                break;
            }
        }
        if count > 0 {
            hits.push((*label, count, max_depth));
        }
    }
    hits
}

/// Derive `rho`, `rho'`, `K` from seed `xi` per FIPS 204 Algorithm 6.
fn derive_seed_parts<P: MlDsaParams>(xi: &Seed) -> ([u8; 32], [u8; 64], [u8; 32]) {
    let mut h = Shake256::default();
    h.update(xi.as_slice());
    h.update(&[P::K as u8]);
    h.update(&[P::L as u8]);
    let mut out = [0u8; 128];
    h.finalize_xof().read(&mut out);
    let mut rho = [0u8; 32];
    let mut rhop = [0u8; 64];
    let mut k = [0u8; 32];
    rho.copy_from_slice(&out[..32]);
    rhop.copy_from_slice(&out[32..96]);
    k.copy_from_slice(&out[96..128]);
    (rho, rhop, k)
}

/// Extract `rho`, `K`, `tr`, and `rho''` plus 24 sampled 16-byte chunks from secret key memory.
///
/// Discovers secret bytes by comparing `ExpandedSigningKey` memory before and after
/// `ManuallyDrop::drop`: bytes that are non-zero before drop and zero after drop, and
/// do not appear in public `rho` or `tr`, belong strictly to `K`, `s1_hat`, `s2_hat`, `t0_hat`.
#[allow(deprecated)]
fn collect_secret_needles<P: MlDsaParams>(
    xi: &Seed,
    msg: &[u8],
    ctx: &[u8],
    rnd: &B32,
) -> Vec<(&'static str, Vec<u8>)> {
    let (rho, rhop, k) = derive_seed_parts::<P>(xi);
    let mut needles = Vec::new();
    needles.push(("xi", xi.as_slice().to_vec()));
    needles.push(("K", k.to_vec()));
    needles.push(("rho'", rhop.to_vec()));

    let mut sk = ManuallyDrop::new(SigningKey::<P>::from_seed(xi));
    let vk = sk.verifying_key();
    let tr = {
        let enc = sk.expanded_key().to_expanded();
        enc.as_slice()[64..128].to_vec()
    };

    // Derive rho'' = SHAKE256(K || rnd || mu) where mu = SHAKE256(tr || 0x00 || len(ctx) || ctx || msg).
    let mut mu_h = Shake256::default();
    mu_h.update(&tr);
    mu_h.update(&[0u8, ctx.len() as u8]);
    mu_h.update(ctx);
    mu_h.update(msg);
    let mut mu = [0u8; 64];
    mu_h.finalize_xof().read(&mut mu);

    let mut rhopp_h = Shake256::default();
    rhopp_h.update(&k);
    rhopp_h.update(rnd.as_slice());
    rhopp_h.update(&mu);
    let mut rhopp = [0u8; 64];
    rhopp_h.finalize_xof().read(&mut rhopp);
    needles.push(("rho''", rhopp.to_vec()));

    // Snapshot ExpandedSigningKey bytes before and after drop_in_place.
    let mut esk_copy = ManuallyDrop::new(sk.expanded_key().clone());
    let esk_len = size_of_val(&*esk_copy);
    let before = unsafe { core::slice::from_raw_parts(&*esk_copy as *const _ as *const u8, esk_len) }.to_vec();
    unsafe { ManuallyDrop::drop(&mut esk_copy) };
    let after = unsafe { core::slice::from_raw_parts(&*esk_copy as *const _ as *const u8, esk_len) }.to_vec();

    // Verify drop_in_place actually wiped K and secret polynomials.
    assert!(
        !before.windows(32).any(|w| w == &k[..]) || !after.windows(32).any(|w| w == &k[..]),
        "K must be wiped by drop_in_place"
    );
    assert!(
        !after.windows(32).any(|w| w == &k[..]),
        "K remained in ExpandedSigningKey after drop_in_place"
    );

    // Collect candidate 16-byte secret chunks from wiped regions (excluding public rho/tr).
    let mut wiped_chunks = Vec::new();
    for off in (0..esk_len.saturating_sub(16)).step_by(16) {
        let b = &before[off..off + 16];
        let a = &after[off..off + 16];
        if b.iter().any(|&x| x != 0)
            && a.iter().all(|&x| x == 0)
            && !rho.windows(16).any(|w| w == b)
            && !tr.windows(16).any(|w| w == b)
            && !k.windows(16).any(|w| w == b)
        {
            wiped_chunks.push(b.to_vec());
        }
    }
    assert!(
        wiped_chunks.len() >= 24,
        "expected >= 24 wiped secret polynomial chunks, got {}",
        wiped_chunks.len()
    );
    let step = (wiped_chunks.len() / 24).max(1);
    for (i, chunk) in wiped_chunks.iter().step_by(step).take(24).enumerate() {
        let label = Box::leak(format!("secret_poly_chunk_{i}").into_boxed_str());
        needles.push((label, chunk.clone()));
    }

    // Also include 8 sampled 16-byte chunks from packed secret polynomials in to_expanded()[128..].
    let mut exp_bytes = sk.expanded_key().to_expanded();
    let poly_bytes = &exp_bytes.as_slice()[128..];
    let pstep = (poly_bytes.len() / 16 / 8).max(1) * 16;
    for i in 0..8 {
        let off = i * pstep;
        if off + 16 <= poly_bytes.len() {
            let chunk = poly_bytes[off..off + 16].to_vec();
            if chunk.iter().any(|&x| x != 0) {
                let label = Box::leak(format!("expanded_poly_chunk_{i}").into_boxed_str());
                needles.push((label, chunk));
            }
        }
    }
    exp_bytes.as_mut_slice().zeroize();

    // Check SigningKey::drop wipes xi as well.
    let sk_len = size_of_val(&*sk);
    unsafe { ManuallyDrop::drop(&mut sk) };
    let sk_after = unsafe { core::slice::from_raw_parts(&*sk as *const _ as *const u8, sk_len) };
    assert!(
        !sk_after.windows(32).any(|w| w == xi.as_slice()),
        "xi remained in SigningKey after drop_in_place"
    );
    assert!(
        !sk_after.windows(32).any(|w| w == &k[..]),
        "K remained in SigningKey after drop_in_place"
    );

    let _ = vk;
    needles
}

fn run_on_fresh_thread<F, R>(f: F) -> R
where
    F: FnOnce() -> R + Send + 'static,
    R: Send + 'static,
{
    std::thread::Builder::new()
        .stack_size(THREAD_STACK_BYTES)
        .spawn(f)
        .expect("spawn stack probe thread")
        .join()
        .expect("stack probe thread panicked")
}

#[test]
fn positive_control_canary_detected() {
    // Run the canary inside a child frame below an 8 KB pad so find_in_dead_stack's
    // own prologue never overwrites it in either debug or release builds.
    #[inline(never)]
    fn write_canary(canary: &[u8; 32]) {
        let mut local = [0u8; 32];
        for (dst, &src) in local.iter_mut().zip(canary.iter()) {
            unsafe { ptr::write_volatile(dst, src) };
        }
        core::hint::black_box(&local);
    }
    #[inline(never)]
    fn leave_canary(canary: &[u8; 32]) {
        let mut pad = [0x55u8; 8192];
        core::hint::black_box(&mut pad);
        write_canary(canary);
        core::hint::black_box(&mut pad);
    }

    let canary = [
        0xDE, 0xAD, 0xBE, 0xEF, 0x13, 0x37, 0xCA, 0xFE, 0x01, 0x23, 0x45, 0x67, 0x89, 0xAB, 0xCD,
        0xEF, 0xFE, 0xDC, 0xBA, 0x98, 0x76, 0x54, 0x32, 0x10, 0x55, 0xAA, 0x5A, 0xA5, 0x42, 0x24,
        0x99, 0x66,
    ];
    let needles = vec![("canary", canary.to_vec())];
    let hits = run_on_fresh_thread(move || {
        paint_stack();
        leave_canary(&canary);
        find_in_dead_stack(&needles)
    });
    assert!(
        !hits.is_empty(),
        "positive control failed: dead-stack scanner did not detect unwiped canary"
    );
}

#[cfg(not(debug_assertions))]
fn assert_no_residue(
    op_name: &str,
    needles: Vec<(&'static str, Vec<u8>)>,
    op: impl FnOnce() + Send + 'static,
    failures: &mut Vec<String>,
) {
    let hits = run_on_fresh_thread(move || {
        paint_stack();
        op();
        find_in_dead_stack(&needles)
    });
    if !hits.is_empty() {
        let max_depth = hits.iter().map(|h| h.2).max().unwrap_or(0);
        let summary: Vec<_> = hits.iter().map(|(l, c, d)| format!("{l}x{c}@{d}")).collect();
        eprintln!("[RESIDUE] {op_name}: {} needle(s), max_depth={max_depth}B: {:?}", hits.len(), summary);
        failures.push(format!("{op_name}: max_depth={max_depth}B ({} needles)", hits.len()));
    } else {
        eprintln!("[CLEAN]   {op_name}");
    }
}

#[cfg(debug_assertions)]
fn assert_no_residue(
    _op_name: &str,
    _needles: Vec<(&'static str, Vec<u8>)>,
    op: impl FnOnce() + Send + 'static,
    _failures: &mut Vec<String>,
) {
    // Still execute every path in debug builds to verify no panics/UB.
    run_on_fresh_thread(op);
}

macro_rules! residue_suite {
    ($mod_name:ident, $params:ty, $label:expr) => {
        mod $mod_name {
            use super::*;

            #[test]
            #[allow(deprecated)]
            fn no_dead_stack_secret_residue() {
                let xi = Seed::from([
                    0x31, 0x41, 0x59, 0x26, 0x53, 0x58, 0x97, 0x93, 0x23, 0x84, 0x62, 0x64, 0x33,
                    0x83, 0x27, 0x95, 0x02, 0x88, 0x41, 0x97, 0x16, 0x93, 0x99, 0x37, 0x51, 0x05,
                    0x82, 0x09, 0x74, 0x94, 0x45, 0x92,
                ]);
                let msg = b"zeroize stack residue test message";
                let ctx = b"audit-r2";
                let rnd = B32::from([0x7Cu8; 32]);

                let needles = collect_secret_needles::<$params>(&xi, msg, ctx, &rnd);
                let mut failures = Vec::new();

                // Precompute encoded expanded key and bad expanded key on main thread.
                let sk_main = SigningKey::<$params>::from_seed(&xi);
                let exp_enc = sk_main.expanded_key().to_expanded();
                let mut bad_exp_enc = exp_enc.clone();
                // Corrupt first s1 byte (for both eta=2 and eta=4, 0xFF exceeds eta).
                bad_exp_enc.as_mut_slice()[128] = 0xFF;

                // 1. SigningKey::from_seed
                let n = needles.clone();
                assert_no_residue(concat!($label, "::SigningKey::from_seed"), n, move || {
                    let mut sk = ManuallyDrop::new(SigningKey::<$params>::from_seed(&xi));
                    core::hint::black_box(&*sk);
                    unsafe { ManuallyDrop::drop(&mut sk) };
                }, &mut failures);

                // 2. ExpandedSigningKey::from_seed
                let n = needles.clone();
                assert_no_residue(concat!($label, "::ExpandedSigningKey::from_seed"), n, move || {
                    let mut esk = ManuallyDrop::new(ExpandedSigningKey::<$params>::from_seed(&xi));
                    core::hint::black_box(&*esk);
                    unsafe { ManuallyDrop::drop(&mut esk) };
                }, &mut failures);

                // 3. ExpandedSigningKey::try_from_expanded (valid)
                let n = needles.clone();
                let enc = exp_enc.clone();
                assert_no_residue(concat!($label, "::try_from_expanded(Ok)"), n, move || {
                    let mut res = ManuallyDrop::new(
                        ExpandedSigningKey::<$params>::try_from_expanded(&enc),
                    );
                    assert!(res.is_ok());
                    core::hint::black_box(&*res);
                    unsafe { ManuallyDrop::drop(&mut res) };
                }, &mut failures);

                // 4. ExpandedSigningKey::try_from_expanded (malformed Err)
                let n = needles.clone();
                let bad = bad_exp_enc;
                assert_no_residue(concat!($label, "::try_from_expanded(Err)"), n, move || {
                    assert!(ExpandedSigningKey::<$params>::try_from_expanded(&bad).is_err());
                }, &mut failures);

                // 5. ExpandedSigningKey::from_expanded
                let n = needles.clone();
                let enc = exp_enc;
                assert_no_residue(concat!($label, "::from_expanded"), n, move || {
                    let mut esk = ManuallyDrop::new(ExpandedSigningKey::<$params>::from_expanded(&enc));
                    core::hint::black_box(&*esk);
                    unsafe { ManuallyDrop::drop(&mut esk) };
                }, &mut failures);

                // 6. SigningKey::generate_keypair_encoded
                let n = needles.clone();
                assert_no_residue(concat!($label, "::generate_keypair_encoded"), n, move || {
                    let (pk, mut sk_bytes) = SigningKey::<$params>::generate_keypair_encoded(&xi);
                    core::hint::black_box(&pk);
                    core::hint::black_box(&sk_bytes);
                    sk_bytes.as_mut_slice().zeroize();
                }, &mut failures);

                // 7. SigningKey::sign_from_seed
                let n = needles.clone();
                assert_no_residue(concat!($label, "::sign_from_seed"), n, move || {
                    let sig = SigningKey::<$params>::sign_from_seed(&xi, msg, ctx, &rnd).unwrap();
                    core::hint::black_box(&sig);
                }, &mut failures);

                // 8. ExpandedSigningKey::to_expanded
                let n = needles.clone();
                let esk_for_exp = sk_main.expanded_key().clone();
                assert_no_residue(concat!($label, "::to_expanded"), n, move || {
                    let mut out = esk_for_exp.to_expanded();
                    core::hint::black_box(&out);
                    out.as_mut_slice().zeroize();
                }, &mut failures);

                // 9. sign_deterministic
                let n = needles.clone();
                let esk_for_det = sk_main.expanded_key().clone();
                assert_no_residue(concat!($label, "::sign_deterministic"), n, move || {
                    let sig = esk_for_det.sign_deterministic(msg, ctx).unwrap();
                    core::hint::black_box(&sig);
                }, &mut failures);

                // 10. sign_internal
                let n = needles.clone();
                let esk_for_int = sk_main.expanded_key().clone();
                assert_no_residue(concat!($label, "::sign_internal"), n, move || {
                    let sig = esk_for_int.sign_internal(&[msg], &rnd);
                    core::hint::black_box(&sig);
                }, &mut failures);

                // 11. verifying_key (from SigningKey and ExpandedSigningKey)
                let n = needles.clone();
                let esk_for_vk = sk_main.expanded_key().clone();
                assert_no_residue(concat!($label, "::ExpandedSigningKey::verifying_key"), n, move || {
                    let vk = esk_for_vk.verifying_key();
                    core::hint::black_box(&vk);
                }, &mut failures);

                // 12. PKCS#8 decode (SigningKey & ExpandedSigningKey)
                #[cfg(all(feature = "pkcs8", feature = "alloc"))]
                {
                    use pkcs8::{DecodePrivateKey, EncodePrivateKey};
                    let der = sk_main.to_pkcs8_der().expect("to_pkcs8_der");
                    let der_bytes = der.as_bytes().to_vec();

                    let n = needles.clone();
                    let db = der_bytes.clone();
                    assert_no_residue(concat!($label, "::SigningKey::from_pkcs8_der"), n, move || {
                        let mut res = ManuallyDrop::new(SigningKey::<$params>::from_pkcs8_der(&db));
                        assert!(res.is_ok());
                        core::hint::black_box(&*res);
                        unsafe { ManuallyDrop::drop(&mut res) };
                    }, &mut failures);

                    let n = needles.clone();
                    let db = der_bytes;
                    assert_no_residue(concat!($label, "::ExpandedSigningKey::from_pkcs8_der"), n, move || {
                        let mut res = ManuallyDrop::new(ExpandedSigningKey::<$params>::from_pkcs8_der(&db));
                        assert!(res.is_ok());
                        core::hint::black_box(&*res);
                        unsafe { ManuallyDrop::drop(&mut res) };
                    }, &mut failures);
                }

                // 13. to_seed & to_pkcs8_der
                let n = needles.clone();
                let sk_for_seed = sk_main.clone();
                assert_no_residue(concat!($label, "::to_seed"), n, move || {
                    let mut s = sk_for_seed.to_seed();
                    core::hint::black_box(&s);
                    s.as_mut_slice().zeroize();
                }, &mut failures);

                #[cfg(all(feature = "pkcs8", feature = "alloc"))]
                {
                    use pkcs8::EncodePrivateKey;
                    let n = needles;
                    let sk_for_der = sk_main;
                    assert_no_residue(concat!($label, "::to_pkcs8_der"), n, move || {
                        let doc = sk_for_der.to_pkcs8_der().expect("to_pkcs8_der");
                        core::hint::black_box(&doc);
                    }, &mut failures);
                }

                assert!(failures.is_empty(), "secret residue failures:\n{}", failures.join("\n"));
            }
        }
    };
}

residue_suite!(mldsa44, MlDsa44, "MlDsa44");
residue_suite!(mldsa65, MlDsa65, "MlDsa65");
residue_suite!(mldsa87, MlDsa87, "MlDsa87");
