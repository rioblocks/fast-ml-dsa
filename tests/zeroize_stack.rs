//! Full-density dead-stack secret-residue regression tests (N-1, R3-1, R3-2, R3-5, PP-4).
//!
//! Paints a fresh thread's unused stack with a marker pattern, runs each keygen,
//! import, PKCS#8 decode, signing, cloning, and key-encoding operation in a frame
//! of its own (so the caller-side frame the library returns into is dead stack too
//! and gets scanned), keeps all heap-held inputs and outputs in an `arg` owned
//! outside `run_in_own_frame` (dropped only *after* `copy_dead_stack` so no
//! allocator/`Drop` frame overwrites the top of the library callee's dead stack),
//! drops returned keys/results lexically in place, and scans the touched dead
//! stack region via a tiny-frame pointer copy (avoiding large-frame stack probes
//! that overwrite dead stack bytes on x86-64 Linux).
//!
//! Searches for `xi`, `K`, `rho'`, `rho''`, `rho''_det`, `rho''_internal`, `rnd`,
//! **every** non-zero wiped 16-byte chunk of `ExpandedSigningKey` (`s1_hat`, `s2_hat`,
//! `t0_hat`), **every** non-zero 16-byte chunk of packed `to_expanded()[128..]`, and
//! the signing masks `y` — both as `i32` coefficients (16-byte chunks) and as full
//! 5-block raw `ExpandMask` output (both 16-byte and 8-byte chunks). A leaked `y`
//! gives up `s1`, because the published signature contains `z = y + c * s1`.
//!
//! Always runs drop-in-place and positive-control canary checks. The
//! dead-stack zero-residue assertions run in optimized (non-debug) builds,
//! since `opt-level = 0` leaves whole key copies in unoptimized frames.

#![cfg(all(feature = "zeroize", not(miri)))]

use core::mem::{ManuallyDrop, size_of_val};
use core::ptr;
use fast_ml_dsa::{
    B32, EncodedVerifyingKey, ExpandedSigningKey, ExpandedSigningKeyBytes, Keypair, MlDsa44,
    MlDsa65, MlDsa87, MlDsaParams, Seed, SigningKey,
};
use shake::{
    Shake256,
    digest::{ExtendableOutput, Update, XofReader},
};
use std::collections::HashSet;
use std::sync::Arc;
use zeroize::Zeroize;

const STACK_PROBE_BYTES: usize = 448 * 1024;
const THREAD_STACK_BYTES: usize = 2 * 1024 * 1024;
const MARKER: u8 = 0xA5;

/// Deterministic fixed-byte RNG for testing `try_generate_from_rng` and `sign_randomized`.
#[cfg(feature = "rand_core")]
struct FixedRng {
    bytes: [u8; 32],
    pos: usize,
}

#[cfg(feature = "rand_core")]
impl FixedRng {
    fn new(bytes: [u8; 32]) -> Self {
        Self { bytes, pos: 0 }
    }
}

#[cfg(feature = "rand_core")]
impl signature::rand_core::TryRng for FixedRng {
    type Error = core::convert::Infallible;

    fn try_next_u32(&mut self) -> Result<u32, Self::Error> {
        let mut buf = [0u8; 4];
        self.try_fill_bytes(&mut buf)?;
        Ok(u32::from_le_bytes(buf))
    }

    fn try_next_u64(&mut self) -> Result<u64, Self::Error> {
        let mut buf = [0u8; 8];
        self.try_fill_bytes(&mut buf)?;
        Ok(u64::from_le_bytes(buf))
    }

    fn try_fill_bytes(&mut self, dest: &mut [u8]) -> Result<(), Self::Error> {
        for b in dest.iter_mut() {
            *b = self.bytes[self.pos % self.bytes.len()];
            self.pos += 1;
        }
        Ok(())
    }
}

#[cfg(feature = "rand_core")]
impl signature::rand_core::TryCryptoRng for FixedRng {}

/// Non-ZST error matching the layout overhead of `getrandom::Error` (`NonZeroU32`).
#[cfg(feature = "rand_core")]
#[derive(Debug)]
struct DummyRngError(#[allow(dead_code)] u32);

#[cfg(feature = "rand_core")]
impl core::fmt::Display for DummyRngError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "dummy rng error {}", self.0)
    }
}

#[cfg(feature = "rand_core")]
impl core::error::Error for DummyRngError {}

/// Deterministic fixed-byte RNG with a non-ZST error type for `try_generate_from_rng`.
#[cfg(feature = "rand_core")]
struct FallibleFixedRng {
    bytes: [u8; 32],
    pos: usize,
}

#[cfg(feature = "rand_core")]
impl FallibleFixedRng {
    fn new(bytes: [u8; 32]) -> Self {
        Self { bytes, pos: 0 }
    }
}

#[cfg(feature = "rand_core")]
impl signature::rand_core::TryRng for FallibleFixedRng {
    type Error = DummyRngError;

    fn try_next_u32(&mut self) -> Result<u32, Self::Error> {
        let mut buf = [0u8; 4];
        self.try_fill_bytes(&mut buf)?;
        Ok(u32::from_le_bytes(buf))
    }

    fn try_next_u64(&mut self) -> Result<u64, Self::Error> {
        let mut buf = [0u8; 8];
        self.try_fill_bytes(&mut buf)?;
        Ok(u64::from_le_bytes(buf))
    }

    fn try_fill_bytes(&mut self, dest: &mut [u8]) -> Result<(), Self::Error> {
        for b in dest.iter_mut() {
            *b = self.bytes[self.pos % self.bytes.len()];
            self.pos += 1;
        }
        Ok(())
    }
}

#[cfg(feature = "rand_core")]
impl signature::rand_core::TryCryptoRng for FallibleFixedRng {}

#[derive(Clone)]
struct NeedleSet {
    named: Vec<(&'static str, Vec<u8>)>,
    chunks16: HashSet<[u8; 16]>,
    prefix2: Box<[bool; 65536]>,
    chunks8: HashSet<[u8; 8]>,
    prefix20_8: Box<[u64; 16384]>,
}

impl NeedleSet {
    fn new() -> Self {
        Self {
            named: Vec::new(),
            chunks16: HashSet::new(),
            prefix2: Box::new([false; 65536]),
            chunks8: HashSet::new(),
            prefix20_8: Box::new([0u64; 16384]),
        }
    }

    fn push_named(&mut self, label: &'static str, bytes: Vec<u8>) {
        if !bytes.is_empty() && bytes.iter().any(|&b| b != 0) {
            self.named.push((label, bytes));
        }
    }

    fn push_chunk16(&mut self, chunk: [u8; 16]) {
        if chunk.iter().any(|&b| b != 0) {
            let pfx = u16::from_le_bytes([chunk[0], chunk[1]]) as usize;
            self.prefix2[pfx] = true;
            self.chunks16.insert(chunk);
        }
    }

    fn push_chunk8(&mut self, chunk: [u8; 8]) {
        if chunk.iter().any(|&b| b != chunk[0]) {
            let pfx = (u32::from_le_bytes([chunk[0], chunk[1], chunk[2], 0]) & 0xF_FFFF) as usize;
            self.prefix20_8[pfx >> 6] |= 1u64 << (pfx & 63);
            self.chunks8.insert(chunk);
        }
    }
}

/// Paints `STACK_PROBE_BYTES` of unused stack with `MARKER` and returns the base (lowest)
/// address of the painted region.
#[inline(never)]
fn paint_stack() -> usize {
    let mut buf = [MARKER; STACK_PROBE_BYTES];
    for chunk in buf.chunks_mut(64) {
        // SAFETY: Writing inside our own local stack buffer to prevent DSE.
        unsafe {
            ptr::write_volatile(chunk.as_mut_ptr(), MARKER);
        }
    }
    let addr = buf.as_ptr() as usize;
    core::hint::black_box(&mut buf);
    addr
}

/// Copies `[base_addr .. min(sp - 64, base_addr + snapshot.len()))` into a heap-backed
/// `snapshot` without allocating a large local stack frame (preventing stack probes from
/// overwriting dead stack bytes on x86-64 Linux).
#[inline(never)]
fn copy_dead_stack(base_addr: usize, snapshot: &mut [u8]) -> usize {
    let sp_anchor: u8 = 0;
    let sp = (&sp_anchor as *const u8) as usize;
    core::hint::black_box(&sp_anchor);
    let max_end = base_addr.saturating_add(snapshot.len());
    let end = sp.saturating_sub(64).min(max_end);
    if end <= base_addr {
        return 0;
    }
    let len = end - base_addr;
    let src = base_addr as *const u8;
    for (i, dst) in snapshot[..len].iter_mut().enumerate() {
        // SAFETY: `[base_addr, end)` lies strictly within the thread's committed stack
        // region painted by `paint_stack` and below this function's active frame.
        *dst = unsafe { ptr::read_volatile(src.add(i)) };
    }
    len
}

fn scan_region(region: &[u8], needles: &NeedleSet) -> Vec<(&'static str, usize)> {
    let first_touched = region
        .iter()
        .position(|&b| b != MARKER)
        .unwrap_or(region.len());
    let touched = &region[first_touched..];

    let mut hits = Vec::new();
    for (label, needle) in &needles.named {
        let mut count = 0usize;
        let mut pos = 0usize;
        while pos + needle.len() <= touched.len() {
            if let Some(rel) = touched[pos..]
                .windows(needle.len())
                .position(|w| w == needle.as_slice())
            {
                count += 1;
                pos += rel + needle.len();
            } else {
                break;
            }
        }
        if count > 0 {
            hits.push((*label, count));
        }
    }

    if !needles.chunks16.is_empty() && touched.len() >= 16 {
        let mut chunk_hits = 0usize;
        let mut i = 0usize;
        while i + 16 <= touched.len() {
            let pfx = u16::from_le_bytes([touched[i], touched[i + 1]]) as usize;
            if needles.prefix2[pfx] {
                let mut arr = [0u8; 16];
                arr.copy_from_slice(&touched[i..i + 16]);
                if needles.chunks16.contains(&arr) {
                    chunk_hits += 1;
                    i += 16;
                    continue;
                }
            }
            i += 1;
        }
        if chunk_hits > 0 {
            hits.push(("secret_16b_chunks", chunk_hits));
        }
    }

    if !needles.chunks8.is_empty() && touched.len() >= 8 {
        let mut chunk8_hits = 0usize;
        let mut i = 0usize;
        while i + 8 <= touched.len() {
            let pfx =
                (u32::from_le_bytes([touched[i], touched[i + 1], touched[i + 2], 0]) & 0xF_FFFF)
                    as usize;
            if (needles.prefix20_8[pfx >> 6] & (1u64 << (pfx & 63))) != 0 {
                let mut arr = [0u8; 8];
                arr.copy_from_slice(&touched[i..i + 8]);
                if needles.chunks8.contains(&arr) {
                    chunk8_hits += 1;
                    i += 8;
                    continue;
                }
            }
            i += 1;
        }
        if chunk8_hits > 0 {
            hits.push(("mask_8b_chunks", chunk8_hits));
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

/// Signing attempts whose masks are searched for. Each attempt succeeds with probability
/// of at least about 0.2, and the inputs are fixed, so the last one is always covered.
#[cfg(not(debug_assertions))]
const MASK_ATTEMPTS: u16 = 100;
#[cfg(debug_assertions)]
const MASK_ATTEMPTS: u16 = 4;

/// Add every 8-byte and 16-byte chunk of the full 5-block raw `ExpandMask` SHAKE256 output
/// and every 16-byte chunk of the unpacked `y` coefficients (`i32`) derived from `rhopp`.
fn push_mask_needles<P: MlDsaParams>(needles: &mut NeedleSet, rhopp: &[u8; 64]) {
    let bits = P::GAMMA1.trailing_zeros() as usize + 1;
    let mut raw = [0u8; 5 * 136];
    for nonce in 0..MASK_ATTEMPTS * P::L as u16 {
        let mut h = Shake256::default();
        h.update(rhopp);
        h.update(&nonce.to_le_bytes());
        h.finalize_xof().read(&mut raw);
        for chunk in raw.chunks_exact(8) {
            needles.push_chunk8(chunk.try_into().unwrap());
        }
        for chunk in raw.chunks_exact(16) {
            needles.push_chunk16(chunk.try_into().unwrap());
        }
        let mut y = Vec::with_capacity(1024);
        for i in 0..256 {
            let t = (0..bits).fold(0i32, |t, b| {
                let pos = i * bits + b;
                t | (i32::from((raw[pos / 8] >> (pos % 8)) & 1) << b)
            });
            y.extend_from_slice(&(P::GAMMA1 - t).to_le_bytes());
        }
        for chunk in y.chunks_exact(16) {
            needles.push_chunk16(chunk.try_into().unwrap());
        }
    }
}

/// Collect `xi`, `K`, `rho'`, `rho''`, `rho''_det`, `rho''_internal`, `rnd`, every non-zero
/// wiped 16-byte chunk of `ExpandedSigningKey`, every non-zero 16-byte chunk of packed
/// `to_expanded()[128..]`, and the signing masks `y` (16-byte and 8-byte raw `ExpandMask`).
#[allow(deprecated)]
fn collect_secret_needles<P: MlDsaParams>(
    xi: &Seed,
    msg: &[u8],
    ctx: &[u8],
    rnd: &B32,
) -> NeedleSet {
    let (rho, rhop, k) = derive_seed_parts::<P>(xi);
    let mut needles = NeedleSet::new();
    needles.push_named("xi", xi.as_slice().to_vec());
    needles.push_named("K", k.to_vec());
    needles.push_named("rho'", rhop.to_vec());
    needles.push_named("rnd", rnd.as_slice().to_vec());

    let mut sk = ManuallyDrop::new(SigningKey::<P>::from_seed(xi));
    let vk = sk.verifying_key();
    let tr = {
        let enc = sk.expanded_key().to_expanded();
        enc.as_slice()[64..128].to_vec()
    };

    // Derive rho'' = SHAKE256(K || rnd || mu).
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
    needles.push_named("rho''", rhopp.to_vec());

    // Also include deterministic rho'' (rnd = 0).
    let mut rhopp_det_h = Shake256::default();
    rhopp_det_h.update(&k);
    rhopp_det_h.update(&[0u8; 32]);
    rhopp_det_h.update(&mu);
    let mut rhopp_det = [0u8; 64];
    rhopp_det_h.finalize_xof().read(&mut rhopp_det);
    needles.push_named("rho''_det", rhopp_det.to_vec());

    // `sign_internal(&[msg], rnd)` hashes `msg` without the context prefix.
    let mut mu_int_h = Shake256::default();
    mu_int_h.update(&tr);
    mu_int_h.update(msg);
    let mut mu_int = [0u8; 64];
    mu_int_h.finalize_xof().read(&mut mu_int);
    let mut rhopp_int_h = Shake256::default();
    rhopp_int_h.update(&k);
    rhopp_int_h.update(rnd.as_slice());
    rhopp_int_h.update(&mu_int);
    let mut rhopp_int = [0u8; 64];
    rhopp_int_h.finalize_xof().read(&mut rhopp_int);
    needles.push_named("rho''_internal", rhopp_int.to_vec());

    for r in [&rhopp, &rhopp_det, &rhopp_int] {
        push_mask_needles::<P>(&mut needles, r);
    }

    // Snapshot ExpandedSigningKey bytes before and after drop_in_place.
    let mut esk_copy = ManuallyDrop::new(sk.expanded_key().clone());
    let esk_len = size_of_val(&*esk_copy);
    let before =
        unsafe { core::slice::from_raw_parts(&*esk_copy as *const _ as *const u8, esk_len) }
            .to_vec();
    unsafe { ManuallyDrop::drop(&mut esk_copy) };
    let after =
        unsafe { core::slice::from_raw_parts(&*esk_copy as *const _ as *const u8, esk_len) }
            .to_vec();

    assert!(
        !after.windows(32).any(|w| w == &k[..]),
        "K remained in ExpandedSigningKey after drop_in_place"
    );

    // Collect EVERY non-zero wiped 16-byte chunk (excluding public rho/tr and K).
    let mut secret_count = 0usize;
    for off in (0..esk_len.saturating_sub(16)).step_by(16) {
        let b = &before[off..off + 16];
        let a = &after[off..off + 16];
        if b.iter().any(|&x| x != 0)
            && a.iter().all(|&x| x == 0)
            && !rho.windows(16).any(|w| w == b)
            && !tr.windows(16).any(|w| w == b)
            && !k.windows(16).any(|w| w == b)
        {
            let mut arr = [0u8; 16];
            arr.copy_from_slice(b);
            needles.push_chunk16(arr);
            secret_count += 1;
        }
    }
    assert!(
        secret_count >= 500,
        "expected full-density secret chunks (>= 500), got {secret_count}"
    );

    // Collect EVERY non-zero 16-byte chunk from packed secret polynomials in to_expanded()[128..].
    let mut exp_bytes = sk.expanded_key().to_expanded();
    for chunk in exp_bytes.as_slice()[128..].chunks_exact(16) {
        let mut arr = [0u8; 16];
        arr.copy_from_slice(chunk);
        needles.push_chunk16(arr);
    }
    exp_bytes.as_mut_slice().zeroize();

    // Check SigningKey::drop wipes xi and K as well.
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
    // Write two consecutive copies of the 32-byte canary (64 bytes total) inside a
    // padded child frame, and scan with the lossless tiny-frame pointer copier.
    #[inline(never)]
    fn write_canary(canary: &[u8; 32]) {
        let mut local = [0u8; 64];
        for (i, dst) in local.iter_mut().enumerate() {
            unsafe { ptr::write_volatile(dst, canary[i % 32]) };
        }
        core::hint::black_box(&local);
    }
    #[inline(never)]
    fn leave_canary(canary: &[u8; 32]) {
        let mut pad = [0x55u8; 6000];
        core::hint::black_box(&mut pad);
        write_canary(canary);
        core::hint::black_box(&mut pad);
    }

    let canary = [
        0xDE, 0xAD, 0xBE, 0xEF, 0x13, 0x37, 0xCA, 0xFE, 0x01, 0x23, 0x45, 0x67, 0x89, 0xAB, 0xCD,
        0xEF, 0xFE, 0xDC, 0xBA, 0x98, 0x76, 0x54, 0x32, 0x10, 0x55, 0xAA, 0x5A, 0xA5, 0x42, 0x24,
        0x99, 0x66,
    ];
    let mut needles = NeedleSet::new();
    needles.push_named("canary", canary.to_vec());
    let hits = run_on_fresh_thread(move || {
        let mut snapshot = vec![0u8; STACK_PROBE_BYTES];
        let base = paint_stack();
        leave_canary(&canary);
        let len = copy_dead_stack(base, &mut snapshot);
        scan_region(&snapshot[..len], &needles)
    });
    assert!(
        !hits.is_empty(),
        "positive control failed: dead-stack scanner did not detect unwiped canary"
    );
}

/// Runs `op` in a frame of its own, a little below the caller, so that the frame the
/// library returns into is dead stack by the time the scanner runs. The padding keeps
/// that frame clear of the scanner's own small frame. Heap-held inputs and outputs
/// live in `arg`, which is owned outside `run_in_own_frame` and dropped only *after*
/// `copy_dead_stack` finishes — preventing `Drop`/allocator frames from overwriting
/// the top of the library callee's dead stack before scanning.
#[cfg(not(debug_assertions))]
#[inline(never)]
fn run_in_own_frame<A>(arg: &mut A, op: impl FnOnce(&mut A)) {
    #[inline(never)]
    fn inner<A>(arg: &mut A, op: impl FnOnce(&mut A)) {
        op(arg);
    }
    let mut pad = [0u8; 512];
    core::hint::black_box(&mut pad);
    inner(arg, op);
    core::hint::black_box(&mut pad);
}

/// A secret left in the operation's own frame (the library's caller) must be visible too.
#[cfg(not(debug_assertions))]
#[test]
fn positive_control_caller_frame_canary_detected() {
    let canary = [
        0x0F, 0x1E, 0x2D, 0x3C, 0x4B, 0x5A, 0x69, 0x78, 0x87, 0x96, 0xA5, 0xB4, 0xC3, 0xD2, 0xE1,
        0xF0, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xAA, 0xBB, 0xCC, 0xDD, 0xEE,
        0xFF, 0x01,
    ];
    let mut needles = NeedleSet::new();
    needles.push_named("canary", canary.to_vec());
    let mut failures = Vec::new();
    assert_no_residue(
        "positive control (canary in the operation's own frame)",
        Arc::new(needles),
        Box::new(canary),
        |boxed| {
            let mut local = [0u8; 64];
            for (i, dst) in local.iter_mut().enumerate() {
                unsafe { ptr::write_volatile(dst, boxed[i % 32]) };
            }
            core::hint::black_box(&local);
        },
        &mut failures,
    );
    assert!(
        !failures.is_empty(),
        "positive control failed: a canary left in the operation's own frame was not detected"
    );
}

/// A secret left at the very top of an unpadded callee frame must not be clobbered
/// before `copy_dead_stack` scans it (guards against teardown/allocator frames running
/// inside `inner` after the library returns).
#[cfg(not(debug_assertions))]
#[test]
fn positive_control_callee_top_canary_detected() {
    #[inline(never)]
    fn write_callee_canary(canary: &[u8; 32]) {
        let mut local = [0u8; 64];
        for (i, dst) in local.iter_mut().enumerate() {
            unsafe { ptr::write_volatile(dst, canary[i % 32]) };
        }
        core::hint::black_box(&local);
    }

    let canary = [
        0xA1, 0xB2, 0xC3, 0xD4, 0xE5, 0xF6, 0x07, 0x18, 0x29, 0x3A, 0x4B, 0x5C, 0x6D, 0x7E, 0x8F,
        0x90, 0x19, 0x28, 0x37, 0x46, 0x55, 0x64, 0x73, 0x82, 0x91, 0xA0, 0xBF, 0xCE, 0xDD, 0xEC,
        0xFB, 0x0A,
    ];
    let mut needles = NeedleSet::new();
    needles.push_named("canary", canary.to_vec());
    let mut failures = Vec::new();
    assert_no_residue(
        "positive control (canary at top of unpadded callee frame)",
        Arc::new(needles),
        Box::new(canary),
        |boxed| {
            write_callee_canary(boxed);
        },
        &mut failures,
    );
    assert!(
        !failures.is_empty(),
        "positive control failed: a canary at the top of an unpadded callee frame was not detected"
    );
}

#[cfg(not(debug_assertions))]
fn assert_no_residue<A: Send + 'static>(
    op_name: &str,
    needles: Arc<NeedleSet>,
    mut arg: A,
    op: impl FnOnce(&mut A) + Send + 'static,
    failures: &mut Vec<String>,
) {
    let hits = run_on_fresh_thread(move || {
        let mut snapshot = vec![0u8; STACK_PROBE_BYTES];
        let base = paint_stack();
        run_in_own_frame(&mut arg, op);
        let len = copy_dead_stack(base, &mut snapshot);
        // Drop heap-held inputs/outputs only AFTER scanning the dead stack, so
        // allocator/Drop frames never overwrite the top of the library callee's dead stack.
        drop(arg);
        scan_region(&snapshot[..len], &needles)
    });
    if !hits.is_empty() {
        eprintln!("[RESIDUE] {op_name}: {hits:?}");
        failures.push(format!("{op_name}: {hits:?}"));
    } else {
        eprintln!("[CLEAN]   {op_name}");
    }
}

#[cfg(debug_assertions)]
fn assert_no_residue<A: Send + 'static>(
    _op_name: &str,
    _needles: Arc<NeedleSet>,
    mut arg: A,
    op: impl FnOnce(&mut A) + Send + 'static,
    _failures: &mut Vec<String>,
) {
    // Still execute every path in debug builds to verify no panics/UB.
    run_on_fresh_thread(move || {
        op(&mut arg);
        drop(arg);
    });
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
                #[cfg(feature = "rand_core")]
                let xi_bytes: [u8; 32] = xi.into();
                // Closures receive secrets through `arg`, never by value.
                let xi_heap = Arc::new(xi);
                let msg = b"zeroize stack residue test message";
                let ctx = b"audit-r3";
                let rnd = B32::from([
                    0x7C, 0x13, 0x5A, 0x9E, 0x24, 0x68, 0xAC, 0xF0, 0x11, 0x33, 0x55, 0x77, 0x99,
                    0xBB, 0xDD, 0xEE, 0x42, 0x84, 0xC6, 0x08, 0x2B, 0x6D, 0xAF, 0xE1, 0x35, 0x79,
                    0xBD, 0xF1, 0x0E, 0x4C, 0x8A, 0xC8,
                ]);
                #[cfg(feature = "rand_core")]
                let rnd_bytes: [u8; 32] = rnd.into();
                let rnd_heap = Arc::new(rnd);

                let needles = Arc::new(collect_secret_needles::<$params>(&xi, msg, ctx, &rnd));
                let mut failures = Vec::new();

                // Keep reference keys boxed so moving them into probe threads never places
                // a copy on the measured thread stack.
                let sk_main = Box::new(SigningKey::<$params>::from_seed(&xi));
                let exp_enc = Box::new(sk_main.expanded_key().to_expanded());
                let mut bad_exp_enc = exp_enc.clone();
                bad_exp_enc.as_mut_slice()[128] = 0xFF;

                // 1. SigningKey::from_seed
                assert_no_residue(
                    concat!($label, "::SigningKey::from_seed"),
                    Arc::clone(&needles),
                    Arc::clone(&xi_heap),
                    move |xi_h| {
                        let sk = SigningKey::<$params>::from_seed(xi_h);
                        core::hint::black_box(&sk);
                    },
                    &mut failures,
                );

                // 2. ExpandedSigningKey::from_seed
                assert_no_residue(
                    concat!($label, "::ExpandedSigningKey::from_seed"),
                    Arc::clone(&needles),
                    Arc::clone(&xi_heap),
                    move |xi_h| {
                        let esk = ExpandedSigningKey::<$params>::from_seed(xi_h);
                        core::hint::black_box(&esk);
                    },
                    &mut failures,
                );

                // 3. SigningKey::try_generate_from_rng (ZST Error = Infallible)
                #[cfg(feature = "rand_core")]
                {
                    assert_no_residue(
                        concat!($label, "::SigningKey::try_generate_from_rng"),
                        Arc::clone(&needles),
                        Box::new(FixedRng::new(xi_bytes)),
                        move |rng| {
                            use fast_ml_dsa::Generate;
                            let res = SigningKey::<$params>::try_generate_from_rng(&mut **rng);
                            assert!(res.is_ok());
                            core::hint::black_box(&res);
                        },
                        &mut failures,
                    );

                    // 3b. SigningKey::try_generate_from_rng (non-ZST Error matching getrandom::Error)
                    assert_no_residue(
                        concat!($label, "::SigningKey::try_generate_from_rng(non-ZST Err)"),
                        Arc::clone(&needles),
                        Box::new(FallibleFixedRng::new(xi_bytes)),
                        move |rng| {
                            use fast_ml_dsa::Generate;
                            let res = SigningKey::<$params>::try_generate_from_rng(&mut **rng);
                            assert!(res.is_ok());
                            core::hint::black_box(&res);
                        },
                        &mut failures,
                    );
                }

                // 4. ExpandedSigningKey::try_from_expanded (valid)
                assert_no_residue(
                    concat!($label, "::try_from_expanded(Ok)"),
                    Arc::clone(&needles),
                    exp_enc.clone(),
                    move |enc| {
                        let res = ExpandedSigningKey::<$params>::try_from_expanded(enc);
                        assert!(res.is_ok());
                        core::hint::black_box(&res);
                    },
                    &mut failures,
                );

                // 5. ExpandedSigningKey::try_from_expanded (malformed Err)
                assert_no_residue(
                    concat!($label, "::try_from_expanded(Err)"),
                    Arc::clone(&needles),
                    bad_exp_enc,
                    move |bad| {
                        assert!(ExpandedSigningKey::<$params>::try_from_expanded(bad).is_err());
                    },
                    &mut failures,
                );

                // 6. ExpandedSigningKey::from_expanded
                assert_no_residue(
                    concat!($label, "::from_expanded"),
                    Arc::clone(&needles),
                    exp_enc,
                    move |enc| {
                        let esk = ExpandedSigningKey::<$params>::from_expanded(enc);
                        core::hint::black_box(&esk);
                    },
                    &mut failures,
                );

                // 7. SigningKey::generate_keypair_encoded
                assert_no_residue(
                    concat!($label, "::generate_keypair_encoded"),
                    Arc::clone(&needles),
                    Arc::clone(&xi_heap),
                    move |xi_h| {
                        let mut pair = SigningKey::<$params>::generate_keypair_encoded(xi_h);
                        core::hint::black_box(&pair);
                        pair.1.as_mut_slice().zeroize();
                    },
                    &mut failures,
                );

                // 8. SigningKey::generate_keypair_encoded_into
                assert_no_residue(
                    concat!($label, "::generate_keypair_encoded_into"),
                    Arc::clone(&needles),
                    (
                        Arc::clone(&xi_heap),
                        Box::new(EncodedVerifyingKey::<$params>::default()),
                        Box::new(ExpandedSigningKeyBytes::<$params>::default()),
                    ),
                    move |(xi_h, pk, sk_bytes)| {
                        SigningKey::<$params>::generate_keypair_encoded_into(xi_h, pk, sk_bytes);
                        core::hint::black_box(&**pk);
                        core::hint::black_box(&**sk_bytes);
                        sk_bytes.as_mut_slice().zeroize();
                    },
                    &mut failures,
                );

                // 9. SigningKey::sign_from_seed
                assert_no_residue(
                    concat!($label, "::sign_from_seed"),
                    Arc::clone(&needles),
                    (Arc::clone(&xi_heap), Arc::clone(&rnd_heap)),
                    move |(xi_h, rnd_h)| {
                        let sig =
                            SigningKey::<$params>::sign_from_seed(xi_h, msg, ctx, rnd_h).unwrap();
                        core::hint::black_box(&sig);
                    },
                    &mut failures,
                );

                // 10. ExpandedSigningKey::to_expanded
                assert_no_residue(
                    concat!($label, "::to_expanded"),
                    Arc::clone(&needles),
                    Box::new(sk_main.expanded_key().clone()),
                    move |esk_box| {
                        let mut out = esk_box.to_expanded();
                        core::hint::black_box(&out);
                        out.as_mut_slice().zeroize();
                    },
                    &mut failures,
                );

                // 11. ExpandedSigningKey::to_expanded_into
                assert_no_residue(
                    concat!($label, "::to_expanded_into"),
                    Arc::clone(&needles),
                    (
                        Box::new(sk_main.expanded_key().clone()),
                        Box::new(ExpandedSigningKeyBytes::<$params>::default()),
                    ),
                    move |(esk_box, out)| {
                        esk_box.to_expanded_into(out);
                        core::hint::black_box(&**out);
                        out.as_mut_slice().zeroize();
                    },
                    &mut failures,
                );

                // 12. sign_deterministic
                assert_no_residue(
                    concat!($label, "::sign_deterministic"),
                    Arc::clone(&needles),
                    Box::new(sk_main.expanded_key().clone()),
                    move |esk_box| {
                        let sig = esk_box.sign_deterministic(msg, ctx).unwrap();
                        core::hint::black_box(&sig);
                    },
                    &mut failures,
                );

                // 13. sign_internal
                assert_no_residue(
                    concat!($label, "::sign_internal"),
                    Arc::clone(&needles),
                    (Box::new(sk_main.expanded_key().clone()), rnd_heap),
                    move |(esk_box, rnd_h)| {
                        let sig = esk_box.sign_internal(&[msg], rnd_h);
                        core::hint::black_box(&sig);
                    },
                    &mut failures,
                );

                // 14. sign_randomized
                #[cfg(feature = "rand_core")]
                assert_no_residue(
                    concat!($label, "::sign_randomized"),
                    Arc::clone(&needles),
                    (
                        Box::new(sk_main.expanded_key().clone()),
                        Box::new(FixedRng::new(rnd_bytes)),
                    ),
                    move |(esk_box, rng)| {
                        let sig = esk_box.sign_randomized(msg, ctx, &mut **rng).unwrap();
                        core::hint::black_box(&sig);
                    },
                    &mut failures,
                );

                // 15. ExpandedSigningKey::verifying_key
                assert_no_residue(
                    concat!($label, "::ExpandedSigningKey::verifying_key"),
                    Arc::clone(&needles),
                    Box::new(sk_main.expanded_key().clone()),
                    move |esk_box| {
                        let vk = esk_box.verifying_key();
                        core::hint::black_box(&vk);
                    },
                    &mut failures,
                );

                // 16. SigningKey::clone
                assert_no_residue(
                    concat!($label, "::SigningKey::clone"),
                    Arc::clone(&needles),
                    Box::new((*sk_main).clone()),
                    move |sk_box| {
                        let cloned = (**sk_box).clone();
                        core::hint::black_box(&cloned);
                    },
                    &mut failures,
                );

                // 17. ExpandedSigningKey::clone
                assert_no_residue(
                    concat!($label, "::ExpandedSigningKey::clone"),
                    Arc::clone(&needles),
                    Box::new(sk_main.expanded_key().clone()),
                    move |esk_box| {
                        let cloned = (**esk_box).clone();
                        core::hint::black_box(&cloned);
                    },
                    &mut failures,
                );

                // 18 & 19. PKCS#8 decode (SigningKey & ExpandedSigningKey)
                #[cfg(all(feature = "pkcs8", feature = "alloc"))]
                {
                    use pkcs8::{DecodePrivateKey, EncodePrivateKey};
                    let der = sk_main.to_pkcs8_der().expect("to_pkcs8_der");
                    let der_bytes = der.as_bytes().to_vec();

                    assert_no_residue(
                        concat!($label, "::SigningKey::from_pkcs8_der"),
                        Arc::clone(&needles),
                        der_bytes.clone(),
                        move |db| {
                            let res = SigningKey::<$params>::from_pkcs8_der(db);
                            assert!(res.is_ok());
                            core::hint::black_box(&res);
                        },
                        &mut failures,
                    );

                    assert_no_residue(
                        concat!($label, "::ExpandedSigningKey::from_pkcs8_der"),
                        Arc::clone(&needles),
                        der_bytes,
                        move |db| {
                            let res = ExpandedSigningKey::<$params>::from_pkcs8_der(db);
                            assert!(res.is_ok());
                            core::hint::black_box(&res);
                        },
                        &mut failures,
                    );
                }

                // 20. to_seed
                assert_no_residue(
                    concat!($label, "::to_seed"),
                    Arc::clone(&needles),
                    Box::new((*sk_main).clone()),
                    move |sk_box| {
                        let mut s = sk_box.to_seed();
                        core::hint::black_box(&s);
                        s.as_mut_slice().zeroize();
                    },
                    &mut failures,
                );

                // 21. to_pkcs8_der
                #[cfg(all(feature = "pkcs8", feature = "alloc"))]
                {
                    use pkcs8::EncodePrivateKey;
                    assert_no_residue(
                        concat!($label, "::to_pkcs8_der"),
                        needles,
                        (sk_main, None::<pkcs8::SecretDocument>),
                        move |(sk_box, out_doc)| {
                            *out_doc = Some(sk_box.to_pkcs8_der().expect("to_pkcs8_der"));
                            core::hint::black_box(out_doc.as_ref());
                        },
                        &mut failures,
                    );
                }

                assert!(
                    failures.is_empty(),
                    "secret residue failures:\n{}",
                    failures.join("\n")
                );
            }
        }
    };
}

residue_suite!(mldsa44, MlDsa44, "MlDsa44");
residue_suite!(mldsa65, MlDsa65, "MlDsa65");
residue_suite!(mldsa87, MlDsa87, "MlDsa87");
